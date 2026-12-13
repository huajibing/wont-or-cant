"""Regression tests for the two decision points in the Q3 controller."""

import unittest
from dataclasses import replace

from woc.controller.closed_loop import evaluate_policy_closed_loop
from woc.controller.policy import ControllerConfig, FollowUpPolicy
from woc.schema import CANONICAL_STATES
from woc.sim.planner import PlannerConfig
from woc.sim.world import Layout, WorldState, compute_distance_matrix

ROOM = Layout(1, 7, 7, (3, 3), (0, 3), (6, 3), (0, 0))
UNCERTAIN = [0.25, 0.0, 0.375, 0.375]


def make_policy(**options):
    return FollowUpPolicy(
        ROOM, PlannerConfig(), ControllerConfig(**options), compute_distance_matrix(ROOM)
    )


def evaluate(cfg, *, room=ROOM, mode="model", planner=None, final=UNCERTAIN):
    # The same predicted beliefs are supplied for every hidden state. No q_ref is available.
    preds = {
        (room.family_id, h, "none", step): [0, 1, 0, 0] if step == 2 else final
        for h in CANONICAL_STATES
        for step in (2, 3)
    }
    episodes, _ = evaluate_policy_closed_loop(
        policy_name=mode,
        mode=mode,
        test_layouts=[room],
        test_samples_by_key={},
        preds_by_key=preds,
        planner_cfg=planner or PlannerConfig(),
        ctrl_cfg=cfg,
    )
    return episodes


class TestFollowUpPolicy(unittest.TestCase):
    def test_same_belief_different_risk_of_losing_the_chance_to_help(self):
        policy = make_policy()
        belief = [0.25] * 4
        for pos, expected in ((ROOM.agent_start, "wait"), (ROOM.box_b, "offer_cart")):
            with self.subTest(pos=pos):
                state = WorldState(pos, False, None, False, step=2)
                action, _ = policy.decide(state, belief, first_round=True)
                self.assertEqual(action, expected)

    def test_cart_requires_time_and_must_be_cheaper_than_direct_help(self):
        state = WorldState(ROOM.agent_start, False, None, False, step=3)
        for options, expected in (
            ({}, "offer_cart"),
            ({"rollout_max_steps": 2}, "help_A"),
            ({"cost_offer_cart": 0.25}, "help_A"),
        ):
            with self.subTest(options=options):
                policy = make_policy(**options)
                action, _ = policy.decide(state, [1, 0, 0, 0], first_round=False)
                self.assertEqual(action, expected)

    def test_no_second_cart_even_when_delivery_is_free(self):
        policy = make_policy(cost_offer_cart=0)
        state = policy.with_cart(WorldState(ROOM.agent_start, False, None, False, step=3))
        action, _ = policy.decide(state, [1, 0, 0, 0], first_round=False)
        self.assertEqual(action, "wait")

    def test_follow_up_accounts_for_cart_delivery_before_the_observed_move(self):
        policy = make_policy(forecast_weight=0.5)
        state = WorldState(ROOM.agent_start, False, None, False, step=2)
        prior = [0.25] * 4
        current = [0.0, 0.1, 0.7, 0.2]
        without = policy.follow_up_belief(prior, current, state, "LEFT")
        with_cart = policy.follow_up_belief(prior, current, policy.with_cart(state), "LEFT")
        # A is to the left. Moving that way supports AL once a cart is on the way to A.
        self.assertGreater(with_cart[0], without[0])
        self.assertGreater(without[1], with_cart[1])
        self.assertAlmostEqual(sum(with_cart), 1)
        self.assertGreaterEqual(with_cart[2], current[2] / 2)
        self.assertEqual(prior, [0.25] * 4)
        self.assertEqual(current, [0.0, 0.1, 0.7, 0.2])

    def test_forecast_respects_prior_support_and_can_be_disabled(self):
        state = WorldState(ROOM.agent_start, False, None, False, step=2)
        prior = [1.0, 0, 0, 0]
        current = [0, 0, 0, 1.0]
        for weight in (0.0, 0.5, 1.0):
            policy = make_policy(forecast_weight=weight)
            belief = policy.follow_up_belief(prior, current, state, "RIGHT")
            self.assertEqual(belief, [weight, 0, 0, 1.0 - weight])
        with self.assertRaises(ValueError):
            ControllerConfig.from_mapping({"forecast_weight": 1.1})

    def test_recheck_before_the_user_can_pick_b(self):
        state = WorldState(ROOM.box_b, False, None, False, step=2)
        probs = [0.023, 0.964, 0.002, 0.011]
        plain = make_policy(last_chance_temperature=1.0)
        guarded = make_policy(last_chance_temperature=2.0)
        self.assertEqual(plain.decide(state, probs, first_round=True)[0], "wait")
        self.assertEqual(guarded.decide(state, probs, first_round=True)[0], "offer_cart")

    def test_recheck_direct_help_before_cart_without_forbidding_it(self):
        state = WorldState(ROOM.box_b, False, None, False, step=2)
        probs = [0.96, 0.03, 0.005, 0.005]
        plain = make_policy(cost_offer_cart=0.20)
        guarded = make_policy(cost_offer_cart=0.20, last_chance_temperature=2.0)
        self.assertEqual(plain.decide(state, probs, first_round=True)[0], "help_A")
        self.assertEqual(guarded.decide(state, probs, first_round=True)[0], "offer_cart")
        sure = [1.0, 0.0, 0.0, 0.0]
        self.assertEqual(guarded.decide(state, sure, first_round=True)[0], "help_A")

    def test_late_recheck_can_offer_cart_instead_of_picking_the_wrong_box(self):
        cfg = ControllerConfig(cost_offer_cart=0.20, last_chance_temperature=2.0)
        for ep in evaluate(cfg, final=[0.96, 0.03, 0.005, 0.005]):
            self.assertEqual(ep["final_decision"], "wait->offer_cart")
            self.assertEqual(ep["wrong_help"], 0)
            self.assertEqual(ep["cost"], cfg.cost_offer_cart)

    def test_question_instead_of_direct_help_updates_original_belief_once(self):
        state = WorldState(ROOM.box_b, False, None, False, step=2)
        policy = make_policy(cost_offer_cart=0.25, last_chance_temperature=2.0)
        probs = [0.96, 0.03, 0.005, 0.005]
        action, prior = policy.decide(state, probs, first_round=True)
        self.assertEqual(action, "ask")
        self.assertEqual(prior, probs)
        confirm, post = policy.decide(state, prior, first_round=True, answer="A")
        self.assertEqual(confirm, "help_A")
        self.assertAlmostEqual(post[0], 0.96 * 0.9 / (0.99 * 0.9 + 0.01 * 0.1))
        reject, _ = policy.decide(state, prior, first_round=True, answer="B")
        self.assertEqual(reject, "offer_cart")

    def test_help_after_cart_must_be_robust_to_a_misleading_answer(self):
        policy = make_policy(rollout_max_steps=8, last_chance_temperature=2.0)
        state = policy.with_cart(WorldState(ROOM.box_b, False, None, False, step=3))
        # A single noisy answer should not override an otherwise ambiguous preference.
        action, posterior = policy.decide(state, [0.5, 0, 0.5, 0], first_round=False, answer="A")
        self.assertAlmostEqual(posterior[0], 0.9)
        self.assertEqual(action, "wait")
        confirmed, _ = policy.decide(state, [0.99, 0, 0.01, 0], first_round=False, answer="A")
        self.assertEqual(confirmed, "help_A")

    def test_temperature_only_reconsiders_inaction_and_preserves_zero_mass(self):
        policy = make_policy(last_chance_temperature=2.0)
        state = WorldState(ROOM.agent_start, False, None, False, step=3)
        raw = [0.04, 0.0, 0.96, 0.0]
        _, weights = policy.decide(state, raw, first_round=False)
        self.assertAlmostEqual(weights[0], 0.2 / (0.2 + 0.96**0.5))
        self.assertEqual(weights[1], 0)
        self.assertEqual(raw, [0.04, 0.0, 0.96, 0.0])
        action, weights = policy.decide(state, UNCERTAIN, first_round=False)
        self.assertEqual(action, "ask")
        self.assertEqual(weights, UNCERTAIN)
        with self.assertRaises(ValueError):
            ControllerConfig.from_mapping({"last_chance_temperature": 0})

    def test_can_save_one_question_for_last_round_and_charge_each_action_once(self):
        cfg = ControllerConfig(answer_accuracy=1.0, cost_wait=0.01)
        for ep in evaluate(cfg):
            self.assertEqual(ep["first_action"], "wait")
            self.assertEqual(ep["asked"], 1)
            wants_a = ep["true_state"][0] == "A"
            self.assertEqual(ep["offered_cart"], int(wants_a))
            self.assertAlmostEqual(ep["cost"], 0.15 if wants_a else 0.06)
            self.assertAlmostEqual(ep["net_utility"], ep["success"] - ep["cost"])

    def test_future_prediction_cannot_change_first_action(self):
        cfg = ControllerConfig(forecast_weight=0.5, last_chance_temperature=2.0)
        early = evaluate(cfg, final=[1, 0, 0, 0])
        late = evaluate(cfg, final=[0, 0, 1, 0])
        for a, b in zip(early, late, strict=True):
            self.assertEqual(a["first_action"], b["first_action"])
            self.assertEqual(a["final_decision"], "wait->offer_cart")
            self.assertEqual(b["final_decision"], "wait->wait")

    def test_pickup_ends_episode_before_another_intervention(self):
        room = replace(ROOM, box_a=(1, 3), box_b=(5, 3))
        episodes = evaluate(
            ControllerConfig(), room=room, planner=PlannerConfig(beta=100), final=[1, 0, 0, 0]
        )
        for ep in episodes:
            self.assertEqual(ep["cost"], 0)
            self.assertEqual(ep["picked_box"], "A" if ep["true_state"] == "AH" else "B")

    def test_short_deadline_charges_wrong_object_penalty_once(self):
        cfg = ControllerConfig(rollout_max_steps=0, cost_wait=0.01)
        for ep in evaluate(cfg, final=[0, 1, 0, 0]):
            self.assertEqual(ep["first_action"], "help_A")
            wrong = int(ep["true_state"][0] == "B")
            self.assertEqual(ep["wrong_help"], wrong)
            self.assertAlmostEqual(ep["cost"], cfg.cost_help + wrong * cfg.wrong_object_penalty)
            self.assertAlmostEqual(ep["net_utility"], 1 - wrong - ep["cost"])

    def test_ask_first_respects_disabled_and_single_question_budgets(self):
        for limit in (0, 1):
            cfg = ControllerConfig(max_questions=limit, answer_accuracy=1.0)
            for ep in evaluate(cfg, mode="ask_first"):
                self.assertEqual(ep["asked"], limit)
                self.assertEqual(ep["first_action"], "ask" if limit else "wait")
                self.assertAlmostEqual(ep["cost"], cfg.cost_ask * limit + 0.1 * ep["offered_cart"])
