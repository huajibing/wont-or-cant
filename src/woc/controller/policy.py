"""Q3 cost-sensitive expected-utility assistant controller and reference baselines."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from math import isfinite, sumprod

from woc.schema import CANONICAL_STATES
from woc.sim.planner import PlannerConfig, action_distribution
from woc.sim.posterior import update_posterior_step
from woc.sim.world import (
    Layout,
    Pos,
    WorldState,
    apply_action,
    choose_delayed_cart_pos,
    deliver_cart,
)


@dataclass(frozen=True)
class ControllerConfig:
    cost_wait: float = 0.0
    cost_ask: float = 0.04
    cost_offer_cart: float = 0.10
    cost_help: float = 0.18
    wrong_object_penalty: float = 0.25
    max_questions: int = 1
    answer_accuracy: float = 0.90
    cart_success_prob_al: float = 0.98
    rollout_max_steps: int = 15
    last_chance_temperature: float = 1.0
    forecast_weight: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.forecast_weight <= 1.0:
            raise ValueError("forecast_weight must be between zero and one")
        if not isfinite(self.last_chance_temperature) or self.last_chance_temperature <= 0:
            raise ValueError("last_chance_temperature must be finite and positive")

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, object]) -> ControllerConfig:
        costs = cfg.get("costs", {})
        ask_cfg = cfg.get("ask_policy", {})
        if not isinstance(costs, Mapping):
            costs = {}
        if not isinstance(ask_cfg, Mapping):
            ask_cfg = {}
        return cls(
            cost_wait=float(costs.get("wait", cls.cost_wait)),
            cost_ask=float(costs.get("ask", cls.cost_ask)),
            cost_offer_cart=float(costs.get("offer_cart", cls.cost_offer_cart)),
            cost_help=float(costs.get("help_object", cls.cost_help)),
            wrong_object_penalty=float(costs.get("wrong_object_penalty", cls.wrong_object_penalty)),
            max_questions=int(ask_cfg.get("max_questions", cls.max_questions)),
            answer_accuracy=float(ask_cfg.get("answer_accuracy", cls.answer_accuracy)),
            cart_success_prob_al=float(cfg.get("cart_success_prob_al", cls.cart_success_prob_al)),
            rollout_max_steps=int(cfg.get("rollout_max_steps", cls.rollout_max_steps)),
            last_chance_temperature=float(
                cfg.get("last_chance_temperature", cls.last_chance_temperature)
            ),
            forecast_weight=float(cfg.get("forecast_weight", cls.forecast_weight)),
        )


def bayes_update_from_answer(
    probs: Sequence[float],
    answer_box: str,
    accuracy: float = 0.90,
) -> list[float]:
    """Update belief over (AL, AH, BL, BH) given user's noisy preference answer ('A' or 'B')."""
    if answer_box not in {"A", "B"}:
        raise ValueError(f"Invalid answer_box: {answer_box!r}")
    unnorm: list[float] = []
    for p, state in zip(probs, CANONICAL_STATES):
        like = accuracy if state[0] == answer_box else (1.0 - accuracy)
        unnorm.append(float(p) * like)
    total = sum(unnorm)
    if total <= 0.0:
        return list(probs)
    return [v / total for v in unnorm]


def goal_only_belief(probs: Sequence[float]) -> list[float]:
    """Collapse capability to a fixed 50/50 prior while preserving predicted goal marginal P(A), P(B)."""
    p_a = float(probs[0]) + float(probs[1])
    p_b = float(probs[2]) + float(probs[3])
    total = p_a + p_b
    if total <= 0.0:
        return [0.25, 0.25, 0.25, 0.25]
    p_a /= total
    p_b /= total
    return [0.5 * p_a, 0.5 * p_a, 0.5 * p_b, 0.5 * p_b]


def action_expected_utilities(
    probs: Sequence[float],
    cfg: ControllerConfig,
    *,
    can_ask: bool = True,
    cart_already_delivered: bool = False,
) -> dict[str, float]:
    """Belief-only fallback for callers without an observable world state."""

    def continuation(p: Sequence[float], _: bool) -> dict[str, float]:
        unaided = 1.0 - p[0]
        aided = unaided + p[0] * cfg.cart_success_prob_al
        if cart_already_delivered:
            return {"wait": aided - cfg.cost_wait}
        return {"wait": unaided - cfg.cost_wait, "offer_cart": aided - cfg.cost_offer_cart}

    return _utilities(probs, cfg, can_ask, continuation)


def _utilities(
    probs: Sequence[float],
    cfg: ControllerConfig,
    can_ask: bool,
    continuation: Callable[[Sequence[float], bool], dict[str, float]],
) -> dict[str, float]:
    """Compare waiting and offering with direct help and a single noisy question."""
    p_a, p_b = probs[0] + probs[1], probs[2] + probs[3]
    eus = continuation(probs, can_ask)
    eus["help_A"] = p_a - p_b * cfg.wrong_object_penalty - cfg.cost_help
    eus["help_B"] = p_b - p_a * cfg.wrong_object_penalty - cfg.cost_help

    if can_ask:
        acc = cfg.answer_accuracy
        p_answer_a = p_a * acc + p_b * (1.0 - acc)
        eus["ask"] = -cfg.cost_ask
        for box, weight in (("A", p_answer_a), ("B", 1.0 - p_answer_a)):
            post = bayes_update_from_answer(probs, box, accuracy=acc)
            eus["ask"] += weight * max(_utilities(post, cfg, False, continuation).values())

    return eus


def select_best_action(
    probs: Sequence[float],
    cfg: ControllerConfig,
    *,
    can_ask: bool = True,
    cart_already_delivered: bool = False,
) -> tuple[str, dict[str, float]]:
    """Select the highest expected-utility action with deterministic tie-breaking."""
    eus = action_expected_utilities(
        probs,
        cfg,
        can_ask=can_ask,
        cart_already_delivered=cart_already_delivered,
    )
    return _best_action(eus), eus


def _best_action(eus: Mapping[str, float]) -> str:
    order = ("wait", "ask", "offer_cart", "help_A", "help_B")
    return max((a for a in order if a in eus), key=lambda a: round(eus[a], 9))


@lru_cache
def _room_outcomes(
    layout: Layout, planner: PlannerConfig, horizon: int
) -> dict[WorldState, tuple[float, ...]]:
    """Share only the four conditional success probabilities across policies in one run."""
    return {}


class FollowUpPolicy:
    """Plan over the two decision points using only the visible state and current belief."""

    def __init__(
        self,
        layout: Layout,
        planner: PlannerConfig,
        cfg: ControllerConfig,
        distances: dict[Pos, dict[Pos, int]],
    ) -> None:
        self.layout = layout
        self.planner = planner
        self.cfg = cfg
        self.distances = distances
        self._outcomes = _room_outcomes(layout, planner, cfg.rollout_max_steps)
        # Keep the much larger dynamic programming tables local to this evaluation.
        self._moves: dict[tuple[WorldState, str], list[tuple[WorldState, float]]] = {}
        self._values: dict[tuple[WorldState, str, int], float] = {}

    def with_cart(self, state: WorldState) -> WorldState:
        pos = choose_delayed_cart_pos(self.layout, state.agent_pos, self.distances)
        return deliver_cart(state, pos)

    def follow_up_belief(
        self,
        previous: Sequence[float],
        current: Sequence[float],
        state_before: WorldState,
        observed_action: str,
    ) -> list[float]:
        """Combine two estimates for the same prefix, before incorporating any answer.

        The one-step forecast starts at the model's step-2 prediction and uses the
        state after any cart delivery. The step-3 model already saw the new action,
        so pool the estimates instead of multiplying their overlapping evidence.
        """
        weight = self.cfg.forecast_weight
        if not weight:
            return list(current)
        forecast = update_posterior_step(
            previous, self.layout, state_before, observed_action, self.planner, self.distances
        )
        return [(1 - weight) * p + weight * q for p, q in zip(current, forecast, strict=True)]

    def _success(self, state: WorldState, hypothesis: str, remaining: int) -> float:
        """Probability of picking the preferred box within the remaining user actions."""
        if state.picked_box is not None:
            return float(state.picked_box == hypothesis[0])
        target = self.layout.box_a if hypothesis[0] == "A" else self.layout.box_b
        if self.distances[state.agent_pos][target] >= remaining:  # lifting takes one action
            return 0.0
        key = (state, hypothesis, remaining)
        if key not in self._values:
            move_key = (state, hypothesis)
            if move_key not in self._moves:
                dist = action_distribution(
                    self.layout, state, hypothesis, self.planner, self.distances
                )
                # The planner is stationary. Only the remaining horizon matters for time.
                self._moves[move_key] = [
                    (replace(apply_action(self.layout, state, act), step=0), prob)
                    for act, prob in dist.items()
                ]
            self._values[key] = sum(
                prob * self._success(nxt, hypothesis, remaining - 1)
                for nxt, prob in self._moves[move_key]
            )
        return self._values[key]

    def _success_by_state(self, state: WorldState) -> tuple[float, ...]:
        state = replace(state, step=0)
        if state not in self._outcomes:
            self._outcomes[state] = tuple(
                self._success(state, h, self.cfg.rollout_max_steps) for h in CANONICAL_STATES
            )
        return self._outcomes[state]

    def _last_round(
        self, state: WorldState, probs: Sequence[float], can_ask: bool
    ) -> dict[str, float]:
        if state.picked_box is not None:
            return {
                "wait": sum(p for p, h in zip(probs, CANONICAL_STATES) if h[0] == state.picked_box)
            }

        unaided = self._success_by_state(state)
        aided = None if state.cart_present else self._success_by_state(self.with_cart(state))

        def continuation(p: Sequence[float], _: bool) -> dict[str, float]:
            values = {"wait": sumprod(p, unaided) - self.cfg.cost_wait}
            if aided is not None:
                values["offer_cart"] = sumprod(p, aided) - self.cfg.cost_offer_cart
            return values

        return _utilities(probs, self.cfg, can_ask, continuation)

    def _lookahead(self, state: WorldState, probs: Sequence[float], can_ask: bool) -> float:
        """Average the best final decision over all possible next moves under the planner."""
        moves = [
            action_distribution(self.layout, state, h, self.planner, self.distances)
            for h in CANONICAL_STATES
        ]
        value = 0.0
        for act in moves[0]:
            weights = [p * dist[act] for p, dist in zip(probs, moves)]
            prob = sum(weights)
            if prob > 0.0:
                posterior = [w / prob for w in weights]
                nxt = apply_action(self.layout, state, act)
                value += prob * max(self._last_round(nxt, posterior, can_ask).values())
        return value

    def _decide(
        self, state: WorldState, probs: Sequence[float], *, can_ask: bool, first_round: bool
    ) -> str:
        if not first_round:
            return _best_action(self._last_round(state, probs, can_ask))

        def continuation(p: Sequence[float], question_left: bool) -> dict[str, float]:
            return {
                "wait": self._lookahead(state, p, question_left) - self.cfg.cost_wait,
                "offer_cart": self._lookahead(self.with_cart(state), p, False)
                - self.cfg.cost_offer_cart,
            }

        return _best_action(_utilities(probs, self.cfg, can_ask, continuation))

    def decide(
        self,
        state: WorldState,
        probs: Sequence[float],
        *,
        first_round: bool,
        answer: str | None = None,
    ) -> tuple[str, Sequence[float]]:
        """Return the action and the prior to use if it is a question."""
        can_ask = self.cfg.max_questions > 0 and answer is None and not state.cart_present
        # Use the known answer likelihood exactly once. The robustness check
        # must cover the full evidence, including a potentially misleading reply.
        if answer is not None:
            probs = bayes_update_from_answer(probs, answer, self.cfg.answer_accuracy)
        action = self._decide(state, probs, can_ask=can_ask, first_round=first_round)
        # B may be picked before the next observation. Direct help commits to a
        # box immediately, including when it costs less than delivering the cart.
        last_chance = not first_round or state.agent_pos == self.layout.box_b
        risk_of_missing = (
            action == "wait" and last_chance and not state.cart_present and answer is None
        )
        direct_help = action in {"help_A", "help_B"}
        temperature = self.cfg.last_chance_temperature
        if temperature == 1.0 or not (risk_of_missing or direct_help):
            return action, probs

        peak = max(probs)
        weights = [(p / peak) ** (1.0 / temperature) for p in probs]
        total = sum(weights)
        softened = [w / total for w in weights]
        alternative = self._decide(state, softened, can_ask=can_ask, first_round=first_round)
        # Only commit when both estimates select the same box.
        if alternative in {"help_A", "help_B"} and alternative != action:
            return "wait", probs
        # If a proposed handoff becomes a question, update the original belief.
        # The answer will trigger its own check before we choose a box.
        return alternative, probs if direct_help else softened
