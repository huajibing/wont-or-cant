"""CPU contract checks for training batches and four-option inference."""

import unittest
from itertools import permutations

from woc.modeling.infer import predict_unique_texts
from woc.modeling.train import (
    _canonical_reorder_indices,
    micro_batches,
    truncate_by_token_budget,
)
from woc.schema import CANONICAL_STATES, unshuffle_probs


class TestOptimizerBatches(unittest.TestCase):
    def test_uneven_micro_batches_preserve_updates_and_per_sample_weight(self):
        batches = list(micro_batches(13, effective_batch_size=5, micro_batch_size=3))
        self.assertEqual(batches, [(0, 3, 5), (3, 5, 5), (5, 8, 5), (8, 10, 5), (10, 13, 3)])
        for first, last in ((0, 5), (5, 10), (10, 13)):
            weight = sum(
                (end - start) / size for start, end, size in batches if first <= start < last
            )
            self.assertAlmostEqual(weight, 1.0)

    def test_short_tail_and_micro_batch_larger_than_update(self):
        self.assertEqual(list(micro_batches(35, 32, 4))[-1], (32, 35, 3))
        self.assertEqual(list(micro_batches(5, 3, 8)), [(0, 3, 3), (3, 5, 2)])
        for effective, micro in ((0, 4), (4, -1)):
            with self.assertRaises(ValueError):
                list(micro_batches(8, effective, micro))

    def test_budget_is_an_ordered_prefix_and_counts_complete_samples(self):
        rows = [{"id": n} for n in range(3)]
        self.assertEqual(truncate_by_token_budget(rows, [2, 5, 1], 4), (rows[:1], 2))
        self.assertEqual(truncate_by_token_budget(rows, [2, 5, 1], 7), (rows[:2], 7))
        for lengths in ([2, 5], [2, 0, 1]):
            with self.assertRaises(ValueError):
                truncate_by_token_budget(rows, lengths, 10)

    def test_training_gather_matches_schema_for_all_option_orders(self):
        logits = [-0.9, 0.1, 1.3, 0.5]
        for order in permutations(CANONICAL_STATES):
            indices = _canonical_reorder_indices(order)
            self.assertEqual([logits[i] for i in indices], unshuffle_probs(logits, order))
        with self.assertRaises(ValueError):
            _canonical_reorder_indices(["AH"] * 4)


class TestUniqueInference(unittest.TestCase):
    @staticmethod
    def sample(sid, text, timing="none", order=CANONICAL_STATES):
        return {
            "sample_id": sid,
            "family_id": 1,
            "step": 2,
            "text": text,
            "cart_timing": timing,
            "option_order": order,
        }

    def test_repeated_prefix_reuses_option_probabilities_and_preserves_row_order(self):
        rows = [
            self.sample("a", "Shared"),
            self.sample("b", "Another"),
            self.sample("c", "Shared", timing="delayed"),
            self.sample("d", "Shared", order=CANONICAL_STATES[::-1]),
        ]
        seen = []

        def predict(texts):
            seen.extend(texts)
            return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

        preds, count = predict_unique_texts(rows, 1, predict)
        self.assertEqual((seen, count), (["Shared", "Another"], 2))
        self.assertEqual([p["sample_id"] for p in preds], ["a", "b", "c", "d"])
        self.assertEqual(preds[0]["probs"], preds[2]["probs"])
        self.assertEqual(preds[2]["cart_timing"], "delayed")
        self.assertEqual(preds[3]["probs"], [0.4, 0.3, 0.2, 0.1])
        # A second model call must never inherit cached predictions.
        again, _ = predict_unique_texts(rows[:1], 2, lambda _: [[1, 0, 0, 0]])
        self.assertEqual(again[0]["probs"], [1, 0, 0, 0])

    def test_invalid_batch_or_missing_outputs_are_rejected(self):
        with self.assertRaises(ValueError):
            predict_unique_texts([], 0, lambda _: [])
        with self.assertRaises(ValueError):
            predict_unique_texts([self.sample("x", "Prefix")], 2, lambda _: [])
