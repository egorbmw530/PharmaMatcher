"""Знаменатели, выбор порога и направление парного bootstrap."""

import tempfile
import unittest

import numpy as np

from src.entity_matching.evaluation import (
    selective,
    choose_threshold,
    paired_bootstrap,
    METHODS,
)
from src.entity_matching.training import rank_metrics


class EvaluationTests(unittest.TestCase):
    def test_missing_truth_zero_mrr_and_conditional_denominator(self):
        result = rank_metrics([1, 2, 0, 50])
        self.assertEqual(result["n_queries"], 4)
        self.assertEqual(result["Recall@50"], 0.75)
        self.assertEqual(result["MRR"], (1 + 0.5 + 0.02) / 4)

    def test_precision_coverage_and_false_suggestion_denominators(self):
        a = dict(r=np.array([1, 2, 0, 1]), margin=np.array([4.0, 3.0, 2.0, 1.0]))
        m = selective(a, 2.0)
        self.assertEqual(m["accepted"], 3)
        self.assertEqual(m["precision"], 1 / 3)
        self.assertEqual(m["false_suggestion_rate"], 0.5)
        self.assertEqual(m["false_among_suggestions"], 2 / 3)
        self.assertEqual(m["refusal_rate"], 0.25)
        self.assertIsNone(selective(a, float("inf"))["precision"])
        self.assertEqual(choose_threshold(a, target_precision=1.0, min_accepted=1), 4.0)
        self.assertEqual(choose_threshold(a, min_accepted=20), float("inf"))

    def test_bootstrap_identical_rank_vectors_zero_interval(self):
        predictions = {name: dict(r=np.array([1, 2, 0, 4, 5])) for name in METHODS}
        with tempfile.TemporaryDirectory() as tmp:
            table = paired_bootstrap(predictions, "synthetic", tmp, n_boot=100)
            self.assertTrue(
                (table[["difference", "ci_lower", "ci_upper"]].to_numpy() == 0).all()
            )
            predictions["full"]["r"] = np.ones(5, dtype=int)
            table = paired_bootstrap(predictions, "synthetic", tmp, n_boot=100)
            row = table[
                (table["first"] == "features")
                & (table["second"] == "full")
                & (table.metric == "Recall@1")
            ].iloc[0]
            self.assertAlmostEqual(row.difference, -0.8)
            self.assertLessEqual(row.ci_upper, 0.0)


if __name__ == "__main__":
    unittest.main()
