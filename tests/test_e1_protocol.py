import unittest
import numpy as np
import torch
from src.entity_matching.e1_protocol import (
    script_profile,
    supervised_loss,
    rank_summary,
    fit_threshold,
    acceptance,
)


class E1Tests(unittest.TestCase):
    def test_router_uses_raw_scripts_including_mixed(self):
        for name, route in [
            ("ABC-123", "features_frozen"),
            ("アスピリン", "e5"),
            ("ABC阿司匹林", "e5"),
            ("аспирин", "e5"),
            ("123", "e5"),
        ]:
            self.assertEqual(script_profile(name)[1], route)

    def test_unsafe_candidates_remain_in_ranking_but_not_loss(self):
        logits = torch.tensor([[1.0, 9.0, 0.0]], requires_grad=True)
        loss = supervised_loss(
            logits, torch.tensor([0]), torch.tensor([[True, False]]), torch.ones(1)
        )
        loss.backward()
        self.assertEqual(float(logits.grad[0, 1]), 0.0)
        rank, _, _ = rank_summary(
            logits.detach().numpy()[:, :2], np.array([0]), np.ones((1, 2), bool)
        )
        self.assertEqual(int(rank[0]), 2)

    def test_none_padding_and_no_supervision(self):
        loss = supervised_loss(
            torch.tensor([[2.0, 1.0, 3.0]]),
            torch.tensor([2]),
            torch.tensor([[True, False]]),
            torch.ones(1),
        )
        self.assertTrue(torch.isfinite(loss))
        with self.assertRaises(ValueError):
            supervised_loss(
                torch.zeros(1, 3),
                torch.tensor([2]),
                torch.zeros(1, 2, dtype=torch.bool),
                torch.ones(1),
            )

    def test_threshold_failure_abstains_all(self):
        t, _ = fit_threshold([0.0, 1.0], [False, True], minimum=2)
        self.assertIsNone(t)
        self.assertFalse(acceptance([1.0, 2.0], t).any())
