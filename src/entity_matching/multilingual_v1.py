"""Compact name-only listwise heads. Separate feature groups, masked NONE."""

import torch
from torch import nn


class MultilingualRanker(nn.Module):
    def __init__(self, mode="fusion", legacy_dim=12):
        super().__init__()
        self.mode = mode
        self.sizes = [1, 2, legacy_dim + 3, 4]
        self.projections = nn.ModuleList(
            nn.Sequential(nn.Linear(n, 8), nn.ReLU()) for n in self.sizes
        )
        self.gate = nn.Linear(8, 4)
        self.head = (
            nn.Linear(32, 1)
            if mode == "linear"
            else nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
        )
        self.none = nn.Sequential(nn.Linear(32, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, x, mask):
        if not mask.any(1).all():
            raise ValueError("Each query must have a nonempty real candidate pool")
        parts = list(torch.split(x, self.sizes, dim=-1))
        enabled = {
            "sapbert": [0, 1, 0, 0],
            "e5": [1, 0, 0, 0],
            "lexical": [0, 0, 1, 1],
            "sapbert_e5": [1, 1, 0, 0],
        }.get(self.mode, [1, 1, 1, 1])
        z = [p(v) * enabled[i] for i, (p, v) in enumerate(zip(self.projections, parts))]
        if self.mode == "gated":
            weights = self.gate(x[..., -8:]).softmax(-1)
            z = [v * weights[..., i : i + 1] for i, v in enumerate(z)]
        fused = torch.cat(z, -1)
        # True linear baseline bypasses projection nonlinearities.
        if self.mode == "linear":
            fused = torch.cat([x, x.new_zeros(*x.shape[:-1], 32 - x.shape[-1])], -1)
        score = self.head(fused).squeeze(-1).masked_fill(~mask, -torch.inf)
        pooled = (fused * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return torch.cat([score, self.none(pooled)], 1)


def listwise_loss(logits, target, mask):
    if (
        (target < mask.shape[1])
        & ~mask.gather(1, target.clamp_max(mask.shape[1] - 1)[:, None]).squeeze(1)
    ).any():
        raise ValueError("Target points to padding")
    return nn.functional.cross_entropy(logits, target)
