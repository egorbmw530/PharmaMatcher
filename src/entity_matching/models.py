"""Обучаемая CharCNN и listwise head. ML не подтверждает идентичность."""

import torch
from torch import nn
import torch.nn.functional as F


class CharCNN(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 32, padding_idx=0)
        # k=1 сохраняет информацию об односимвольных и UNK-строках.
        self.convs = nn.ModuleList([nn.Conv1d(32, 48, k) for k in (1, 2, 3, 4, 5)])
        self.proj = nn.Sequential(nn.Linear(240, 128), nn.LayerNorm(128))

    def forward(self, ids):
        if ids.shape[-1] < 5:
            ids = F.pad(ids, (0, 5 - ids.shape[-1]))
        x = self.embedding(ids).transpose(1, 2)
        outputs = []
        for conv in self.convs:
            k = conv.kernel_size[0]
            h = F.gelu(conv(x))
            valid = ids.ne(0).unfold(1, k, 1).all(-1)
            pooled = h.masked_fill(~valid[:, None, :], -torch.inf).amax(-1)
            outputs.append(
                torch.where(
                    valid.any(-1, keepdim=True), pooled, torch.zeros_like(pooled)
                )
            )
        z = F.normalize(self.proj(torch.cat(outputs, -1)), dim=-1)
        return torch.where(ids.ne(0).any(-1, keepdim=True), z, torch.zeros_like(z))


def pair_features(q, c):
    q = q[:, None, :].expand_as(c)
    return torch.cat([(q - c).abs(), q * c, (q * c).sum(-1, keepdim=True)], -1)


class PharmaMatcher(nn.Module):
    def __init__(self, vocab_size, dense_dim, feature_dim, mode="full"):
        super().__init__()
        if mode not in ("char", "features", "full"):
            raise ValueError("Unknown mode")
        self.mode = mode
        if mode in ("char", "full"):
            self.char = CharCNN(vocab_size)
        dim = (257 if mode in ("char", "full") else 0) + (
            2 * dense_dim + 1 + feature_dim if mode in ("features", "full") else 0
        )
        self.head = nn.Sequential(
            nn.Linear(dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.null_logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, q, c, qd, cd, x, candidate_valid=None):
        parts = []
        b, k, l = c.shape
        if self.mode in ("char", "full"):
            all_ids = torch.cat([q, c.reshape(-1, l)], 0)
            unique, inv = torch.unique(all_ids, dim=0, return_inverse=True)
            z = self.char(unique)[inv]
            parts.append(pair_features(z[:b], z[b:].reshape(b, k, -1)))
        if self.mode in ("features", "full"):
            parts.extend([pair_features(qd, cd), x])
        scores = self.head(torch.cat(parts, -1)).squeeze(-1)
        if candidate_valid is not None:
            scores = scores.masked_fill(~candidate_valid, -torch.inf)
        return torch.cat([scores, self.null_logit.expand(b, 1)], -1)


def listwise_loss(logits, y, train_mask):
    mask = torch.cat(
        [train_mask, torch.ones((len(y), 1), dtype=torch.bool, device=logits.device)], 1
    )
    if not mask[torch.arange(len(y), device=y.device), y].all():
        raise ValueError("Target masked")
    loss = F.cross_entropy(logits.masked_fill(~mask, -torch.inf), y)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite loss")
    return loss
