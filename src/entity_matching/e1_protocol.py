"""E1 raw-script routing, supervision-only loss and transparent abstention policy."""

import re
import numpy as np
import torch


def script_profile(name):
    kana = bool(re.search(r"[\u3040-\u30ff\uff66-\uff9f]", name))
    han = bool(re.search(r"[\u3400-\u9fff]", name))
    latin = bool(re.search(r"[a-zA-Z]", name))
    route = "e5" if kana or han or not latin else "features_frozen"
    kind = (
        "mixed_cjk_latin"
        if (kana or han) and latin
        else "kana"
        if kana
        else "han"
        if han
        else "latin"
        if latin
        else "other"
    )
    return (
        np.array([any(ord(c) > 127 for c in name), kana, han, latin], np.float32),
        route,
        kind,
    )


def supervised_loss(logits, targets, supervision, weights):
    k = supervision.shape[1]
    if not supervision.any(1).all():
        raise ValueError("No-supervision queries cannot train")
    candidate = targets < k
    if (
        candidate & ~supervision.gather(1, targets.clamp_max(k - 1)[:, None]).squeeze(1)
    ).any():
        raise ValueError("Unsafe target")
    masked = torch.cat(
        [logits[:, :k].masked_fill(~supervision, -torch.inf), logits[:, k:]], 1
    )
    losses = torch.nn.functional.cross_entropy(masked, targets, reduction="none")
    return (losses * weights).sum() / weights.sum()


def rank_summary(scores, targets, candidate_mask, none=None):
    s = np.where(candidate_mask, scores, -np.inf)
    order = np.argsort(-s, axis=1, kind="stable")
    k = s.shape[1]
    ranks = np.zeros(len(s), int)
    for i, t in enumerate(targets):
        if t < k:
            ranks[i] = int(np.flatnonzero(order[i] == t)[0] + 1)
    top = s[np.arange(len(s)), order[:, 0]]
    margin = top - none if none is not None else top - s[np.arange(len(s)), order[:, 1]]
    return ranks, order[:, 0], margin


def fit_threshold(margins, correct, target=0.95, minimum=20):
    margins = np.asarray(margins)
    correct = np.asarray(correct, bool)
    best = None
    best_count = -1
    rows = []
    for threshold in np.unique(margins):
        accepted = margins >= threshold
        n = int(accepted.sum())
        precision = float(correct[accepted].mean())
        rows.append(
            dict(
                threshold=float(threshold),
                precision=precision,
                coverage=n / len(margins),
                accepted=n,
            )
        )
        if n >= minimum and precision >= target and n > best_count:
            best = float(threshold)
            best_count = n
    return best, rows


def acceptance(margins, threshold):
    return (
        np.zeros(len(margins), bool)
        if threshold is None
        else np.asarray(margins) >= threshold
    )
