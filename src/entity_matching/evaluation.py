"""Сопоставимая оценка, пороги только Validation и парный bootstrap запросов."""

from itertools import combinations
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .integrity import SEED
from .training import rank_metrics, evaluate
from .storage import atomic_json

METHODS = ("sapbert", "tfidf", "rrf", "char", "features", "full")


def selective(a, threshold):
    accepted = np.isfinite(a["margin"]) & (a["margin"] >= threshold)
    correct = a["r"] == 1
    n = int(accepted.sum())
    false = int((accepted & ~correct).sum())
    return dict(
        n_queries=len(accepted),
        accepted=n,
        correct=int((accepted & correct).sum()),
        false_suggestions=false,
        refused=int((~accepted).sum()),
        coverage=float(accepted.mean()),
        precision=float(correct[accepted].mean()) if n else None,
        refusal_rate=float((~accepted).mean()),
        false_suggestion_rate=false / len(accepted),
        false_among_suggestions=false / n if n else None,
    )


def choose_threshold(a, target_precision=0.95, min_accepted=20):
    feasible = []
    for t in np.unique(a["margin"][np.isfinite(a["margin"])]):
        result = selective(a, float(t))
        if (
            result["accepted"] >= min_accepted
            and result["precision"] >= target_precision
        ):
            feasible.append((float(t), result))
    return (
        max(feasible, key=lambda x: x[1]["coverage"])[0] if feasible else float("inf")
    )


def baseline_predictions(a, j):
    return dict(
        r=a["base"][:, j],
        margin=a["base_score"][:, j],
        pred_entity_code=a["base_top"][:, j],
    )


def paired_bootstrap(predictions, split, out, n_boot=10000):
    """Одинаковые resampled query indices для обоих методов и обеих метрик."""
    n = len(predictions["full"]["r"])
    if any(len(a["r"]) != n for a in predictions.values()):
        raise ValueError("Непарные запросы")
    methods = list(METHODS)
    # Для first-second в строке CI всегда относится к явно подписанному направлению.
    pairs = [(a, b) for a, b in combinations(methods, 2)]
    values = {}
    for name in methods:
        ranks = predictions[name]["r"]
        values[name] = (
            np.divide(1.0, ranks, out=np.zeros(n, float), where=ranks > 0),
            (ranks == 1).astype(float),
        )
    draws = {(a, b, m): [] for a, b in pairs for m in (0, 1)}
    rng = np.random.default_rng(SEED)
    for start in range(0, n_boot, 250):
        ix = rng.integers(0, n, size=(min(250, n_boot - start), n))
        for a, b in pairs:
            for m in (0, 1):
                delta = values[a][m] - values[b][m]
                draws[a, b, m].append(delta[ix].mean(axis=1))
    rows = []
    for a, b in pairs:
        for m, label in ((0, "MRR@50"), (1, "Recall@1")):
            delta = values[a][m] - values[b][m]
            samples = np.concatenate(draws[a, b, m])
            lo, hi = np.quantile(samples, [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    first=a,
                    second=b,
                    metric=label,
                    difference=float(delta.mean()),
                    ci_lower=float(lo),
                    ci_upper=float(hi),
                    n_queries=n,
                    n_boot=n_boot,
                    seed=SEED,
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(Path(out) / f"paired_bootstrap_{split}.csv", index=False)
    return frame


def evaluate_split(split, models, dataset, sets, batch_size, thresholds, out):
    a = sets[split]
    predictions = {
        name: baseline_predictions(a, j) for j, name in enumerate(METHODS[:3])
    }
    rows = []
    for mode, model in models.items():
        metrics, pred = evaluate(model, dataset, batch_size)
        predictions[mode] = pred
        rows.append(
            dict(
                split=split,
                model=mode,
                **{**metrics, **selective(pred, thresholds[mode])},
            )
        )
    for name in METHODS[:3]:
        pred = predictions[name]
        r = pred["r"]
        found = r > 0
        rows.append(
            dict(
                split=split,
                model=name,
                **{**rank_metrics(r), **selective(pred, thresholds[name])},
                retrieval_ceiling=float(found.mean()),
                conditional_recall1=float(np.mean(r[found] == 1))
                if found.any()
                else None,
                hybrid_retrieval_ms_mean=float(a["retrieval_ms"].mean()),
            )
        )
    arrays = {"q": a["q"]}
    for name, pred in predictions.items():
        for key, value in pred.items():
            arrays[name + "_" + key] = value
    np.savez_compressed(Path(out) / f"per_query_{split}.npz", **arrays)
    return rows, predictions


def thresholds_from_validation(models, dataset, a, batch_size, out):
    predictions = {
        name: baseline_predictions(a, j) for j, name in enumerate(METHODS[:3])
    }
    for name, model in models.items():
        _, predictions[name] = evaluate(model, dataset, batch_size)
    thresholds = {name: choose_threshold(pred) for name, pred in predictions.items()}
    atomic_json(
        Path(out) / "thresholds.json",
        {name: (t if np.isfinite(t) else None) for name, t in thresholds.items()},
    )
    curve = []
    for name, pred in predictions.items():
        for t in np.unique(pred["margin"][np.isfinite(pred["margin"])]):
            curve.append(
                dict(model=name, threshold=float(t), **selective(pred, float(t)))
            )
    pd.DataFrame(curve).to_csv(
        Path(out) / "validation_precision_coverage.csv", index=False
    )
    return thresholds


def error_analysis(frames, sets, predictions_by_split, out):
    rows = []
    for split in ("val", "test"):
        d = frames[split]
        a = sets[split]
        for mode in ("char", "features", "full"):
            pred = predictions_by_split[split][mode]
            for i, q in enumerate(a["q"]):
                pos = int(pred["pred"][i])
                c = int(a["c"][i, pos])
                truth_in_pool = bool(a["y"][i] < a["c"].shape[1])
                same_group = c >= 0 and d.group.iloc[c] == d.group.iloc[q]
                if pred["r"][i] == 1:
                    category = "correct_top1"
                elif not truth_in_pool:
                    category = "retrieval_miss_known_registry_entity"
                elif same_group:
                    category = "rerank_related_different_id"
                else:
                    category = "rerank_other_entity"
                name = d.name.iloc[q]
                case_type = (
                    "research_code"
                    if re.fullmatch(r"[a-z]{1,10}\d+[a-z]?", name)
                    else ("non_ascii" if not name.isascii() else "other_name")
                )
                rows.append(
                    dict(
                        split=split,
                        model=mode,
                        query_index=int(q),
                        query=name,
                        true_id=d.mol.iloc[q],
                        top_alias=d.name.iloc[c] if c >= 0 else "",
                        top_id=d.mol.iloc[c] if c >= 0 else "",
                        rank=int(pred["r"][i]),
                        truth_in_pool=truth_in_pool,
                        registry_entity_present=True,
                        top_related_different_id=bool(
                            same_group and (c < 0 or d.mol.iloc[c] != d.mol.iloc[q])
                        ),
                        category=category,
                        case_type=case_type,
                        margin=float(pred["margin"][i]),
                    )
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(Path(out) / "query_error_analysis.csv", index=False)
    grouped = (
        frame.groupby(["split", "model", "category", "case_type"])
        .size()
        .rename("queries")
        .reset_index()
    )
    grouped.to_csv(Path(out) / "error_categories.csv", index=False)
    return frame, grouped
