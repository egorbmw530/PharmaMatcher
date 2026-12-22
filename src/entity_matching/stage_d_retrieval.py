"""Validation-only эксперименты D. Существующий checkpoint не меняется."""

import time

import numpy as np
import pandas as pd
import torch

from .integrity import normalize_name
from .retrieval import ranks
from .retrieval_diagnostics import candidate_features

POLICIES = (
    ("rrf50", 50, False),
    ("rrf100", 100, False),
    ("rrf200", 200, False),
    ("union25", 25, True),
    ("union50", 50, True),
    ("union100", 100, True),
)
REPRESENTATIVES = ("rrf", "sapbert_pca", "tfidf", "multi_max", "multi_mean")


def candidate_pool(result, k, union):
    channels = result["codes_by_k"][k]
    if not union:
        return channels["rrf"]
    # Порядок по RRF на объединении, без потери независимых top-k сущностей.
    scores = {}
    for method in ("sapbert_pca", "tfidf"):
        for rank, code in enumerate(channels[method]):
            scores[int(code)] = scores.get(int(code), 0.0) + 1 / (61 + rank)
    return np.array(sorted(scores, key=lambda code: (-scores[code], code)), dtype=int)


def representative_rows(retriever, result, codes, representative):
    if representative in ("rrf", "sapbert_pca", "tfidf"):
        return result["alias_best"][representative][codes], np.arange(len(codes))
    # Максимум три query-dependent alias на entity; скрытые имена имеют -inf.
    ar = 1 / (60 + ranks(result["ds"])) + 1 / (60 + ranks(result["ts"]))
    ar[~np.isfinite(result["ds"])] = -np.inf
    selected = set(map(int, codes))
    grouped = {int(c): [] for c in codes}
    for row in np.argsort(-ar, kind="stable"):
        code = int(retriever.codes[row])
        if code in selected and len(grouped[code]) < 3 and np.isfinite(ar[row]):
            grouped[code].append(int(row))
    rows, owners = [], []
    for i, code in enumerate(codes):
        rows.extend(grouped[int(code)])
        owners.extend([i] * len(grouped[int(code)]))
    return np.array(rows, dtype=int), np.array(owners, dtype=int)


def rank_pool(matcher, name, result, codes, representative):
    started = time.perf_counter()
    rows, owners = representative_rows(matcher.retriever, result, codes, representative)
    if not len(rows):
        return dict(
            order=np.array([], int),
            margin=-np.inf,
            seconds=time.perf_counter() - started,
            alias_count=0,
        )
    x = matcher.scaler.transform(
        candidate_features(matcher.retriever, name, result, rows)
    ).astype(np.float32)
    qd = torch.from_numpy(result["query_dense"][None])
    cd = torch.from_numpy(matcher.retriever.index["dense"][rows][None])
    with torch.inference_mode():
        logits = matcher.model(
            torch.zeros(1, 1, dtype=torch.long),
            torch.zeros(1, len(rows), 1, dtype=torch.long),
            qd,
            cd,
            torch.from_numpy(x[None]),
            torch.ones(1, len(rows), dtype=torch.bool),
        )[0].numpy()
    scores = np.full(len(codes), -np.inf)
    if representative == "multi_mean":
        scores = np.bincount(
            owners, weights=logits[:-1], minlength=len(codes)
        ) / np.bincount(owners, minlength=len(codes))
    else:
        np.maximum.at(scores, owners, logits[:-1])
    order = np.argsort(-scores, kind="stable")
    return dict(
        order=order,
        margin=float(scores[order[0]] - logits[-1]),
        seconds=time.perf_counter() - started,
        alias_count=len(rows),
    )


def summarize(frame):
    output = []
    for (scenario, policy, representative), g in frame.groupby(
        ["scenario", "policy", "representative"]
    ):
        known = g[g.scenario != "withheld_entity"]
        n = len(g)
        accepted = g[g.suggested]
        r = known["rank"].to_numpy()
        item = dict(
            scenario=scenario,
            policy=policy,
            representative=representative,
            n_queries=n,
            labeled_present_queries=len(known),
            retrieval_ceiling=float(known.truth_in_pool.mean()) if len(known) else None,
            suggestions=len(accepted),
            precision=float(accepted.correct.mean()) if len(accepted) else None,
            coverage=len(accepted) / n,
            false_suggestions=int((~accepted.correct).sum()),
            refusal_rate=1 - len(accepted) / n,
            mean_candidates=float(g.n_candidates.mean()),
            min_candidates=int(g.n_candidates.min()),
            max_candidates=int(g.n_candidates.max()),
            mean_margin=float(g.margin.mean()),
            margin_p95=float(g.margin.quantile(0.95)),
            mrr=float(np.mean(np.divide(1.0, r, out=np.zeros(len(r)), where=r > 0)))
            if len(r)
            else None,
            mean_warm_pipeline_ms=float(g.pipeline_ms.mean()),
            p95_warm_pipeline_ms=float(g.pipeline_ms.quantile(0.95)),
            mean_rerank_ms=float(g.rerank_ms.mean()),
            peak_rss_bytes=int(g.peak_rss_bytes.max()),
        )
        for k in (1, 5, 10, 50, 100, 200):
            item[f"Recall@{k}"] = float(np.mean((r > 0) & (r <= k))) if len(r) else None
        output.append(item)
    return pd.DataFrame(output)


def experiment(matcher, queries, out, monitor, withheld_limit=50):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    removed = {q["target"] for q in queries[:withheld_limit]}
    for scenario in ("hidden_alias", "withheld_entity"):
        cases = queries if scenario == "hidden_alias" else queries[:withheld_limit]
        for qi, q in enumerate(cases):
            name = normalize_name(q["name"])
            result = matcher.retriever.search(
                name,
                ks=(25, 50, 100, 200),
                exclude_normalized=True,
                excluded_entities=removed if scenario == "withheld_entity" else (),
            )
            for policy, k, union in POLICIES:
                codes = candidate_pool(result, k, union)
                ids = matcher.retriever.entities[codes].tolist()
                retrieval_rank = ids.index(q["target"]) + 1 if q["target"] in ids else 0
                for representative in REPRESENTATIVES:
                    ranked = rank_pool(matcher, name, result, codes, representative)
                    ordered = [ids[i] for i in ranked["order"]]
                    rank = (
                        ordered.index(q["target"]) + 1 if q["target"] in ordered else 0
                    )
                    # Диагностика замороженного B-порога. Не внедряет новую policy.
                    accepted = ranked["margin"] >= matcher.threshold
                    rows.append(
                        dict(
                            query_id=q["query_id"],
                            scenario=scenario,
                            policy=policy,
                            representative=representative,
                            n_candidates=len(codes),
                            n_scored_aliases=ranked["alias_count"],
                            truth_in_pool=retrieval_rank > 0,
                            retrieval_rank=retrieval_rank,
                            rank=rank,
                            proposed_id=ordered[0] if ordered else None,
                            correct=bool(rank == 1),
                            suggested=accepted,
                            margin=ranked["margin"],
                            rerank_ms=ranked["seconds"] * 1000,
                            pipeline_ms=(
                                result["timing"]["total_seconds"] + ranked["seconds"]
                            )
                            * 1000,
                            peak_rss_bytes=monitor.peak,
                        )
                    )
            if qi % 50 == 0:
                pd.DataFrame(rows).to_csv(
                    out / "retrieval_per_query.partial.csv", index=False
                )
                print("D1", scenario, qi + 1, "/", len(cases), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "retrieval_per_query.csv", index=False)
    metrics = summarize(frame)
    metrics.to_csv(out / "retrieval_metrics.csv", index=False)
    retrieval = frame[frame.representative.eq("rrf")].copy()
    retrieval["rank"] = retrieval.retrieval_rank
    summarize(retrieval).to_csv(out / "retrieval_only_metrics.csv", index=False)
    return metrics
