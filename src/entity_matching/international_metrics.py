"""Query metrics and paired molecular-group bootstrap with explicit denominators."""

import numpy as np
import pandas as pd


def rank_of(target, candidates):
    return candidates.index(target) + 1 if target in candidates else 0


def group_bootstrap(values, groups, replicates=1000):
    unique, codes = np.unique(groups, return_inverse=True)
    n = len(unique)
    sums = np.bincount(codes, weights=values, minlength=n)
    counts = np.bincount(codes, minlength=n)
    draws = np.random.default_rng(567).integers(0, n, size=(replicates, n))
    statistics = sums[draws].sum(1) / counts[draws].sum(1)
    return np.quantile(statistics, [0.025, 0.975]).tolist()


def summarize_predictions(frame, replicates=1000):
    output = []
    for key, g in frame.groupby(
        ["index_variant", "scenario", "language", "method", "evidence_tier"],
        dropna=False,
    ):
        rank = g["rank"].to_numpy()
        hit = rank > 0
        rr = np.divide(1.0, rank, out=np.zeros(len(rank)), where=hit)
        accepted = g[g.suggested]
        is_open = g.scenario.iloc[0] == "withheld_entity"
        value = dict(
            zip(
                ["index_variant", "scenario", "language", "method", "evidence_tier"],
                key,
            )
        )
        value.update(
            n_queries=len(g),
            n_groups=g.group_id.nunique(),
            retrieval_ceiling=float(g.truth_in_pool.mean()),
            correct_target_missing_from_pool=int((~g.truth_in_pool).sum()),
            mrr=None if is_open else float(rr.mean()),
            conditional_recall1=float((rank[hit] == 1).mean())
            if hit.any() and not is_open
            else None,
            suggestions=len(accepted),
            precision=float(accepted.correct.mean()) if len(accepted) else None,
            coverage=len(accepted) / len(g),
            false_suggestion_rate=float((g.suggested & ~g.correct).mean()),
            false_suggestions=int((g.suggested & ~g.correct).sum()),
            refusal_rate=1 - len(accepted) / len(g),
            retrieval_ms=float(g.retrieval_ms.mean()),
            inference_ms=float(g.inference_ms.mean()),
            end_to_end_ms=float(g.end_to_end_ms.mean()),
            peak_rss_bytes=int(g.peak_rss_bytes.max()),
            mean_pool=float(g.pool_size.mean()),
        )
        for k in (1, 5, 10, 25, 50, 100, 200):
            value[f"Recall@{k}"] = (
                float(np.mean(hit & (rank <= k))) if not is_open else None
            )
        if not is_open:
            value["mrr_ci_low"], value["mrr_ci_high"] = group_bootstrap(
                rr, g.group_id.to_numpy(), replicates
            )
        output.append(value)
    return pd.DataFrame(output)


def paired_mrr(frame, baseline="rrf50", replicates=1000):
    output = []
    for key, g in frame[frame.scenario.ne("withheld_entity")].groupby(
        ["index_variant", "scenario", "language"]
    ):
        base = g[g.method.eq(baseline)][["query_id", "rank", "group_id"]].rename(
            columns={"rank": "baseline_rank"}
        )
        for method, current in g.groupby("method"):
            joined = current.merge(
                base, on=["query_id", "group_id"], validate="one_to_one"
            )

            def rr(r):
                return np.divide(1.0, r, out=np.zeros(len(r)), where=r > 0)

            delta = rr(joined["rank"].to_numpy()) - rr(joined.baseline_rank.to_numpy())
            low, high = group_bootstrap(delta, joined.group_id.to_numpy(), replicates)
            output.append(
                dict(
                    zip(["index_variant", "scenario", "language"], key),
                    method=method,
                    baseline=baseline,
                    n_queries=len(joined),
                    n_groups=joined.group_id.nunique(),
                    delta_mrr=float(delta.mean()),
                    ci_low=low,
                    ci_high=high,
                )
            )
    return pd.DataFrame(output)
