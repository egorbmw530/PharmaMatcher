"""Доступные локальные эксперименты C; настройка только Validation, без обучения."""

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import psutil

from .integrity import SEED, load_frames, normalize_name
from .storage import ArtifactStore, atomic_json

KS = (10, 25, 50, 100, 200)
CHANNELS = (
    "sapbert_pca",
    "sapbert768",
    "tfidf",
    "rrf",
    "exact_dictionary",
    "confirmed_dictionary_then_rrf",
    "sapbert_pca_naive_alias_topk",
    "sapbert768_naive_alias_topk",
    "tfidf_naive_alias_topk",
)


def rank_of(target, candidates):
    return candidates.index(target) + 1 if target in candidates else 0


def summarize_rows(rows, group_columns):
    frame = pd.DataFrame(rows)
    output = []
    for key, g in frame.groupby(group_columns, dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        result = dict(zip(group_columns, key))
        r = g["rank"].to_numpy()
        hit = r > 0
        result.update(
            n_queries=len(g),
            retrieved=int(hit.sum()),
            recall=float(hit.mean()),
            mrr=float(np.mean(np.divide(1.0, r, out=np.zeros(len(r)), where=hit))),
            mean_distinct_entities=float(g.distinct_entities.mean()),
            mean_search_ms=float(g.search_ms.mean()),
            peak_rss_bytes=int(g.peak_rss_bytes.max()),
        )
        for k in (1, 5, 10, 50, 100, 200):
            result[f"Recall@{k}"] = float(np.mean(hit & (r <= k)))
        output.append(result)
    return pd.DataFrame(output)


def validation_diagnostics(root, matcher, out, monitor, limit=500, typo_limit=100):
    """Одни и те же 500 Validation запросов B; Test не используется для подбора K."""
    root, out = Path(root), Path(out)
    artifact = matcher.artifact_dir
    cache_fps = json.loads((artifact / "candidate_cache.json").read_text())
    store = ArtifactStore(root / "models/pharmamatcher/cache_v3/candidates")
    val = store.load_arrays("candidates_val_" + cache_fps["val"][:20], cache_fps["val"])
    frames, _ = load_frames(root)
    d = frames["val"]
    indices = val["q"][:limit]
    queries = [
        dict(query_id="val_" + str(int(i)), name=d.name.iloc[i], target=d.mol.iloc[i])
        for i in indices
    ]
    atomic_json(out / "validation_queries.json", queries)
    rows = []
    rerank = []
    channel_overlap = []
    process = psutil.Process()
    for scenario in ("full_reference", "hidden_alias"):
        start = time.perf_counter()
        for qi, q in enumerate(queries):
            result = matcher.retriever.search(
                q["name"], KS, exclude_normalized=scenario == "hidden_alias"
            )
            peak = getattr(
                process.memory_info(), "peak_wset", process.memory_info().rss
            )
            for k, methods in result["ranked"].items():
                for method in CHANNELS:
                    cs = methods[method]
                    # Измеренные зависимости канала, без времени других каналов/кодирования query.
                    ms = result["method_seconds"][k][method] * 1000
                    rows.append(
                        dict(
                            scenario=scenario,
                            query_id=q["query_id"],
                            method=method,
                            k=k,
                            rank=rank_of(q["target"], cs),
                            distinct_entities=len(cs),
                            search_ms=ms,
                            peak_rss_bytes=peak,
                        )
                    )
            if scenario == "hidden_alias":
                methods = result["ranked"][50]
                channel_overlap.append(
                    dict(
                        query_id=q["query_id"],
                        pca_hit=q["target"] in methods["sapbert_pca"],
                        raw768_hit=q["target"] in methods["sapbert768"],
                        tfidf_hit=q["target"] in methods["tfidf"],
                        rrf_hit=q["target"] in methods["rrf"],
                    )
                )
                for representative in ("rrf", "sapbert_pca", "tfidf"):
                    rank = matcher.rank(
                        q["name"], result, representative=representative
                    )
                    candidate_ids = matcher.retriever.entities[
                        rank["entity_codes"][rank["order"]]
                    ].tolist()
                    rerank.append(
                        dict(
                            query_id=q["query_id"],
                            representative=representative,
                            rank=rank_of(q["target"], candidate_ids),
                            truth_in_pool=q["target"] in methods["rrf"],
                            margin=rank["margin"],
                        )
                    )
            if qi % 100 == 0:
                print(
                    "Validation",
                    scenario,
                    qi + 1,
                    "/",
                    len(queries),
                    "sec",
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
    # Искусственные опечатки наследуют Validation. Не используем внешние имена для настройки.
    rng = np.random.default_rng(SEED)
    typos = []
    for q in queries[:typo_limit]:
        source = q["name"]
        position = int(rng.integers(0, len(source) + 1))
        changed = source[:position] + "x" + source[position:]
        while normalize_name(changed) in matcher.retriever.exact:
            changed += "x"
        typos.append(
            dict(
                **q,
                raw_query=changed,
                synthetic=True,
                mutation="insert_x",
                source_query=source,
            )
        )
    atomic_json(out / "typo_queries_frozen.json", typos)
    matcher.retriever.index["bank"].get([q["raw_query"] for q in typos])
    matcher.retriever.index["bank"].encoder.close()
    for qi, q in enumerate(typos):
        result = matcher.retriever.search(q["raw_query"], KS)
        for k, methods in result["ranked"].items():
            for method in CHANNELS:
                cs = methods[method]
                rows.append(
                    dict(
                        scenario="synthetic_typo_validation",
                        query_id=q["query_id"],
                        method=method,
                        k=k,
                        rank=rank_of(q["target"], cs),
                        distinct_entities=len(cs),
                        search_ms=result["method_seconds"][k][method] * 1000,
                        peak_rss_bytes=getattr(
                            process.memory_info(),
                            "peak_wset",
                            process.memory_info().rss,
                        ),
                    )
                )
    # Заведомое исключение entity из индекса: эксперимент отсутствующей истины, не неизвестности в мире.
    removed = set(q["target"] for q in queries[:50])
    withheld = []
    for q in queries[:50]:
        result = matcher.identify(
            q["name"],
            hidden_alias=True,
            excluded_entities=removed,
            allow_dictionary=False,
        )
        withheld.append(
            dict(
                query_id=q["query_id"],
                target=q["target"],
                scenario="withheld_validation_entity",
                truth_deliberately_excluded=True,
                status=result["status"],
                suggested=result["status"] == "suggested",
                proposed_id=result["candidates"][0]["entity_id"]
                if result["candidates"]
                else None,
                margin=result["score"],
            )
        )
    atomic_json(out / "withheld_entity_results.json", withheld)
    pd.DataFrame(withheld).to_csv(out / "withheld_entity_results.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "retrieval_per_query.csv", index=False)
    summary = summarize_rows(rows, ["scenario", "method", "k"])
    summary.to_csv(out / "retrieval_metrics.csv", index=False)
    pd.DataFrame(rerank).to_csv(out / "alias_representative_reranking.csv", index=False)
    pd.DataFrame(channel_overlap).to_csv(out / "channel_overlap.csv", index=False)
    monitor.record()
    return summary


def external_scenarios(queries, entities, matcher, out):
    """Внешние источники не используются для настройки. Метрики только условно на crosswalk."""
    out = Path(out)
    by_entity = {e["entity_id"]: e for e in entities}
    queries = [dict(q) for q in queries]
    scenarios = []
    for q in queries:
        category = (
            "unconfirmed_alias"
            if q["explicitly_unconfirmed"]
            else (
                "salt_or_derivative"
                if q["derivative_claim"]
                else (
                    "cross_script_name"
                    if q["scripts"] != ["latin_or_code"]
                    else (
                        "development_code"
                        if re.fullmatch(r"[a-z]{1,10}\d+[a-z]?", q["normalized_name"])
                        else "other_external_name"
                    )
                )
            )
        )
        if category == "development_code" and not by_entity.get(q["entity_id"], {}).get(
            "provisional_reference_id"
        ):
            category = "unmapped_development_code_entity_unverified"
        for scenario in ("full_reference", "hidden_alias"):
            scenarios.append(
                dict(
                    query=q["raw_name"],
                    query_id=q["query_id"],
                    entity_id=q["entity_id"],
                    category=category,
                    scenario=scenario,
                    synthetic=False,
                    hidden_alias=scenario == "hidden_alias",
                )
            )
    # Явные safety fixtures отделены от реальных имён; японские названия не придумываются.
    ambiguous = sorted(matcher.ambiguous)
    synthetic = [
        dict(
            query=ambiguous[i],
            query_id="ambiguous_" + str(i),
            entity_id=None,
            category="ambiguous_alias",
            scenario="safety",
            synthetic=False,
            hidden_alias=False,
        )
        for i in range(min(10, len(ambiguous)))
    ]
    synthetic += [
        dict(
            query="ivonescimab + pembrolizumab",
            query_id="synthetic_combo_1",
            entity_id=None,
            category="synthetic_combination",
            scenario="safety",
            synthetic=True,
            hidden_alias=False,
        )
    ]
    scenarios += synthetic
    atomic_json(out / "external_scenarios_frozen.json", scenarios)
    # Embeddings только новых названий; fallback encoder не используется.
    matcher.retriever.index["bank"].get(
        [q["query"] for q in scenarios if q["category"] != "synthetic_combination"]
    )
    matcher.retriever.index["bank"].encoder.close()
    rows = []
    predictions = []
    for i, case in enumerate(scenarios):
        prediction = matcher.identify(case["query"], hidden_alias=case["hidden_alias"])
        entity = by_entity.get(case["entity_id"], {})
        target = entity.get("provisional_reference_id")
        independently_verified = False
        eligible = bool(target) and case["category"] not in (
            "unconfirmed_alias",
            "salt_or_derivative",
        )
        ids = [c["entity_id"] for c in prediction["candidates"]]
        prediction.update(
            query_id=case["query_id"],
            scenario=case["scenario"],
            category=case["category"],
            synthetic=case["synthetic"],
        )
        predictions.append(prediction)
        rows.append(
            dict(
                query_id=case["query_id"],
                scenario=case["scenario"],
                category=case["category"],
                query=case["query"],
                source_entity_id=case["entity_id"],
                provisional_target=target,
                gold_chembl_id=None,
                independently_verified=independently_verified,
                conditional_evaluable=eligible,
                status=prediction["status"],
                rank=rank_of(target, ids) if eligible else None,
                score=prediction.get("score"),
                proposed_id=ids[0] if ids else None,
                exposure_class=entity.get("exposure_class", "safety_case"),
                identity_confirmed=False,
                synthetic=case["synthetic"],
            )
        )
        if i % 25 == 0:
            print("External practical smoke", i + 1, "/", len(scenarios), flush=True)
    atomic_json(out / "external_predictions.json", predictions)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "external_query_results.csv", index=False)
    summary = []
    for (scenario, category), g in frame.groupby(["scenario", "category"]):
        labeled = g[g.conditional_evaluable]
        r = labeled["rank"].to_numpy(float)
        accepted = labeled[labeled.status == "suggested"]
        summary.append(
            dict(
                scenario=scenario,
                category=category,
                n_queries=len(g),
                conditional_labeled=len(labeled),
                gold_verified_count=0,
                suggestions=int(g.status.eq("suggested").sum()),
                conditional_recall1=float(np.mean(r == 1)) if len(r) else None,
                conditional_recall5=float(np.mean((r > 0) & (r <= 5)))
                if len(r)
                else None,
                conditional_recall50=float(np.mean(r > 0)) if len(r) else None,
                conditional_mrr_at50=float(
                    np.mean(np.divide(1.0, r, out=np.zeros(len(r)), where=r > 0))
                )
                if len(r)
                else None,
                conditional_precision=float(accepted["rank"].eq(1).mean())
                if len(accepted)
                else None,
                conditional_coverage=len(accepted) / len(labeled)
                if len(labeled)
                else None,
                conditional_false_suggestions=int(accepted["rank"].ne(1).sum()),
                refusal_rate=float(g.status.ne("suggested").mean()),
                warning="team_assertion_crosswalk_not_independent_gold",
            )
        )
    pd.DataFrame(summary).to_csv(out / "external_metrics_by_category.csv", index=False)
    return frame, pd.DataFrame(summary)


import re
