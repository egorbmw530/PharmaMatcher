"""Глобальный retrieval: каналы, entity aggregation и K без подсказки query ID."""

import time

import numpy as np
import pandas as pd

from .integrity import normalize_name
from .preparation import unit
from .retrieval import PreparedIndex, ranks, features


class GlobalRetriever:
    def __init__(self, index):
        self.index = index
        self.frame = index["frame"]
        self.names = self.frame.name.to_numpy()
        self.codes, self.entities = pd.factorize(self.frame.mol, sort=True)
        self.prepared = PreparedIndex(self.names, self.codes)
        self.sparse_t = index["sparse"].T.tocsc()
        self.exact = {name: i for i, name in enumerate(self.names)}

    def vectors(self, name):
        name = normalize_name(name)
        raw = self.index["bank"].get([name])[0]
        dense = unit(self.index["pca"].transform(unit(raw[None])))[0]
        sparse = self.index["vectorizer"].transform([name])
        return raw, dense, sparse

    def search(
        self,
        name,
        ks=(50,),
        exclude_normalized=False,
        excluded_entities=(),
        vectors=None,
    ):
        begin = time.perf_counter()
        raw, dense, sparse = self.vectors(name) if vectors is None else vectors
        vector_seconds = time.perf_counter() - begin
        t = time.perf_counter()
        ds = dense @ self.index["dense"].T
        pca_seconds = time.perf_counter() - t
        t = time.perf_counter()
        raw_scores = raw @ self.index["raw"].T
        raw_seconds = time.perf_counter() - t
        t = time.perf_counter()
        ts = (sparse @ self.sparse_t).toarray().ravel()
        tf_seconds = time.perf_counter() - t
        hidden = np.zeros(len(self.names), bool)
        normalized = normalize_name(name)
        if exclude_normalized:
            hidden[self.prepared.normalized.get(normalized, [])] = True
        if excluded_entities:
            hidden |= self.frame.mol.isin(excluded_entities).to_numpy()
        ds[hidden] = raw_scores[hidden] = ts[hidden] = -np.inf
        t = time.perf_counter()
        channel_alias = {"sapbert_pca": ds, "sapbert768": raw_scores, "tfidf": ts}
        orders = {}
        scores = {}
        alias_best = {}
        alias_orders = {}
        aggregation_times = {}
        alias_sort_times = {}
        m = len(self.entities)
        for method, s in channel_alias.items():
            channel_start = time.perf_counter()
            entity_score = np.full(m, -np.inf)
            np.maximum.at(entity_score, self.codes, s)
            order = np.argsort(-entity_score, kind="stable")
            orders[method] = order[np.isfinite(entity_score[order])]
            scores[method] = entity_score
            valid = np.isfinite(s) & (s == entity_score[self.codes])
            ix = np.full(m, len(self.names), np.int64)
            np.minimum.at(ix, self.codes[valid], np.flatnonzero(valid))
            alias_best[method] = ix
            aggregation_times[method] = time.perf_counter() - channel_start
            sort_start = time.perf_counter()
            alias_order = np.argsort(-s, kind="stable")
            alias_orders[method] = alias_order[np.isfinite(s[alias_order])]
            alias_sort_times[method] = time.perf_counter() - sort_start
        rrf_start = time.perf_counter()
        ar = 1 / (60 + ranks(ds)) + 1 / (60 + ranks(ts))
        ar[hidden] = -np.inf
        best = np.full(m, -np.inf)
        np.maximum.at(best, self.codes, ar)
        ix = np.full(m, len(self.names), np.int64)
        valid = np.isfinite(ar) & (ar == best[self.codes])
        np.minimum.at(ix, self.codes[valid], np.flatnonzero(valid))
        alias_best["rrf"] = ix
        representative_seconds = time.perf_counter() - rrf_start
        result = {}
        exact_start = time.perf_counter()
        exact_row = self.exact.get(normalized)
        exact_codes = (
            np.array([self.codes[exact_row]], int)
            if exact_row is not None and not hidden[exact_row]
            else np.empty(0, int)
        )
        exact_seconds = time.perf_counter() - exact_start
        method_seconds = {}
        for k in ks:
            fusion_start = time.perf_counter()
            channels = {method: order[:k] for method, order in orders.items()}
            fusion = np.zeros(m)
            for method in ("sapbert_pca", "tfidf"):
                top = channels[method]
                fusion[top] += 1 / (61 + np.arange(len(top)))
            fused = np.argsort(-fusion, kind="stable")
            fused = fused[fusion[fused] > 0][:k]
            fusion_seconds = time.perf_counter() - fusion_start
            channels["rrf"] = fused
            channels["exact_dictionary"] = exact_codes
            channels["confirmed_dictionary_then_rrf"] = np.array(
                list(dict.fromkeys([*exact_codes, *fused])), int
            )[:k]
            for method, order in alias_orders.items():
                # Неправильная стратегия "сначала K имён": диагностируем потерю breadth.
                channels[method + "_naive_alias_topk"] = np.array(
                    list(dict.fromkeys(self.codes[order[:k]])), int
                )
            result[k] = {
                method: self.entities[codes].tolist()
                for method, codes in channels.items()
            }
            times = {
                method: similarity + aggregation_times[method]
                for method, similarity in [
                    ("sapbert_pca", pca_seconds),
                    ("sapbert768", raw_seconds),
                    ("tfidf", tf_seconds),
                ]
            }
            times["rrf"] = (
                times["sapbert_pca"]
                + times["tfidf"]
                + representative_seconds
                + fusion_seconds
            )
            times["exact_dictionary"] = exact_seconds
            times["confirmed_dictionary_then_rrf"] = times["rrf"] + exact_seconds
            for method in channel_alias:
                times[method + "_naive_alias_topk"] = (
                    times[method] + alias_sort_times[method]
                )
            method_seconds[k] = times
        aggregate_seconds = time.perf_counter() - t
        return dict(
            ranked=result,
            codes_by_k={
                k: {
                    method: np.array([self.entities.get_loc(e) for e in es])
                    for method, es in methods.items()
                }
                for k, methods in result.items()
            },
            alias_best=alias_best,
            ds=ds,
            ts=ts,
            query_dense=dense,
            query_raw=raw,
            method_seconds=method_seconds,
            timing=dict(
                vector_seconds=vector_seconds,
                sapbert_pca_seconds=pca_seconds,
                sapbert768_seconds=raw_seconds,
                tfidf_seconds=tf_seconds,
                aggregation_seconds=aggregate_seconds,
                total_seconds=time.perf_counter() - begin,
            ),
            index_present_entities=set(self.entities) - set(excluded_entities),
        )

    def rerank_inputs(self, result, k=50, representative="rrf"):
        entities = result["codes_by_k"][k]["rrf"]
        rows = result["alias_best"][representative][entities]
        return entities, rows


def candidate_features(retriever, name, result, rows):
    query_stats = None
    from .retrieval import lexical_stats

    query_stats = lexical_stats(normalize_name(name))
    return np.array(
        [
            features(
                normalize_name(name),
                retriever.names[row],
                result["ds"][row],
                result["ts"][row],
                query_stats,
                retriever.prepared.lexical[row],
            )
            for row in rows
        ],
        np.float32,
    )
