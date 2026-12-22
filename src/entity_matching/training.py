"""Listwise обучение с точным resume из середины эпохи, CPU SEED=567."""

import copy
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .integrity import SEED
from .models import listwise_loss
from .storage import ArtifactStore, digest_json, atomic_json


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)


def rng_state(generator):
    ns = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=dict(
            kind=ns[0],
            keys=torch.from_numpy(ns[1].astype(np.int64)),
            position=int(ns[2]),
            has_gauss=int(ns[3]),
            cached_gaussian=float(ns[4]),
        ),
        torch_cpu=torch.get_rng_state(),
        sampler=generator.get_state(),
    )


def restore_rng(state, generator):
    random.setstate(state["python"])
    ns = state["numpy"]
    np.random.set_state(
        (
            ns["kind"],
            ns["keys"].numpy().astype(np.uint32),
            ns["position"],
            ns["has_gauss"],
            ns["cached_gaussian"],
        )
    )
    torch.set_rng_state(state["torch_cpu"])
    generator.set_state(state["sampler"])


def rank_metrics(r):
    r = np.asarray(r)
    valid = r > 0
    result = {f"Recall@{k}": float(np.mean(valid & (r <= k))) for k in (1, 5, 10, 50)}
    result.update(
        n_queries=len(r),
        MRR=float(
            np.mean(np.divide(1.0, r, out=np.zeros(r.shape, float), where=valid))
        ),
    )
    return result


def evaluate(model, dataset, batch_size):
    model.eval()
    scores = []
    latency = []
    with torch.inference_mode():
        for start in range(0, len(dataset), batch_size):
            q, c, qd, cd, x, y, mask, valid = dataset.batch(
                torch.arange(start, min(start + batch_size, len(dataset)))
            )
            begin = time.perf_counter()
            scores.append(model(q, c, qd, cd, x, valid).numpy())
            latency.append((time.perf_counter() - begin) * 1000 / len(y))
    logits = np.concatenate(scores)
    y = dataset.y.numpy()
    k = logits.shape[1] - 1
    order = np.argsort(-logits[:, :k], axis=1, kind="stable")
    ranks = np.where(y < k, (order == y[:, None]).argmax(1) + 1, 0)
    pred = order[:, 0]
    margin = logits[np.arange(len(y)), pred] - logits[:, k]
    metrics = {
        **rank_metrics(ranks),
        "retrieval_ceiling": float(np.mean(y < k)),
        "conditional_recall1": float(np.mean(ranks[y < k] == 1))
        if np.any(y < k)
        else None,
        "rerank_ms_mean": float(np.mean(latency)),
        "none_accuracy": float(np.mean(np.argmax(logits, axis=1)[y == k] == k))
        if np.any(y == k)
        else None,
        "none_queries": int((y == k).sum()),
    }
    return metrics, dict(y=y, pred=pred, margin=margin, r=ranks, logits=logits)


class TrainingInterrupted(RuntimeError):
    """Контролируемая остановка теста после сохранённого optimizer step."""


def fit(
    mode,
    model_factory,
    train_data,
    val_data,
    config,
    input_fingerprint,
    out,
    checkpoint_every=25,
    stop_after_steps=None,
):
    """Resume не требует повторного sampling кандидатов или завершённых minibatch.

    Контрольные точки — каждые checkpoint_every шагов, при тестовой остановке и
    после каждой эпохи. При аварии повторяются только несохранённые шаги.
    """
    out = Path(out)
    store = ArtifactStore(out / "checkpoints")
    contract = dict(
        format=2, mode=mode, config=config, input_fingerprint=input_fingerprint
    )
    signature = digest_json(contract)
    seed_all()
    model = model_factory(mode)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    generator = torch.Generator().manual_seed(SEED)
    checkpoint_name = mode + "_last"
    state = dict(
        **contract,
        epoch=1,
        completed_epochs=0,
        next_batch=0,
        order=torch.empty(0, dtype=torch.long),
        total_loss=0.0,
        seen=0,
        history=[],
        best_mrr=-1.0,
        best_epoch=0,
        stale=0,
        best_model=None,
        optimizer_steps=0,
        finished=False,
        active_train_seconds=0.0,
    )
    if store.has(checkpoint_name):
        state = store.load_torch(checkpoint_name, signature)
        if {k: state.get(k) for k in contract} != contract:
            raise ValueError("Несовместимый checkpoint contract")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"], generator)
        print(
            mode,
            "RESUME epoch",
            state["epoch"],
            "next_batch",
            state["next_batch"],
            "steps",
            state["optimizer_steps"],
            flush=True,
        )

    def save():
        state.update(
            model=copy.deepcopy(model.state_dict()),
            optimizer=optimizer.state_dict(),
            rng=rng_state(generator),
        )
        store.save_torch(checkpoint_name, signature, state)
        pd.DataFrame(state["history"]).to_csv(out / f"{mode}_history.csv", index=False)
        atomic_json(
            out / f"{mode}_training_status.json",
            dict(
                epoch=state["epoch"],
                completed_epochs=state["completed_epochs"],
                next_batch=state["next_batch"],
                optimizer_steps=state["optimizer_steps"],
                best_epoch=state["best_epoch"],
                best_mrr=state["best_mrr"],
                stale=state["stale"],
                finished=state["finished"],
                active_train_seconds=state["active_train_seconds"],
                input_fingerprint=input_fingerprint,
                signature=signature,
            ),
        )

    while state["epoch"] <= config["epochs"] and not state["finished"]:
        if len(state["order"]) == 0:
            state["order"] = torch.randperm(len(train_data), generator=generator)
            state["next_batch"] = 0
            state["total_loss"] = 0.0
            state["seen"] = 0
            save()
        model.train()
        batch_size = config["batch"]
        batches = (len(train_data) + batch_size - 1) // batch_size
        for step in range(state["next_batch"], batches):
            before = time.perf_counter()
            ids = state["order"][step * batch_size : (step + 1) * batch_size]
            q, c, qd, cd, x, y, mask, valid = train_data.batch(ids)
            optimizer.zero_grad(set_to_none=True)
            logits = model(q, c, qd, cd, x, valid)
            loss = listwise_loss(logits, y, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            state["total_loss"] += loss.item() * len(y)
            state["seen"] += len(y)
            state["next_batch"] = step + 1
            state["optimizer_steps"] += 1
            state["active_train_seconds"] += time.perf_counter() - before
            should_stop = (
                stop_after_steps is not None
                and state["optimizer_steps"] >= stop_after_steps
            )
            if state["optimizer_steps"] % checkpoint_every == 0 or should_stop:
                save()
            if should_stop:
                raise TrainingInterrupted(
                    "Запрошена тестовая остановка после checkpoint"
                )
        val_start = time.perf_counter()
        metrics, _ = evaluate(model, val_data, batch_size)
        val_seconds = time.perf_counter() - val_start
        epoch = state["epoch"]
        state["history"].append(
            dict(
                epoch=epoch,
                loss=state["total_loss"] / state["seen"],
                active_train_seconds=state["active_train_seconds"],
                validation_seconds=val_seconds,
                **metrics,
            )
        )
        if metrics["MRR"] > state["best_mrr"] + 1e-6:
            state["best_mrr"] = metrics["MRR"]
            state["best_epoch"] = epoch
            state["stale"] = 0
            state["best_model"] = copy.deepcopy(model.state_dict())
        else:
            state["stale"] += 1
        state["completed_epochs"] = epoch
        state["epoch"] = epoch + 1
        state["next_batch"] = 0
        state["order"] = torch.empty(0, dtype=torch.long)
        state["finished"] = (
            state["stale"] >= config["patience"] or epoch >= config["epochs"]
        )
        save()
        print(
            mode,
            "epoch",
            epoch,
            "loss",
            round(state["history"][-1]["loss"], 5),
            "val MRR",
            round(metrics["MRR"], 5),
            "best",
            state["best_epoch"],
            "stale",
            state["stale"],
            "train sec",
            round(state["active_train_seconds"], 1),
            flush=True,
        )
    # Standalone best weights выводятся из того же транзакционного checkpoint.
    if state["best_model"] is None:
        raise ValueError("Нет завершённой эпохи")
    model.load_state_dict(state["best_model"])
    model.eval()
    tmp = out / f"{mode}_best.tmp"
    torch.save(state["best_model"], tmp)
    tmp.replace(out / f"{mode}_best.pt")
    return model, pd.DataFrame(state["history"]), state
