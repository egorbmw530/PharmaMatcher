"""E1 full CPU training with epoch checkpoints; EN/JA selection only."""

import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "2"
from collections import Counter
import argparse, copy, json, random, time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import psutil
import torch
from src.entity_matching.multilingual_v1 import MultilingualRanker
from src.entity_matching.multilingual_sampling import balanced_group_epoch
from src.entity_matching.e1_protocol import (
    script_profile,
    supervised_loss,
    rank_summary,
)
from src.entity_matching.integrity import sha256_file
from src.entity_matching.storage import atomic_json, digest_json
from src.entity_matching.resources import ResourceMonitor


def save(path, state):
    pending = path.with_suffix(".pending")
    torch.save(state, pending)
    pending.replace(path)


def load_data(config):
    data = ROOT / config["dataset"]
    m = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    for n, h in m["files"].items():
        if sha256_file(data / n) != h:
            raise ValueError("Corrupt input " + n)
    a = np.load(data / "candidate_features.npz")
    pools = json.loads((data / "pools.json").read_text(encoding="utf-8"))
    q = {
        r["record_id"]: r
        for r in map(
            json.loads, (data / "eligible_queries.jsonl").open(encoding="utf-8")
        )
    }
    # Extra Chinese cases are added only as raw names, never used in selection.
    q.update(
        {
            r["record_id"]: r
            for r in json.loads(
                (
                    ROOT
                    / "data/external/international_v2/processed/development_queries.json"
                ).read_text(encoding="utf-8")
            )
            if r["language"] == "zh"
        }
    )
    x = a["x"].copy()
    profiles = []
    for i, p in enumerate(pools):
        profile, route, kind = script_profile(q[p["query_id"]]["original_name"])
        x[i, :, 18:] = profile
        profiles.append(
            dict(
                query_id=p["query_id"],
                raw_name=q[p["query_id"]]["original_name"],
                route=route,
                script=kind,
            )
        )
    train = [
        i
        for i, p in enumerate(pools)
        if p["split"] == "train"
        and p["language"] in ("en", "ja")
        and a["supervision_mask"][i].any()
    ]
    dev = [
        i
        for i, p in enumerate(pools)
        if p["split"] == "development" and p["language"] in ("en", "ja")
    ]
    assert len(train) == 1067 and len(dev) == 645
    assert not {pools[i]["group"] for i in train} & {pools[i]["group"] for i in dev}
    protected = set(
        json.loads(
            (
                ROOT
                / "data/external/review/international_v1/coordinator/protected_reference_ids.json"
            ).read_text(encoding="utf-8")
        )
    )
    assert not {cid for i in train for cid in pools[i]["candidate_ids"]} & protected
    assert np.all(a["supervision_mask"] <= a["candidate_mask"]) and np.isfinite(x).all()
    values = x[train][a["candidate_mask"][train]]
    mean = values.mean(0)
    std = values.std(0).clip(1e-5)
    return dict(
        raw=x,
        x=torch.from_numpy((x - mean) / std),
        candidate=torch.from_numpy(a["candidate_mask"]),
        supervision=torch.from_numpy(a["supervision_mask"]),
        target=torch.from_numpy(a["target"]),
        pools=pools,
        profiles=profiles,
        train=train,
        dev=dev,
        mean=mean,
        std=std,
        manifest=m,
    )


def macro_metrics(model, d):
    result = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(d["dev"]), 64):
            ix = d["dev"][start : start + 64]
            logits = model(d["x"][ix], d["candidate"][ix]).numpy()
            ranks, _, _ = rank_summary(
                logits[:, :-1],
                d["target"][ix].numpy(),
                d["candidate"][ix].numpy(),
                logits[:, -1],
            )
            result.extend(
                (d["pools"][i]["language"], int(rank)) for i, rank in zip(ix, ranks)
            )
    output = {}
    for lang in ("en", "ja"):
        ranks = np.array([r for l, r in result if l == lang])
        output["mrr_" + lang] = float(
            np.where(ranks > 0, 1 / np.maximum(ranks, 1), 0).mean()
        )
        output["recall1_" + lang] = float((ranks == 1).mean())
    output["macro_mrr"] = (output["mrr_en"] + output["mrr_ja"]) / 2
    return output


def step(model, opt, d, indices, weights):
    model.train()
    opt.zero_grad(set_to_none=True)
    logits = model(d["x"][indices], d["candidate"][indices])
    loss = supervised_loss(
        logits,
        d["target"][indices],
        d["supervision"][indices],
        torch.tensor(weights, dtype=torch.float32),
    )
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
    opt.step()
    assert torch.isfinite(loss) and torch.isfinite(norm)
    return float(loss.detach()), float(norm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop-after-epoch", type=int)
    args = ap.parse_args()
    c = json.loads((ROOT / "configs/multilingual_e1.json").read_text(encoding="utf-8"))
    random.seed(567)
    np.random.seed(567)
    torch.manual_seed(567)
    torch.set_num_threads(c["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    report = ROOT / c["report"]
    out = ROOT / c["output"]
    out.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        raise FileExistsError("Completed training is immutable")
    contract = dict(
        config=c,
        dataset_sha256=sha256_file(ROOT / c["dataset"] / "manifest.json"),
        sources={
            n: sha256_file(ROOT / n)
            for n in (
                "scripts/train_e1.py",
                "src/entity_matching/multilingual_v1.py",
                "src/entity_matching/e1_protocol.py",
                "src/entity_matching/multilingual_sampling.py",
            )
        },
    )
    signature = digest_json(contract)
    if (out / "contract.json").exists():
        assert (
            json.loads((out / "contract.json").read_text(encoding="utf-8")) == contract
        ), "Incompatible training resume"
    else:
        atomic_json(out / "contract.json", contract)
    monitor = ResourceMonitor(report / "training_resources.json")
    prep = time.perf_counter()
    d = load_data(c)
    if psutil.virtual_memory().available < 512 * 1024**2:
        raise MemoryError("Need 512MiB headroom")
    np.savez(out / "preprocessing.npz", mean=d["mean"], std=d["std"])
    atomic_json(out / "script_profiles.json", d["profiles"])
    atomic_json(
        out / "model_config.json",
        dict(
            c,
            contract_signature=signature,
            scaler_fit_queries=len(d["train"]),
            script_from_raw=True,
        ),
    )
    atomic_json(
        report / "preflight.json",
        dict(
            preparation_seconds=time.perf_counter() - prep,
            available_ram_bytes=psutil.virtual_memory().available,
            python=sys.version,
            torch=torch.__version__,
            numpy=np.__version__,
            train_queries=len(d["train"]),
            development_queries=len(d["dev"]),
            chinese_in_selection=0,
            holdout_evaluations=0,
        ),
    )
    train_rows = [d["pools"][i] for i in d["train"]]
    resources = []
    for offset in c["batch_order_offsets"]:
        for mode in c["modes"]:
            folder = out / f"order_{offset}" / mode
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "complete.json").exists():
                resources.append(
                    json.loads((folder / "complete.json").read_text(encoding="utf-8"))
                )
                continue
            torch.manual_seed(567)
            model = MultilingualRanker(mode)
            opt = torch.optim.AdamW(
                model.parameters(),
                lr=c["learning_rate"],
                weight_decay=c["weight_decay"],
            )
            history = []
            epoch0 = 0
            best = -1.0
            stale = 0
            elapsed = 0.0
            resume_epoch = None
            if (folder / "last.pt").exists():
                state = torch.load(
                    folder / "last.pt", map_location="cpu", weights_only=True
                )
                assert state["signature"] == signature
                model.load_state_dict(state["model"])
                opt.load_state_dict(state["optimizer"])
                torch.set_rng_state(state["torch_rng"])
                random.setstate(state["python_rng"])
                np.random.set_state(
                    (
                        "MT19937",
                        np.array(state["numpy_rng"], dtype=np.uint32),
                        state["numpy_pos"],
                        state["numpy_gauss_flag"],
                        state["numpy_gauss"],
                    )
                )
                epoch0 = state["next_epoch"]
                history = state["history"]
                best = state["best"]
                stale = state["stale"]
                elapsed = state["elapsed"]
                resume_epoch = epoch0
                print("Resume", offset, mode, "epoch", epoch0 + 1, flush=True)
            start_run = time.perf_counter()
            for epoch in range(epoch0, c["epochs"]):
                if stale >= c["patience"]:
                    break
                started = time.perf_counter()
                positions, weights = balanced_group_epoch(train_rows, epoch + offset)
                indices = [d["train"][i] for i in positions]
                losses = []
                norms = []
                language_weight = {
                    lang: sum(
                        w
                        for i, w in zip(indices, weights)
                        if d["pools"][i]["language"] == lang
                    )
                    for lang in ("en", "ja")
                }
                assert abs(language_weight["en"] - language_weight["ja"]) < 1e-9
                for b in range(0, len(indices), c["batch_size"]):
                    ix = indices[b : b + c["batch_size"]]
                    w = weights[b : b + c["batch_size"]]
                    loss, norm = step(model, opt, d, ix, w)
                    losses.append((loss, sum(w)))
                    norms.append(norm)
                    if (
                        epoch == resume_epoch
                        and b == 0
                        and (folder / "resume_probe.pt").exists()
                    ):
                        expected = torch.load(
                            folder / "resume_probe.pt", weights_only=True
                        )
                        error = max(
                            float((v - expected[k]).abs().max())
                            for k, v in model.state_dict().items()
                        )
                        assert error == 0, error
                        atomic_json(
                            folder / "resume_verification.json",
                            dict(
                                first_step_max_parameter_error=error,
                                epoch=epoch + 1,
                                signature=signature,
                            ),
                        )
                metrics = macro_metrics(model, d)
                if metrics["macro_mrr"] > best + 1e-8:
                    best = metrics["macro_mrr"]
                    stale = 0
                    save(
                        folder / "best.pt",
                        dict(
                            model=model.state_dict(),
                            mode=mode,
                            epoch=epoch + 1,
                            metrics=metrics,
                            signature=signature,
                        ),
                    )
                else:
                    stale += 1
                group_weight = Counter()
                for i, w in zip(indices, weights):
                    group_weight[d["pools"][i]["group"]] += w
                assert all(abs(v - 1) < 1e-8 for v in group_weight.values())
                history.append(
                    dict(
                        order_offset=offset,
                        mode=mode,
                        epoch=epoch + 1,
                        train_loss=sum(l * w for l, w in losses)
                        / sum(w for _, w in losses),
                        gradient_norm_mean=float(np.mean(norms)),
                        gradient_norm_max=max(norms),
                        lr=opt.param_groups[0]["lr"],
                        seconds=time.perf_counter() - started,
                        train_queries=len(indices),
                        groups=len(group_weight),
                        weight_en=language_weight["en"],
                        weight_ja=language_weight["ja"],
                        group_weight_min=min(group_weight.values()),
                        group_weight_max=max(group_weight.values()),
                        **metrics,
                    )
                )
                rng = np.random.get_state()
                save(
                    folder / "last.pt",
                    dict(
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        torch_rng=torch.get_rng_state(),
                        python_rng=random.getstate(),
                        numpy_rng=rng[1].tolist(),
                        numpy_pos=rng[2],
                        numpy_gauss_flag=rng[3],
                        numpy_gauss=rng[4],
                        next_epoch=epoch + 1,
                        history=history,
                        best=best,
                        stale=stale,
                        elapsed=elapsed + time.perf_counter() - start_run,
                        signature=signature,
                    ),
                )
                pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
                print(
                    "E1",
                    offset,
                    mode,
                    "epoch",
                    epoch + 1,
                    "macro",
                    round(metrics["macro_mrr"], 4),
                    "EN",
                    round(metrics["mrr_en"], 4),
                    "JA",
                    round(metrics["mrr_ja"], 4),
                    flush=True,
                )
                if args.stop_after_epoch and epoch + 1 >= args.stop_after_epoch:
                    # Save uninterrupted next-step expectation on a private clone.
                    pos, w = balanced_group_epoch(train_rows, epoch + 1 + offset)
                    ix = [d["train"][i] for i in pos[: c["batch_size"]]]
                    probe = copy.deepcopy(model)
                    po = torch.optim.AdamW(
                        probe.parameters(),
                        lr=c["learning_rate"],
                        weight_decay=c["weight_decay"],
                    )
                    po.load_state_dict(copy.deepcopy(opt.state_dict()))
                    step(probe, po, d, ix, w[: c["batch_size"]])
                    save(folder / "resume_probe.pt", probe.state_dict())
                    monitor.close()
                    print("Controlled E1 stop", flush=True)
                    return
            best_state = torch.load(folder / "best.pt", weights_only=True)
            model.load_state_dict(best_state["model"])
            model.eval()
            with torch.inference_mode():
                ix = d["dev"][:16]
                expected = model(d["x"][ix], d["candidate"][ix])
                reloaded = MultilingualRanker(mode)
                reloaded.load_state_dict(best_state["model"])
                reloaded.eval()
                actual = reloaded(d["x"][ix], d["candidate"][ix])
                finite = torch.isfinite(expected)
                assert torch.equal(expected[finite], actual[finite])
            resource = dict(
                mode=mode,
                order_offset=offset,
                epochs=len(history),
                best_epoch=best_state["epoch"],
                metrics=best_state["metrics"],
                training_seconds=elapsed + time.perf_counter() - start_run,
                parameters=sum(p.numel() for p in model.parameters()),
                weights_bytes=(folder / "best.pt").stat().st_size,
                reload_error=0.0,
                peak_rss_bytes=psutil.Process().memory_info().rss,
            )
            atomic_json(folder / "complete.json", resource)
            resources.append(resource)
    atomic_json(
        out / "complete.json",
        dict(
            signature=signature,
            resources=resources,
            resource=monitor.close(),
            full_training=True,
            chinese_used_for_selection=False,
            holdout_evaluations=0,
        ),
    )
    pd.concat(
        [
            pd.read_csv(out / f"order_{r['order_offset']}" / r["mode"] / "history.csv")
            for r in resources
        ],
        ignore_index=True,
    ).to_csv(report / "training_histories.csv", index=False)
    print("E1 training complete", len(resources), "runs", flush=True)


if __name__ == "__main__":
    main()
