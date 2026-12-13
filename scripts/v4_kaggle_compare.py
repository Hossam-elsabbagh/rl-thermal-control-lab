"""Compare the short CPU run and Kaggle weights on exactly the same validation A days.

No search, training or holdout access. Run with --reference-only while the job is pending.
The optional --archive is the Kaggle notebook output ZIP. Import only explicitly named
artifacts. Never run source code or load optimizer state from the download.
"""
import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from environment.batch_v4 import Bank
from scripts.evidence_v3 import holm
from scripts.paired_statistics import signed_rank
from scripts.v4_data import MODELS, OUT, MANIFEST, ROOT, cases, sha, write
from scripts.v4_neural import Actor, METHODS, episode
from scripts.v4_train import CFG, evaluate


DEST = OUT / "kaggle"
RAW = DEST / "source"
WEIGHTS = MODELS / "kaggle"
SEEDS = CFG["search"]
DOMAINS = ("test", "randomized", "robustness", "ood")
METRICS = ["cost", "kwh", "mae", "outside", "success", "study", "catastrophic"]
KEY = ["domain", "method", "seed", "scenario"]
SOURCE = "https://www.kaggle.com/code/hossamnabil202202228/thermal-v4-dual-t4-training"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def import_archive(path):
    """Use basenames from an allowlist, with immutable weights and input CSVs."""
    files = {name: RAW / name for name in
             ("hardware.json", "split_manifest.json", "gpu_per_seed.csv", "worker_0.log", "worker_1.log")}
    for method in METHODS:
        for seed in SEEDS:
            tag = f"{method}_{seed}_512_34"
            for name in (tag+"_learning.csv", tag+"_development.csv",
                         f"{method}_{seed}_16_1_smoke_learning.csv"):
                files[name] = RAW / name
            files[tag+".pt"] = WEIGHTS / (tag+".pt")
    with ZipFile(path) as z:
        # Different vector math libraries can differ at the final binary digit.
        # Compare decoded arrays, then replay both sets of weights on the local bank.
        bundle = json.loads((OUT/"gpu_bundle.json").read_text())["source_sha256"]
        for name, digest in bundle.items():
            require(sha(z.read("thermal_v4/"+name).replace(b"\r\n",b"\n")) == digest,
                    f"Kaggle source drift: {name}")
        drift = {}
        for stage in ("train", "a"):
            name = f"data/test_{stage}_v4/cases.json.gz"
            local = json.loads(gzip.decompress((ROOT/name).read_bytes()))
            cloud = json.loads(gzip.decompress(z.read("thermal_v4/"+name)))
            require(len(local) == len(cloud), f"Scenario count mismatch: {stage}")
            max_diff = 0.
            for a, b in zip(local, cloud, strict=True):
                delta = np.max(abs(np.array(a.pop("ambient")) - np.array(b.pop("ambient"))))
                max_diff = max(float(delta), max_diff)
                require(a == b and delta < 1e-10, f"Input drift: {stage}")
            drift[stage] = dict(cases=len(local), ambient_max_abs_c=max_diff, other_fields_equal=True)
        for name, dest in files.items():
            matches = [p for p in z.infolist() if p.filename.endswith("/"+name) or p.filename == name]
            if name.endswith(".pt"):
                matches = [p for p in matches if "/neural/" in "/"+p.filename]
            require(len(matches) == 1 and matches[0].file_size < 2_000_000, f"Check output {name}")
            blob = z.read(matches[0])
            if dest.exists():
                require(dest.read_bytes() == blob, f"Refusing to replace {dest}")
            else:
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(blob)
    write(DEST/"archive.json", dict(source=SOURCE, sha256=sha(path.read_bytes()),
                                   source_files_verified=len(bundle), split_drift=drift,
                                   files={k: sha(p.read_bytes()) for k, p in files.items()}))


def validation():
    rows, groups = [], []
    for domain in DOMAINS:
        items = cases(domain, "a")
        rows.extend(items)
        groups.extend([domain]*len(items))
    ids = pd.DataFrame(dict(domain=groups, scenario=[c.identifier for c in rows],
                            kind=[c.kind for c in rows]))
    require(ids.scenario.is_unique, "Overlapping validation cases")
    return Bank(rows), ids


def check_cells(frame, scenarios):
    """Require a complete cross product before averaging. No implicit inner joins."""
    expected = pd.MultiIndex.from_product([METHODS, SEEDS, scenarios], names=KEY[1:])
    keys = frame.set_index(KEY[1:]).index
    require(keys.is_unique and keys.sort_values().equals(expected.sort_values()), "Unexpected validation keys")
    require(np.isfinite(frame[METRICS].to_numpy(float)).all(), "Non-finite metric")
    for metric in ("success", "study", "catastrophic"):
        require(frame[metric].isin([True, False]).all(), f"Bad values for {metric}")
    ok = ~frame.catastrophic.astype(bool) & (frame.outside <= 14.4)
    require((ok == frame.success).all() and ((ok & (frame.mae <= .8)) == frame.study).all(),
            "Success labels disagree with physical metrics")


def replay(run, bank, ids):
    """Inference only. Evaluate all four development domains in one vectorized pass."""
    gpu = run == "kaggle"
    data = RAW if gpu else OUT
    models = WEIGHTS if gpu else MODELS/"neural"
    lanes, updates = (512, 34) if gpu else (22, 8)
    archived, frames, training = [], [], []
    for method in METHODS:
        model = Actor(method == "recurrent").eval()
        for seed in SEEDS:
            tag = f"{method}_{seed}_{lanes}_{updates}"
            csv = pd.read_csv(data/(tag+"_development.csv"))
            curve = pd.read_csv(data/(tag+"_learning.csv"))
            smoke = pd.read_csv(data/f"{method}_{seed}_16_1_smoke_learning.csv")
            require(smoke.steps.sum() >= 4000 and list(curve["update"]) == list(range(1,updates+1)),
                    f"Incomplete training {tag}")
            for df in (curve, csv, smoke):
                require(df.method.eq(method).all() and df.seed.eq(seed).all(), f"Wrong run in {tag}")
            require(np.isfinite(curve.select_dtypes("number")).all().all(), f"Invalid learning curve {tag}")
            archived.append(csv)
            file = models/(tag+".pt")
            model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
            _, scores = episode(model, bank, np.arange(len(ids)),
                                lambda x: torch.as_tensor(x, dtype=torch.float32), method, False)
            frames.append(ids.assign(method=method, seed=seed, run=run, **scores))
            training.append(dict(run=run, method=method, seed=seed, updates=updates, lanes=lanes,
                                 steps=int(curve.steps.sum()), smoke_steps=int(smoke.steps.sum()),
                                 train_seconds=curve.seconds.iloc[-1], weight_sha256=sha(file.read_bytes())))
    archive = pd.concat(archived, ignore_index=True)
    check_cells(archive, ids.loc[ids.domain == "test", "scenario"])
    replayed = pd.concat(frames, ignore_index=True)
    check_cells(replayed, ids.scenario)
    common = replayed.query('domain == "test"').set_index(KEY[1:]).sort_index()[METRICS]
    native = archive.set_index(KEY[1:]).sort_index()[METRICS]
    require(common.index.equals(native.index), "Mismatched replay")
    report = (common.astype(float) - native.astype(float)).abs().groupby(level="method").max()
    report.to_csv(DEST/f"{run}_max_replay_difference.csv")
    native.reset_index().to_csv(DEST/f"{run}_native.csv", index=False)
    pd.DataFrame(training).to_csv(DEST/f"{run}_training.csv", index=False)
    replayed.to_csv(DEST/f"{run}_replay.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    return replayed


def references():
    """No refitting. Use the tariff settings from the original tuning run on all domains."""
    bank, ids = validation()
    cpu = replay("cpu", bank, ids)
    baseline = json.loads((OUT/"tariff_baselines.json").read_text())
    controls = []
    for label, spec in baseline.items():
        controls.append(evaluate(bank, "tariff", label, [spec["weights"]], [0], gains=spec["gains"]))
    # Use the archived selection runs with the same search seeds, never the final results.
    plans = json.loads((OUT/"selection.json").read_text())["recipes"]
    for task in ("tariff", "cross", "stress"):
        tag = plans[task]["selected"]
        params = json.loads((MODELS/(tag+".json")).read_text())
        require(params["seeds"] == SEEDS, f"Seed mismatch in {tag}")
        before = pd.read_csv(OUT/(tag+"_a.csv.gz")).set_index(["scenario","seed"]).sort_index()
        subset = Bank([c for c, d in zip(bank.cases, ids.domain, strict=True)
                       if d in CFG["evaluation"][task]])
        replayed = evaluate(subset, "tariff", params["name"], params["theta"], params["seeds"],
                            horizon=params["horizon"])
        now = replayed.set_index(["scenario","seed"]).sort_index()
        require(before.index.equals(now.index) and np.allclose(before[METRICS].to_numpy(float),
                now[METRICS].to_numpy(float), atol=1e-8, rtol=0), f"Policy drift in {tag}")
        controls.append(replayed.assign(controller="v4_"+task))
    base = pd.concat(controls, ignore_index=True).rename(columns={"controller":"method"})
    base = base.merge(ids, on=["scenario","kind"], how="left", validate="many_to_one")
    require(base.domain.notna().all(), "Unknown baseline scenario")
    base = base.assign(run="reference")
    base.to_csv(DEST/"controls.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    overview = pd.concat([base, cpu]).groupby(["domain","run","method"])[METRICS].mean()
    overview.to_csv(DEST/"before.csv")
    print(overview.loc["test"].round(4))


def paired(new, reference):
    """Cluster by scenario, holding the same seeds together across all comparisons."""
    a = new.groupby("scenario")[METRICS].mean().sort_index()
    b = reference.groupby("scenario")[METRICS].mean().sort_index()
    require(a.index.equals(b.index), "Scenario mismatch")
    delta = a - b
    samples = np.random.default_rng(446).integers(len(a), size=(10000, len(a)))
    for metric in METRICS:
        obs = delta[metric].to_numpy()
        low, high = np.percentile(obs[samples].mean(axis=1), [2.5, 97.5])
        mean = b[metric].mean()
        yield dict(metric=metric, scenarios=len(a), candidate=a[metric].mean(),
                   reference=mean, delta=obs.mean(), percent=100*obs.mean()/mean if mean else None,
                   low=low, high=high, **signed_rank(obs))


def summarize(frame):
    keys = ["domain", "run", "method"]
    per_seed = frame.groupby(keys+["seed"])[METRICS].mean()
    per_seed.to_csv(DEST/"per_seed.csv")
    by_kind = frame.groupby(keys+["kind"])
    by_kind[METRICS].mean().assign(episodes=by_kind.size()).to_csv(DEST/"stress_types.csv")
    overview = frame.groupby(keys)[METRICS].mean()
    for metric in ("success", "study", "cost", "mae"):
        groups = per_seed.groupby(keys)[metric]
        overview[metric+"_min"] = groups.min()
        overview[metric+"_max"] = groups.max()
    overview["wins"] = frame.groupby(keys).success.sum()
    overview["episodes"] = frame.groupby(keys).size()
    overview["shutdowns"] = frame.groupby(keys).catastrophic.sum()
    overview.to_csv(DEST/"summary.csv")
    diffs = []
    for domain, group in frame.groupby("domain"):
        structured = {"test":"v4_tariff", "robustness":"v4_stress"}.get(domain, "v4_cross")
        for method in METHODS:
            new = group[(group.run == "kaggle") & (group.method == method)]
            for label in ("cpu", "PID", structured, "Nominal MPC"):
                old = group[(group.run == "cpu") & (group.method == method)] if label == "cpu" else (
                    group[group.method == label])
                diffs.extend(dict(domain=domain, method=method, baseline=label, **r)
                             for r in paired(new, old))
    pairs = pd.DataFrame(diffs)
    pairs["holm"] = holm(pairs.p.tolist())
    pairs.to_csv(DEST/"paired.csv", index=False)
    changes = per_seed.xs("kaggle", level="run") - per_seed.xs("cpu", level="run")
    changes.to_csv(DEST/"seed_deltas.csv")
    print(overview.loc["test", METRICS].round(5).to_string())
    print(pairs.query("domain == 'test' and baseline == 'cpu' and metric == 'cost'").round(5).to_string(index=False))


def compare():
    archive = json.loads((DEST/"archive.json").read_text())
    for name, checksum in archive["files"].items():
        path = (WEIGHTS if name.endswith(".pt") else RAW) / name
        require(sha(path.read_bytes()) == checksum, f"Modified output: {name}")
    inputs = json.loads((RAW/"split_manifest.json").read_text())
    local = json.loads(MANIFEST.read_text())
    require(set(inputs) == {"test_a_v4", "test_train_v4"}, "Unexpected development splits")
    hardware = json.loads((RAW/"hardware.json").read_text())
    require(len(hardware["devices"]) == 2 and all("T4" in x for x in hardware["devices"]),
            "Unexpected Kaggle hardware")
    audit = {}
    for name, source in inputs.items():
        a, b = source["identities"], local[name]["identities"]
        require([x[0] for x in a] == [x[0] for x in b], f"Split mismatch: {name}")
        audit[name] = dict(cases=len(a), identical_hashes=sum(x == y for x,y in zip(a,b)))
    write(DEST/"inputs.json", dict(hardware=hardware, split_match=audit, source=SOURCE,
                                   evaluation="All models replayed on the Windows CPU, V4 validation A only."))
    references()
    bank, ids = validation()
    gpu = replay("kaggle", bank, ids)
    native = pd.read_csv(DEST/"kaggle_native.csv").groupby(["method", "seed"])[METRICS].mean()
    uploaded = pd.read_csv(RAW/"gpu_per_seed.csv").set_index(["method", "seed"]).sort_index()
    require(native.index.equals(uploaded.index) and np.allclose(native.to_numpy(float),
            uploaded[METRICS].to_numpy(float), rtol=0, atol=1e-8), "Kaggle summary mismatch")
    for label in ("cpu", "kaggle"):
        errors = pd.read_csv(DEST/f"{label}_max_replay_difference.csv")
        require((errors[["study","success","catastrophic"]] == 0).all().all(),
                f"Replay changed episode classification: {label}")
    cpu = pd.read_csv(DEST/"cpu_replay.csv.gz")
    controls = pd.read_csv(DEST/"controls.csv.gz")
    frame = pd.concat([cpu, gpu, controls], ignore_index=True)
    require(not frame.duplicated(KEY+["run"]).any(), "Duplicate replay results")
    summarize(frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True, parents=True)
    expected = json.loads((OUT/"gpu_bundle.json").read_text())["source_sha256"]
    for file, digest in expected.items():
        require(sha((ROOT/file).read_text(encoding="utf8").encode()) == digest, f"Source drift {file}")
    if args.archive:
        import_archive(args.archive)
    if args.reference_only:
        references()
    else:
        compare()


if __name__ == "__main__":
    main()
