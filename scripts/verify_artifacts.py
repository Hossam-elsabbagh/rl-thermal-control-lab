import argparse
import csv
import json
from itertools import groupby, product
from math import isclose
from zipfile import ZipFile

import pandas as pd

from environment.scenarios import ROOT, SPLITS, read_split
from scripts.evaluation import BASELINES, summarize
from scripts.experiments import default_split, sha256
from scripts.train import VARIANTS, load_record, settings


def check_training(mode):
    expected = settings()["seeds"] if mode == "full" else settings()["seeds"][:1]
    for variant in VARIANTS:
        for seed in expected:
            run = ROOT / "models" / mode / variant / f"seed_{seed}"
            record = load_record(run)
            assert record["variant"] == variant and record["seed"] == seed
            assert record["complete"] and record["steps"] == settings()[f"{mode}_steps"]
            if mode == "full":
                assert record["environments"] == settings()["environments"]["full"]
            values = [json.loads(line) for line in (run / "validation.jsonl").read_text().splitlines()]
            assert [item["steps"] for item in values] == sorted({item["steps"] for item in values})
            best = min(values, key=lambda item: item["key"])
            assert record["best"] == f"steps_{best['steps']:07d}"
            policy_path = run / record["best"] / "policy.zip"
            with ZipFile(policy_path) as checkpoint:
                params = json.loads(checkpoint.read("data"))
            cfg = settings()
            for name in ("learning_rate", "batch_size", "n_epochs", "gamma", "gae_lambda",
                         "ent_coef", "vf_coef", "max_grad_norm", "policy_kwargs"):
                assert params[name] == cfg["ppo"][name], name
            assert params["n_steps"] * params["n_envs"] == cfg["ppo"]["n_steps"]
            assert (run / record["best"] / "normalization.pkl").is_file()
            event_files = list((run / "tensorboard").rglob("events.*"))
            assert event_files
            tags = (b"train/policy_gradient_loss", b"train/value_loss", b"train/entropy_loss")
            blobs = [p.read_bytes() for p in event_files]
            assert all(any(tag in blob for blob in blobs) for tag in tags)
    print(f"Verified budgets, selection, checkpoint pairs and TensorBoard losses for {len(expected) * len(VARIANTS)} {mode} runs.")


NUMERIC = {"seconds", "duration_s", "applied", "temperature", "target", "outside_s", "severity",
           "cumulative_kwh", "electrical_w", "reward"}
BOOLEAN = {"violation", "safety_override", "terminated", "truncated"}


def verify_trace(path, split, lookup, scenario_configs):
    audited = set()
    with path.open(newline="", encoding="utf-8") as handle:
        for (identifier, safety), block in groupby(csv.DictReader(handle),
                                                  key=lambda row: (row["scenario"], row["supervised"])):
            rows = list(block)
            meta = rows[0]
            seed = int(meta["seed"]) if meta["seed"] else None
            episode_key = (identifier, safety == "True", meta["controller"], seed)
            assert episode_key not in audited, (path, episode_key)
            saved = lookup[episode_key]
            scenario = scenario_configs[identifier]
            for i, row in enumerate(rows):
                assert float(row["ambient"]) == scenario.ambient[i], (path, identifier, i, split)
                assert float(row["load_w"]) == scenario.load[i], (path, identifier, i, split)
                assert abs(float(row["applied"])) <= 1.0
                assert float(row["energy_kwh"]) >= 0
                for key in NUMERIC:
                    row[key] = float(row[key])
                for key in BOOLEAN:
                    row[key] = row[key] == "True"
            calculated = summarize(rows)
            for name in ("kwh", "mae", "rmse", "pct_safe", "minutes_outside", "variation",
                         "mode_changes", "fallback", "catastrophic", "successful"):
                assert isclose(calculated[name], saved[name], rel_tol=1e-10, abs_tol=1e-10), (path, identifier, name)
            audited.add(episode_key)
    return audited


def check_experiment(mode, study, *, root=None, split=None):
    root = root or ROOT / "results" / mode / study
    manifest = json.loads((root / "frozen.json").read_text())
    assert manifest["all_runs_complete"]
    assert manifest["mode"] == mode and manifest["study"] == study
    split = split or default_split(mode, study)
    assert manifest.get("split", split) == split
    assert manifest["scenario_file_sha256"] == sha256(ROOT / "data" / split / "synthetic.json")
    if "training_config_sha256" in manifest:
        assert manifest["training_config_sha256"] == sha256(ROOT / "config/training.json")
        assert manifest["training_config"] == settings()
    assert manifest["reward_weights"] == {key: vars(value) for key, value in VARIANTS.items()}
    for model in manifest["models"]:
        folder = ROOT / model["checkpoint"].replace("\\", "/")
        assert sha256(folder / "policy.zip") == model["model_hash"]
        assert sha256(folder / "normalization.pkl") == model["normalization_hash"]
    episodes = pd.read_csv(root / "episodes.csv")
    expected = {s.identifier: s for s in read_split(split)}
    seeds = settings()["seeds"] if mode == "full" else settings()["seeds"][:1]
    policies = list(product(VARIANTS, seeds)) if study == "ablation" else (
        [(name, None) for name in BASELINES] + [("PPO", seed) for seed in seeds]
    )
    required = {(scenario, safety, controller, seed)
                for scenario, safety, (controller, seed) in product(expected, (False, True), policies)}
    lookup = {(r["scenario"], r["supervised"], r["controller"], int(r["seed"]) if pd.notna(r["seed"]) else None): r
              for r in episodes.to_dict("records")}
    assert len(lookup) == len(episodes) and lookup.keys() == required
    audited = set()
    for path in sorted((root / "traces").glob("*.csv")):
        found = verify_trace(path, split, lookup, expected)
        assert audited.isdisjoint(found), path
        audited.update(found)
    assert audited == required
    print(f"{mode} {split} / {study}: verified {len(audited)} episode summaries against traces and frozen inputs.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    mode = parser.parse_args().mode
    seed_groups = [{s.seed for s in read_split(split)} for split in SPLITS]
    assert sum(len(group) for group in seed_groups) == len(set.union(*seed_groups))
    check_training(mode)
    for study in ("nominal", "robustness", "ablation"):
        check_experiment(mode, study)


if __name__ == "__main__":
    main()
