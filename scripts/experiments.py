import argparse
import hashlib
import json
from itertools import product

import pandas as pd
import torch

from controllers.ppo_controller import PPOController
from environment.scenarios import ROOT, read_split
from scripts.evaluation import BASELINES, savings, simulate, unattainable_minutes, write_csv
from scripts.train import VARIANTS, load_record, save_json, settings

METRICS = ["kwh", "mae", "rmse", "pct_safe", "minutes_outside", "max_deviation",
           "peak_w", "variation", "mode_changes", "fallback", "catastrophic", "successful"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(mode, study, allow_partial=False):
    variants = tuple(VARIANTS) if study == "ablation" else ("full_reward",)
    expected = settings()["seeds"] if mode == "full" else [settings()["seeds"][0]]
    frozen = []
    for variant, seed in product(variants, expected):
        directory = ROOT / "models" / mode / variant / f"seed_{seed}"
        if not (directory / "progress.json").exists():
            continue
        row = load_record(directory)
        source = directory / row["best"]
        row.update(checkpoint=source.relative_to(ROOT).as_posix(), model_hash=sha256(source / "policy.zip"),
                   normalization_hash=sha256(source / "normalization.pkl"))
        frozen.append(row)
    if not frozen:
        raise ValueError("No saved PPO runs are available.")
    complete = len(frozen) == len(expected) * len(variants) and all(r["complete"] for r in frozen)
    if study == "ablation":
        common = set.intersection(*(set(r["seed"] for r in frozen if r["variant"] == variant)
                                    for variant in variants))
        if not common:
            raise ValueError("Ablation needs at least one shared seed across the three rewards.")
        frozen = [r for r in frozen if r["seed"] in common]
        budgets = {(r["seed"], r["steps"]) for r in frozen}
        if len(budgets) != len(common):
            raise ValueError("Ablation requires matched budgets for every evaluated seed.")
    if not complete and not allow_partial:
        raise ValueError("Expected runs have not all finished. Use --allow-partial for a separate interim analysis.")
    return complete, frozen


def aggregates(data, output):
    keys = ["controller", "supervised", "kind"]
    # Average over independent policies within each case before measuring scenario spread.
    case_means = data.groupby([*keys, "scenario"])[METRICS].mean().reset_index()
    case_means.to_csv(output / "scenario_means.csv", index=False)
    case_means.groupby(keys)[METRICS].agg(["mean", "std", "count"]).to_csv(output / "scenario_variability.csv")
    rl = data[data["seed"].notna()]
    seed_means = rl.groupby([*keys, "seed"])[METRICS].mean().reset_index()
    seed_means.to_csv(output / "seed_means.csv", index=False)
    seed_means.groupby(keys)[METRICS].agg(["mean", "std", "count"]).to_csv(output / "seed_variability.csv")


def default_split(mode, study):
    if mode == "quick":
        return "smoke_robustness" if study == "robustness" else "smoke"
    return "robustness" if study == "robustness" else "test"


def run(mode, study, allow_partial=False, *, output=None, split=None):
    torch.set_num_threads(1)
    complete, frozen = freeze(mode, study, allow_partial)
    output = output or ROOT / "results" / mode / (study if complete else f"{study}_interim")
    output.mkdir(parents=True, exist_ok=True)
    params_path = ROOT / "results/metrics/baseline_parameters.json"
    params = json.loads(params_path.read_text(encoding="utf-8"))
    if split is None:
        split = default_split(mode, study)
    save_json(output / "frozen.json", {"mode": mode, "study": study, "split": split, "all_runs_complete": complete,
             "baseline_parameters": params, "models": frozen, "reward_weights": {k: vars(v) for k, v in VARIANTS.items()},
             "training_config": settings(), "training_config_sha256": sha256(ROOT / "config/training.json"),
             "scenario_file_sha256": sha256(ROOT / "data" / split / "synthetic.json"),
             "success_rule": "24 hours, MAE <= 0.8 C, <= 14.4 minutes outside"})
    scenarios = read_split(split)
    controllers = []
    if study != "ablation":
        controllers.extend((name, None, factory(**params[name])) for name, factory in BASELINES.items())
    controllers.extend(
        ("PPO" if study != "ablation" else row["variant"], row["seed"], PPOController.load(ROOT / row["checkpoint"]))
        for row in frozen
    )
    feasibility = {s.identifier: unattainable_minutes(s) for s in scenarios}
    results = []
    trace_paths = []
    for name, seed, controller in controllers:
        traces = []
        for supervised, scenario in product((False, True), scenarios):
            rows, metrics = simulate(controller, scenario, supervised)
            keys = dict(controller=name, seed=seed, supervised=supervised,
                        scenario=scenario.identifier, kind=scenario.kind)
            traces.extend(keys | row for row in rows)
            results.append(keys | {"unattainable_min": feasibility[scenario.identifier]} | metrics)
        trace_path = output / "traces" / f"{name}_{seed if seed is not None else 'baseline'}.csv"
        write_csv(trace_path, traces)
        trace_paths.append(trace_path)
    data = pd.DataFrame(results)
    data.to_csv(output / "episodes.csv", index=False)
    aggregates(data, output)
    if study != "ablation":
        baselines = {(r["scenario"], r["supervised"], r["controller"]): r for r in results if r["seed"] is None}
        comparisons = []
        for row in results:
            if row["controller"] == "PPO":
                for name in BASELINES:
                    baseline = baselines[row["scenario"], row["supervised"], name]
                    comparisons.append({
                        "scenario": row["scenario"], "kind": row["kind"], "supervised": row["supervised"],
                        "seed": row["seed"], "baseline": name, "baseline_kwh": baseline["kwh"], "ppo_kwh": row["kwh"],
                        "savings_pct": savings(baseline, row),
                    })
        write_csv(output / "paired_savings.csv", comparisons)
    print(f"{mode} {study}: {len(results)} episodes across {len(scenarios)} scenarios -> {output}", flush=True)
    return output, trace_paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--study", choices=("nominal", "robustness", "ablation"), default="nominal")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    from scripts.visualize import plot_study, plot_training

    output, traces = run(args.mode, args.study, args.allow_partial)
    plot_study(output, traces)
    plot_training(args.mode)


if __name__ == "__main__":
    main()
