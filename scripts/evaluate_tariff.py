"""Evaluate tariff policies on identical scenarios and price schedules."""
import argparse
import json
from itertools import product

import numpy as np
import torch

from controllers.tariff import FeedForwardPID, TariffFeedback, ThermalMPC
from environment.scenarios import ROOT, default_plant, read_split
from environment.tariff import load_tariff
from scripts.evaluation import BASELINES, simulate, write_csv
from scripts.paired_statistics import paired_summary
from scripts.train import load_record
from scripts.train_tariff import TariffPolicy, run_path, selection, settings_v2


def case_set(split, profile):
    if profile == "randomized":
        from environment.scenarios_v2 import read_split_v2
        return read_split_v2(split)
    return read_split(split)


def tune_feedforward(validation, tariff):
    plant = default_plant()
    return min((.5, 1., 1.5), key=lambda gain: selection([
        simulate(FeedForwardPID(plant, tariff, gain), case, False, task="tariff", forecast_steps=24)[1]
        for case in validation
    ]))


def baselines(case, params, tariff, gain):
    target = case.plant.target
    return {name: TariffFeedback(factory(**params[name]), target) for name, factory in BASELINES.items()} | {
        "Feed-forward PID": FeedForwardPID(default_plant(), tariff, gain),
        "MPC (known plant)": ThermalMPC(case.plant, tariff),
    }


def run(algorithms, smoke=False, forecast=24, profile="frozen"):
    torch.set_num_threads(1)
    cfg = settings_v2()
    seeds = [11] if smoke else cfg["seeds"]
    policies = {}
    for algorithm, seed in product(algorithms, seeds):
        folder = run_path(algorithm, seed, smoke, forecast, profile)
        record = load_record(folder)
        assert record["complete"] and record["steps"] == cfg["smoke_steps" if smoke else "steps"]
        policies[(algorithm.upper(), seed)] = TariffPolicy.load(folder / record["best"])
    tariff = load_tariff()
    params = json.loads((ROOT / "results/metrics/baseline_parameters.json").read_text())
    validation = case_set("validation_v2" if profile == "randomized" else "validation", profile)
    gain = tune_feedforward(validation[:2] if smoke else validation, tariff)
    splits = ("test_v2", "test_ood") if profile == "randomized" else ("test", "robustness")
    suffix = "_".join((profile, str(forecast), *algorithms))
    name = "tariff_smoke" if smoke and suffix == "frozen_24_ppo" else (
        f"tariff_smoke_{suffix}" if smoke else f"tariff_{suffix}")
    output = ROOT / "results/v2" / name
    rows, samples, failures = [], [], []
    recorded_failures = set()
    for split, supervised in product(splits, (False, True)):
        cases = case_set(split, profile)
        if smoke:
            cases = cases[:2]
        for case in cases:
            controllers = {(name, None): ctrl for name, ctrl in baselines(case, params, tariff, gain).items()}
            controllers.update(policies)
            for (name, seed), controller in controllers.items():
                steps = forecast if seed is not None else 24
                trace, metrics = simulate(controller, case, supervised, task="tariff", forecast_steps=steps)
                tags = {"split": split, "scenario": case.identifier, "controller": name,
                        "seed": seed, "supervised": supervised}
                rows.append(tags | metrics)
                if case == cases[0] and (seed is None or seed == seeds[0]):
                    samples.extend(tags | row for row in trace)
                failure_key = (split, name)
                if not metrics["successful"] and failure_key not in recorded_failures:
                    recorded_failures.add(failure_key)
                    failures.extend(tags | row for row in trace)
        print(f"Evaluated {split}, supervision={supervised}, cases={len(cases)}", flush=True)
    write_csv(output / "episodes.csv", rows)
    write_csv(output / "example_traces.csv", samples)
    if failures:
        write_csv(output / "failure_traces.csv", failures)

    comparisons = []
    totals = []
    groups = dict.fromkeys((r["split"], r["supervised"]) for r in rows)
    for split, supervised in groups:
        group = [r for r in rows if (r["split"], r["supervised"]) == (split, supervised)]
        names = list(dict.fromkeys(r["controller"] for r in group))
        for controller in names:
            episodes = [r for r in group if r["controller"] == controller]
            totals.append({"split": split, "supervised": supervised, "controller": controller,
                           "episodes": len(episodes), "successes": sum(r["successful"] for r in episodes),
                           **{name: float(np.mean([r[name] for r in episodes]))
                              for name in ("cost", "kwh", "minutes_outside", "max_deviation")}})
        for baseline, algorithm in product([n for n in names if n.lower() not in algorithms], algorithms):
            reference = {r["scenario"]: r for r in group if r["controller"] == baseline}
            pairs = [(r["scenario"], r["seed"], reference[r["scenario"]], r)
                     for r in group if r["controller"] == algorithm.upper()]
            eligible = [p for p in pairs if p[2]["successful"] and p[3]["successful"]
                        and p[3]["minutes_outside"] <= p[2]["minutes_outside"] + 1e-8]
            for metric, subset in product(("cost", "kwh"), ("all", "eligible")):
                selected = pairs if subset == "all" else eligible
                positive = [(case, seed, {"percent": 100.}, {"percent": 100. * model[metric] / base[metric]})
                            for case, seed, base, model in selected if base[metric] > 0]
                comparisons.append({"split": split, "supervised": supervised, "baseline": baseline,
                                    "candidate": algorithm.upper(), "metric": metric, "subset": subset,
                                    "summary": paired_summary(selected, metric),
                                    "percent_savings_positive_baseline": paired_summary(positive, "percent")})
    write_csv(output / "controller_summary.csv", totals)
    (output / "paired_summary.json").write_text(json.dumps({
        "eligible_rule": "Both complete successfully and candidate outside minutes do not exceed the baseline.",
        "resamples": 10_000, "forecast_steps_for_models": forecast,
        "baseline_forecast_steps": 24, "feedforward_gain": gain, "comparisons": comparisons,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", action="append", choices=("ppo", "sac"))
    parser.add_argument("--forecast", type=int, choices=(12, 24), default=24)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--split-profile", choices=("frozen", "randomized"), default="frozen")
    args = parser.parse_args()
    run(args.algorithm or ["ppo"], args.smoke, args.forecast, args.split_profile)
