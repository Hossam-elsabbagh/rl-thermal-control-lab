"""Use the legacy 64 perturbations and report both success definitions."""
import argparse
import json
from itertools import product

import torch

from environment.scenarios import ROOT
from environment.tariff import load_tariff
from scripts.accuracy import parameter_cases
from scripts.evaluate_tariff import baselines, case_set, tune_feedforward
from scripts.evaluation import simulate, write_csv
from scripts.train import load_record
from scripts.train_tariff import TariffPolicy, run_path, settings_v2


def run(profile="randomized"):
    torch.set_num_threads(1)
    cases, _ = parameter_cases(64)
    policies = {}
    for seed in settings_v2()["seeds"]:
        path = run_path("ppo", seed, False, 24, profile)
        record = load_record(path)
        if not record["complete"]:
            raise ValueError(f"Incomplete sensitivity checkpoint: {path}")
        policies[seed] = TariffPolicy.load(path / record["best"])
    tariff = load_tariff()
    params = json.loads((ROOT / "results/metrics/baseline_parameters.json").read_text())
    gain = tune_feedforward(case_set("validation_v2" if profile == "randomized" else "validation", profile), tariff)
    rows = []
    for supervised, case in product((False, True), cases):
        conventional = baselines(case, params, tariff, gain)
        controllers = [(name, None, controller) for name, controller in conventional.items()] + [
            ("PPO", seed, controller) for seed, controller in policies.items()]
        for name, seed, controller in controllers:
            _, metrics = simulate(controller, case, supervised, task="tariff", forecast_steps=24)
            original = metrics["completed"] and metrics["mae"] <= .8 and metrics["minutes_outside"] <= 14.4
            rows.append({"case": case.identifier, "supervised": supervised, "controller": name, "seed": seed,
                         "study_rule_success": original, "tariff_rule_success": metrics["successful"], **metrics})
    directory = ROOT / "results/v2" / f"sensitivity_{profile}"
    write_csv(directory / "episodes.csv", rows)
    summaries = []
    for flag, name in dict.fromkeys((r["supervised"], r["controller"]) for r in rows):
        group = [r for r in rows if (r["supervised"], r["controller"]) == (flag, name)]
        duplicate = 1 if name == "PPO" else len(policies)
        summaries.append({"supervised": flag, "controller": name, "unique_runs": len(group),
                          "pair_budget": len(group) * duplicate,
                          "study_successes": sum(r["study_rule_success"] for r in group) * duplicate,
                          "tariff_successes": sum(r["tariff_rule_success"] for r in group) * duplicate})
    write_csv(directory / "summary.csv", summaries)
    print(f"Sensitivity checked {len(rows)} actual runs. Deterministic baselines are repeated only in paired counts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-profile", choices=("frozen", "randomized"), default="randomized")
    run(parser.parse_args().split_profile)
