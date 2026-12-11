"""Test load shifting through trace repricing and controller response to changed tariffs."""
import argparse
import json
from dataclasses import dataclass
from statistics import mean

import matplotlib
import numpy as np
import torch

from controllers import PID
from controllers.tariff import TariffFeedback
from environment.scenarios import ROOT, default_plant, read_split
from environment.tariff import Tariff, load_tariff
from scripts.evaluation import write_csv
from scripts.evidence_v3 import holm
from scripts.paired_statistics import paired_summary
from scripts.tariff_report_v3 import selected
from scripts.train import load_record
from scripts.train_tariff import TariffPolicy, run_path, settings_v2
from scripts.train_tariff_v3 import tariff_episode

matplotlib.use("Agg")
from matplotlib import pyplot as plt


OUT = ROOT / "results/v3"


@dataclass(frozen=True)
class FixedObservationTariff(Tariff):
    policy_price_scale: float = 3.

    @property
    def price_scale(self):
        return self.policy_price_scale


def schedules():
    original = load_tariff()
    prices = np.asarray(original.hourly_prices)
    average = prices.mean()
    source = vars(original) | {"policy_price_scale": original.price_scale}
    return {key: FixedObservationTariff(**(source | {"hourly_prices": tuple(schedule)}))
            for key, schedule in {"real": prices, "flat": np.full(24, average),
                                  "steeper": average + 1.4 * (prices - average)}.items()}


def electricity_cost(rows, tariff):
    return sum(row["energy_kwh"] * tariff.price(row["step"] - 1) for row in rows)


def run(v3_control=False):
    torch.set_num_threads(1)
    params = json.loads((ROOT / "results/metrics/baseline_parameters.json").read_text())
    seeds = settings_v2()["seeds"]
    pid = TariffFeedback(PID(**params["PID"]), default_plant().target)
    controllers = [("PID", None, pid, {})]
    if v3_control:
        selection_path = OUT / "control_500000_selection.json"
        if not selection_path.is_file():
            raise ValueError("Complete validation selection for the v3 control family first.")
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        variant = selection["variant"]
        budget = selection["candidate_steps"]
        if tuple(selection["seeds"]) != tuple(seeds) or budget != 500_000:
            raise ValueError("The tariff mechanism replay requires the full-budget control selection.")
        _, policies = selected(True, budget, [variant], seeds)
        controllers.extend(("PPO", seed, policy, metadata["environment"])
                           for (_, seed), (policy, metadata) in policies.items())
        prefix = "control_500000_tariff_mechanism"
    else:
        variant = "archived_frozen_ppo"
        prefix = "tariff_mechanism"
        for seed in seeds:
            directory = run_path("ppo", seed, False, 24, "frozen")
            record = load_record(directory)
            if not record["complete"]:
                raise ValueError("A selected archival PPO checkpoint is incomplete.")
            controllers.append(("PPO", seed, TariffPolicy.load(directory / record["best"]), {}))
    tariffs = schedules()
    episodes = []
    show = {}
    cases = read_split("test")
    for label, seed, controller, environment in controllers:
        for case in cases:
            fixed_trace = None
            fixed_outside = None
            for schedule, tariff in tariffs.items():
                trace, metrics = tariff_episode(controller, case, environment, tariff=tariff)
                if schedule == "real":
                    fixed_trace = trace
                    fixed_outside = metrics['minutes_outside']
                episodes.append({"controller": label, "seed": seed, "scenario": case.identifier,
                                 "schedule": schedule, "cost": metrics["cost"],
                                 "fixed_real_action_repriced_cost": electricity_cost(fixed_trace, tariff),
                                 "kwh": metrics["kwh"], "minutes_outside": metrics["minutes_outside"],
                                 "fixed_real_minutes_outside": fixed_outside,
                                 "tariff_rule_success": metrics["successful"]})
                if schedule == "real" and case == cases[0] and seed in (None, seeds[0]):
                    show[label] = trace
    if v3_control:
        episodes = [{"selected_policy": variant, **row} for row in episodes]
    write_csv(OUT / f"{prefix}_episodes.csv", episodes)
    rows = []
    for name in tariffs:
        group = [r for r in episodes if r["schedule"] == name]
        pid_cost = {r["scenario"]: r for r in group if r["controller"] == "PID"}
        ppo_cost = [r for r in group if r["controller"] == "PPO"]
        pairs = [(r["scenario"], r["seed"], pid_cost[r["scenario"]], r) for r in ppo_cost]
        for metric in ("cost", "fixed_real_action_repriced_cost"):
            res = paired_summary(pairs, metric)
            pid_mean = mean(r[2][metric] for r in pairs)
            comfort_field = "minutes_outside" if metric == "cost" else "fixed_real_minutes_outside"
            rows.append({"schedule": name, "metric": metric, "scenarios": res["cases"], "pairs": res["pairs"],
                         "pid_mean": pid_mean, "ppo_mean": mean(r[3][metric] for r in pairs),
                         "pid_minus_ppo": res["difference"], "percent_saving": 100 * res["difference"] / pid_mean,
                         "ci95_low": res["ci95"][0], "ci95_high": res["ci95"][1],
                         "p_raw": res["wilcoxon"]["p"], "rank_biserial": res["wilcoxon"]["rank_biserial"],
                         "seed_min_saving": min(res["per_seed"].values()), "seed_max_saving": max(res["per_seed"].values()),
                         "ppo_minutes_outside": mean(row[comfort_field] for row in ppo_cost),
                         "pid_minutes_outside": mean(row[comfort_field] for row in pid_cost.values())})
    for row, adjusted in zip(rows, holm([row["p_raw"] for row in rows])):
        row["p_holm"] = adjusted
    if v3_control:
        rows = [{"selected_policy": variant, **row} for row in rows]
    write_csv(OUT / f"{prefix}_summary.csv", rows)
    plot(show, cases[0].identifier, seeds[0], OUT / f"{prefix}_day.png")
    print(f"Compared three tariffs on {len(cases)} archived cases and {len(seeds)} PPO seeds.")


def plot(traces, scenario, seed, destination):
    fig, (temperature, power, price) = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
    palette = {"PPO": "#1666b3", "PID": "#b5542d"}
    temperature.axhspan(20, 24, color="#90bfaa", alpha=.18)
    for label, trace in traces.items():
        hour = [r["seconds"] / 3600 for r in trace]
        temperature.plot(hour, [r["temperature"] for r in trace], color=palette[label], label=label)
        power.step(hour, [r["thermal_w"] / 1000 for r in trace], where="pre", color=palette[label], label=label)
    real = schedules()["real"]
    hours = np.arange(24)
    price.stairs(real.hourly_prices, np.arange(25), color="#333333")
    peak = hours[np.asarray(real.hourly_prices) == max(real.hourly_prices)]
    for ax in (temperature, power, price):
        ax.axvspan(peak[0], peak[-1] + 1, alpha=.1, color="#bd672e")
        ax.grid(alpha=.2)
    temperature.legend()
    temperature.set_ylabel("Indoor temperature (Â°C)")
    power.set_ylabel("HVAC thermal power (kW)")
    price.set_ylabel("Price per kWh")
    price.set_xlabel("Hour of simulated day")
    price.set_xlim(0, 24)
    fig.suptitle(f"Archived scenario {scenario}, PPO seed {seed}")
    fig.savefig(destination, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-control", action="store_true",
                        help="Replay the validation-selected full-budget v3 control family policy.")
    args = parser.parse_args()
    run(args.v3_control)