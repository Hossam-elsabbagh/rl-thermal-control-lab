"""Recompute release baseline numbers from the archived episode tables."""
import csv
import json
from statistics import mean, stdev

from environment.scenarios import ROOT


def load(path):
    with (ROOT / path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def snapshot():
    goal = load("results/goal_challenge/episodes.csv")
    nominal = load("results/full/nominal/episodes.csv")
    pairs = load("results/full/nominal/paired_savings.csv")
    groups = ("Thermostat", "PID", "PPO")
    goal_summary = {}
    nominal_summary = {}
    for controller in groups:
        rows = [row for row in goal if row["controller"] == controller]
        wins = [row for row in rows if row["goal_reached"] == "True"]
        goal_summary[controller] = {
            "episodes": len(rows), "wins": len(wins), "success_rate": len(wins) / len(rows),
            "mean_kwh": mean(float(row["kwh"]) for row in rows),
            "mean_minutes_to_goal_wins": mean(float(row["minutes_to_goal"]) for row in wins),
        }
        rows = [row for row in nominal if row["controller"] == controller]
        cases = {row["scenario"] for row in rows}
        case_kwh = [mean(float(row["kwh"]) for row in rows if row["scenario"] == case)
                    for case in sorted(cases)]
        nominal_summary[controller] = {
            "episodes": len(rows), "mean_kwh": mean(float(row["kwh"]) for row in rows),
            "scenario_mean_kwh_sd": stdev(case_kwh),
            "episodes_outside_band": sum(float(row["minutes_outside"]) > 0 for row in rows),
        }
    pid = [float(row["savings_pct"]) for row in pairs if row["baseline"] == "PID"]
    sensitivity = load("results/accuracy/sensitivity_summary.csv")
    return {
        "goal": goal_summary, "nominal": nominal_summary,
        "ppo_vs_pid_nominal": {"pair_count": len(pid), "mean_pct": mean(pid), "pair_sd_pct": stdev(pid)},
        "sensitivity": [{"supervised": row["supervised"] == "True", **{
            key: int(row[key]) for key in ("cases", "pairs", "pid_successes", "ppo_successes")
        }} for row in sensitivity],
    }


if __name__ == "__main__":
    output = ROOT / "results/v2/baseline_snapshot.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(snapshot(), indent=2) + "\n", encoding="utf-8")
