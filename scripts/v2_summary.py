"""Render measured v2 comparisons without filling missing studies."""
import csv
import json

import numpy as np

from environment.scenarios import ROOT
from scripts.evaluate_goal_v2 import summarize

OUTPUT = ROOT / "results/v2"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def metric(stat, percent=False):
    if stat["estimate"] is None:
        return "—"
    multiplier = 100 if percent else 1
    lower, upper = [x * multiplier for x in stat["ci95"]]
    suffix = "%" if percent else ""
    return f"{stat['estimate'] * multiplier:.2f}{suffix} [{lower:.2f}, {upper:.2f}]"


def goal_rows():
    source = read_csv(ROOT / "results/goal_challenge/episodes.csv")
    rng = np.random.default_rng(11)
    for name in ("Thermostat", "PID", "PPO"):
        for supervised in (False, True):
            rows = [{"scenario": row["scenario"], "success": row["goal_reached"] == "True",
                     "minutes_to_goal": float(row["minutes_to_goal"]) if row["minutes_to_goal"] else None,
                     "kwh": float(row["kwh"]), "minutes_outside": float(row["minutes_outside"]),
                     "violations": int(row["violation_count"])}
                    for row in source if row["controller"] == name and row["supervised"] == str(supervised)]
            yield "Legacy", name, supervised, summarize(rows, rng)
    path = OUTPUT / "goal_challenge/summary.json"
    if path.is_file():
        for row in json.loads(path.read_text()):
            if row["split"] == "test":
                yield "Fixed", row["controller"], row["supervised"], row


def main():
    lines = ["# Measured v2 results", "", "Rebuild with `python -m scripts.v2_summary`.",
             "", "## Goal test split", "",
             "Intervals use 10,000 scenario-cluster draws. Time to goal includes winners only.", "",
             "| Reward | Controller | Safety | Goal success | Minutes to goal | Electricity (kWh) |",
             "|---|---|---|---:|---:|---:|"]
    for regime, name, supervised, values in goal_rows():
        flag = "On" if supervised else "Off"
        lines.append(f"| {regime} | {name} | {flag} | {metric(values['success'], True)} | "
                     f"{metric(values['minutes_to_goal'])} | {metric(values['kwh'])} |")
    for summary in sorted(OUTPUT.glob("tariff_*/paired_summary.json")):
        payload = json.loads(summary.read_text())
        lines.extend(["", f"## {summary.parent.name.replace('_', ' ').title()}", "",
                      "| Split | Safety | Candidate | Baseline | Cost saved | 95% CI | Wilcoxon p | Pairs |",
                      "|---|---|---|---|---:|---|---:|---:|"])
        for row in payload["comparisons"]:
            if row["metric"] != "cost" or row["subset"] != "all" or not row["summary"]:
                continue
            stat = row["summary"]
            low, high = stat["ci95"]
            label = row["split"]
            flag = "On" if row["supervised"] else "Off"
            lines.append(f"| {label} | {flag} | {row['candidate']} | {row['baseline']} | "
                         f"{stat['difference']:.3f} | [{low:.3f}, {high:.3f}] | "
                         f"{stat['wilcoxon']['p']:.4g} | {stat['pairs']} |")
        lines.append("")
        lines.append(f"Eligibility for the separate subset: {payload['eligible_rule']}")
    for summary in OUTPUT.glob("sensitivity_*/summary.csv"):
        lines.extend(["", f"## {summary.parent.name.replace('_', ' ').title()}", "",
                      "| Safety | Controller | Study-rule successes | Tariff-rule successes | Pair budget |",
                      "|---|---|---:|---:|---:|"])
        for row in read_csv(summary):
            flag = "On" if row["supervised"] == "True" else "Off"
            lines.append(f"| {flag} | {row['controller']} | {row['study_successes']} | "
                         f"{row['tariff_successes']} | {row['pair_budget']} |")
    (OUTPUT / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
