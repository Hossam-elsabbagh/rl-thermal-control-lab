import json

import pandas as pd

from environment.scenarios import ROOT
from scripts.train import VARIANTS, load_record, settings


def markdown(table, columns):
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in table:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def training_status():
    rows = []
    expected = settings()["full_steps"]
    for variant in VARIANTS:
        for seed in settings()["seeds"]:
            path = ROOT / "models/full" / variant / f"seed_{seed}"
            if not (path / "progress.json").exists():
                rows.append((variant, seed, "—", f"{expected:,}", "—", "—", "No checkpoint"))
                continue
            record = load_record(path)
            status = "Complete" if record["complete"] else "Checkpointed"
            rows.append((variant, seed, f"{record['steps']:,}", f"{expected:,}",
                         record["best"], f"{record['seconds'] / 60:.2f}", status))
    return markdown(rows, ["Variant", "Seed", "Saved transitions", "Requested", "Validation-selected", "Wall min", "Status"])


def study_dir(study):
    full = ROOT / "results/full" / study
    interim = full.with_name(study + "_interim")
    quick = ROOT / "results/quick" / study
    return next((path for path in (full, interim, quick) if (path / "episodes.csv").is_file()), None)


def nominal(path):
    cases = pd.read_csv(path / "scenario_means.csv")
    lines = []
    fields = ["kwh", "mae", "rmse", "pct_safe", "minutes_outside"]
    for (supervised, controller), group in cases.groupby(["supervised", "controller"]):
        data = [f"{group[field].mean():.3f} ± {group[field].std():.3f}" for field in fields]
        lines.append(("On" if supervised else "Off", controller, *data, f"{100 * group.successful.mean():.1f}%"))
    comparison = markdown(lines, ["Safety", "Controller", "kWh", "MAE °C", "RMSE °C",
                                   "In band %", "Outside min", "Successful"])
    paired = pd.read_csv(path / "paired_savings.csv")
    outcomes = []
    for (supervised, controller), group in paired.groupby(["supervised", "baseline"]):
        eligible = group.savings_pct.dropna()
        positive = (eligible > 0).sum()
        avg = f"{eligible.mean():+.2f}%" if len(eligible) else "—"
        outcomes.append(("On" if supervised else "Off", controller, len(eligible), len(group), positive, avg))
    gates = markdown(outcomes, ["Safety", "Comparator", "Eligible pairs", "Total pairs",
                                "Eligible with savings", "Eligible mean savings"])
    complete = path == ROOT / "results/full/nominal"
    if not complete:
        conclusion = "This comparison is a smoke or interim diagnostic. The full held-out study is required for the research conclusion."
    else:
        all_wins = [r[1] for r in outcomes if r[2] == r[3] == r[4]]
        if len(all_wins) == len(outcomes):
            conclusion = "PPO lowered electricity in every nominal pairing while passing completion, tracking and safety gates."
        elif all_wins:
            conclusion = "PPO lowered electricity in every pairing for some comparator and supervision combinations. The evidence varies across groups."
        elif all(r[2] == r[3] for r in outcomes) and (paired.groupby(["supervised", "baseline"]).savings_pct.mean() > 0).all():
            conclusion = ("PPO lowered electricity on average against both tuned baselines while passing the tracking and safety gates. "
                          "The savings varied across cases, and the average advantage over PID should be read alongside case-level variability.")
        else:
            conclusion = "The tested PPO configuration did not establish a consistent electricity reduction across matched nominal conditions at comparable tracking and safety."
    return "\n\n".join([
        "Values are means ± sample SD across scenario means. PPO policies are averaged within each scenario.",
        comparison, "The savings gate compares matched episodes. Positive values favor PPO. The eligible mean applies only to the listed subset.",
        gates, conclusion,
    ])


def robustness(path):
    data = pd.read_csv(path / "episodes.csv")
    fields = ["mae", "kwh", "minutes_outside", "fallback", "successful"]
    table = []
    for kind, group in data.groupby("kind"):
        mean = group.groupby(["supervised", "controller"])[fields].mean()
        for (supervised, controller), r in mean.iterrows():
            table.append((kind, "On" if supervised else "Off", controller,
                          f"{r.mae:.2f}", f"{r.kwh:.2f}", f"{r.minutes_outside:.1f}",
                          f"{r.fallback:.1f}", f"{100 * r.successful:.0f}%"))
    failures = data[(~data.successful) & (data.controller == "PPO") & (~data.supervised)]
    examples = []
    for threshold, category in [(True, "Physical envelope excludes the band"), (False, "No envelope impossibility shown")]:
        possible = failures[failures.unattainable_min.gt(0) == threshold]
        successful_baseline_cases = set(data.loc[
            (~data.supervised) & (data.controller != "PPO") & data.successful, "scenario"])
        avoidable = possible[possible.scenario.isin(successful_baseline_cases)]
        if not threshold and not avoidable.empty:
            possible = avoidable
            category = "A conventional controller met criteria"
        if not possible.empty:
            r = possible.sort_values(["catastrophic", "max_deviation", "minutes_outside"], ascending=False).iloc[0]
            matches = data[(data.scenario == r.scenario) & (~data.supervised) & (data.controller != "PPO")]
            other = ", ".join(f"{x.controller} {x.minutes_outside:.1f} min" for x in matches.itertuples())
            examples.append((category, r.scenario, int(r.seed), bool(r.catastrophic),
                             f"{r.minutes_outside:.1f}", f"{r.unattainable_min:.1f}", f"{r.max_deviation:.2f}",
                             f"{r.overshoot:.2f}", f"{r.saturation_pct:.1f}%",
                             f"{r.changes_per_hour:.1f}", "Unrecovered" if r.unrecovered else (
                                 f"{r.worst_recovery_min:.1f} min" if pd.notna(r.worst_recovery_min) else "No breach"),
                             other))
    parts = [markdown(table, ["Stress", "Safety", "Controller", "MAE °C", "kWh", "Outside min", "Overrides", "Successful"])]
    if examples:
        parts += ["Representative PPO failures without supervision. The outside minutes and electricity of catastrophic runs refer to the elapsed portion. Stress plots show the temperature, requests, applied commands and fallback events.",
                  markdown(examples, ["Feasibility evidence", "Case", "Seed", "Catastrophic", "Outside min",
                                      "Unattainable min", "Worst °C", "Overshoot °C", "Saturation",
                                      "Changes/h", "Recovery", "Baseline outside"])]
    return "\n\n".join(parts)


def ablation(path):
    frame = pd.read_csv(path / "episodes.csv")
    fields = ["kwh", "mae", "variation", "mode_changes", "minutes_outside", "fallback", "successful"]
    means = frame.groupby(["supervised", "controller"])[fields].mean()
    table = []
    deltas = []
    for (supervised, variant), r in means.iterrows():
        table.append(("On" if supervised else "Off", variant, f"{r.kwh:.3f}", f"{r.mae:.3f}",
                      f"{r.variation:.2f}", f"{r.mode_changes:.1f}", f"{r.minutes_outside:.2f}",
                      f"{r.fallback:.1f}", f"{100 * r.successful:.1f}%"))
        if variant != "full_reward":
            delta = r - means.loc[(supervised, "full_reward")]
            deltas.append(("On" if supervised else "Off", variant, f"{delta.kwh:+.3f}",
                          f"{delta.mae:+.3f}", f"{delta.variation:+.2f}",
                          f"{delta.mode_changes:+.1f}", f"{delta.minutes_outside:+.2f}"))
    return "\n\n".join([
        markdown(table, ["Safety", "Training reward", "kWh", "MAE °C", "Variation", "Mode changes",
                         "Outside min", "Overrides", "Successful"]),
        "Differences against the full reward use the matched seeds and cases. Positive values indicate increases after removing the named term. Compare training across variants by validation MAE, energy and violations because reward scales differ.",
        markdown(deltas, ["Safety", "Removed term", "Δ kWh", "Δ MAE °C", "Δ variation",
                          "Δ mode changes", "Δ outside min"]),
        f"[Training and validation curves](../results/{path.parent.name}/training_curves.png)",
    ])


def benchmarks():
    output = []
    for mode in ("full", "quick"):
        path = ROOT / "results" / mode / "benchmark.json"
        if not path.is_file():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        output.append(f"**{mode.title()}, seed {report['seed']}** · {report['cpu']}, {report['measurements']:,} measurements after "
                      f"{report['warmup']} warm-up calls. Normalization and inference had median "
                      f"{report['action_median_ms']:.3f} ms and p95 {report['action_p95_ms']:.3f} ms. "
                      f"The same call plus one simulator decision had median {report['end_to_end_median_ms']:.3f} ms "
                      f"and p95 {report['end_to_end_p95_ms']:.3f} ms. Policy size {report['policy_bytes']:,} bytes. "
                      f"[Full timing record](../results/{mode}/benchmark.json).")
    return "\n\n".join(output) or "Timing has not been run."


def main():
    parts = ["# Experimental results", "## Full training", training_status(),
             "Smoke runs and performance pilots are reported separately from full scientific budgets. Saved transitions reflect the last completed checkpoint."]
    for title, study, render in [("Nominal comparison", "nominal", nominal),
                                 ("Robustness", "robustness", robustness), ("Reward ablation", "ablation", ablation)]:
        parts.append(f"## {title}")
        path = study_dir(study)
        if path is None:
            parts.append("No executed study is available.")
            continue
        location = path.relative_to(ROOT).as_posix()
        parts.extend([f"**Evidence:** {path.parent.name} / {path.name}. "
                      f"[Episode data](../{location}/episodes.csv) · [Scenario variability](../{location}/scenario_variability.csv) "
                      f"· [Seed variability](../{location}/seed_variability.csv) · [Frozen inputs](../{location}/frozen.json)",
                      render(path)])
    parts.extend(["## Inference benchmark", benchmarks()])
    (ROOT / "docs/Experimental_Results.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

