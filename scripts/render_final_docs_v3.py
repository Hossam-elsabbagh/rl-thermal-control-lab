"""Render before-and-after comparisons from completed v3 evaluation artifacts."""
import csv
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/v3"
FINAL = OUT / "final"
DEST = ROOT / "docs/V3_Final_Results.md"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table_rows(lock, before, after):
    groups = lock["groups"]
    cfg = {
        "T1": (("goal", "test", "test_final_v3", groups["goal"]["policies"][0]["variant"],
                "success", "successful", "PID", "Goal success"),),
        "T2": tuple(("tariff", old, new, groups["randomized"]["policies"][0]["variant"], field,
                     field, "PID", name)
                    for old, new in (("test_v2", "randomized_final_v3"), ("test_ood", "ood_final_v3"))
                    for field, name in (("cost", "Cost"), ("minutes_outside", "Minutes outside"))),
        "T3": tuple(("tariff", "test", "test_final_v3", lock["nominal_primary_selection"],
                     "cost", "cost", baseline, "Tariff cost")
                    for baseline in ("PID", "Oracle MPC")),
        "T4": tuple(("tariff", "robustness", "robustness_final_v3", groups["stress"]["policies"][0]["variant"],
                     field, field, "PID", name)
                    for field, name in (("successful", "Tariff success"), ("cost", "Tariff cost"))),
    }
    for target, specs in cfg.items():
        for task, old, new, policy, old_metric, metric, baseline, label in specs:
            old_base = "MPC (known plant)" if baseline == "Oracle MPC" else baseline
            reference = next(row for row in before if
                             (row["target"], row["split"], row["baseline"], row["metric"]) ==
                             (target, old, old_base, old_metric))
            final = next(row for row in after if
                         (row["task"], row["split"], row["candidate"], row["baseline"], row["metric"]) ==
                         (task, new, policy, baseline, metric))
            yield target, label, new, baseline, metric == "successful", reference, final


def contrast(row, rate):
    scale = 100 if rate else 1
    unit = " pp" if rate else ""
    delta, low, high = (scale * float(row[key]) for key in ("ppo_minus_baseline", "ci95_lower", "ci95_upper"))
    return f'{delta:+.2f}{unit} [{low:+.2f}, {high:+.2f}]'


def render(lock, status, before, after, verification):
    lines = [
        "# V3 final results", "",
        "Final controllers were locked using validation before replaying the frozen holdouts. The archive and final scenarios "
        "are distinct. Their before-and-after contrasts describe the two studies and cannot isolate the effect of a code change.",
        "",
        "| Target | Metric and final split | Reference | Archived difference [95% CI] | Final difference [95% CI] | Final seed range of differences | Final scenarios | Holm adjusted p |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for target, label, split, baseline, rate, old, new in table_rows(lock, before, after):
        scale = 100 if rate else 1
        bounds = [float(new[f"seed_{side}_difference"]) * scale for side in ("min", "max")]
        lines.append(f'| {target} | {label} on {split} | {baseline} | {contrast(old, rate)} | {contrast(new, rate)} | '
                     f'{bounds[0]:+.2f} to {bounds[1]:+.2f} | {new["scenarios"]} | {float(new["p_holm"]):.4g} |')
    lines.extend(("", "Differences are learned policy minus reference. Positive success differences favor the learned policy. "
                  "Negative cost and comfort-violation differences favor the learned policy. Success differences are in percentage points.",
                  "", "## Target decisions", ""))
    for name, item in status.items():
        lines.append(f'- **{name} {"met" if item["met"] else "not met"}.** See the target evidence.')
    incumbent = next(row for row in after if row["split"] == "test_final_v3"
                     and row["candidate"] == lock["nominal_primary_selection"]
                     and row["baseline"] == "Archived tariff PPO" and row["metric"] == "cost")
    lines.extend(("", "On the same nominal holdout scenarios and training seeds, the primary policy's "
                  f'cost difference against the archived PPO was {contrast(incumbent, False)} '
                  f'(95% scenario-cluster interval, Holm-adjusted p = {float(incumbent["p_holm"]):.4g}).'))
    lines.extend(("", f'The confirmation reached the validation threshold in '
                      f'{status["T1"]["confirmation_seeds_at_least_90_percent"]} seeds. The final goal test recorded '
                      f'{status["T1"]["catastrophic_test_failures"]} catastrophic learned-policy episodes.', "",
                  f'The verification snapshot at {verification["verified_commit"][:7]} contains '
                  f'{verification["tests"]} local pytest tests. Its GitHub links identify the platform and Docker jobs. '
                  "Size reduction remains pending review of the retention candidates.", "",
                  "- [Algorithm and forecast learning curves](../results/v3/algorithms_500000_curves.csv)",
                  "- [Algorithm validation per seed](../results/v3/algorithms_500000_validation_per_seed.csv)",
                  "- [Robustness cost and comfort frontier](../results/v3/stress_500000_archived_pareto.png)",
                  "- [Final per-seed metrics](../results/v3/final/per_seed.csv)",
                  "- [Final paired comparisons](../results/v3/final/paired_comparisons.csv)",
                  "- [Target evidence](../results/v3/final/target_status.json)",
                  "- [Archived paired reference intervals](../results/v3/target_baseline_intervals.csv)",
                  "- [Build verification](../results/v3/build_verification.json)",
                  "- [Manual verification checklist](Manual_Verification_Checklist.md)", ""))
    return "\n".join(lines)


def link_documentation():
    files = ("README.md", "docs/Technical_Report.md", "docs/Mathematical_Background.md",
             "docs/Experimental_Results.md", "docs/User_Guide.md", "docs/Oral_Defense.md")
    for name in files:
        path = ROOT / name
        link = "docs/V3_Final_Results.md" if name == "README.md" else "V3_Final_Results.md"
        paragraph = (f"[Locked V3 holdout results]({link}) give the target decisions, paired confidence intervals "
                     "and seed ranges from the frozen holdouts.")
        source = path.read_text(encoding="utf-8")
        if paragraph not in source:
            path.write_text(source.rstrip() + "\n\n" + paragraph + "\n", encoding="utf-8", newline="\n")


def append_defense_results(lock, status):
    validation = read_csv(OUT / "algorithms_500000_validation_per_seed.csv")
    reference = [row for row in validation if row["variant"] == "frozen_ppo_24"]
    sac = [row for row in validation if row["variant"] == "frozen_sac_24"]
    paired = read_csv(FINAL / "paired_comparisons.csv")
    primary = lock["nominal_primary_selection"]
    costs = {row["baseline"]: float(row["ppo_minus_baseline"]) for row in paired
             if row["split"] == "test_final_v3" and row["candidate"] == primary and row["metric"] == "cost"}
    cross = lock["groups"]["randomized"]["policies"][0]["variant"]
    path = ROOT / "docs/Oral_Defense.md"
    text = path.read_text(encoding="utf-8").split("\n## Evidence from the locked evaluation", 1)[0].rstrip()
    block = [
        "", "## Evidence from the locked evaluation", "",
        f'- **PPO and SAC.** On the matched tariff validation split, 24-step PPO averaged '
        f'{mean(float(r["cost"]) for r in reference):.2f} cost units and SAC averaged '
        f'{mean(float(r["cost"]) for r in sac):.2f}. Each seed used the full training budget. '
        '[Per-seed algorithm evidence](../results/v3/algorithms_500000_validation_per_seed.csv).',
        f'- **Goal reliability.** The locked goal test recorded '
        f'{status["T1"]["catastrophic_test_failures"]} catastrophic learned-policy episodes. '
        '[Goal episode outcomes](../results/v3/final/goal_episodes.csv).',
        f'- **MPC comparison.** The primary tariff controller was {primary}. On the final nominal test, '
        f'its mean cost difference was {costs["PID"]:+.2f} against PID and '
        f'{costs["Oracle MPC"]:+.2f} against oracle MPC. '
        '[Final paired contrasts](../results/v3/final/paired_comparisons.csv).',
        f'- **Generalization.** Validation selected {cross}. The cross-plant target was '
        f'{"met" if status["T2"]["met"] else "not met"} across the required development and frozen splits. '
        '[Target details](../results/v3/final/target_status.json).', "",
    ]
    path.write_text(text + "\n" + "\n".join(block), encoding="utf-8", newline="\n")


def main():
    status = FINAL / "target_status.json"
    if not status.exists():
        raise SystemExit("Final evaluation has no completed target report. The development evidence remains separate.")
    report = render(read_json(FINAL / "evaluation_lock.json"), read_json(status),
                    read_csv(OUT / "target_baseline_intervals.csv"), read_csv(FINAL / "paired_comparisons.csv"),
                    read_json(OUT / "build_verification.json"))
    DEST.write_text(report, encoding="utf-8", newline="\n")
    link_documentation()
    append_defense_results(read_json(FINAL / "evaluation_lock.json"), read_json(status))
    print(f"Wrote {DEST.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
