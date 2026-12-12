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


def algorithm_table():
    validation = read_csv(OUT / "algorithms_500000_validation_per_seed.csv")
    replay = read_csv(OUT / "algorithms_500000_archived_per_seed.csv")
    selection = read_json(OUT / "algorithms_500000_selection.json")
    lines = ["## Algorithm and forecast comparison", "",
             "| Policy | Validation cost, mean [seed range] | Archive cost | Archive minutes outside | Archive success | Training minutes per seed, mean |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in selection["variants"]:
        val = [row for row in validation if row["variant"] == name]
        tested = [row for row in replay if row["controller"] == name and row["supervised"] == "False"]
        costs = [float(row["cost"]) for row in val]
        success = sum(int(row["tariff_rule_successes"]) for row in tested) / sum(int(row["scenarios"]) for row in tested)
        lines.append(f'| {name} | {mean(costs):.2f} [{min(costs):.2f}, {max(costs):.2f}] | '
                     f'{mean(float(row["cost"]) for row in tested):.2f} | '
                     f'{mean(float(row["minutes_outside"]) for row in tested):.2f} | {success:.1%} | '
                     f'{mean(float(row["seconds"]) for row in val) / 60:.1f} |')
    lines.extend(("", f'Validation selected **{selection["variant"]}** for the nominal algorithm comparison. '
                  f'Each policy used {selection["candidate_steps"]:,} transitions per seed across '
                  f'{len(selection["seeds"])} seeds. Runtime measures elapsed training and validation through the '
                  'saved checkpoints. Concurrent workers shared the CPU. Archive outcomes are exploratory. '
                  '[Per-seed validation](../results/v3/algorithms_500000_validation_per_seed.csv), '
                  '[per-seed archive outcomes](../results/v3/algorithms_500000_archived_per_seed.csv).', ""))
    return lines


def render(lock, status, before, after, verification):
    lines = [
        "# V3 final results", "",
        "Final controllers were locked using validation before replaying the frozen holdouts. The archive and final scenarios "
        "are distinct. Their before-and-after contrasts describe the two studies. The matched incumbent comparison below uses the same scenarios.",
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
    lines.extend(algorithm_table())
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


def write_defense(lock, status):
    validation = read_csv(OUT / "algorithms_500000_validation_per_seed.csv")
    def cost_for(name):
        return mean(float(row["cost"]) for row in validation if row["variant"] == name)

    primary = lock["nominal_primary_selection"]
    paired = read_csv(FINAL / "paired_comparisons.csv")
    costs = {r["baseline"]: float(r["ppo_minus_baseline"]) for r in paired
             if r["split"] == "test_final_v3" and r["candidate"] == primary and r["metric"] == "cost"}
    oracle = next(r for r in read_csv(OUT / "oracle_validation_comparisons.csv")
                  if r["baseline"] == "PID" and r["metric"] == "cost")
    mechanism = {r["schedule"]: float(r["percent_saving"]) for r in
                 read_csv(OUT / "control_500000_tariff_mechanism_summary.csv") if r["metric"] == "cost"}
    mech_policy = read_json(OUT / "control_500000_selection.json")["variant"]
    cross = lock["groups"]["randomized"]["policies"][0]["variant"]
    constants = read_json(OUT / "rl_equation_constants.json")
    recur = next(r for r in read_csv(OUT / "crossplant_completed_validation_spread.csv")
                 if r["variant"] == "randomized_recurrent")
    chosen = read_json(OUT / "algorithms_500000_selection.json")["variant"]
    goal = status["T1"]
    answers = [
        ("Why compare PPO and SAC, and which policy should we use?",
         f'PPO updates from current-policy rollouts. SAC reuses past transitions from a replay buffer. '
         f'With identical forecast length and transition budgets, PPO averaged {cost_for("frozen_ppo_24"):.2f} '
         f'and SAC {cost_for("frozen_sac_24"):.2f} cost units on validation. The prespecified ranking '
         f'also checks catastrophes and comfort. It selected {chosen}.',
         "[Algorithm comparison](V3_Final_Results.md#algorithm-and-forecast-comparison)."),
        ("What makes this a POMDP, and what does recurrence buy us?",
         f'Two plants at the same measured temperature can react differently to one command. Recurrent PPO carries '
         f'hidden state across decisions in each episode. On randomized validation its cost ranged from '
         f'{float(recur["cost_min"]):.2f} to {float(recur["cost_max"]):.2f} across seeds.',
         "[Validation by observation model](../results/v3/crossplant_completed_validation_spread.csv)."),
        ("How far ahead does the discount look?",
         f'The tariff task has {constants["decisions_per_day"]} decisions per day. With gamma '
         f'{constants["discount"]}, a reward at the final decision has {constants["end_of_day_reward_weight"]:.3f} '
         f'of the weight of the first reward. The effective geometric horizon is '
         f'{constants["effective_discount_horizon_hours"]:.2f} hours. Evaluation sums the whole day at face value.',
         "[Discount and simulator constants](../results/v3/rl_equation_constants.json)."),
        ("How could the original goal reward encourage avoiding a win?",
         f'Collecting positive rewards inside the safe band could pay more than ending the episode. The corrected '
         f'goal task pays {constants["safe_waiting_reward"]} for a safe waiting step and '
         f'{constants["terminal_goal_reward"]:+g} for completing the hold. '
         f'The regression tests compare finishing with waiting under identical conditions.',
         "[Reward constants](../results/v3/rl_equation_constants.json)."),
        ("Did the goal-task improvement survive independent training seeds?",
         f'{goal["confirmation_seeds_at_least_90_percent"]} confirmation seeds reached the validation threshold. '
         f'On the nominal final set, goal success differed from PID by {100 * goal["test_success_gap_fraction"]:+.1f} '
         f'percentage points and the learned policy had {goal["catastrophic_test_failures"]} catastrophic endings.',
         "[Confirmation](../results/v3/goal_confirmation_validation.csv), [final outcomes](../results/v3/final/goal_episodes.csv)."),
        ("How did the learned controller compare with PID and MPC?",
         f'{primary} had a final nominal mean cost difference of {costs["PID"]:+.2f} versus PID, '
         f'{costs["Nominal MPC"]:+.2f} versus nominal MPC and {costs["Oracle MPC"]:+.2f} versus oracle MPC. '
         f'Only the oracle receives the actual plant parameters. Nominal MPC uses a fixed model and the issued forecasts.',
         "[Paired cost, comfort and energy contrasts](../results/v3/final/paired_comparisons.csv)."),
        ("Did identifying the plant fix generalization?",
         f'Giving PPO the true plant parameters still left a validation cost difference of '
         f'{float(oracle["oracle_minus_baseline"]):+.2f} versus PID, with a 95% interval of '
         f'[{float(oracle["ci95_low"]):.2f}, {float(oracle["ci95_high"]):.2f}]. '
         f'Validation selected {cross} for deployment testing. Its cross-plant target was '
         f'{"met" if status["T2"]["met"] else "not met"}.',
         "[Oracle ablation](../results/v3/oracle_validation_comparisons.csv), [target outcomes](../results/v3/final/target_status.json)."),
        ("Do the tariff experiments support a load-shifting explanation?",
         f'On the same archive scenarios, the PID-relative savings for {mech_policy} were {mechanism["flat"]:.2f}% '
         f'under flat pricing, {mechanism["real"]:.2f}% on the original tariff and {mechanism["steeper"]:.2f}% '
         f'under the steeper schedule. Repricing the original actions isolates the price effect. '
         f'Replaying the controller also captures changes in energy use and comfort.',
         "[Matched tariff interventions](../results/v3/control_500000_tariff_mechanism_summary.csv)."),
        ("How did you measure stress safety and uncertainty?",
         f'On the final robustness split the chosen policy differed from PID by '
         f'{100 * status["T4"]["success_gap_fraction"]:+.1f} percentage points in tariff success and '
         f'{status["T4"]["cost_difference"]:+.2f} cost units. The paired intervals resample scenarios with all '
         f'their seeds, and the p-values use a Holm correction across final contrasts.',
         "[Stress causes](../results/v3/stress_failure_breakdown.csv), [paired final results](../results/v3/final/paired_comparisons.csv)."),
        ("What conclusions can we transfer to a physical building?",
         "The results describe a synthetic single-zone building with assumed thermal and equipment parameters. "
         "The thermal audit checks heat balance and electricity accounting. Hardware validation, independent-machine "
         "reproduction, live Colab execution and mentor sign-off require separate evidence.",
         "[Thermal audit](../results/v3/thermal_accounting_summary.json), [manual verification](Manual_Verification_Checklist.md)."),
    ]
    lines = ["# Oral defense", ""]
    for number, (question, answer, evidence) in enumerate(answers, start=1):
        lines.extend((f"{number}. **{question}** {answer} {evidence}", ""))
    (ROOT / "docs/Oral_Defense.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main():
    status = FINAL / "target_status.json"
    if not status.exists():
        raise SystemExit("Final evaluation has no completed target report. The development evidence remains separate.")
    report = render(read_json(FINAL / "evaluation_lock.json"), read_json(status),
                    read_csv(OUT / "target_baseline_intervals.csv"), read_csv(FINAL / "paired_comparisons.csv"),
                    read_json(OUT / "build_verification.json"))
    DEST.write_text(report, encoding="utf-8", newline="\n")
    link_documentation()
    write_defense(read_json(FINAL / "evaluation_lock.json"), read_json(status))
    print(f"Wrote {DEST.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
