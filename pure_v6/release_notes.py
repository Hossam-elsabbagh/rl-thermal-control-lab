"""Generate the evidence summary from released CSVs and receipts."""
import json

import pandas as pd

from pure_v6.data import RESULTS
from pure_v6.final import FINAL,verify_lock


def main():
    lock=verify_lock()
    summary=pd.read_csv(FINAL/"summary.csv")
    primary=summary[~summary.supervised]
    pairs=pd.read_csv(FINAL/"paired.csv")
    objectives=pd.read_csv(FINAL/"target_achievement.csv")
    history=json.loads((RESULTS/"baseline_snapshot.json").read_text())
    lines=["# Pure RL V6 results","",
      "V6 trained direct Tier A actors using reward and no embedded comparator.",
      "The primary evaluation is simulated with the supervisor disabled. The",
      "secondary supervisor-on evaluation is separately labelled in the data.",
      "The V3 and V4 historical values were measured on different scenarios.","",
      "## Archived evidence","",
      f"The V3 goal policy incurred {history['v3_ppo_nominal_catastrophes']}/"
      f"{history['v3_ppo_nominal_episodes']} catastrophes on nominal scenarios and "
      f"{history['v3_ppo_catastrophes']}/{history['v3_ppo_episodes']} "
      "across nominal and stress combined. The 37.5% nominal goal success",
      "is recomputed separately from the pooled catastrophe statistic.",
      "[Historical aggregates](../baseline_snapshot.json)","",
      "## Matched final evaluation","",
      "| Task | Family | Controller | Success | Study | Bill | Outside min | Mean MAE °C | Shutdowns |",
      "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for _,r in primary.iterrows():
        lines.append(f"| {r.task} | {r.family} | {r.method} | {r.success_mean:.2%} | "
                     f"{r.study_mean:.2%} | {r.cost_mean:.3f} | {r.outside_mean:.2f} | "
                     f"{r.mae_mean:.3f} | {r.catastrophes}/{r.episodes} |")
    lines.extend(["","Goal and tariff use different horizons. Do not interpret a goal bill",
                  "as a daily tariff estimate. For tariff, early shutdown can shorten billing.",
                  "[Completed-day cost comparisons](completed_days.csv)","",
                  "| Family | Primary comparison | Difference | 95% paired interval | Holm p |",
                  "|---|---|---:|---:|---:|"])
    for _,r in pairs[(~pairs.supervised)&(pairs.baseline=="PID")&
                      (((pairs.task=="goal")&(pairs.metric=="success"))|
                       ((pairs.task=="tariff")&(pairs.metric=="cost")))].iterrows():
        scale=100 if r.metric=="success" else 1
        unit=" pp" if scale==100 else ""
        lines.append(f"| {r.family} | {r.task} {r.metric} | {scale*r.delta:+.3f}{unit} | "
                     f"[{scale*r.low95:+.3f}, {scale*r.high95:+.3f}] | {r.holm:.4g} |")
    lines.extend(["","The confidence intervals resample whole scenarios after retaining the",
                  "mean over training seeds. They are pointwise. Signed-rank p-values are",
                  "Holm adjusted over all paired comparisons. Seed spread is reported separately.",
                  "[Full intervals](paired.csv) · [Per-seed outcomes](per_seed.csv) · "
                  "[Goal times on matched wins](goal_matched_win_times.csv)","",
                  "## Targets","",
                  "| Target | Met | Observation |","|---|---|---|"])
    for _,r in objectives.iterrows():
        lines.append(f"| {r.id} | {'Yes' if r.met else 'No'} | {r.observed} |")
    lines.extend(["","## Confirmed training","",
                  "| Task | Selected recipe | Seed | Active steps | Updates | Measured worker seconds |",
                  "|---|---|---:|---:|---:|---:|"])
    for task,selected in lock["selected"].items():
        for run in selected["runs"]:
            lines.append(f"| {task} | {selected['recipe']} | {run['seed']} | {run['steps']:,} | "
                         f"{run['updates']} | {run['seconds']:.1f} |")
    lines.extend(["","The worker times cover rollout and optimization. Campaign wall time is",
        "recorded separately where available. The complete training and initialization",
        "curves are under [runs](../runs/).","",
        "[Tariff mechanism replay](../tariff_mechanism_summary.csv) · "
        "[320-trial sensitivity replay](../sensitivity_320.csv) · "
        "[Capacity and stress outcomes](capacity_outcomes.csv)","",
        "The simulated thermal plant and forecasts are synthetic. The capacity",
        "envelope provides a sufficient certificate of some impossible days.",
        "An inconclusive certificate does not establish that a failure was avoidable.",
        "The reproducibility report records pending external milestones."])
    (FINAL/"results.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
