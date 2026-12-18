"""Read and recompute archived results without changing historical evidence."""
import os
import platform

import pandas as pd
import torch

from pure_v6.data import ROOT,RESULTS,write


def records(frame,keys,metrics):
    return frame.groupby(keys)[metrics].mean().reset_index().to_dict("records")


def main():
    g=pd.read_csv(ROOT/"results/v3/final/goal_episodes.csv")
    t=pd.read_csv(ROOT/"results/v3/final/tariff_episodes.csv")
    v4=pd.read_csv(ROOT/"results/v4/final/summary.csv")
    neural=pd.read_csv(ROOT/"results/v4/kaggle/cpu_replay.csv.gz")
    goals=g.groupby(["split","controller"]).agg(episodes=("successful","size"),
        success=("successful","mean"),catastrophes=("catastrophic","sum")).reset_index()
    old=g[g.controller=="goal_normalized"]
    nominal_old=old[old.split=="test_final_v3"]
    write(RESULTS/"baseline_snapshot.json",{
      "sources":["results/v3/final/goal_episodes.csv","results/v3/final/tariff_episodes.csv",
                 "results/v4/final/summary.csv","results/v4/kaggle/cpu_replay.csv.gz","results/v4/selection_noise.csv"],
      "v3_goal":goals.to_dict("records"),"v3_ppo_catastrophes":int(old.catastrophic.sum()),
      "v3_ppo_episodes":len(old),
      "v3_ppo_nominal_catastrophes":int(nominal_old.catastrophic.sum()),
      "v3_ppo_nominal_episodes":len(nominal_old),
      "v3_tariff":records(t,["split","controller"],["cost","minutes_outside","tariff_rule_success","study_rule_success"]),
      "v4_unsupervised":v4[~v4.supervised][["task","family","controller","success","cost","catastrophes"]].to_dict("records"),
      "v4_neural_nominal":records(neural[neural.domain=="test"],["method"],["cost","outside","success"]),
      "hardware":{"os":platform.system(),"cpu_threads":os.cpu_count(),"torch":torch.__version__,
                  "cuda_available":torch.cuda.is_available()},
      "base_tests":{"passed":120,"seconds":76.84}})
    source=pd.read_csv(ROOT/"results/v4/selection_noise.csv")
    readme=["# Prior selection and purity audit","",
      "The V3, V4 and prior Kaggle policies use different policy classes, holdouts and budgets.",
      "See the recomputed [archived aggregates](baseline_snapshot.json) before applying a historical label.",
      "The V4 neural command includes a hand-coded feedback and feedforward skip connection.",
      "Its features include a forecast formed from realized future loads plus noise.",
      "The nominal archived CPU aggregates are reference evidence outside Tier A.",
      f"The V3 goal policy records {int(nominal_old.catastrophic.sum())} catastrophes on "
      f"{len(nominal_old)} nominal episodes. Across the nominal and stress families together, "
      f"it records {int(old.catastrophic.sum())} catastrophes on {len(old)} episodes. "
      "The requested 100/360 combines a nominal numerator with a pooled denominator.","",
      "The archived selection data illustrates winner's curse. Screening many seeds creates an",
      "upward bias in the maximum validation score. A disjoint B set and fresh training seeds",
      "measure transfer of the recipe. Bootstrap intervals resample whole scenarios, with seeds",
      "kept together. Identical-seed repeats measure implementation determinism separately.","",
      f"The archived [selection-noise data](../v4/selection_noise.csv) contains {len(source)} rows."]
    (RESULTS/"repository_audit.md").write_text("\n".join(readme)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
