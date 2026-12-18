"""Recompute legacy diagnostic evidence without resimulating final scenarios."""
import pandas as pd

from pure_v6.data import ROOT,RESULTS


def main():
    archived=pd.read_csv(ROOT/"results/v4/kaggle/per_seed.csv")
    nominal=archived[(archived.domain=="test")&(archived.run=="cpu")]
    metric=["cost","outside","mae","success","catastrophic"]
    spread=nominal.groupby("method")[metric].agg(["mean","min","max","std"])
    spread.to_csv(RESULTS/"historical_seed_spread.csv")
    lines=["# Failure modes and interventions","",
      "The archived V4 neural experiments combine learned actions with a fixed",
      "controller. Their numerical performance does not isolate learning. This",
      "matters when a pure actor starts with near-zero actions and poor returns.","",
      "The prior model used fixed exploration and generated forecasts from realized",
      "future disturbances plus noise. V6 separates the effects by using a direct",
      "actor, bounded sampled exploration and a causal observation contract.","",
      "A low truncated bill can reflect an early shutdown. Report success, exposure",
      "and catastrophes together. Evaluation compares identical scenario IDs.",
      "Legacy aggregate differences cannot establish a causal contribution of any",
      "single architectural or optimization change.","",
      "New training curves record explained variance, entropy, action scale,",
      "saturation, reversals, advantage spread, returns and catastrophic episodes.",
      "The archived model and seed spread is in historical_seed_spread.csv."]
    (RESULTS/"failure_modes.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
