"""Recompute legacy diagnostic evidence without resimulating final scenarios."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pure_v6.data import ROOT,RESULTS


def main():
    archived=pd.read_csv(ROOT/"results/v4/kaggle/per_seed.csv")
    nominal=archived[(archived.domain=="test")&(archived.run=="cpu")]
    metric=["cost","outside","mae","success","catastrophic"]
    spread=nominal.groupby("method")[metric].agg(["mean","min","max","std"])
    spread.to_csv(RESULTS/"historical_seed_spread.csv")
    fig,ax=plt.subplots(figsize=(8,4.6),layout="constrained")
    for method,group in nominal.groupby("method"):
        ax.scatter(group.outside,group.cost,label=method,alpha=.78)
    ax.set(xlabel="Minutes outside the comfort band",ylabel="Simulated bill",
           title="V4 archival CPU candidates by seed")
    ax.legend()
    ax.grid(alpha=.2)
    folder=RESULTS/"diagnostic_figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/"archived_seed_tradeoffs.png",dpi=145)
    plt.close(fig)
    # Same archived cases and seeds. These methods used privileged training
    # aids, a previous hand-written skip connection, or both.
    tier=archived[(archived.domain=="test")&archived.method.isin(["dagger","bptt","recurrent","ppo"])]
    tier.assign(classification=tier.method.map({"dagger":"expert training and fixed skip",
        "bptt":"differentiable physical model and fixed skip",
        "recurrent":"fixed skip reference","ppo":"fixed skip reference"})).to_csv(
            RESULTS/"tier_b_archived.csv",index=False)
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
      "The archived comparator table separates expert training, differentiable physics",
      "and fixed-skip references. The new final comparison adds the archived residual",
      "hybrid using the shared causal comparison input contract.","",
      "New training curves record explained variance, entropy, action scale,",
      "saturation, reversals, advantage spread, returns and catastrophic episodes.",
      "The archived model and seed spread is in historical_seed_spread.csv."]
    (RESULTS/"failure_modes.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
