"""Replay archived checkpoints on paired development trajectories, keeping all seeds."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from controllers import PID
from controllers.ppo_controller import PPOController
from environment.temperature_env import FIXED_GOAL
from scripts.evaluation import simulate
from scripts.train_tariff_v3 import TariffPolicyV3, tariff_episode
from scripts.v4_data import ROOT, OUT, cases


def main():
    torch.set_num_threads(1)
    source = ROOT/"results/v3"
    lock = json.loads((source/"final/evaluation_lock.json").read_text())
    windows = pd.read_csv(source/"goal_v3_training_windows.csv")
    windows.query("variant == 'goal_normalized'").to_csv(OUT/"archived_training.csv",index=False)
    summaries,traces = [],[]
    fig, axes = plt.subplots(2,2,figsize=(11,6),sharex="col")
    for j,(variant,family) in enumerate([("goal_normalized","test"),("randomized_curriculum","randomized")]):
        case = cases(family,"a")[0]
        paths = [p for g in lock["groups"].values() for p in g["policies"] if p["variant"]==variant]
        assert len(paths)==5
        for p in paths+[None]:
            seed = p["seed"] if p else "PID"
            info = {}
            if p is None:
                policy = PID(**lock["baseline_parameters"]["PID"])
            elif j:
                policy,info = TariffPolicyV3.load(ROOT/p["checkpoint"])
            else:
                policy = PPOController.load(ROOT/p["checkpoint"])
            if j and p:
                rows, summary = tariff_episode(policy,case,info["environment"])
            else:
                rows, summary = simulate(policy,case,False,None,task="goal" if not j else "tariff",
                                         observation_spec="legacy_study" if j else "legacy_goal",goal=FIXED_GOAL)
            df = pd.DataFrame(rows)
            bang = ((df.applied*df.applied.shift(1))<0) & (df.applied.diff().abs()>.5)
            item = dict(variant=variant,scenario=case.identifier,seed=seed)
            summaries.append(dict(**item,**summary,large_reversal_rate=bang.mean()))
            traces.append(df[["step","temperature","applied","requested","reward"]].assign(**item))
            for i,field in enumerate(("temperature","applied")):
                axes[i,j].plot(df.step,df[field],label=seed,lw=1.2)
                axes[i,j].set_ylabel(("Room (°C)","Applied command")[i])
            axes[0,j].set_title(variant)
            axes[1,j].set_xlabel("Decision")
        axes[0,j].legend(fontsize=7,ncol=3)
    fig.tight_layout()
    fig.savefig(OUT/"failure_traces.png")
    pd.concat(traces).to_csv(OUT/"failure_traces.csv",index=False)
    pd.DataFrame(summaries).to_csv(OUT/"failure_summary.csv",index=False)
    goal = pd.read_csv(source/"final/goal_episodes.csv").query(
        "controller == 'goal_normalized' and split == 'test_final_v3'")
    bad = goal[goal.catastrophic]
    t = pd.read_csv(source/"final/tariff_episodes.csv")
    t = t.query("controller == 'randomized_curriculum' and split == 'ood_final_v3'")
    report = f"""# Development diagnosis

Archived nominal goal runs had {len(bad)} shutdowns in {len(goal)} trials.
{(bad.max_deviation==10).sum()} reached the cold stop. Mean saturation during failures
was {bad.saturation_pct.mean():.3f}% versus {goal[goal.successful].saturation_pct.mean():.3f}% in wins.
The old terminal cost did not distinguish a shutdown from another unsafe step.
This is consistent with poor recovery incentives. It does not establish intent or prove causality.
On OOD the longest mean excursions in minutes were

{t.groupby('stress_type').minutes_outside.mean().sort_values(ascending=False).to_string()}

Control priorities are feedback with limited changes, a terminal cost, a dense potential,
and a separate comfort budget. True parameters previously failed to remove the validation gap.
Loss and exploration windows are archived in archived_training.csv. The old tariff runs did
not store advantages or full per-update optimizer diagnostics. They cannot be reconstructed
from checkpoints. New policy searches report their own update statistics.

![Same input for each seed and PID](failure_traces.png)
"""
    (OUT/"failure_modes.md").write_text(report,encoding="utf8")


if __name__=="__main__":
    main()
