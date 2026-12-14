"""Render the day-level comparisons and training evidence from cached files only."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.v4_data import OUT as V4, write

OUT = V4/"residual"
RAW = OUT/"gpu"
DOMAINS = {"test":"Nominal","randomized":"Randomized","robustness":"Stress","ood":"Extreme"}
METHODS = {"residual":"New GRU + PID","recurrent":"Previous GRU","ppo":"Previous PPO",
           "v4":"Structured V4","zero_residual":"Without GRU","PID":"PID",
           "Feed-forward PID":"Feed-forward PID","Nominal MPC":"Nominal MPC",
           "Oracle MPC":"Oracle MPC","Thermostat":"Thermostat","td3":"TD3",
           "dagger":"DAgger-style","bptt":"BPTT"}


def plot(summary):
    include = ["residual","recurrent","v4","zero_residual","PID"]
    colors = ["#096458","#4263ba","#975598","#b86923","#5b6877"]
    names = [METHODS[k] for k in include]
    fig, axes = plt.subplots(1,3,figsize=(13,4.2),gridspec_kw={"width_ratios":[1,1,1.9]})
    for i,(metric,title,unit) in enumerate([("cost","Bill per nominal day","Simulated tariff units"),
                                         ("mae","Nominal tracking error","MAE (°C)")]):
        ax = axes[i]
        x = summary.loc["test"].loc[include,metric]
        ax.barh(names,x,color=colors,height=.54)
        for row,v in enumerate(x):
            ax.text(v+.02*x.max(),row,f"{v:.{2+i}f}",va="center",fontsize=9)
        ax.set(xlim=(0,1.32*x.max()),xlabel=unit)
        ax.set_title(title,pad=14,fontsize=12,loc="left",weight="bold")
        ax.invert_yaxis()
        if i:
            ax.tick_params(labelleft=False)
    matrix = np.array([[100*summary.loc[(d,m),"study"] for d in DOMAINS] for m in include])
    ax = axes[2]
    ax.imshow(matrix,vmin=0,vmax=100,cmap="Blues",aspect="auto")
    ax.set_xticks(range(len(DOMAINS)),DOMAINS.values(),fontsize=9)
    ax.set_yticks([])
    ax.set_title("Study pass rate by family",pad=14,fontsize=12,loc="left",weight="bold")
    for (i,j),v in np.ndenumerate(matrix):
        ax.text(j,i,f"{v:.2f}%",ha="center",va="center",fontsize=10,
                color="white" if v>57 else "#122337")
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
    fig.subplots_adjust(wspace=.15,left=.14,top=.85,bottom=.21,right=.98)
    fig.savefig(OUT/"comparison.png",dpi=175,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)


def main():
    summary = pd.read_csv(OUT/"audit_summary.csv").set_index(["domain","method"])
    pairs = pd.read_csv(OUT/"audit_paired.csv").set_index(["domain","baseline","metric"])
    assert set(summary.index)=={(d,m) for m in METHODS for d in DOMAINS}
    meta = json.loads((RAW/"completed.json").read_text())
    runs = pd.read_csv(OUT/"runs.csv")
    train = runs.drop_duplicates(["stage","recipe","seed"])
    rep = pd.read_csv(OUT/"replication.csv").groupby("seed").replicated.all()
    limits = pd.read_csv(OUT/"audit/limits.csv.gz")
    plot(summary)
    record = dict(recipe=meta["selected"],seconds=meta["seconds"],jobs=len(train),
                  active=int(train.active_steps.sum()),scheduled=int(train.planned.sum()),
                  minimum_smoke=int(train.smoke.min()),validation_checks=len(runs),
                  maximum_replay_drift=runs.filter(like="max_diff_").max().to_dict(),
                  replications=int(rep.sum()),confirmation_seeds=len(rep),
                  audit_scenarios=len(limits),audit_episodes=int(summary.episodes.sum()),
                  paired_tests=len(pairs))
    write(OUT/"evidence.json",record)
    lines = ["# Matched tariff audit","",
        f"Two Kaggle T4 workers finished {len(train)} runs in {meta['seconds']:.1f} seconds from "
        f"worker launch. The {meta['selected']} recipe won on validation B. "
        f"{rep.sum()} of {len(rep)} independent training seeds passed all replication tolerances. "
        f"Early terminations left {record['active']:,} active training decisions out of "
        f"{record['scheduled']:,} scheduled positions. Smoke runs are excluded.","",
        f"The comparison uses {len(limits)} fresh synthetic days and {record['audit_episodes']:,} "
        "controller-day observations, including independent training seeds. Supervision was off. "
        "Each controller saw the same cases. Cost uses simulated tariff units. A day passes if "
        "it finishes without shutdown and spends at most 14.4 minutes outside 20–24 °C. "
        "Study adds a mean absolute error of at most 0.8 °C from 22 °C.","",
        "![Comparison of cost, tracking and study passes](comparison.png)","",
        "The structured policy uses the original V4 family-specific confirmation weights. "
        "Without GRU retains the new controller's feedback, forecasts and guard, with zero learned "
        "correction. Oracle MPC has privileged information. Extreme cases use new equipment "
        "and disturbances drawn from a family included in the new training curriculum.",""]
    for domain,name in DOMAINS.items():
        days = limits[limits.domain==domain]
        row = summary.loc[(domain,"residual")]
        lines.extend([f"## {name}","",
            f"At least {days.impossible.sum()} of {len(days)} cases cannot pass even at the heating "
            f"and cooling limits. At least {days.forced_shutdown.sum()} force shutdown. "
            f"The hybrid failed {int(row.uncertified_failure_count)} runs beyond the proven limit. "
            "The bound is necessary only. Failures beyond it still require diagnosis.","",
            "| Controller | Cost | kWh | MAE °C | Outside min | Tariff | Study | Shutdown | Study range by seed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for key,label in METHODS.items():
            r = summary.loc[(domain,key)]
            spread = f"{r.study_min:.2%}–{r.study_max:.2%}" if r.episodes>len(days) else "—"
            lines.append(f"| {label} | {r.cost:.2f} | {r.kwh:.2f} | {r.mae:.3f} | {r.outside:.2f} | "
                         f"{r.success:.2%} | {r.study:.2%} | {r.catastrophic:.2%} | {spread} |")
        lines.extend(["","| New hybrid minus comparator | Bill change | Cost difference [95% CI] | "
                      "Adjusted p, cost | Study difference in pp [95% CI] | Adjusted p, study |",
                      "|---|---:|---:|---:|---:|---:|"])
        for key in ("recurrent","v4","zero_residual","PID","Nominal MPC"):
            cost = pairs.loc[(domain,key,"cost")]
            study = pairs.loc[(domain,key,"study")]
            lines.append(f"| {METHODS[key]} | {cost.percent:+.2f}% | {cost.delta:+.3f} "
                         f"[{cost.low:+.3f}, {cost.high:+.3f}] | {cost.holm:.3g} | "
                         f"{100*study.delta:+.2f} [{100*study.low:+.2f}, {100*study.high:+.2f}] | "
                         f"{study.holm:.3g} |")
        lines.append("")
    lines.extend(["## Reading the differences","",
        "Early shutdown stops billing. See [completed days](completed_days.csv) for the same-day "
        "cost comparison excluding every scenario with a shutdown for either method on any seed.",
        "",f"The pointwise intervals use 10,000 paired scenario bootstrap draws after averaging seeds. "
        f"Holm correction covers all {len(pairs)} two-sided signed-rank tests. The intervals condition "
        "on the fitted models. A difference with a small p-value can still be too small to matter.",
        "","[Protocol and commands](../../../docs/Residual_Protocol.md) · [Training](runs.csv) · "
        "[Selection](gpu/selection.csv) · [Development A](comparison_a.csv) · "
        "[Validation by seed](validation_seeds.csv) · [Confirmation](replication.csv) · "
        "[Audit by seed](audit_seeds.csv) · [Paired tests](audit_paired.csv) · "
        "[Stress types](audit_stress.csv) · [Physical limits](capacity.csv) · "
        "[Evaluation lock](audit/lock.json) · [Earlier Kaggle study](../kaggle/comparison.md)",""])
    (OUT/"tables.md").write_text("\n".join(lines),encoding="utf8")
    print(record)


if __name__=="__main__":
    main()
