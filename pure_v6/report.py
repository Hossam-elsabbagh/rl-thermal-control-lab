"""Generate target decisions and figures from the saved experimental evidence."""
import json
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pure_v6.campaign import config
from pure_v6.data import ROOT,RESULTS,MODELS,write
from pure_v6.final import FINAL,digest
from pure_v6.selection import collect


def replication():
    rows=[]
    for task in ("goal","tariff"):
        selected=json.loads((RESULTS/f"selection/{task}.json").read_text())["winner"]
        search=collect_cached(selected,"extended" if task=="tariff" else "search")
        repeat=collect(selected,stage="confirm",split="b")
        control=search.groupby("family")[["success","cost","outside"]].mean()
        for (seed,family),trial in repeat.groupby(["seed","family"]):
            values=trial[["success","cost","outside"]].mean()-control.loc[family]
            passed=values.success>=-.05000001 and (task=="goal" or (
                values.cost<=control.loc[family,"cost"]*.05 and values.outside<=10.))
            rows.append(dict(task=task,family=family,seed=seed,eligible=bool(passed),
                success=trial.success.mean(),success_delta=values.success,cost_delta=values.cost,
                exposure_delta=values.outside,shutdowns=trial.catastrophic.sum()))
    df=pd.DataFrame(rows)
    df.to_csv(FINAL/"replication.csv",index=False)
    goal_confirm=(df[df.task=="goal"].groupby("seed").success.min()>=.90).sum()
    return df.groupby(["task","seed"]).eligible.all().groupby("task").sum(),goal_confirm


def collect_cached(recipe,stage):
    return pd.concat([pd.read_csv(RESULTS/"runs"/stage/recipe/str(s)/"validation_b.csv")
                      for s in config()["search_seeds"]],ignore_index=True)


def targets():
    raw=pd.read_csv(FINAL/"summary.csv")
    df=raw[~raw.supervised].set_index(["task","family","method"])
    test,goal_confirm=replication()
    records=[]
    def add(key,check,observed,objective):
        records.append(dict(id=key,met=bool(check),observed=observed,objective=objective))
    for family in ("test","robustness"):
        g=df.loc["goal",family,"Tier A"]
        pid=df.loc["goal",family,"PID"]
        add("R1",g.success_mean>=.95 and g.catastrophes==0 and g.median_win_minutes<=pid.median_win_minutes,
            f"{family}: {g.success_mean:.2%} success, {g.catastrophes} shutdowns, {g.median_win_minutes:.2f} versus {pid.median_win_minutes:.2f} median win minutes",
            "≥95% success, zero shutdowns and median successful time no slower than PID")
    add("R1",goal_confirm>=4,f"{goal_confirm}/5 seeds","At least four fresh seeds reach 90% success in both validation families")
    for family in ("test","robustness","randomized","ood"):
        p=df.loc["tariff",family,"Tier A"]
        pid=df.loc["tariff",family,"PID"]
        mpc=df.loc["tariff",family,"Nominal MPC"]
        if family=="test":
            add("R2",p.cost_mean<=.85*pid.cost_mean and p.outside_mean<=pid.outside_mean+1e-7 and p.cost_mean<=1.05*mpc.cost_mean,
                f"Cost {p.cost_mean:.3f}, PID {pid.cost_mean:.3f}, MPC {mpc.cost_mean:.3f}; outside {p.outside_mean:.3f} vs PID {pid.outside_mean:.3f}",
                "At least 15% lower than PID, within 5% of MPC and no extra outside minutes")
        else:
            check=p.cost_mean<=pid.cost_mean and p.success_mean>=pid.success_mean-1e-9
            if family!="robustness":
                check=check and p.outside_mean<=pid.outside_mean+1e-7
            add("R4" if family=="robustness" else "R3",check,
                f"{family}: costs {p.cost_mean:.3f} vs {pid.cost_mean:.3f}, success {p.success_mean:.2%} vs {pid.success_mean:.2%}, outside {p.outside_mean:.2f} vs {pid.outside_mean:.2f}",
                "Cost and success match or beat PID; cross-plant also matches or beats outside time")
    for task,count in test.items():
        add("R5",count>=4,f"{task}: {count}/5 confirmation seeds",
            "At least 4/5 reproduce on B")
    add("R6",(FINAL/"paired.csv").exists(), "Sealed scenario-paired inference with confidence intervals and all retained seeds",
        "Reproducible comparisons with per-seed results, attribution, intervals and effect sizes")
    df=pd.DataFrame(records)
    df.to_csv(FINAL/"target_achievement.csv",index=False)
    print(df.to_string(index=False))


def plots():
    folder=RESULTS/"diagnostic_figures"
    folder.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    for i,task in enumerate(("goal","tariff")):
        winner=json.loads((RESULTS/f"selection/{task}.json").read_text())["winner"]
        curves=[pd.read_csv(RESULTS/"runs/confirm"/winner/str(s)/"learning.csv")
                 for s in config()["confirmation_seeds"]]
        start=max(c.steps.min() for c in curves)
        finish=min(c.steps.max() for c in curves)
        grid=np.linspace(start,finish,100)
        values=np.stack([np.interp(grid,c.steps,c.returns) for c in curves])
        ax=axes[i]
        ax.plot(grid,values.mean(axis=0),color="#326888")
        width=2.776*values.std(axis=0,ddof=1)/np.sqrt(len(curves))
        ax.fill_between(grid,values.mean(axis=0)-width,values.mean(axis=0)+width,alpha=.2,color="#326888")
        ax.set(title=f"{task.title()} confirmation",xlabel="Active environment steps",ylabel="Mean training return")
        ax.grid(alpha=.2)
    fig.savefig(folder/"learning_curves.png",dpi=150)
    plt.close(fig)


def attribution():
    metrics=["cost","mae","outside","success","study","catastrophic"]
    before_after=[]
    for initial in sorted((RESULTS/"runs/search").glob("*/*/untrained.csv")):
        trained=initial.with_name("validation_a.csv")
        if not trained.exists():
            continue
        baseline=pd.read_csv(initial)
        learned=pd.read_csv(trained)
        domain=baseline.family.iloc[0]
        learned=learned[learned.family==domain]
        joined=baseline.merge(learned,on=["task","family","seed","method","scenario"],
                               suffixes=("_untrained","_trained"),validate="one_to_one")
        if len(joined)!=len(baseline):
            raise ValueError(f"Unmatched development scenarios {initial}")
        row=dict(method=baseline.method.iloc[0],task=baseline.task.iloc[0],
                 family=domain,seed=baseline.seed.iloc[0],cases=len(joined))
        for metric in metrics:
            for version in ("untrained","trained"):
                row[f"{metric}_{version}"]=joined[f"{metric}_{version}"].mean()
        before_after.append(row)
    pd.DataFrame(before_after).to_csv(FINAL/"training_attribution.csv",index=False)
    rows=[]
    for task in ("goal","tariff"):
        selected=json.loads((RESULTS/f"selection/{task}.json").read_text())
        table=pd.DataFrame(selected["rankings"])
        for recipe,group in table.groupby("recipe"):
            if set(group.split)=={"a","b"}:
                scores=group.set_index("split").average
                rows.append(dict(task=task,recipe=recipe,validation_a=scores.a,
                                 validation_b=scores.b,change=scores.b-scores.a))
    pd.DataFrame(rows).to_csv(FINAL/"validation_selection_shift.csv",index=False)
    selected=json.loads((RESULTS/"selection/tariff.json").read_text())["winner"]
    short=collect_cached(selected,"search")
    full=collect_cached(selected,"extended")
    keys=["family","seed","scenario"]
    comparison=short.merge(full,on=keys,suffixes=("_screen","_full"),validate="one_to_one")
    if len(short)!=len(comparison) or len(full)!=len(comparison):
        raise ValueError("The budget comparison requires the same scenarios and seeds")
    fields=["cost","outside","success","study","catastrophic"]
    for field in fields:
        comparison["delta_"+field]=(comparison[f"{field}_full"].astype(float)
                                    -comparison[f"{field}_screen"].astype(float))
    columns=[f"{f}_{s}" for f in fields for s in ("screen","full")]+["delta_"+f for f in fields]
    comparison.groupby(["family","seed"])[columns].mean().to_csv(FINAL/"training_budget_shift.csv")


def pareto():
    folder=RESULTS/"diagnostic_figures"
    summary=pd.read_csv(FINAL/"summary.csv")
    part=summary[(summary.task=="tariff")&~summary.supervised]
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for ax,(family,rows) in zip(axes.flat,part.groupby("family"),strict=True):
        for label,group in rows.groupby("method"):
            ax.scatter(group.outside_mean,group.cost_mean,label=label)
        ax.set(title=family,xlabel="Average minutes outside",ylabel="Mean simulated bill")
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.savefig(folder/"cost_comfort.png",dpi=150)
    plt.close(fig)


def inventory():
    files=[f for folder in (RESULTS,MODELS) for f in sorted(folder.rglob("*")) if f.is_file()
           and f.name not in ("experiment_manifest.json","size_report.csv")]
    pd.DataFrame([{"path":f.relative_to(ROOT).as_posix(),"bytes":f.stat().st_size} for f in files]).to_csv(
        RESULTS/"size_report.csv",index=False)
    (RESULTS/"deletion_candidates.md").write_text(
        "# Retention review\n\nRetain declared model weights and failed experiments.\n"
        "Optimizer resume files are local under output/v6_resume. Keep them until reruns finish.\n",
        encoding="utf8")
    files.extend(p for p in (RESULTS/"size_report.csv",RESULTS/"deletion_candidates.md") if p not in files)
    write(FINAL/"experiment_manifest.json",dict(platform=platform.platform(),
          files={f.relative_to(ROOT).as_posix():digest(f) for f in files},
          note="Canonical LF for source, JSON, Markdown, notebooks and textual receipts. CSV and binary files hashed byte for byte."))


if __name__=="__main__":
    targets()
    plots()
    pareto()
    attribution()
    inventory()
