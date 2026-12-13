"""Summaries for all structured search attempts, matched neural trials and price mechanisms."""
from dataclasses import replace
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from environment.tariff import load_tariff
from scripts.v4_train import OUT, MODELS, pool, evaluate, rollout
from scripts.v4_selection import load
from scripts.v4_sensitivity import replay


def reports():
    records, curves = [],[]
    for p in sorted(MODELS.glob("*.json")):
        m=load(p.stem)
        if m["smoke"] or "_repeat" in p.stem:
            continue
        curves.append(pd.read_csv(OUT/(p.stem+"_curve.csv")).assign(recipe=p.stem,family=m["family"]))
        for s in ("a","b"):
            f=OUT/(p.stem+"_"+s+".csv.gz")
            if not f.exists():
                continue
            df=pd.read_csv(f)
            table=df.groupby(["family","recipe","seed","stage"]).mean(numeric_only=True).reset_index()
            records.append(table.assign(training_seconds_all_seeds=m["seconds"],
                  trained_steps=table.seed.map(dict(zip(m["seeds"],m["steps"])))))
    pd.concat(records).to_csv(OUT/"attempts_per_seed.csv",index=False)
    neural=[]
    for p in sorted(OUT.glob("*_development.csv")):
        df=pd.read_csv(p)
        train=pd.read_csv(p.with_name(p.name.replace("development","learning")))
        result=df.groupby(["method","seed"]).mean(numeric_only=True).reset_index()
        neural.append(result.assign(seconds=train.seconds.iloc[-1],budget=train.steps.sum()))
    table=pd.concat(neural)
    assert len(table)==25 and table.budget.nunique()==1
    table.to_csv(OUT/"neural_per_seed.csv",index=False)
    print(table.groupby("method")[["success","cost","outside","seconds"]].mean())
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    totals=pd.concat(curves)
    for ax,(fam,frame) in zip(axes.flat,totals.groupby("family")):
        for recipe,df in frame.groupby("recipe"):
            group=df.groupby("update")
            center=group.score.mean().to_numpy()
            radius=2.776*group.score.sem().to_numpy()
            steps=group.steps.mean().to_numpy()
            ax.plot(steps,center,label=recipe.replace(fam+"_",""))
            ax.fill_between(steps,center-radius,center+radius,alpha=.08)
        ax.set(xscale="log",title=fam,xlabel="Transitions per seed",ylabel="Training utility")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT/"learning.png",dpi=130)


def mechanism(label):
    m=load(label)
    bank=pool("b","test")
    config=json.loads((OUT/"tariff_baselines.json").read_text())["PID"]
    tariff=load_tariff()
    base=tariff.hourly_prices
    frames,profiles=[],[]
    for name,price in [("flat",[np.mean(base)]*24),("actual",base),("steep",[1+2*(v-1) for v in base])]:
        schedule=replace(tariff,hourly_prices=price)
        for ctl,w,seeds,options in [("PID",[config["weights"]],[0],dict(gains=config["gains"])),
                                      (m["name"],m["theta"],m["seeds"],dict(horizon=m["horizon"]))]:
            df=evaluate(bank,"tariff",ctl,w,seeds,tariff=schedule,**options)
            frames.append(df.assign(schedule=name))
            trace=[]
            rollout(bank,"tariff",ctl,np.array(w[0]),ids=[0],tariff=schedule,trace=trace,**options)
            profile=pd.DataFrame(trace,columns=["step","room","action","kwh","cost","price"])
            profiles.append(profile.assign(schedule=name,controller=ctl,seed=seeds[0],
                                           scenario=bank.cases[0].identifier))
    df=pd.concat(frames)
    df.to_csv(OUT/"price_episodes.csv.gz",index=False)
    mean=df.groupby(["schedule","controller"])[["cost","kwh","outside","success"]].mean()
    mean.to_csv(OUT/"price_summary.csv")
    profiles=pd.concat(profiles)
    profiles.to_csv(OUT/"day.csv",index=False)
    fig,axes=plt.subplots(3,1,figsize=(10,6),sharex=True)
    for label,g in profiles.query("schedule=='actual'").groupby("controller"):
        for ax,metric in zip(axes,["room","kwh","price"]):
            ax.plot(g.step/12,g[metric],label=label)
            ax.set_ylabel(metric)
    axes[0].legend()
    axes[2].set_xlabel("Hour")
    fig.tight_layout()
    fig.savefig(OUT/"day.png")
    print(mean)


if __name__=="__main__":
    recipes=json.loads((OUT/"selection.json").read_text())["recipes"]
    reports()
    mechanism(recipes["tariff"]["confirmed"])
    replay(recipes["cross"]["confirmed"])
