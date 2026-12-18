"""Frozen confirmation policies on development tariffs and sensitivity examples."""
from dataclasses import replace
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from environment.tariff import load_tariff
from pure_v6.campaign import config
from pure_v6.data import MODELS,RESULTS,load
from pure_v6.evaluation import evaluate,load_actor
from scripts.accuracy import parameter_cases


def main():
    torch.set_num_threads(1)
    selected=json.loads((RESULTS/"selection/tariff.json").read_text())["winner"]
    actors=[load_actor(MODELS/"confirm"/selected/f"{seed}.pt") for seed in config()["confirmation_seeds"]]
    nominal=load("test","b")
    original=load_tariff()
    average=float(np.mean(original.hourly_prices))
    settings={"published":original,"flat":replace(original,hourly_prices=[average]*24),
              "steep":replace(original,hourly_prices=[max(.2,average+1.5*(p-average)) for p in original.hourly_prices])}
    data=[]
    for label,tariff in settings.items():
        pairs=[evaluate(nominal,"tariff","PID","test",tariff=tariff)[0]]
        for actor,recipe,seed in actors:
            pairs.append(evaluate(nominal,"tariff","Tier A","test",actor=actor,recipe=recipe,seed=seed,tariff=tariff)[0])
        data.append(pd.concat(pairs).assign(schedule=label))
    episodes=pd.concat(data,ignore_index=True)
    episodes.to_csv(RESULTS/"tariff_mechanism.csv",index=False)
    episodes.groupby(["schedule","method"])[["cost","outside","kwh","kwh_peak","kwh_prepeak","study","tariff","catastrophic"]].mean().to_csv(
        RESULTS/"tariff_mechanism_summary.csv")
    cases,_=parameter_cases(64)
    sens=pd.concat([evaluate(cases,"tariff","Tier A","sensitivity",actor=actor,recipe=r,seed=s)[0]
                    for actor,r,s in actors],ignore_index=True)
    assert len(sens)==320
    sens.to_csv(RESULTS/"sensitivity_320.csv",index=False)
    actor,r,seed=actors[0]
    trace=[]
    for method in ("Tier A","PID"):
        kwargs=dict(actor=actor,recipe=r,seed=seed) if method=="Tier A" else {}
        _,history=evaluate(nominal[:1],"tariff",method,"test",trace=True,**kwargs)
        trace.extend(history)
    frame=pd.concat(trace,ignore_index=True)
    frame.to_csv(RESULTS/"tariff_day_trace.csv",index=False)
    fig,axes=plt.subplots(5,1,sharex=True,figsize=(9,10),layout="constrained")
    labels={"indoor":"Temperature (°C)","price":"Published unit price","action":"Applied action",
            "energy":"Energy per step (kWh)","cost":"Cumulative simulated bill"}
    for ax,field in zip(axes,labels,strict=True):
        for name,group in frame.groupby("method"):
            ax.plot(group.tick/12,group[field],label=name)
        ax.set_ylabel(labels[field])
        ax.grid(alpha=.2)
    for y in (20,24):
        axes[0].axhline(y,color="gray",linestyle="--")
    axes[0].legend()
    axes[-1].set_xlabel("Hour")
    fig.savefig(RESULTS/"tariff_day.png",dpi=145)
    plt.close(fig)
    window=frame.assign(period=np.where(frame.price>=3,"high_price","other"))
    window.groupby(["method","period"])[["energy","indoor","action"]].agg(["mean","sum"]).to_csv(
        RESULTS/"tariff_day_load_shift.csv")
    selected_goal=json.loads((RESULTS/"selection/goal.json").read_text())["winner"]
    go,gr,gs=load_actor(MODELS/"confirm"/selected_goal/f"{config()['confirmation_seeds'][0]}.pt")
    cases=load("goal_robustness","b")[:1]
    traces=[]
    for method in ("Tier A","PID"):
        options=dict(actor=go,recipe=gr,seed=gs) if method=="Tier A" else {}
        _,history=evaluate(cases,"goal",method,"goal_robustness",trace=True,**options)
        traces+=history
    goal=pd.concat(traces,ignore_index=True)
    goal.to_csv(RESULTS/"goal_matched_trace.csv",index=False)
    fig,axes=plt.subplots(2,1,sharex=True,figsize=(8,5),layout="constrained")
    for method,part in goal.groupby("method"):
        axes[0].plot(5*(part.tick+1),part.indoor,label=method)
        axes[1].step(5*part.tick,part.action,where="post",label=method)
    axes[0].axhspan(21.8,22.2,color="#37835b",alpha=.18)
    axes[0].legend()
    axes[0].set_ylabel("Temperature (°C)")
    axes[1].set(ylabel="Applied action",xlabel="Minutes")
    folder=RESULTS/"diagnostic_figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/"goal_matched_trace.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    main()
