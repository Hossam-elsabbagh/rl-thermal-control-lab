"""Lock recipe selection on independent validation before confirmation training."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from pure_v6.campaign import config,domains
from pure_v6.data import ROOT,RESULTS,load,write
from pure_v6.evaluation import evaluate,load_actor


def score(frame,task):
    if task=="goal":
        return 100*frame.success.astype(float)-100*frame.catastrophic-.025*frame.minutes
    return (-frame.cost-.4*frame.outside-100*frame.catastrophic
            -30*(~frame.tariff)-7*(~frame.study))


def score_interval(frame,task):
    scored=frame.assign(utility=score(frame,task))
    rng=np.random.default_rng(5184)
    draws=np.zeros(10_000)
    means=[]
    for _,part in scored.groupby("family"):
        values=part.groupby("scenario").utility.mean().to_numpy()
        means.append(values.mean())
        draws+=rng.choice(values,size=(len(draws),len(values)),replace=True).mean(1)
    draws/=len(means)
    return dict(average=float(np.mean(means)),lcb=float(np.percentile(draws,2.5)),
                ucb=float(np.percentile(draws,97.5)),seeds=int(frame.seed.nunique()),
                scenario_count=int(frame.scenario.nunique()))


def collect(name,stage="search",split="a"):
    seeds=config()["confirmation_seeds"] if stage=="confirm" else config()["search_seeds"]
    path=RESULTS/"runs"/stage/name
    parts=[]
    for seed in seeds:
        folder=path/str(seed)
        if not (folder/"run.json").exists():
            raise FileNotFoundError(f"Missing declared seed {name}:{seed}")
        status=json.loads((folder/"run.json").read_text())
        assert status["status"]=="complete"
        validation=folder/f"validation_{split}.csv"
        if split=="a" or stage=="confirm" or validation.exists():
            data=pd.read_csv(validation)
        else:
            actor,r,seed=load_actor(ROOT/status["model"])
            data=pd.concat([evaluate(load(family,split),r.task,name,family,actor=actor,recipe=r,seed=seed)[0]
                            for family in domains(r.task,split)])
            with validation.open("x",encoding="utf8",newline="") as stream:
                data.to_csv(stream,index=False)
        if set(data.seed)!={seed} or set(data.method)!={name} or data.scenario.nunique()!=len(data):
            raise ValueError(f"Unexpected validation keys: {validation}")
        parts.append(data)
    return pd.concat(parts,ignore_index=True)


def rank(task,names,phase):
    destination=RESULTS/"selection"
    destination.mkdir(exist_ok=True,parents=True)
    if phase=="b" and (destination/f"{task}.json").exists():
        raise FileExistsError("The recipe was already frozen")
    rows=[]
    for name in names:
        a=collect(name)
        rows.append(dict(task=task,recipe=name,split="a",**score_interval(a,task)))
    shortlist=sorted(rows,key=lambda row:(-row["lcb"],row["recipe"]))[:2]
    if phase=="b":
        for row in shortlist:
            name=row["recipe"]
            b=collect(name,split="b")
            rows.append(dict(task=task,recipe=name,split="b",**score_interval(b,task)))
        best=max((r for r in rows if r["split"]=="b"),key=lambda row:row["lcb"])
        write(destination/f"{task}.json",{"winner":best["recipe"],"shortlist":[r["recipe"] for r in shortlist],
              "search_seeds":config()["search_seeds"],"confirmation_seeds":config()["confirmation_seeds"],
              "post_selection_tariff_budget":config()["tariff_extension_steps"] if task=="tariff" else None,
              "bootstrap_samples":10000,"rankings":rows})
    pd.DataFrame(rows).sort_values(["split","lcb"],ascending=[True,False]).to_csv(destination/f"{task}_{phase}.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=["goal","tariff"])
    parser.add_argument("phase",choices=["a","b"])
    parser.add_argument("--recipes",required=True,nargs="+")
    opts=parser.parse_args()
    torch.set_num_threads(1)
    rank(opts.task,opts.recipes,opts.phase)
