"""Matched inference for Tier A policies and separate reference controllers."""
import json

import numpy as np
import pandas as pd
import torch

from controllers.feedback_v4 import Feedback
from environment.batch_v4 import Bank
from pure_v6.data import ROOT
from pure_v6.observation import WIDTH
from pure_v6.policy import Actor
from pure_v6.simulation import Simulation
from pure_v6.training import Recipe


def load_actor(path):
    item=torch.load(path,map_location="cpu",weights_only=True)
    recipe=Recipe(**item["recipe"])
    actor=Actor(WIDTH+2*recipe.forecast,recipe.width,recipe.algorithm=="sac")
    actor.load_state_dict(item["actor"])
    return actor.eval(),recipe,item["seed"]


def causal_baseline_features(bank,tariff,horizon=24):
    """Supply current outdoor persistence and published prices to V4 comparison references."""
    prices=np.asarray(tariff.hourly_prices)
    ticks=np.arange(288)
    future=(ticks[:,None]+np.arange(1,horizon+1)[None,:])//12%24
    ratio=prices[future]/prices[(ticks//12)%24,None]
    ambient=bank.ambient[:288]
    features=np.stack([ambient,np.zeros_like(ambient),220*(ambient-22)],axis=-1)
    bank.tables={(horizon,tuple(tariff.hourly_prices)):
                 (features,ratio.argmax(axis=1)+1,ratio.max(axis=1),np.zeros_like(ambient))}


def v4_options(task,method,family):
    archive=ROOT/"results/v4"
    if method=="V4 structured":
        key="goal" if task=="goal" else {"test":"tariff","robustness":"stress"}.get(family,"cross")
        selection=json.loads((archive/"selection.json").read_text())["recipes"][key]["confirmed"]
        model=json.loads((ROOT/"models/v4"/(selection+".json")).read_text())
        return model["name"],np.asarray(model["theta"]),list(model["seeds"]),None
    name="goal" if task=="goal" else "tariff"
    conf=json.loads((archive/f"{name}_baselines.json").read_text())[method]
    return method,np.asarray([conf["weights"]]),[0],conf["gains"]


@torch.no_grad()
def evaluate(cases,task,method,family, *, actor=None,recipe=None,seed=0,supervise=False,
             tariff=None,trace=False):
    bank=Bank(cases)
    reference=actor is None
    if reference:
        name,weights,seeds,gains=v4_options(task,method,family)
        causal_baseline_features(bank,tariff or bank.tariff)
    else:
        seeds=[seed]
    ids=np.tile(np.arange(len(cases)),len(seeds))
    sim=Simulation(bank,task,ids,0 if reference else recipe.forecast,supervise=supervise,tariff=tariff)
    b=sim.batch
    if reference:
        policy=Feedback(b,name,np.repeat(weights,len(cases),axis=0),gains or (.55,1.2),24)
    cost,energy,outside,abserr,peak,violation_max,variation=(np.zeros(len(ids)) for _ in range(7))
    records=[]
    for tick in range(288):
        before,prev=b.t.copy(),b.u.copy()
        if reference:
            b.measured=sim.sensor.last.copy()
            b.valid=sim.obs[:,1].astype(bool)
            action=policy.act(b)
        else:
            action=actor(torch.from_numpy(sim.obs)).numpy()
        sim.step(action)
        cost+=b.cost
        energy+=b.energy
        outside+=b.outside/60
        abserr+=(abs(before-b.target)+abs(b.t-b.target))/2*b.duration
        peak=np.maximum(peak,np.divide(3600*b.energy,b.duration,out=np.zeros_like(energy),where=b.duration>0))
        violation_max=np.maximum(violation_max,np.maximum(b.lower-b.t,b.t-b.upper))
        variation+=abs(b.u-prev)
        if trace:
            records.append(pd.DataFrame(dict(tick=tick,scenario=[cases[i].identifier for i in ids],
                indoor=b.t.copy(),price=b.tariff.price(tick),action=b.u.copy(),request=action,energy=b.energy.copy(),
                cost=cost.copy(),outside=outside.copy(),lower=b.lower,upper=b.upper,
                supervised=supervise,method=method,seed=np.repeat(seeds,len(cases)))))
        if b.done.all():
            break
    mae=abserr/np.maximum(1.,b.elapsed)
    tariff_success=~b.cat&(b.elapsed>=86400-1e-7)&(outside<=14.4+1e-7)
    return pd.DataFrame(dict(scenario=[cases[i].identifier for i in ids],kind=[cases[i].kind for i in ids],
        method=method,seed=np.repeat(seeds,len(cases)),family=family,task=task,supervised=supervise,
        success=b.won if task=="goal" else tariff_success,study=tariff_success&(mae<=.8),
        mae_at_most_point_eight=mae<=.8,tariff=tariff_success,catastrophic=b.cat,
        minutes=b.elapsed/60,outside=outside,cost=cost,kwh=energy,mae=mae,
        peak_kw=peak,violation_max=violation_max,variation=variation)), records
