"""Validation A only. Retain every setting including the V3 reference PID."""
import json
import numpy as np
import pandas as pd

from scripts.v4_train import CFG, OUT, pool, evaluate, write


def tune(family):
    goal = family=="goal"
    task = "goal" if goal else "tariff"
    settings = {"PID":[(.55,1.2),(.75,1.2),(.45,.6),(.85,2.0)]}
    if not goal:
        settings.update({"Feed-forward PID":[(.75,), (1.,)],
                         "Nominal MPC":[(.18,),(.35,),(.65,)],
                         "Oracle MPC":[(.18,),(.35,),(.65,)]})
    records = []
    selected = {"Thermostat":dict(gains=[.55,1.2],weights=[0.]*8)}
    for label, candidates in settings.items():
        scored = []
        for option in candidates:
            gains = option if label=="PID" else (.55,.5)
            w = [option[0],1.,1.,1.,.65,0.,0.,0.]
            metrics = pd.concat([evaluate(pool("a",f),task,label,[w],[0],gains=gains)
                                 for f in CFG["evaluation"][family]])
            objective = (-metrics.success.mean(),metrics.catastrophic.sum(),metrics.minutes.median()
                         if goal else metrics.cost.mean()+.75*metrics.outside.mean())
            records.append(dict(controller=label,setting=str(option),**metrics.mean(numeric_only=True).to_dict()))
            scored.append((objective,dict(gains=list(gains),weights=w)))
        selected[label] = min(scored,key=lambda x:x[0])[1]
    pd.DataFrame(records).to_csv(OUT/f"{family}_tuning.csv",index=False)
    write(OUT/f"{family}_baselines.json",selected)
    return selected


if __name__=="__main__":
    import sys
    for arg in sys.argv[1:]:
        print(arg,tune(arg))
