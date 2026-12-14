"""Paired continuous evaluation with independent test seeds and a small learning experiment."""
import argparse
import csv
import hashlib
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
import subprocess
import time

import numpy as np

from scripts.evidence_v3 import holm
from scripts.paired_statistics import signed_rank
from .experiment import Fault, Scenario, run
from .inputs import fingerprint

FAMILIES = ("typical","winter","heatwave","unseen")
RESPONSES = (0.,.15,.25,.5,.75)
MODEL_SEEDS = (11,29,47)


def measure(job):
    scenario, method, response = job
    return run(scenario,method,response=response)[0]


def utility(metrics):
    # One-step sequential bandit over site policies. Keep physical constraints in the supervisor.
    return -(metrics["cost"]+.5*metrics["degree_hours"]+.05*metrics["switches"]
             +10*metrics["hard_bound_steps"])


def learn(data, seed):
    rng = random.Random(seed)
    values = {a:0. for a in RESPONSES}
    counts = {a:0 for a in RESPONSES}
    history = []
    for index in rng.sample(range(len(data)),len(data)):
        candidates = data[index]
        untried = [a for a in RESPONSES if not counts[a]]
        action = (rng.choice(untried) if untried else rng.choice(RESPONSES)
                  if rng.random()<.2 else max(RESPONSES,key=values.get))
        reward = utility(candidates[action])
        counts[action] += 1
        values[action] += (reward-values[action])/counts[action]
        history.append(dict(scenario=candidates[action]["seed"],response=action,reward=reward))
    return max(RESPONSES,key=values.get),history


def pairs(rows):
    comparisons = []
    for family in FAMILIES:
        family_rows = [r for r in rows if r["family"]==family]
        for baseline in ("pi","forecast_pi"):
            reference = {r["seed"]:r for r in family_rows if r["controller"]==baseline}
            for metric in ("cost","mae","outside_minutes","degree_hours","peak_kw"):
                differences = []
                for case,control in sorted(reference.items()):
                    candidate = [r[metric] for r in family_rows if r["seed"]==case and
                                 r["controller"]=="learned_forecast_pi"]
                    differences.append(mean(candidate)-control[metric])
                d = np.asarray(differences)
                boot = np.random.default_rng(442).choice(d,size=(10000,len(d)),replace=True).mean(1)
                low,high = np.percentile(boot,[2.5,97.5])
                comparisons.append(dict(family=family,baseline=baseline,metric=metric,
                    scenarios=len(d),mean_difference=d.mean(),low95=low,high95=high,**signed_rank(d)))
    for row,p in zip(comparisons,holm([row["p"] for row in comparisons]),strict=True):
        row["holm"]=p
    return comparisons


def write_csv(path, records):
    with path.open("x",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def evaluate(dest, budget, workers):
    start = time.perf_counter()
    n_train,n_test,days = {"smoke":(8,2,1),"standard":(24,8,7),"full":(48,16,30)}[budget]
    dest.mkdir(parents=True,exist_ok=False)
    training = [Scenario(41000+i,FAMILIES[i%3],1) for i in range(n_train)]
    testing = [Scenario(61000+100*j+i,f,days,
                         (Fault("frozen",100,114),Fault("reject",100,105),
                          Fault("missing_forecast",210,230),Fault("disconnect",305,310))
                         if i%2==1 else ())
               for j,f in enumerate(FAMILIES) for i in range(n_test)]
    assert {s.seed for s in training}.isdisjoint(s.seed for s in testing)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        print(f"Training: {n_train*len(RESPONSES)} one-day rollouts in {workers} workers",flush=True)
        jobs = [(s,"forecast_pi",a) for s in training for a in RESPONSES]
        training_results = list(pool.map(measure,jobs))
        data = [dict(zip(RESPONSES,training_results[i:i+len(RESPONSES)],strict=True))
                for i in range(0,len(training_results),len(RESPONSES))]
        # Retain all training-bank responses for reproducibility. The bandit sees one reward per round.
        choices = {s:learn(data,s) for s in MODEL_SEEDS}
        source_digests = {str(path.name):hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                          for path in sorted(Path(__file__).parent.glob("*.py"))}
        lock = {"base_commit":subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip(),
                "source_sha256_lf":source_digests,"test_cases":[
                    {"seed":s.seed,"family":s.family,"faults":[vars(f) for f in s.faults]} for s in testing],
                "budget":budget,"training":[s.seed for s in training],"test":[s.seed for s in testing],
                "models":{s:a for s,(a,_) in choices.items()},"days":days}
        (dest/"lock.json").write_text(json.dumps(lock|{"sha256":fingerprint(lock)},indent=2),encoding="utf8")
        print(f"Evaluation: {len(testing)} new scenarios, {days} continuous days each",flush=True)
        eval_jobs = [(s,m,None,None) for s in testing for m in ("pi","forecast_pi")]
        eval_jobs += [(s,"forecast_pi",a,seed) for s in testing for seed,(a,_) in choices.items()]
        rows = []
        faults = []
        for job,r in zip(eval_jobs,pool.map(measure,[job[:3] for job in eval_jobs]),strict=True):
            if not r["complete"]:
                raise RuntimeError("Incomplete evaluation exposure")
            _,m,a,seed = job
            for event in r.pop("faults"):
                faults.append(event|{"scenario":r["seed"],"algorithm":m,"learning_seed":seed})
            rows.append(r|{"controller":m if seed is None else "learned_forecast_pi",
                           "learning_seed":seed,"selected_response":a})
    write_csv(dest/"scenarios.csv",rows)
    write_csv(dest/"paired.csv",pairs(rows))
    if faults:
        write_csv(dest/"faults.csv",faults)
    write_csv(dest/"learning.csv",[r|{"learning_seed":s} for s,(_,history) in choices.items() for r in history])
    (dest/"runtime.json").write_text(json.dumps({"seconds":time.perf_counter()-start,"workers":workers,
        "episodes":len(rows),"independent_scenarios":len(testing),"training_rollouts":len(training_results)},
        indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--budget",choices=["smoke","standard","full"],default="smoke")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    evaluate(args.output,args.budget,args.workers)
