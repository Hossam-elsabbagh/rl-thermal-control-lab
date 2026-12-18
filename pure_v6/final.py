"""Hash-lock the evaluation inputs and evaluate each final batch only once."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from environment.batch_v4 import Bank
from scripts.evidence_v3 import holm
from scripts.paired_statistics import signed_rank
from scripts.v4_residual_audit import physical_bounds
from pure_v6.campaign import config,domains
from pure_v6.data import ROOT,RESULTS,manifest_digest,load,sha,write
from pure_v6.evaluation import evaluate,hybrid_weights,load_actor

FINAL=RESULTS/"final"
LOCK=FINAL/"evaluation_lock.json"
KEYS=["task","family","method","supervised"]
FIELDS=["success","study","mae_at_most_point_eight","tariff","catastrophic","cost","kwh","mae","outside","minutes",
        "peak_kw","violation_max","variation"]


def digest(path):
    data=path.read_bytes()
    if path.suffix in (".py",".json",".md",".ipynb",".sha256",".started"):
        data=data.replace(b"\r\n",b"\n")
    return sha(data)


def seal():
    if LOCK.exists():
        return verify_lock()
    purity=subprocess.run([sys.executable,"-m","pytest","-q","tests/test_purity_v6.py"],
                           cwd=ROOT,capture_output=True,text=True,check=True).stdout
    selected={}
    paths=[*sorted((ROOT/"pure_v6").glob("*.py")),ROOT/"config/observation_contract_v6.json",
           ROOT/"config/training_v6.json",ROOT/"environment/batch_v4.py",ROOT/"environment/tariff.py",
           ROOT/"environment/plant.py",ROOT/"controllers/feedback_v4.py",
           ROOT/"controllers/residual_v4.py",ROOT/"results/v4/residual/gpu/completed.json",
           ROOT/"controllers/adaptive_v4.py",ROOT/"tests/test_purity_v6.py",
           ROOT/"scripts/v4_residual_audit.py",
           ROOT/"results/v4/selection.json",RESULTS/"baseline_selection.json"]
    paths.extend(hybrid_weights(s) for s in (7001,7003,7009,7013,7019))
    for task in ("goal","tariff"):
        path=RESULTS/"selection"/f"{task}.json"
        paths.append(path)
        decision=json.loads(path.read_text())
        name=decision["winner"]
        full_budget=decision["post_selection_tariff_budget"] if task=="tariff" else None
        runs=[]
        for seed in config()["confirmation_seeds"]:
            receipt=RESULTS/"runs/confirm"/name/str(seed)/"run.json"
            run=json.loads(receipt.read_text())
            assert run["status"]=="complete" and run["seed"]==seed
            if full_budget is not None:
                assert run["recipe"]["steps"]==full_budget and run["steps"]>=full_budget
            paths.extend([receipt,ROOT/run["model"]])
            runs.append(run)
        if full_budget is not None:
            for seed in config()["search_seeds"]:
                receipt=RESULTS/"runs/extended"/name/str(seed)/"run.json"
                run=json.loads(receipt.read_text())
                assert run["status"]=="complete" and run["seed"]==seed
                assert run["recipe"]["steps"]==full_budget and run["steps"]>=full_budget
                paths.extend([receipt,ROOT/run["model"]])
        selected[task]={"recipe":name,"runs":runs}
    for name in ("goal","tariff","cross","stress"):
        paths.append(ROOT/"results/v4"/f"{name}_baselines.json")
    meta=json.loads((ROOT/"results/v4/selection.json").read_text())["recipes"]
    for r in meta.values():
        paths.append(ROOT/"models/v4"/(r["confirmed"]+".json"))
    data=dict(selected=selected,split_manifest_sha256=manifest_digest(),
              source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              hashes={p.relative_to(ROOT).as_posix():digest(p) for p in paths},
              supervisor=[False,True],scaling="fixed in contract and encoder",
              purity_test=purity.strip().splitlines()[-1],bootstrap=10000)
    write(LOCK,data)
    return data


def verify_lock():
    meta=json.loads(LOCK.read_text())
    if manifest_digest()!=meta["split_manifest_sha256"]:
        raise ValueError("Split manifest changed")
    for name,hash_value in meta["hashes"].items():
        if digest(ROOT/name)!=hash_value:
            raise ValueError(f"Locked input changed: {name}")
    return meta


def method_set(task):
    return ["Tier A","PID","V4 structured"]+([] if task=="goal" else ["Nominal MPC","Oracle MPC","V4 hybrid"])


def run():
    meta=verify_lock()
    for task,selection in meta["selected"].items():
        actors=[load_actor(ROOT/r["model"]) for r in selection["runs"]]
        for family in domains(task,"final"):
            for supervisor in meta["supervisor"]:
                label=f"{task}_{family}_{'on' if supervisor else 'off'}"
                datafile=FINAL/(label+".csv.gz")
                receipt=FINAL/(label+".sha256")
                if datafile.exists() and receipt.exists():
                    if receipt.read_text().strip()!=digest(datafile):
                        raise ValueError(f"Output checksum mismatch {label}")
                    continue
                marker=FINAL/(label+".started")
                with marker.open("x",encoding="utf8") as stream:
                    stream.write(f"Locked evaluation batch {label}\n")
                cases=load(family,"final",seal=meta)
                if task=="tariff" and not supervisor:
                    fields=physical_bounds(Bank(cases))
                    with (FINAL/f"capacity_{family}.csv").open("x",encoding="utf8",newline="") as stream:
                        fields.to_csv(stream,index=False)
                rows=[]
                for method in method_set(task):
                    if method=="Tier A":
                        for actor,recipe,seed in actors:
                            rows.append(evaluate(cases,task,method,family,actor=actor,recipe=recipe,
                                                 seed=seed,supervise=supervisor)[0])
                    else:
                        rows.append(evaluate(cases,task,method,family,supervise=supervisor)[0])
                frame=pd.concat(rows,ignore_index=True)
                if frame.duplicated(KEYS+["scenario","seed"]).any():
                    raise ValueError(f"Duplicate evaluation {label}")
                with datafile.open("xb") as stream:
                    stream.write(gzip.compress(frame.to_csv(index=False).encode(),mtime=0))
                receipt.write_text(digest(datafile)+"\n")
                print("Locked batch",label,len(frame),flush=True)


def contrasts(episodes):
    rows=[]
    for (task,family,supervised),g in episodes.groupby(["task","family","supervised"]):
        a=g[g.method=="Tier A"].groupby("scenario")[FIELDS].mean()
        for label,h in g[g.method!="Tier A"].groupby("method"):
            b=h.groupby("scenario")[FIELDS].mean()
            assert a.index.equals(b.index)
            rng=np.random.default_rng(446)
            idx=rng.integers(len(a),size=(10000,len(a)))
            for field in FIELDS:
                delta=(a[field]-b[field]).to_numpy()
                low,high=np.percentile(delta[idx].mean(axis=1),[2.5,97.5])
                baseline=b[field].mean()
                rows.append(dict(task=task,family=family,supervised=supervised,baseline=label,metric=field,
                    cases=len(a),candidate=a[field].mean(),reference=baseline,delta=delta.mean(),
                    percent=100*delta.mean()/baseline if baseline else None,
                    low95=low,high95=high,**signed_rank(delta)))
    adjusted=holm([r["p"] for r in rows])
    return pd.DataFrame(r|{"holm":p} for r,p in zip(rows,adjusted,strict=True))


def read_results():
    meta=verify_lock()
    frames=[]
    for task in ("goal","tariff"):
        for family in domains(task,"final"):
            for on in meta["supervisor"]:
                name=f"{task}_{family}_{'on' if on else 'off'}"
                path=FINAL/(name+".csv.gz")
                assert digest(path)==(FINAL/(name+".sha256")).read_text().strip()
                df=pd.read_csv(path)
                assert set(df.method)==set(method_set(task)) and df.scenario.nunique()==80
                assert df.groupby(["method","seed"]).size().eq(80).all()
                frames.append(df)
    return pd.concat(frames,ignore_index=True)


def summarize():
    data=read_results()
    groups=data.groupby(KEYS)
    summary=groups[FIELDS].agg(["mean","median","std"])
    summary.columns=["_".join(c) for c in summary.columns]
    summary["episodes"]=groups.size()
    summary["wins"]=groups.success.sum()
    summary["catastrophes"]=groups.catastrophic.sum()
    summary["median_win_minutes"]=data[data.success].groupby(KEYS).minutes.median()
    per=data.groupby(KEYS+["seed"])[FIELDS].mean()
    for field in ["success","cost","outside","study"]:
        summary[field+"_seed_min"]=per.groupby(KEYS)[field].min()
        summary[field+"_seed_max"]=per.groupby(KEYS)[field].max()
    summary.to_csv(FINAL/"summary.csv")
    per.to_csv(FINAL/"per_seed.csv")
    contrasts(data).to_csv(FINAL/"paired.csv",index=False)
    data.groupby(KEYS+["kind"])[FIELDS].mean().to_csv(FINAL/"stress.csv")
    wins=[]
    goal=data[(data.task=="goal")&data.success]
    for (family,on),batch in goal.groupby(["family","supervised"]):
        learned=batch[batch.method=="Tier A"].groupby("scenario").minutes.median().rename("learned")
        prior=batch[batch.method=="PID"].groupby("scenario").minutes.median().rename("pid")
        matched=pd.concat([learned,prior],axis=1).dropna()
        if matched.empty:
            continue
        index=np.random.default_rng(900).integers(len(matched),size=(10000,len(matched)))
        values=matched.to_numpy()
        differences=np.median(values[index],axis=1)
        low,high=np.percentile(differences[:,0]-differences[:,1],[2.5,97.5])
        wins.append(dict(family=family,supervised=on,cases=len(matched),
            learned_median=matched.learned.median(),pid_median=matched.pid.median(),low95=low,high95=high))
    pd.DataFrame(wins).to_csv(FINAL/"goal_matched_win_times.csv",index=False)
    capacity=[]
    for family in domains("tariff","final"):
        eligible=pd.read_csv(FINAL/f"capacity_{family}.csv")
        batch=data[(data.task=="tariff")&(data.family==family)&~data.supervised]
        merged=batch.merge(eligible[["scenario","impossible","forced_shutdown"]],on="scenario",validate="many_to_one")
        for method,part in merged.groupby("method"):
            capacity.append(dict(family=family,method=method,
                impossible_cases=eligible.impossible.sum(),forced_shutdown_cases=eligible.forced_shutdown.sum(),
                uncertified_failures=((~part.tariff)&~part.impossible).sum(),
                excess_shutdowns=(part.catastrophic&~part.forced_shutdown).sum()))
    pd.DataFrame(capacity).to_csv(FINAL/"capacity_outcomes.csv",index=False)
    comparables=[]
    for (task,family,on),batch in data[data.task=="tariff"].groupby(["task","family","supervised"]):
        for reference,part in batch[batch.method!="Tier A"].groupby("method"):
            candidate=batch[batch.method=="Tier A"]
            joint=pd.concat([candidate,part])
            eligible=joint.groupby("scenario").minutes.min()
            joint=joint[joint.scenario.isin(eligible[eligible>=1440-1e-7].index)]
            for method,records in joint.groupby("method"):
                comparables.append(dict(task=task,family=family,supervised=on,reference=reference,
                                        method=method,cases=records.scenario.nunique(),cost=records.cost.mean()))
    pd.DataFrame(comparables).to_csv(FINAL/"completed_days.csv",index=False)
    print("Summarized",len(data),"locked rollout observations")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["seal","run","summarize"])
    args=p.parse_args()
    torch.set_num_threads(1)
    {"seal":seal,"run":run,"summarize":summarize}[args.action]()
