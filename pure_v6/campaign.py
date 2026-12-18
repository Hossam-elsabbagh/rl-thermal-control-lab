"""Portable, resumable training jobs with explicit run and failure records."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from functools import lru_cache
import json
import os
from pathlib import Path
import time
import traceback

import pandas as pd
import torch

from pure_v6.data import ROOT,RESULTS,MODELS,load,sha,write
from pure_v6.evaluation import evaluate
from pure_v6.training import Recipe,Trainer,physical_bank


CONFIG=ROOT/"config/training_v6.json"


@lru_cache(maxsize=4)
def bank_for(recipe):
    return physical_bank(recipe)


def config():
    return json.loads(CONFIG.read_text())


def domains(task,stage):
    if task=="goal" and stage!="final":
        return ["goal_test","goal_robustness"]
    return ["test","robustness"] if task=="goal" else ["test","robustness","randomized","ood"]


def worker(job):
    name,seed,stage,device,override=job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    r=Recipe(**config()["recipes"][name])
    if override is not None:
        r=replace(r,steps=override,lanes=16 if stage=="smoke" else r.lanes)
    folder=RESULTS/"runs"/stage/name/str(seed)
    out=MODELS/stage/name/f"{seed}.pt"
    checkpoint=ROOT/"output/v6_resume"/stage/name/f"{seed}.pt"
    receipt=folder/"run.json"
    if receipt.exists() and json.loads(receipt.read_text()).get("status")=="complete":
        prior=json.loads(receipt.read_text())
        if not out.exists() or Recipe(**prior["recipe"])!=r:
            raise ValueError(f"Completed artifacts disagree with configuration: {folder}")
        return prior
    attempt=time.time_ns()
    try:
        trainer=Trainer(r,seed,device)
        bank=bank_for(replace(r,steps=0,lanes=0,width=0,forecast=0))
        if checkpoint.exists():
            trainer.restore(checkpoint)
        if stage=="search":
            family=domains(r.task,"a")[0]
            sample=load(family,"a")
            report,_=evaluate(sample,r.task,name,family,actor=trainer.actor.cpu().eval(),recipe=r,seed=seed)
            folder.mkdir(parents=True,exist_ok=True)
            if not (folder/"untrained.csv").exists() and trainer.step_count==0:
                report.to_csv(folder/"untrained.csv",index=False)
            trainer.actor.to(trainer.device)
        curve=trainer.train(bank,checkpoint)
        actor=trainer.actor.cpu().eval()
        out.parent.mkdir(parents=True,exist_ok=True)
        torch.save({"actor":actor.state_dict(),"recipe":asdict(r),"seed":seed},out)
        folder.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(curve).to_csv(folder/"learning.csv",index=False)
        if stage!="smoke":
            split="b" if stage in ("confirm","extended") else "a"
            validation=pd.concat([evaluate(load(family,split),r.task,name,family,
                             actor=actor,recipe=r,seed=seed)[0] for family in domains(r.task,split)])
            validation.to_csv(folder/f"validation_{split}.csv",index=False)
        sources={name:sha((ROOT/"pure_v6"/name).read_bytes().replace(b"\r\n",b"\n"))
                 for name in ("training.py","policy.py","simulation.py","observation.py")}
        run=dict(status="complete",stage=stage,recipe=asdict(r),name=name,seed=seed,device=device,
            torch=torch.__version__,source_sha256_lf=sources,
            steps=trainer.step_count,updates=len(curve),seconds=sum(c["seconds"] for c in curve),
            collection_seconds=sum(c["collection_seconds"] for c in curve),model=out.relative_to(ROOT).as_posix())
        write(receipt,run)
        print(stage,name,seed,"steps",trainer.step_count,"seconds",round(run["seconds"],2),flush=True)
        return run
    except Exception:
        write(folder/f"failure_{attempt}.json",dict(status="failed",recipe=asdict(r),seed=seed,
                                                    trace=traceback.format_exc()))
        raise


def run(names,stage,workers,device,steps=None):
    if workers<1 or (steps is not None and steps<1):
        raise ValueError("Positive worker count and training budget required")
    start=time.perf_counter()
    settings=config()
    seeds=settings["confirmation_seeds"] if stage=="confirm" else settings["search_seeds"]
    if stage=="smoke":
        seeds=seeds[:1]
    if stage=="tariff_full":
        selection=json.loads((RESULTS/"selection/tariff.json").read_text())
        if names!=[selection["winner"]] or steps!=selection["post_selection_tariff_budget"]:
            raise ValueError("Extension must match the locked selection and approved budget")
        jobs=[(names[0],s,cohort,device,steps) for pair in
              zip(settings["search_seeds"],settings["confirmation_seeds"],strict=True)
              for s,cohort in zip(pair,("extended","confirm"),strict=True)]
    else:
        jobs=[(name,seed,stage,device,steps) for name in names for seed in seeds]
    print(f"{stage}: {len(jobs)} jobs, {workers} workers, {device}",flush=True)
    if workers==1:
        receipts=[worker(job) for job in jobs]
    else:
        os.environ.setdefault("OMP_NUM_THREADS","1")
        os.environ.setdefault("MKL_NUM_THREADS","1")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            receipts=list(pool.map(worker,jobs))
    identity=stage+"_"+"_".join(names)
    path=RESULTS/"campaigns"/(identity+".json")
    if not path.exists():
        write(path,dict(stage=stage,names=names,workers=workers,device=device,
            wall_seconds=time.perf_counter()-start,steps=sum(item["steps"] for item in receipts),
            per_job_seconds=sum(item["seconds"] for item in receipts),jobs=len(jobs)))
    return receipts


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["smoke","search","confirm","extended","tariff_full"])
    parser.add_argument("--recipes",nargs="+",required=True)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--steps",type=int)
    args=parser.parse_args()
    if args.stage=="smoke" and args.steps is None:
        args.steps=4000
    if args.device.startswith("cuda") and (not torch.cuda.is_available() or args.workers!=1):
        parser.error("CUDA jobs require an available GPU and one worker")
    run(args.recipes,args.stage,args.workers,args.device,args.steps)
