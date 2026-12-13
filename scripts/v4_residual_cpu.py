"""Independent development-only CPU repeat. It cannot choose a deployed candidate."""
import argparse
import json
import os
import subprocess
import sys

import pandas as pd
import torch

from scripts import v4_residual as train
from scripts.v4_data import sha, write

RAW = train.OUT/"cpu"
MODELS = train.MODELS/"cpu"


def development_comparison():
    from scripts.v4_residual_audit import METRICS, OLD, physical_bounds

    previous = pd.read_csv(OLD/"kaggle/kaggle_replay.csv.gz").query("method=='recurrent'")
    cpu = pd.concat([pd.read_csv(x) for x in RAW.glob("search_*_a.csv")])
    data = train.bank("a")
    zero = train.assess(None,data,0,"zero_residual")
    limits = physical_bounds(data).drop(columns="kind")
    df = pd.concat([previous,cpu,zero]).merge(limits,on="scenario",validate="many_to_one")
    assert not (df.success&df.impossible).any()
    df["uncertified_failure"] = (~df.impossible)&(~df.success)
    fields = METRICS+["impossible","forced_shutdown","uncertified_failure"]
    df.groupby(["domain","method"])[fields].mean().to_csv(RAW/"compare_a.csv")
    df.groupby(["domain","kind","method"])[fields].mean().to_csv(RAW/"stress_a.csv")


def run(args):
    if args.worker is not None:
        torch.set_num_threads(1)
        for recipe in train.CFG["recipes"]:
            for seed in train.CFG["search"][args.worker::2]:
                tag = f"search_{recipe}_{seed}"
                updates,width = train.CFG["recipes"][recipe]
                _, check = train.fit(tag+"_smoke",seed,"cpu",1,16,True,MODELS)
                if check.steps.sum()<4000:
                    raise RuntimeError("Smoke failed")
                check.to_csv(RAW/(tag+"_smoke.csv"),index=False)
                print(tag,"estimate",round(check.seconds.iloc[-1]*updates,2),"seconds",flush=True)
                model,curve = train.fit(tag,seed,"cpu",updates,width,True,MODELS)
                torch.save(model.state_dict(),MODELS/(tag+".pt"))
                curve.to_csv(RAW/(tag+"_curve.csv"),index=False)
                for split in ("a","b"):
                    frame = train.assess(model.eval(),train.bank(split),seed,recipe)
                    frame.to_csv(RAW/(tag+"_"+split+".csv"),index=False)
        return
    RAW.mkdir(parents=True,exist_ok=True)
    if not args.summarize:
        if (RAW/"completed.json").exists():
            raise RuntimeError("CPU repeat already complete, use --summarize")
        print("Expected total 3 to 6 minutes for two local workers. No audit or selection.",flush=True)
        processes = []
        for i in (0,1):
            with (RAW/f"worker_{i}.log").open("a") as log:
                processes.append(subprocess.Popen([sys.executable,"-m","scripts.v4_residual_cpu",
                    "--worker",str(i)],stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")))
        if any([p.wait() for p in processes]):
            raise RuntimeError("CPU repeat interrupted. Inspect both logs.")
        write(RAW/"completed.json",{p.name:sha(p.read_bytes()) for p in
            [*sorted(RAW.glob("search_*.csv")),*sorted(MODELS.glob("*.pt"))]})
    saved = json.loads((RAW/"completed.json").read_text())
    for file,expected in saved.items():
        path = (MODELS if file.endswith(".pt") else RAW)/file
        if sha(path.read_bytes())!=expected:
            raise ValueError(f"CPU evidence changed: {file}")
    observations = []
    for recipe in train.CFG["recipes"]:
        for seed in train.CFG["search"]:
            tag = f"search_{recipe}_{seed}"
            curve = pd.read_csv(RAW/(tag+"_curve.csv"))
            smoke = pd.read_csv(RAW/(tag+"_smoke.csv"))
            updates,width = train.CFG["recipes"][recipe]
            assert len(curve)==updates and curve.width.eq(width).all() and smoke.steps.sum()>=4000
            for split in ("a","b"):
                data = pd.read_csv(RAW/(tag+"_"+split+".csv"))
                assert len(data)==320 and data.scenario.is_unique
                for domain,g in data.groupby("domain"):
                    row = dict(method=recipe,seed=seed,split=split,domain=domain,
                               seconds=curve.seconds.iloc[-1],steps=curve.steps.sum(),smoke=smoke.steps.sum())
                    observations.append(row|g[["success","cost","study","kwh","outside","catastrophic","mae"]].mean().to_dict())
    results = pd.DataFrame(observations)
    results.to_csv(RAW/"per_seed.csv",index=False)
    development_comparison()
    if (train.OUT/"validation_seeds.csv").exists():
        gpu = pd.read_csv(train.OUT/"validation_seeds.csv").query("stage=='search'")
        paired = results.merge(gpu,on=["method","seed","split","domain"],validate="one_to_one",
                               suffixes=("_cpu","_gpu"))
        assert len(paired)==len(results)
        paired.to_csv(RAW/"paired.csv",index=False)
    print(results.groupby(["method","split"])[["steps","success","study","mae","cost"]].mean())


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker",type=int,choices=[0,1])
    parser.add_argument("--summarize",action="store_true")
    run(parser.parse_args())
