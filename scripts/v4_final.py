"""Seal and score V4 once. Completed batches are immutable. Never rerun a partial batch."""
import argparse
import json
import time

import numpy as np
import pandas as pd

from scripts.evidence_v3 import holm
from scripts.paired_statistics import signed_rank
from scripts.v4_data import MANIFEST, ROOT, OUT, MODELS, decode, sha, write
from scripts.v4_train import CFG, Bank, evaluate, design

FINAL = OUT/"final"
LOCK = FINAL/"evaluation_lock.json"
KEY = ["task","family","supervised"]
METRICS = ["success","catastrophic","mae","outside","kwh","cost","study","tariff","minutes","saturation","overrides"]


def digest(path):
    data = path.read_bytes()
    if path.suffix in (".json",".py"):
        data = data.replace(b"\r\n",b"\n")
    return sha(data)


def seal():
    selected = json.loads((OUT/"selection.json").read_text())
    manifest = json.loads(MANIFEST.read_text())
    files = [MANIFEST,OUT/"selection.json",ROOT/"config/search_v4.json",ROOT/"config/default.json",
             ROOT/"config/tariff.json",ROOT/"controllers/feedback_v4.py",ROOT/"controllers/adaptive_v4.py",
             ROOT/"environment/batch_v4.py",ROOT/"environment/plant.py",ROOT/"environment/tariff.py",
             ROOT/"scripts/v4_train.py",ROOT/"scripts/v4_final.py"]
    for family,recipe in selected["recipes"].items():
        files.extend([MODELS/(recipe["confirmed"]+".json"),OUT/(family+"_baselines.json")])
    record = dict(hash_format="SHA-256, LF canonical text and exact compressed bytes",
                  files={p.relative_to(ROOT).as_posix():digest(p) for p in files},selection=selected,
                  splits={n:r["sha256"] for n,r in manifest.items() if "_final_" in n},
                  normalization="Fixed physical scales in hash-locked controller source",
                  supervision=[False,True],bootstrap=10000)
    FINAL.mkdir(exist_ok=True)
    if LOCK.exists():
        if json.loads(LOCK.read_text())!=record:
            raise RuntimeError("Evaluation lock mismatch")
    else:
        with LOCK.open("x",encoding="utf8") as f:
            json.dump(record,f,indent=2)
    return selected


def final_bank(family):
    if not LOCK.exists():
        raise RuntimeError("Lock before reading final data")
    rec = json.loads(MANIFEST.read_text())[family+"_final_v4"]
    blob = (ROOT/rec["path"]).read_bytes()
    assert sha(blob)==rec["sha256"]
    return Bank(decode(blob))


def run():
    selection = seal()
    stores = {}
    for family,choice in selection["recipes"].items():
        params = json.loads((MODELS/(choice["confirmed"]+".json")).read_text())
        task = design(params["name"])
        cfg = json.loads((OUT/f"{family}_baselines.json").read_text())
        plans = [(label,[spec["weights"]],[0],dict(gains=spec["gains"])) for label,spec in cfg.items()]
        plans.append((params["name"],params["theta"],params["seeds"],dict(horizon=params["horizon"])))
        for domain in CFG["evaluation"][family]:
            for supervision in [False,True]:
                for label,weights,seeds,options in plans:
                    key = f"{task}_{domain}_{int(supervision)}_{label.replace(' ','_')}"
                    path = FINAL/(key+".csv.gz")
                    guard = FINAL/(key+".started")
                    if path.exists() and guard.exists() and guard.read_text()==digest(path):
                        continue
                    if guard.exists() or path.exists():
                        raise RuntimeError("Unresolved interrupted batch "+key)
                    if domain not in stores:
                        stores[domain]=final_bank(domain)
                    bank = stores[domain]
                    guard.touch(exist_ok=False)
                    start=time.perf_counter()
                    df = evaluate(bank,task,label,weights,seeds,supervise=supervision,**options)
                    df = df.assign(task=task,family=domain,supervised=supervision,learned=label==params["name"],
                                   runtime=time.perf_counter()-start)
                    assert len(df)==80*len(seeds) and not df.duplicated(["scenario","seed"]).any()
                    df.to_csv(path,index=False,compression={"method":"gzip","mtime":0})
                    guard.write_text(digest(path))
                    print(key,round(df.success.mean(),5),flush=True)
    summarize()


def paired(frame):
    rows=[]
    for keys,g in frame.groupby(KEY):
        a = g[g.learned]
        for label,b in g[~g.learned].groupby("controller"):
            if label not in ("PID","Nominal MPC","Oracle MPC"):
                continue
            fields = ["success","catastrophic","minutes","outside","kwh"] if keys[0]=="goal" else [
                "success","study","catastrophic","cost","outside","mae","kwh"]
            for metric in fields:
                v = a.pivot(index="scenario",columns="seed",values=metric).astype(float)
                ref = b.set_index("scenario")[metric].reindex(v.index).astype(float)
                assert v.shape==(80,5) and v.notna().all().all() and ref.notna().all()
                delta = v.mean(axis=1)-ref
                test = signed_rank(delta.values)
                boot = np.random.default_rng(446).choice(delta.values,(10000,len(v))).mean(axis=1)
                low,high = np.percentile(boot,[2.5,97.5])
                rows.append(dict(zip(KEY,keys)) | dict(controller=a.controller.iloc[0],baseline=label,metric=metric,
                    candidate=v.values.mean(),reference=ref.mean(),delta=delta.mean(),
                    percent=100*delta.mean()/ref.mean() if ref.mean() else None,
                    low=low,high=high,rank_biserial=test["rank_biserial"],p=test["p"],
                    seed_min=v.mean().min(),seed_max=v.mean().max(),scenarios=len(v)))
    result=pd.DataFrame(rows)
    result["holm"]=holm(result.p.tolist())
    return result


def summarize():
    seal()
    batch=[]
    for path in sorted(FINAL.glob("*.csv.gz")):
        assert path.with_name(path.name[:-7]+".started").read_text()==digest(path)
        batch.append(pd.read_csv(path))
    full=pd.concat(batch)
    assert len(full)==2*80*(2*(2+5)+4*(4+5))
    assert not full.duplicated(KEY+["controller","scenario","seed"]).any()
    group = KEY+["controller"]
    full["win_minutes"] = full.minutes.where(full.success)
    for name,cols in (("per_seed",group+["seed"]),("summary",group)):
        groups = full.groupby(cols)
        df = groups[METRICS].mean()
        df["episodes"] = groups.size()
        df["catastrophes"] = groups.catastrophic.sum()
        df["median_win_minutes"] = groups.win_minutes.median()
        df["runtime_seconds_per_batch"] = groups.runtime.first()
        df.to_csv(FINAL/(name+".csv"))
    full.groupby(group+["kind"])[METRICS].mean().to_csv(FINAL/"failure_breakdown.csv")
    comparisons = paired(full)
    comparisons.to_csv(FINAL/"paired_comparisons.csv",index=False)
    # Paired difference of medians conditional on winning. Draw entire clusters,
    # preserving each learned seed and the single deterministic reference.
    medians = []
    for keys,g in full[full.task=="goal"].groupby(KEY):
        a=g[g.learned].pivot(index="scenario",columns="seed",values="win_minutes")
        b=g[g.controller=="PID"].set_index("scenario").win_minutes.reindex(a.index)
        indices=np.random.default_rng(149).integers(len(b),size=(10000,len(b)))
        delta=np.nanmedian(a.to_numpy()[indices],axis=(1,2))-np.nanmedian(b.to_numpy()[indices],axis=1)
        medians.append(dict(zip(KEY,keys)) | dict(
            delta=np.nanmedian(a)-np.nanmedian(b),low=np.nanpercentile(delta,2.5),
            high=np.nanpercentile(delta,97.5),seed_min=a.median().min(),seed_max=a.median().max()))
    pd.DataFrame(medians).to_csv(FINAL/"goal_time.csv",index=False)
    decisions = {}
    for (task,family),g in full[~full.supervised].groupby(["task","family"]):
        a,b = g[g.learned],g[g.controller=="PID"]
        rules = dict(cost=a.cost.mean()<=b.cost.mean(),success=a.success.mean()>=b.success.mean(),
                     outside=a.outside.mean()<=b.outside.mean()+1e-9)
        if task=="goal":
            rules = dict(success=a.success.mean()>=.95,catastrophes=a.catastrophic.sum()==0,
                         median=a.win_minutes.median()<=b.win_minutes.median())
            if family=="test":
                c = pd.read_csv(OUT/"goal_confirmation.csv")
                rules["replication"]=(c[c.family=="test"].success>=.9).sum()>=4
        elif family=="test":
            rules["cost"]=a.cost.mean()<=.85*b.cost.mean()
            rules["mpc"]=a.cost.mean()<=1.05*g[g.controller=="Nominal MPC"].cost.mean()
        elif family=="robustness":
            rules.pop("outside")
        decisions[task+"_"+family]={k:bool(v) for k,v in rules.items()}
    selected=json.loads((OUT/"selection.json").read_text())
    targets = dict(G1=all(decisions["goal_test"].values()),G2=all(decisions["tariff_test"].values()),
                   G3=all(all(decisions["tariff_"+k].values()) for k in ["randomized","ood"]),
                   G4=all(decisions["tariff_robustness"].values()),
                   G5=selected["deterministic"] and all(r["reproduced"]>=4 for r in selected["recipes"].values()),
                   G6=bool(len(comparisons) and (OUT/"attempts_per_seed.csv").exists() and (OUT/"learning.png").exists()))
    write(FINAL/"targets.json",dict(checks=decisions,targets=targets))
    print(targets)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--report-only",action="store_true")
    p.add_argument("--evaluate-locked",action="store_true")
    a=p.parse_args()
    if a.report_only and LOCK.exists():
        summarize()
    elif a.evaluate_locked:
        run()
    else:
        p.error("Explicitly request --evaluate-locked or --report-only on a sealed run")
