"""Read-only correction for the original tariff reference count. Never run the simulator."""
import json
import numpy as np
import pandas as pd
from scripts.v4_final import FINAL, OUT, METRICS, KEY, seal, paired, digest, write
from scripts.v4_data import MANIFEST, MODELS
from scripts.v4_train import CFG, design


def check_grid(full,save=True):
    manifest=json.loads(MANIFEST.read_text())
    selection=json.loads((OUT/"selection.json").read_text())["recipes"]
    expected=set()
    for family,choice in selection.items():
        params=json.loads((MODELS/(choice["confirmed"]+".json")).read_text())
        cfg=json.loads((OUT/f"{family}_baselines.json").read_text())
        for domain in CFG["evaluation"][family]:
            ids=manifest[domain+"_final_v4"]["identities"]
            for label in [*cfg,params["name"]]:
                seeds=params["seeds"] if label==params["name"] else [0]
                for case,_ in ids:
                    for seed in seeds:
                        for flag in (False,True):
                            expected.add((design(params["name"]),domain,flag,label,case,seed))
    actual=set(full.assign(case=full.scenario.str.split("-").str[-1].astype(int))[
        KEY+["controller","case","seed"]].itertuples(index=False,name=None))
    if actual!=expected or len(actual)!=len(full):
        raise ValueError("Unexpected episode grid")
    if not save:
        return
    write(FINAL/"integrity.json",dict(count=len(full),unique_keys=len(actual),
          correction="The original reporting assertion counted four tariff baselines. Five were locked. All batch digests checked. No episodes rerun."))


def summarize():
    seal()
    batch=[]
    for path in sorted(FINAL.glob("*.csv.gz")):
        assert path.with_name(path.name[:-7]+".started").read_text()==digest(path)
        batch.append(pd.read_csv(path))
    full=pd.concat(batch)
    check_grid(full)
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
    summarize()
