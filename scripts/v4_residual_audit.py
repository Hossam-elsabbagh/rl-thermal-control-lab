"""Offline verification, one-use audit and reproducible comparisons for the GRU study."""
import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from environment.batch_v4 import Bank, intersection
from scripts.v4_data import ROOT, MANIFEST, decode, identifiers, generate_cases, sha, write
from scripts.v4_kaggle_compare import METRICS, paired, require, holm
from scripts.v4_neural import Actor, episode, METHODS
from scripts.v4_residual import OUT, MODELS, Policy, CFG, assess, bank
from scripts.v4_train import evaluate

RAW = OUT/"gpu"
AUDIT = OUT/"audit"
SPLIT = ROOT/"data/residual_audit_v4/cases.json.gz"
OLD = OUT.parent
PREV = MODELS.parent
N = 80
KEY = ["domain","scenario","method","seed"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    x = path.read_bytes()
    return sha(x.replace(b"\r\n",b"\n") if path.suffix in (".py",".json",".ipynb") else x)


def put(path, blob):
    if path.exists():
        require(path.read_bytes()==blob, f"Refusing to change {path}")
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as stream:
            stream.write(blob)


def freeze():
    """Only scenario generation here. No policies run on the sealed data."""
    if (OUT/"cases.json").exists():
        require(digest(SPLIT)==read(OUT/"cases.json")["sha256"],"Audit data drift")
        return
    rows = [asdict(c) for d,first in zip(CFG["domains"],CFG["audit"],strict=True)
            for c in generate_cases(d,first,N)]
    keys = identifiers(rows)
    old = [x for entry in read(MANIFEST).values() for x in entry["identities"]]
    old.extend(identifiers([asdict(c) for c in bank("b").cases]))
    for j in (0,1):
        require(len({x[j] for x in keys})==len(rows), "Duplicate case")
        require(not {x[j] for x in keys}.intersection(x[j] for x in old), "Split overlap")
    payload = gzip.compress(json.dumps(rows,separators=(",",":")).encode(),mtime=0)
    put(SPLIT,payload)
    write(OUT/"cases.json",dict(sha256=sha(payload),count=len(keys),identities=keys))


def physical_bounds(data):
    """Componentwise reachable envelopes for a monotone plant with slew constraints.

    Even a clairvoyant controller cannot be warmer than full heat or cooler than
    full cooling. Integrate time for which the whole envelope misses the band.
    Continue these hypothetical trajectories after shutdown only for this proof.
    """
    p = data.p
    require(np.all(50*p["conductance"]<=p["capacity"]), "Non-monotone discretization")
    lo, hi = data.initial.copy(),data.initial.copy()
    outside = np.zeros(len(lo))
    forced = (lo >= p["cat_high"]) | (hi <= p["cat_low"])
    for i in range(288):
        ramp = np.minimum(1.,(i+1)*p["ramp"])
        for _ in range(6):
            def step(t,q):
                return t+50./p["capacity"]*(p["conductance"]*(data.ambient[i]-t)+q+data.load[i])
            cold = step(lo,-ramp*p["cool_w"])
            warm = step(hi, ramp*p["heat_w"])
            for x,y,bound in ((lo,cold,p["upper"]),(-hi,-warm,-p["lower"])):
                a,b = intersection(x,y,bound,np.inf,50.)
                outside += np.where((x==bound)&(y==bound),0.,np.maximum(0.,b-a))
            forced |= (cold>=p["cat_high"]) | (warm<=p["cat_low"])
            lo,hi = cold,warm
    return pd.DataFrame(dict(scenario=[c.identifier for c in data.cases],
        kind=[c.kind for c in data.cases], minimum_outside=outside/60.,
        forced_shutdown=forced, impossible=forced|(outside/60.>14.4+1e-7)))


def jobs(best):
    for stage in ("search","confirm"):
        for name in (CFG["recipes"] if stage=="search" else [best]):
            for seed in CFG[stage]:
                yield stage,name,seed,f"{stage}_{name}_{seed}"


def ingest(file):
    """Read only known names, never unpack or execute downloaded scripts."""
    with ZipFile(file) as z:
        def get(name, model=False):
            prefix = "residual/"+("models" if model else "results")+"/v4/residual/"
            key = prefix+name
            require(z.namelist().count(key)==1 and z.getinfo(key).file_size<2_000_000,key)
            return z.read(key)
        hw = json.loads(get("hardware.json"))
        require(hw["devices"]==["Tesla T4","Tesla T4"],"GPU mismatch")
        require(hw["sources"]==read(OUT/"protocol.json")["source_sha256"],"Source mismatch")
        for path,h in hw["sources"].items():
            require(digest(ROOT/path)==h==sha(z.read("residual/"+path)),path)
        completed = json.loads(get("completed.json"))
        best = completed["selected"]
        require(best in CFG["recipes"],"Unknown model")
        for name in ("hardware.json","completed.json","search_0.log","search_1.log",
                     "confirm_0.log","confirm_1.log"):
            put(RAW/name,get(name))
        expected = ["confirmation.csv","selection.csv"]
        for stage,_,_,tag in jobs(best):
            expected.extend(tag+suffix for suffix in ("_b.csv","_curve.csv","_smoke.csv",".pt"))
            if stage=="search":
                expected.append(tag+"_a.csv")
        require(set(expected)==set(completed["files"]),"Unexpected run artifacts")
        for name in expected:
            model = name.endswith(".pt")
            content = get(name,model)
            require(sha(content)==completed["files"][name],name)
            put((MODELS if model else RAW)/name,content)
    write(OUT/"download.json",dict(archive_sha256=sha(file.read_bytes()),files=len(expected)))


def load(tag):
    model = Policy()
    model.load_state_dict(torch.load(MODELS/(tag+".pt"),map_location="cpu",weights_only=True))
    return model.eval()


def verify():
    meta = read(RAW/"completed.json")
    hw = read(RAW/"hardware.json")
    require(hw["devices"]==["Tesla T4","Tesla T4"] and
            hw["sources"]==read(OUT/"protocol.json")["source_sha256"],"Training origin")
    for key,h in meta["files"].items():
        require(digest((MODELS if key.endswith(".pt") else RAW)/key)==h, key)
    for path,h in read(OUT/"protocol.json")["source_sha256"].items():
        require(digest(ROOT/path)==h,path)
    return meta["selected"]


def check_selection(selected):
    """Reconstruct the ranking independently, from the native per-episode exports."""
    ranking = pd.read_csv(RAW/"selection.csv").set_index(["split","recipe"])
    require(ranking.index.is_unique and len(ranking)==2*len(CFG["recipes"]), "Bad ranking")
    for split, recipe in ranking.index:
        require(split in ("a","b") and recipe in CFG["recipes"], "Bad ranking key")
        groups = []
        for seed in CFG["search"]:
            native = pd.read_csv(RAW/f"search_{recipe}_{seed}_{split}.csv")
            groups.append(native.set_index(["domain","scenario"])[list(CFG["utility"])])
        utility = pd.concat(groups).astype(float).dot(pd.Series(CFG["utility"]))
        score = utility.groupby(level=[0,1]).mean().unstack(0)
        rng = np.random.default_rng(674)
        samples = []
        for domain in score:
            values = score[domain].dropna().to_numpy()
            require(len(values)==80, "Incomplete validation domain")
            samples.append(rng.choice(values,(CFG["bootstrap"],len(values))).mean(axis=1))
        lcb = np.percentile(np.mean(samples,axis=0),2.5)
        require(np.allclose([utility.mean(),lcb],ranking.loc[(split,recipe),["mean","lcb"]],
                            rtol=0,atol=1e-8),"Ranking did not reproduce")
    require(selected==ranking.loc["b"].lcb.idxmax(),"Selection mismatch")


def validation():
    best = verify()
    check_selection(best)
    runs, training = [], []
    for stage,recipe,seed,tag in jobs(best):
        updates,width = CFG["recipes"][recipe]
        curve = pd.read_csv(RAW/(tag+"_curve.csv"))
        smoke = pd.read_csv(RAW/(tag+"_smoke.csv"))
        require((curve.width==width).all() and (curve.seed==seed).all() and
                curve["update"].tolist()==list(range(1,updates+1)), tag)
        require(np.isfinite(curve.to_numpy()).all() and smoke.steps.sum()>=4000,tag)
        model = load(tag)
        for split in (("a","b") if stage=="search" else ("b",)):
            df = assess(model,bank(split),seed,recipe)
            native = pd.read_csv(RAW/(tag+"_"+split+".csv"))
            require(df[KEY+["kind"]].equals(native[KEY+["kind"]]),"Wrong cases "+tag)
            require(np.isfinite(native[METRICS].to_numpy(float)).all() and
                    np.isfinite(df[METRICS].to_numpy(float)).all(), "Nonfinite score "+tag)
            diff = (df[METRICS].astype(float)-native[METRICS].astype(float)).abs()
            runs.append(df.assign(stage=stage,split=split))
            training.append(dict(stage=stage,recipe=recipe,seed=seed,split=split,
                seconds=curve.seconds.iloc[-1],active_steps=curve.steps.sum(),planned=updates*width*288,
                smoke=smoke.steps.sum(),updates=updates,width=width,
                **{"max_diff_"+k:diff[k].max() for k in METRICS}))
    frames = pd.concat(runs,ignore_index=True)
    require(not frames.duplicated(["split","stage",*KEY]).any(),"Duplicate results")
    pd.DataFrame(training).to_csv(OUT/"runs.csv",index=False)
    keys = ["stage","split","domain","method"]
    frames.groupby(keys+["seed"])[METRICS].mean().to_csv(OUT/"validation_seeds.csv")
    frames.groupby(keys)[METRICS].mean().to_csv(OUT/"validation.csv")
    a = frames[(frames.split=="a") & (frames.method==best)]
    other = pd.read_csv(OLD/"kaggle/kaggle_replay.csv.gz")
    prev = pd.read_csv(OLD/"kaggle/controls.csv.gz")
    pool = pd.concat([a, other, prev, assess(None,bank("a"),0,"zero_residual")])
    pool.groupby(["domain","method"])[METRICS].mean().to_csv(OUT/"comparison_a.csv")
    search_b = frames[(frames.split=="b") & (frames.stage=="search") & (frames.method==best)]
    control = search_b.groupby("domain")[METRICS].mean()
    records = []
    for (d,s), group in frames[frames.stage=="confirm"].groupby(["domain","seed"]):
        delta = group.success.mean()-control.loc[d,"success"]
        cost_ratio = group.cost.mean()/control.loc[d,"cost"]
        exposure = group.outside.mean()-control.loc[d,"outside"]
        records.append(dict(domain=d,seed=s,success_delta=delta,cost_ratio=cost_ratio,
            outside_delta=exposure,replicated=delta>=-.05-1e-10 and cost_ratio<=1.05 and exposure<=10))
    pd.DataFrame(records).to_csv(OUT/"replication.csv",index=False)
    print("Validation complete",best)


def locked_inputs():
    selected = read(OLD/"selection.json")["recipes"]
    best = verify()
    files = [SPLIT, OUT/"protocol.json", OUT/"cases.json",RAW/"completed.json",
             OLD/"selection.json",OLD/"tariff_baselines.json",Path(__file__),
             ROOT/"scripts/v4_neural.py",ROOT/"scripts/v4_train.py",ROOT/"controllers/adaptive_v4.py",
             ROOT/"scripts/v4_kaggle_compare.py", ROOT/"config/search_v4.json", RAW/"selection.csv",
             ROOT/"scripts/paired_statistics.py",ROOT/"scripts/evidence_v3.py",RAW/"hardware.json"]
    files.extend(ROOT/x for x in read(OUT/"protocol.json")["source_sha256"])
    for name in ("tariff","cross","stress"):
        files.append(PREV/(selected[name]["confirmed"]+".json"))
        files.append(OLD/f"{name}_baselines.json")
    for m in METHODS:
        files.extend(PREV/"kaggle"/f"{m}_{s}_512_34.pt" for s in CFG["search"])
    files.extend(MODELS/f"confirm_{best}_{s}.pt" for s in CFG["confirm"])
    return {p.relative_to(ROOT).as_posix():digest(p) for p in files}


def record(path, df):
    data = gzip.compress(df.to_csv(index=False,lineterminator="\n").encode(),mtime=0)
    put(path,data)
    put(path.with_suffix(".sha256"),sha(data).encode())


def execute_once(folder,name,fn):
    path = folder/(name+".csv.gz")
    if path.exists():
        require(digest(path)==path.with_suffix(".sha256").read_text(),name)
        return
    # A crash between the marker and the digest blocks a rerun, even with --resume.
    (folder/(name+".started")).touch(exist_ok=False)
    record(path,fn())


def audit():
    freeze()
    best = verify()
    require((OUT/"replication.csv").is_file(),"Validate all candidates before audit")
    lock = dict(selected=best,supervision=False,files=locked_inputs())
    put(AUDIT/"lock.json",(json.dumps(lock,sort_keys=True,indent=2)+"\n").encode())
    if (OUT/"audit_summary.csv").exists():
        raise RuntimeError("Audit completed. Use tables to analyze the archived observations.")
    data = Bank(decode(SPLIT.read_bytes()))
    domains = np.repeat(CFG["domains"],N)
    execute_once(AUDIT,"limits",lambda:physical_bounds(data).assign(domain=domains))
    execute_once(AUDIT,"zero_residual",lambda:assess(None,data,0,"zero_residual"))
    for s in CFG["confirm"]:
        execute_once(AUDIT,f"new_{s}",lambda:assess(load(f"confirm_{best}_{s}"),data,s,"residual"))
    for m in METHODS:
        for seed in CFG["search"]:
            def neural():
                net = Actor(m=="recurrent")
                net.load_state_dict(torch.load(PREV/"kaggle"/f"{m}_{seed}_512_34.pt",
                                               map_location="cpu",weights_only=True))
                _, scores = episode(net.eval(),data,np.arange(len(data.cases)),
                                    lambda x:torch.as_tensor(x,dtype=torch.float32),m,False)
                return pd.DataFrame(scores).assign(method=m,seed=seed,domain=domains,
                    scenario=[c.identifier for c in data.cases],kind=[c.kind for c in data.cases])
            execute_once(AUDIT,f"{m}_{seed}",neural)
    selected = read(OLD/"selection.json")["recipes"]
    for name, families in (("tariff",["test"]),("cross",["randomized","ood"]),("stress",["robustness"])):
        mask = np.isin(domains,families)
        part = Bank([c for c,keep in zip(data.cases,mask,strict=True) if keep])
        for label, settings in read(OLD/f"{name}_baselines.json").items():
            def reference():
                return evaluate(part,"tariff",label,[settings["weights"]],[0],
                                gains=settings["gains"]).assign(method=label,domain=domains[mask])
            execute_once(AUDIT,name+"_"+label.replace(" ","_"),reference)
        def structured():
            meta = read(PREV/(selected[name]["confirmed"]+".json"))
            return evaluate(part,"tariff",meta["name"],meta["theta"],meta["seeds"],
                            horizon=meta["horizon"]).assign(method="v4",domain=np.tile(domains[mask],len(meta["seeds"])))
        execute_once(AUDIT,"v4_"+name,structured)
    print("All locked batches finished")


def tables():
    require(locked_inputs()==read(AUDIT/"lock.json")["files"],"Inputs changed")
    batches = {}
    for path in sorted(AUDIT.glob("*.csv.gz")):
        require(path.with_suffix(".sha256").read_text()==digest(path),path)
        batches[path.name[:-7]] = pd.read_csv(path)
    limits = batches.pop("limits")
    df = pd.concat(batches.values(),ignore_index=True)
    require(not df.duplicated(KEY).any() and df[METRICS].notna().all().all(),"Audit keys")
    methods = {m:CFG["search"] for m in METHODS}
    methods.update(residual=CFG["confirm"],v4=CFG["confirm"],zero_residual=[0])
    methods.update({k:[0] for k in read(OLD/"tariff_baselines.json")})
    require(len(limits)==N*4 and limits.scenario.is_unique,"Case count")
    expected = {(d,c,m,s) for d,c in zip(limits.domain,limits.scenario,strict=True)
                for m,seeds in methods.items() for s in seeds}
    require(set(df[KEY].itertuples(index=False,name=None))==expected,"Missing or extra run")
    df = df.merge(limits,on=["domain","scenario","kind"],validate="many_to_one")
    require(len(df)==len(expected),"Case type drift")
    require(not (df.success & df.impossible).any(),"Invalid reachability bound")
    require(not (df.forced_shutdown & ~df.catastrophic).any(),"Invalid shutdown bound")
    df["uncertified_failure"] = (~df.success) & (~df.impossible)
    keys = ["domain","method"]
    fields = METRICS+["uncertified_failure"]
    seeds = df.groupby(keys+["seed"])[fields].mean()
    seeds.to_csv(OUT/"audit_seeds.csv")
    groups = df.groupby(keys)
    totals = groups[fields].mean()
    for metric in ("cost","mae","success","study"):
        totals[metric+"_min"] = seeds.groupby(keys)[metric].min()
        totals[metric+"_max"] = seeds.groupby(keys)[metric].max()
    totals["episodes"] = groups.size()
    for name in ("success","study","catastrophic","impossible","forced_shutdown","uncertified_failure"):
        totals[name+"_count"] = groups[name].sum()
    totals.to_csv(OUT/"audit_summary.csv")
    df.groupby(keys+["kind"])[fields+["impossible","forced_shutdown"]].mean().to_csv(OUT/"audit_stress.csv")
    limits.groupby(["domain","kind"])[["impossible","forced_shutdown","minimum_outside"]].agg(
        ["sum","mean","size"]).to_csv(OUT/"capacity.csv")
    tests, matched = [], []
    for domain, g in df.groupby("domain"):
        candidate = g[g.method=="residual"]
        for m, part in g[g.method!="residual"].groupby("method"):
            tests.extend(dict(domain=domain,baseline=m,**r) for r in paired(candidate,part))
            # Don't credit an early shutdown as an energy saving. Keep all seeds
            # on both sides, discarding whole scenarios from this secondary view.
            failed = pd.concat([candidate,part]).groupby("scenario").catastrophic.any()
            keep = failed.index[~failed]
            a = candidate[candidate.scenario.isin(keep)]
            b = part[part.scenario.isin(keep)]
            matched.append(dict(domain=domain,baseline=m,scenarios=len(keep),
                 new_cost=a.cost.mean(),old_cost=b.cost.mean(),new_kwh=a.kwh.mean(),
                 old_kwh=b.kwh.mean(),percent=100*(a.cost.mean()/b.cost.mean()-1)))
    pd.DataFrame(matched).to_csv(OUT/"completed_days.csv",index=False)
    comparisons = pd.DataFrame(tests)
    comparisons["holm"] = holm(comparisons.p.tolist())
    comparisons.to_csv(OUT/"audit_paired.csv",index=False)
    print("Unique audit runs",len(df))
    print(totals.loc[(slice(None),["residual","recurrent","zero_residual","v4","PID"]),fields].round(4).to_string())


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["freeze","validate","audit","tables"])
    parser.add_argument("--archive",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.archive:
        ingest(args.archive)
    {"freeze":freeze,"validate":validation,"audit":audit,"tables":tables}[args.action]()
