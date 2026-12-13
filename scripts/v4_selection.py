"""No final reads. Screen A, rank top K by cluster LCB on B and confirm independently."""
import argparse
import json
import numpy as np
import pandas as pd

from scripts.v4_train import OUT,MODELS,CFG,assess,train,write,search


def load(label):
    return json.loads((MODELS/(label+".json")).read_text())


def summarize(df, family, seed=416):
    # Include every seed within the same sampled scenario cluster.
    if family=="goal":
        utility = 100*df.success-200*df.catastrophic-.02*df.minutes.clip(upper=300)
    elif family=="tariff":
        utility = -df.cost-100*(df.outside>1e-8)-1000*df.catastrophic
    else:
        utility = -df.cost-.75*df.outside+95*df.success-150*df.catastrophic
    x = utility.groupby(df.scenario).mean().to_numpy()
    samples = np.random.default_rng(seed).choice(x,(10000,len(x))).mean(axis=1)
    return dict(lcb=np.percentile(samples,2.5),utility=x.mean(),success=df.success.mean(),
                cost=df.cost.mean(),outside=df.outside.mean(),catastrophes=int(df.catastrophic.sum()),
                minutes=df.minutes.median())


def rank(family):
    rows = []
    for file in sorted(MODELS.glob(family+"_*.json")):
        m = json.loads(file.read_text())
        if m["smoke"] or m["confirm"] or "_repeat" in file.stem:
            continue
        df = pd.read_csv(OUT/(file.stem+"_a.csv.gz"))
        assert len(df)==80*5*len(CFG["evaluation"][family])
        rows.append(dict(stage="a",recipe=file.stem,**summarize(df,family)))
    top = sorted(rows,key=lambda x:-x["lcb"])[:CFG["top_k"]]
    if len(top)<2:
        raise ValueError(f"Missing candidates for {family}")
    for r in top:
        m = load(r["recipe"])
        df = assess(m,"b")
        rows.append(dict(stage="b",recipe=m["label"],**summarize(df,family)))
    pd.DataFrame(rows).to_csv(OUT/(family+"_ranking.csv"),index=False)
    return load(max(rows[-len(top):],key=lambda x:x["lcb"])["recipe"])


def confirm(family):
    best = rank(family)
    recipe = best["label"]
    print("Validation B selection",recipe,flush=True)
    m = train(family,best["name"],best["budget"],best["horizon"],confirmation=True)
    source = pd.read_csv(OUT/(recipe+"_b.csv.gz"))
    check = pd.read_csv(OUT/(m["label"]+"_b.csv.gz"))
    tol = CFG["tolerances"]
    rows = []
    for (f,s),group in check.groupby(["family","seed"]):
        ref = source[source.family==f]
        ds = group.success.mean()-ref.success.mean()
        dc = group.cost.mean()/ref.cost.mean()-1
        dm = group.outside.mean()-ref.outside.mean()
        if family=="goal":
            passed = ds>=-tol["goal_success"] and group.success.mean()>=.9 and not group.catastrophic.any()
        else:
            passed = (ds>=-tol["tariff_success"] and dc<=tol["relative_cost"] and dm<=tol["outside_minutes"])
        rows.append(dict(family=f,seed=s,success_delta=ds,cost_fraction_delta=dc,outside_delta=dm,
                         reproduced=bool(passed),**summarize(group,family)))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/(family+"_confirmation.csv"),index=False)
    count = int(frame.groupby("seed").reproduced.all().sum())
    print(family,"reproduced",count,flush=True)
    return dict(selected=recipe,confirmed=m["label"],reproduced=count)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--resume",action="store_true")
    a = p.parse_args()
    records = {}
    for family in CFG["evaluation"]:
        path = OUT/(family+"_selection.json")
        if a.resume and path.exists():
            records[family] = json.loads(path.read_text())
        else:
            records[family] = confirm(family)
            write(path,records[family])
    # Independent rerun from initial RNG state, excluding wall time.
    orig = load("goal_goal_ppo_24_50000")
    replica = search("goal_ppo","goal",50000,resume=a.resume,repeat=True)
    a1,b1 = [pd.read_csv(OUT/(r["label"]+"_curve.csv")) for r in (orig,replica)]
    write(OUT/"selection.json",dict(recipes=records,
          deterministic=orig["theta"]==replica["theta"] and a1.equals(b1)))


if __name__=="__main__":
    main()
