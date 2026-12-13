"""Batched episodic policy search and validation. Checkpoint after every complete update."""
import argparse
import json
import time
from functools import lru_cache

import numpy as np
import pandas as pd

from environment.batch_v4 import Bank, Batch
from controllers.feedback_v4 import Feedback, goal_reward, potential
from scripts.v4_data import MODELS, OUT, ROOT, cases, write

CFG = json.loads((ROOT/"config/search_v4.json").read_text())
GOAL = ("plain","feedback","residual","goal_ppo","imitation")
ORDER = ("test","robustness","randomized","ood")


@lru_cache(maxsize=8)
def pool(stage,family):
    return Bank(cases(family,stage))


def rollout(bank,task,name,params,ids=None,supervise=False,horizon=24,gains=(.55,1.2),
            cap=288,tariff=None,trace=None):
    b = Batch(bank,task,ids,supervise,tariff)
    w = np.broadcast_to(params,(len(b.ids),8))
    policy = Feedback(b,name,w,gains,horizon)
    sums = np.zeros((11,len(b.ids)))
    for i in range(cap):
        prev = b.u
        t = b.t
        live = ~b.done
        if task=="goal":
            start = potential(t,b.held)
        action = policy.act(b)
        reward = b.step(action)
        if task=="goal":
            reward = live*goal_reward(start,potential(b.t,b.held),b.u,prev,b.outside>0,
                                      b.won,b.cat,b.done|(b.i==cap))
        fields = (b.cost,b.energy,b.outside/60,abs(b.t-22)*b.duration,reward,live,
                  b.duration*(abs(b.u)>=.999),live*(prev*b.u<0)*(abs(b.u-prev)>.5),
                  b.override,abs(b.u-prev),live*(abs(action)>1.))
        for total,values in zip(sums,fields):
            total += values
        if trace is not None:
            trace.append((i,b.t[0],b.u[0],b.energy[0],b.cost[0],b.tariff.price(i)))
        if b.done.all():
            break
    cost,kwh,out,abs_err,ret,steps,sat,flips,override,variation,clamped = sums
    mae = abs_err/np.maximum(b.elapsed,1.)
    ok = (b.elapsed>=86400)&~b.cat&(out<=14.4)
    return dict(success=b.won if task=="goal" else ok,study=ok&(mae<=.8),tariff=ok,
                catastrophic=b.cat,cost=cost,kwh=kwh,outside=out,mae=mae,
                minutes=b.elapsed/60,saturation=sat/np.maximum(b.elapsed,1.),
                reversals=flips/steps,overrides=override,variation=variation,steps=steps,
                returns=ret,clipped=clamped/steps)


def evaluate(bank,task,name,weights,seeds,**options):
    ids = np.tile(np.arange(len(bank.cases)),len(seeds))
    result = rollout(bank,task,name,np.repeat(np.atleast_2d(weights),len(bank.cases),axis=0),
                     ids,**options)
    return pd.DataFrame(result).assign(scenario=[bank.cases[i].identifier for i in ids],
            kind=[bank.cases[i].kind for i in ids],seed=np.repeat(seeds,len(bank.cases)),controller=name)


def score(task,multiplier,r,name):
    if task=="goal":
        # Prefer faster holds including fractional last decisions.
        return r["returns"]-.01*r["minutes"]-2*(~r["success"]&~r["catastrophic"])
    return -r["cost"]-multiplier*r["outside"]-20*(~r["success"])-1000*r["catastrophic"]


def initial(name):
    rec = CFG["goal" if name in GOAL else "tariff"]
    return np.asarray(rec["start"],float),np.asarray(rec["scale"],float)


def design(name):
    return "goal" if name in GOAL else "tariff"


def bank_for(family):
    names = CFG["distributions"][family]
    return Bank([c for s in names for c in cases(s,"train")])


def imitate(bank,teacher,seed):
    """Fit a feedback actor to PID and then label the student's visited states."""
    ids = np.random.default_rng(seed).choice(len(bank.cases),192,replace=False)
    center,scale = initial("goal_ppo")
    x,y = [],[]
    theta = center.copy()
    for iteration in range(2):
        b = Batch(bank,"goal",ids)
        student = Feedback(b,"feedback",np.tile(theta,(len(ids),1)))
        expert = Feedback(b,"PID",None,teacher)
        for _ in range(24):
            expert_cmd = expert.act(b)
            proposed = student.act(b)
            err,delta,integral,time,_,_,weather,load = student.features
            thermal = 4400*weather-6000*load
            ff = thermal/np.where(thermal>=0,5500.,6200.)
            live = ~b.done
            x.append(np.column_stack([2*err,delta,integral,ff,np.ones(len(ids)),time])[live])
            y.append(expert_cmd[live])
            b.step(expert_cmd if iteration==0 else proposed)
            if b.done.all():
                break
        X,Y = np.vstack(x),np.hstack(y)
        ix = [0,1,2,3,6,7]
        theta[ix] = np.linalg.solve(X.T@X+np.eye(6)*.1,X.T@Y+.1*center[ix])
    return theta


def search(name,family,budget,confirmation=False,resume=False,horizon=24,smoke=False,repeat=False):
    task = design(name)
    seeds = CFG["confirm" if confirmation else "search"]
    label = f"{family}_{name}_{horizon}_{budget}"+("_confirm" if confirmation else "")+("_repeat" if repeat else "")
    if smoke:
        label += "_smoke" if smoke is True else f"_smoke_for_{smoke}"
    path = MODELS/"work"/label
    path.mkdir(parents=True,exist_ok=True)
    center,scale = initial(name)
    n = len(seeds)
    start = time.perf_counter()
    rng = [np.random.default_rng(s) for s in seeds]
    theta = np.stack([center+g.normal(size=8)*.1*scale for g in rng])
    seen = np.zeros(n)
    dual = np.full(n,.8)
    history = []
    existing = sorted(path.glob("update*.json"))
    elapsed = 0.
    if existing:
        if not resume:
            raise FileExistsError(f"{label} requires --resume")
        data = json.loads(existing[-1].read_text())
        theta,seen,dual = [np.array(data[k]) for k in ("theta","seen","dual")]
        history,elapsed = data["history"],data["seconds"]
        for g,state in zip(rng,data["rng"]):
            g.bit_generator.state = state
    bank = bank_for(family)
    if name=="imitation":
        teacher = np.stack([imitate(bank,(.55,1.2),s) for s in seeds])
        if not existing:
            theta = teacher.copy()
    block = 96 if smoke else (min(2304,max(64,budget//200)) if task=="goal" else
                             min(256,max(8,budget//16000)))
    cap = 24 if task=="goal" else 288
    if smoke:
        cap = min(cap,40)
    print(label,"minimum decisions",budget*n,"estimated seconds at 100k/s",budget*n/100000,flush=True)
    update = len(history)//n
    while seen.min()<budget:
        frac = min(1.,float(seen.mean()/budget))
        noise = np.stack([g.normal(size=(block,8)) for g in rng])
        size = len(bank.cases)
        if family=="cross" and name=="curriculum":
            size = min(size,320+int(640*min(1.,frac*2)))
        ids = np.stack([g.integers(size,size=block) for g in rng])
        if family=="goal":
            ids[:,::5] = np.stack([g.integers(320,640,size=ids[:,::5].shape[1]) for g in rng])
        paired = np.concatenate((noise,-noise),axis=1)
        sigma = scale*(1.-.75*frac)
        params = theta[:,None,:]+sigma*paired
        params[:,:,4] = params[:,:,4].clip(.2,1.)
        r = rollout(bank,task,name,params.reshape(-1,8),np.tile(ids,(1,2)).ravel(),cap=cap,horizon=horizon)
        shape = (n,2*block)
        mult = np.repeat(dual if name=="dual" else np.full(n,2. if name=="conservative" else .75),2*block)
        values = score(task,mult,r,name).reshape(shape)
        diff = values[:,:block]-values[:,block:]
        # Matched scenarios act as a control variate for the Gaussian score estimator.
        adv = (values - np.tile((values[:,:block]+values[:,block:])*.5,(1,2)))
        stable = np.maximum(np.median(abs(diff),axis=1,keepdims=True),.01)
        grad = (paired*np.tanh(adv/stable)[:,:,None]).mean(axis=1)
        if name in ("goal_ppo","imitation","ppo","guard_ppo","dual","residual_mpc"):
            # Single macro-action per episode. Four epochs of clipped Gaussian PPO.
            # Fixed exploration covariance within an update. A centered linear critic
            # is replaced by the mean paired return used as a state baseline.
            old = theta.copy()
            a = adv/np.maximum(adv.std(axis=1,keepdims=True),1e-6)
            for _ in range(4):
                eps = paired-(theta-old)[:,None,:]/sigma
                ratio = np.exp(np.clip(.5*((paired**2-eps**2).sum(axis=2)),-10,10))
                mask = np.where(a>=0,ratio<1.2,ratio>.8)
                grad = (eps*(mask*ratio*a)[:,:,None]).mean(axis=1)
                theta += sigma*.13*grad
        else:
            theta += scale*.45*(1.-.8*frac)*grad
        if name=="imitation":
            theta += .08*(1.-frac)*(teacher-theta)
        else:
            theta = np.clip(theta,center-2.5*scale,center+2.5*scale)
        theta[:,4] = theta[:,4].clip(.2,1.)
        if name=="dual":
            dual = np.clip(dual+.06*(r["outside"].reshape(shape).mean(1)-14.4)/14.4,.05,6.)
        seen += r["steps"].reshape(shape).sum(1)
        update += 1
        for j,seed in enumerate(seeds):
            row = dict(variant=name,seed=seed,update=update,steps=int(seen[j]),multiplier=dual[j],
                       score=values[j].mean(),adv_sd=adv[j].std(),param_sd=sigma.mean(),
                       entropy=float(np.log(sigma*np.sqrt(2*np.pi*np.e)).sum()),
                       **{k:r[k].reshape(shape)[j].mean() for k in
                          ("success","cost","outside","saturation","reversals","catastrophic")})
            row.update(zip(("return_p10","return_median","return_p90"),
                           np.percentile(r["returns"].reshape(shape)[j],[10,50,90])))
            history.append(row)
        data = dict(theta=theta.tolist(),seen=seen.tolist(),history=history,dual=dual.tolist(),
                    rng=[g.bit_generator.state for g in rng],seconds=elapsed+time.perf_counter()-start)
        dest = path/f"update{update:04d}.json"
        # Avoid quadratic storage of long histories in every checkpoint.
        if update%5==0 or seen.min()>=budget:
            write(dest,data)
        if update%10==0:
            print(update,seen.min(),data["seconds"],flush=True)
    meta = dict(name=name,family=family,horizon=horizon,seeds=seeds,theta=theta.tolist(),steps=seen.tolist(),
                budget=budget,seconds=data["seconds"],smoke=bool(smoke),confirm=confirmation,label=label)
    write(MODELS/(label+".json"),meta)
    pd.DataFrame(history).to_csv(OUT/(label+"_curve.csv"),index=False)
    print(label,seen,meta["seconds"],flush=True)
    return meta


def assess(meta,stage):
    blocks = []
    for family in CFG["evaluation"][meta["family"]]:
        df = evaluate(pool(stage,family),design(meta["name"]),meta["name"],meta["theta"],
                      meta["seeds"],horizon=meta["horizon"])
        blocks.append(df.assign(family=family,recipe=meta["label"],stage=stage))
    df = pd.concat(blocks)
    df.to_csv(OUT/(meta["label"]+"_"+stage+".csv.gz"),index=False)
    print(df.groupby("family")[["success","cost","outside","minutes","catastrophic"]].mean(),flush=True)
    return df


def train(family,name,budget,horizon=24,confirmation=False,repeat=False,resume=True):
    smoke = search(name,family,4000,confirmation,resume,horizon,budget,repeat)
    assert min(smoke["steps"])>=4000
    print("Projected from short smoke (seconds)",smoke["seconds"]*budget/4000,flush=True)
    meta = search(name,family,budget,confirmation,resume,horizon,False,repeat)
    assess(meta,"b" if confirmation else "a")
    return meta


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family",choices=CFG["distributions"])
    p.add_argument("recipes",nargs="+")
    p.add_argument("--budget",type=int,required=True)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--confirm",action="store_true")
    a = p.parse_args()
    for item in a.recipes:
        name,_,horizon = item.partition(":")
        train(a.family,name,a.budget,int(horizon or 24),a.confirm,resume=a.resume)
