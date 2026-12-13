"""Recurrent constrained PPO with a PID inner loop, isolated from the locked V4 study."""
import argparse
import json
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from torch.distributions import Normal

from controllers.residual_v4 import Policy, ResidualPID
from environment.batch_v4 import Bank, Batch
from scripts.v4_data import ROOT, generate_cases

CFG = json.loads((ROOT/"config/residual_v4.json").read_text())
OUT = ROOT/"results/v4/residual"
MODELS = ROOT/"models/v4/residual"
PERIOD = CFG["macro"]


@lru_cache(maxsize=3)
def bank(stage):
    if stage not in ("train","a","b"):
        raise ValueError("Development scenarios only")
    n = 320 if stage == "train" else 80
    return Bank([c for family, first in zip(CFG["domains"], CFG[stage], strict=True)
                 for c in generate_cases(family, first, n)])


def curriculum(fraction):
    alpha = np.clip((fraction-.08)/.57,0.,1.)
    return (1.-alpha)*np.array(CFG["mixture_start"])+alpha*np.array(CFG["mixture_end"])


def sample(rng, width, fraction, count):
    size = count//4
    group = rng.choice(4, size=width, p=curriculum(fraction))
    return group*size+rng.integers(size,size=width)


def reward(cost, error, exposure, movement, shutdown, dual):
    """One 5-minute interval. Exposure is the fraction of that interval outside."""
    return -(cost + CFG["tracking"]*error + CFG["hinge"]*np.maximum(error-.66,0.)**2
             + CFG["movement"]*movement + CFG["band"]*exposure + CFG["shutdown"]*shutdown
             + dual[0]*(error-CFG["limits"][0]) + dual[1]*(exposure-CFG["limits"][1]))


def update_dual(dual, error, exposure):
    observed = np.array([np.mean(error), np.mean(exposure)])
    return np.clip(dual+np.array(CFG["dual_lr"])*(observed-CFG["limits"]),0.,CFG["dual_max"])


@torch.no_grad()
def rollout(model, data, ids=None, dual=(0.,0.), std=0., trace=None, supervised=False):
    """One macro-action each half hour. The physical controller still acts every step."""
    b = Batch(data,"tariff",ids,supervise=supervised)
    pid = ResidualPID(b)
    device = next(model.parameters()).device if model is not None else "cpu"
    cost, energy, outside, absolute, steps, move, cum_reward = np.zeros((7,len(b.ids)))
    history = []
    memory = None
    for tick in range(288):
        pid.observe(b)
        if tick % PERIOD == 0:
            alive = ~b.done
            macro = np.zeros_like(cost)
            if model is None:
                z = np.zeros_like(cost)
            else:
                x = torch.as_tensor(pid.features(b),dtype=torch.float32,device=device)
                mean, value, memory = model(x[None],memory)
                if std:
                    dist = Normal(mean[0], std)
                    latent = dist.sample()
                    old = dist.log_prob(latent)
                else:
                    latent = mean[0]
                z = latent.cpu().numpy()
        live = ~b.done
        prev = b.u
        request = pid.act(b,z)
        b.step(request)
        err = abs(b.t-22.)
        delta = abs(b.u-prev)
        r = live*reward(b.cost, err*b.duration/300., b.outside/300., delta, b.cat, dual)
        macro += r
        cum_reward += r
        cost += b.cost
        energy += b.energy
        outside += b.outside/60.
        absolute += err*b.duration
        steps += live
        move += delta*live
        if trace is not None:
            trace.append((tick,b.t[0],b.u[0],b.energy[0],b.cost[0],b.tariff.price(tick)))
        if std and (tick+1)%PERIOD == 0:
            history.append((x,latent,old,value[0],macro,alive,b.done.copy()))
        if not std and b.done.all():
            break
    mae = absolute/np.maximum(1,b.elapsed)
    success = ~b.cat & (b.elapsed>=86400.) & (outside<=14.4)
    metrics = dict(cost=cost, kwh=energy, outside=outside, mae=mae, success=success,
                   catastrophic=b.cat, study=success & (mae<=.8), minutes=b.elapsed/60.,
                   steps=steps, movement=move, returns=cum_reward)
    return history, metrics


def optimize(model, opt, history, std, width, rng):
    device = next(model.parameters()).device
    x,z,logp,v = (torch.stack(rows) for rows in list(zip(*history))[:4])
    rewards, active, done = (torch.as_tensor(np.stack(rows),device=device)
                             for rows in list(zip(*history))[4:])
    rewards = rewards.float()
    advantages = torch.zeros_like(v)
    future = torch.zeros_like(v[0])
    for i in range(len(history)-1,-1,-1):
        target = v[i+1] if i+1<len(history) else 0.
        bootstrap = CFG["gamma"]*(~done[i])
        td = rewards[i]+bootstrap*target-v[i]
        future = td + CFG["gae"]*bootstrap*future
        advantages[i] = future
    returns = advantages+v
    adv = (advantages-advantages[active].mean())/advantages[active].std().clamp_min(1e-6)
    clip = CFG["clip"]
    losses = []
    for _ in range(CFG["epochs"]):
        # Keep each entire trajectory together. Reconstruct recurrent state on each epoch.
        for cols in np.array_split(rng.permutation(width),max(1,width//64)):
            j = torch.as_tensor(cols,dtype=torch.long,device=device)
            valid = active[:,j]
            mu, value, _ = model(x[:,j])
            ratio = (Normal(mu,std).log_prob(z[:,j])-logp[:,j]).clamp(-10,10).exp()
            pg = torch.minimum(ratio*adv[:,j],ratio.clamp(1-clip,1+clip)*adv[:,j])
            critic = torch.nn.functional.smooth_l1_loss(value,returns[:,j],reduction="none")
            loss = (-pg+.06*critic)[valid].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            opt.step()
            losses.append(torch.stack([loss.detach(),critic.detach()[valid].mean(),
                                       ((ratio.detach()[valid]-1).abs()>clip).float().mean()]))
    loss,vf,clipped = torch.stack(losses).mean(0).tolist()
    return dict(loss=loss,value_loss=vf,clip_fraction=clipped)


def fit(label, seed, device, updates, width, resume, dest=MODELS, stop_at=None):
    dest.mkdir(parents=True,exist_ok=True)
    work = dest/(label+".resume")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Policy().to(device)
    opt = torch.optim.Adam(model.parameters(),lr=CFG["learning_rate"])
    dual = np.array([.005,.2])
    rows = []
    if resume and work.exists():
        state = torch.load(work,map_location=device,weights_only=True)
        if state["spec"] != (label,seed,updates,width,CFG):
            raise ValueError("Checkpoint does not match experiment")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        rows = state["rows"]
        dual = np.array(state["dual"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["cpu"].cpu())
        if device.startswith("cuda"):
            torch.cuda.set_rng_state(state["cuda"].cpu(),device)
    data = bank("train")
    elapsed = rows[-1]["seconds"] if rows else 0.
    start = time.perf_counter()
    for i in range(len(rows),stop_at or updates):
        frac = i/max(updates-1,1)
        ids = sample(rng,width,frac,len(data.cases))
        std = .52-.32*frac
        history, r = rollout(model,data,ids,dual,std)
        diag = optimize(model,opt,history,std,width,rng)
        observed = r["outside"]/np.maximum(r["minutes"],1.)
        dual = update_dual(dual,r["mae"],observed)
        row = dict(seed=seed,update=i+1,width=width,steps=int(r["steps"].sum()),
                   seconds=elapsed+time.perf_counter()-start,std=std,lambda_error=float(dual[0]),
                   lambda_outside=float(dual[1]),exposure=float(observed.mean()),
                   **{k:float(q.mean()) for k,q in r.items() if k!="steps"}, **diag)
        rows.append(row)
        if (i+1)%10 == 0 or i+1 in (updates,stop_at):
            state = dict(spec=(label,seed,updates,width,CFG), rows=rows, model=model.state_dict(),
                         opt=opt.state_dict(), dual=dual.tolist(), rng=rng.bit_generator.state,
                         cpu=torch.get_rng_state())
            if device.startswith("cuda"):
                state["cuda"] = torch.cuda.get_rng_state(device)
            temp = work.with_suffix(".pending")
            torch.save(state,temp)
            temp.replace(work)
            print(label, i+1, "/", updates, "updates", round(row["seconds"],1),"s",flush=True)
    return model, pd.DataFrame(rows)


def assess(model,data,seed,method):
    _, scores = rollout(model, data)
    return pd.DataFrame(scores).assign(method=method,seed=seed,
        scenario=[c.identifier for c in data.cases], kind=[c.kind for c in data.cases],
        domain=np.repeat(CFG["domains"],len(data.cases)//4))


def job(recipe, seed, device, resume, stage):
    OUT.mkdir(parents=True,exist_ok=True)
    label = f"{stage}_{recipe}_{seed}"
    updates,width = CFG["recipes"][recipe]
    _, check = fit(label+"_smoke", seed, device, 1, 16, resume)
    if check.steps.sum() < 4000:
        raise RuntimeError("Short smoke")
    check.to_csv(OUT/(label+"_smoke.csv"),index=False)
    print(label,"smoke",int(check.steps.sum()),"steps, initial estimate",
          round(updates*check.seconds.iloc[-1],1),"seconds",flush=True)
    model, curve = fit(label,seed,device,updates,width,resume)
    torch.save(model.state_dict(),MODELS/(label+".pt"))
    curve.to_csv(OUT/(label+"_curve.csv"),index=False)
    for split in (("a","b") if stage=="search" else ("b",)):
        result = assess(model.eval(),bank(split),seed,recipe)
        result.to_csv(OUT/(label+"_"+split+".csv"),index=False)


def choose():
    # Two recipes, K=2. A is descriptive and both advance to fresh validation B.
    rows = []
    for split in ("a","b"):
        for name in CFG["recipes"]:
            df = pd.concat([pd.read_csv(OUT/f"search_{name}_{s}_{split}.csv") for s in CFG["search"]])
            utility = sum(df[k]*w for k,w in CFG["utility"].items())
            samples = np.zeros(CFG["bootstrap"])
            rng = np.random.default_rng(674)
            for _, group in df.assign(score=utility).groupby("domain"):
                mean = group.groupby("scenario").score.mean().to_numpy()
                samples += rng.choice(mean,(len(samples),len(mean))).mean(1)/len(CFG["domains"])
            rows.append(dict(split=split,recipe=name,mean=utility.mean(),lcb=np.percentile(samples,2.5)))
    ranking = pd.DataFrame(rows)
    ranking.to_csv(OUT/"selection.csv",index=False)
    return ranking[ranking.split=="b"].sort_values("lcb",ascending=False).iloc[0].recipe


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--stage",choices=["search","confirm"],required=True)
    parser.add_argument("--jobs",nargs="+",required=True)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    for entry in args.jobs:
        recipe,seed = entry.split(":")
        job(recipe,int(seed),args.device,args.resume,args.stage)
