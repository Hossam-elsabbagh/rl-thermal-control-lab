"""Matched development trials on the verified thermal simulator. Optional CUDA for separate Kaggle runs."""
import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.distributions import Normal

from controllers.feedback_v4 import Feedback, forecasts
from environment.batch_v4 import Batch
from scripts.v4_train import CFG, MODELS, OUT, pool, write

METHODS = ("ppo","recurrent","td3","dagger","bptt")


class Actor(nn.Module):
    def __init__(self, recurrent=False):
        super().__init__()
        self.first = nn.Linear(8,32)
        self.gru = nn.GRU(32,32) if recurrent else None
        self.head = nn.Linear(32,2)

    def forward(self,x,state=None):
        y = self.first(x).tanh()
        if self.gru is not None:
            y,state = self.gru(y,state)
        y = self.head(y)
        return y[...,0].tanh(),y[...,1],state


def features(b,h=24):
    a,l,q,lead,ratio = forecasts(b,h)
    return np.stack([(b.measured-22)/2,b.u,(a-22)/15,l/5000,q/5000,
                     np.full_like(q,lead/h),np.full_like(q,ratio/3),
                     np.full_like(q,b.tariff.price(b.i)/3)],axis=-1)


def command(x,z):
    # Shared nominal feed-forward skip connection for every neural method.
    return (-.67*x[...,0]-.55*x[...,2]-.83*x[...,3]+.65*z).clamp(-1,1)


def physics(t,u,ambient,load,capacity,conductance,heat,cool):
    q = u*torch.where(u>=0,heat,cool)
    for _ in range(6):
        t = t+50./capacity*(conductance*(ambient-t)+q+load)
    return t,q


def policy_update(actor,opt,method,data,device):
    x,z,r,v,done,mask,logp,expert = (torch.stack(vals) for vals in zip(*data))
    returns = []
    gae = 0.
    for k in reversed(range(len(r))):
        nv = v[k+1] if k+1<len(r) else 0.
        delta = r[k]+.99*(~done[k])*nv-v[k]
        gae = delta+.94*(~done[k])*gae
        returns.append(gae+v[k])
    ret = torch.stack(returns[::-1])
    advantage = ret-v
    a = (advantage-advantage[mask].mean())/(advantage[mask].std()+1e-6)
    for _ in range(4):
        mu,value,_ = actor(x)
        ratio = (Normal(mu,.12).log_prob(z)-logp).clamp(-10,10).exp()
        surrogate = torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a)
        value_loss = (value-ret).square()
        loss = (.5*value_loss-surrogate)[mask].mean()
        if method=="dagger":
            loss = loss+2.*(command(x,mu)-expert)[mask].square().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(),.5)
        opt.step()
    return dict(loss=loss.item(),value_loss=value_loss[mask].mean().item(),
                ev=(1-(ret-v)[mask].var()/(ret[mask].var()+1e-7)).item(),
                advantage_sd=advantage[mask].std().item(),std=.12,
                entropy=float(.5*np.log(2*np.pi*np.e*.12**2)))


def analytic_update(actor,opt,bank,ids,tensor):
    # Truncated backpropagation over random 12-decision windows. Preserve the
    # actual plant dynamics and use a smooth violation surrogate for gradients.
    ix = np.arange(0,288,12)
    b = Batch(bank,"tariff",ids)
    def expand(array):
        return tensor(np.tile(array,len(ix)))
    capacity,g,heat,cool,eff,cop,ramp = [expand(getattr(b,k)) for k in
        ("capacity","conductance","heat_w","cool_w","efficiency","cop","ramp")]
    t = expand(b.t)
    u = t*0.
    loss = 0.
    for k in range(12):
        xs = []
        for index in ix+k:
            b.i = index
            xs.append(features(b))
        x = tensor(np.concatenate(xs))
        steps = np.repeat(ix+k,len(ids))
        sel = np.tile(ids,len(ix))
        x = torch.cat([((t+tensor(bank.noise[steps,sel])-22.)/2)[:,None],u[:,None],x[:,2:]],1)
        z,_,_ = actor(x)
        prev = u
        u = torch.maximum(u-ramp,torch.minimum(u+ramp,command(x,z)))
        t,q = physics(t,u,tensor(bank.ambient[steps,sel]),tensor(bank.load[steps,sel]),capacity,g,heat,cool)
        cost = torch.where(q>=0,q/eff,-q/cop)*x[:,7]*3/12000.
        loss = loss+(cost+5*(abs(t-22)-1.75).relu().square()+.025*abs(u-prev)).mean()
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(actor.parameters(),1.)
    opt.step()
    return dict(loss=loss.item())


class Twins:
    def __init__(self,actor,device):
        self.actor = copy.deepcopy(actor)
        self.critics = nn.ModuleList([nn.Sequential(nn.Linear(9,32),nn.ReLU(),nn.Linear(32,1))
                                     for _ in range(2)]).to(device)
        self.target = copy.deepcopy(self.critics)
        self.opt = torch.optim.Adam(self.critics.parameters(),lr=.001)
        self.replay = None

    def update(self,actor,opt,data):
        x,z,r,_,done,mask,_,_ = (torch.stack(vals) for vals in zip(*data))
        xp = torch.cat([x[1:],x[-1:]])
        rows = torch.cat([x,z[...,None],r[...,None],done[...,None],xp],-1)[mask]
        self.replay = rows if self.replay is None else torch.cat([self.replay,rows])[-100000:]
        for i in range(40):
            batch = self.replay[torch.randint(len(self.replay),(256,),device=x.device)]
            future = batch[:,11:]
            with torch.no_grad():
                new = (self.actor(future)[0]+(.15*torch.randn_like(batch[:,8])).clip(-.3,.3)).clip(-1,1)
                y = torch.cat([future,new[:,None]],1)
                target = batch[:,9]+.99*(1-batch[:,10])*torch.minimum(*[net(y).flatten() for net in self.target])
            loss = sum((net(batch[:,:9]).flatten()-target).square().mean() for net in self.critics)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            if i%2:
                x0 = batch[:,:8]
                objective = -self.critics[0](torch.cat([x0,actor(x0)[0][:,None]],1)).mean()
                opt.zero_grad()
                objective.backward()
                opt.step()
                with torch.no_grad():
                    for dst,src in [(self.actor,actor),(self.target,self.critics)]:
                        for a,b in zip(dst.parameters(),src.parameters()):
                            a.lerp_(b,.005)
        return dict(loss=loss.item())


def episode(actor,bank,ids,tensor,method,train):
    b = Batch(bank,"tariff",ids)
    teacher = Feedback(b,"Nominal MPC",np.tile([.35,1.,1.,1.,.65,0.,0.,0.],(len(ids),1)))
    data,state = [],None
    cost,kwh,outside,mae,steps,sat,rev = np.zeros((7,len(ids)))
    with torch.no_grad():
        for i in range(288):
            live = ~b.done
            x = tensor(features(b))
            mu,value,state = actor(x.unsqueeze(0),state)
            dist = Normal(mu[0],.12)
            z = dist.sample() if train else mu[0]
            if method=="td3":
                z = z.clip(-1,1)
            expert = tensor(teacher.act(b)) if train and method=="dagger" else z
            prev = b.u
            r = b.step(command(x,z).cpu().numpy())
            if train:
                data.append((x,z,tensor(r),value[0],tensor(b.done).bool().clone(),
                             tensor(live).bool(),dist.log_prob(z),expert))
            cost += b.cost
            kwh += b.energy
            outside += b.outside/60
            mae += b.duration*abs(b.t-22.)
            steps += live
            sat += live*(abs(b.u)>.999)
            rev += live*(prev*b.u<0)*(abs(prev-b.u)>.5)
    success = ~b.cat & (outside<=14.4)
    return data,dict(cost=cost,kwh=kwh,outside=outside,success=success,catastrophic=b.cat,
                    study=success&(mae/np.maximum(b.elapsed,1)<=.8),mae=mae/np.maximum(b.elapsed,1),
                    saturation=sat/steps,reversals=rev/steps,steps=steps)


def run(method,seed,device,updates,lanes,resume,smoke=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tensor = lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    actor = Actor(method=="recurrent").to(device)
    opt = torch.optim.Adam(actor.parameters(),lr=.002)
    td = Twins(actor,device) if method=="td3" else None
    tag = f"{method}_{seed}_{lanes}_{updates}"+("_smoke" if smoke else "")
    folder = MODELS/"neural"
    folder.mkdir(parents=True,exist_ok=True)
    checkpoint = MODELS/"work"/(tag+".pt")
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    history = []
    if resume and checkpoint.exists():
        # Only resume a local checkpoint produced by this script.
        state = torch.load(checkpoint,map_location=device,weights_only=True)
        actor.load_state_dict(state["actor"])
        opt.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["numpy"]
        torch.set_rng_state(state["torch"].cpu())
        if device.startswith("cuda"):
            torch.cuda.set_rng_state(state["cuda"].cpu(),device)
        history = state["history"]
        if td:
            for name in ("actor","critics","target","opt"):
                getattr(td,name).load_state_dict(state[name+"_td"])
            td.replay = state["replay"]
    bank = pool("train","test")
    start = time.perf_counter()
    elapsed = history[-1]["seconds"] if history else 0.
    for i in range(len(history),updates):
        ids = rng.integers(len(bank.cases),size=lanes)
        if method=="bptt":
            diag = analytic_update(actor,opt,bank,ids,tensor)
            metrics = dict(steps=288*lanes)
        else:
            data,metrics = episode(actor,bank,ids,tensor,method,True)
            diag = td.update(actor,opt,data) if td else policy_update(actor,opt,method,data,device)
            metrics = {k:float(v.sum() if k=="steps" else v.mean()) for k,v in metrics.items()}
        history.append(dict(seed=seed,method=method,update=i+1,seconds=elapsed+time.perf_counter()-start,
                            **diag,**metrics))
        payload = dict(history=history,actor=actor.state_dict(),optimizer=opt.state_dict(),
                       numpy=rng.bit_generator.state,torch=torch.get_rng_state())
        if device.startswith("cuda"):
            payload["cuda"] = torch.cuda.get_rng_state(device)
        if td:
            payload.update({k+"_td":getattr(td,k).state_dict() for k in ("actor","critics","target","opt")})
            payload["replay"] = td.replay
        torch.save(payload,checkpoint)
    OUT.mkdir(exist_ok=True,parents=True)
    frame = pd.DataFrame(history)
    frame.to_csv(OUT/(tag+"_learning.csv"),index=False)
    print(tag,int(frame.steps.sum()),history[-1]["seconds"],flush=True)
    if not smoke:
        torch.save(actor.state_dict(),folder/(tag+".pt"))
        val = pool("a","test")
        _,metrics = episode(actor,val,np.arange(len(val.cases)),tensor,method,False)
        table = pd.DataFrame(metrics).assign(seed=seed,method=method,scenario=[c.identifier for c in val.cases])
        table.to_csv(OUT/(tag+"_development.csv"),index=False)
    return frame.steps.sum()


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device",default="cpu")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--seeds",nargs="+",type=int,default=CFG["search"])
    p.add_argument("--methods",nargs="+",choices=METHODS,default=METHODS)
    p.add_argument("--updates",type=int,default=8)
    p.add_argument("--lanes",type=int,default=22)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    for method in args.methods:
        for seed in args.seeds:
            steps = run(method,seed,args.device,1,16,args.resume,True)
            assert steps>=4000
            print("Estimated seconds at 10k/s",args.updates*args.lanes*288/10000,flush=True)
            run(method,seed,args.device,args.updates,args.lanes,args.resume)
