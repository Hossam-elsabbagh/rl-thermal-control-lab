"""Batched CPU-first PPO, SAC and TD3. Environment termination and truncation differ."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from environment.batch_v4 import Bank
from pure_v6.data import load
from pure_v6.observation import WIDTH
from pure_v6.policy import Actor,mlp
from pure_v6.simulation import Simulation


GAMMA=.99


@dataclass(frozen=True)
class Recipe:
    task: str
    algorithm: str = "ppo"
    forecast: int = 6
    width: int = 64
    lanes: int = 128
    steps: int = 500_000
    shaping: float = .45
    comfort: float = 40.
    curriculum: bool = False
    mixture: str = "nominal"
    constrain: bool = False
    lr: float = .001
    entropy: float = .003
    history: int = 1


def physical_bank(recipe):
    base="goal_test" if recipe.task=="goal" else "test"
    families=[base]
    if recipe.mixture!="nominal":
        families+=["goal_robustness" if recipe.task=="goal" else "robustness","randomized"]
    if recipe.mixture=="wide":
        families+=["ood"]
    return Bank([case for family in families for case in load(family,"train")])


def gae(reward,value,next_value,terminated,done,active):
    advantage=torch.zeros_like(value)
    follow=torch.zeros_like(value[0])
    for t in reversed(range(len(value))):
        residual=reward[t]+GAMMA*(~terminated[t])*next_value[t]-value[t]
        follow=(residual+GAMMA*.95*(~done[t])*follow)*active[t]
        advantage[t]=follow
    return advantage


class Replay:
    def __init__(self, width, capacity=200_000):
        self.buffer=np.empty((capacity,width),dtype=np.float32)
        self.total=0

    def add(self, values):
        size=len(self.buffer)
        if len(values)>size:
            values=values[-size:]
        self.buffer[(self.total+np.arange(len(values)))%size]=values
        self.total+=len(values)

    def sample(self,generator,n):
        return self.buffer[generator.integers(min(self.total,len(self.buffer)),size=n)]

    def state(self):
        return self.total,torch.from_numpy(self.buffer[:min(self.total,len(self.buffer))].copy())

    def restore(self, state):
        self.total,seen=state
        self.buffer[:len(seen)]=seen.numpy()


class Trainer:
    def __init__(self, recipe, seed, device="cpu"):
        torch.manual_seed(seed)
        random.seed(seed)
        self.rng=np.random.default_rng(seed)
        self.recipe,self.seed,self.device=recipe,seed,torch.device(device)
        self.inputs=(WIDTH+2*recipe.forecast)*recipe.history
        self.actor=Actor(self.inputs,recipe.width,recipe.algorithm=="sac",recipe.history).to(self.device)
        self.critic=(mlp(self.inputs,recipe.width,1) if recipe.algorithm=="ppo" else
                     nn.ModuleList(mlp(self.inputs+1,recipe.width,1) for _ in range(2))).to(self.device)
        self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=recipe.lr)
        self.critic_opt=torch.optim.Adam(self.critic.parameters(),lr=recipe.lr)
        self.step_count,self.iteration,self.dual=0,0,0.
        self.curve=[]
        if recipe.algorithm!="ppo":
            self.target_critic=deepcopy(self.critic).requires_grad_(False)
            self.target_actor=deepcopy(self.actor).requires_grad_(False)
            self.replay=Replay(2*self.inputs+3)

    def tensor(self,array):
        return torch.as_tensor(array,device=self.device)

    @torch.no_grad()
    def collect(self,bank):
        r=self.recipe
        progress=min(1.,self.step_count/max(1,.45*r.steps)) if r.curriculum else 1.
        limit=max(320,math.ceil(len(bank.cases)*progress))
        ids=self.rng.integers(limit,size=r.lanes)
        sim=Simulation(bank,r.task,ids,r.forecast,initial_scale=.3+.7*progress,
                       shaping=r.shaping,comfort=r.comfort+self.dual,history=r.history)
        obs=self.tensor(sim.obs)
        device=self.device
        shape=(288,r.lanes)
        features=torch.empty((*shape,self.inputs),device=device)
        next_features=torch.empty_like(features)
        latent,reward,logp=(torch.empty(shape,device=device) for _ in range(3))
        terminal,done,active=(torch.empty(shape,dtype=torch.bool,device=device) for _ in range(3))
        total=np.zeros(r.lanes)
        energy=np.zeros(r.lanes)
        outside=np.zeros(r.lanes)
        saturated=changes=0
        prev=np.zeros(r.lanes)
        for tick in range(288):
            features[tick]=obs
            dist=self.actor.distribution(obs)
            z=dist.sample()
            if r.algorithm=="td3":
                z=self.actor.net(obs)[:,0]+.35*torch.randn(r.lanes,device=device)
            request=z.tanh().cpu().numpy()
            x,rr,tt,dd,aa=sim.step(request)
            obs=self.tensor(x)
            next_features[tick]=obs
            latent[tick],logp[tick]=z,dist.log_prob(z)
            reward[tick],terminal[tick],done[tick],active[tick]=map(self.tensor,(rr,tt,dd,aa))
            total+=rr
            energy+=sim.batch.energy
            outside+=sim.batch.outside/60
            saturated+=int(((abs(request)>=.95)&aa).sum())
            changes+=int(((prev*request<0)&(abs(request-prev)>.7)&aa).sum())
            prev=request
            if dd.all():
                break
        n=tick+1
        count=int(active[:n].sum().item())
        self.step_count+=count
        if r.constrain:
            self.dual=max(0.,min(200.,self.dual+np.mean(outside)-14.4))
        r10,r50,r90=np.percentile(total,[10,50,90])
        bins=dict(steps=self.step_count,active=count,returns=float(total.mean()),
                  return_sd=float(total.std()),return_p10=float(r10),return_median=float(r50),
                  return_p90=float(r90),outside=float(outside.mean()),
                  energy=float(energy.mean()),wins=float(sim.batch.won.mean()),
                  catastrophic=int(sim.batch.cat.sum()),saturation=saturated/count,
                  reversals=changes/count,dual=self.dual)
        return (features[:n],next_features[:n],latent[:n],reward[:n],logp[:n],
                terminal[:n],done[:n],active[:n]),bins

    def ppo(self,data):
        x,xp,z,r,old,term,done,active=data
        with torch.no_grad():
            v=self.critic(x).squeeze(-1)
            vp=self.critic(xp).squeeze(-1)
            advantage=gae(r,v,vp,term,done,active)
            returns=(advantage+v)[active]
            adv=advantage[active]
            norm=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
            ev=1-(returns-v[active]).var(unbiased=False)/(returns.var(unbiased=False)+1e-7)
        x,z,old=x[active],z[active],old[active]
        records=[]
        # A constant-sized number of minibatches per pass bounds optimizer work at large lane counts.
        for _ in range(4):
            for ids in torch.randperm(len(x),device=self.device).split(2048):
                obs=x[ids]
                dist=self.actor.distribution(obs)
                ratio=(dist.log_prob(z[ids])-old[ids]).clamp(-12,12).exp()
                policy=-torch.minimum(ratio*norm[ids],ratio.clamp(.8,1.2)*norm[ids]).mean()
                entropy=dist.entropy().mean()
                value=F.smooth_l1_loss(self.critic(obs).flatten(),returns[ids])
                self.update(self.actor_opt,self.actor,policy-self.recipe.entropy*entropy)
                self.update(self.critic_opt,self.critic,value)
                records.append((policy.detach(),value.detach(),entropy.detach()))
        policy,value,entropy=torch.stack([torch.stack(row) for row in records]).mean(0).tolist()
        a10,a50,a90=torch.quantile(adv,self.tensor(np.array([.1,.5,.9],dtype=np.float32))).tolist()
        return dict(policy_loss=policy,value_loss=value,entropy=entropy,explained_variance=ev.item(),
                    action_std=self.actor.log_std.exp().item(),advantage_sd=adv.std(unbiased=False).item(),
                    advantage_p10=a10,advantage_median=a50,advantage_p90=a90)

    @staticmethod
    def update(opt,net,objective):
        opt.zero_grad()
        objective.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()

    @staticmethod
    def squash(dist):
        z=dist.rsample()
        return z.tanh(),dist.log_prob(z)-2*(math.log(2)-z-F.softplus(-2*z))

    def off_policy(self,data):
        x,xp,z,r,_,term,_,active=data
        fields=torch.cat([x,xp,z.tanh().unsqueeze(-1),r.unsqueeze(-1),term.unsqueeze(-1)],-1)
        self.replay.add(fields[active].cpu().numpy())
        size=self.inputs
        sac=self.recipe.algorithm=="sac"
        entropy=0.
        for i in range(96):
            rows=self.tensor(self.replay.sample(self.rng,256))
            obs,following=rows[:,:size],rows[:,size:2*size]
            act,reward,terminal=rows[:,-3:].T
            with torch.no_grad():
                if sac:
                    action,lp=self.squash(self.actor.distribution(following))
                else:
                    action=(self.target_actor(following)+(.2*torch.randn_like(act)).clamp(-.4,.4)).clamp(-1,1)
                    lp=torch.zeros_like(action)
                nxt=torch.cat([following,action[:,None]],-1)
                target=reward+GAMMA*(1-terminal)*(torch.minimum(
                    *(net(nxt).flatten() for net in self.target_critic))-(.08*lp if sac else 0.))
            curr=torch.cat([obs,act[:,None]],-1)
            loss=sum(F.smooth_l1_loss(net(curr).flatten(),target) for net in self.critic)
            self.update(self.critic_opt,self.critic,loss)
            if sac or i%2==0:
                if sac:
                    action,lp=self.squash(self.actor.distribution(obs))
                    entropy=float(-lp.detach().mean())
                else:
                    action=self.actor(obs)
                    lp=torch.zeros_like(action)
                xq=torch.cat([obs,action[:,None]],-1)
                estimates=[net(xq).flatten() for net in self.critic]
                objective=(.08*lp-torch.minimum(*estimates) if sac else -estimates[0]).mean()
                self.update(self.actor_opt,self.actor,objective)
                with torch.no_grad():
                    for online,target_net in ((self.actor,self.target_actor),(self.critic,self.target_critic)):
                        for current,frozen in zip(online.parameters(),target_net.parameters(),strict=True):
                            frozen.lerp_(current,.01)
        return dict(policy_loss=objective.item(),value_loss=loss.item(),entropy=entropy,
                    explained_variance=None,action_std=None,advantage_sd=None)

    def save(self,path):
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        bundle=dict(recipe=asdict(self.recipe),seed=self.seed,device=str(self.device),
                    actor=self.actor.state_dict(),critic=self.critic.state_dict(),
                    actor_opt=self.actor_opt.state_dict(),critic_opt=self.critic_opt.state_dict(),
                    steps=self.step_count,iteration=self.iteration,dual=self.dual,curve=self.curve,
                    random_state=self.rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type=="cuda" else None)
        if self.recipe.algorithm!="ppo":
            bundle.update(target_actor=self.target_actor.state_dict(),
                          target_critic=self.target_critic.state_dict(),replay=self.replay.state())
        temp=path.with_suffix(".tmp")
        torch.save(bundle,temp)
        temp.replace(path)

    def restore(self,path):
        saved=torch.load(path,map_location="cpu",weights_only=True)
        if Recipe(**saved["recipe"])!=self.recipe or saved["seed"]!=self.seed or saved["device"]!=str(self.device):
            raise ValueError("Incompatible resume configuration")
        self.actor.load_state_dict(saved["actor"])
        self.critic.load_state_dict(saved["critic"])
        self.actor_opt.load_state_dict(saved["actor_opt"])
        self.critic_opt.load_state_dict(saved["critic_opt"])
        self.step_count,self.iteration,self.dual=saved["steps"],saved["iteration"],saved["dual"]
        self.curve=saved["curve"]
        self.rng.bit_generator.state=saved["random_state"]
        torch.set_rng_state(saved["torch_rng"])
        if saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"],self.device)
        if self.recipe.algorithm!="ppo":
            self.target_actor.load_state_dict(saved["target_actor"])
            self.target_critic.load_state_dict(saved["target_critic"])
            self.replay.restore(saved["replay"])

    def train(self,bank,path):
        while self.step_count<self.recipe.steps:
            begin=time.perf_counter()
            previous=self.step_count
            batch,stats=self.collect(bank)
            collected=time.perf_counter()-begin
            metrics=self.ppo(batch) if self.recipe.algorithm=="ppo" else self.off_policy(batch)
            self.iteration+=1
            self.curve.append(stats|metrics|{"iteration":self.iteration,"collection_seconds":collected,
                                          "seconds":time.perf_counter()-begin})
            if self.iteration%8==0 or self.step_count>=self.recipe.steps:
                self.save(path)
            if self.recipe.steps>=5_000_000 and self.step_count//1_000_000>previous//1_000_000:
                print(self.recipe.task,self.recipe.algorithm,self.seed,
                      self.step_count,"/",self.recipe.steps,"active steps",flush=True)
        return self.curve
