"""Budget a CPU campaign and compare two PPO implementations at smoke scale."""
from dataclasses import replace
import os
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

from pure_v6.data import RESULTS,write
from pure_v6.observation import WIDTH
from pure_v6.simulation import Simulation
from pure_v6.training import Recipe,Trainer,physical_bank


class SingleRoom(gym.Env):
    def __init__(self,bank):
        self.bank=bank
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(WIDTH,),np.float32)
        self.action_space=gym.spaces.Box(-1.,1.,(1,),np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sim=Simulation(self.bank,"tariff",[self.np_random.integers(len(self.bank.cases))],0)
        return self.sim.obs[0],{}

    def step(self,action):
        x,r,t,d,_=self.sim.step(action)
        return x[0],float(r[0]),bool(t[0]),bool(d[0] and not t[0]),{}


def main():
    torch.set_num_threads(1)
    recipe=Recipe("tariff",forecast=0,steps=4000,lanes=24,width=32)
    bank=physical_bank(recipe)
    sb3=PPO("MlpPolicy",SingleRoom(bank),seed=11,n_steps=512,batch_size=256,
            n_epochs=4,device="cpu",policy_kwargs={"net_arch":[32,32]})
    start=time.perf_counter()
    sb3.learn(total_timesteps=recipe.steps)
    sb3_time=time.perf_counter()-start
    trainer=Trainer(recipe,11)
    start=time.perf_counter()
    while trainer.step_count<recipe.steps:
        data,bins=trainer.collect(bank)
        trainer.ppo(data)
    batched=time.perf_counter()-start
    r=replace(recipe,lanes=128,width=64)
    throughput=Trainer(r,11)
    start=time.perf_counter()
    data,stats=throughput.collect(bank)
    collect=time.perf_counter()-start
    throughput.ppo(data)
    elapsed=time.perf_counter()-start
    report=dict(sb3_steps=sb3.num_timesteps,sb3_seconds=sb3_time,
        batched_steps=trainer.step_count,batched_seconds=batched,
        parallel_benchmark=dict(steps=stats["active"],seconds=elapsed,collection_seconds=collect,
            training_steps_per_second=stats["active"]/elapsed,
            environment_steps_per_second=stats["active"]/collect,
            projected_seconds_per_20m=20_000_000*elapsed/stats["active"]),
        logical_cpus=os.cpu_count(),cuda=torch.cuda.is_available(),
        interpretation="Same plant and observation contract. SB3 uses clipped Gaussian actions and fixed rollout lengths. V6 uses a tanh transform and synchronized batches. Smoke throughput is not a convergence comparison.")
    write(RESULTS/"benchmark.json",report)
    print(report)


if __name__=="__main__":
    main()
