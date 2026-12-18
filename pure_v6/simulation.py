"""Batched plant and measurement adapter. The policy receives an observation array."""
import numpy as np
from collections import deque

from environment.batch_v4 import Batch
from pure_v6.observation import ForecastSpec, IssuedForecast, Sensor, encode


def goal_reward(before, after, duration, won, catastrophe, terminal, gamma=.99, shaping=.45):
    prior = -shaping*np.minimum(abs(before),10.)
    later = -shaping*np.minimum(abs(after),10.)
    return 18.*won-24.*catastrophe-.07*(duration/300)+gamma*np.where(terminal,0.,later)-prior


class Simulation:
    def __init__(self, bank, task, ids, horizon, *, supervise=False, tariff=None,
                 initial_scale=1., shaping=.45, comfort=40., history=1):
        self.batch = Batch(bank,task,ids,supervise,tariff)
        self.task,self.shaping,self.comfort = task,shaping,comfort
        self.initial_scale = initial_scale
        b = self.batch
        if initial_scale!=1:
            b.t = b.target+(b.t-b.target)*initial_scale
            b.observe()
        self.sensor = Sensor(len(ids))
        self.forecast = IssuedForecast([bank.cases[i].seed for i in ids],ForecastSpec(horizon))
        self.stuck = np.asarray([bank.cases[i].kind=="stuck_sensor" for i in ids])
        self.frozen = b.measured.copy()
        self.history=deque(maxlen=history)
        self.obs = self.observe()

    def observe(self):
        b = self.batch
        start,end = (2,20) if self.task=="goal" else (120,156)
        if b.i==start:
            self.frozen = b.measured.copy()
        sample = np.where(self.stuck&(start<=b.i<end),self.frozen,b.measured)
        indoor,valid,delta,age,previous = self.sensor.update(sample,b.valid,b.u)
        self.sensor_valid=valid
        forecast = self.forecast.at(b.i,b.ambient,b.tariff.hourly_prices)
        frame=encode(indoor,valid,b.u,previous,b.target,b.ambient,b.i,
                      b.tariff.price(b.i),delta,age,forecast)
        if not self.history:
            self.history.extend([frame]*self.history.maxlen)
        else:
            self.history.append(frame)
        return frame if self.history.maxlen==1 else np.concatenate(tuple(self.history),axis=-1)

    def step(self, action):
        b = self.batch
        before = b.t-b.target
        previous = b.u
        active = ~b.done
        if b.supervise:
            b.measured=self.sensor.last.copy()
            b.valid=self.sensor_valid.copy()
        b.step(action)
        terminated = b.won|b.cat
        if self.task=="goal":
            raw = goal_reward(before,b.t-b.target,b.duration,b.won,b.cat,terminated,
                              shaping=self.shaping)
            reward = raw/3
        else:
            excess = np.maximum(abs(b.t-b.target)-2.,0.)
            raw = (-b.cost-self.comfort*b.outside/3600.-.32*excess**2
                   -.025*abs(b.u-previous)-22*b.cat)
            reward = raw
        self.obs = self.observe()
        return self.obs,np.where(active,reward,0.).astype(np.float32),terminated,b.done,active
