"""Build operational features without reading hidden disturbances or future truth."""
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np


HORIZONS = (0,6,12,24,48)
WIDTH = 12


@dataclass(frozen=True)
class ForecastSpec:
    horizon: int
    noise: float = .6
    model: str = "persistence-v1"
    provider: str = "synthetic-v6"

    def __post_init__(self):
        if self.horizon not in HORIZONS or not np.isfinite(self.noise) or self.noise<0:
            raise ValueError("Invalid forecast configuration")


class IssuedForecast:
    """Cache deterministic noise by provenance. Weather persistence uses today's measurement only."""
    def __init__(self, seeds, spec):
        self.seeds = np.asarray(seeds,dtype=np.int64)
        self.spec = spec
        self.cache = {}

    def key(self, step, outdoor, prices):
        identity = [1,self.spec.model,self.spec.provider,self.spec.horizon,self.spec.noise,
                    step,self.seeds.tolist(),outdoor.tolist(),list(prices)]
        return sha256(json.dumps(identity,allow_nan=False,separators=(",",":")).encode()).hexdigest()

    def at(self, step, outdoor, prices):
        h = self.spec.horizon
        ix = np.arange(step+1,step+1+h)
        future_price = np.asarray(prices,dtype=float)[(ix//12)%24]
        if not h:
            return np.empty((len(outdoor),0))
        # Retain a bounded number of issued offsets, independent of policy signals.
        key = (self.spec.model,self.spec.provider,h,self.spec.noise,step)
        if key not in self.cache:
            # Prefix consistency across horizons and repeatability across lane order.
            phase = self.seeds[:,None]*.21791+step*.59327+np.arange(h)[None,:]*.73811
            offset = self.spec.noise*(np.sin(phase*7.131)+np.cos(phase*13.433))
            if len(self.cache)>=32:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = offset
        weather = outdoor[:,None]+self.cache[key]
        return np.stack([(weather-22.)/20.,np.broadcast_to(future_price/3.,weather.shape)],axis=-1).reshape(len(outdoor),2*h)


class Sensor:
    """Report repeated plausible readings using excitation and resolution."""
    def __init__(self, n):
        self.last = np.full(n,22.)
        self.previous_action = np.zeros(n)
        self.stable = np.zeros(n,dtype=int)
        self.age = np.zeros(n,dtype=int)

    def update(self, sample, flag, applied):
        valid = flag&np.isfinite(sample)&(sample>=-50)&(sample<=80)
        same = abs(sample-self.last)<=.015
        excited = (abs(applied)>=.35)&(applied*self.previous_action>0)
        self.stable = np.where(valid&same&excited,self.stable+1,0)
        usable = valid&(self.stable<4)
        delta = np.where(usable,sample-self.last,0.)
        self.last = np.where(usable,sample,self.last)
        self.age = np.where(usable,0,self.age+1)
        previous = self.previous_action
        self.previous_action = applied.copy()
        return self.last,usable,delta,self.age,previous


def encode(indoor,valid,applied,previous,target,outdoor,step,price,delta,age,forecast):
    common = np.column_stack(((indoor-target)/5,valid,applied,previous,(target-22)/10,
        (outdoor-22)/20,np.full(len(indoor),np.sin(2*np.pi*step/288)),
        np.full(len(indoor),np.cos(2*np.pi*step/288)),
        np.full(len(indoor),1-step/288),np.full(len(indoor),price/3),delta/2,np.minimum(age,12)/12))
    return np.column_stack((common,forecast)).astype(np.float32)
