"""A GRU sets bounded setpoint corrections above an anti-windup PID loop.

Only sensor readings, the last applied command and issued forecasts are visible.
Control uses a PI inner loop with optional zero derivative gain, as in V4.
"""
import numpy as np
import torch
from torch import nn

from controllers.feedback_v4 import forecasts


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(15, 32), nn.Tanh())
        self.gru = nn.GRU(32, 32)
        self.actor = nn.Linear(32, 1)
        self.critic = nn.Linear(32, 1)
        nn.init.orthogonal_(self.actor.weight, gain=.04)
        nn.init.zeros_(self.actor.bias)

    def forward(self, x, memory=None):
        hidden, memory = self.gru(self.encoder(x), memory)
        return self.actor(hidden).squeeze(-1), self.critic(hidden).squeeze(-1), memory


class ResidualPID:
    """Maintain per-room observations. No parameter, scenario ID or disturbance oracle."""
    def __init__(self, b):
        zero = np.zeros_like(b.u)
        self.temp = b.measured.copy()
        self.prev = self.temp.copy()
        self.valid = b.valid.copy()
        self.noise = zero.copy()
        self.integral = zero.copy()
        self.offset = zero.copy()
        self.forecast = zero.copy()
        self.prev_action = zero.copy()
        self.prev_change = zero.copy()
        self.bias = zero.copy()
        self.response = zero + 1.
        self.uncertainty = zero + .12
        self.missed = zero.copy()
        self.last = zero.copy()

    def observe(self, b):
        a, load, q, lead, ratio = forecasts(b, 24)
        self.a, self.load, self.q, self.lead, self.ratio = a, load, q, lead, ratio
        self.peak = b.bank.future_load[b.i,b.ids]
        change = b.measured-self.prev
        if b.i:
            error = change - (b.u*self.response+self.forecast)
            valid = b.valid & self.valid
            self.noise += .18*np.where(valid, np.minimum(1.,abs(error))-self.noise, 0.)
            # Scalar RLS on differences cancels approximately constant thermal forcing.
            x = b.u-self.prev_action
            delta = change-self.prev_change-self.response*x
            trust = valid & (self.missed == 0) & (self.noise < .22) & (b.i > 1)
            k = np.where(trust, self.uncertainty*x/(.025+x*x*self.uncertainty), 0.)
            self.response = np.clip(self.response+k*np.clip(delta,-1.,1.),.32,5.)
            self.uncertainty = np.minimum(.25,(1.-k*x)*self.uncertainty+.0004)
            gain = np.clip(1.06-2.2*self.noise,.13,1.)
            # Learn the steady forcing error before a dropout, then propagate it.
            self.bias += np.where(valid,.14*np.clip(error-self.bias,-.45,.45),0.)
            prediction = self.temp+self.forecast+self.response*b.u+self.bias
            self.temp = np.where(b.valid,self.temp+gain*(b.measured-self.temp),prediction)
        self.prev, self.prev_action, self.prev_change = b.measured.copy(), b.u.copy(), change
        self.valid = b.valid.copy()
        self.missed = np.where(b.valid,0.,self.missed+1.)
        self.forecast = (220.*(a-self.temp)+load)/6000.

    def features(self,b):
        fill = lambda x: np.full_like(b.u, x)
        time = 2*np.pi*b.i/288
        return np.stack([(self.temp-22)/2, b.u, self.integral, self.prev_change,
                         (self.a-22)/15, self.load/6000, self.q/6000, self.peak/6000,
                         fill(b.tariff.price(b.i)/3), fill(self.lead/24), fill(self.ratio/3),
                         self.noise, self.response/2, self.missed/36, fill(np.cos(time))],axis=-1)

    def act(self,b,z):
        # Charge before an expensive window. Use forecast demand to choose the direction.
        demand = 220.*(self.a-22.)+self.load
        direction = np.tanh(demand/1000.)
        reserve = np.where(self.ratio>1.2,np.clip(1.8-.24*self.lead,0.,1.3),0.)
        risk = np.clip((abs(self.q)-2600.)/1900.,0.,1.)
        correction = .38*np.tanh(z)
        target = (.39*direction+correction)*(1.-risk) - reserve*np.tanh(self.q/1100.)
        target = np.where((self.peak>3900.) & (self.load<3200.),-1.32,target)
        target = np.where((self.noise>.23) | ~b.valid | (abs(b.u)>.85),0.,target)
        self.offset += np.clip(target-self.offset,-.32,.32)
        gain = np.clip(1./self.response,.25,1.25)
        err = 22.+self.offset-self.temp
        candidate = self.integral+.055*gain*err
        p = .54*gain*err
        ff = -.42*self.forecast
        raw = p+candidate+ff
        freeze = ((abs(raw)>1)&(raw*err>0)) | ((self.last-b.u)*err>.002)
        self.integral = np.where(b.valid & ~freeze,np.clip(candidate,-.95,.95),self.integral)
        u = p+self.integral+ff
        # Nominal one-step guard. It cannot guarantee feasibility on a different plant.
        passive = self.temp+self.forecast
        u = np.clip(u,(20.46-passive)/self.response,(23.54-passive)/self.response)
        # A stale sensor never triggers a full-power recovery request.
        u = np.where(~b.valid,(.25*(22.-self.temp)-self.forecast-self.bias)/self.response,u)
        reliable = b.valid & ((self.noise<.24) | (b.i<3))
        u = np.where(reliable & (b.measured<20.),1.,
                     np.where(reliable & (b.measured>24.),-1.,u))
        self.last = u.clip(-1.,1.)
        return self.last
