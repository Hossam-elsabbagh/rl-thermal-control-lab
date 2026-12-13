"""Synchronous float64 simulator with independent termination masks and no auto-reset."""
import numpy as np

from environment.plant import HORIZON
from environment.tariff import load_tariff


def intersection(x, y, lo, hi, dt):
    dx = y - x
    denom = np.where(dx == 0, 1., dx)
    a, b = (lo-x)/denom, (hi-x)/denom
    inside = (lo <= x) & (x <= hi)
    start = np.where(dx == 0, ~inside, np.maximum(0., np.minimum(a,b)))
    end = np.where(dx == 0, inside, np.minimum(1., np.maximum(a,b)))
    return start*dt, end*dt


class Bank:
    """A scenario bank can be indexed repeatedly without copying weather profiles."""
    def __init__(self, cases):
        self.cases = cases
        for field in ("noise", "ambient", "load", "missing"):
            setattr(self, field, np.asarray([getattr(c,field) for c in cases]).T.copy())
        self.initial = np.array([c.initial for c in cases], dtype=float)
        self.p = {k:np.array([getattr(c.plant,k) for c in cases], dtype=float)
                  for k in vars(cases[0].plant)}
        if not np.all(self.p["substeps"] == 6):
            raise ValueError("V4 requires six substeps")
        self.tariff = load_tariff()


class Batch:
    def __init__(self, bank, task, ids=None, supervise=False, tariff=None):
        if task not in ("study","goal","tariff"):
            raise ValueError(task)
        self.bank, self.task, self.supervise = bank, task, supervise
        self.ids = ids = np.arange(len(bank.initial)) if ids is None else np.asarray(ids)
        for k, values in bank.p.items():
            setattr(self, k, values[ids])
        if task=="goal":
            self.lower[:],self.upper[:],self.target[:] = 20.,24.,22.
        self.tariff = tariff or bank.tariff
        self.i = 0
        self.t = bank.initial[ids]
        self.u = np.zeros_like(self.t)
        self.elapsed, self.held = self.u.copy(), self.u.copy()
        self.cat = np.zeros(len(ids),bool)
        self.won, self.done = self.cat.copy(),self.cat.copy()
        self.measured = self.target.copy()
        self.observe()

    def observe(self):
        i, ids, b = self.i, self.ids, self.bank
        measured = self.t + b.noise[i,ids]
        self.valid = ~b.missing[i,ids] & (measured >= -50) & (measured <= 80)
        self.measured = np.where(self.valid, measured, self.measured)
        self.ambient, self.load = b.ambient[i,ids], b.load[i,ids]

    def step(self, request):
        request = np.asarray(request)
        if request.shape != self.t.shape or not np.isfinite(request).all() or self.i>=HORIZON:
            raise ValueError("One finite action per environment required before horizon")
        active = ~self.done
        prev, start, task = self.u, self.t, self.task
        self.override = np.zeros_like(active)
        if self.supervise:
            self.override = active & (~self.valid | (self.measured<self.lower) | (self.measured>self.upper))
            request = np.where(self.override, np.where(self.valid,.9*(self.target-self.measured),0.), request)
        applied = np.clip(request, np.maximum(-(self.cool_w>0).astype(float),prev-self.ramp),
                          np.minimum((self.heat_w>0).astype(float),prev+self.ramp))
        self.u = np.where(active, applied, prev)
        q = self.u*np.where(self.u>=0,self.heat_w,self.cool_w)
        power = np.where(q>=0,q/self.efficiency,-q/self.cop)
        duration, outside = np.zeros_like(q),np.zeros_like(q)
        self.cat |= (start<=self.cat_low)|(start>=self.cat_high)
        live = active & ~self.cat
        t = start
        for _ in range(6):
            rate = self.conductance*(self.ambient-t) + q + self.load
            y = t + 50./self.capacity*rate
            hit = live & ((y<=self.cat_low)|(y>=self.cat_high))
            dt = np.where(live,50.,0.)
            if task != "study":
                if hit.any():
                    boundary = np.where(y<=self.cat_low,self.cat_low,self.cat_high)
                    dt[hit] = 50.*(boundary[hit]-t[hit])/(y[hit]-t[hit])
                    y = np.where(hit,boundary,y)
                if task == "goal":
                    a,b = intersection(t,y,21.8,22.2,dt)
                    prior = np.where((t>=21.8)&(t<=22.2),self.held,0.)
                    win = live & (b>=a) & (prior+(b-a)>=900.-1e-9)
                    held = np.where((y>=21.8)&(y<=22.2), prior+np.maximum(0.,b-a),0.)
                    self.held = np.where(win,900.,np.where(live,held,self.held))
                    dt = np.where(win,np.maximum(0.,np.minimum(b,a+900.-prior)),dt)
                    y = np.where(win,t+dt/self.capacity*rate,y)
                    self.won |= win
                a,b = intersection(t,y,self.lower,self.upper,dt)
                outside += dt-np.maximum(0.,b-a)
            else:
                outside += dt*((y<self.lower)|(y>self.upper))
            t = np.where(live,y,t)
            self.cat |= hit
            duration += dt
            live &= ~(hit|self.won)
        # With constant forcings the monotone Euler trajectory has no interior extrema.
        safe = (np.minimum(start,t)>=self.lower)&(np.maximum(start,t)<=self.upper)
        self.t, self.duration, self.outside = t, duration, outside
        self.elapsed += duration
        self.energy = power*duration/3600000
        self.cost = self.energy*self.tariff.price(self.i)
        if task=="goal":
            reward = np.where(self.won,10.,np.where(safe,-.01,-5.))
        elif task=="tariff":
            p = self.tariff
            reward = (-self.cost-p.comfort_per_hour*outside/3600-p.smoothness*abs(self.u-prev)
                      -p.emergency_penalty*self.cat)
        else:
            err = (t-self.target)/((self.upper-self.lower)/2)
            maximum = np.maximum(self.heat_w/self.efficiency,self.cool_w/self.cop)*300/3600000
            # Match Python float.__pow__ used by reward_terms, including last-bit rounding.
            reward = safe.astype(float)-4*np.float_power(err,2)-.5*self.energy/maximum-.1*abs(self.u-prev)-20*(~safe)
        self.i += 1
        self.done |= self.won|self.cat|(self.i==HORIZON)
        self.observe()
        return np.where(active,reward,0.)
