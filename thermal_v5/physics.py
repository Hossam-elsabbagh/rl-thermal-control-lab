"""Multi-zone resistance and capacitance model in SI units."""
from dataclasses import dataclass
from math import ceil, isfinite

import numpy as np


@dataclass(frozen=True)
class Zone:
    air_capacity: float
    wall_capacity: float
    air_wall: float
    wall_outdoor: float
    infiltration: float
    ventilation: float
    solar_area: float
    occupant_w: float
    sensor_bias: float = 0.

    def __post_init__(self):
        values = tuple(vars(self).values())
        if (not all(isfinite(v) for v in values) or min(values[:-1])<0
                or min(self.air_capacity,self.wall_capacity)<=0):
            raise ValueError("Invalid thermal parameters")


class Building:
    def __init__(self, zones, coupling, initial):
        self.zones = tuple(zones)
        n = len(self.zones)
        self.coupling = np.asarray(coupling,dtype=float).copy()
        self.air = np.asarray(initial,dtype=float).copy()
        self.wall = self.air.copy()
        if (not n or self.air.shape!=(n,) or self.coupling.shape!=(n,n)
                or not np.isfinite(self.air).all() or not np.isfinite(self.coupling).all()
                or np.any(self.coupling<0) or np.any(np.diag(self.coupling))
                or not np.array_equal(self.coupling,self.coupling.T)):
            raise ValueError("Expected finite temperatures and symmetric inter-zone conductances")
        self.air_c,self.wall_c,self.aw,self.wo,self.inf,self.vent,self.solar,self.people,self.bias = (
            np.array(column) for column in zip(*(tuple(vars(z).values()) for z in self.zones)))
        self.seconds = 0.

    def step(self, seconds, outdoor, solar, occupancy, gains, hvac):
        occ,gains,hvac = (np.asarray(v,dtype=float) for v in (occupancy,gains,hvac))
        if (not all(isfinite(x) for x in (seconds,outdoor,solar)) or seconds<=0 or solar<0
                or any(v.shape!=self.air.shape or not np.isfinite(v).all() for v in (occ,gains,hvac))
                or np.any(occ<0)):
            raise ValueError("Invalid thermal forcing")
        direct = self.inf+self.vent
        rate = max(np.max((self.aw+direct+self.coupling.sum(axis=1))/self.air_c),
                   np.max((self.aw+self.wo)/self.wall_c))
        count = max(1,ceil(2*seconds*rate))
        if count>10_000:
            raise ValueError("Thermal parameters or time step require too many substeps")
        dt = seconds/count
        for _ in range(count):
            exchange = self.aw*(self.wall-self.air)
            air_w = exchange+direct*(outdoor-self.air)+self.coupling@self.air
            air_w -= self.coupling.sum(axis=1)*self.air
            air_w += gains+occ*self.people+hvac
            wall_w = -exchange+self.wo*(outdoor-self.wall)+solar*self.solar
            self.air += dt*air_w/self.air_c
            self.wall += dt*wall_w/self.wall_c
        self.seconds += seconds
        return self.air.copy()

    def measured(self):
        return self.air+self.bias


def equipment_output(device, outdoor):
    """Assumed linear derating for the synthetic profile. Device calibration can replace it."""
    p,u = device.profile,device.applied
    if u>=0:
        delivered = u*p.heat_kw*1000*float(np.clip(1+.01*(outdoor-7),.55,1.15))
        efficiency = p.heat_efficiency
    else:
        delivered = u*p.cool_kw*1000*float(np.clip(1-.012*(outdoor-30),.55,1.15))
        efficiency = p.cooling_cop*float(np.clip(1-.018*(outdoor-30),.5,1.3))
    partial_efficiency = .85+.15*abs(u)
    return delivered, abs(delivered)/(1000*efficiency*partial_efficiency)
