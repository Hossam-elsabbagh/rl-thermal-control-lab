"""Command envelopes, readback and deterministic software device emulation."""
from dataclasses import dataclass
from math import isfinite
from typing import Protocol

from .safety import valid_action


@dataclass(frozen=True)
class Equipment:
    heat_kw: float
    cool_kw: float
    min_on: float
    min_off: float
    switch_lockout: float
    ramp_per_second: float
    heat_efficiency: float = 1.
    cooling_cop: float = 3.
    startup_delay: float = 0.
    shutdown_delay: float = 0.

    def __post_init__(self):
        fields = tuple(vars(self).values())
        if (not all(isfinite(x) and x>=0 for x in fields) or
                min(self.heat_efficiency,self.cooling_cop,self.ramp_per_second)<=0 or
                max(self.heat_kw,self.cool_kw)<=0):
            raise ValueError("Invalid equipment profile")


@dataclass(frozen=True)
class Request:
    token: str
    action: float
    issued: float
    expires: float


@dataclass(frozen=True)
class DeviceState:
    measured: float
    available: bool
    interlock: bool
    manual: bool
    applied: float
    electrical_kw: float


@dataclass(frozen=True)
class Ack:
    token: str
    accepted: bool
    reason: str


class TelemetryAdapter(Protocol):
    def read(self, now: float) -> DeviceState: ...


class MockDevice:
    """A normal command cannot override a trip or an authorized local owner."""
    def __init__(self, profile, now=0.):
        self.profile = profile
        self.now, self.changed, self.stopped = now, now, now
        self.applied = 0.
        self.previous_direction = 0
        self.request = None
        self.available, self.interlock, self.manual = True, False, False
        self.reject, self.stuck, self.partial = False, False, 1.
        self.sent = 0
        self.last_issued = None
        self.last_token = None

    def read(self, now):
        efficiency = self.profile.heat_efficiency if self.applied>=0 else self.profile.cooling_cop
        capacity = self.profile.heat_kw if self.applied>=0 else self.profile.cool_kw
        return DeviceState(self.now,self.available,self.interlock,self.manual,
                           self.applied,abs(self.applied)*capacity/efficiency)

    def submit(self, request, now):
        self.sent += 1
        reason = "accepted"
        if self.interlock or self.manual or not self.available or self.reject:
            reason = "device_rejected"
        elif (not request.token or not valid_action(request.action) or
                not all(isfinite(x) for x in (now,request.issued,request.expires)) or
                not request.issued<=now<request.expires or now<self.now):
            reason = "bad_envelope"
        elif request.token==self.last_token or (self.last_issued is not None and
                                               request.issued<=self.last_issued):
            reason = "duplicate_or_reordered"
        if reason!="accepted":
            return Ack(request.token,False,reason)
        self.last_token, self.last_issued = request.token, request.issued
        self.request = request
        return Ack(request.token,True,reason)

    def release(self):
        self.request = None

    def advance(self, now, local=0.):
        if not isfinite(now) or now<self.now or not valid_action(local):
            raise ValueError("Invalid device clock or local request")
        if self.interlock:
            self.request = None
            if self.applied:
                self.previous_direction = 1 if self.applied>0 else -1
                self.stopped = now
                self.changed = now
            self.applied, self.now = 0., now
            return self.read(now)
        if self.request is not None and (now>=self.request.expires or self.manual or not self.available):
            self.release()
        requested = local if self.request is None else self.request.action*self.partial
        if (requested>0 and not self.profile.heat_kw) or (requested<0 and not self.profile.cool_kw):
            requested = 0.
        start_delay = self.profile.startup_delay if self.request is not None else 0.
        stop_delay = self.profile.shutdown_delay if self.request is not None else 0.
        issued = self.request.issued if self.request is not None else now
        if not self.applied and requested and now-issued<start_delay:
            requested = 0.
        if self.applied and requested*self.applied<=0 and now-issued<stop_delay:
            requested = self.applied
        if self.applied and requested*self.applied<=0:
            requested = self.applied if now-self.changed<self.profile.min_on else 0.
        elif not self.applied and requested:
            switch = requested*self.previous_direction<0
            if now-self.stopped<max(self.profile.min_off,self.profile.switch_lockout if switch else 0.):
                requested = 0.
        gap = (now-self.now)*self.profile.ramp_per_second
        actual = self.applied if self.stuck else self.applied+max(-gap,min(gap,requested-self.applied))
        if abs(actual)<1e-10:
            actual = 0.
        if self.applied and not actual:
            self.stopped = now
            self.previous_direction = 1 if self.applied>0 else -1
        if bool(self.applied)!=bool(actual):
            self.changed = now
        self.applied,self.now = actual,now
        return self.read(now)
