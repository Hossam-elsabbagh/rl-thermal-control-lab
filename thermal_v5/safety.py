"""Independent safety arbitration. A delegated decision carries no command."""
from dataclasses import dataclass
from enum import Enum
from math import isfinite

from .inputs import Quality


class State(str, Enum):
    INITIALIZING = "INITIALIZING"
    NORMAL = "NORMAL"
    DEGRADED = "DEGRADED"
    FALLBACK = "FALLBACK"
    MANUAL_OVERRIDE = "MANUAL_OVERRIDE"
    EMERGENCY = "EMERGENCY"
    RECOVERY = "RECOVERY"


@dataclass(frozen=True)
class SafetyLimits:
    emergency_low: float
    soft_low: float
    soft_high: float
    emergency_high: float
    recovery_samples: int = 3
    require_forecast: bool = False

    def __post_init__(self):
        bounds = self.emergency_low,self.soft_low,self.soft_high,self.emergency_high
        if not all(isfinite(x) for x in bounds) or any(a>=b for a,b in zip(bounds,bounds[1:])):
            raise ValueError("Invalid temperature thresholds")
        if type(self.recovery_samples) is not int or self.recovery_samples<1:
            raise ValueError("Invalid recovery count")


@dataclass(frozen=True)
class Inputs:
    quality: Quality
    communication_ok: bool
    device_available: bool
    interlock: bool
    manual: bool
    permit: bool
    watchdog_ok: bool
    deadline_ok: bool
    forecast_ok: bool
    actual: float


@dataclass(frozen=True)
class Decision:
    state: State
    command: float | None
    reason: str


def valid_action(value):
    return type(value) in (float,int) and isfinite(value) and -1<=value<=1


class Supervisor:
    def __init__(self, limits):
        self.limits = limits
        self.state = State.INITIALIZING
        self.latched = False
        self.healthy = 0
        self.handover = True

    def acknowledge(self, *, authorized):
        if not authorized:
            raise PermissionError("Safety acknowledgment requires authorization")
        self.latched, self.handover, self.healthy = False, True, 0

    def decide(self, inputs, proposed, fallback):
        cfg = self.limits
        temperature = inputs.quality.reading.celsius if inputs.quality.usable else None

        def result(state, command, reason, interrupt=False):
            if interrupt:
                self.healthy, self.handover = 0, True
            self.state = state
            return Decision(state,command,reason)

        if inputs.interlock or (temperature is not None and
                               not cfg.emergency_low<temperature<cfg.emergency_high):
            self.latched = True
        if self.latched:
            return result(State.EMERGENCY,None,"latched_trip",True)
        if inputs.manual:
            return result(State.MANUAL_OVERRIDE,None,"local_control",True)
        if (not inputs.permit or not inputs.device_available or not inputs.communication_ok
                or not inputs.watchdog_ok or not valid_action(inputs.actual)):
            return result(State.FALLBACK,None,"local_takeover",True)
        if temperature is None:
            return result(State.FALLBACK,None,"telemetry_unusable",True)
        if not valid_action(fallback):
            return result(State.FALLBACK,None,"fallback_unavailable",True)

        def directional(value):
            if temperature<=cfg.soft_low:
                return max(0.,value)
            if temperature>=cfg.soft_high:
                return min(0.,value)
            return value

        if (not inputs.deadline_ok or not valid_action(proposed) or
                (cfg.require_forecast and not inputs.forecast_ok)):
            return result(State.DEGRADED,directional(fallback),"conventional_fallback",True)
        if self.handover:
            self.healthy += 1
            if self.healthy < cfg.recovery_samples:
                return result(State.RECOVERY,directional(fallback),"health_confirmation")
            self.handover = False
        allowed = directional(proposed)
        return result(State.NORMAL,allowed,"approved" if allowed==proposed else "temperature_restriction")
