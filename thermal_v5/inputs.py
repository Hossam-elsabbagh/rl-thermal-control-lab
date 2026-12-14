"""Validate telemetry and forecast availability at the decision boundary."""
from collections import OrderedDict, deque
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from statistics import median, pstdev


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Reading:
    sensor: str
    measured: float
    arrived: float
    celsius: float
    valid: bool = True


@dataclass(frozen=True)
class Quality:
    reading: Reading | None
    issues: tuple[str, ...] = ()

    @property
    def usable(self):
        return not self.issues and self.reading is not None


@dataclass(frozen=True)
class SensorLimits:
    max_age: float = 360
    max_delay: float = 120
    low: float = -30
    high: float = 65
    window: int = 5
    resolution: float = .05
    excitation: float = .4
    max_jump_per_minute: float = .8
    reference_error: float = .8
    noise_limit: float = .35

    def __post_init__(self):
        values = (self.max_age, self.max_delay, self.low, self.high, self.resolution,
                  self.excitation, self.max_jump_per_minute, self.reference_error, self.noise_limit)
        if (not all(isfinite(v) for v in values) or self.low >= self.high or
                min(self.max_age, self.max_delay, *values[4:]) <= 0 or
                not isinstance(self.window, int) or self.window < 3):
            raise ValueError("Invalid sensor limits")


class SensorMonitor:
    def __init__(self, sensor, limits=SensorLimits()):
        self.sensor, self.limits = sensor, limits
        self.samples = deque(maxlen=limits.window)
        self.last_time = None

    def check(self, reading, now, *, applied=0., reference=None):
        cfg = self.limits
        if reading is None:
            return Quality(None, ("missing",))
        if reading.sensor != self.sensor:
            return Quality(reading, ("wrong_sensor",))
        if not all(isfinite(x) for x in (now, reading.measured, reading.arrived, reading.celsius, applied)):
            return Quality(reading, ("nonfinite",))
        if not reading.valid:
            return Quality(reading, ("invalid_flag",))
        if not reading.measured <= reading.arrived <= now:
            return Quality(reading, ("clock_order",))
        issues = []
        if now-reading.measured > cfg.max_age:
            issues.append("stale")
        if reading.arrived-reading.measured > cfg.max_delay:
            issues.append("delayed")
        if self.last_time is not None and reading.measured <= self.last_time:
            issues.append("duplicate" if reading.measured==self.last_time else "out_of_order")
        if not cfg.low <= reading.celsius <= cfg.high:
            issues.append("out_of_range")
        if issues:
            return Quality(reading, tuple(issues))
        self.last_time = reading.measured
        reliable_reference = (reference is not None and reference.sensor != self.sensor and reference.valid
            and all(isfinite(v) for v in (reference.measured, reference.arrived, reference.celsius))
            and reference.measured <= reference.arrived <= now
            and abs(reference.measured-reading.measured) <= cfg.max_age
            and now-reference.measured <= cfg.max_age and cfg.low <= reference.celsius <= cfg.high)
        difference = reading.celsius-reference.celsius if reliable_reference else None
        if self.samples:
            prev = self.samples[-1][0]
            limit = cfg.max_jump_per_minute*(reading.measured-prev.measured)/60
            if abs(prev.celsius-reading.celsius) > limit+cfg.resolution:
                issues.append("jump")
        self.samples.append((reading, applied, difference))
        if difference is not None and abs(difference)>cfg.reference_error:
            issues.append("reference_disagreement")
        if len(self.samples)==cfg.window:
            temp = [r.celsius for r,_,_ in self.samples]
            actions = [a for _,a,_ in self.samples]
            # Same-direction sustained input supplies evidence that a flat signal is suspicious.
            offsets = [d for _,_,d in self.samples]
            reference_moves = (all(d is not None for d in offsets) and
                               max(offsets)-min(offsets)>2*cfg.resolution)
            no_reference = all(d is None for d in offsets)
            excited = min(actions)>=cfg.excitation or max(actions)<=-cfg.excitation
            if max(temp)-min(temp)<=cfg.resolution and (reference_moves or (no_reference and excited)):
                issues.append("suspected_frozen")
            signal = offsets if all(d is not None for d in offsets) else temp
            diffs = [b-a for a,b in zip(signal,signal[1:])]
            centered = median(diffs)
            reversals = sum(a*b<0 for a,b in zip(diffs,diffs[1:]))
            if reversals>=len(diffs)-1 and pstdev(x-centered for x in diffs)>cfg.noise_limit:
                issues.append("noisy")
            if all(d is not None for d in offsets) and abs(offsets[-1]-offsets[0])>cfg.reference_error:
                trend = [b-a for a,b in zip(offsets,offsets[1:])]
                if min(trend)>=0 or max(trend)<=0:
                    issues.append("suspected_drift")
        return Quality(reading, tuple(issues))


@dataclass(frozen=True)
class Forecast:
    kind: str
    provider: str
    model_version: str
    issued: float
    arrived: float
    times: tuple[float, ...]
    outdoor: tuple[float, ...]
    gains: tuple[float, ...]
    prices: tuple[float, ...]
    oracle: bool = False

    def validate(self, now, max_age, *, research_oracle=False):
        if (self.oracle or self.kind=="perfect") and not research_oracle:
            return "oracle"
        if not all(isfinite(v) for v in (now, max_age, self.issued, self.arrived)):
            return "clock"
        if not self.issued <= self.arrived <= now:
            return "unavailable"
        if now-self.issued > max_age:
            return "stale"
        if not self.times or not (len(self.times)==len(self.outdoor)==len(self.gains)==len(self.prices)):
            return "shape"
        if (not all(isfinite(v) for series in (self.times,self.outdoor,self.gains,self.prices) for v in series)
                or any(b<=a for a,b in zip(self.times,self.times[1:])) or self.times[0]<self.issued
                or self.times[-1]<=now):
            return "invalid"
        return None


class ForecastCache:
    def __init__(self, ttl=600, maximum=128):
        if not isfinite(ttl) or ttl<=0 or not isinstance(maximum,int) or maximum<1:
            raise ValueError("Invalid forecast cache limits")
        self.ttl, self.maximum = ttl, maximum
        self.entries = OrderedDict()

    def get(self, configuration, inputs, issuance, now, build):
        if not isfinite(now) or not isfinite(issuance) or issuance>now:
            raise ValueError("Invalid forecast issuance")
        key = fingerprint({"schema": 1, "configuration": configuration,
                           "inputs": inputs, "issued": issuance})
        if key in self.entries:
            saved, forecast = self.entries[key]
            if 0 <= now-saved < self.ttl:
                self.entries.move_to_end(key)
                return forecast
        forecast = build()
        self.entries[key] = (now, forecast)
        self.entries.move_to_end(key)
        while len(self.entries)>self.maximum:
            self.entries.popitem(last=False)
        return forecast

    def invalidate(self):
        self.entries.clear()


def select_forecast(history, now, max_age):
    """Select past issues without exposing future issues to the controller."""
    available = [f for f in history if f.validate(now,max_age) is None]
    return max(available,key=lambda f:(f.issued,f.arrived),default=None)
