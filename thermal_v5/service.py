"""One control cycle, separated from dashboard and device simulation."""
from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
import time
from uuid import uuid4

from .device import MockDevice, Request
from .inputs import fingerprint
from .safety import Inputs, State


@dataclass
class PI:
    target: float = 22.
    kp: float = .45
    ki: float = .00025
    integral: float = 0.
    price_response: float = 0.

    def propose(self, reading, forecast, interval, actual):
        target = self.target
        if forecast is not None and self.price_response:
            live = [p for t,p in zip(forecast.times,forecast.prices) if t>reading.measured]
            if live and live[0]>0:
                direction = 1 if forecast.outdoor[0]<target else -1
                target += direction*self.price_response*max(0., min(1.,max(live)/live[0]-1.))
        error = target-reading.celsius
        action = self.kp*error+self.integral
        if abs(action)<1 and abs(action-actual)<.5:
            self.integral = max(-.8,min(.8,self.integral+self.ki*interval*error))
        return float(max(-1.,min(1.,self.kp*error+self.integral)))

    def track(self, reading, actual):
        if reading is not None:
            self.integral = max(-.8,min(.8,actual-self.kp*(self.target-reading.celsius)))


@dataclass(frozen=True)
class Settings:
    interval: float = 300.
    deadline: float = .2
    telemetry_age: float = 360.
    forecast_age: float = 7200.
    mode: str = "simulation"

    def __post_init__(self):
        if self.mode not in ("simulation","shadow"):
            raise ValueError("Only simulation and shadow are supported")
        if not all(isfinite(x) and x>0 for x in
                   (self.interval,self.deadline,self.telemetry_age,self.forecast_age)):
            raise ValueError("Invalid timing")
        if self.deadline>=self.interval:
            raise ValueError("Deadline must precede the next cycle")


class Service:
    def __init__(self, settings, device, monitor, supervisor, controller, fallback, *, clock=time.perf_counter):
        if settings.mode=="simulation" and type(device) is not MockDevice:
            raise TypeError("Simulation dispatch is restricted to the mock device")
        self.settings, self.device, self.monitor = settings, device, monitor
        self.supervisor, self.controller, self.fallback = supervisor, controller, fallback
        self.clock = clock
        self.last_cycle = None
        self.closed = False

    def cycle(self, now, measurement, forecast=None, *, reference=None, permit=False, watchdog=True):
        if self.closed or not isfinite(now) or (self.last_cycle is not None and now<=self.last_cycle):
            raise ValueError("Invalid or repeated cycle")
        self.last_cycle = now
        start = self.clock()
        state = self.device.read(now)
        quality = self.monitor.check(measurement,now,applied=state.applied,reference=reference)
        forecast_issue = "missing" if forecast is None else forecast.validate(now,self.settings.forecast_age)
        forecast = forecast if forecast_issue is None else None
        communication = 0<=now-state.measured<=self.settings.telemetry_age
        proposed = fallback = None
        failed_inference = False
        if quality.usable and communication and state.available and not state.interlock and not state.manual and permit and watchdog:
            reading = quality.reading
            try:
                fallback = self.fallback.propose(reading,None,self.settings.interval,state.applied)
                proposed = self.controller.propose(reading,forecast,self.settings.interval,state.applied)
            except Exception:
                failed_inference = True
        decision = self.supervisor.decide(Inputs(quality,communication,state.available,state.interlock,
            state.manual,permit,watchdog,self.clock()-start<=self.settings.deadline,
            forecast is not None,state.applied),proposed,fallback)
        if decision.state!=State.NORMAL and quality.usable:
            self.controller.track(quality.reading,state.applied)
        ack = None
        token = None
        transmitted = None
        if self.settings.mode=="simulation":
            if decision.command is None:
                self.device.release()
            else:
                token = uuid4().hex
                transmitted = decision.command
                ack = self.device.submit(Request(token,transmitted,now,now+2*self.settings.interval),now)
                if not ack.accepted:
                    self.device.release()
                    self.supervisor.state = State.FALLBACK
                    self.supervisor.handover, self.supervisor.healthy = True, 0
        return {"ts":now,"mode":self.settings.mode,"state":self.supervisor.state.value,
                "reason":ack.reason if ack and not ack.accepted else decision.reason,
                "sensor_issues":list(quality.issues),"forecast_issue":forecast_issue,
                "proposed":proposed if type(proposed) in (int,float) and isfinite(proposed) else None,
                "approved":decision.command,"transmitted":transmitted,"command_id":token,
                "ack":asdict(ack) if ack else None,"confirmed":state.applied,
                "latency_ms":1000*(self.clock()-start),"inference_failure":failed_inference}

    def close(self):
        self.closed = True
        if self.settings.mode=="simulation":
            self.device.release()

    def _identity(self):
        controllers = [{k:v for k,v in asdict(c).items() if k!="integral"}
                       for c in (self.controller,self.fallback)]
        return fingerprint({"settings":asdict(self.settings),"limits":asdict(self.supervisor.limits),
                            "controllers":controllers})

    def save(self, path):
        path = Path(path)
        value = {"schema":1,"configuration":self._identity(),"trip":self.supervisor.latched,
                 "integrals":[self.controller.integral,self.fallback.integral]}
        temp = path.with_name(path.name+"."+uuid4().hex+".tmp")
        with temp.open("x",encoding="utf8") as stream:
            json.dump({"state":value,"sha256":fingerprint(value)},stream,allow_nan=False)
        temp.replace(path)

    def restore(self, path):
        # Device readback is authoritative. A new cycle can never replay the previous envelope.
        if self.settings.mode=="simulation":
            self.device.release()
        self.supervisor.handover, self.supervisor.healthy = True, 0
        self.supervisor.state = State.INITIALIZING
        try:
            payload = json.loads(Path(path).read_text(encoding="utf8"))
            saved = payload["state"]
            integrals = saved["integrals"]
            if (payload["sha256"]!=fingerprint(saved) or saved["schema"]!=1 or
                    saved["configuration"]!=self._identity() or type(saved["trip"]) is not bool or
                    len(integrals)!=2 or any(not isfinite(x) or abs(x)>.8 for x in integrals)):
                raise ValueError("Incompatible state")
            self.controller.integral,self.fallback.integral = integrals
            self.supervisor.latched |= saved["trip"]
            return True
        except (OSError,ValueError,KeyError,TypeError):
            self.controller.integral,self.fallback.integral = 0.,0.
            self.supervisor.latched = True
            return False
