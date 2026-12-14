"""Continuous mock experiments, deterministic disturbances, costs and metrics."""
from dataclasses import asdict, dataclass
from math import cos, isfinite, pi, sin, sqrt
from pathlib import Path
from statistics import mean
import argparse
import json
import random
import time

from .device import Equipment, MockDevice
from .inputs import Forecast, ForecastCache, Reading, SensorMonitor
from .physics import Building, Zone, equipment_output
from .safety import SafetyLimits, Supervisor
from .service import PI, Service, Settings


@dataclass(frozen=True)
class Fault:
    kind: str
    begin: int
    end: int

    def __post_init__(self):
        if self.kind not in {
            "weather_pulse","occupancy_spike","incorrect_forecast","missing_forecast",
            "stale_forecast","restart","disconnect","power_loss","reject","actuator_stuck",
            "partial_execution","manual","frozen","drift","corrupt","delay","missing",
            "packet_loss","watchdog"
        } or not 0<=self.begin<self.end:
            raise ValueError("Unknown fault or invalid injection window")

    def active(self, step):
        return self.begin<=step<self.end


@dataclass(frozen=True)
class Scenario:
    seed: int
    family: str
    days: int
    faults: tuple[Fault,...] = ()

    def __post_init__(self):
        if self.family not in ("typical","heatwave","winter","unseen") or not 1<=self.days<=366:
            raise ValueError("Unknown scenario family or duration")


@dataclass(frozen=True)
class Bill:
    currency: str = "simulation units"
    fixed_price: float | None = None
    demand_per_kw: float = 0.
    wear_per_switch: float = 0.

    def __post_init__(self):
        rates = [self.demand_per_kw,self.wear_per_switch]
        if self.fixed_price is not None:
            rates.append(self.fixed_price)
        if not all(isfinite(v) and v>=0 for v in rates) or self.currency!="simulation units":
            raise ValueError("This simulator only publishes simulated tariff units")


def price(hour):
    return 3. if 16<=hour%24<21 else 1.


def make_forecast(seed, issued, outdoor, occupancy, price_series, *, error_sd=.6,
                  model="persistence-v1", provider="synthetic-v1"):
    """Persistence from currently observed weather and an issued occupancy schedule."""
    rng = random.Random(f"{seed}/{issued}/{model}/{provider}")
    n = len(price_series)
    return Forecast("synthetic",provider,model,issued,issued,
           tuple(issued+300*(i+1) for i in range(n)),
           tuple(outdoor+rng.gauss(0,error_sd) for _ in price_series),
           tuple(float(x) for x in occupancy),tuple(price_series))


def run(scenario, controller="forecast_pi", *, mode="simulation", bill=Bill(), trace=False,
        response=None, progress=None, stop=None, pace=None):
    dt = 300
    steps = scenario.days*288
    rng = random.Random(scenario.seed)
    n = 2
    variation = rng.uniform(.7,1.3) if scenario.family!="unseen" else rng.uniform(1.4,1.8)
    building = Building([Zone(1.8e6*variation,7e6,170,130,35,25,1.6,85,.02),
                         Zone(1.3e6*variation,5e6,140,110,39,30,1.1,85,-.03)],
                        [[0,55],[55,0]],[22.,22.])
    capacity = 3.0 if scenario.family in ("heatwave","unseen") else 5.
    equipment = Equipment(5.5,capacity,600,300,900,.002,startup_delay=120,shutdown_delay=60)
    devices = [MockDevice(equipment) for _ in range(n)]
    for d in devices:
        d.advance(0.)
    allowed = {"pi":0.,"forecast_pi":.25,"forecast_free":0.}
    coefficient = allowed[controller] if response is None else response
    cache = ForecastCache(ttl=1800)
    def new_service(i):
        return Service(Settings(mode=mode),devices[i],SensorMonitor(f"zone-{i}"),
                       Supervisor(SafetyLimits(12,20,24,34)),PI(price_response=coefficient),PI())
    services = [new_service(i) for i in range(n)]
    faults = [asdict(f) for f in scenario.faults]
    start = time.perf_counter()
    error, discomfort, violations, records, switches = [],[],[],[],0
    failures, blocked, interventions, fallback, runtime = 0,0,0,0,0
    run_length = longest = 0
    energy = cost = peak = 0.
    baseline = 17+rng.uniform(-2,2)
    baseline += {"typical":0,"heatwave":17,"winter":-13,"unseen":12}[scenario.family]
    latency = []
    frozen = None
    last_forecast = None
    detected_at = {}
    recovered_at = {}
    incident_response = {}
    recovery_start = None
    recovery_intervals = []
    for step in range(steps):
        if stop is not None and stop.is_set():
            break
        now = step*dt
        hour = now/3600
        weather = baseline+7*sin(2*pi*(hour-7)/24)+2*cos(2*pi*hour/168)
        occupied = int(8<=hour%24<18 and int(hour//24)%7<5)
        actions_before = [d.applied for d in devices]
        active = {f.kind for f in scenario.faults if f.active(step)}
        if "weather_pulse" in active:
            weather += 13.
        if "occupancy_spike" in active:
            occupied += 8
        tariffs = [price(hour+(i+1)/12) for i in range(24)]
        expected_occupancy = [int(8<=(hour+(i+1)/12)%24<18) for i in range(24)]
        issued = cache.get({"model":"persistence-v1","provider":"synthetic-v1","noise":.6,"seed":scenario.seed,
                             "family":scenario.family,"step_seconds":dt,"horizon":24},
                           [weather,expected_occupancy,tariffs],now,now,
                           lambda:make_forecast(scenario.seed,now,weather,expected_occupancy,tariffs))
        if "incorrect_forecast" in active:
            issued = make_forecast(scenario.seed,now,weather+18,expected_occupancy,tariffs)
        if "missing_forecast" in active or controller=="forecast_free":
            issued = None
        elif "stale_forecast" in active:
            issued = last_forecast
        else:
            last_forecast = issued
        thermal, telemetry, electrical = [], [], []
        if "frozen" not in active or frozen is None:
            frozen = float(building.measured()[0])
        for i,d in enumerate(devices):
            injected = active if i==0 else set()
            d.available = not bool(injected & {"disconnect","power_loss"})
            d.reject = "reject" in injected
            d.stuck = "actuator_stuck" in injected
            d.partial = .35 if "partial_execution" in injected else 1.
            d.interlock = "power_loss" in injected
            d.manual = "manual" in injected
            if i==0 and any(f.kind=="restart" and f.begin==step for f in scenario.faults):
                services[i].close()
                services[i] = new_service(i)
                services[i].supervisor.latched = True
            actual_c = float(building.measured()[i])
            sample = frozen if "frozen" in injected else actual_c+rng.gauss(0,.015)
            if "drift" in injected:
                sample += min(4.,.12*(step-min(f.begin for f in scenario.faults if f.kind=="drift")))
            if "corrupt" in injected:
                sample = float("nan")
            reading = Reading(f"zone-{i}",now-900 if "delay" in injected else now,now,sample)
            if "missing" in injected or "packet_loss" in injected:
                reading = None
            reference = Reading(f"reference-{i}",now,now,actual_c) if scenario.faults else None
            event = services[i].cycle(now,reading,issued,reference=reference,permit=True,
                                      watchdog="watchdog" not in injected)
            local = .5 if actual_c<21 else -.5 if actual_c>23 else 0.
            state = d.advance(now+dt,local=local)
            delivered, power = equipment_output(d,weather)
            if d.interlock:
                delivered,power = 0.,0.
            thermal.append(delivered)
            electrical.append(power)
            if i==0:
                for fault in injected:
                    sensor_events = {"frozen":{"suspected_frozen","reference_disagreement"},
                                     "drift":{"suspected_drift","reference_disagreement"},
                                     "delay":{"stale","delayed"},"corrupt":{"nonfinite"},
                                     "missing":{"missing"},"packet_loss":{"missing"}}
                    observed = (bool(sensor_events.get(fault,set()).intersection(event["sensor_issues"]))
                               or (fault in {"disconnect","watchdog"} and event["reason"]=="local_takeover")
                               or (fault in {"restart","power_loss"} and event["state"]=="EMERGENCY")
                               or (fault in {"reject"} and event["reason"]=="device_rejected")
                               or (fault in {"stale_forecast","missing_forecast"} and
                                   event["forecast_issue"]==fault.split("_")[0])
                               or (fault=="manual" and event["state"]=="MANUAL_OVERRIDE"))
                    if observed:
                        detected_at.setdefault(fault,step)
                        incident_response.setdefault(fault,event["reason"])
                for fault in scenario.faults:
                    if fault.kind in detected_at and step>=fault.end and event["state"]=="NORMAL":
                        recovered_at.setdefault(fault.kind,step)
            fallback += event["state"] in ("FALLBACK","DEGRADED","EMERGENCY")
            interventions += event["reason"] not in ("approved","health_confirmation")
            blocked += event["ack"] is not None and not event["ack"]["accepted"]
            runtime += state.applied!=0.
            latency.append(event["latency_ms"])
            event.update({"zone":i,"applied":state.applied,"before":actual_c,
                          "acknowledged":bool(event["ack"] and event["ack"]["accepted"])})
            telemetry.append(event)
        solar = 420*max(0.,sin(pi*(hour%24-6)/12))
        actual = building.step(dt,weather,solar,[occupied,occupied/2],[160,100],thermal)
        failures += bool(min(actual)<=12 or max(actual)>=34)
        switches += sum((a>0)-(a<0)!=(d.applied>0)-(d.applied<0) for a,d in zip(actions_before,devices))
        outside = [max(20-t,0.,t-24) for t in actual]
        violation = bool(max(outside)>0)
        violations.append(violation)
        run_length = run_length+1 if violation else 0
        longest = max(longest,run_length)
        if violation and recovery_start is None:
            recovery_start = step
        if not violation and recovery_start is not None:
            recovery_intervals.append((step-recovery_start)*dt/60)
            recovery_start = None
        error.extend(float(t-22) for t in actual)
        discomfort.extend(outside)
        power = sum(electrical)
        kwh = power*dt/3600
        energy += kwh
        cost += kwh*(bill.fixed_price if bill.fixed_price is not None else price(hour))
        peak = max(peak,power)
        if trace or progress:
            row = dict(step=step,hour=hour,outdoor=weather,indoor=list(actual),occupancy=occupied,
                       kwh=kwh,cumulative_energy=energy,cumulative_cost=cost,power_kw=power,
                       price=price(hour),zones=telemetry,faults=sorted(active))
            if trace:
                records.append(row)
            if progress:
                progress(row)
        if pace and stop is not None:
            stop.wait(pace)
    for service in services:
        service.close()
    capacity = peak*bill.demand_per_kw
    wear = switches*bill.wear_per_switch
    elapsed = len(violations)
    fault_log = [f|dict(detection_min=(detected_at[f["kind"]]-f["begin"])*5 if f["kind"] in detected_at else None,
                         recovery_min=(recovered_at[f["kind"]]-f["end"])*5 if f["kind"] in recovered_at else None,
                         response=incident_response.get(f["kind"]),detected=f["kind"] in detected_at)
                 for f in faults]
    metrics = dict(seed=scenario.seed,family=scenario.family,controller=controller,mode=mode,
        days=scenario.days,complete=elapsed==steps,observations=elapsed,
        mae=mean(map(abs,error)) if error else None,rmse=sqrt(mean(e*e for e in error)) if error else None,
        max_error=max(map(abs,error),default=None),comfort_fraction=1-mean(violations) if elapsed else None,
        outside_minutes=sum(violations)*5,longest_outside=longest*5,degree_hours=float(sum(discomfort)/12),
        tracking_fraction=mean(abs(e)<=.8 for e in error) if error else None,
        mean_recovery_minutes=mean(recovery_intervals) if recovery_intervals else None,
        unrecovered_violation=recovery_start is not None,kwh=energy,energy_cost=cost,
        cost=cost+capacity+wear,currency=bill.currency,peak_kw=peak,demand_cost=capacity,wear_cost=wear,
        switches=switches,hard_bound_steps=failures,runtime_minutes=runtime*5,rejected=blocked,
        safety_interventions=interventions,fallbacks=fallback,mean_latency_ms=mean(latency) if latency else None,
        elapsed_seconds=time.perf_counter()-start,faults=fault_log)
    return metrics,records


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--days",type=int,default=1)
    parser.add_argument("--seed",type=int,default=41001)
    parser.add_argument("--family",choices=["typical","heatwave","winter","unseen"],default="typical")
    parser.add_argument("--controller",choices=["pi","forecast_pi","forecast_free"],default="forecast_pi")
    parser.add_argument("--shadow",action="store_true")
    parser.add_argument("--fault",action="append",default=[],help="NAME:START_STEP:END_STEP")
    parser.add_argument("--output",type=Path)
    opts=parser.parse_args()
    faults = [spec.split(":") for spec in opts.fault]
    scenario = Scenario(opts.seed,opts.family,opts.days,tuple(Fault(k,int(a),int(b)) for k,a,b in faults))
    result,_ = run(scenario,opts.controller,mode="shadow" if opts.shadow else "simulation")
    output = json.dumps(result,indent=2,allow_nan=False)
    if opts.output:
        opts.output.parent.mkdir(parents=True,exist_ok=True)
        with opts.output.open("x",encoding="utf8") as file:
            file.write(output+"\n")
    print(output)


if __name__=="__main__":
    main()
