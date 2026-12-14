from dataclasses import replace
import json
import random
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request as HTTPRequest, urlopen

import numpy as np
import pytest

from thermal_v5.device import Equipment, MockDevice, Request
from thermal_v5.experiment import Fault, Scenario, run
from thermal_v5.inputs import Quality, Reading, SensorMonitor
from thermal_v5.physics import Building, Zone
from thermal_v5.safety import Inputs, SafetyLimits, State, Supervisor
from thermal_v5.service import PI, Service, Settings


def good(t=22):
    return Inputs(Quality(Reading("a",0,0,t)),True,True,False,False,True,True,True,True,0.)


def profile():
    return Equipment(5,5,5,5,15,1.)


def make(mode="simulation",clock=None):
    options={} if clock is None else {"clock":clock}
    return Service(Settings(mode=mode),MockDevice(profile()),SensorMonitor("a"),
                   Supervisor(SafetyLimits(12,20,24,34)),PI(),PI(),**options)


def test_priority_and_latched_recovery():
    s=Supervisor(SafetyLimits(12,20,24,34))
    assert s.state==State.INITIALIZING
    assert s.decide(good(),.9,.1).state==State.RECOVERY
    assert s.decide(good(),.9,.1).state==State.RECOVERY
    assert s.decide(good(),.9,.1).state==State.NORMAL
    assert s.decide(good(26),.9,.1).command==0
    assert s.decide(good(18),-.9,.1).command==0
    assert s.decide(replace(good(),deadline_ok=False),.9,.1).command==.1
    assert s.state==State.DEGRADED
    assert s.decide(replace(good(),quality=Quality(None,("stale",))),.9,.1).command is None
    assert s.state==State.FALLBACK
    assert s.decide(replace(good(),manual=True),.9,.1).state==State.MANUAL_OVERRIDE
    assert s.decide(replace(good(),manual=True,interlock=True,watchdog_ok=False),.9,.1).state==State.EMERGENCY
    assert s.decide(good(),.9,.1).command is None
    with pytest.raises(PermissionError):
        s.acknowledge(authorized=False)
    s.acknowledge(authorized=True)
    assert s.decide(good(),.9,.1).state==State.RECOVERY


def test_randomized_interlock_invariants():
    rng=random.Random(658)
    for _ in range(150):
        s=Supervisor(SafetyLimits(12,20,24,34,recovery_samples=1))
        flags=[rng.choice([True,False]) for _ in range(7)]
        inp=replace(good(rng.uniform(10,36)),communication_ok=flags[0],device_available=flags[1],
                    interlock=flags[2],manual=flags[3],permit=flags[4],watchdog_ok=flags[5],
                    deadline_ok=flags[6])
        decision=s.decide(inp,rng.uniform(-2,2),.1)
        if flags[2] or flags[3] or not all(flags[i] for i in (0,1,4,5)):
            assert decision.command is None
        elif decision.command is not None:
            assert -1<=decision.command<=1


def test_actuator_timing_and_ack_readback():
    d=MockDevice(profile())
    assert d.submit(Request("x",1,0,40),0).accepted
    assert d.read(0).applied==0
    assert d.advance(2).applied==0
    assert d.advance(6).applied==1
    assert d.submit(Request("y",-1,7,50),7).accepted
    assert d.advance(8).applied==1
    assert d.advance(11).applied==0
    assert d.advance(24).applied==0
    assert d.advance(27).applied==-1
    assert not d.submit(Request("y",-1,27,50),27).accepted
    d.interlock=True
    assert d.advance(28).applied==0
    assert not d.submit(Request("z",1,28,50),28).accepted


def test_shadow_does_not_call_any_write_method():
    class ReadOnly:
        def read(self,now):
            return MockDevice(profile(),now).read(now)
        def submit(self,*args):
            raise AssertionError("shadow transmitted")
        def release(self,*args):
            raise AssertionError("shadow transmitted")
    monitor=make("shadow")
    monitor.device=ReadOnly()
    for i in range(5):
        row=monitor.cycle(i,Reading("a",i,i,21),permit=True)
        assert row["transmitted"] is None and row["ack"] is None
    assert row["approved"] is not None
    monitor.close()
    with pytest.raises(ValueError):
        Settings(mode="physical")
    with pytest.raises(TypeError):
        Service(Settings(),ReadOnly(),SensorMonitor("a"),monitor.supervisor,PI(),PI())


def test_recovery_state_and_corruption(tmp_path):
    monitor=make()
    monitor.controller.integral=.45
    monitor.supervisor.latched=True
    path=tmp_path/"service.json"
    monitor.save(path)
    restored=make()
    assert restored.restore(path)
    assert restored.controller.integral==.45 and restored.supervisor.latched
    assert restored.cycle(0,Reading("a",0,0,23),permit=True)["state"]=="EMERGENCY"
    path.write_text("broken")
    fresh=make()
    assert not fresh.restore(path)
    assert fresh.supervisor.latched and fresh.device.request is None


def test_missed_deadline_commands_only_independent_fallback():
    times=iter((0.,.3,.31))
    monitor=make(clock=lambda:next(times))
    monitor.controller.kp=.1
    row=monitor.cycle(0.,Reading("a",0.,0.,21.),permit=True)
    assert row["state"]=="DEGRADED"
    assert row["transmitted"]!=row["proposed"]


def test_energy_conservation_and_carryover():
    zone=Zone(1e6,2e6,200,0,0,0,0,0)
    model=Building([zone,zone],[[0,500],[500,0]],[21.,23.])
    before=np.dot(model.air,model.air_c)+np.dot(model.wall,model.wall_c)
    model.step(300,40.,0.,[0,0],[0,0],[100,400])
    after=np.dot(model.air,model.air_c)+np.dot(model.wall,model.wall_c)
    assert after-before==pytest.approx(300*500)
    metrics,trace=run(Scenario(31,"typical",2,(Fault("disconnect",285,290),)),trace=True)
    assert metrics["complete"] and metrics["observations"]==576
    assert trace[288]["zones"][0]["before"]==pytest.approx(trace[287]["indoor"][0]+.02)
    assert trace[288]["cumulative_energy"]>=trace[287]["cumulative_energy"]
    assert trace[288]["zones"][0]["state"]=="FALLBACK"


def test_dashboard_navigation():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file("app_v5.py",default_timeout=30).run()
    select=app.sidebar.selectbox[0]
    for page in select.options:
        app.sidebar.selectbox[0].set_value(page).run()
        assert not app.exception, page
    app.sidebar.selectbox[0].set_value("Fault Injection Lab").run()
    next(button for button in app.button if button.label=="Run simulation").click().run()
    assert not app.exception and len(app.metric)==4


def test_monitor_http_and_shadow_journal(tmp_path):
    with socket.socket() as port:
        port.bind(("127.0.0.1",0))
        number=port.getsockname()[1]
    path=tmp_path/"shadow.jsonl"
    url=f"http://127.0.0.1:{number}"
    with subprocess.Popen([sys.executable,"-m","thermal_v5.monitor","--port",str(number),
                           "--journal",str(path),"--pace",".001","--shadow"],
                          stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL) as process:
        try:
            stop=time.monotonic()+15
            result={}
            while time.monotonic()<stop:
                try:
                    with urlopen(url+"/status",timeout=1) as reply:
                        result=json.load(reply)
                except (URLError,TimeoutError):
                    if process.poll() is not None:
                        pytest.fail("Mock monitor exited")
                if result.get("status")=="complete":
                    break
                time.sleep(.05)
            assert result.get("status")=="complete"
            assert result["mode"]=="shadow"
            assert result["last"]["zones"][0]["transmitted"] is None
            with urlopen(url+"/ready",timeout=1) as reply:
                assert json.load(reply)["ready"]
            with pytest.raises(HTTPError) as exc:
                urlopen(HTTPRequest(url+"/status",data=b"{}",method="POST"),timeout=1)
            assert exc.value.code==405
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            assert len(rows)==288 and all(z["ack"] is None for r in rows for z in r["zones"])
        finally:
            process.terminate()
            process.wait(timeout=10)
