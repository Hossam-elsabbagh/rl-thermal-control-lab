import ast
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from environment.batch_v4 import Bank
from environment.scenarios import generate
from pure_v6.data import load, manifest_digest, verify
from pure_v6.observation import ForecastSpec, IssuedForecast, Sensor, WIDTH
from pure_v6.policy import Actor
from pure_v6.simulation import Simulation,goal_reward


def test_architecture_and_actor_zero_weights():
    source=Path("pure_v6/policy.py").read_text()
    tree=ast.parse(source)
    modules=[node.module if isinstance(node,ast.ImportFrom) else node.names[0].name
             for node in ast.walk(tree) if isinstance(node,(ast.Import,ast.ImportFrom))]
    assert set(modules)=={"torch"}
    assert not any(isinstance(node,(ast.If,ast.IfExp)) for node in ast.walk(
        next(node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name=="forward")))
    model=Actor(WIDTH)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        assert torch.equal(model(torch.randn(14,WIDTH)*100),torch.zeros(14))
    contract=json.loads(Path("config/observation_contract_v6.json").read_text())
    assert len(contract["features"])==WIDTH


def test_observation_cannot_see_future_weather_hidden_load_or_plant():
    case=generate(1289)
    altered=replace(case,load=[3333.]*len(case.load),ambient=case.ambient[:1]+[46.]*(len(case.ambient)-1),
                    plant=replace(case.plant,capacity=case.plant.capacity*1.8,
                                  cool_w=case.plant.cool_w*.55))
    x,y=(Simulation(Bank([c]),"tariff",[0],48).obs for c in (case,altered))
    np.testing.assert_array_equal(x,y)
    actor=Actor(x.shape[-1])
    assert torch.equal(actor(torch.from_numpy(x)),actor(torch.from_numpy(y)))


def test_forecast_configuration_and_frozen_signal():
    prices=[1.]*24
    measured=np.array([21.])
    service=IssuedForecast([77],ForecastSpec(24))
    existing=service.at(10,measured,prices)
    former_key=service.key(10,measured,prices)
    service.spec=ForecastSpec(24,noise=0.)
    assert former_key!=service.key(10,measured,prices)
    changed=service.at(10,measured,prices)
    assert np.any(existing!=changed)
    np.testing.assert_array_equal(service.at(10,measured,prices),changed)
    stable=Sensor(1)
    monitor=Sensor(1)
    for _ in range(7):
        assert stable.update(np.array([22.]),np.array([True]),np.array([0.]))[1][0]
        _,valid,_,age,_=monitor.update(np.array([22.]),np.array([True]),np.array([.8]))
    assert not valid[0] and age[0]>0


def test_holdout_remains_sealed():
    assert len(verify())==22
    with pytest.raises(PermissionError):
        load("test","final")
    with pytest.raises(PermissionError):
        load("test","final",seal={"split_manifest_sha256":manifest_digest()})
    assert "stuck_sensor" in {case.kind for case in load("robustness","a")}


def test_reward_penalizes_delaying_an_equivalent_win():
    def reward(time):
        return sum(.99**i*goal_reward(.05,.05,300,i==time-1,False,i==time-1) for i in range(time))
    assert all(reward(k)>reward(k+1) for k in range(1,287))


def test_out_of_band_actor_action_remains_actor_action_without_supervision():
    case=generate(222,initial=19)
    for supervise in (False,True):
        sim=Simulation(Bank([case]),"tariff",[0],0,supervise=supervise)
        sim.step(np.asarray([0.]))
        assert bool(sim.batch.override[0])==supervise
        assert (sim.batch.u[0]>0)==supervise


def test_history_frames_shift_and_recurrent_policy_has_no_bypass():
    case=generate(404)
    sim=Simulation(Bank([case]),"tariff",[0],0,history=4)
    before=sim.obs.copy().reshape(4,WIDTH)
    sim.step(np.asarray([.2]))
    np.testing.assert_array_equal(sim.obs.reshape(4,WIDTH)[:3],before[1:])
    actor=Actor(4*WIDTH,width=16,history=4)
    with torch.no_grad():
        for p in actor.parameters():
            p.zero_()
        assert actor(torch.from_numpy(sim.obs)).item()==0
