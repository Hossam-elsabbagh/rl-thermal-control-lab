import numpy as np
import pytest
import torch

from controllers.residual_v4 import ResidualPID
from environment.scenarios import generate
from scripts.v4_residual import (CFG, Batch, Bank, bank, curriculum, fit, reward,
                                 rollout, update_dual)
from scripts.v4_residual_bundle import SOURCES, LAUNCH


def test_tracking_exposure_and_dual():
    def r(e=0.,v=0.,m=0.,d=0.,cost=0.):
        return reward(cost,e,v,m,d,[0.,0.])
    assert r() > r(e=.3) > r(e=1.) > r(e=2.)
    assert r() > r(m=.1) and r() > r(cost=.1) and r() > r(v=.5) > r(d=1.)
    low = update_dual(np.zeros(2),[0.],[0.])
    high = update_dual(low,[.9],[.02])
    assert (high > low).all() and (low == 0).all()
    assert (update_dual(high,[.1],[0.]) < high).all()
    assert (update_dual(high,[1e4],[1e4]) == CFG["dual_max"]).all()


def test_curriculum_and_scope():
    assert np.allclose(curriculum(0.), [1,0,0,0])
    assert np.allclose(curriculum(1.), [.25]*4)
    assert 0 < curriculum(.3)[2] < .25
    assert not set(CFG["confirm"]).intersection(CFG["search"])
    assert len({u*w for u,w in CFG["recipes"].values()}) == 1
    assert all(u>34 for u,_ in CFG["recipes"].values())
    with pytest.raises(ValueError):
        bank("audit")
    assert all(not p.startswith(("data/","models/","results/")) for p in SOURCES)
    compile(LAUNCH, "kaggle", "exec")


def test_boundaries_no_privileged_fields_and_sensor_dropout():
    data = Bank([generate(11,"cold_start"),generate(12,"sensor_dropout")])
    sim = Batch(data,"tariff")
    ctl = ResidualPID(sim)
    ctl.observe(sim)
    assert ctl.act(sim,np.zeros(2))[0] == 1
    a = ctl.features(sim)
    sim.capacity *= 2
    sim.heat_w *= .5
    assert np.array_equal(a,ctl.features(sim))
    for i in range(288):
        if i:
            ctl.observe(sim)
        assert np.isfinite(ctl.features(sim)).all()
        u = ctl.act(sim,np.array([3.,-3.]))
        assert np.max(abs(u)) <= 1
        if i == 133:
            assert not sim.valid[1] and ctl.missed[1] > 0
        sim.step(u)
    trace = []
    _,result = rollout(None,data,ids=[1],trace=trace)
    assert np.isclose(result["cost"][0],sum(row[4] for row in trace))
    assert result["steps"][0] == len(trace)


def test_matching_resume(tmp_path):
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        _, smoke = fit("smoke",11,"cpu",1,16,False,tmp_path)
        assert smoke.steps.sum()>=4000
        a, history = fit("first",11,"cpu",2,4,False,tmp_path)
        fit("second",11,"cpu",2,4,False,tmp_path,stop_at=1)
        b, resumed = fit("second",11,"cpu",2,4,True,tmp_path)
        assert history.drop(columns="seconds").equals(resumed.drop(columns="seconds"))
        assert all(torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters()))
        with pytest.raises(ValueError):
            fit("second",11,"cpu",3,4,True,tmp_path)
    finally:
        torch.set_num_threads(previous)
