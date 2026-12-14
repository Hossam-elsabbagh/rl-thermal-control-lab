from dataclasses import replace

import pytest

from controllers.feedback_v4 import forecasts
from controllers.residual_v4 import ResidualPID
from environment.batch_v4 import Bank, Batch
from environment.scenarios import generate
from thermal_v5.experiment import make_forecast
from thermal_v5.inputs import ForecastCache, Reading, SensorMonitor, select_forecast


def test_archived_sensor_regression_and_new_detection():
    old = Batch(Bank([generate(11,initial=22)]),"tariff")
    controller = ResidualPID(old)
    monitor = SensorMonitor("a")
    for i in range(6):
        old.measured[:],old.valid[:] = 22,True
        controller.observe(old)
        old.step(controller.act(old,0.))
        now = 300*i
        status = monitor.check(Reading("a",now,now,22),now,applied=.7)
    assert controller.missed.tolist()==[0.]
    assert status.issues==("suspected_frozen",)
    stable = SensorMonitor("a")
    for i in range(10):
        assert stable.check(Reading("a",i,i,22),i).usable


@pytest.mark.parametrize("reading,now,issue",[
    (None,30,"missing"),
    (Reading("b",0,0,22),30,"wrong_sensor"),
    (Reading("a",0,0,float("nan")),30,"nonfinite"),
    (Reading("a",0,0,float("inf")),30,"nonfinite"),
    (Reading("a",0,0,22,False),30,"invalid_flag"),
    (Reading("a",0,31,22),30,"clock_order"),
    (Reading("a",0,0,22),361,"stale"),
    (Reading("a",0,125,22),125,"delayed"),
    (Reading("a",0,0,100),30,"out_of_range"),
])
def test_quality_rejection(reading,now,issue):
    quality=SensorMonitor("a").check(reading,now)
    assert issue in quality.issues and not quality.usable


def test_jumps_drift_order_and_recovery():
    m=SensorMonitor("a")
    assert m.check(Reading("a",10,10,22),10).usable
    assert m.check(Reading("a",10,10,22),10).issues==("duplicate",)
    assert m.check(Reading("a",9,10,22),10).issues==("out_of_order",)
    assert "jump" in m.check(Reading("a",11,11,24),11).issues
    m=SensorMonitor("a")
    for i in range(5):
        now=300*i
        last=m.check(Reading("a",now,now,22+.25*i),now,reference=Reading("r",now,now,22))
    assert "suspected_drift" in last.issues
    for now in range(1500,3000,300):
        recovered=m.check(Reading("a",now,now,22),now,reference=Reading("r",now,now,22))
    assert recovered.usable


def test_archived_forecast_cache_regression_and_v5_invalidation():
    data=Bank([generate(11)])
    env=Batch(data,"tariff")
    forecasts(env,24)
    before=data.future_load.copy()
    env.tariff=replace(env.tariff,load_noise_w=0.)
    forecasts(env,24)
    fresh=Batch(Bank([generate(11)]),"tariff",tariff=env.tariff)
    forecasts(fresh,24)
    assert (before==data.future_load).all()
    assert (before!=fresh.bank.future_load).any()
    cache=ForecastCache(ttl=3,maximum=2)
    def obtain(config, now=0):
        return cache.get(config,[22.,(0.,),(1.,)],0,now,
                         lambda:make_forecast(42,0,22.,(0.,),(1.,),error_sd=config["noise"]))
    base={"noise":.6,"provider":"p","model":"v","horizon":1,"seed":42}
    no_noise=base|{"noise":0.}
    old,clear=obtain(base),obtain(no_noise)
    assert obtain(base) is old and clear.outdoor==(22.,) and old.outdoor!=clear.outdoor
    assert obtain(base,4)==old and obtain(base,4) is not old
    cache.invalidate()
    assert not cache.entries
    with pytest.raises(ValueError):
        cache.get({},[],5,4,lambda:old)


def test_as_issued_selection_and_oracle_rules():
    prior=make_forecast(3,0,20.,[0.]*3,[1.]*3)
    future=make_forecast(3,300,20.,[0.]*3,[1.]*3)
    assert select_forecast([prior,future],100,200) is prior
    assert select_forecast([prior,replace(future,arrived=400)],350,100) is None
    assert replace(prior,oracle=True).validate(0,500)=="oracle"
    assert replace(prior,oracle=True).validate(0,500,research_oracle=True) is None
    assert replace(prior,outdoor=(float("inf"),1,1)).validate(0,500)=="invalid"
    assert replace(prior,prices=()).validate(0,500)=="shape"
