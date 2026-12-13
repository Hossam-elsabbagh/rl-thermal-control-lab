import numpy as np
from controllers.feedback_v4 import forecasts,Feedback
from environment.batch_v4 import Bank,Batch
from environment.scenarios import generate
from scripts.v4_train import initial,rollout


def test_shared_forecast_prefix_and_bounds():
    bank = Bank([generate(10102),generate(10103)])
    b = Batch(bank,"tariff")
    ref = forecasts(b,48)
    for horizon in (6,12,24):
        for a,c in zip(ref[:2], forecasts(b,horizon)[:2]):
            np.testing.assert_equal(a,c)
    w,_=initial("ppo")
    for name in ("direct","ppo","residual_mpc","Nominal MPC","Oracle MPC"):
        result = rollout(bank,"tariff",name,w)
        assert np.isfinite(result["cost"]).all()
        assert (result["cost"]>=0).all()


def test_no_parameter_leak_to_nominal_actor():
    b = Batch(Bank([generate(10102)]),"tariff")
    w = np.array([initial("ppo")[0]])
    expected = Feedback(b,"ppo",w).act(b)
    b.capacity *= 2
    b.conductance *= .5
    b.heat_w *= .5
    np.testing.assert_equal(Feedback(b,"ppo",w).act(b),expected)
