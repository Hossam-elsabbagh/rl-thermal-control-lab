import numpy as np

from controllers.feedback_v4 import Feedback
from environment.batch_v4 import Bank, Batch
from environment.scenarios_v2 import scenario_v2
from scripts.v4_train import initial


def test_online_estimates_are_causal_and_bounded():
    b = Batch(Bank([scenario_v2(126,"sensor_dropout"),scenario_v2(127,"sensor_noise")]),"tariff")
    w = np.tile(initial("rls")[0],(2,1))
    ctl = Feedback(b,"rls",w)
    for _ in range(180):
        action = ctl.act(b)
        assert np.all(abs(action)<=1.)
        assert np.all((ctl.identifier.response>=.24)&(ctl.identifier.response<=3.5))
        b.step(action)
    assert np.isfinite(ctl.identifier.estimate).all()
