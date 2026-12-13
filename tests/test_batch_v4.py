import numpy as np
import pytest

from environment.batch_v4 import Bank, Batch
from environment.scenarios import generate
from scripts.v4_equivalence import check


@pytest.mark.parametrize("task",["goal","study","tariff"])
def test_batched_simulator(task):
    assert check(task)["sequences"] >= 1000


def test_horizon_and_supervision():
    bank = Bank([generate(41,initial=18.),generate(42,initial=22.)])
    b = Batch(bank,"tariff",supervise=True)
    b.step(np.zeros(2))
    assert b.u[0] > 0 and not b.override[1]
    for i in range(287):
        b.step(np.clip((22.-b.measured)*.6,-1.,1.))
    assert b.done.all() and not b.cat.any()
    assert np.all(b.elapsed == 86400)
