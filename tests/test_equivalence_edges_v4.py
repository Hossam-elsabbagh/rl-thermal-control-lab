from dataclasses import replace

import numpy as np
from environment.batch_v4 import Bank, Batch
from environment.scenarios import generate
from environment.temperature_env import TemperatureEnv, FIXED_GOAL


def test_hold_and_catastrophe_partial_steps():
    c = generate(18,initial=22.)
    c = replace(c, ambient=[22.]*289,load=[0.]*289)
    bank = Bank([c,replace(c,initial=37.98),replace(c,initial=10.01)])
    b = Batch(bank,"goal")
    for i in range(3):
        b.step(np.array([0.,1.,-1.]))
    assert b.won.tolist()==[True,False,False]
    assert b.cat.tolist()==[False,True,True]
    assert b.elapsed[0]==900
    for k,case in enumerate(bank.cases):
        env = TemperatureEnv(task="goal",supervise=False,goal=FIXED_GOAL)
        env.reset(options={"scenario":case})
        while not env.done:
            env.step(np.array([[0.,1.,-1.][k]]))
        assert env.elapsed == b.elapsed[k] and env.temperature == b.t[k]
