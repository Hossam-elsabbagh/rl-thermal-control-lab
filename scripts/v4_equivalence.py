"""Compare independent randomized trajectories with the scalar Gym implementation."""
from time import perf_counter

import numpy as np
from environment.batch_v4 import Bank, Batch
from environment.temperature_env import TemperatureEnv, FIXED_GOAL
from environment.scenarios import generate, STRESSES
from environment.scenarios_v2 import scenario_v2
from scripts.v4_data import OUT, write


def check(task, n=1000, length=24):
    rng = np.random.default_rng(418)
    base = [scenario_v2(10000+i,STRESSES[i%10],True) for i in range(50)]
    base.append(generate(10001,initial=22.,extra_load=-100.,weather="Mild"))
    bank = Bank(base)
    ids = rng.integers(len(base),size=n)
    actions = rng.uniform(-1,1,(length,n))
    actions[:,::5] = rng.choice([-1.,1.],size=len(ids[::5]))
    actions[:,1::5] *= .03
    result = np.full((length,n,7),np.nan)
    times,steps = [],0
    for fast in (False,True):
        start = perf_counter()
        if not fast:
            env = TemperatureEnv(task=task,goal=FIXED_GOAL,supervise=False)
            for k, idx in enumerate(ids):
                env.reset(options={"scenario":base[idx]})
                for i, act in enumerate(actions[:,k]):
                    _,r,stop,trunc,info = env.step(np.array([act]))
                    steps += 1
                    result[i,k] = env.temperature,r,stop,trunc,env.elapsed,info["outside_s"],env.goal_seconds
                    if stop or trunc:
                        break
        else:
            sim = Batch(bank,task,ids)
            actual = np.full_like(result,np.nan)
            for i,act in enumerate(actions):
                live = ~sim.done
                r = sim.step(act)
                terminal = sim.cat|sim.won
                actual[i,live] = np.array([sim.t,r,terminal,sim.done&~terminal,sim.elapsed,
                                            sim.outside,sim.held]).T[live]
        times.append(perf_counter()-start)
    np.testing.assert_allclose(actual,result,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(actual[:,:,1:4],result[:,:,1:4])
    return dict(task=task,sequences=n,executed_steps=steps,seconds=times,scalar_sps=steps/times[0],
                batch_sps=steps/times[1],speedup=times[0]/times[1],
                max_abs=np.nanmax(abs(actual-result),axis=(0,1)).tolist(),
                wins=int(np.sum(result[:,:,6]==900)),terminals=int(np.nansum(result[:,:,2])))


if __name__=="__main__":
    rows=[check(t,length=64) for t in ("goal","study","tariff")]
    write(OUT/"equivalence.json",rows)
    print(rows)
