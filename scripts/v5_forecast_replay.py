"""Replay V4 development days to quantify the stale forecast cache regression."""
from dataclasses import asdict, replace
from pathlib import Path
import json

import pandas as pd

from environment.batch_v4 import Bank
from scripts.v4_train import evaluate, pool
from thermal_v5.inputs import ForecastCache


def replay():
    # No audit holdouts or historical output files are opened.
    bank=pool("a","test")
    exact=replace(bank.tariff,ambient_noise_c=0.,load_noise_w=0.)
    label="Feed-forward PID"
    cfg=json.loads(Path("results/v4/tariff_baselines.json").read_text())[label]
    def control(data,tariff):
        return evaluate(data,"tariff",label,[cfg["weights"]],[0],tariff=tariff,gains=cfg["gains"])

    control(bank,bank.tariff)
    stale=control(bank,exact)
    cold=control(Bank(bank.cases),exact)
    cache=ForecastCache(ttl=300)
    data=cache.get({"tariff":asdict(exact),"provider":"legacy-archived","horizon":24},
                   [case.seed for case in bank.cases],0,0,lambda:Bank(bank.cases))
    corrected=control(data,exact)
    cols=["cost","kwh","mae","outside","success","study"]
    pd.testing.assert_frame_equal(corrected[cols],cold[cols],check_exact=True)
    assert (corrected.cost!=stale.cost).any()
    out=pd.concat([r.assign(replay=m) for m,r in (("stale",stale),("fresh",corrected))])
    path=Path("results/v5/forecast_replay.csv")
    with path.open("x",encoding="utf8",newline="") as stream:
        out[["scenario","replay",*cols]].to_csv(stream,index=False)
    print(out.groupby("replay")[cols].mean())


if __name__=="__main__":
    replay()
