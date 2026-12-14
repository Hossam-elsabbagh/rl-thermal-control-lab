"""Measure the GRU's role on validation B without opening audit trajectories."""
import numpy as np
import pandas as pd
import torch

from controllers.residual_v4 import ResidualPID
from scripts.v4_residual import Batch, CFG, OUT, PERIOD, bank
from scripts.v4_residual_audit import RAW, load, verify


@torch.no_grad()
def commands(model, data):
    env = Batch(data,"tariff")
    pid = ResidualPID(env)
    memory = None
    applied, offsets, raw, live = [], [], [], []
    for tick in range(288):
        pid.observe(env)
        if tick%PERIOD==0:
            z = np.zeros_like(env.u)
            if model is not None:
                x = torch.as_tensor(pid.features(env),dtype=torch.float32)
                mean,_,memory = model(x[None],memory)
                z = mean[0].numpy()
        live.append(~env.done)
        env.step(pid.act(env,z))
        applied.append(env.u.copy())
        offsets.append(pid.offset.copy())
        raw.append(.38*np.tanh(z))
    return tuple(map(np.asarray,(applied,offsets,raw,live)))


def main():
    torch.set_num_threads(1)
    selected = verify()
    data = bank("b")
    u0,o0,_,alive = commands(None,data)
    rows = []
    for seed in CFG["confirm"]:
        run = f"confirm_{selected}_{seed}"
        u,offset,raw,active = commands(load(run),data)
        curve = pd.read_csv(RAW/(run+"_curve.csv"))
        for domain,ids in zip(CFG["domains"],np.array_split(np.arange(len(data.cases)),4),strict=True):
            common = (active&alive)[:,ids]
            def select(value):
                return np.abs(value[:,ids][common])
            change = select(u-u0)
            rows.append(dict(domain=domain,seed=seed,common_steps=len(change),
                mean_requested_c=select(raw).mean(),mean_offset_difference_c=select(offset-o0).mean(),
                mean_action_difference=change.mean(),fraction_changed_over_one_percent=(change>.01).mean(),
                p95_action_difference=np.percentile(change,95),
                end_lambda_error=curve.lambda_error.iloc[-1],end_lambda_outside=curve.lambda_outside.iloc[-1]))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"validation_effect.csv",index=False)
    print(result.groupby("domain").mean().round(5).to_string())


if __name__=="__main__":
    main()
