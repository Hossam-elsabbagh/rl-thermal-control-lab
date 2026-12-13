"""Repeat the historical parameter perturbations as development data only."""
import json
import pandas as pd
from scripts.accuracy import parameter_cases
from scripts.v4_train import OUT, MODELS, Bank, evaluate


def replay(label):
    m=json.loads((MODELS/(label+".json")).read_text())
    cases,inputs=parameter_cases(64)
    bank=Bank(cases)
    df=evaluate(bank,"tariff",m["name"],m["theta"],m["seeds"],horizon=m["horizon"])
    assert len(df)==320
    df.to_csv(OUT/(label+"_sensitivity.csv.gz"),index=False)
    report=df.groupby("seed")[["tariff","study","catastrophic"]].sum()
    report.to_csv(OUT/(label+"_sensitivity.csv"))
    print(label,report.sum().to_dict())


if __name__=="__main__":
    import sys
    for label in sys.argv[1:]:
        replay(label)
