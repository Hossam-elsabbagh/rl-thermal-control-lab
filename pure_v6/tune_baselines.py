"""Give conventional controls a predefined search on validation A only."""
import json

import pandas as pd
import torch

from pure_v6.campaign import domains
from pure_v6.data import ROOT,RESULTS,load,write
from pure_v6.evaluation import evaluate
from pure_v6.selection import score_interval


def main():
    torch.set_num_threads(1)
    chosen=RESULTS/"baseline_selection.json"
    if chosen.exists():
        raise FileExistsError("Baseline selection already recorded")
    decisions={}
    rows=[]
    for task in ("goal","tariff"):
        families={f:load(f,"a") for f in domains(task,"a")}
        archive=json.loads((ROOT/"results/v4"/f"{task}_baselines.json").read_text())
        for method in ["PID"] if task=="goal" else ["PID","Nominal MPC","Oracle MPC"]:
            base=archive[method]
            options=[base]
            if method=="PID":
                options.extend(base|{"gains":g} for g in ([.35,.50],[.55,.70],[.45,.90]))
            else:
                for margin,charge in ((.3,.65),(.55,.65),(.55,1.15)):
                    weights=base["weights"].copy()
                    weights[0],weights[3]=margin,charge
                    options.append(base|{"weights":weights})
            ranked=[]
            for i,option in enumerate(options):
                df=pd.concat([evaluate(cases,task,method,f,reference_config=option)[0]
                              for f,cases in families.items()])
                item=dict(task=task,method=method,option=i,**score_interval(df,task))
                ranked.append(item)
                rows.append(item)
            winner=max(ranked,key=lambda row:row["lcb"])
            decisions[f"{task}/{method}"]=options[winner["option"]]
    write(chosen,{"split":"A","selected":decisions,"rankings":rows})
    pd.DataFrame(rows).to_csv(RESULTS/"baseline_selection.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=="__main__":
    main()
