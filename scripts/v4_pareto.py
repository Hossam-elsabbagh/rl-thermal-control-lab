"""Validation A stress operating points, with all candidate seeds retained."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scripts.v4_train import OUT, evaluate, pool


def main():
    settings = json.loads((OUT/"stress_baselines.json").read_text())
    frames = [evaluate(pool("a","robustness"),"tariff",label,[config["weights"]],[0],gains=config["gains"])
              for label,config in settings.items()]
    frames += [pd.read_csv(f) for f in sorted(OUT.glob("stress_*_a.csv.gz"))]
    frame = pd.concat(frames)
    columns = ["cost","outside","mae","success","study","catastrophic"]
    frame.groupby(["controller","kind"])[columns].mean().to_csv(OUT/"stress_breakdown.csv")
    frame.groupby(["controller","seed"])[columns].mean().to_csv(OUT/"stress_pareto.csv")
    fig,ax=plt.subplots(figsize=(10,5))
    for i,(name,row) in enumerate(frame.groupby("controller")[columns].mean().iterrows()):
        ax.scatter(row.cost,row.outside,s=56,label=name)
        ax.annotate(str(i+1),(row.cost,row.outside),xytext=(3,4),textcoords="offset points")
    ax.legend(loc="upper left",bbox_to_anchor=(1,1))
    ax.set(xlabel="Mean tariff cost",ylabel="Minutes outside",title="Validation A · stress scenarios")
    fig.tight_layout()
    fig.savefig(OUT/"stress_pareto.png")


if __name__=="__main__":
    main()
