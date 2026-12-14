"""Render V5 evidence and verify the sealed input manifest."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from thermal_v5.inputs import fingerprint

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/v5/standard_release"


def main():
    manifest=json.loads((OUT/"lock.json").read_text())
    digest=manifest.pop("sha256")
    assert fingerprint(manifest)==digest
    assert set(manifest["training"]).isdisjoint(manifest["test"])
    for name,expected in manifest["source_sha256_lf"].items():
        source=ROOT/"thermal_v5"/name
        assert hashlib.sha256(source.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==expected,name
    raw=pd.read_csv(OUT/"scenarios.csv")
    assert set(raw.seed)==set(manifest["test"]) and raw.complete.all()
    assert raw.groupby("seed").size().eq(5).all()
    assert raw.groupby("seed").controller.nunique().eq(3).all()
    assert not raw.duplicated(["seed","controller","learning_seed"]).any()
    assert (raw.observations==288*manifest["days"]).all()
    summary=raw.groupby(["family","controller"])[
        ["cost","kwh","mae","outside_minutes","degree_hours","peak_kw","hard_bound_steps","fallbacks",
         "mean_latency_ms"]].mean()
    summary.to_csv(OUT/"summary.csv")
    old=pd.read_csv(ROOT/"results/v4/residual/audit_paired.csv")
    old=old[(old.domain=="test")&(old.baseline=="zero_residual")&(old.metric=="cost")]
    previous=pd.read_csv(ROOT/"results/v4/residual/audit_summary.csv")
    extreme=previous.query("domain=='ood' and method in ['residual','recurrent']")
    assert set(extreme.method)=={"residual","recurrent"} and len(old)==1
    historical={"nominal_incremental_percent":float(old.percent.iloc[0]),
        "extreme_tariff":dict(zip(extreme.method,extreme.success,strict=True)),
        "extreme_v4_impossible_days":int(extreme.query("method=='residual'").impossible_count.iloc[0]//5),
        "extreme_v4_additional_failures":int(extreme.query("method=='residual'").uncertified_failure_count.iloc[0])}
    (OUT/"v4_reference.json").write_text(json.dumps(historical,indent=2)+"\n",encoding="utf8")
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    colors=["#247882","#4b63a8","#be7752"]
    names={"forecast_pi":"Forecast PI","learned_forecast_pi":"Learned forecast PI","pi":"PI"}
    for method,color in zip(names,colors,strict=True):
        s=summary.xs(method,level="controller")
        axes[0].plot(s.index,s.cost,marker="o",color=color,label=names[method])
        axes[1].plot(s.index,s.mae,marker="o",color=color)
    axes[0].set(title="Mean seven-day bill",ylabel="Simulated tariff units")
    axes[1].set(title="Mean tracking error",ylabel="MAE (°C)")
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"tradeoffs.png",dpi=160)
    plt.close(fig)
    print(summary.round(4).to_string())
    print(json.dumps(historical))


if __name__=="__main__":
    main()
