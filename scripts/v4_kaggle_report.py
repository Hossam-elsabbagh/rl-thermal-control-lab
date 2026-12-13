"""Render the Kaggle comparison from saved tables only. No simulator or training."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEST = Path(__file__).resolve().parents[1] / "results/v4/kaggle"
LABELS = {"ppo":"PPO", "recurrent":"GRU PPO", "dagger":"DAgger-style", "bptt":"BPTT", "td3":"TD3"}
DOMAINS = {"test":"Nominal", "randomized":"Randomized", "robustness":"Stress", "ood":"OOD"}


def chart(data):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    fig.subplots_adjust(left=.135, right=.96, top=.75, bottom=.19, wspace=.24)
    navy, blue, grey = "#162c43", "#006cc9", "#72869a"
    fig.text(.035,.916,"Lower cost often came with poorer tracking", fontsize=19,
             weight="bold", color=navy)
    fig.text(.035,.846,"Nominal tariff validation A    /    Mean across seeds and days    /    Supervision off",
             fontsize=11, color="#4f6478")
    for j,(metric, title, bounds) in enumerate([("cost","Daily cost  ·  lower is better",(27,39)),
                                              ("study","Strict tracking pass rate  ·  higher is better",(-13,114))]):
        ax = axes[j]
        ax.set(xlim=bounds, ylim=(4.65,-.65))
        ax.set_yticks(range(5), list(LABELS.values()) if j == 0 else [])
        ticks = [28,30,32,34,36,38] if j == 0 else [0,25,50,75,100]
        ax.set_xticks(ticks, [str(t)+("%" if j else "") for t in ticks])
        ax.tick_params(length=0, labelcolor=navy, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e6eaef")
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left", color=navy, pad=12)
        for y, name in enumerate(LABELS):
            a,b = [data.loc[("test",run,name),metric]*(100 if j else 1) for run in ("cpu","kaggle")]
            ax.plot([a,b],[y,y],color="#b4c4d5",lw=2.5,zorder=2)
            ax.scatter(a,y,s=71,facecolor="white",edgecolor=grey,lw=1.7,zorder=3)
            ax.scatter(b,y,s=32,color=blue,zorder=4)
            label = (f"{b:.2f}" if j == 0 else f"{b:.2f}".rstrip("0").rstrip(".")+"%")
            ax.text(b,y-.20,label,fontsize=10,weight="bold",color=blue,ha="center")
    axes[0].scatter([],[],s=55,facecolor="white",edgecolor=grey,lw=1.6,label="Short CPU run")
    axes[0].scatter([],[],s=35,color=blue,label="Longer Kaggle run")
    fig.legend(loc="lower left",bbox_to_anchor=(.022,.017),frameon=False,ncol=2,labelcolor=navy)
    fig.text(.95,.055,"Strict rule = tariff success and MAE ≤ 0.8 °C",fontsize=10,ha="right",color="#4f6478")
    fig.savefig(DEST/"tradeoff.png",dpi=155)
    plt.close(fig)


def report():
    df = pd.read_csv(DEST/"summary.csv").set_index(["domain","run","method"])
    pairs = pd.read_csv(DEST/"paired.csv")
    info = json.loads((DEST/"kaggle_run.json").read_text())
    old, new = [pd.read_csv(DEST/f"{run}_training.csv") for run in ("cpu","kaggle")]
    kind = pd.read_csv(DEST/"stress_types.csv")
    changes = pd.read_csv(DEST/"seed_deltas.csv")
    audit = json.loads((DEST/"archive.json").read_text())
    cpu = df.loc["test","cpu"]
    gpu = df.loc["test","kaggle"]
    controls = df.loc["test","reference"]
    n = new.seed.nunique()
    per = int(pairs.scenarios.iloc[0])
    lines = [
        "# Dual T4 training review", "",
        f"[Kaggle version {info['version']}]({info['source']}) completed in {info['seconds']:.1f} seconds. "
        f"The run covered {len(new)} model and seed combinations. Each used {new.steps.min():,} training "
        f"steps or window positions, up from {old.steps.min():,} on the CPU. "
        f"Smoke runs of {new.smoke_steps.min():,} positions preceded every full job. "
        "BPTT uses short differentiable windows. Its count is a compute budget, not a count of on-policy decisions.",
        "",
        f"All models were replayed on the same CPU with {per} scenarios in each validation A domain, "
        f"{n} matched training seeds per learned controller and supervision off. "
        "These are development comparisons. The nominal domain is labelled `test` in the CSVs because "
        "that is the simulator family name. Only the validation A split was used. The frozen finals and "
        "the separate goal task were left alone.",
        "", "![Training trade-offs](tradeoff.png)", "",
        "## Nominal tariff results", "",
        "The tariff rule allows up to 14.4 minutes outside 20–24 °C over a completed day without shutdown. "
        "The stricter study rule adds mean absolute error at most 0.8 °C relative to 22 °C. "
        "Cost uses simulator tariff units. Changes below compare each method with its own short run.",
        "",
        "| Model | Cost, old → new | Change | 95% CI for cost difference | Seeds cheaper | Tariff, old → new | Study, old → new | MAE °C, old → new |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    nominal = pairs.query("domain == 'test' and metric == 'cost' and baseline == 'cpu'").set_index("method")
    for m, label in LABELS.items():
        a, b, delta = cpu.loc[m], gpu.loc[m], nominal.loc[m]
        count = (changes.query("domain == 'test' and method == @m").cost < 0).sum()
        lines.append(f"| {label} | {a.cost:.2f} → {b.cost:.2f} | {delta.percent:.2f}% | "
                     f"[{delta.low:.3f}, {delta.high:.3f}] | {count}/{n} | "
                     f"{a.success:.2%} → {b.success:.2%} | {a.study:.2%} → {b.study:.2%} | "
                     f"{a.mae:.3f} → {b.mae:.3f} |")
    lines += ["", "## What changed", "",
        f"- PPO reduced both cost and average error. It passed the strict rule on "
        f"{int(round(gpu.loc['ppo','study'] * gpu.loc['ppo','episodes']))} of {int(gpu.loc['ppo','episodes'])} trials. "
        f"PID had lower error at {controls.loc['PID','mae']:.3f} °C.",
        "- GRU PPO retained perfect nominal pass rates. Its average error rose slightly and the cost reduction was small.",
        "- BPTT and expert-guided PPO (DAgger-style) made the largest cost cuts. "
        "Their tracking performance fell. The tariff objective rewards cheaper operation within the band "
        "and does not directly penalize distance from the midpoint. BPTT uses a smooth comfort penalty.",
        f"- TD3 spent {gpu.loc['td3','outside']:.2f} minutes per day outside the band, up from "
        f"{cpu.loc['td3','outside']:.2f}. Low cost alone would favor an unreliable controller.",
        "", "## Previous controls on the same nominal days", "",
        "| Control | Cost | MAE °C | Minutes outside | Tariff | Study |", "|---|---:|---:|---:|---:|---:|"]
    for name, row in controls.iterrows():
        label = "V4 guarded parameter PPO" if name == "v4_tariff" else name
        lines.append(f"| {label} | {row.cost:.2f} | {row.mae:.3f} | {row.outside:.3f} | {row.success:.2%} | {row.study:.2%} |")
    lines += ["", "## Generalization", "",
        "Tariff success on validation A. V4 uses the selected search recipe for each domain. "
        "PID and MPC retain the same nominal tariff settings across all domains. The oracle sees the true equipment.",
        "", "| Control | Nominal | Randomized | Stress | OOD |", "|---|---:|---:|---:|---:|"]
    for run, names in [("cpu", LABELS), ("kaggle", LABELS),
                       ("reference", {"PID":"PID","V4":"V4 structured policy","Nominal MPC":"Nominal MPC"})]:
        for m, label in names.items():
            cells = []
            for d in DOMAINS:
                key = {"test":"v4_tariff","robustness":"v4_stress"}.get(d,"v4_cross") if m=="V4" else m
                cells.append(f"{df.loc[(d,run,key),'success']:.2%}")
            prefix = {"cpu":"Short · ", "kaggle":"Long · ", "reference":""}[run]
            lines.append(f"| {prefix}{label} | "+" | ".join(cells)+" |")
    failures = kind.query("run == 'kaggle' and catastrophic > 0").kind.unique()
    stress = kind.query("run == 'kaggle' and method == 'recurrent' and domain == 'ood'").set_index("kind")
    ood = pairs.query("domain == 'ood' and method == 'recurrent' and metric == 'success' and baseline == 'PID'").iloc[0]
    lines += ["",
        f"GRU PPO had {ood.candidate:.2%} OOD success against {ood.reference:.2%} for PID. The paired "
        f"interval for the difference is [{100*ood.low:.2f}, {100*ood.high:.2f}] percentage points. "
        f"Success was {stress.loc['cold_start','success']:.2%} on OOD cold starts. "
        f"All shutdowns of Kaggle policies occurred under {', '.join(failures)}. "
        "Costs stop at shutdown. Avoid interpreting low costs on aborted days as savings.",
        "", "## Evidence and reproducibility", "",
        f"- Hardware, software, batch size and updates changed together. The experiment cannot isolate a GPU effect. "
        f"The update count went from {old.updates.min()} to {new.updates.min()} and lanes from "
        f"{old.lanes.min()} to {new.lanes.min()}. The nominal training distribution stayed fixed.",
        f"- All {audit['source_files_verified']} bundled source files match. Generated ambient values differed "
        f"by at most {max(v['ambient_max_abs_c'] for v in audit['split_drift'].values()):.2g} °C. "
        "Other input fields were equal. CPU replay preserved the success, study and shutdown labels of every nominal trial.",
        f"- Paired bootstrap intervals use 10,000 whole-day resamples after averaging over the seeds. "
        f"Signed-rank p-values use Holm correction across {len(pairs)} paired tests. Intervals are pointwise "
        "and conditional on these seeds. They do not quantify uncertainty across future training runs.",
        "- [Summary and ranges](summary.csv) · [Seed results](per_seed.csv) · [Paired comparisons](paired.csv) · "
        "[Stress causes](stress_types.csv) · [Training times](kaggle_training.csv) · [Native GPU results](source/gpu_per_seed.csv) · "
        "[Replay differences](kaggle_max_replay_difference.csv) · [Runtime](kaggle_run.json) · [Archive checks](archive.json)",
        "", "Run in the pinned project environment on Windows or Linux. The saved source files and inference "
        "weights are sufficient. To import the original Kaggle ZIP, append `--archive path/to/results.zip` to the first command.",
        "", "```sh", "python -m scripts.v4_kaggle_compare", "python -m scripts.v4_kaggle_report", "```", ""]
    (DEST/"comparison.md").write_text("\n".join(lines), encoding="utf8")
    chart(df)


if __name__ == "__main__":
    report()
