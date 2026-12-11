import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from environment.scenarios import ROOT

COLORS = {"Thermostat": "#b96424", "PID": "#177657", "PPO": "#2461be",
          "full_reward": "#2461be", "no_energy": "#a95184", "no_variation": "#897421"}
LABELS = {"kwh": "Electricity [kWh]", "mae": "MAE [°C]", "rmse": "RMSE [°C]",
          "pct_safe": "Time in band [%]", "minutes_outside": "Outside band [min]",
          "variation": "Total command variation", "mode_changes": "Mode changes",
          "fallback": "Fallback interventions"}


def finish(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(fig)


def plot_training(mode):
    directories = sorted(path for path in (ROOT / "models" / mode).glob("*/*/validation.jsonl")
                         if path.parent.parent.name in COLORS)
    if not directories:
        return
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
    seeds = sorted({path.parent.name[5:] for path in directories}, key=int)
    markers = (".", "s", "^", "D", "v")
    for path in directories:
        d = pd.read_json(path, lines=True)
        seed = path.parent.name[5:]
        label = f"{path.parent.parent.name} / {seed}"
        color = COLORS[path.parent.parent.name]
        marker = markers[seeds.index(seed) % len(markers)]
        axes[0, 0].plot(d.steps, d["return"], marker=marker, markersize=3, color=color, alpha=.65, label=label)
        for ax, metric in zip(axes.flat[1:5], ("kwh", "mae", "minutes_outside", "fallback")):
            ax.plot(d.steps, d[metric], marker=marker, markersize=3, color=color, alpha=.65)
            ax.set_title("Validation " + LABELS[metric])
        episode_log = path.parent / "episodes.jsonl"
        if episode_log.is_file():
            episodes = pd.read_json(episode_log, lines=True)
            axes[2, 1].plot(episodes.steps, episodes.r.rolling(20, min_periods=1).mean(),
                            alpha=.55, color=color)
        else:
            for monitor_path in sorted(path.parent.glob("episodes_*.monitor.csv")):
                episodes = pd.read_csv(monitor_path, skiprows=1)
                offset = int(monitor_path.name.split("_")[1].split(".")[0])
                axes[2, 1].plot(offset + episodes.l.cumsum(), episodes.r.rolling(20, min_periods=1).mean(),
                                alpha=.55, color=color)
    axes[0, 0].set_title("Mean validation episode reward")
    axes[2, 0].set_title("Validation fallback interventions · supervision off")
    axes[2, 0].set_ylim(0, 1)
    axes[2, 1].set_title("Training return · trailing 20 episodes")
    for ax in axes.flat:
        ax.set_xlabel("Collected transitions")
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=6, ncol=3)
    fig.suptitle(f"PPO learning curves · {mode}")
    finish(fig, ROOT / "results" / mode / "training_curves.png")


def plot_study(output, traces):
    data = pd.read_csv(output / "scenario_means.csv")
    figures = output / "figures"
    for supervised, group in data.groupby("supervised"):
        fig, axes = plt.subplots(4, 2, figsize=(13, 13), layout="constrained")
        for ax, (metric, label) in zip(axes.flat, LABELS.items()):
            table = group.groupby(["kind", "controller"])[metric].mean().unstack()
            table.plot.bar(ax=ax, legend=ax is axes[0, 0], color=[COLORS[n] for n in table])
            ax.set_title(label)
            ax.set_xlabel("")
            ax.tick_params(axis="x", labelrotation=22, labelsize=8)
            ax.grid(axis="y", alpha=.2)
        fig.suptitle(f"{output.name.title()} · {'with' if supervised else 'without'} supervision")
        finish(fig, figures / f"comparison_supervised_{supervised}.png")

    episodes = pd.read_csv(output / "episodes.csv")
    representative = episodes[(~episodes.supervised) & (episodes.controller.isin(["PPO", "full_reward"]))]
    for kind, group in representative.groupby("kind"):
        if output.name.startswith("nominal"):
            case = group.sort_values("scenario").iloc[0]
            trace_figure(traces, case.scenario, case.seed, figures / "nominal_trace.png")
        if output.name.startswith("robustness"):
            case = group.sort_values(["catastrophic", "minutes_outside", "mae"], ascending=False).iloc[0]
            trace_figure(traces, case.scenario, case.seed, figures / f"trace_{kind}.png")
    if output.name.startswith("robustness"):
        failures = episodes[(episodes.catastrophic) | (~episodes.successful)].sort_values(
            ["kind", "catastrophic", "minutes_outside", "mae"], ascending=[True, False, False, False])
        failures.to_csv(output / "failure_cases.csv", index=False)


def trace_figure(paths, scenario, seed, filename):
    fig, axes = plt.subplots(4, 2, figsize=(13, 11), sharex=True, layout="constrained")
    labeled = False
    for path in paths:
        if path.stem.split("_")[-1] not in ("baseline", str(int(seed))):
            continue
        d = pd.read_csv(path)
        for supervise, data in d[d.scenario == scenario].groupby("supervised"):
            name = data.controller.iloc[0]
            style = {"color": COLORS[name], "linestyle": "--" if supervise else "-", "alpha": .9}
            x = data.seconds / 3600
            axes[0, 0].plot(x, data.temperature, label=f"{name}{' + safety' if supervise else ''}", **style)
            axes[0, 1].plot(x, data.requested, **style)
            axes[1, 0].plot(x, data.applied, **style)
            axes[1, 1].plot(x, data.electrical_w, **style)
            axes[2, 0].plot(x, data.cumulative_kwh, **style)
            axes[3, 0].step(x, data.severity, where="post", **style)
            hits = data.safety_override
            axes[3, 1].scatter(x[hits], [name] * int(hits.sum()), s=12, color=COLORS[name])
            if not labeled:
                for field, label, color in [("ambient", "Ambient", "#7c8290"),
                                            ("target", "Target", "#263344"),
                                            ("lower", "Minimum", "#576071"),
                                            ("upper", "Maximum", "#576071")]:
                    axes[0, 0].plot(x, data[field], linewidth=.9, linestyle=":", color=color, label=label)
                axes[2, 1].plot(x, data.load_w, color="#596575")
                labeled = True
    labels = ["Temperature [°C]", "Requested command", "Applied command", "Electrical power [W]",
              "Cumulative electricity [kWh]", "Internal load [W]", "Limit deviation [°C]", "Fallback events"]
    for ax, label in zip(axes.flat, labels):
        ax.set_title(label)
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=7, ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel("Simulated hour")
    fig.suptitle(f"{scenario} · seed {int(seed)}")
    finish(fig, filename)

