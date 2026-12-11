import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from environment.scenarios import ROOT

OUTPUT = ROOT / "results/accuracy"


def main():
    analytical = pd.read_csv(OUTPUT / "analytical_summary.csv")
    aligned = pd.read_csv(OUTPUT / "boptest_reference/aligned_traces.csv")
    sensitivity = pd.read_csv(OUTPUT / "sensitivity_summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")

    ax = axes[0, 0]
    for case, rows in analytical.groupby("case"):
        if rows.max_error_c.max() > 1e-9:
            ax.loglog(rows.dt_s, rows.max_error_c, marker="o", label=case.replace("_", " "))
    ax.set(title="Comparison with the analytical solution", xlabel="Internal time step (s)",
           ylabel="Maximum temperature error (°C)")
    ax.set_xticks([12.5, 25, 50, 300], labels=["12.5", "25", "50", "300"])
    ax.legend()

    ax = axes[0, 1]
    default = aligned[aligned.dt_s == 50]
    ax.plot(default.time_s / 3600, default.reference_c, color="#253757", label="BOPTEST FMU")
    ax.plot(default.time_s / 3600, default.project_c, "--", color="#b34028", label="Project, 50 s")
    ax.set(title="Independent BOPTEST replay", xlabel="Simulation time (h)", ylabel="Zone temperature (°C)")
    ax.legend()

    ax = axes[1, 0]
    for step, rows in aligned.groupby("dt_s", sort=False):
        ax.plot(rows.time_s / 3600, rows.temp_error_c, label=f"{step:g} s")
    ax.set(title="Temperature difference relative to BOPTEST", xlabel="Simulation time (h)",
           ylabel="Project minus BOPTEST (°C)")
    ax.legend(title="Internal step")

    ax = axes[1, 1]
    x = np.arange(len(sensitivity))
    for index, (controller, color) in enumerate((("pid", "#177657"), ("ppo", "#2461be"))):
        percentages = 100 * sensitivity[f"{controller}_successes"] / sensitivity.pairs
        rectangles = ax.bar(x + (index - .5) * .32, percentages, width=.32, color=color, label=controller.upper())
        ax.bar_label(rectangles, fmt="%.1f%%")
    ax.set(title="Successful episodes under parameter changes", ylabel="Successful episodes (%)", ylim=(0, 114),
           xticks=x, xticklabels=["Safety on" if enabled else "Safety off" for enabled in sensitivity.supervised])
    ax.legend(loc="center right")
    for ax in axes.flat:
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(OUTPUT / "accuracy_checks.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

