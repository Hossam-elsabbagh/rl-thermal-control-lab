"""Read-only results for the V3 release. No simulator or training entry point."""
import pandas as pd
import streamlit as st

from environment.scenarios import ROOT
from ui.charts import chart
from ui.tariff_lab_v3 import LEARNED_NAMES


RELEASE = ROOT / "results/v3/final"
COHORTS = {
    "Tariff · Nominal": ("tariff", "test_final_v3"),
    "Tariff · Stress": ("tariff", "robustness_final_v3"),
    "Tariff · Randomized plants": ("tariff", "randomized_final_v3"),
    "Tariff · Out of distribution": ("tariff", "ood_final_v3"),
    "Goal · Nominal": ("goal", "test_final_v3"),
    "Goal · Stress": ("goal", "robustness_final_v3"),
}
LABELS = LEARNED_NAMES | {"goal_normalized": "PPO with normalized rewards"}


def outcomes(data, cohort):
    task, split = COHORTS[cohort]
    rows = data[(data.task == task) & (data.split == split)].copy()
    fields = {"kwh": "Electricity (kWh)", "minutes_outside": "Outside band (min)",
              "catastrophic": "Emergency stops (%)"}
    if task == "goal":
        fields = {"successful": "Goal success (%)", **fields}
    else:
        fields = {"cost": "Tariff cost", "tariff_rule_success": "Tariff success (%)",
                  "study_rule_success": "Study success (%)", **fields}
    rows["Controller"] = rows.controller.replace(LABELS)
    rows["Seed"] = rows.seed.map(lambda value: str(int(value)) if pd.notna(value) else "Fixed")
    for key, label in fields.items():
        if label.endswith("(%)"):
            rows[key] = rows[key] * 100
    table = rows[["Controller", "Seed", *fields]].rename(columns=fields)
    summary = table.groupby("Controller", sort=False)[list(fields.values())].mean()
    return summary, table


def learning_curves():
    path = RELEASE.parent / "algorithms_500000_curves.csv"
    if not path.is_file():
        return
    with st.expander("Training progress on validation cases"):
        data = pd.read_csv(path)
        options = {"Tariff cost": ("cost", "cost units"), "Minutes outside band": ("minutes_outside", "min"),
                   "Tariff success": ("successful", "%")}
        metric = st.selectbox("Validation metric", tuple(options), key="v3_curve_metric")
        key, unit = options[metric]
        rows = data[data.metric == key]
        curves = rows.pivot(index="steps", columns="variant", values="mean").rename(columns=LABELS)
        chart(curves * (100 if unit == "%" else 1), metric + " by training step", unit, clock=False)
        st.caption("Each line averages training seeds. The CSV includes seed ranges and 95% bootstrap intervals. "
                   "Check comfort alongside cost because episodes can stop early.")
        st.download_button("Download validation curves", data.to_csv(index=False),
                           "validation_curves.csv", "text/csv", on_click="ignore")


def released_research():
    if not (RELEASE / "release_hashes.json").is_file():
        return
    st.header("V3 final results")
    st.caption("Saved simulations with safety supervision off. Changing the active experiment leaves these results fixed.")
    cohort = st.selectbox("Final evaluation", tuple(COHORTS), key="v3_cohort")
    task, split = COHORTS[cohort]
    summary, detail = outcomes(pd.read_csv(RELEASE / "per_seed.csv"), cohort)
    st.dataframe(summary.round(2), use_container_width=True)
    if task == "tariff":
        st.caption("Tariff success requires a full day with at most 14.4 minutes outside the band. "
                   "Study success also requires mean absolute error at or below 0.8 °C.")
    else:
        st.caption("Goal success requires holding the target band. Electricity is measured until termination.")
    with st.expander("Results by training seed and paired comparisons"):
        st.dataframe(detail.round(2), use_container_width=True, hide_index=True)
        pairs = pd.read_csv(RELEASE / "paired_comparisons.csv")
        subset = pairs[(pairs.task == task) & (pairs.split == split)]
        st.caption("Each difference is the learned controller minus its reference on the same scenarios. "
                   "The CSV includes confidence intervals, effect sizes and Holm-adjusted p-values.")
        st.download_button("Download paired comparisons", subset.to_csv(index=False),
                           f"{task}_{split}_comparisons.csv", "text/csv", on_click="ignore")
    learning_curves()
