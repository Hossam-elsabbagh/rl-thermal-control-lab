"""Matched tariff simulations using validation-selected v3 checkpoints."""
import csv
import json

import pandas as pd
import streamlit as st
import torch

from controllers.mpc_v3 import AdaptiveMPC
from controllers.tariff import ThermalMPC
from environment.scenarios import ROOT, default_plant, read_split
from environment.scenarios_v2 import read_split_v2
from scripts.evaluate_tariff import baselines
from scripts.tariff_mechanism_v3 import schedules
from scripts.tariff_report_v3 import success_rules
from scripts.train_tariff_v3 import MODELS, TariffPolicyV3, tariff_episode
from ui.charts import chart


PROFILES = {"Nominal test": (read_split, "test"), "Robustness": (read_split, "robustness"),
            "Randomized plants": (read_split_v2, "test_v2"), "Out-of-distribution": (read_split_v2, "test_ood")}
LEARNED_NAMES = {"randomized_history": "PPO with temperature history",
                 "randomized_reference": "PPO for randomized plants",
                 "randomized_curriculum": "Curriculum PPO for randomized plants",
                 "randomized_identification": "PPO with online identification",
                 "frozen_ppo_24": "PPO with a 24-step forecast",
                 "frozen_ppo_12": "PPO with a 12-step forecast",
                 "frozen_ppo_0": "PPO without a forecast",
                 "frozen_sac_24": "SAC with a 24-step forecast",
                 "stress_scheduled": "PPO with a scheduled comfort penalty",
                 "stress_lagrangian": "PPO with a learned comfort penalty",
                 "stress_projection": "PPO with action projection",
                 "randomized_recurrent": "Recurrent PPO for randomized plants",
                 "frozen_recurrent": "Recurrent PPO for nominal plants",
                 "frozen_residual_ff": "Residual PPO with feed-forward PID",
                 "frozen_residual_mpc": "Residual PPO with nominal MPC",
                 "frozen_bc_mpc": "PPO warm-started from MPC"}
TARIFF_LABELS = {"Original peak and off-peak": "real", "Flat price": "flat", "Steeper peak": "steeper"}


def available_models(show_smoke):
    offerings = {}
    for path in sorted(MODELS.glob("*/**/seed_*/progress.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        smoke = "smoke" in path.parts
        if record["oracle_only"] or record["steps"] != record["expected_steps"] or (smoke and not show_smoke):
            continue
        folder = path.parent / record["best"]
        if not (folder / "checkpoint.json").exists() or not (folder / "policy.zip").exists():
            continue
        name = LEARNED_NAMES.get(record["variant"], record["variant"].replace("_", " ").title())
        status = "4,000-step smoke" if smoke else f'{record["steps"]:,} steps'
        label = f'{name} · seed {record["seed"]} · {status}'
        offerings[label] = folder
    return offerings


def run_experiment(case, profile, tariff, selection, models, supervise):
    torch.set_num_threads(1)
    params = json.loads((ROOT / "results/metrics/baseline_parameters.json").read_text())
    kind = "randomized" if profile in ("Randomized plants", "Out-of-distribution") else "frozen"
    calibration = ROOT / "results/v2" / f"tariff_{kind}_24_ppo" / "paired_summary.json"
    gain = json.loads(calibration.read_text())["feedforward_gain"] if calibration.exists() else 1.
    shared = baselines(case, params, tariff, gain)
    with (ROOT / f"results/v3/mpc_{kind}_summary.csv").open(newline="", encoding="utf-8") as handle:
        margins = {row["controller"]: float(row["selected_margin_c"]) for row in csv.DictReader(handle)}
    shared["Nominal MPC"] = ThermalMPC(default_plant(), tariff, margin=margins["nominal_mpc"])
    shared["Adaptive MPC"] = AdaptiveMPC(tariff, margin=margins["adaptive_mpc"])
    shared["Oracle MPC (true plant)"] = ThermalMPC(case.plant, tariff, margin=margins["oracle_mpc"])
    rows, traces = [], []
    for label in selection:
        if label in models:
            policy, metadata = TariffPolicyV3.load(models[label])
            environment = metadata["environment"]
        else:
            policy = shared[label]
            environment = {"identify": True} if label == "Adaptive MPC" else {}
        trace, values = tariff_episode(policy, case, environment, supervise=supervise, tariff=tariff)
        rows.append({"Controller": label, **values, **success_rules(values)})
        traces.extend({"Controller": label, **row} for row in trace)
    return rows, traces


def tariff_lab_v3():
    st.header("Tariff controller comparison")
    profile = st.selectbox("V3 scenario set", tuple(PROFILES), key="v3_profile")
    read, split = PROFILES[profile]
    cases = {case.identifier: case for case in read(split)}
    show_smoke = st.checkbox("Include smoke checkpoints", key="v3_show_smokes",
                             help="Smoke policies verify the training pipeline and may perform poorly.")
    # Streamlit resets a multiselect if its options change between displaying
    # the form and submitting it. Keep exactly the catalog the user saw.
    refresh = st.button("Refresh saved controllers", key="v3_refresh_models",
                        help="Load checkpoints that finished training since you opened this session.")
    if refresh or st.session_state.get("v3_catalog_smoke") != show_smoke:
        st.session_state["v3_catalog"] = available_models(show_smoke)
        st.session_state["v3_catalog_smoke"] = show_smoke
    models = st.session_state["v3_catalog"]
    if not models:
        st.caption("Learned controllers become selectable when their v3 checkpoints are available.")
    names = ("PID", "Thermostat", "Feed-forward PID", "Nominal MPC", "Adaptive MPC", "Oracle MPC (true plant)")
    with st.form("tariff_v3_form"):
        a, b = st.columns(2)
        case_name = a.selectbox("V3 scenario", tuple(cases), key="v3_case")
        schedule_name = b.selectbox("V3 tariff schedule", tuple(TARIFF_LABELS), key="v3_schedule")
        selection = st.multiselect("V3 controllers", (*names, *models), default=["PID", "Nominal MPC"], key="v3_controls")
        supervise = st.checkbox("V3 safety supervision", value=True, key="v3_supervision")
        submit = st.form_submit_button("Run V3 tariff experiment")
    if submit:
        if not selection:
            st.error("Select at least one controller in V3 controllers.")
            return
        schedule = schedules()[TARIFF_LABELS[schedule_name]]
        with st.spinner("Simulating the selected controllers…"):
            rows, traces = run_experiment(cases[case_name], profile, schedule, selection, models, supervise)
        st.session_state["tariff_v3_result"] = {
            "profile": profile, "scenario": case_name, "schedule": schedule_name, "safety": supervise,
            "rows": rows, "traces": traces, "prices": schedule.hourly_prices,
        }
    result = st.session_state.get("tariff_v3_result")
    if result is None:
        return
    st.caption(f'{result["profile"]} · {result["scenario"]} · {result["schedule"]} · '
               f'Safety {"on" if result["safety"] else "off"}')
    outcomes = pd.DataFrame(result["rows"])[["Controller", "cost", "kwh", "minutes_outside",
                                            "tariff_rule_success", "study_rule_success"]].rename(
        columns={"cost": "Tariff cost", "kwh": "Electricity (kWh)", "minutes_outside": "Outside band (min)",
                 "tariff_rule_success": "Tariff success", "study_rule_success": "Study success"})
    st.dataframe(outcomes, hide_index=True)
    trace = pd.DataFrame(result["traces"])
    trace["Hour"] = trace["seconds"] / 3600.
    chart(trace.pivot(index="Hour", columns="Controller", values="temperature"), "Indoor temperature", "°C")
    prices = pd.DataFrame({"Price": [*result["prices"], result["prices"][-1]]}, index=range(25))
    chart(prices, "Electricity tariff", "price per kWh", stepped=True)
    st.download_button("Download V3 tariff traces", trace.to_csv(index=False), "tariff_v3_traces.csv", "text/csv",
                       on_click="ignore")
