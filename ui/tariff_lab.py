"""Streamlit controls for shared-scenario tariff experiments."""
import json
from dataclasses import replace

import pandas as pd
import streamlit as st
import torch

from environment.scenarios import ROOT
from environment.tariff import decode_forecast, load_tariff
from environment.temperature_env import TemperatureEnv
from scripts.evaluate_tariff import baselines, case_set
from scripts.evaluation import simulate
from scripts.train import load_record
from scripts.train_tariff import TariffPolicy
from ui.charts import chart


def available_models():
    models = {}
    for path in sorted((ROOT / "models/v2").glob("**/tariff_*/seed_*/progress.json")):
        record = load_record(path.parent)
        checkpoint = path.parent / record["best"]
        if (checkpoint / "checkpoint.json").is_file() and (checkpoint / "policy.zip").is_file():
            budget = "smoke" if "smoke" in path.parts else f'{record["steps"]:,} steps'
            name = f'{record["algorithm"].upper()} · {record["split_profile"]} · {record["forecast_steps"]} leads · seed {record["seed"]} · {budget}'
            models[name] = (checkpoint, record["forecast_steps"])
    return models


@st.cache_resource(show_spinner=False)
def tariff_policy(checkpoint):
    torch.set_num_threads(1)
    return TariffPolicy.load(checkpoint)


def tariff_lab():
    st.header("Time-of-use tariff")
    st.caption("Compare controllers on the same weather, load and price schedule. The MPC benchmark knows the plant parameters.")
    profiles = ("Frozen test", "Frozen robustness", "Randomized test", "Out-of-distribution")
    selected = st.selectbox("Tariff scenario set", profiles, key="tariff_profile")
    profile, split = {
        profiles[0]: ("frozen", "test"), profiles[1]: ("frozen", "robustness"),
        profiles[2]: ("randomized", "test_v2"), profiles[3]: ("randomized", "test_ood"),
    }[selected]
    cases = {case.identifier: case for case in case_set(split, profile)}
    models = available_models()
    params = json.loads((ROOT / "results/metrics/baseline_parameters.json").read_text())
    tariff = load_tariff()
    with st.form("tariff_simulation"):
        name = st.selectbox("Tariff scenario", tuple(cases))
        selection = st.multiselect("Tariff controllers", ("Thermostat", "PID", "Feed-forward PID", "MPC (known plant)", *models),
                                   default=["PID", "Feed-forward PID"])
        columns = st.columns(3)
        base_prices = sorted(set(tariff.hourly_prices))
        prices = {value: column.number_input(label, min_value=.01, value=float(value))
                  for column, label, value in zip(columns, ("Off-peak price", "Shoulder price", "Peak price"), base_prices)}
        supervise = st.checkbox("Tariff safety supervision", value=True)
        launch = st.form_submit_button("Run tariff experiment")
    if launch and not selection:
        st.error("Select at least one tariff controller.")
    if launch and selection:
        case = cases[name]
        applied_tariff = replace(tariff, hourly_prices=tuple(prices[p] for p in tariff.hourly_prices))
        tuning = ROOT / "results/v2" / f"tariff_{profile}_24_ppo" / "paired_summary.json"
        gain = json.loads(tuning.read_text())["feedforward_gain"] if tuning.is_file() else 1.
        ordinary = baselines(case, params, applied_tariff, gain=gain)
        records, traces = [], []
        with st.spinner("Running the matched tariff comparison…"):
            for controller in selection:
                if controller in ordinary:
                    policy, leads = ordinary[controller], 24
                else:
                    checkpoint, leads = models[controller]
                    policy = tariff_policy(checkpoint)
                rows, metrics = simulate(policy, case, supervise, task="tariff", tariff=applied_tariff, forecast_steps=leads)
                records.append({"Controller": controller, **metrics})
                traces.extend({"Controller": controller, **row} for row in rows)
        st.session_state["tariff_experiment"] = (case, applied_tariff, records, traces, supervise)
    if "tariff_experiment" not in st.session_state:
        return
    case, tariff, records, traces, supervise = st.session_state["tariff_experiment"]
    st.caption(f"Completed experiment · {case.identifier} · Safety {'on' if supervise else 'off'}")
    frame = pd.DataFrame(traces)
    frame["Hour"] = frame["seconds"] / 3600
    st.dataframe(pd.DataFrame(records)[["Controller", "cost", "kwh", "minutes_outside", "max_deviation", "successful"]],
                 hide_index=True)
    chart(frame.pivot(index="Hour", columns="Controller", values="temperature"), "Tariff indoor temperature", "°C")
    price_series = pd.DataFrame({"Electricity price": [tariff.price(i) for i in range(289)]},
                                index=[i / 12 for i in range(289)])
    chart(price_series, "Electricity price by time of day", "relative units / kWh", stepped=True)
    forecast_issue = st.slider("Issue forecast at decision", 0, 264, 96, key="tariff_issue")
    env = TemperatureEnv(task="tariff", tariff=tariff, forecast_steps=24)
    env.reset(options={"scenario": case})
    env.index = forecast_issue
    forecasts = decode_forecast(env.observe(), tariff)
    hours = [(forecast_issue + i) / 12 for i in range(1, 25)]
    chart(pd.DataFrame({"Ambient forecast": forecasts[:, 1]}, index=hours), "Two-hour ambient forecast", "°C",
          clock=False)
    chart(pd.DataFrame({"Internal load forecast": forecasts[:, 2]}, index=hours), "Two-hour internal load forecast", "W",
          clock=False)
    st.download_button("Download tariff traces", frame.to_csv(index=False), "tariff_traces.csv", "text/csv", on_click="ignore")
