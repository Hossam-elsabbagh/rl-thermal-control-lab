import json
from dataclasses import asdict, replace
from hashlib import sha256
from html import escape
from inspect import getsource
from pickle import UnpicklingError
from typing import NamedTuple
from zipfile import BadZipFile

import pandas as pd
import streamlit as st
import torch

from controllers.ppo_controller import PPOController
from environment.plant import DECISION_SECONDS, HORIZON, Plant
from environment.scenarios import ROOT, STRESSES, default_plant, generate
from environment.temperature_env import (GOAL_BAND, GOAL_REWARD, GOAL_SECONDS, GOAL_TARGET,
                                         GOAL_VARIANT, SAFE_BAND, SAFE_REWARD, UNSAFE_REWARD, RewardWeights,
                                         DEFAULT_GOAL, GoalSettings, TemperatureEnv, goal_hold)
from scripts.evaluation import BASELINES, simulate, unattainable_minutes
from scripts.train import load_record, settings
from ui.charts import ASSETS, chart
from ui.rl_lab import learning_lab
from ui.tariff_lab import tariff_lab

BASE = default_plant()
DISTURBANCES = {"Nominal": "nominal", **{key.replace("_", " ").title(): key for key in STRESSES}}


class Experiment(NamedTuple):
    records: list
    traces: list
    outside_training: bool
    model: tuple | None
    unavoidable: float
    supervise: bool
    goal: GoalSettings | None
    identifier: str
    manifest: dict


@st.cache_resource(show_spinner=False)
def open_policy(checkpoint):
    torch.set_num_threads(1)
    return PPOController.load(checkpoint)


def model_options(goal_task, reward_mode="legacy"):
    if goal_task and reward_mode != "legacy":
        if reward_mode == "terminal_bonus":
            return {}
        models = {}
        for path in sorted((ROOT / "models/v2").glob("**/goal_reward_fixed/seed_*/progress.json")):
            record = load_record(path.parent)
            checkpoint = path.parent / record["best"]
            if (checkpoint / "policy.zip").is_file() and ((checkpoint / "normalization.npz").is_file()
                                                         or (checkpoint / "normalization.pkl").is_file()):
                label = f'Time penalty · seed {record["seed"]} · {record["steps"]:,} transitions'
                models[label] = (checkpoint, record)
        return models
    models = {}
    variant = GOAL_VARIANT if goal_task else "full_reward"
    for mode in ("full", "quick"):
        for path in sorted((ROOT / "models" / mode / variant).glob("seed_*/progress.json")):
            record = load_record(path.parent)
            checkpoint = path.parent / record["best"]
            if (checkpoint / "policy.zip").is_file() and (checkpoint / "normalization.pkl").is_file():
                state = ("goal checkpoint" if goal_task else "smoke test") if mode == "quick" else (
                    "complete" if record["complete"] else "in progress")
                models[f"{mode.title()} · seed {record['seed']} · {state}"] = (checkpoint, record)
    return models


def number(label, value, minimum=None, maximum=None, step=.1, *, key=None):
    return st.number_input(label, value=float(value), min_value=minimum, max_value=maximum, step=step, key=key)


def inputs(models, goal_task, reward_mode="legacy"):
    with st.form("simulation", border=False):
        st.header("Simulation setup")
        if goal_task:
            safe_points = -.01 if reward_mode == "time_penalty" else SAFE_REWARD
            terminal = " + remaining decision intervals" if reward_mode == "terminal_bonus" else ""
            st.caption(f"Safe step {safe_points:+g} · Unsafe step {UNSAFE_REWARD:+g} · "
                       f"Winning step {GOAL_REWARD:+g}{terminal}")
        selection = st.multiselect("Controllers", ["Thermostat", "PID", "PPO"], default=["Thermostat", "PID"])
        left, right = st.columns(2)
        with left:
            weather = st.selectbox("Ambient profile", ["Mixed", "Cool", "Mild", "Hot"])
        with right:
            disturbance = st.selectbox("Disturbance", tuple(DISTURBANCES))
        model_column, seed_column = st.columns([1.65, 1])
        with model_column:
            checkpoint = st.selectbox("PPO checkpoint", tuple(models) or ("No saved PPO checkpoint",))
        with seed_column:
            seed = st.number_input("Scenario seed", value=42, min_value=0, max_value=2**32 - 1, step=1)
        supervise = st.checkbox("Enable safety supervision", value=True)
        launch = st.form_submit_button("Run simulation", type="primary", use_container_width=True)
        with st.expander("Temperature and sensor settings"):
            left, right = st.columns(2)
            with left:
                initial = number("Initial temperature (°C)", 22, -30., 65.)
                noise = number("Sensor noise SD (°C)", .03, 0., 10., .01)
            with right:
                load = number("Additional internal heat load (W)", 0, -20000., 30000., 100.)
            a, b = st.columns(2)
            with a:
                lower = number("Minimum operating temperature (°C)", SAFE_BAND[0] if goal_task else BASE.lower,
                               10., 38., key=f"safe_lower_{goal_task}")
            with b:
                upper = number("Maximum operating temperature (°C)", SAFE_BAND[1] if goal_task else BASE.upper,
                               10., 38., key=f"safe_upper_{goal_task}")
            if goal_task:
                a, b = st.columns(2)
                with a:
                    goal_low = number("Goal minimum (°C)", GOAL_BAND[0], 10., 38.)
                with b:
                    goal_high = number("Goal maximum (°C)", GOAL_BAND[1], 10., 38.)
                hold = number("Consecutive goal hold (min)", GOAL_SECONDS / 60, .1,
                              HORIZON * DECISION_SECONDS / 60)
                st.caption("The goal band must fit inside the safe band. Its midpoint is the controller setpoint.")
            else:
                target = number("Target (°C)", BASE.target, 10., 38.)
        with st.expander("Plant and equipment"):
            a, b, c = st.columns(3)
            with a:
                capacity = number("Heat capacity (MJ/K)", BASE.capacity / 1e6, .01, 100.)
                conductance = number("Conductance (W/K)", BASE.conductance, 0., 2000., 10.)
                ramp = number("Maximum command change per step", BASE.ramp, .01, 2., .05)
            with b:
                heat = number("Heating capacity (W)", BASE.heat_w, 0., 40000., 100.)
                efficiency = number("Heating efficiency", BASE.efficiency, .01, 1., .01)
            with c:
                cool = number("Cooling capacity (W)", BASE.cool_w, 0., 40000., 100.)
                cop = number("Cooling COP", BASE.cop, .1, 15.)
    if not launch:
        return
    if not selection:
        st.error("Select at least one controller.")
        return
    if "PPO" in selection and checkpoint not in models:
        st.error("No saved PPO policy and normalization pair is available. Select a conventional controller to run now.")
        return
    try:
        goal = GoalSettings((lower, upper), (goal_low, goal_high), hold * 60, reward_mode=reward_mode) if goal_task else None
        if goal is not None:
            target = goal.target
        plant = replace(BASE, target=target, lower=lower, upper=upper, capacity=capacity * 1e6,
                        conductance=conductance, heat_w=heat, cool_w=cool, efficiency=efficiency, cop=cop, ramp=ramp)
        kind = DISTURBANCES[disturbance]
        noise_sd = max(.85, noise) if kind == "sensor_noise" else noise
        scenario = generate(seed, kind, plant=plant, initial=initial, noise_sd=noise_sd,
                            extra_load=load, weather=weather)
        parameters_path = ROOT / "results/metrics/baseline_parameters.json"
        tuned = json.loads(parameters_path.read_text(encoding="utf-8")) if parameters_path.is_file() else {}
        weights = None if goal_task else RewardWeights()
        model = models[checkpoint] if "PPO" in selection else None
        manifest = {
            "objective": "Goal challenge" if goal_task else "24-hour study",
            "goal": asdict(goal) if goal else None,
            "reward_weights": asdict(weights) if weights else None,
            "scenario": asdict(scenario),
            "ambient_profile": weather,
            "additional_load_w": load,
            "sensor_noise_sd_c": noise_sd,
            "supervised": supervise,
            "controllers": selection,
            "baseline_parameters": {name: tuned.get(name, {}) for name in selection if name in BASELINES},
            "ppo_checkpoint": model[0].relative_to(ROOT).as_posix() if model else None,
        }
        identifier = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:12]
        records, traces = [], []
        with st.spinner("Running each controller on the selected scenario…"):
            for name in selection:
                controller = open_policy(models[checkpoint][0]) if name == "PPO" else BASELINES[name](**tuned.get(name, {}))
                rows, metrics = simulate(controller, scenario, supervise, weights=weights,
                                         goal=goal or DEFAULT_GOAL, task="goal" if goal_task else "study")
                records.append({"Controller": name, **metrics})
                traces.extend({"experiment_id": identifier, "Controller": name, **row} for row in rows)
        nominal = replace(plant, capacity=BASE.capacity, conductance=BASE.conductance)
        warning = (nominal != BASE or not .85 <= plant.capacity / BASE.capacity <= 1.15
                   or not .85 <= plant.conductance / BASE.conductance <= 1.15
                   or kind != "nominal" or load != 0 or noise != .03 or abs(initial - target) > 1.2)
        warning = warning or (goal is not None and goal != DEFAULT_GOAL)
        unavoidable = unattainable_minutes(scenario)
        st.session_state["simulation_result"] = Experiment(
            records, traces, warning, model, unavoidable, supervise, goal, identifier, manifest
        )
    except (ValueError, OSError, RuntimeError, EOFError, BadZipFile, UnpicklingError, KeyError) as error:
        st.error(f"Simulation could not start. {error}")


def hero():
    st.html("""<section class="lab-hero" data-lg-role="stage" aria-labelledby="lab-title">
      <div class="lab-hero__copy">
        <h1 id="lab-title">Thermal<br>Control Lab</h1>
        <p>Compare thermostat, PID and PPO on the same virtual room.</p>
        <div class="lab-hero__meta"><span>Up to 24 simulated hours</span><span>5-minute decisions</span></div>
      </div>
      <div class="lab-hero__optic" aria-hidden="true">
        <i class="lab-hero__lens"></i><i class="lab-hero__lens"></i>
        <i class="lab-hero__lens"></i><i class="lab-hero__lens"></i>
      </div>
    </section>""")


def preview():
    st.header("Scenario preview")
    st.caption("Default ambient profile and indoor target. Run a simulation to see how each controller responds.")
    default = generate(42, plant=BASE, initial=22., noise_sd=.03)
    frame = pd.DataFrame({"Ambient": default.ambient, "Target": BASE.target})
    frame.index = frame.index / 12
    chart(frame, "Default ambient temperature and indoor target", "°C")


def outcome_cards(records, goal_task):
    cards = []
    for record in records:
        status = "Meets criteria" if record["successful"] else "Stopped early" if not record["completed"] else "Outside criteria"
        if goal_task:
            if record["goal_reached"]:
                status = f"Goal reached in {record['minutes_to_goal']:.1f} min"
            else:
                status = "Emergency stop" if record["catastrophic"] else "Goal not reached"
        style = "" if record["successful"] else "run-failed"
        controller = escape(record["Controller"])
        energy = record["kwh"]
        mae = record["mae"]
        cards.append(f'<div class="lab-result"><strong>{controller}</strong><b>{energy:.2f} <span>kWh</span></b>'
                     f'<small>MAE {mae:.2f} °C</small><small class="{style}">{status}</small></div>')
    st.html('<div class="lab-results" data-lg-role="rail">' + ''.join(cards) + '</div>')


def trace_chart(frame, title, units, *, zero=False, stepped=False, clock_end=24):
    chart(frame, title, units, zero=zero, stepped=stepped, clock_end=clock_end)


def interval_plot(data, field):
    # Commands and instantaneous power apply from the start of each decision
    # interval. Add the end of each controller trace to finish the last segment.
    columns = ["Controller", "Hour", field]
    starts = data[columns].assign(Hour=(data["seconds"] - data["duration_s"]) / 3600)
    ends = data.groupby("Controller", sort=False).tail(1)[columns]
    points = pd.concat([starts, ends], ignore_index=True).drop_duplicates(["Controller", "Hour"], keep="last")
    return points.pivot(index="Hour", columns="Controller", values=field)


def experiment_summary(result):
    manifest = result.manifest
    scenario = manifest["scenario"]
    plant = scenario["plant"]
    safety = "on" if result.supervise else "off"
    criteria = f"Safe {plant['lower']:g}–{plant['upper']:g} °C · Target {plant['target']:g} °C"
    if result.goal is not None:
        low, high = result.goal.goal_band
        criteria += f" · Win at {low:g}–{high:g} °C for {result.goal.hold_seconds / 60:g} consecutive min"
    st.caption(f"Experiment {result.identifier} · {manifest['objective']} · {manifest['ambient_profile']} · "
               f"{scenario['kind'].replace('_', ' ').title()} · Seed {scenario['seed']} · Safety {safety}")
    st.caption(criteria)


def show_result(result):
    records, traces = result.records, result.traces
    goal_task = result.goal is not None
    if result.outside_training and result.model:
        st.warning("PPO uses its saved checkpoint. These conditions differ from those used for training.")
    if result.unavoidable > 0:
        st.warning(f"Even ideal capacity bounds exclude the operating band for {result.unavoidable:.1f} minutes "
                   "over the scenario's 24-hour forcing profile.")
    board = pd.DataFrame(records).set_index("Controller")
    st.header("Controller performance")
    experiment_summary(result)
    outcome_cards(records, goal_task)
    columns = {
        "kwh": "Electricity (kWh)", "mae": "MAE (°C)", "rmse": "RMSE (°C)",
        "pct_safe": "In band (%)", "peak_w": "Peak (W)", "violation_count": "Violations",
        "fallback": "Overrides", "completed": "Completed 24 h", "successful": "Meets criteria",
    }
    if goal_task:
        columns.pop("completed")
        columns.pop("successful")
        columns.update(goal_reached="Goal reached", minutes_to_goal="Time to goal (min)",
                       longest_goal_hold_s="Longest goal hold (s)", **{"return": "Total reward"})
    with st.expander("All metrics"):
        st.dataframe(board[list(columns)].rename(columns=columns).round(3), use_container_width=True)
    data = pd.DataFrame(traces)
    data["Hour"] = data["seconds"] / 3600
    clock_end = max(1 / 3600, data["Hour"].max()) if goal_task else 24
    views = ("Temperature", "Actuation", "Electricity", "Safety")
    view = st.radio("Simulation chart group", views, horizontal=True, key="simulation_view", label_visibility="collapsed")
    if view == "Temperature":
        wide = data.pivot(index="Hour", columns="Controller", values="temperature")
        wide.loc[0.] = data.groupby("Controller")["start_temperature"].first()
        wide = wide.sort_index()
        lines = {"target": "Target", "lower": "Minimum", "upper": "Maximum"}
        if goal_task:
            lines.update(goal_lower="Goal minimum", goal_upper="Goal maximum")
        limits = data.groupby("Hour")[list(lines)].first().rename(columns=lines)
        limits.loc[0.] = limits.iloc[0]
        trace_chart(wide.join(limits),
                    "Indoor temperature and operating band (°C)", "°C", clock_end=clock_end)
        ambient = data.groupby("Hour")[["ambient"]].first().rename(columns={"ambient": "Ambient"})
        trace_chart(ambient, "Ambient temperature (°C)", "°C", clock_end=clock_end)
    elif view == "Actuation":
        for field, label in [("requested", "Requested command"), ("applied", "Applied command")]:
            trace_chart(interval_plot(data, field), label, "", zero=True, stepped=True, clock_end=clock_end)
    elif view == "Electricity":
        for field, label, unit in [("electrical_w", "Electrical power", "W"),
                                   ("cumulative_kwh", "Cumulative electricity", "kWh")]:
            if field == "electrical_w":
                wide = interval_plot(data, field)
            else:
                wide = data.pivot(index="Hour", columns="Controller", values=field)
                wide.loc[0.] = 0.
                wide = wide.sort_index()
            trace_chart(wide, label, unit, zero=True, stepped=field == "electrical_w", clock_end=clock_end)
    else:
        load = data.groupby("Hour")[["load_w"]].first().rename(columns={"load_w": "Internal load"})
        trace_chart(load, "Internal heat load", "W", zero=True, stepped=True, clock_end=clock_end)
        trace_chart(data.pivot(index="Hour", columns="Controller", values="severity"),
                    "Temperature-limit deviation", "°C", zero=True, stepped=True, clock_end=clock_end)
        if goal_task:
            trace_chart(data.pivot(index="Hour", columns="Controller", values="reward"),
                        "Reward per step", "", zero=True, stepped=True, clock_end=clock_end)
            hold = data.assign(goal_minutes=data["goal_hold_s"] / 60)
            trace_chart(hold.pivot(index="Hour", columns="Controller", values="goal_minutes"),
                        "Consecutive time in the goal band", "min", zero=True, clock_end=clock_end)
        events = data[data["safety_override"] | data["violation"]]
        if events.empty:
            st.caption("No violations or overrides were recorded.")
        else:
            st.dataframe(events[["Hour", "Controller", "severity", "override_reason", "sensor_valid"]], hide_index=True)
    st.download_button("Download simulation CSV", data.to_csv(index=False), "temperature_simulation.csv", "text/csv",
                       on_click="ignore")
    if result.model:
        path, record = result.model
        with st.expander("Model information"):
            st.write({"checkpoint": path.name, "policy_bytes": (path / "policy.zip").stat().st_size,
                      "checkpoint_transitions": int(path.name.removeprefix("steps_")),
                      "seed": record["seed"], "transitions_collected": record["steps"],
                      "mode": record["mode"], "run_complete": record["complete"],
                      "normalization": "Frozen training observation statistics", "device": record["torch_device"]})
            st.caption("The policy was trained on synthetic single-zone scenarios with nominal sensors.")


RESEARCH_METRICS = {
    "Electricity": ("kwh", "kWh"), "Temperature error": ("mae", "°C"),
    "Time in band": ("pct_safe", "%"), "Time outside band": ("minutes_outside", "min"),
    "Command variation": ("variation", ""), "Mode changes": ("mode_changes", ""),
    "RMSE": ("rmse", "°C"), "Overrides": ("fallback", ""),
}
TRAINING_METRICS = {
    "Validation reward": ("return", ""), "Validation electricity": ("kwh", "kWh"),
    "Validation temperature error": ("mae", "°C"), "Validation time outside band": ("minutes_outside", "min"),
    "Validation overrides": ("fallback", ""), "Training return (20-episode average)": ("training_return", ""),
}


def training_view():
    with st.expander("Training curves"):
        mode = st.selectbox("Training budget", ("Full", "Quick"))
        metric = st.selectbox("Training metric", tuple(TRAINING_METRICS))
        field, unit = TRAINING_METRICS[metric]
        reward_options = {"Full reward": "full_reward", "Without energy penalty": "no_energy",
                          "Without command variation penalty": "no_variation", "Goal challenge": GOAL_VARIANT}
        reward = st.selectbox("Training objective", tuple(reward_options))
        source = ROOT / "models" / mode.lower() / reward_options[reward]
        series = {}
        for run in sorted(source.glob("seed_*/validation.jsonl")):
            seed_label = run.parent.name.replace("seed_", "Seed ")
            if field == "training_return":
                log = run.parent / "episodes.jsonl"
                if log.is_file():
                    episodes = pd.read_json(log, lines=True)
                    series[seed_label] = episodes.assign(value=episodes.r.rolling(20, min_periods=1).mean()).groupby("steps").value.last()
                else:
                    logs = sorted(run.parent.glob("episodes_*.monitor.csv"))
                    segments = []
                    for monitor in logs:
                        episodes = pd.read_csv(monitor, skiprows=1)
                        offset = int(monitor.name.split("_")[1].split(".")[0])
                        segments.append(pd.Series(episodes.r.rolling(20, min_periods=1).mean().to_numpy(),
                                                  index=offset + episodes.l.cumsum()))
                    if segments:
                        series[seed_label] = pd.concat(segments).groupby(level=0).last()
            else:
                frame = pd.read_json(run, lines=True)
                if not frame.empty:
                    series[seed_label] = frame.groupby("steps")[field].last()
        if series:
            chart(pd.DataFrame(series).sort_index(), metric + " by environment transitions", unit, clock=False)
            st.caption("Horizontal axis shows environment transitions.")
        else:
            st.info("Validation curves appear when training checkpoints are available.")


def active_experiment(result):
    st.header("Active experiment")
    if result is None:
        st.info("Run a simulation to see its controller comparison here.")
        return
    experiment_summary(result)
    records = pd.DataFrame(result.records).set_index("Controller")
    fields = {
        "kwh": "Electricity (kWh)", "mae": "MAE (°C)", "rmse": "RMSE (°C)",
        "minutes_outside": "Time outside (min)", "return": "Total reward",
        "successful": "Success", "catastrophic": "Emergency stop",
    }
    if result.goal is not None:
        fields["minutes_to_goal"] = "Time to goal (min)"
    st.dataframe(records[list(fields)].rename(columns=fields).round(3), use_container_width=True)
    with st.expander("Active experiment heat balance"):
        terms = {"envelope_j": "Envelope", "internal_j": "Internal load", "hvac_j": "HVAC", "stored_j": "Stored"}
        energy = pd.DataFrame(result.traces).groupby("Controller")[list(terms)].sum().rename(columns=terms)
        residual = energy["Stored"] - energy[["Envelope", "Internal load", "HVAC"]].sum(axis=1)
        report = (energy / 3_600_000).add_suffix(" (kWh thermal)")
        report["Balance residual (J)"] = residual
        st.dataframe(report, use_container_width=True)
        st.caption("Positive heat enters the room. Stored heat equals envelope exchange plus internal load and HVAC heat.")
    metric = st.selectbox("Active experiment metric", tuple(RESEARCH_METRICS))
    axis, unit = RESEARCH_METRICS[metric]
    chart(pd.DataFrame([records[axis].to_dict()], index=["Active run"]), f"{metric} by controller", unit,
          clock=False, kind="bar")
    st.download_button("Download active experiment metrics", records.assign(experiment_id=result.identifier).to_csv(),
                       f"{result.identifier}_metrics.csv", "text/csv", on_click="ignore")
    st.download_button("Download experiment settings",
                       json.dumps({"experiment_id": result.identifier, **result.manifest}, indent=2),
                       f"{result.identifier}_settings.json", "application/json", on_click="ignore")


def research_tab(result):
    active_experiment(result)
    st.header("Archived training and held-out comparisons")
    directories = [p for p in (ROOT / "results").glob("*/*")
                   if p.parent.name in ("full", "quick", "final_notebook") and (p / "episodes.csv").is_file()]
    if not directories:
        st.info("Experiment results appear here when evaluation finishes.")
    else:
        choices = {f"{p.parent.name.title()} · {p.name.replace('_', ' ')}": p for p in sorted(directories)}
        label = st.selectbox("Experiment", tuple(choices))
        path = choices[label]
        if path.parent.name == "quick":
            st.info("Smoke-test results verify the workflow. The full studies use five independently trained seeds.")
        elif path.name.endswith("_interim"):
            st.info("Interim results use incomplete training budgets or fewer seeds.")
        frame = pd.read_csv(path / "episodes.csv")
        left, right = st.columns(2)
        with left:
            metric = st.selectbox("Comparison metric", tuple(RESEARCH_METRICS))
        with right:
            supervised = st.selectbox("Study supervision", ("Safety on", "Safety off")) == "Safety on"
        column, unit = RESEARCH_METRICS[metric]
        values = frame[frame["supervised"] == supervised].groupby(["kind", "controller"])[column].mean().unstack()
        if not values.empty:
            values.index = [name.replace("_", " ").title() for name in values.index]
            chart(values, metric + " by scenario type and controller", unit, clock=False, kind="bar")
        fields = ["kwh", "mae", "rmse", "pct_safe", "minutes_outside", "variation", "mode_changes", "fallback", "successful"]
        with st.expander("Episode metric summary"):
            table = frame.groupby(["kind", "supervised", "controller"])[fields].mean().round(3)
            st.dataframe(table, use_container_width=True)
        st.download_button("Download episode metrics", frame.to_csv(index=False), "episode_metrics.csv", "text/csv",
                           on_click="ignore")
    with st.expander("V2 tariff results"):
        summaries = sorted((ROOT / "results/v2").glob("tariff_*/controller_summary.csv"))
        if summaries:
            titles = {p.parent.name.replace("_", " "): p for p in summaries}
            name = st.selectbox("Tariff evaluation results", tuple(titles))
            st.dataframe(pd.read_csv(titles[name]), hide_index=True)
        else:
            st.caption("Completed tariff evaluations will appear here.")
    training_view()
    validation = ROOT / "results/accuracy/boptest_reference/comparison.csv"
    if validation.is_file():
        with st.expander("Numerical accuracy"):
            st.caption("Temperature error against the independent BOPTEST simulation. Horizontal axis shows internal step seconds.")
            data = pd.read_csv(validation).set_index("dt_s").sort_index()
            chart(data[["rmse_c", "max_error_c"]].rename(columns={"rmse_c": "RMSE", "max_error_c": "Maximum error"}),
                  "BOPTEST temperature error by integration step", "°C", clock=False, zero=True)


def clear_simulation():
    st.session_state.pop("simulation_result", None)


def main():
    st.set_page_config(page_title="Thermal Control Lab", layout="wide")
    st.html(f"<style>{(ASSETS / 'dashboard.css').read_text(encoding='utf-8')}</style>")
    hero()
    simulation, research, overview, learning, tariff = st.tabs(
        ["Simulation", "Research results", "Project overview", "RL Learning Lab", "Tariff lab"]
    )
    with simulation, st.container(key="workspace"):
        inspector, stage = st.columns([1, 2.15], gap="medium")
        with inspector, st.container(key="inspector"):
            mode = st.radio("Simulation objective", ("Goal challenge", "24-hour study"),
                            horizontal=True, key="objective", on_change=clear_simulation)
            goal_task = mode == "Goal challenge"
            modes = {"Original goal reward": "legacy", "Time penalty": "time_penalty",
                     "Terminal bonus": "terminal_bonus"}
            reward_mode = modes[st.selectbox("Goal reward", tuple(modes), on_change=clear_simulation)] if goal_task else "legacy"
            inputs(model_options(goal_task, reward_mode), goal_task, reward_mode)
        with stage, st.container(key="preview"):
            if st.session_state.get("simulation_result") is None:
                preview()
            else:
                show_result(st.session_state["simulation_result"])
    result = st.session_state.get("simulation_result")
    with research, st.container(key="research_summary"):
        research_tab(result)
    with learning, st.container(key="rl_learning"):
        if result is not None:
            experiment_summary(result)
        learning_lab(result.traces if result else (), settings()["ppo"])
        with st.expander("Functions in the project"):
            functions = (Plant.advance, TemperatureEnv.step, goal_hold, PPOController.__call__)
            sources = {function.__qualname__: function for function in functions}
            name = st.selectbox("Python function", tuple(sources))
            st.code(getsource(sources[name]), language="python")
        comparison = ROOT / "results/goal_challenge/episodes.csv"
        if comparison.is_file():
            st.subheader("Archived default goal challenge · held-out results")
            st.caption("16 nominal scenarios per safety setting. The PPO column uses the validation-selected checkpoint.")
            wins = pd.read_csv(comparison).groupby(["supervised", "controller"])["goal_reached"].sum().unstack()
            wins.index = ["Safety on" if enabled else "Safety off" for enabled in wins.index]
            st.dataframe(wins, use_container_width=True)
    with tariff:
        tariff_lab()
    with overview, st.container(key="overview_panel"):
        st.header("Can PPO reduce electricity while keeping temperatures within limits?")
        st.write("A configurable single-zone heat balance responds to ambient conditions, internal heat and signed equipment power at five-minute control intervals.")
        st.write("The thermostat uses hysteresis, PID reacts to tracking error, and PPO maps sensor observations to continuous commands. Shared equipment limits apply to all three. Optional supervision overrides commands during measured band breaches or sensor faults.")
        st.write("Electrical energy, temperature tracking, actuator activity and safety are measured on shared scenarios. The simulation uses provisional engineering parameters.")


if __name__ == "__main__":
    main()
