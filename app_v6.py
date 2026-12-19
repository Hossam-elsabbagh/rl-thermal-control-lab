"""Pure RL experiments and simulated comparisons on development scenarios."""
import json

import pandas as pd
import streamlit as st
import torch

from pure_v6.data import RESULTS,MODELS,load
from pure_v6.evaluation import evaluate,load_actor
from scripts.comfort_control_v6 import ComfortActor, ComfortConfig
from scripts.guarded_control_v6 import GuardConfig, GuardedActor
from scripts.recovery_control_v6 import RecoveryActor, RecoveryConfig


def results_path(path):
    return RESULTS/path


def release():
    summary=results_path("final/summary.csv")
    if not summary.exists():
        st.info("The sealed evaluation will appear here when available.")
        return
    data=pd.read_csv(summary)
    task=st.selectbox("Task",["goal","tariff"],key="final_task")
    supervised=st.checkbox("Supervisor enabled")
    st.caption("Simulation results. Supervisor off is the primary scientific comparison.")
    data=data[(data.task==task)&(data.supervised==supervised)]
    st.dataframe(data[["family","method","success_mean","study_mean","mae_mean","outside_mean","cost_mean",
                       "kwh_mean","catastrophes","median_win_minutes","episodes"]],hide_index=True)
    st.bar_chart(data,x="family",y="success_mean",color="method",stack=False)
    if task=="tariff":
        st.bar_chart(data,x="family",y="cost_mean",color="method",stack=False)
        st.bar_chart(data,x="family",y="outside_mean",color="method",stack=False)
        file=results_path("final/paired.csv")
        if file.is_file():
            pairs=pd.read_csv(file)
            cost=pairs[(pairs.task=="tariff")&(pairs.supervised==supervised)&(pairs.metric=="cost")].copy()
            cost["savings_pct"]=-cost["percent"]
            st.caption("Positive values are savings for Tier A. Confidence bounds are in simulated tariff units.")
            st.dataframe(cost[["family","baseline","savings_pct","delta","low95","high95","holm"]],
                         hide_index=True)
    st.download_button("Download full result table",summary.read_bytes(),"v6_summary.csv")


def guarded_results():
    path = results_path("delivery/holdout_summary.csv")
    if not path.is_file():
        st.info("The guarded controller comparison will appear after holdout evaluation.")
        return
    st.caption("Fresh simulated holdout. Guarded V6 combines the released policy with feedback control.")
    data = pd.read_csv(path)
    family = st.selectbox("Scenario family", data.family.unique())
    st.dataframe(data[data.family == family].drop(columns="family"), hide_index=True)
    completed = results_path("delivery/holdout_completed_days.csv")
    st.caption("Completed-day costs on scenarios completed by every controller and seed.")
    costs = pd.read_csv(completed)
    st.bar_chart(costs[costs.family == family], x="method", y="cost")
    st.download_button("Download guarded comparison", path.read_bytes(), "v6_guarded_summary.csv")


def recovery_results():
    path = results_path("recovery/summary.csv")
    if not path.is_file():
        st.info("The recovery comparison will appear after holdout evaluation.")
        return
    data = pd.read_csv(path)
    family = st.selectbox("Recovery scenario family", data.family.unique())
    st.caption("Fresh simulated holdout with the same scenarios for Recovery V6, Guarded V6, Pure V6 and PID.")
    st.dataframe(data[data.family == family].drop(columns="family"), hide_index=True)
    costs = pd.read_csv(results_path("recovery/completed_days.csv"))
    paired = costs[(costs.family == family) & (costs.reference == "PID")]
    st.caption("Cost on days completed by PID and every Recovery V6 seed.")
    st.bar_chart(paired, x="method", y="cost")
    st.download_button("Download recovery comparison", path.read_bytes(), "v6_recovery_summary.csv")


def comfort_results(folder="comfort"):
    path = results_path(f"{folder}/summary.csv")
    if not path.is_file():
        st.info("The comfort comparison will appear after holdout evaluation.")
        return
    rows = pd.read_csv(path)
    family = st.selectbox("Comfort scenario family", rows.family.unique())
    st.caption("Fresh simulated scenarios shared by Comfort V6, Recovery V6, Guarded V6, and PID.")
    st.dataframe(rows[rows.family == family].drop(columns="family"), hide_index=True)
    bounds = results_path(f"{folder}/cost_bounds.csv")
    if bounds.is_file():
        st.caption("PID bill acceptance using one-sided 95% upper bounds.")
        st.dataframe(pd.read_csv(bounds), hide_index=True)
    costs = pd.read_csv(results_path(f"{folder}/completed_days.csv"))
    paired = costs[(costs.family == family) & (costs.reference == "PID")]
    st.caption("Cost on days completed by PID and every Comfort V6 seed.")
    st.bar_chart(paired, x="method", y="cost")
    st.download_button("Download comfort comparison", path.read_bytes(), "v6_comfort_summary.csv")


def experiment():
    torch.set_num_threads(1)
    task=st.selectbox("Task",["goal","tariff"],key="development_task")
    outcome=RESULTS/"selection"/f"{task}.json"
    if not outcome.exists():
        st.info("Confirm a recipe to make its weights available here.")
        return
    family=st.selectbox("Development scenario family",["goal_test","goal_robustness"] if task=="goal" else
                        ["test","robustness","randomized","ood"],key="development_family")
    cases=load(family,"b")
    case=st.selectbox("Scenario",list(range(len(cases))),format_func=lambda i:cases[i].identifier,
                      key="development_scenario")
    options = ["Tier A", "PID", "V4 structured"]
    guard_path = results_path("delivery/selection.json")
    recovery_path = results_path("recovery/selection.json")
    comfort_path = results_path("comfort/selection.json")
    if task == "tariff":
        options.extend(["Nominal MPC", "Oracle MPC", "V4 hybrid"])
        if guard_path.is_file():
            options.append("Guarded V6")
        if recovery_path.is_file():
            options.append("Recovery V6")
        if comfort_path.is_file():
            options.append("Comfort V6")
    model = st.selectbox("Controller", options, key="development_controller")
    supervisor=st.checkbox("Supervisor enabled")
    st.caption("This comparison uses validation B. Commands stay inside the simulator.")
    if model=="V4 hybrid":
        st.info("Archived weights and a hand-written control loop with the V6 causal forecast.")
    elif model=="Oracle MPC":
        st.info("Privileged equipment parameters are available to the oracle.")
    elif model == "Guarded V6":
        st.info("The V6 policy supplies a bounded correction to sensor-based feedback.")
    elif model == "Recovery V6":
        st.info("An adaptive temperature estimate supports feedback when sensor readings stick or drop out.")
    elif model == "Comfort V6":
        st.info("Smoothed temperature and predicted drift adjust recovery before approaching the comfort boundary.")
    if st.button("Run paired simulation"):
        reports=[]
        traces=[]
        for label in dict.fromkeys([model,"PID"]):
            args={}
            if label in ("Tier A", "Guarded V6", "Recovery V6", "Comfort V6"):
                best=json.loads(outcome.read_text())["winner"]
                actor,r,seed=load_actor(MODELS/"confirm"/best/"7001.pt")
                if label == "Guarded V6":
                    config = GuardConfig(**json.loads(guard_path.read_text())["config"])
                    actor = GuardedActor(actor, r.forecast, config)
                elif label == "Recovery V6":
                    config = RecoveryConfig(**json.loads(recovery_path.read_text())["config"])
                    actor = RecoveryActor(actor, r.forecast, config)
                elif label == "Comfort V6":
                    config = ComfortConfig(**json.loads(comfort_path.read_text())["config"])
                    actor = ComfortActor(actor, r.forecast, config)
                args=dict(actor=actor,recipe=r,seed=seed)
            elif label=="V4 hybrid":
                args={"seed":7001}
            stats,rows=evaluate([cases[case]],task,label,family.removeprefix("goal_"),
                                supervise=supervisor,trace=True,**args)
            trace=pd.concat(rows,ignore_index=True)
            trace=trace[trace.seed==trace.seed.iloc[0]]
            reports.append(stats.assign(method=label))
            traces.append(trace)
        frame=pd.concat(traces,ignore_index=True)
        frame["hour"]=frame.tick/12
        frame["lower"],frame["upper"]=20,24
        st.dataframe(pd.concat(reports)[["method","success","catastrophic","mae","outside","cost","kwh"]],
                     hide_index=True)
        temperatures=frame[["hour","indoor","method"]]
        unique=temperatures[["hour"]].drop_duplicates()
        boundaries=[unique.assign(indoor=x,method=label)
                    for x,label in ((20,"Lower comfort"),(24,"Upper comfort"))]
        st.line_chart(pd.concat([temperatures,*boundaries]),x="hour",y="indoor",color="method")
        for metric in ("action","energy","price","cost","outside"):
            if metric in frame:
                st.line_chart(frame,x="hour",y=metric,color="method")
        st.download_button("Download both traces",frame.to_csv(index=False),"v6_trace.csv")


def main():
    st.set_page_config(page_title="Thermal Control Lab V6",layout="wide")
    view=st.sidebar.selectbox("Workspace",["Final results","Guarded tariff results","Recovery results","Comfort results","Comfort follow-up","Comfort parity experiment","Development comparison","Training and stress"],
                              key="workspace")
    st.title(view)
    if view=="Final results":
        release()
    elif view == "Guarded tariff results":
        guarded_results()
    elif view == "Recovery results":
        recovery_results()
    elif view == "Comfort results":
        comfort_results()
    elif view == "Comfort follow-up":
        comfort_results("comfort_followup")
    elif view == "Comfort parity experiment":
        comfort_results("comfort_parity")
    elif view=="Development comparison":
        experiment()
    else:
        for file,caption in (("learning_curves.png","Per-seed confirmation curves with pointwise intervals"),
                             ("cost_comfort.png","Simulated cost and comfort by family")):
            path=RESULTS/"diagnostic_figures"/file
            if path.is_file():
                st.image(str(path),caption=caption)
        path=results_path("final/stress.csv")
        if path.exists():
            st.dataframe(pd.read_csv(path),hide_index=True)
        ranked=results_path("selection/tariff_b.csv")
        if ranked.exists():
            st.dataframe(pd.read_csv(ranked),hide_index=True)


if __name__=="__main__":
    main()
