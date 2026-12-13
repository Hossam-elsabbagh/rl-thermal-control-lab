"""V4 local dashboard. Only the archived summaries and development simulations are exposed."""
import json
import pandas as pd
import streamlit as st

from scripts.v4_train import OUT, MODELS, CFG, pool, rollout, design

RESIDUAL = OUT/"residual"
HYBRID = "Constrained GRU-PPO + PID"
ZERO = "Forecast PID without GRU"


def residual_results():
    st.subheader("Independent tariff audit")
    df = pd.read_csv(RESIDUAL/"audit_summary.csv")
    names = {"test":"Nominal","robustness":"Stress","randomized":"Randomized equipment",
             "ood":"Extreme equipment and stress"}
    domain = st.selectbox("Audit family",list(names),format_func=names.get,key="audit_family")
    view = df[df.domain==domain].set_index("method").rename(index={
        "residual":HYBRID,"zero_residual":ZERO,"recurrent":"Earlier Kaggle GRU",
        "v4":"Earlier V4 structured policy"})
    compare = st.selectbox("Compare with",[x for x in view.index if x!=HYBRID],
                          index=list(view.drop(HYBRID).index).index("Earlier Kaggle GRU"),key="reference")
    current, old = view.loc[HYBRID], view.loc[compare]
    st.caption(f"{HYBRID} · Differences relative to {compare} · Supervisor off")
    panels = st.columns(4)
    for panel, metric, caption in zip(panels,["success","study","mae","cost"],
                    ["Tariff success","Study success","Mean absolute error","Mean cost"]):
        diff = current[metric]-old[metric]
        if metric in ("success","study"):
            panel.metric(caption,f"{current[metric]:.2%}",f"{100*diff:+.2f} pp")
        else:
            unit = " °C" if metric=="mae" else ""
            panel.metric(caption,f"{current[metric]:.3f}{unit}",f"{diff:+.3f}{unit}",delta_color="inverse")
    st.caption("A tariff pass requires a complete day with at most 14.4 minutes outside 20–24 °C. "
               "Study also requires MAE ≤ 0.8 °C. Shutdown shortens a day and can lower the bill.")
    if domain=="ood":
        st.info("Training included the extreme equipment family. These rooms are new, but the distribution is familiar.")
    st.dataframe(view[["success","study","cost","kwh","mae","outside","catastrophic","episodes"]]
                 .style.format({"success":"{:.2%}","study":"{:.2%}","catastrophic":"{:.2%}",
                                "cost":"{:.2f}","kwh":"{:.2f}","mae":"{:.3f}","outside":"{:.2f}"}),
                 use_container_width=True)
    st.caption("Outside time is measured in minutes. Oracle MPC uses hidden plant information. "
               "The forecast PID row isolates the inner controller with the learned correction disabled.")
    st.download_button("Download all audit families",df.to_csv(index=False),"audit_summary.csv")


def main():
    st.set_page_config(page_title="Thermal Control Lab · V4",layout="wide")
    st.title("Thermal Control Lab")
    st.caption("V4 · Single-zone simulation · CPU and Kaggle confirmation policies")
    pages = ["Research results","Experiment"]
    if (RESIDUAL/"audit_summary.csv").exists():
        pages.append("GRU-PPO audit")
    page = st.radio("Workspace",pages,horizontal=True,key="area")
    if page=="GRU-PPO audit":
        residual_results()
        return
    selection = json.loads((OUT/"selection.json").read_text())["recipes"]
    if page=="Research results":
        st.subheader("Locked evaluation")
        df = pd.read_csv(OUT/"final/summary.csv")
        domain = st.selectbox("Test family",list(df.family.unique()),key="domain")
        on = st.toggle("Supervision",False)
        view = df[(df.family==domain)&(df.supervised==on)].copy()
        view.loc[view.task=="goal",["cost","study"]] = float("nan")
        view.loc[view.task=="tariff","median_win_minutes"] = float("nan")
        st.dataframe(view[["task","controller","success","catastrophes","median_win_minutes",
                           "cost","kwh","outside","mae","study"]],hide_index=True,use_container_width=True)
        st.caption("Success is a held goal for goal episodes or a completed day with at most 14.4 minutes outside for tariff. Study also requires MAE ≤ 0.8 °C. Compare cost only for equivalent horizons.")
        st.image(str(OUT/"day.png"),caption="Validation B · first scenario and first confirmation seed")
        return
    task = st.radio("Task",["Goal","Study","Tariff"],horizontal=True,key="task")
    kind = "goal" if task=="Goal" else st.selectbox("Policy family",["tariff","cross","stress"],key="family")
    m = json.loads((MODELS/(selection[kind]["confirmed"]+".json")).read_text())
    domain = st.selectbox("Validation A",CFG["evaluation"][kind])
    bank=pool("a",domain)
    case=st.selectbox("Scenario",range(len(bank.cases)),format_func=lambda i:bank.cases[i].identifier)
    seed=st.selectbox("Training seed",m["seeds"])
    baselines=json.loads((OUT/f"{kind}_baselines.json").read_text())
    options=[m["name"],*baselines]
    if task!="Goal" and (RESIDUAL/"gpu/completed.json").exists():
        options.extend([HYBRID,ZERO])
    label=st.selectbox("Controller",options,key="controller")
    if label in (HYBRID,ZERO):
        st.caption("The PID loop acts every five minutes. The GRU adjusts its setpoint every half hour. "
                   "Choose the version without GRU to isolate what the learned adjustment adds.")
    supervised=st.checkbox("Safety supervisor",False)
    if label=="Oracle MPC":
        st.warning("Privileged access to the true simulated equipment. Diagnostic only.")
    if task=="Study":
        st.caption("The selected tariff controller is scored under the stricter study rule on the same continuous trajectory.")
    if st.button("Run experiment",type="primary",key="run"):
        metrics=[]
        traces=[]
        for key in dict.fromkeys([label,"PID"]):
            trace=[]
            if key in (HYBRID,ZERO):
                from scripts.v4_residual import rollout as hybrid_rollout
                from scripts.v4_residual_audit import load
                best=json.loads((RESIDUAL/"gpu/completed.json").read_text())["selected"]
                policy=load(f"confirm_{best}_{seed}") if key==HYBRID else None
                _,result=hybrid_rollout(policy,bank,ids=[case],supervised=supervised,trace=trace)
            else:
                learned=key==m["name"]
                weights=m["theta"][m["seeds"].index(seed)] if learned else baselines[key]["weights"]
                options=dict(horizon=m["horizon"]) if learned else dict(gains=baselines[key]["gains"])
                result=rollout(bank,design(m["name"]),key,weights,ids=[case],supervise=supervised,
                               trace=trace,**options)
            table=pd.DataFrame(trace,columns=["step","Temperature (°C)","Command","Energy (kWh)","Cost","Price"])
            traces.append(table.assign(controller=key))
            metrics.append(dict(controller=key,**{k:result[k][0] for k in ("success","catastrophic","mae","outside","kwh","cost","minutes")}))
            if task=="Study":
                metrics[-1]["success"]=result["study"][0]
            if task=="Goal":
                metrics[-1].pop("cost")
        st.dataframe(pd.DataFrame(metrics),hide_index=True,use_container_width=True)
        t=pd.concat(traces)
        for y in ("Temperature (°C)","Command","Energy (kWh)","Price"):
            st.line_chart(t,x="step",y=y,color="controller",height=320,use_container_width=True)
        st.download_button("Download trajectories",t.to_csv(index=False),"v4_trajectory.csv")


if __name__=="__main__":
    main()
