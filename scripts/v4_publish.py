"""Render the same locked summaries in the report and in the oral defense."""
import json
from pathlib import Path
import pandas as pd

from scripts.v4_data import OUT,ROOT,MODELS,write

FINAL=OUT/"final"


def publish():
    s=pd.read_csv(FINAL/"summary.csv")
    p=pd.read_csv(FINAL/"paired_comparisons.csv")
    plans=json.loads((OUT/"selection.json").read_text())["recipes"]
    targets=json.loads((FINAL/"targets.json").read_text())["targets"]
    summary=[]
    for task,family,recipe in [("goal","test","goal"),("goal","robustness","goal"),
        ("tariff","test","tariff"),("tariff","randomized","cross"),("tariff","ood","cross"),
        ("tariff","robustness","stress")]:
        chosen=plans[recipe]["confirmed"]
        policy=json.loads((MODELS/(chosen+".json")).read_text())
        name=policy["name"]
        frame=s[(s.task==task)&(s.family==family)&~s.supervised].set_index("controller")
        a,b=frame.loc[name],frame.loc["PID"]
        comp=p[(p.task==task)&(p.family==family)&~p.supervised&(p.baseline=="PID")].set_index("metric")
        row=comp.loc["success" if task=="goal" else "cost"]
        summary.append(dict(task=task,family=family,recipe=chosen,success=a.success,pid_success=b.success,
                     shutdowns=int(a.catastrophes),episodes=int(a.episodes),cost=a.cost if task=="tariff" else None,
                     pid_cost=b.cost if task=="tariff" else None,mae=a.mae,outside=a.outside,pid_outside=b.outside,
                     metric=row.name,low=row.low,high=row.high,holm=row.holm,min_seed=row.seed_min,max_seed=row.seed_max,
                     confirmation_seconds=policy["seconds"],steps_min=min(policy["steps"]),steps_max=max(policy["steps"])))
    pd.DataFrame(summary).to_csv(FINAL/"headline.csv",index=False)
    x=s[(s.family=="test")&~s.supervised]
    g=x[x.task=="goal"].set_index("controller")
    t=x[x.task=="tariff"].set_index("controller")
    economics=p[(p.family=="test")&~p.supervised&(p.metric=="cost")].set_index("baseline")
    r=economics.loc["PID"]
    claim=(f"On the new nominal scenarios, residual control won {int(g.loc['residual','success']*g.loc['residual','episodes'])} "
           f"of {int(g.loc['residual','episodes'])} goal trials with a median of {g.loc['residual','median_win_minutes']:.2f} min "
           f"versus {g.loc['PID','median_win_minutes']:.2f} for PID. The separate guarded tariff policy reduced mean cost "
           f"by {-r.percent:.2f}% against PID. Its MAE was {t.loc['guard_ppo','mae']:.3f} °C and "
           f"{100*t.loc['guard_ppo','study']:.2f}% passed the stricter study rule. Cross-plant success still fell short.")
    lines=["# V4 results","",claim,"","Supervision is off. All rows are synthetic. The goal interval is for the mean success difference. "
           "Tariff intervals are for mean cost differences. Both use paired scenario clusters against PID.","",
           "| Task and domain | Success | PID | Shutdowns | Metric | Seed range | 95% difference interval | Holm p | Confirmation seconds |",
           "|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    for a in summary:
        lines.append("| {task} {family} | {success:.2%} | {pid_success:.2%} | {shutdowns}/{episodes} | {metric} | "
                     "{min_seed:.4f} to {max_seed:.4f} | [{low:.4f}, {high:.4f}] | {holm:.3g} | {confirmation_seconds:.2f} |".format(**a))
    lines.extend([""," · ".join(k+(" met" if v else " unmet") for k,v in targets.items()),"",
        "The same confirmed goal policy is evaluated in the first two rows. The cross-plant controller is also shared. "
        "Training times include all seeds of the confirmation recipe and should not be added twice. Cost is recorded until termination. "
        "Aborted episodes can look cheap. Compare them together with shutdown counts and success.",
        "",f"The guarded policy cost {economics.loc['Nominal MPC','percent']:.2f}% more than the nominal shooting MPC. "
        "This new controller uses a short candidate plan search with a terminal energy estimate. It differs from the archived beam search, "
        "so this gap cannot be used as a direct comparison against the older MPC. The oracle uses privileged plant parameters as a reference.",
        "","## Failure analysis","",
        "All learned shutdowns in the stress and OOD tariff suites came from infeasible loads. "
        "On randomized equipment, the buffer policy missed nominal-1540059 under every seed. In OOD it lost a cold start, "
        "a heat pulse and a low-capacity case that PID handled, and rescued two sensor-noise cases. "
        "The policy trades tracking for cost and remains sensitive to disturbance timing. No post-test adjustment was made.",
        "","The paired cost interval, signed rank effect, corrected test, separate comfort report, clocks and full seed table "
        "are in [final](../results/v4/final/). "
        "A degenerate bootstrap interval for identical paired outcomes is not a guarantee on unseen rooms. "
        "The original report counted one too few tariff baselines. The corrected reader checks every expected seed and scenario key "
        "and the original lock and batch hashes. The original failure is preserved in [the log](../results/v4/report_attempt1.txt).",
        "","## Development results","",
        "![Training curves](../results/v4/learning.png)","","![Stress operating points](../results/v4/stress_pareto.png)",
        "","![Validation day](../results/v4/day.png)","",
        "Training curves use pointwise Student intervals across seeds. See [all trials](../results/v4/attempts_per_seed.csv), "
        "[architecture comparison](../results/v4/neural_per_seed.csv), [price mechanism](../results/v4/price_summary.csv) "
        "and [the protocol](V4_Experiments.md). The second validation set is still development evidence.",
        "","## Reproduce","",
        "Use Python 3.11 in the repository root. In PowerShell run","","```powershell",
        "py -3.11 -m venv .venv-v4-replay",r"$p = '.\.venv-v4-replay\Scripts\python.exe'",
        "& $p -m pip install -r requirements-lock.txt","& $p -m pytest -q",
        "& $p -m scripts.v4_reproduce --smoke","& $p -m scripts.v4_report","& $p -m scripts.v4_publish",
        "& $p -m scripts.v4_reproduce --search-in output/reproduction-v4","& $p -m streamlit run app_v4.py","```",
        "","On Linux run","","```bash","python3.11 -m venv .venv-v4-replay","p=.venv-v4-replay/bin/python",
        '"$p" -m pip install -r requirements-lock.txt','"$p" -m pytest -q','"$p" -m scripts.v4_reproduce --smoke',
        '"$p" -m scripts.v4_report','"$p" -m scripts.v4_publish','"$p" -m scripts.v4_reproduce --search-in output/reproduction-v4',
        '"$p" -m streamlit run app_v4.py',"```","",
        "The optional search command requires a new path. It trains on isolated copies of development inputs only. "
        "The public verification and report commands read locked results. Never call the original locked evaluator to reproduce a table. "
        "Use `python -m scripts.v4_baseline` for the archive, `python -m scripts.v4_equivalence` for speed, "
        "`python -m scripts.v4_analysis` for curves and mechanisms and `python -m scripts.v4_dashboard_check` for the app. "
        "For notebooks use `python -m scripts.v4_notebooks` with jupyter-nbconvert and the local rl-thermal-control kernel available.",
        "","## Limits","",
        "The simulator assumes a single well-mixed zone. No physical measurement, mentor approval, independent-machine check "
        "or live Colab execution is claimed. GPU training is a separate development experiment. "
        "The structured controller uses a restricted policy family. Its learned coefficients, initial feedback design and safety logic "
        "all contribute. The study does not isolate the effect of reinforcement learning alone. "
        "The short neural trial measured a fixed budget and cannot establish performance at convergence. "
        "An automated Optuna sweep, asymmetric critic, full privileged distillation and an ensemble were not run."])
    (ROOT/"docs/V4_Results.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    math = """The hidden state includes plant parameters, forcing and hold time. The actor receives observed temperature, validity,
previous input and causal measurements or issued forecasts. Commands are signed fractions of installed power.
For substep length h, T' = T + h[G(A − T) + Q(u) + L]/C. Electrical demand divides heating by efficiency
and cooling magnitude by COP. The batch model matches the scalar substep and fractional boundary accounting.

For goal training Φ = −0.25 max(|T−22|−0.2,0) + 0.15 hold/900. The reward adds Φ'−Φ,
sets terminal Φ' to zero, charges 0.01 per decision, 0.02 for a breach, 0.005 for saturation
and 0.005 times the action change. A win adds 20 and shutdown subtracts 25.
The undiscounted training score subtracts 0.01 per elapsed minute and 2 for an unresolved short rollout.
Goal training caps the screening horizon at 24 decisions. Evaluation allows the full day.
The residual controller limits the adjustment to PI feedback before slew and hardware limits.

Structured PPO samples a parameter vector per episode and clips the likelihood ratio across updates.
The residual and buffer policies use antithetic Gaussian parameter search on paired disturbances.
The dual experiment updates a nonnegative comfort multiplier from time outside relative to 14.4 minutes.
The neural ablation uses GRU state for memory, TD3 twin critics, a DAgger-style expert loss on visited states,
and truncated gradients through the Euler model over 12 decisions. The gradient experiment starts independent
short windows from initial conditions and uses a smooth cost surrogate. Its reported validation uses full days."""
    for file in ["README.md","docs/Technical_Report.md","docs/Mathematical_Background.md","docs/Experimental_Results.md","docs/User_Guide.md"]:
        path=ROOT/file
        previous=path.read_text(encoding="utf8")
        title,body=previous.split("\n",1)
        if "<!-- /v4 -->" in body:
            body=body.split("<!-- /v4 -->",1)[1].lstrip("\n")
        link="docs/V4_Results.md" if file=="README.md" else "V4_Results.md"
        intro=math if "Mathematical" in file else claim
        if "User_Guide" in file:
            intro="Select Experiment, a task, a validation scenario and a confirmed seed. Run the controller alongside PID. Study scores a tariff trajectory using the stricter MAE rule. Research results reads the frozen tables. The oracle is diagnostic only."
        block=("\n<!-- v4 -->\n## Current V4 study\n\n"+intro+"\n\n[Results, limitations and reproduction commands]("+link+"). "
               "Launch with `python -m streamlit run app_v4.py`. The sections below preserve the archive.\n<!-- /v4 -->\n\n")
        path.write_text(title+"\n"+block+body.lstrip("\n"),encoding="utf8")
    q=ROOT/"docs/Oral_Defense.md"
    old=q.read_text(encoding="utf8")
    if "<!-- archived -->" in old:
        old=old.split("<!-- archived -->",1)[1].lstrip()
    qa=f"""# Oral defense · V4

1. **What does the controller optimize?** Goal control minimizes time to a sustained hold. Tariff control minimizes electricity cost under comfort constraints.
2. **What caused reward hacking?** Accumulating the legacy safe reward could outweigh winning. A time charge, zero terminal potential and explicit shutdown penalty remove the waiting bonus.
3. **Why did the old validation result collapse?** An easy small set and noisy initialization favored lucky checkpoints. Screening and confirmation now use separate validation and training seeds.
4. **What improved the goal?** A bounded learned correction to feedback achieved a median of {g.loc['residual','median_win_minutes']:.2f} min. Credit is shared between feedback and learning.
5. **Why PPO and why compare TD3?** Clipped updates suit the structured actor. TD3 had lower short-run cost but lost comfort in the matched development trial. SAC evidence remains archived.
6. **Why a recurrent policy?** The problem is partially observable. A GRU summarizes earlier readings. It did not close the cost gap in the short trial. Discounting matters for long episodes. The neural PPO trial used 0.99 while the structured policy scores a full episode.
7. **Why does tariff success differ from study success?** A controller can stay in the comfort band while exceeding 0.8 °C MAE. The guarded policy passed {100*t.loc['guard_ppo','study']:.2f}% under the stricter rule.
8. **Did price shifting explain the saving?** The saving persisted under flat prices on validation B. Allowing larger tracking errors also reduces energy.
9. **Did we beat MPC fairly?** Cost remained {economics.loc['Nominal MPC','percent']:.2f}% above the tuned nominal planner. The oracle has privileged parameters. The V4 planner differs from the V3 beam search.
10. **What is still unresolved?** Randomized and OOD success fell below PID. Scenario-cluster intervals and Holm corrections account for repeated measurements and multiplicity. External validation is pending.

[Measured evidence and commands](V4_Results.md)

<!-- archived -->
"""
    q.write_text(qa+old,encoding="utf8")


if __name__=="__main__":
    publish()
