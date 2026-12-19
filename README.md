# Adaptive Temperature Control in Thermodynamic Systems Using Reinforcement Learning

## V6 pure reinforcement learning

V6 trains direct PPO, SAC and TD3 actors on fresh thermal scenarios. The
research dashboard compares the Tier A controller with PID, nominal and
oracle MPC, and archived V4 references. See the
[sealed results](results/v6/final/results.md), [experiment guide](docs/V6_Experiments.md)
and [purity contract](docs/V6_Purity.md).

The V6 dashboard also compares the released tariff policy with **Guarded V6**,
which adds sensor-based feedback and limits the learned correction near the
comfort boundary. The [delivery report](results/v6/delivery/README.md) covers
the fresh holdout, completed-day costs, and remaining deployment limits.

**Recovery V6** extends the tariff comparison with an adaptive temperature
estimate during sensor faults. The [recovery report](results/v6/recovery/README.md)
compares shutdowns, comfort, and PID cost on a separate fresh holdout.

**Comfort V6** adds projected temperature drift and filtered recovery. Its
[comfort report](results/v6/comfort/README.md) compares success, shutdowns,
and completed-day cost with Guarded V6, Recovery V6, and PID.

## Constrained GRU-PPO tariff study

On 320 new simulated days, the hybrid reduced nominal cost by 4.00% versus the
previous Kaggle GRU. Both passed every nominal day. Removing the learned correction
reduced the nominal saving to 3.74%. See the [matched audit and limitations](results/v4/residual/tables.md)
and [reproduction commands](docs/Residual_Protocol.md). The audit is available in
`python -m streamlit run app_v4.py`.

<!-- v4 -->
## Current V4 study

On the new nominal scenarios, residual control won 400 of 400 goal trials with a median of 19.20 min versus 71.66 for PID. The separate guarded tariff policy reduced mean cost by 29.40% against PID. Its MAE was 1.357 °C and 0.00% passed the stricter study rule. Cross-plant success still fell short.

[Results, limitations and reproduction commands](docs/V4_Results.md). Launch with `python -m streamlit run app_v4.py`. The sections below preserve the archive.
<!-- /v4 -->

<!-- v3-results -->
## V3 locked evaluation

On 32 nominal tariff scenarios, **frozen_ppo_12** had a mean cost change of -9.91% versus PID, +24.65% versus nominal MPC and +24.82% versus true-plant MPC. Compared with PID, goal success differed by -62.50 percentage points and stress tariff success by -10.50 points.

[Final results](docs/V3_Final_Results.md) include paired intervals, seed ranges, cost and comfort by controller, and the outcomes of all project targets. These runs used a synthetic single-zone simulator with supervision off. Real equipment has yet to be tested. Earlier studies and development replays are separate from this evaluation.
<!-- /v3-results -->

Can PPO reduce electrical energy use compared with tuned feedback controllers without increasing temperature-limit violations? This university project compares hysteresis, PID and PPO on configurable synthetic single-zone thermal scenarios. The simulation advances for up to 24 hours at five-minute control intervals.

## Install and launch on Windows

Run from the project folder with Python 3.11 and uv installed.

```powershell
uv venv --python 3.11 .venv
uv pip sync --python .venv\Scripts\python.exe requirements-lock.txt
.\.venv\Scripts\python.exe -m streamlit run app_v3.py
```

Open the local URL printed by Streamlit. Select controllers and a scenario, configure sensing and equipment, then run the simulation. PPO loads a saved policy and the corresponding frozen observation statistics. See the [User Guide](docs/User_Guide.md).

## Goal challenge in the original dashboard

<!-- v3-goal -->
For the confirmed V3 policy, select **Goal challenge** and **Time penalty**. A safe waiting step earns -0.01, an unsafe step earns -5, and winning earns +10. The table below describes the original reward.

The dashboard and PPO training CLI default to the goal challenge. The rules use the simulated room temperature throughout each step, including brief excursions between controller decisions.

| Condition | Reward for the step |
| --- | ---: |
| Temperature stays within 20–24 °C, inclusive, and the episode has yet to reach the goal | +1 |
| Temperature goes below 20 °C or above 24 °C at any point in the step | −5 |
| Temperature stays within 21.8–22.2 °C, inclusive, for 15 consecutive simulated minutes | +10 total and the episode ends |

The table shows the default rules. The safe band, nested goal band and hold duration are editable in the dashboard. Leaving the goal band resets the timer. The published 24-hour study uses its own objective and checkpoints, available under **24-hour study** in the dashboard.

Run the goal PPO training with the same 100,000-transition budget and seed as the included run.

```powershell
.\.venv\Scripts\python.exe -m scripts.train --mode quick --variant goal_reward --steps 100000 --workers 8 --seed 11 --resume
```

Across 16 held-out nominal cases the goal checkpoint won 4, PID won 16, and Thermostat won 14, with the same counts under each supervision setting. The [episode results](results/goal_challenge/episodes.csv) and the final notebook contain the comparison.

## Run the notebook in VS Code

Open the RL folder in VS Code with the Microsoft Python and Jupyter extensions. The pinned lock installs the notebook packages with the rest of the project. Register the project kernel after creating or moving the virtual environment.

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name rl-thermal-control --display-name "Python 3.11 (RL Thermal Control)"
```

Open [Final_Project.ipynb](notebooks/Final_Project.ipynb), select **Python 3.11 (RL Thermal Control)** or the project's **.venv** Python environment, then choose **Run All**. This runs the final verification suite across all saved scenarios and writes separate evidence under results/final_notebook. The saved policies are used for replays. [Project_Demo.ipynb](notebooks/Project_Demo.ipynb) remains available for a single validation-case walkthrough.

To repeat the Jupyter-kernel verification from PowerShell, run the command below. Add **--save-outputs** to refresh the displayed results in the notebook.

```powershell
.\.venv\Scripts\python.exe -m scripts.rehearse_notebook --final-project
.\.venv\Scripts\python.exe -m scripts.check_dashboard_matrix
.\.venv\Scripts\python.exe -m scripts.check_goal_experiments
```


## Reproduce

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare
.\.venv\Scripts\python.exe -m scripts.check_env
.\.venv\Scripts\python.exe -m scripts.train --mode quick --variant full_reward --resume
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.experiments --mode quick --study nominal
```

Preparation creates deterministic synthetic splits and validates a grid of baseline settings. The 4,000-transition quick run uses a separate smoke evaluation split. Complete scientific training requires three commands, each with five independent 500,000-transition seeds. They can run in separate shells when CPU and memory permit.

```powershell
.\.venv\Scripts\python.exe -m scripts.train --mode full --variant full_reward --resume
.\.venv\Scripts\python.exe -m scripts.train --mode full --variant no_energy --resume
.\.venv\Scripts\python.exe -m scripts.train --mode full --variant no_variation --resume
```

Repeat a command after interruption to load its last complete checkpoint. `--seed 11` limits it to that seed. Resume preserves the optimizer, observation statistics, cumulative budget and best checkpoint selection. Fresh simulator episodes begin on resume, so continuation is not bitwise identical to an uninterrupted run.

```powershell
.\.venv\Scripts\python.exe -m scripts.experiments --mode full --study nominal
.\.venv\Scripts\python.exe -m scripts.experiments --mode full --study robustness
.\.venv\Scripts\python.exe -m scripts.experiments --mode full --study ablation
.\.venv\Scripts\python.exe -m scripts.benchmark --mode full --seed 11
.\.venv\Scripts\python.exe -m scripts.report
```

To run those studies, generate figures, audit saved episode summaries and benchmark in one command, run `.\.venv\Scripts\python.exe -m scripts.finalize --mode full`.

Study directories contain frozen manifests, episode metrics, paired savings where eligible, per-scenario and per-seed summaries, per-interval traces and figures. A separate interim directory is used when explicitly requesting `--allow-partial`. Run the studies with `--mode quick` for workflow rehearsals after training the corresponding quick variants.

## Structure and methods

- `environment/` implements the proposal's Euler heat balance, equipment-to-electricity conversion, synthetic scenarios, observations, goal and 24-hour study rewards, action limits and independent supervisor.
- `controllers/` implements hysteresis, filtered PID and deterministic inference from persisted PPO.
- `scripts/`, `tests/`, `data/`, `models/`, and `results/` contain the workflow, verification code, synthetic inputs, checkpoints and measured outputs.
- [Project Demo notebook](notebooks/Project_Demo.ipynb) includes repository upload instructions for Colab and can load a saved policy or run quick training.
- [Mathematical Background](docs/Mathematical_Background.md), [Technical Report](docs/Technical_Report.md), [Experimental Results](docs/Experimental_Results.md), [Verification Report](docs/Verification_Report.md) and [Mentor Review](docs/Mentor_Review.md) cover methods, evidence and outstanding review.

The synthetic model omits humidity, phase changes, spatial gradients and equipment transient efficiency. Sensor faults and hidden future disturbances make the observed process partially observable. Plant parameters and success criteria are provisional engineering assumptions.

## Measured results

Across 16 held-out nominal scenarios and five full PPO seeds, mean electricity was 29.46 kWh for the thermostat, 27.49 kWh for PID and 27.37 kWh for PPO. All nominal runs completed without a band violation. Mean paired PPO savings were 10.43% versus the thermostat and 0.47% versus PID, with the same observed outcomes in both supervision settings.

In the sensor-dropout cases, unsupervised PPO had one catastrophic failure and met the success criteria in 2 of 15 runs. Supervision prevented catastrophic failure in those cases and raised success to 5 of 15. All three controllers terminated catastrophically in the deliberately infeasible load cases. See [Experimental Results](docs/Experimental_Results.md) for episode-level savings, robustness, ablation and inference evidence.

## Additional accuracy verification

- [Numerical accuracy, BOPTEST and sensitivity experiments](docs/Accuracy_Validation.md)

## Primary references

- Sutton and Barto, [Reinforcement Learning: An Introduction, 2nd ed.](https://mitpress.mit.edu/9780262039246/reinforcement-learning/)
- Farama, [Gymnasium Env API](https://gymnasium.farama.org/api/env/) and [Create a Custom Environment](https://gymnasium.farama.org/introduction/create_custom_env/)
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- DLR-RM, [Stable-Baselines3 PPO v2.6.0](https://github.com/DLR-RM/stable-baselines3/blob/v2.6.0/docs/modules/ppo.rst)
- [PyTorch 2.6](https://docs.pytorch.org/docs/2.6/), [NumPy 2.2](https://numpy.org/doc/2.2/), [Matplotlib](https://matplotlib.org/stable/), [Streamlit](https://docs.streamlit.io/develop/api-reference) and [Pytest](https://docs.pytest.org/en/stable/)

## V2 reward and tariff experiments

See [the v2 experiment guide](docs/V2_Experiments.md), [measured outputs](results/v2/findings.md), and the [reward diagnosis](results/v2/goal_diagnosis.md). Existing goal and 24-hour results remain available as the frozen baseline. The tariff dashboard uses a separate **Tariff lab** tab.

## V3 experiment branch

The v3 workflow has a frozen-holdout protocol, resumable CPU training,
and a tariff dashboard with nominal and adaptive MPC. The goal confirmation
and plant-oracle ablation are available as development evidence. See
[the experiment protocol and reproduction commands](docs/V3_Experiments.md).
