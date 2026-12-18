# Thermal Control Lab user guide

Launch the V6 research dashboard with `python -m streamlit run app_v6.py`.
The development comparison offers a matching PID rollout for each selected
controller. The sealed results page exposes the separate simulated
supervisor-off and supervisor-on runs. [V6 command guide](V6_Experiments.md)

<!-- v4 -->
## Current V4 study

Select Experiment, a task, a validation scenario and a confirmed seed. Run the controller alongside PID. Study scores a tariff trajectory using the stricter MAE rule. Research results reads the frozen tables. The oracle is diagnostic only.

[Results, limitations and reproduction commands](V4_Results.md). Launch with `python -m streamlit run app_v4.py`. The sections below preserve the archive.
<!-- /v4 -->

Start with `.\.venv\Scripts\python.exe -m streamlit run app_v3.py` from the project folder and open the URL printed by Streamlit. On Linux, run `.venv/bin/python -m streamlit run app_v3.py`.

1. Choose **Goal challenge** to play to the 15-minute temperature goal, or **24-hour study** to replay the archived research objective. Select Thermostat, PID and optionally PPO. Choose a PPO checkpoint by mode and seed. Its label gives full, incomplete or smoke status.
2. Choose an ambient profile and a disturbance. Reuse the seed to replay synthetic drivers. In Goal challenge, set the safe band, a goal band within it, and a consecutive hold time. Defaults are 20–24 °C, 21.8–22.2 °C and 15 minutes. The midpoint of the goal band is the control target. In the 24-hour study, enter a minimum below the target and a maximum above it. Zero capacity can disable one mode. At least one mode must be available.
3. Enable or disable supervision and run the simulation. Every selected controller receives the same case and supervision rule.
4. Compare completion, tracking error and violations before reviewing electricity use. Use the Temperature, Actuation, Electricity and Safety selector to switch metrics. Open **All metrics** to read the numeric summary.
   In the goal challenge, **Safety** also shows the reward for each step and continuous time in the goal band. **All metrics** includes whether the controller reached the goal and its time to win.
5. Hover or tap a chart to inspect the nearest recorded point. With the chart focused, use the arrow keys to move across points and **Home** or **End** to jump. The series chips show or hide each line. Select **Expand** for a larger view. On temperature plots, **Fit data** fits the vertical axis to the visible temperature series. Select **Reset** to show the full range again. Pinch over the plot to zoom around the pointer, then drag the plot to pan. The **+**, **−** and **Reset** buttons and the **+**, **−** and **0** keyboard shortcuts offer the same controls. The interface follows the system's reduced-motion setting.
6. Download the per-interval CSV. Use **Research results** for the active run's metrics, thermal balance and settings export. That tab also provides archived comparisons, learning curves and BOPTEST accuracy. Simulation, Research results and RL Learning Lab display the same active experiment ID.

The app flags changed plant, load and sensing conditions and cases where optimistic capacity bounds exclude the operating band. The latter shows when even an ideal controller cannot keep within limits for part of the episode.


## RL Learning Lab

Choose a concept, episode and decision. The lab loads two short Goal challenge examples and opens the latest experiment by controller, including 24-hour study runs. Use **Play calculation** or **Next step** to reveal the substitution and result. Adjust γ, α or the behavior action where applicable. The equations use recorded temperatures and rewards, with labeled teaching estimates for values and probabilities. **Functions in the project** shows the simulator and controller source.

The saved PPO checkpoint was trained using its original objective. Custom goal bounds and duration are evaluated with the existing policy and frozen normalization. A short hold can complete within a step that began outside the safe band. The winning step still earns +10 total, while the time outside remains in the safety metrics.

## Tariff lab

Choose a frozen, randomized or out-of-distribution case, pick the controllers and enter the three peak price levels. Run the experiment to display temperatures, cost, electricity, comfort and issue-time forecasts. PPO and SAC appear when the corresponding v2 checkpoints are available. The tariff tab states the actual scenario and supervision setting of the displayed run. See the [v2 experiment guide](V2_Experiments.md).

## V3 tariff workspace

Launch `python -m streamlit run app_v3.py` in the project environment.
Open the Tariff Lab, choose a scenario set and tariff schedule, and compare
controllers under the same safety setting. Nominal and adaptive MPC are
available immediately. Recurrent, residual and other learned controllers
appear when their checkpoints are available. Press **Refresh saved controllers**
before choosing controllers to pick up a newly completed training run.
The list stays fixed while you submit an experiment. The smoke checkpoint selector
is intended for pipeline inspection. Tables report study success and tariff
success independently, and the trace can be downloaded as CSV.

Use **Goal challenge** and **Time penalty** to load a V3 confirmation checkpoint.
Select PPO in **Controllers** and choose the training seed under **PPO checkpoint**.
The simulation uses the selected checkpoint's frozen normalization. For an
unsupervised research comparison, turn off the safety checkbox in the relevant
workspace. The tariff workspace uses the validation-selected MPC margins and
labels the true-plant controller as an oracle. Its scenario selector is limited
to development data.

## V3 final results

Open **Research results** and use **Final evaluation** to switch between the
saved goal and tariff cohorts. Expand **Results by training seed and paired
comparisons** to inspect individual policies or download the statistics.
**Training progress on validation cases** shows how cost, outside time and
success evolved during training. The final tables load from saved files.
Selecting a different view never runs another holdout episode.

[Locked V3 holdout results](V3_Final_Results.md) give the target decisions, paired confidence intervals and seed ranges from the frozen holdouts.
