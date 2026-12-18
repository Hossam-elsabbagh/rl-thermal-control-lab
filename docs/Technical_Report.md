# Adaptive Temperature Control in Thermodynamic Systems Using Reinforcement Learning

V6 separates the fully learned policy, measured telemetry, plant constraints
and classical reference controllers. See the
[V6 protocol](V6_Experiments.md) and [purity contract](V6_Purity.md).

<!-- v4 -->
## Current V4 study

On the new nominal scenarios, residual control won 400 of 400 goal trials with a median of 19.20 min versus 71.66 for PID. The separate guarded tariff policy reduced mean cost by 29.40% against PID. Its MAE was 1.357 °C and 0.00% passed the stricter study rule. Cross-plant success still fell short.

[Results, limitations and reproduction commands](V4_Results.md). Launch with `python -m streamlit run app_v4.py`. The sections below preserve the archive.
<!-- /v4 -->

<!-- v3-results -->
## V3 locked evaluation

On 32 nominal tariff scenarios, **frozen_ppo_12** had a mean cost change of -9.91% versus PID, +24.65% versus nominal MPC and +24.82% versus true-plant MPC. Compared with PID, goal success differed by -62.50 percentage points and stress tariff success by -10.50 points.

[Final results](V3_Final_Results.md) include paired intervals, seed ranges, cost and comfort by controller, and the outcomes of all project targets. These runs used a synthetic single-zone simulator with supervision off. Real equipment has yet to be tested. Earlier studies and development replays are separate from this evaluation.
<!-- /v3-results -->

## Original study abstract

This study evaluates an SB3 PPO controller against validation-tuned hysteresis and PID controllers in a configurable synthetic thermal zone. Results are paired by scenario and supervision mode. All nominal runs completed and stayed within the operating band. Mean eligible pairwise PPO savings were 10.43% versus thermostat and 0.47% versus PID across 16 held-out nominal cases and five PPO seeds. Dropout and infeasible-load outcomes exposed substantial limitations. [Experimental Results](Experimental_Results.md) reports the measured outcomes and case-level variability.

## Introduction and problem

A zone takes time to respond to heating and cooling. Ambient forcing and internal gains change over the day. The controller balances accuracy, electrical use and actuator activity under operating temperature and actuator limits. The research question is whether a learned policy reduces electricity relative to competent feedback controllers while controlling limit violations.

## Objectives and related work

Reproduce the proposal's discrete heat balance and reward, validate the simulator, tune credible feedback comparators, train PPO from interaction, and study nominal operation, disturbances and reward sensitivity. Sutton and Barto establish the MDP and return framework. Schulman et al. establish the clipped PPO objective. Gymnasium and Stable-Baselines3 supply the tested environment and training APIs. See [primary references](../README.md#primary-references).

## Model and engineering assumptions

The heat balance, energy equations, MDP, transitions and metric definitions are in [Mathematical Background](Mathematical_Background.md). The single-zone explicit Euler model uses 50-second substeps, with ordinary band breaches and catastrophic termination distinct. The simulator records true integration temperatures, while each controller and the feedback supervisor see the same configured sensor interfaces.

| Parameter | Value and unit | Reason and validation |
|---|---|---|
| Heat capacity | 1.8 MJ/K | Effective lumped thermal mass for an illustrative responsive zone. Mentor and measured plant identification pending. |
| Conductance | 220 W/K | Combines fabric and leakage losses. With nominal capacity, the implied envelope time constant is 2.27 hours. Mentor validation pending. |
| Heating / cooling capacity | 5.5 / 6.2 kW thermal | Can oppose several kilowatts of envelope and internal forcing in nominal cases. Stress intentionally exceeds it. Mentor validation pending. |
| Heating efficiency / cooling COP | 0.98 / 3.2 | Constant illustrative resistance heating efficiency and mechanical cooling COP. Model part-load effects require equipment data. Mentor validation pending. |
| Target / band / catastrophic limits | 22 °C / 20–24 °C / 10–38 °C | Illustrative indoor regulation and broad stop bounds. Mentor validation pending. |
| Command slew | 0.65 per five-minute interval | Constrains adjacent applied commands and delays reversal. Equipment validation pending. |
| Nominal noise and faults | 0.03 °C standard deviation; stress uses noise and a missing interval | Repeatable synthetic sensor model. The supervisor requests idle with unavailable sensing and proportional corrective power after measured band breaches. |

## Environment and conventional controllers

The environment provides a 17-feature observation and scalar signed action. Replayed episodes combine sinusoidal weather, daytime heat and independently seeded sensor residuals. Integration and actuator safety share the same plant for all controllers. Thermal constraints, sensor validation, fallback thresholds and clipping are configurable. The proposed initial reward is implemented without reshaping. Each ablation independently sets exactly one weight to zero.

The thermostat grid tested entry thresholds 0.25, 0.5, 0.8 and 1.2 °C, exit thresholds 0, 0.15 and 0.3 °C below entry, and normalized command magnitude 0.55, 0.8 and 1.0. PID tested proportional gains 0.28, 0.55, 0.9, 1.4 and 2.0 command/°C, integral gains 0.08, 0.25, 0.65 and 1.2 command/(°C·h), and derivative gains 0, 0.025 and 0.08 command·h/°C, with filter constant 0.15 h. The selected thermostat uses entry 0.25 °C, exit 0.15 °C and magnitude 0.8. The selected PID uses gains 0.55, 1.2 and 0.0, with derivative filtering still available for configurable gains. The full search and method are recorded in the validation grid CSV. The ranking lexicographically minimizes incomplete episodes, unsuccessful episodes, out-of-band minutes, MAE and then kWh.

## PPO method

| Setting | Value |
|---|---|
| Backend and policy | CPU, Stable-Baselines3 PPO MlpPolicy, separate actor and value MLPs with 32 × 32 hidden units |
| Independent seeds | 11, 29, 47, 71, 101 for each full reward variant |
| Main training budget | 500,000 per seed, 2,500,000 total |
| Matched ablation budget | 500,000 per seed and variant, 5,000,000 additional transitions |
| Rollout / optimizer batch | 1,000 aggregate transitions / 125 samples |
| Parallel rollouts | Eight serially stepped simulator instances batched for PPO, 125 steps per instance per update |
| Learning rate / epochs | 0.0003 / 5 |
| Discount / GAE lambda | 0.99 / 0.95 |
| Clip / entropy coefficient | 0.2 / 0 |
| Value coefficient / max gradient norm | 0.5 / 0.5 |
| Observation normalization | Running training mean and variance, standardization clipped at 10, frozen for validation and test |
| Reward normalization | Disabled |
| Checkpoint cadence | Every 25,000 aggregate transitions for full runs |
| Selection | Same lexicographic criteria as baselines on eight validation scenarios, with supervision off |

The proposal prescribes the algorithm, continuous action, gamma, independent seed count and initial budget. The other settings are implementation choices. The single-environment quick mode and timing pilots are retained separately from the full batched experiment. The three full variants use identical rollout settings, transition budgets, nominal scenario collections and evaluation cases. Selection precedes held-out inference. PPO updates use original physics and reward, with supervisor off to expose learned policy behavior. All evaluation controllers are tested in both supervision settings.

## Experiments and results

Training draws from 128 saved nominal traces. Eight independent validation traces tune baselines and select checkpoints. Nominal reporting uses 16 held-out traces. Robustness uses three traces each for unseen weather, internal-load pulse, ambient jump, high and low thermal capacity, increased conductance, noise, dropout, cold start and infeasible load. The independent quick and stress smoke seeds exercise the pipeline. Initial smoke API verification also opened the nominal test file to verify replay and output creation before a dedicated smoke split was added. That execution informed no tuning or decisions about model quality. The batching choice was based on timing pilots using training and validation only.

The study output manifest freezes selected paths and hashes, baseline parameters, reward weights and scenario trace hash. Raw results retain all runs, including early catastrophic episodes. [Experimental Results](Experimental_Results.md) gives training status, controller comparisons, ablations, representative failures and measured timing. [Verification Report](Verification_Report.md) records checks and known gaps.

## Discussion, limitations and future work

A controller can consume less because it accepts large errors or terminates early. Restrict energy claims to eligible paired cases and examine overall tracking, variance and failures before drawing a broader conclusion. Scenario and training-seed variability measure different effects. Ablation rewards differ in scale, so compare policies using shared physical metrics. An optimistic reachable temperature envelope under full heating and full cooling identifies times when the band is physically unreachable from the initial condition. For other poor outcomes, inspect sensing, tracking, switching, ramp and peak demand. An envelope intersection alone cannot establish that an entire safe trajectory exists.

The plant omits spatial variation, humidity, phase change, plant identification, and dynamic COP. The observable process has hidden disturbance and noise state. The selected model and operational criteria need actual mentor review. Future work can validate against measured enclosure dynamics and equipment maps, evaluate stronger baselines and adaptive policies, and test forecasting, in-domain robustness and independent new scenarios.

In nominal conditions the PID gap was small. PPO drew less energy in 64 of 80 eligible pairings against PID and 56 of 80 against the thermostat in each supervision condition. The mean of per-episode percentage savings weights each pairing equally, so it can differ from the percentage change between mean kWh values. Sensor dropout caused one unsupervised PPO catastrophe, while unsupervised PID completed successfully in all three dropout scenarios. Supervised PPO avoided the catastrophic stop in the tested dropout cases, with 5 of 15 meeting the success criteria. The deliberately infeasible disturbance caused all controllers to terminate catastrophically.

In the matched nominal ablation, removing the energy penalty increased mean electricity by 0.124 kWh and reduced mean MAE by 0.013 °C. Removing the actuator variation penalty increased mean total command variation by 12.57 and mode changes by 13.8 per episode. All ablation episodes completed in band. These differences apply to the tested reward settings, cases and seeds.

## Conclusion

The launchable lab makes the comparison reproducible and exposes both policy behavior and the effect of supervision. Read the held-out comparisons for the extent to which the data answer the research question.

## V2 architecture

Explicit goal, study and tariff tasks share the same plant and actuator. New goal checkpoints record task and observation schemas and use numeric normalizer data. Tariff PPO and SAC use fixed physical scaling, with no fitted normalizer. The tariff environment and issued forecasts are also used by the tariff baselines. See the [v2 experiment guide](V2_Experiments.md) and [measured results](../results/v2/findings.md).

## V3 development evidence

The experiments retain the single-zone heat-balance simulator and assumed
equipment parameters. The goal confirmation was sensitive to fresh model
initializations. The privileged plant oracle still cost more than PID on
randomized validation. Changing prices also showed an energy-use effect
separate from tariff shifting. The
[v3 protocol](V3_Experiments.md) gives the experiment commands and links
to the paired evidence.
