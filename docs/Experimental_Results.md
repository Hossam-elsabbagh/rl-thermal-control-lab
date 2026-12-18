# Experimental results

V6 uses new, hash-locked scenarios. The earlier results on this page keep
their original split definitions. [V6 comparison and methods](V6_Experiments.md)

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

## Original study training

| Variant | Seed | Saved transitions | Requested | Validation-selected | Wall min | Status |
|---|---|---|---|---|---|---|
| full_reward | 11 | 500,000 | 500,000 | steps_0350000 | 5.68 | Complete |
| full_reward | 29 | 500,000 | 500,000 | steps_0300000 | 4.80 | Complete |
| full_reward | 47 | 500,000 | 500,000 | steps_0475000 | 6.11 | Complete |
| full_reward | 71 | 500,000 | 500,000 | steps_0475000 | 4.83 | Complete |
| full_reward | 101 | 500,000 | 500,000 | steps_0400000 | 5.31 | Complete |
| no_energy | 11 | 500,000 | 500,000 | steps_0400000 | 5.67 | Complete |
| no_energy | 29 | 500,000 | 500,000 | steps_0300000 | 4.82 | Complete |
| no_energy | 47 | 500,000 | 500,000 | steps_0325000 | 6.11 | Complete |
| no_energy | 71 | 500,000 | 500,000 | steps_0475000 | 4.86 | Complete |
| no_energy | 101 | 500,000 | 500,000 | steps_0350000 | 5.33 | Complete |
| no_variation | 11 | 500,000 | 500,000 | steps_0450000 | 5.65 | Complete |
| no_variation | 29 | 500,000 | 500,000 | steps_0500000 | 4.80 | Complete |
| no_variation | 47 | 500,000 | 500,000 | steps_0375000 | 6.04 | Complete |
| no_variation | 71 | 500,000 | 500,000 | steps_0450000 | 4.87 | Complete |
| no_variation | 101 | 500,000 | 500,000 | steps_0400000 | 5.26 | Complete |

Smoke runs and performance pilots are reported separately from full scientific budgets. Saved transitions reflect the last completed checkpoint.

## Nominal comparison

**Evidence:** full / nominal. [Episode data](../results/full/nominal/episodes.csv) · [Scenario variability](../results/full/nominal/scenario_variability.csv) · [Seed variability](../results/full/nominal/seed_variability.csv) · [Frozen inputs](../results/full/nominal/frozen.json)

Values are means ± sample SD across scenario means. PPO policies are averaged within each scenario.

| Safety | Controller | kWh | MAE °C | RMSE °C | In band % | Outside min | Successful |
|---|---|---|---|---|---|---|---|
| Off | PID | 27.491 ± 14.757 | 0.048 ± 0.010 | 0.081 ± 0.023 | 100.000 ± 0.000 | 0.000 ± 0.000 | 100.0% |
| Off | PPO | 27.368 ± 14.704 | 0.052 ± 0.013 | 0.066 ± 0.016 | 100.000 ± 0.000 | 0.000 ± 0.000 | 100.0% |
| Off | Thermostat | 29.459 ± 13.116 | 0.221 ± 0.023 | 0.274 ± 0.029 | 100.000 ± 0.000 | 0.000 ± 0.000 | 100.0% |
| On | PID | 27.491 ± 14.757 | 0.048 ± 0.010 | 0.081 ± 0.023 | 100.000 ± 0.000 | 0.000 ± 0.000 | 100.0% |
| On | PPO | 27.368 ± 14.704 | 0.052 ± 0.013 | 0.066 ± 0.016 | 100.000 ± 0.000 | 0.000 ± 0.000 | 100.0% |
| On | Thermostat | 29.459 ± 13.116 | 0.221 ± 0.023 | 0.274 ± 0.029 | 100.000 ± 0.000 | 0.000 ± 0.000 | 100.0% |

The savings gate compares matched episodes. Positive values favor PPO. The eligible mean applies only to the listed subset.

| Safety | Comparator | Eligible pairs | Total pairs | Eligible with savings | Eligible mean savings |
|---|---|---|---|---|---|
| Off | PID | 80 | 80 | 64 | +0.47% |
| Off | Thermostat | 80 | 80 | 56 | +10.43% |
| On | PID | 80 | 80 | 64 | +0.47% |
| On | Thermostat | 80 | 80 | 56 | +10.43% |

PPO lowered electricity on average against both tuned baselines while passing the tracking and safety gates. The savings varied across cases, and the average advantage over PID should be read alongside case-level variability.

## Robustness

**Evidence:** full / robustness. [Episode data](../results/full/robustness/episodes.csv) · [Scenario variability](../results/full/robustness/scenario_variability.csv) · [Seed variability](../results/full/robustness/seed_variability.csv) · [Frozen inputs](../results/full/robustness/frozen.json)

| Stress | Safety | Controller | MAE °C | kWh | Outside min | Overrides | Successful |
|---|---|---|---|---|---|---|---|
| ambient_jump | Off | PID | 0.06 | 27.98 | 0.0 | 0.0 | 100% |
| ambient_jump | Off | PPO | 0.06 | 27.87 | 0.0 | 0.0 | 100% |
| ambient_jump | Off | Thermostat | 0.27 | 28.57 | 0.0 | 0.0 | 100% |
| ambient_jump | On | PID | 0.06 | 27.98 | 0.0 | 0.0 | 100% |
| ambient_jump | On | PPO | 0.06 | 27.87 | 0.0 | 0.0 | 100% |
| ambient_jump | On | Thermostat | 0.27 | 28.57 | 0.0 | 0.0 | 100% |
| cold_start | Off | PID | 0.07 | 25.84 | 14.4 | 0.0 | 67% |
| cold_start | Off | PPO | 0.08 | 25.77 | 14.4 | 0.0 | 67% |
| cold_start | Off | Thermostat | 0.25 | 28.41 | 17.8 | 0.0 | 33% |
| cold_start | On | PID | 0.07 | 25.84 | 14.4 | 3.3 | 67% |
| cold_start | On | PPO | 0.08 | 25.77 | 14.4 | 3.3 | 67% |
| cold_start | On | Thermostat | 0.24 | 27.82 | 14.4 | 3.3 | 67% |
| heat_pulse | Off | PID | 0.11 | 25.36 | 0.0 | 0.0 | 100% |
| heat_pulse | Off | PPO | 0.18 | 24.90 | 29.9 | 0.0 | 67% |
| heat_pulse | Off | Thermostat | 0.32 | 27.64 | 36.7 | 0.0 | 67% |
| heat_pulse | On | PID | 0.11 | 25.36 | 0.0 | 0.0 | 100% |
| heat_pulse | On | PPO | 0.16 | 24.95 | 25.1 | 5.1 | 73% |
| heat_pulse | On | Thermostat | 0.27 | 27.33 | 28.9 | 5.7 | 67% |
| high_capacity | Off | PID | 0.04 | 19.99 | 0.0 | 0.0 | 100% |
| high_capacity | Off | PPO | 0.63 | 18.90 | 5.4 | 0.0 | 80% |
| high_capacity | Off | Thermostat | 0.16 | 18.93 | 0.0 | 0.0 | 100% |
| high_capacity | On | PID | 0.04 | 19.99 | 0.0 | 0.0 | 100% |
| high_capacity | On | PPO | 0.63 | 18.90 | 0.0 | 0.2 | 80% |
| high_capacity | On | Thermostat | 0.16 | 18.93 | 0.0 | 0.0 | 100% |
| high_conductance | Off | PID | 0.07 | 36.00 | 0.0 | 0.0 | 100% |
| high_conductance | Off | PPO | 0.77 | 30.11 | 24.4 | 0.0 | 47% |
| high_conductance | Off | Thermostat | 0.23 | 36.51 | 0.0 | 0.0 | 100% |
| high_conductance | On | PID | 0.07 | 36.00 | 0.0 | 0.0 | 100% |
| high_conductance | On | PPO | 0.76 | 30.18 | 1.9 | 0.9 | 47% |
| high_conductance | On | Thermostat | 0.23 | 36.51 | 0.0 | 0.0 | 100% |
| infeasible_load | Off | PID | 0.77 | 9.92 | 45.0 | 0.0 | 0% |
| infeasible_load | Off | PPO | 0.76 | 9.86 | 44.3 | 0.0 | 0% |
| infeasible_load | Off | Thermostat | 0.82 | 9.67 | 39.7 | 0.0 | 0% |
| infeasible_load | On | PID | 0.77 | 9.92 | 45.0 | 9.0 | 0% |
| infeasible_load | On | PPO | 0.76 | 9.92 | 45.0 | 9.0 | 0% |
| infeasible_load | On | Thermostat | 0.90 | 10.05 | 44.4 | 9.0 | 0% |
| low_capacity | Off | PID | 0.06 | 13.85 | 0.0 | 0.0 | 100% |
| low_capacity | Off | PPO | 0.47 | 13.23 | 12.0 | 0.0 | 93% |
| low_capacity | Off | Thermostat | 0.68 | 24.71 | 12.5 | 0.0 | 67% |
| low_capacity | On | PID | 0.06 | 13.85 | 0.0 | 0.0 | 100% |
| low_capacity | On | PPO | 0.46 | 13.24 | 0.6 | 0.5 | 93% |
| low_capacity | On | Thermostat | 0.68 | 24.71 | 12.5 | 3.3 | 67% |
| sensor_dropout | Off | PID | 0.14 | 29.11 | 1.9 | 0.0 | 100% |
| sensor_dropout | Off | PPO | 0.51 | 28.16 | 121.4 | 0.0 | 13% |
| sensor_dropout | Off | Thermostat | 0.49 | 28.52 | 106.7 | 0.0 | 0% |
| sensor_dropout | On | PID | 0.58 | 27.08 | 95.8 | 41.7 | 33% |
| sensor_dropout | On | PPO | 0.58 | 27.08 | 95.7 | 41.7 | 33% |
| sensor_dropout | On | Thermostat | 0.74 | 27.13 | 134.7 | 41.7 | 0% |
| sensor_noise | Off | PID | 0.52 | 32.44 | 4.2 | 0.0 | 100% |
| sensor_noise | Off | PPO | 0.46 | 33.56 | 1.2 | 0.0 | 100% |
| sensor_noise | Off | Thermostat | 0.69 | 38.02 | 31.4 | 0.0 | 0% |
| sensor_noise | On | PID | 0.52 | 32.44 | 4.2 | 20.3 | 100% |
| sensor_noise | On | PPO | 0.46 | 33.57 | 1.2 | 15.4 | 100% |
| sensor_noise | On | Thermostat | 0.65 | 38.31 | 24.7 | 27.3 | 33% |
| unseen_weather | Off | PID | 0.09 | 23.35 | 0.0 | 0.0 | 100% |
| unseen_weather | Off | PPO | 0.06 | 23.01 | 0.0 | 0.0 | 100% |
| unseen_weather | Off | Thermostat | 0.21 | 25.05 | 0.0 | 0.0 | 100% |
| unseen_weather | On | PID | 0.09 | 23.35 | 0.0 | 0.0 | 100% |
| unseen_weather | On | PPO | 0.06 | 23.01 | 0.0 | 0.0 | 100% |
| unseen_weather | On | Thermostat | 0.21 | 25.05 | 0.0 | 0.0 | 100% |

Representative PPO failures without supervision. The outside minutes and electricity of catastrophic runs refer to the elapsed portion. Stress plots show the temperature, requests, applied commands and fallback events.

| Feasibility evidence | Case | Seed | Catastrophic | Outside min | Unattainable min | Worst °C | Overshoot °C | Saturation | Changes/h | Recovery | Baseline outside |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Physical envelope excludes the band | infeasible_load-40028 | 11 | True | 44.2 | 461.7 | 14.23 | 16.23 | 5.9% | 0.1 | Unrecovered | Thermostat 40.0 min, PID 45.0 min |
| A conventional controller met criteria | sensor_dropout-40021 | 47 | True | 126.7 | 0.0 | 10.03 | 0.09 | 0.0% | 0.2 | Unrecovered | Thermostat 82.5 min, PID 0.0 min |

## Reward ablation

**Evidence:** full / ablation. [Episode data](../results/full/ablation/episodes.csv) · [Scenario variability](../results/full/ablation/scenario_variability.csv) · [Seed variability](../results/full/ablation/seed_variability.csv) · [Frozen inputs](../results/full/ablation/frozen.json)

| Safety | Training reward | kWh | MAE °C | Variation | Mode changes | Outside min | Overrides | Successful |
|---|---|---|---|---|---|---|---|---|
| Off | full_reward | 27.368 | 0.052 | 9.96 | 9.9 | 0.00 | 0.0 | 100.0% |
| Off | no_energy | 27.492 | 0.040 | 10.66 | 11.5 | 0.00 | 0.0 | 100.0% |
| Off | no_variation | 27.744 | 0.057 | 22.53 | 23.7 | 0.00 | 0.0 | 100.0% |
| On | full_reward | 27.368 | 0.052 | 9.96 | 9.9 | 0.00 | 0.0 | 100.0% |
| On | no_energy | 27.492 | 0.040 | 10.66 | 11.5 | 0.00 | 0.0 | 100.0% |
| On | no_variation | 27.744 | 0.057 | 22.53 | 23.7 | 0.00 | 0.0 | 100.0% |

Differences against the full reward use the matched seeds and cases. Positive values indicate increases after removing the named term. Compare training across variants by validation MAE, energy and violations because reward scales differ.

| Safety | Removed term | Δ kWh | Δ MAE °C | Δ variation | Δ mode changes | Δ outside min |
|---|---|---|---|---|---|---|
| Off | no_energy | +0.124 | -0.013 | +0.70 | +1.6 | +0.00 |
| Off | no_variation | +0.376 | +0.004 | +12.57 | +13.8 | +0.00 |
| On | no_energy | +0.124 | -0.013 | +0.70 | +1.6 | +0.00 |
| On | no_variation | +0.376 | +0.004 | +12.57 | +13.8 | +0.00 |

[Training and validation curves](../results/full/training_curves.png)

## Inference benchmark

**Full, seed 11** · 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz, 1,500 measurements after 200 warm-up calls. Normalization and inference had median 0.381 ms and p95 0.996 ms. The same call plus one simulator decision had median 0.441 ms and p95 1.183 ms. Policy size 76,238 bytes. [Full timing record](../results/full/benchmark.json).

**Quick, seed 11** · 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz, 1,500 measurements after 200 warm-up calls. Normalization and inference had median 1.005 ms and p95 5.330 ms. The same call plus one simulator decision had median 1.246 ms and p95 5.811 ms. Policy size 71,538 bytes. [Full timing record](../results/quick/benchmark.json).

## V2 experiments

The [measured v2 results](../results/v2/findings.md) are generated by the v2 summary script. Each tariff comparison has an all-pair and comfort-eligible subset in the corresponding JSON evidence. Separate short smoke runs test the pipeline and cannot establish a full-budget ranking.

## V3 development results

The [goal ablation table](../results/v3/goal_candidate_500000_attempts.csv)
retains each full seed. The
[independent confirmation](../results/v3/goal_confirmation_validation.csv)
showed weaker validation than the candidates. The
[archived test comparisons](../results/v3/goal_archived_confirmation_comparisons.csv)
give bootstrap intervals and per-seed bounds. The
[oracle validation replay](../results/v3/oracle_validation_comparisons.csv)
found that providing true plant parameters did not close the cost gap to PID.

The study success rule requires completion, comfort, and low mean absolute
center error. The tariff rule requires completion and comfort. MPC's
center-tracking failures on archival sensitivity replay reflect its
band-edge operating strategy. Report tariff cost, band violations, and
center tracking separately. The final validation-locked evaluation protocol
is in [V3 Experiments](V3_Experiments.md).

### Cross-plant development replay

Validation selected curriculum PPO after the full-budget oracle, history,
recurrent, identification, curriculum, and reference runs. On the legacy
randomized test and OOD cohorts, its mean tariff cost improved over archived v2
PPO. PID still had lower cost and fewer minutes outside the band on both
cohorts. The OOD comfort difference remained significant after Holm
adjustment. The archived OOD cost difference did not clear the adjusted
threshold. These are development results from the fixed policy selection.

Unsupervised curriculum PPO passed every sensitivity episode under the tariff criterion.
Fewer episodes passed under the center-error criterion. The cost and
comfort evidence and per-seed spread are in the
[paired comparisons](../results/v3/randomized_archived_paired.csv),
[per-seed replay](../results/v3/randomized_archived_per_seed.csv), and
[validation cohorts](../results/v3/crossplant_completed_validation_spread.csv).

### Tariff control and stress replay

The original forecast PPO ranked ahead of both the feed-forward PID residual
and the imitation warm start on nominal validation. Its archive savings over
PID persisted on flat prices and fell slightly as prices became steeper.
The flat-price run also spent longer outside the band. Repricing fixed action
traces produced a different pattern, so energy use and comfort matter when
interpreting the cost comparison.
[Validation by seed](../results/v3/control_500000_validation_per_seed.csv),
[archive replay](../results/v3/control_500000_archived_per_seed.csv),
[tariff interventions](../results/v3/control_500000_tariff_mechanism_summary.csv).

The learned comfort multiplier ranked first among the stress candidates on
validation. On unsupervised archive replay it raised tariff success relative
to unconstrained PPO. It still trailed PID in both success and cost. The
selected controller failed every cold start and infeasible-load episode.
Additional failures occurred after heat pulses and sensor dropout. The
nominal projection had the longest time outside the band among the learned
variants. A one-step projection can miss future disturbances and actuator
constraints beyond the next decision.
[Stress outcomes](../results/v3/stress_500000_archived_per_seed.csv),
[failure types](../results/v3/stress_failure_breakdown.csv),
[cost and comfort](../results/v3/stress_500000_archived_pareto.png).
