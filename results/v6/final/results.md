# Pure RL V6 results

V6 trained direct Tier A actors using reward and no embedded comparator.
The primary evaluation is simulated with the supervisor disabled. The
secondary supervisor-on evaluation is separately labelled in the data.
The V3 and V4 historical values were measured on different scenarios.

## Archived evidence

The V3 goal policy incurred 100/160 catastrophes on nominal scenarios and 246/360 across nominal and stress combined. The 37.5% nominal goal success
is recomputed separately from the pooled catastrophe statistic.
[Historical aggregates](../baseline_snapshot.json)

## Matched final evaluation

| Task | Family | Controller | Success | Study | Bill | Outside min | Mean MAE °C | Shutdowns |
|---|---|---|---:|---:|---:|---:|---:|---:|
| goal | robustness | PID | 100.00% | 0.00% | 2.683 | 2.04 | 0.459 | 0/80 |
| goal | robustness | Tier A | 99.25% | 0.25% | 2.637 | 3.97 | 0.388 | 0/400 |
| goal | robustness | V4 structured | 98.25% | 0.50% | 3.926 | 3.00 | 0.344 | 0/400 |
| goal | test | PID | 100.00% | 0.00% | 2.289 | 0.00 | 0.368 | 0/80 |
| goal | test | Tier A | 100.00% | 0.00% | 0.770 | 0.00 | 0.184 | 0/400 |
| goal | test | V4 structured | 100.00% | 0.00% | 0.784 | 0.00 | 0.164 | 0/400 |
| tariff | ood | Nominal MPC | 38.75% | 1.25% | 36.005 | 141.75 | 1.648 | 10/80 |
| tariff | ood | Oracle MPC | 42.50% | 2.50% | 36.181 | 146.44 | 1.649 | 10/80 |
| tariff | ood | PID | 57.50% | 56.25% | 47.006 | 94.71 | 0.691 | 10/80 |
| tariff | ood | Tier A | 52.00% | 34.00% | 42.550 | 109.14 | 1.195 | 52/400 |
| tariff | ood | V4 hybrid | 53.25% | 53.25% | 45.205 | 99.06 | 0.797 | 55/400 |
| tariff | ood | V4 structured | 53.75% | 53.75% | 45.183 | 97.97 | 0.762 | 50/400 |
| tariff | randomized | Nominal MPC | 96.25% | 0.00% | 32.301 | 5.71 | 1.281 | 0/80 |
| tariff | randomized | Oracle MPC | 96.25% | 0.00% | 32.342 | 6.23 | 1.272 | 0/80 |
| tariff | randomized | PID | 98.75% | 98.75% | 41.097 | 4.48 | 0.133 | 0/80 |
| tariff | randomized | Tier A | 97.75% | 69.25% | 38.113 | 5.72 | 0.724 | 0/400 |
| tariff | randomized | V4 hybrid | 98.75% | 98.75% | 39.949 | 3.98 | 0.265 | 0/400 |
| tariff | randomized | V4 structured | 98.75% | 98.75% | 40.144 | 4.33 | 0.247 | 0/400 |
| tariff | robustness | Nominal MPC | 60.00% | 0.00% | 25.401 | 35.63 | 1.277 | 8/80 |
| tariff | robustness | Oracle MPC | 66.25% | 1.25% | 25.418 | 27.07 | 1.260 | 8/80 |
| tariff | robustness | PID | 82.50% | 82.50% | 34.264 | 10.91 | 0.265 | 8/80 |
| tariff | robustness | Tier A | 81.25% | 53.50% | 30.883 | 14.52 | 0.844 | 40/400 |
| tariff | robustness | V4 hybrid | 75.00% | 75.00% | 32.709 | 16.67 | 0.386 | 40/400 |
| tariff | robustness | V4 structured | 80.00% | 80.00% | 32.807 | 11.96 | 0.379 | 40/400 |
| tariff | test | Nominal MPC | 100.00% | 0.00% | 24.751 | 0.00 | 1.232 | 0/80 |
| tariff | test | Oracle MPC | 100.00% | 0.00% | 24.721 | 0.00 | 1.234 | 0/80 |
| tariff | test | PID | 100.00% | 100.00% | 33.101 | 0.00 | 0.101 | 0/80 |
| tariff | test | Tier A | 100.00% | 65.50% | 30.024 | 0.00 | 0.758 | 0/400 |
| tariff | test | V4 hybrid | 100.00% | 100.00% | 31.847 | 0.00 | 0.244 | 0/400 |
| tariff | test | V4 structured | 100.00% | 0.00% | 23.383 | 0.00 | 1.381 | 0/400 |

Goal and tariff use different horizons. Do not interpret a goal bill
as a daily tariff estimate. For tariff, early shutdown can shorten billing.
[Completed-day cost comparisons](completed_days.csv)

| Family | Primary comparison | Difference | 95% paired interval | Holm p |
|---|---|---:|---:|---:|
| robustness | goal success | -0.750 pp | [-2.000, +0.000] | 1 |
| test | goal success | +0.000 pp | [+0.000, +0.000] | 1 |
| ood | tariff cost | -4.456 | [-5.507, -3.440] | 2.495e-12 |
| randomized | tariff cost | -2.984 | [-3.644, -2.354] | 3.887e-12 |
| robustness | tariff cost | -3.380 | [-4.134, -2.673] | 1.002e-12 |
| test | tariff cost | -3.077 | [-3.587, -2.546] | 1.002e-12 |

The confidence intervals resample whole scenarios after retaining the
mean over training seeds. They are pointwise. Signed-rank p-values are
Holm adjusted over all paired comparisons. Seed spread is reported separately.
[Full intervals](paired.csv) · [Per-seed outcomes](per_seed.csv) · [Goal times on matched wins](goal_matched_win_times.csv)

## Targets

| Target | Met | Observation |
|---|---|---|
| R1 | Yes | test: 100.00% success, 0 shutdowns, 21.91 versus 86.52 median win minutes |
| R1 | Yes | robustness: 99.25% success, 0 shutdowns, 26.57 versus 84.95 median win minutes |
| R1 | Yes | 5/5 seeds |
| R2 | No | Cost 30.024, PID 33.101, MPC 24.751; outside 0.000 vs PID 0.000 |
| R4 | No | robustness: costs 30.883 vs 34.264, success 81.25% vs 82.50%, outside 14.52 vs 10.91 |
| R3 | No | randomized: costs 38.113 vs 41.097, success 97.75% vs 98.75%, outside 5.72 vs 4.48 |
| R3 | No | ood: costs 42.550 vs 47.006, success 52.00% vs 57.50%, outside 109.14 vs 94.71 |
| R5 | Yes | goal: 5/5 confirmation seeds |
| R5 | Yes | tariff: 5/5 confirmation seeds |
| R6 | Yes | Sealed scenario-paired inference with confidence intervals and all retained seeds |

## Confirmed training

| Task | Selected recipe | Seed | Active steps | Updates | Measured worker seconds |
|---|---|---:|---:|---:|---:|
| goal | goal_wide | 7001 | 1,002,036 | 234 | 226.9 |
| goal | goal_wide | 7003 | 1,000,940 | 252 | 236.3 |
| goal | goal_wide | 7009 | 1,002,421 | 243 | 225.4 |
| goal | goal_wide | 7013 | 1,002,456 | 236 | 140.0 |
| goal | goal_wide | 7019 | 1,001,025 | 235 | 139.6 |
| tariff | tariff_recurrent | 7001 | 20,004,024 | 552 | 1838.3 |
| tariff | tariff_recurrent | 7003 | 20,003,887 | 552 | 1838.5 |
| tariff | tariff_recurrent | 7009 | 20,035,231 | 553 | 1844.2 |
| tariff | tariff_recurrent | 7013 | 20,023,584 | 553 | 1844.4 |
| tariff | tariff_recurrent | 7019 | 20,024,435 | 553 | 1489.9 |

The worker times cover rollout and optimization. Campaign wall time is
recorded separately where available. The complete training and initialization
curves are under [runs](../runs/).

[Tariff mechanism replay](../tariff_mechanism_summary.csv) · [320-trial sensitivity replay](../sensitivity_320.csv) · [Capacity and stress outcomes](capacity_outcomes.csv)

The simulated thermal plant and forecasts are synthetic. The capacity
envelope provides a sufficient certificate of some impossible days.
An inconclusive certificate does not establish that a failure was avoidable.
The reproducibility report records pending external milestones.
