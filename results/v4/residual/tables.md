# Matched tariff audit

Two Kaggle T4 workers finished 15 runs in 375.4 seconds from worker launch. The frequent recipe won on validation B. 5 of 5 independent training seeds passed all replication tolerances. Early terminations left 73,867,530 active training decisions out of 75,202,560 scheduled positions. Smoke runs are excluded.

The comparison uses 320 fresh synthetic days and 13,120 controller-day observations, including independent training seeds. Supervision was off. Each controller saw the same cases. Cost uses simulated tariff units. A day passes if it finishes without shutdown and spends at most 14.4 minutes outside 20–24 °C. Study adds a mean absolute error of at most 0.8 °C from 22 °C.

![Comparison of cost, tracking and study passes](comparison.png)

The structured policy uses the original V4 family-specific confirmation weights. Without GRU retains the new controller's feedback, forecasts and guard, with zero learned correction. Oracle MPC has privileged information. Extreme cases use new equipment and disturbances drawn from a family included in the new training curriculum.

## Nominal

At least 0 of 80 cases cannot pass even at the heating and cooling limits. At least 0 force shutdown. The hybrid failed 0 runs beyond the proven limit. The bound is necessary only. Failures beyond it still require diagnosis.

| Controller | Cost | kWh | MAE °C | Outside min | Tariff | Study | Shutdown | Study range by seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| New GRU + PID | 31.14 | 20.85 | 0.282 | 0.00 | 100.00% | 100.00% | 0.00% | 100.00%–100.00% |
| Previous GRU | 32.43 | 21.38 | 0.213 | 0.00 | 100.00% | 100.00% | 0.00% | 100.00%–100.00% |
| Previous PPO | 31.99 | 21.10 | 0.297 | 0.00 | 100.00% | 99.75% | 0.00% | 98.75%–100.00% |
| Structured V4 | 23.26 | 15.91 | 1.360 | 0.00 | 100.00% | 0.00% | 0.00% | 0.00%–0.00% |
| Without GRU | 31.22 | 20.92 | 0.281 | 0.00 | 100.00% | 100.00% | 0.00% | — |
| PID | 32.43 | 21.47 | 0.082 | 0.00 | 100.00% | 100.00% | 0.00% | — |
| Feed-forward PID | 33.10 | 21.86 | 0.080 | 0.00 | 100.00% | 100.00% | 0.00% | — |
| Nominal MPC | 22.76 | 15.76 | 1.462 | 0.27 | 100.00% | 0.00% | 0.00% | — |
| Oracle MPC | 22.79 | 15.79 | 1.461 | 0.21 | 100.00% | 0.00% | 0.00% | — |
| Thermostat | 34.96 | 23.11 | 0.214 | 0.00 | 100.00% | 100.00% | 0.00% | — |
| TD3 | 26.83 | 17.57 | 1.665 | 12.90 | 90.25% | 0.00% | 0.00% | 0.00%–0.00% |
| DAgger-style | 28.81 | 18.96 | 0.782 | 0.00 | 100.00% | 56.00% | 0.00% | 27.50%–80.00% |
| BPTT | 28.25 | 18.52 | 0.741 | 0.02 | 100.00% | 61.75% | 0.00% | 35.00%–77.50% |

| New hybrid minus comparator | Bill change | Cost difference [95% CI] | Adjusted p, cost | Study difference in pp [95% CI] | Adjusted p, study |
|---|---:|---:|---:|---:|---:|
| Previous GRU | -4.00% | -1.297 [-1.467, -1.133] | 5.56e-22 | +0.00 [+0.00, +0.00] | 1 |
| Structured V4 | +33.89% | +7.882 [+7.275, +8.514] | 5.56e-22 | +100.00 [+100.00, +100.00] | 5.56e-22 |
| Without GRU | -0.27% | -0.085 [-0.120, -0.053] | 0.0136 | +0.00 [+0.00, +0.00] | 1 |
| PID | -3.98% | -1.292 [-1.505, -1.090] | 1.96e-20 | +0.00 [+0.00, +0.00] | 1 |
| Nominal MPC | +36.83% | +8.382 [+7.715, +9.082] | 5.56e-22 | +100.00 [+100.00, +100.00] | 5.56e-22 |

## Randomized

At least 2 of 80 cases cannot pass even at the heating and cooling limits. At least 0 force shutdown. The hybrid failed 0 runs beyond the proven limit. The bound is necessary only. Failures beyond it still require diagnosis.

| Controller | Cost | kWh | MAE °C | Outside min | Tariff | Study | Shutdown | Study range by seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| New GRU + PID | 40.84 | 27.28 | 0.284 | 4.55 | 97.50% | 97.50% | 0.00% | 97.50%–97.50% |
| Previous GRU | 41.11 | 27.17 | 0.326 | 4.73 | 97.50% | 95.75% | 0.00% | 93.75%–97.50% |
| Previous PPO | 40.56 | 26.81 | 0.389 | 5.51 | 97.00% | 90.50% | 0.00% | 81.25%–96.25% |
| Structured V4 | 41.36 | 27.60 | 0.263 | 5.31 | 97.50% | 97.50% | 0.00% | 97.50%–97.50% |
| Without GRU | 40.91 | 27.33 | 0.285 | 4.53 | 97.50% | 97.50% | 0.00% | — |
| PID | 41.88 | 27.78 | 0.125 | 4.94 | 97.50% | 97.50% | 0.00% | — |
| Feed-forward PID | 43.12 | 28.52 | 0.152 | 4.30 | 97.50% | 97.50% | 0.00% | — |
| Nominal MPC | 33.06 | 22.53 | 1.198 | 6.08 | 97.50% | 0.00% | 0.00% | — |
| Oracle MPC | 33.21 | 22.64 | 1.179 | 5.13 | 97.50% | 0.00% | 0.00% | — |
| Thermostat | 45.40 | 29.87 | 0.346 | 28.69 | 88.75% | 88.75% | 0.00% | — |
| TD3 | 34.29 | 22.60 | 1.727 | 249.65 | 54.00% | 0.00% | 0.00% | 0.00%–0.00% |
| DAgger-style | 36.63 | 24.19 | 0.907 | 52.95 | 84.75% | 48.00% | 0.00% | 26.25%–66.25% |
| BPTT | 35.96 | 23.71 | 0.869 | 57.63 | 82.50% | 53.00% | 0.00% | 31.25%–72.50% |

| New hybrid minus comparator | Bill change | Cost difference [95% CI] | Adjusted p, cost | Study difference in pp [95% CI] | Adjusted p, study |
|---|---:|---:|---:|---:|---:|
| Previous GRU | -0.65% | -0.268 [-0.775, +0.253] | 1 | +1.75 [+0.00, +4.00] | 1 |
| Structured V4 | -1.25% | -0.516 [-0.737, -0.302] | 4.52e-06 | +0.00 [+0.00, +0.00] | 1 |
| Without GRU | -0.17% | -0.069 [-0.103, -0.036] | 0.251 | +0.00 [+0.00, +0.00] | 1 |
| PID | -2.48% | -1.037 [-1.249, -0.842] | 2.85e-16 | +0.00 [+0.00, +0.00] | 1 |
| Nominal MPC | +23.52% | +7.777 [+6.922, +8.675] | 5.56e-22 | +97.50 [+93.75, +100.00] | 1.87e-21 |

## Stress

At least 11 of 80 cases cannot pass even at the heating and cooling limits. At least 8 force shutdown. The hybrid failed 5 runs beyond the proven limit. The bound is necessary only. Failures beyond it still require diagnosis.

| Controller | Cost | kWh | MAE °C | Outside min | Tariff | Study | Shutdown | Study range by seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| New GRU + PID | 33.76 | 22.67 | 0.413 | 14.06 | 85.00% | 85.00% | 10.00% | 85.00%–85.00% |
| Previous GRU | 34.79 | 23.15 | 0.353 | 13.89 | 86.25% | 86.25% | 10.00% | 86.25%–86.25% |
| Previous PPO | 34.35 | 22.88 | 0.436 | 14.63 | 86.00% | 85.50% | 10.00% | 85.00%–86.25% |
| Structured V4 | 34.10 | 22.89 | 0.405 | 15.22 | 82.50% | 82.50% | 10.00% | 82.50%–82.50% |
| Without GRU | 33.80 | 22.71 | 0.412 | 14.07 | 85.00% | 85.00% | 10.00% | — |
| PID | 35.80 | 23.83 | 0.253 | 15.31 | 82.50% | 82.50% | 10.00% | — |
| Feed-forward PID | 36.85 | 24.46 | 0.257 | 13.70 | 86.25% | 86.25% | 10.00% | — |
| Nominal MPC | 27.09 | 18.63 | 1.222 | 23.44 | 73.75% | 5.00% | 10.00% | — |
| Oracle MPC | 27.16 | 18.66 | 1.212 | 21.41 | 77.50% | 3.75% | 10.00% | — |
| Thermostat | 40.84 | 26.82 | 0.542 | 46.24 | 55.00% | 55.00% | 11.25% | — |
| TD3 | 29.73 | 19.55 | 1.764 | 129.69 | 44.50% | 0.00% | 10.00% | 0.00%–0.00% |
| DAgger-style | 30.90 | 20.59 | 0.952 | 36.98 | 69.00% | 36.00% | 10.00% | 15.00%–51.25% |
| BPTT | 30.62 | 20.27 | 0.904 | 35.30 | 69.75% | 43.75% | 10.00% | 16.25%–71.25% |

| New hybrid minus comparator | Bill change | Cost difference [95% CI] | Adjusted p, cost | Study difference in pp [95% CI] | Adjusted p, study |
|---|---:|---:|---:|---:|---:|
| Previous GRU | -2.97% | -1.032 [-1.621, -0.440] | 2.91e-06 | -1.25 [-3.75, +0.00] | 1 |
| Structured V4 | -1.02% | -0.347 [-0.571, -0.148] | 0.306 | +2.50 [+0.00, +6.25] | 1 |
| Without GRU | -0.12% | -0.040 [-0.060, -0.020] | 0.153 | +0.00 [+0.00, +0.00] | 1 |
| PID | -5.70% | -2.041 [-2.918, -1.271] | 6.13e-14 | +2.50 [+0.00, +6.25] | 1 |
| Nominal MPC | +24.58% | +6.661 [+5.966, +7.429] | 5.56e-22 | +80.00 [+71.25, +88.75] | 2.8e-17 |

## Extreme

At least 24 of 80 cases cannot pass even at the heating and cooling limits. At least 9 force shutdown. The hybrid failed 37 runs beyond the proven limit. The bound is necessary only. Failures beyond it still require diagnosis.

| Controller | Cost | kWh | MAE °C | Outside min | Tariff | Study | Shutdown | Study range by seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| New GRU + PID | 46.68 | 30.83 | 0.766 | 90.78 | 60.75% | 60.75% | 11.25% | 60.00%–62.50% |
| Previous GRU | 46.27 | 30.30 | 0.853 | 94.13 | 61.75% | 59.00% | 11.25% | 56.25%–61.25% |
| Previous PPO | 45.74 | 29.96 | 0.886 | 97.33 | 61.00% | 56.75% | 11.25% | 48.75%–61.25% |
| Structured V4 | 47.05 | 30.99 | 0.774 | 95.37 | 57.50% | 57.50% | 11.25% | 57.50%–57.50% |
| Without GRU | 46.73 | 30.89 | 0.766 | 90.60 | 61.25% | 61.25% | 11.25% | — |
| PID | 47.92 | 31.45 | 0.688 | 96.74 | 58.75% | 58.75% | 11.25% | — |
| Feed-forward PID | 49.35 | 32.33 | 0.730 | 89.57 | 60.00% | 60.00% | 11.25% | — |
| Nominal MPC | 37.87 | 25.17 | 1.572 | 121.93 | 45.00% | 1.25% | 11.25% | — |
| Oracle MPC | 38.01 | 25.27 | 1.558 | 111.22 | 53.75% | 1.25% | 11.25% | — |
| Thermostat | 51.52 | 33.92 | 1.146 | 159.07 | 43.75% | 43.75% | 15.00% | — |
| TD3 | 40.50 | 26.16 | 2.016 | 353.59 | 26.00% | 0.00% | 11.25% | 0.00%–0.00% |
| DAgger-style | 41.62 | 27.18 | 1.328 | 156.49 | 52.75% | 32.50% | 11.25% | 25.00%–38.75% |
| BPTT | 41.29 | 26.83 | 1.272 | 151.12 | 51.50% | 35.00% | 11.25% | 22.50%–45.00% |

| New hybrid minus comparator | Bill change | Cost difference [95% CI] | Adjusted p, cost | Study difference in pp [95% CI] | Adjusted p, study |
|---|---:|---:|---:|---:|---:|
| Previous GRU | +0.89% | +0.411 [-0.681, +1.478] | 1 | +1.75 [-2.75, +6.50] | 1 |
| Structured V4 | -0.78% | -0.365 [-0.745, -0.004] | 1 | +3.25 [-1.75, +9.00] | 1 |
| Without GRU | -0.10% | -0.046 [-0.078, -0.011] | 0.0712 | -0.50 [-2.25, +0.75] | 1 |
| PID | -2.59% | -1.242 [-2.326, -0.382] | 0.364 | +2.00 [-4.25, +8.01] | 1 |
| Nominal MPC | +23.26% | +8.809 [+7.416, +10.282] | 5.56e-22 | +59.50 [+48.50, +70.25] | 8.31e-13 |

## Reading the differences

Early shutdown stops billing. See [completed days](completed_days.csv) for the same-day cost comparison excluding every scenario with a shutdown for either method on any seed.

The pointwise intervals use 10,000 paired scenario bootstrap draws after averaging seeds. Holm correction covers all 336 two-sided signed-rank tests. The intervals condition on the fitted models. A difference with a small p-value can still be too small to matter.

[Protocol and commands](../../../docs/Residual_Protocol.md) · [Training](runs.csv) · [Selection](gpu/selection.csv) · [Development A](comparison_a.csv) · [Validation by seed](validation_seeds.csv) · [Confirmation](replication.csv) · [Audit by seed](audit_seeds.csv) · [Paired tests](audit_paired.csv) · [Stress types](audit_stress.csv) · [Physical limits](capacity.csv) · [Evaluation lock](audit/lock.json) · [Earlier Kaggle study](../kaggle/comparison.md)
