# V3 final results

Final controllers were locked using validation before replaying the frozen holdouts. The archive and final scenarios are distinct. Their before-and-after contrasts describe the two studies. The matched incumbent comparison below uses the same scenarios.

| Target | Metric and final split | Reference | Archived difference [95% CI] | Archived seed range | Final difference [95% CI] | Final seed range | Final scenarios | Holm adjusted p |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | Goal success on test_final_v3 | PID | -48.75 pp [-55.00, -41.25] | -93.75 to +0.00 | -62.50 pp [-73.12, -51.88] | -75.00 to -53.12 | 32 | 1.136e-07 |
| T2 | Cost on randomized_final_v3 | PID | +7.52 [+2.92, +13.03] | +5.20 to +10.41 | +2.84 [+1.21, +4.49] | -0.83 to +9.49 | 32 | 0.1357 |
| T2 | Minutes outside on randomized_final_v3 | PID | +13.81 [+0.11, +33.43] | +0.00 to +51.69 | +3.05 [+0.57, +6.36] | -4.32 to +18.49 | 32 | 1 |
| T2 | Cost on ood_final_v3 | PID | +13.22 [+7.62, +19.85] | +6.87 to +19.85 | +2.57 [-1.79, +8.01] | -1.60 to +9.51 | 40 | 1 |
| T2 | Minutes outside on ood_final_v3 | PID | +27.48 [+14.22, +42.98] | +6.31 to +52.33 | +58.58 [+33.32, +87.25] | +22.49 to +107.87 | 40 | 0.0001531 |
| T3 | Tariff cost on test_final_v3 | PID | -5.08 [-6.55, -3.59] | -6.10 to -3.37 | -3.17 [-4.19, -2.17] | -3.64 to -2.69 | 32 | 4.407e-06 |
| T3 | Tariff cost on test_final_v3 | Oracle MPC | +8.00 [+7.28, +8.62] | +6.97 to +9.71 | +5.72 [+5.30, +6.16] | +5.25 to +6.20 | 32 | 3.586e-08 |
| T4 | Tariff success on robustness_final_v3 | PID | -24.00 pp [-37.33, -11.33] | -30.00 to -10.00 | -10.50 pp [-17.50, -4.50] | -22.50 to +0.00 | 40 | 0.04492 |
| T4 | Tariff cost on robustness_final_v3 | PID | -5.17 [-7.28, -3.24] | -6.47 to -2.38 | +9.24 [+6.24, +12.14] | +1.70 to +11.32 | 40 | 0.0001364 |

Differences are learned policy minus reference. Positive success differences favor the learned policy. Negative cost and comfort-violation differences favor the learned policy. Success differences are in percentage points. Seed ranges are the minimum and maximum differences from the reference. Scenario bootstrap intervals keep the seeds together.

## Target decisions

- **T1 not met.** Goal success was 37.50% for the confirmed policy and 100.00% for PID. On stress scenarios the rates were 27.00% and 100.00%, respectively.
- **T2 not met.** Curriculum PPO cost more than PID and spent longer outside the band on both final plant cohorts. The estimated out-of-distribution cost difference has an interval spanning zero. The increase in minutes outside remained significant after Holm adjustment.
- **T3 not met.** The saving against PID was 9.91% compared with 12.82% in the archive. The premium over true-plant MPC fell from 30.16% to 24.82%. The scenarios and MPC calibration differ across these studies.
- **T4 not met.** Stress tariff success was 72.00% for the learned comfort penalty versus 82.50% for PID. The learned policy cost 9.24 units more per scenario.
- **T5 met.** The algorithm comparison includes 25 full runs at 500,000 transitions per run. Validation selected frozen_ppo_12.
- **T6 not met.** The repository retains the archived smoke and pilot files. [Retention candidates](../results/v3/deletion_candidates.csv) await review.

On the same nominal holdout scenarios and training seeds, the primary policy's cost difference against the archived PPO was -0.37 [-0.62, -0.12] (95% scenario-cluster interval, Holm-adjusted p = 0.6944). The unadjusted bootstrap interval concerns a mean difference. The signed-rank test uses ranks and its p-value accounts for 88 final comparisons. The matched improvement does not clear the adjusted significance threshold.

The confirmation reached the validation threshold in 0 seeds. The final goal test recorded 100 catastrophic learned-policy episodes.

The verification snapshot at 1ff9cbf contains 93 local pytest tests. Its GitHub links identify the platform and Docker jobs. Size reduction remains pending review of the retention candidates.

- [Algorithm and forecast learning curves](../results/v3/algorithms_500000_curves.csv)
- [Algorithm validation per seed](../results/v3/algorithms_500000_validation_per_seed.csv)
- [Robustness cost and comfort frontier](../results/v3/stress_500000_archived_pareto.png)
- [Final per-seed metrics](../results/v3/final/per_seed.csv)
- [Final paired comparisons](../results/v3/final/paired_comparisons.csv)
- [Target evidence](../results/v3/final/target_status.json)
- [Archived paired reference intervals](../results/v3/target_baseline_intervals.csv)
- [Build verification](../results/v3/build_verification.json)
- [Full training run audit](../results/v3/training_audit.csv)
- [Episode ledger and statistics audit](../results/v3/release_audit.json)
- [Dashboard tariff checks](../results/v3/dashboard_tariff_matrix.csv)
- [Notebook execution](../results/v3/notebook_checks.csv)
- [Manual verification checklist](Manual_Verification_Checklist.md)

## Cost and comfort on the final scenarios

Each row averages seed means on the same scenarios with supervision disabled. Costs are in tariff units. A controller that stops early can incur less cost. Consult the completion and comfort outcomes alongside spending.

| Split | Controller | Cost | kWh | Minutes outside | Study success | Tariff success | Catastrophic |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| test_final_v3 | PID | 31.94 | 20.80 | 0.00 | 100.00% | 100.00% | 0.00% |
| test_final_v3 | Thermostat | 34.72 | 22.51 | 0.00 | 100.00% | 100.00% | 0.00% |
| test_final_v3 | Feed-forward PID | 32.81 | 21.33 | 0.00 | 100.00% | 100.00% | 0.00% |
| test_final_v3 | Nominal MPC | 23.09 | 15.25 | 0.00 | 0.00% | 100.00% | 0.00% |
| test_final_v3 | Adaptive MPC | 23.05 | 15.22 | 0.00 | 0.00% | 100.00% | 0.00% |
| test_final_v3 | Oracle MPC | 23.06 | 15.22 | 0.00 | 0.00% | 100.00% | 0.00% |
| test_final_v3 | frozen_ppo_12 | 28.78 | 18.88 | 0.12 | 76.88% | 100.00% | 0.00% |
| test_final_v3 | frozen_ppo_24 | 29.15 | 19.03 | 0.00 | 94.38% | 100.00% | 0.00% |
| test_final_v3 | Archived tariff PPO | 29.15 | 19.03 | 0.00 | 94.38% | 100.00% | 0.00% |
| robustness_final_v3 | PID | 34.07 | 22.41 | 12.05 | 82.50% | 82.50% | 10.00% |
| robustness_final_v3 | Thermostat | 38.07 | 24.83 | 32.34 | 60.00% | 62.50% | 10.00% |
| robustness_final_v3 | Feed-forward PID | 34.69 | 22.81 | 9.85 | 82.50% | 82.50% | 10.00% |
| robustness_final_v3 | Nominal MPC | 22.95 | 15.18 | 25.70 | 0.00% | 65.00% | 10.00% |
| robustness_final_v3 | Adaptive MPC | 22.80 | 15.09 | 23.92 | 0.00% | 70.00% | 10.00% |
| robustness_final_v3 | Oracle MPC | 23.01 | 15.22 | 24.40 | 0.00% | 65.00% | 10.00% |
| robustness_final_v3 | stress_lagrangian | 43.31 | 28.68 | 20.53 | 72.00% | 72.00% | 10.00% |
| randomized_final_v3 | PID | 43.68 | 28.84 | 8.20 | 90.62% | 90.62% | 0.00% |
| randomized_final_v3 | Thermostat | 48.13 | 31.56 | 50.49 | 84.38% | 84.38% | 0.00% |
| randomized_final_v3 | Feed-forward PID | 44.37 | 29.26 | 4.87 | 93.75% | 93.75% | 0.00% |
| randomized_final_v3 | Nominal MPC | 33.18 | 22.24 | 28.83 | 0.00% | 87.50% | 0.00% |
| randomized_final_v3 | Adaptive MPC | 33.38 | 22.35 | 12.78 | 0.00% | 90.62% | 0.00% |
| randomized_final_v3 | Oracle MPC | 33.41 | 22.40 | 6.61 | 0.00% | 93.75% | 0.00% |
| randomized_final_v3 | randomized_curriculum | 46.51 | 30.89 | 11.26 | 77.50% | 90.62% | 0.00% |
| ood_final_v3 | PID | 54.67 | 37.10 | 151.24 | 45.00% | 45.00% | 10.00% |
| ood_final_v3 | Thermostat | 57.87 | 38.77 | 215.10 | 27.50% | 27.50% | 15.00% |
| ood_final_v3 | Feed-forward PID | 54.58 | 36.98 | 147.32 | 47.50% | 47.50% | 10.00% |
| ood_final_v3 | Nominal MPC | 39.51 | 27.44 | 210.69 | 0.00% | 35.00% | 10.00% |
| ood_final_v3 | Adaptive MPC | 39.64 | 27.51 | 172.32 | 0.00% | 37.50% | 10.00% |
| ood_final_v3 | Oracle MPC | 40.04 | 27.80 | 157.54 | 0.00% | 40.00% | 10.00% |
| ood_final_v3 | randomized_curriculum | 57.24 | 38.91 | 209.82 | 27.00% | 32.00% | 10.00% |

## Algorithm and forecast comparison

| Policy | Validation cost [seed range] | Archive cost | Archive cost vs PID [95% CI] | Archive minutes outside | Archive success | Mean training minutes per seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frozen_ppo_0 | 42.10 [41.46, 42.44] | 37.01 | -2.58 [-4.18, -1.04] | 0.00 | 100.0% | 4.9 |
| frozen_ppo_12 | 41.94 [41.49, 42.41] | 33.66 | -5.93 [-7.51, -4.32] | 0.00 | 100.0% | 4.8 |
| frozen_ppo_24 | 42.14 [41.70, 43.18] | 34.51 | -5.08 [-6.55, -3.59] | 0.00 | 100.0% | 5.3 |
| frozen_recurrent | 43.25 [42.52, 43.92] | 35.67 | -3.92 [-4.72, -3.12] | 0.02 | 100.0% | 33.7 |
| frozen_sac_24 | 44.23 [40.22, 48.30] | 38.59 | -1.00 [-2.06, +0.11] | 1.47 | 96.2% | 157.2 |

Validation selected **frozen_ppo_12** for the nominal algorithm comparison. Each policy used 500,000 transitions per seed across 5 seeds. Runtime measures elapsed training and validation through the saved checkpoints. Concurrent workers shared the CPU. Archive outcomes are exploratory. [Per-seed validation](../results/v3/algorithms_500000_validation_per_seed.csv), [per-seed archive outcomes](../results/v3/algorithms_500000_archived_per_seed.csv), [paired tests](../results/v3/algorithms_500000_archived_comparisons.csv), [interrupted runs and recovery](../results/v3/training_interruptions.json).

![Validation performance over training with seed intervals](../results/v3/algorithms_500000_curves.png)
