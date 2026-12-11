# Measured v2 results

Rebuild with `python -m scripts.v2_summary`.

## Goal test split

Intervals use 10,000 scenario-cluster draws. Time to goal includes winners only.

| Reward | Controller | Safety | Goal success | Minutes to goal | Electricity (kWh) |
|---|---|---|---:|---:|---:|
| Legacy | Thermostat | Off | 87.50% [68.75, 100.00] | 399.86 [261.58, 535.66] | 17.71 [10.51, 25.49] |
| Legacy | Thermostat | On | 87.50% [68.75, 100.00] | 399.86 [260.95, 536.11] | 17.71 [10.75, 25.69] |
| Legacy | PID | Off | 100.00% [100.00, 100.00] | 47.85 [39.48, 56.01] | 1.68 [1.13, 2.25] |
| Legacy | PID | On | 100.00% [100.00, 100.00] | 47.85 [39.61, 55.86] | 1.68 [1.14, 2.25] |
| Legacy | PPO | Off | 25.00% [6.25, 50.00] | 1372.86 [1256.00, 1430.19] | 37.66 [32.42, 43.21] |
| Legacy | PPO | On | 25.00% [6.25, 50.00] | 1372.86 [1263.53, 1435.22] | 37.66 [32.27, 43.27] |
| Fixed | Thermostat | Off | 87.50% [68.75, 100.00] | 399.86 [260.11, 536.17] | 17.71 [10.49, 25.57] |
| Fixed | PID | Off | 100.00% [100.00, 100.00] | 47.85 [39.27, 55.90] | 1.68 [1.12, 2.25] |
| Fixed | PPO | Off | 51.25% [45.00, 58.75] | 29.14 [22.61, 35.53] | 1.93 [1.53, 2.50] |
| Fixed | Thermostat | On | 87.50% [68.75, 100.00] | 399.86 [261.45, 536.23] | 17.71 [10.51, 25.63] |
| Fixed | PID | On | 100.00% [100.00, 100.00] | 47.85 [39.46, 56.12] | 1.68 [1.14, 2.26] |
| Fixed | PPO | On | 58.75% [50.00, 67.50] | 167.88 [83.55, 253.19] | 23.20 [19.15, 27.31] |

Without supervision, 39 of 80 corrected PPO test runs ended catastrophically. Their electricity totals cover only the elapsed episode.
The archived policy used a different transition budget and one seed, so the comparison does not isolate the reward change.

## Validation checkpoint diagnostics

| Variant | Seed | Selected steps | Validation wins | Action standard deviation | Value loss |
|---|---:|---:|---:|---:|---:|
| goal_reward_fixed | 101 | 500000 | 100.0% | 0.03800932690501213 | 0.0012066593626514077 |
| goal_reward_fixed | 11 | 25000 | 25.0% | 1.0028938055038452 | 2765.39404296875 |
| goal_reward_fixed | 29 | 300000 | 100.0% | 0.08778231590986252 | 0.005247391294687986 |
| goal_reward_fixed | 47 | 325000 | 25.0% | 0.5787990093231201 | 314.77301025390625 |
| goal_reward_fixed | 71 | 475000 | 37.5% | 0.28338947892189026 | 271.4867858886719 |
| goal_reward_shaped | 11 | 25000 | 12.5% | 1.009710431098938 | 2563.17919921875 |

The loss and exploration measurements are the nearest recorded values at or before the selected checkpoint. Their association with success is descriptive.
The shaping run is a single-seed, 100,000-transition validation pilot.


## Tariff Frozen 24 Ppo

| Split | Safety | Candidate | Baseline | Subset | Cost saved | 95% CI | Wilcoxon p | Pairs | Conclusion |
|---|---|---|---|---|---:|---|---:|---:|---|
| test | Off | PPO | Thermostat | all | 8.963 | [7.230, 10.705] | 3.052e-05 | 80 | savings |
| test | Off | PPO | Thermostat | eligible | 8.963 | [7.230, 10.705] | 3.052e-05 | 80 | savings |
| test | Off | PPO | PID | all | 5.077 | [3.589, 6.553] | 3.052e-05 | 80 | savings |
| test | Off | PPO | PID | eligible | 5.077 | [3.589, 6.553] | 3.052e-05 | 80 | savings |
| test | Off | PPO | Feed-forward PID | all | 5.973 | [4.387, 7.585] | 3.052e-05 | 80 | savings |
| test | Off | PPO | Feed-forward PID | eligible | 5.973 | [4.387, 7.585] | 3.052e-05 | 80 | savings |
| test | Off | PPO | MPC (known plant) | all | -7.997 | [-8.625, -7.277] | 3.052e-05 | 80 | higher consumption or cost |
| test | Off | PPO | MPC (known plant) | eligible | -7.997 | [-8.625, -7.277] | 3.052e-05 | 80 | higher consumption or cost |
| test | On | PPO | Thermostat | all | 8.963 | [7.230, 10.705] | 3.052e-05 | 80 | savings |
| test | On | PPO | Thermostat | eligible | 8.963 | [7.230, 10.705] | 3.052e-05 | 80 | savings |
| test | On | PPO | PID | all | 5.077 | [3.589, 6.553] | 3.052e-05 | 80 | savings |
| test | On | PPO | PID | eligible | 5.077 | [3.589, 6.553] | 3.052e-05 | 80 | savings |
| test | On | PPO | Feed-forward PID | all | 5.973 | [4.387, 7.585] | 3.052e-05 | 80 | savings |
| test | On | PPO | Feed-forward PID | eligible | 5.973 | [4.387, 7.585] | 3.052e-05 | 80 | savings |
| test | On | PPO | MPC (known plant) | all | -7.942 | [-8.550, -7.237] | 3.052e-05 | 80 | higher consumption or cost |
| test | On | PPO | MPC (known plant) | eligible | -7.942 | [-8.550, -7.237] | 3.052e-05 | 80 | higher consumption or cost |
| robustness | Off | PPO | Thermostat | all | 8.719 | [6.107, 11.579] | 6.147e-08 | 150 | savings |
| robustness | Off | PPO | Thermostat | eligible | 6.673 | [4.444, 9.184] | 6.104e-05 | 57 | savings |
| robustness | Off | PPO | PID | all | 5.169 | [3.238, 7.282] | 5.718e-07 | 150 | savings |
| robustness | Off | PPO | PID | eligible | 5.230 | [3.195, 7.633] | 9.06e-06 | 92 | savings |
| robustness | Off | PPO | Feed-forward PID | all | 5.808 | [3.950, 7.838] | 4.657e-08 | 150 | savings |
| robustness | Off | PPO | Feed-forward PID | eligible | 5.665 | [3.757, 7.977] | 2.384e-06 | 92 | savings |
| robustness | Off | PPO | MPC (known plant) | all | -7.056 | [-7.990, -6.107] | 1.863e-09 | 150 | higher consumption or cost |
| robustness | Off | PPO | MPC (known plant) | eligible | -8.408 | [-9.649, -7.105] | 0.0001221 | 52 | higher consumption or cost |
| robustness | On | PPO | Thermostat | all | 8.460 | [5.932, 11.327] | 1.863e-08 | 150 | savings |
| robustness | On | PPO | Thermostat | eligible | 8.231 | [5.196, 12.212] | 7.629e-06 | 73 | savings |
| robustness | On | PPO | PID | all | 4.927 | [3.103, 6.902] | 8.326e-07 | 150 | savings |
| robustness | On | PPO | PID | eligible | 4.898 | [2.903, 7.286] | 1.335e-05 | 88 | savings |
| robustness | On | PPO | Feed-forward PID | all | 5.777 | [3.962, 7.722] | 6.147e-08 | 150 | savings |
| robustness | On | PPO | Feed-forward PID | eligible | 5.566 | [3.617, 7.917] | 4.768e-06 | 88 | savings |
| robustness | On | PPO | MPC (known plant) | all | -6.948 | [-7.848, -6.049] | 1.863e-09 | 150 | higher consumption or cost |
| robustness | On | PPO | MPC (known plant) | eligible | -7.923 | [-8.888, -6.883] | 3.052e-05 | 65 | higher consumption or cost |

Eligibility for the separate subset: Both complete successfully and candidate outside minutes do not exceed the baseline.
[Controller metrics](tariff_frozen_24_ppo/controller_summary.csv) · [Paired data](tariff_frozen_24_ppo/paired_summary.json)

## Tariff Randomized 24 Ppo

| Split | Safety | Candidate | Baseline | Subset | Cost saved | 95% CI | Wilcoxon p | Pairs | Conclusion |
|---|---|---|---|---|---:|---|---:|---:|---|
| test_v2 | Off | PPO | Thermostat | all | -2.715 | [-4.634, -0.942] | 0.009186 | 80 | higher consumption or cost |
| test_v2 | Off | PPO | Thermostat | eligible | -2.105 | [-4.491, 0.015] | 0.1465 | 60 | no significant difference |
| test_v2 | Off | PPO | PID | all | -7.516 | [-13.027, -2.922] | 0.005157 | 80 | higher consumption or cost |
| test_v2 | Off | PPO | PID | eligible | -7.302 | [-12.838, -2.744] | 0.007629 | 74 | higher consumption or cost |
| test_v2 | Off | PPO | Feed-forward PID | all | -6.867 | [-12.455, -2.148] | 0.03864 | 80 | higher consumption or cost |
| test_v2 | Off | PPO | Feed-forward PID | eligible | -6.652 | [-12.250, -1.973] | 0.03864 | 74 | higher consumption or cost |
| test_v2 | Off | PPO | MPC (known plant) | all | -18.878 | [-24.515, -13.994] | 3.052e-05 | 80 | higher consumption or cost |
| test_v2 | Off | PPO | MPC (known plant) | eligible | -18.070 | [-23.844, -13.186] | 6.104e-05 | 69 | higher consumption or cost |
| test_v2 | On | PPO | Thermostat | all | -3.135 | [-5.205, -1.242] | 0.006287 | 80 | higher consumption or cost |
| test_v2 | On | PPO | Thermostat | eligible | -2.455 | [-4.738, -0.352] | 0.07849 | 65 | higher consumption or cost |
| test_v2 | On | PPO | PID | all | -7.447 | [-12.901, -2.934] | 0.005157 | 80 | higher consumption or cost |
| test_v2 | On | PPO | PID | eligible | -6.604 | [-12.423, -1.973] | 0.01508 | 69 | higher consumption or cost |
| test_v2 | On | PPO | Feed-forward PID | all | -6.804 | [-12.311, -2.156] | 0.03864 | 80 | higher consumption or cost |
| test_v2 | On | PPO | Feed-forward PID | eligible | -5.936 | [-11.828, -1.159] | 0.073 | 69 | higher consumption or cost |
| test_v2 | On | PPO | MPC (known plant) | all | -18.715 | [-24.211, -13.955] | 3.052e-05 | 80 | higher consumption or cost |
| test_v2 | On | PPO | MPC (known plant) | eligible | -18.006 | [-23.724, -13.169] | 6.104e-05 | 69 | higher consumption or cost |
| test_ood | Off | PPO | Thermostat | all | -7.283 | [-12.374, -2.914] | 0.0009518 | 150 | higher consumption or cost |
| test_ood | Off | PPO | Thermostat | eligible | -2.270 | [-6.819, 3.198] | 0.2061 | 45 | no significant difference |
| test_ood | Off | PPO | PID | all | -13.218 | [-19.851, -7.619] | 9.22e-06 | 150 | higher consumption or cost |
| test_ood | Off | PPO | PID | eligible | -12.193 | [-20.396, -5.498] | 0.0005798 | 66 | higher consumption or cost |
| test_ood | Off | PPO | Feed-forward PID | all | -13.007 | [-19.619, -7.479] | 5.145e-06 | 150 | higher consumption or cost |
| test_ood | Off | PPO | Feed-forward PID | eligible | -13.157 | [-21.280, -6.388] | 0.0003815 | 67 | higher consumption or cost |
| test_ood | Off | PPO | MPC (known plant) | all | -26.815 | [-34.015, -20.248] | 1.863e-09 | 150 | higher consumption or cost |
| test_ood | Off | PPO | MPC (known plant) | eligible | -34.420 | [-44.441, -25.168] | 0.0002441 | 44 | higher consumption or cost |
| test_ood | On | PPO | Thermostat | all | -4.049 | [-7.913, -0.393] | 0.03272 | 150 | higher consumption or cost |
| test_ood | On | PPO | Thermostat | eligible | -5.082 | [-11.377, 0.988] | 0.06812 | 55 | no significant difference |
| test_ood | On | PPO | PID | all | -13.346 | [-19.896, -7.883] | 1.419e-06 | 150 | higher consumption or cost |
| test_ood | On | PPO | PID | eligible | -12.845 | [-21.025, -6.160] | 0.0005798 | 66 | higher consumption or cost |
| test_ood | On | PPO | Feed-forward PID | all | -13.047 | [-19.609, -7.640] | 2.349e-06 | 150 | higher consumption or cost |
| test_ood | On | PPO | Feed-forward PID | eligible | -12.453 | [-20.646, -5.854] | 0.0005798 | 66 | higher consumption or cost |
| test_ood | On | PPO | MPC (known plant) | all | -26.364 | [-33.441, -19.896] | 1.863e-09 | 150 | higher consumption or cost |
| test_ood | On | PPO | MPC (known plant) | eligible | -30.997 | [-39.977, -23.343] | 3.052e-05 | 65 | higher consumption or cost |

Eligibility for the separate subset: Both complete successfully and candidate outside minutes do not exceed the baseline.
[Controller metrics](tariff_randomized_24_ppo/controller_summary.csv) · [Paired data](tariff_randomized_24_ppo/paired_summary.json)

## Tariff Smoke

| Split | Safety | Candidate | Baseline | Subset | Cost saved | 95% CI | Wilcoxon p | Pairs | Conclusion |
|---|---|---|---|---|---:|---|---:|---:|---|
| test | Off | PPO | Thermostat | all | 30.435 | [22.563, 38.307] | 0.5 | 2 | savings |
| test | Off | PPO | Thermostat | eligible | — | — | — | 0 | No eligible pairs |
| test | Off | PPO | PID | all | 24.979 | [14.135, 35.823] | 0.5 | 2 | savings |
| test | Off | PPO | PID | eligible | — | — | — | 0 | No eligible pairs |
| test | Off | PPO | Feed-forward PID | all | 25.799 | [14.644, 36.954] | 0.5 | 2 | savings |
| test | Off | PPO | Feed-forward PID | eligible | — | — | — | 0 | No eligible pairs |
| test | Off | PPO | MPC (known plant) | all | 11.317 | [4.527, 18.107] | 0.5 | 2 | savings |
| test | Off | PPO | MPC (known plant) | eligible | — | — | — | 0 | No eligible pairs |
| test | On | PPO | Thermostat | all | 15.115 | [13.334, 16.896] | 0.5 | 2 | savings |
| test | On | PPO | Thermostat | eligible | — | — | — | 0 | No eligible pairs |
| test | On | PPO | PID | all | 9.658 | [4.906, 14.411] | 0.5 | 2 | savings |
| test | On | PPO | PID | eligible | — | — | — | 0 | No eligible pairs |
| test | On | PPO | Feed-forward PID | all | 10.479 | [5.415, 15.543] | 0.5 | 2 | savings |
| test | On | PPO | Feed-forward PID | eligible | — | — | — | 0 | No eligible pairs |
| test | On | PPO | MPC (known plant) | all | -4.003 | [-4.702, -3.304] | 0.5 | 2 | higher consumption or cost |
| test | On | PPO | MPC (known plant) | eligible | — | — | — | 0 | No eligible pairs |
| robustness | Off | PPO | Thermostat | all | 20.144 | [17.665, 22.623] | 0.5 | 2 | savings |
| robustness | Off | PPO | Thermostat | eligible | — | — | — | 0 | No eligible pairs |
| robustness | Off | PPO | PID | all | 15.961 | [14.359, 17.563] | 0.5 | 2 | savings |
| robustness | Off | PPO | PID | eligible | — | — | — | 0 | No eligible pairs |
| robustness | Off | PPO | Feed-forward PID | all | 16.200 | [14.499, 17.900] | 0.5 | 2 | savings |
| robustness | Off | PPO | Feed-forward PID | eligible | — | — | — | 0 | No eligible pairs |
| robustness | Off | PPO | MPC (known plant) | all | 5.501 | [-0.033, 11.035] | 1 | 2 | no significant difference |
| robustness | Off | PPO | MPC (known plant) | eligible | — | — | — | 0 | No eligible pairs |
| robustness | On | PPO | Thermostat | all | 9.381 | [8.120, 10.642] | 0.5 | 2 | savings |
| robustness | On | PPO | Thermostat | eligible | — | — | — | 0 | No eligible pairs |
| robustness | On | PPO | PID | all | 5.197 | [3.059, 7.335] | 0.5 | 2 | savings |
| robustness | On | PPO | PID | eligible | — | — | — | 0 | No eligible pairs |
| robustness | On | PPO | Feed-forward PID | all | 5.437 | [3.397, 7.476] | 0.5 | 2 | savings |
| robustness | On | PPO | Feed-forward PID | eligible | — | — | — | 0 | No eligible pairs |
| robustness | On | PPO | MPC (known plant) | all | -5.199 | [-7.057, -3.341] | 0.5 | 2 | higher consumption or cost |
| robustness | On | PPO | MPC (known plant) | eligible | — | — | — | 0 | No eligible pairs |

Eligibility for the separate subset: Both complete successfully and candidate outside minutes do not exceed the baseline.
[Controller metrics](tariff_smoke/controller_summary.csv) · [Paired data](tariff_smoke/paired_summary.json)

## Tariff Smoke Frozen 12 Ppo

| Split | Safety | Candidate | Baseline | Subset | Cost saved | 95% CI | Wilcoxon p | Pairs | Conclusion |
|---|---|---|---|---|---:|---|---:|---:|---|
| test | Off | PPO | Thermostat | all | 26.419 | [19.692, 33.145] | 0.5 | 2 | savings |
| test | Off | PPO | Thermostat | eligible | — | — | — | 0 | No eligible pairs |
| test | Off | PPO | PID | all | 20.962 | [11.264, 30.660] | 0.5 | 2 | savings |
| test | Off | PPO | PID | eligible | — | — | — | 0 | No eligible pairs |
| test | Off | PPO | Feed-forward PID | all | 21.783 | [11.774, 31.792] | 0.5 | 2 | savings |
| test | Off | PPO | Feed-forward PID | eligible | — | — | — | 0 | No eligible pairs |
| test | Off | PPO | MPC (known plant) | all | 7.300 | [1.657, 12.944] | 0.5 | 2 | savings |
| test | Off | PPO | MPC (known plant) | eligible | — | — | — | 0 | No eligible pairs |
| test | On | PPO | Thermostat | all | 14.455 | [13.057, 15.854] | 0.5 | 2 | savings |
| test | On | PPO | Thermostat | eligible | — | — | — | 0 | No eligible pairs |
| test | On | PPO | PID | all | 8.999 | [4.629, 13.369] | 0.5 | 2 | savings |
| test | On | PPO | PID | eligible | — | — | — | 0 | No eligible pairs |
| test | On | PPO | Feed-forward PID | all | 9.819 | [5.138, 14.501] | 0.5 | 2 | savings |
| test | On | PPO | Feed-forward PID | eligible | — | — | — | 0 | No eligible pairs |
| test | On | PPO | MPC (known plant) | all | -4.663 | [-4.979, -4.346] | 0.5 | 2 | higher consumption or cost |
| test | On | PPO | MPC (known plant) | eligible | — | — | — | 0 | No eligible pairs |
| robustness | Off | PPO | Thermostat | all | 18.200 | [15.807, 20.594] | 0.5 | 2 | savings |
| robustness | Off | PPO | Thermostat | eligible | — | — | — | 0 | No eligible pairs |
| robustness | Off | PPO | PID | all | 14.017 | [12.500, 15.534] | 0.5 | 2 | savings |
| robustness | Off | PPO | PID | eligible | — | — | — | 0 | No eligible pairs |
| robustness | Off | PPO | Feed-forward PID | all | 14.256 | [12.641, 15.871] | 0.5 | 2 | savings |
| robustness | Off | PPO | Feed-forward PID | eligible | — | — | — | 0 | No eligible pairs |
| robustness | Off | PPO | MPC (known plant) | all | 3.557 | [-1.892, 9.006] | 1 | 2 | no significant difference |
| robustness | Off | PPO | MPC (known plant) | eligible | — | — | — | 0 | No eligible pairs |
| robustness | On | PPO | Thermostat | all | 8.805 | [7.372, 10.238] | 0.5 | 2 | savings |
| robustness | On | PPO | Thermostat | eligible | — | — | — | 0 | No eligible pairs |
| robustness | On | PPO | PID | all | 4.622 | [2.312, 6.932] | 0.5 | 2 | savings |
| robustness | On | PPO | PID | eligible | — | — | — | 0 | No eligible pairs |
| robustness | On | PPO | Feed-forward PID | all | 4.861 | [2.649, 7.073] | 0.5 | 2 | savings |
| robustness | On | PPO | Feed-forward PID | eligible | — | — | — | 0 | No eligible pairs |
| robustness | On | PPO | MPC (known plant) | all | -5.774 | [-7.460, -4.088] | 0.5 | 2 | higher consumption or cost |
| robustness | On | PPO | MPC (known plant) | eligible | — | — | — | 0 | No eligible pairs |

Eligibility for the separate subset: Both complete successfully and candidate outside minutes do not exceed the baseline.
[Controller metrics](tariff_smoke_frozen_12_ppo/controller_summary.csv) · [Paired data](tariff_smoke_frozen_12_ppo/paired_summary.json)

## Tariff Smoke Frozen 24 Ppo Sac

| Split | Safety | Candidate | Baseline | Subset | Cost saved | 95% CI | Wilcoxon p | Pairs | Conclusion |
|---|---|---|---|---|---:|---|---:|---:|---|
| test | Off | PPO | Thermostat | all | 30.435 | [22.563, 38.307] | 0.5 | 2 | savings |
| test | Off | PPO | Thermostat | eligible | — | — | — | 0 | No eligible pairs |
| test | Off | SAC | Thermostat | all | -18.849 | [-31.925, -5.773] | 0.5 | 2 | higher consumption or cost |
| test | Off | SAC | Thermostat | eligible | — | — | — | 0 | No eligible pairs |
| test | Off | PPO | PID | all | 24.979 | [14.135, 35.823] | 0.5 | 2 | savings |
| test | Off | PPO | PID | eligible | — | — | — | 0 | No eligible pairs |
| test | Off | SAC | PID | all | -24.306 | [-34.410, -14.201] | 0.5 | 2 | higher consumption or cost |
| test | Off | SAC | PID | eligible | — | — | — | 0 | No eligible pairs |
| test | Off | PPO | Feed-forward PID | all | 25.799 | [14.644, 36.954] | 0.5 | 2 | savings |
| test | Off | PPO | Feed-forward PID | eligible | — | — | — | 0 | No eligible pairs |
| test | Off | SAC | Feed-forward PID | all | -23.485 | [-33.278, -13.692] | 0.5 | 2 | higher consumption or cost |
| test | Off | SAC | Feed-forward PID | eligible | — | — | — | 0 | No eligible pairs |
| test | Off | PPO | MPC (known plant) | all | 11.317 | [4.527, 18.107] | 0.5 | 2 | savings |
| test | Off | PPO | MPC (known plant) | eligible | — | — | — | 0 | No eligible pairs |
| test | Off | SAC | MPC (known plant) | all | -37.967 | [-52.126, -23.809] | 0.5 | 2 | higher consumption or cost |
| test | Off | SAC | MPC (known plant) | eligible | — | — | — | 0 | No eligible pairs |
| test | On | PPO | Thermostat | all | 15.115 | [13.334, 16.896] | 0.5 | 2 | savings |
| test | On | PPO | Thermostat | eligible | — | — | — | 0 | No eligible pairs |
| test | On | SAC | Thermostat | all | -13.396 | [-15.497, -11.295] | 0.5 | 2 | higher consumption or cost |
| test | On | SAC | Thermostat | eligible | — | — | — | 0 | No eligible pairs |
| test | On | PPO | PID | all | 9.658 | [4.906, 14.411] | 0.5 | 2 | savings |
| test | On | PPO | PID | eligible | — | — | — | 0 | No eligible pairs |
| test | On | SAC | PID | all | -18.853 | [-19.723, -17.982] | 0.5 | 2 | higher consumption or cost |
| test | On | SAC | PID | eligible | — | — | — | 0 | No eligible pairs |
| test | On | PPO | Feed-forward PID | all | 10.479 | [5.415, 15.543] | 0.5 | 2 | savings |
| test | On | PPO | Feed-forward PID | eligible | — | — | — | 0 | No eligible pairs |
| test | On | SAC | Feed-forward PID | all | -18.032 | [-19.214, -16.850] | 0.5 | 2 | higher consumption or cost |
| test | On | SAC | Feed-forward PID | eligible | — | — | — | 0 | No eligible pairs |
| test | On | PPO | MPC (known plant) | all | -4.003 | [-4.702, -3.304] | 0.5 | 2 | higher consumption or cost |
| test | On | PPO | MPC (known plant) | eligible | — | — | — | 0 | No eligible pairs |
| test | On | SAC | MPC (known plant) | all | -32.514 | [-35.697, -29.331] | 0.5 | 2 | higher consumption or cost |
| test | On | SAC | MPC (known plant) | eligible | — | — | — | 0 | No eligible pairs |
| robustness | Off | PPO | Thermostat | all | 20.144 | [17.665, 22.623] | 0.5 | 2 | savings |
| robustness | Off | PPO | Thermostat | eligible | — | — | — | 0 | No eligible pairs |
| robustness | Off | SAC | Thermostat | all | -10.352 | [-15.968, -4.735] | 0.5 | 2 | higher consumption or cost |
| robustness | Off | SAC | Thermostat | eligible | — | — | — | 0 | No eligible pairs |
| robustness | Off | PPO | PID | all | 15.961 | [14.359, 17.563] | 0.5 | 2 | savings |
| robustness | Off | PPO | PID | eligible | — | — | — | 0 | No eligible pairs |
| robustness | Off | SAC | PID | all | -14.535 | [-19.275, -9.795] | 0.5 | 2 | higher consumption or cost |
| robustness | Off | SAC | PID | eligible | — | — | — | 0 | No eligible pairs |
| robustness | Off | PPO | Feed-forward PID | all | 16.200 | [14.499, 17.900] | 0.5 | 2 | savings |
| robustness | Off | PPO | Feed-forward PID | eligible | — | — | — | 0 | No eligible pairs |
| robustness | Off | SAC | Feed-forward PID | all | -14.296 | [-19.134, -9.458] | 0.5 | 2 | higher consumption or cost |
| robustness | Off | SAC | Feed-forward PID | eligible | — | — | — | 0 | No eligible pairs |
| robustness | Off | PPO | MPC (known plant) | all | 5.501 | [-0.033, 11.035] | 1 | 2 | no significant difference |
| robustness | Off | PPO | MPC (known plant) | eligible | — | — | — | 0 | No eligible pairs |
| robustness | Off | SAC | MPC (known plant) | all | -24.995 | [-33.667, -16.323] | 0.5 | 2 | higher consumption or cost |
| robustness | Off | SAC | MPC (known plant) | eligible | — | — | — | 0 | No eligible pairs |
| robustness | On | PPO | Thermostat | all | 9.381 | [8.120, 10.642] | 0.5 | 2 | savings |
| robustness | On | PPO | Thermostat | eligible | — | — | — | 0 | No eligible pairs |
| robustness | On | SAC | Thermostat | all | -13.382 | [-19.477, -7.286] | 0.5 | 2 | higher consumption or cost |
| robustness | On | SAC | Thermostat | eligible | — | — | — | 0 | No eligible pairs |
| robustness | On | PPO | PID | all | 5.197 | [3.059, 7.335] | 0.5 | 2 | savings |
| robustness | On | PPO | PID | eligible | — | — | — | 0 | No eligible pairs |
| robustness | On | SAC | PID | all | -17.565 | [-22.784, -12.346] | 0.5 | 2 | higher consumption or cost |
| robustness | On | SAC | PID | eligible | — | — | — | 0 | No eligible pairs |
| robustness | On | PPO | Feed-forward PID | all | 5.437 | [3.397, 7.476] | 0.5 | 2 | savings |
| robustness | On | PPO | Feed-forward PID | eligible | — | — | — | 0 | No eligible pairs |
| robustness | On | SAC | Feed-forward PID | all | -17.326 | [-22.643, -12.009] | 0.5 | 2 | higher consumption or cost |
| robustness | On | SAC | Feed-forward PID | eligible | — | — | — | 0 | No eligible pairs |
| robustness | On | PPO | MPC (known plant) | all | -5.199 | [-7.057, -3.341] | 0.5 | 2 | higher consumption or cost |
| robustness | On | PPO | MPC (known plant) | eligible | — | — | — | 0 | No eligible pairs |
| robustness | On | SAC | MPC (known plant) | all | -27.961 | [-37.176, -18.746] | 0.5 | 2 | higher consumption or cost |
| robustness | On | SAC | MPC (known plant) | eligible | — | — | — | 0 | No eligible pairs |

Eligibility for the separate subset: Both complete successfully and candidate outside minutes do not exceed the baseline.
[Controller metrics](tariff_smoke_frozen_24_ppo_sac/controller_summary.csv) · [Paired data](tariff_smoke_frozen_24_ppo_sac/paired_summary.json)

## Sensitivity Randomized

| Safety | Controller | Study-rule successes | Tariff-rule successes | Pair budget |
|---|---|---:|---:|---:|
| Off | Thermostat | 320 | 320 | 320 |
| Off | PID | 320 | 320 | 320 |
| Off | Feed-forward PID | 320 | 320 | 320 |
| Off | MPC (known plant) | 0 | 315 | 320 |
| Off | PPO | 308 | 320 | 320 |
| On | Thermostat | 320 | 320 | 320 |
| On | PID | 320 | 320 | 320 |
| On | Feed-forward PID | 320 | 320 | 320 |
| On | MPC (known plant) | 0 | 320 | 320 |
| On | PPO | 308 | 320 | 320 |
