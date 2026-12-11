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

## Tariff Smoke

| Split | Safety | Candidate | Baseline | Cost saved | 95% CI | Wilcoxon p | Pairs |
|---|---|---|---|---:|---|---:|---:|
| test | Off | PPO | Thermostat | 30.435 | [22.563, 38.307] | 0.5 | 2 |
| test | Off | PPO | PID | 24.979 | [14.135, 35.823] | 0.5 | 2 |
| test | Off | PPO | Feed-forward PID | 25.799 | [14.644, 36.954] | 0.5 | 2 |
| test | Off | PPO | MPC (known plant) | 11.317 | [4.527, 18.107] | 0.5 | 2 |
| test | On | PPO | Thermostat | 15.115 | [13.334, 16.896] | 0.5 | 2 |
| test | On | PPO | PID | 9.658 | [4.906, 14.411] | 0.5 | 2 |
| test | On | PPO | Feed-forward PID | 10.479 | [5.415, 15.543] | 0.5 | 2 |
| test | On | PPO | MPC (known plant) | -4.003 | [-4.702, -3.304] | 0.5 | 2 |
| robustness | Off | PPO | Thermostat | 20.144 | [17.665, 22.623] | 0.5 | 2 |
| robustness | Off | PPO | PID | 15.961 | [14.359, 17.563] | 0.5 | 2 |
| robustness | Off | PPO | Feed-forward PID | 16.200 | [14.499, 17.900] | 0.5 | 2 |
| robustness | Off | PPO | MPC (known plant) | 5.501 | [-0.033, 11.035] | 1 | 2 |
| robustness | On | PPO | Thermostat | 9.381 | [8.120, 10.642] | 0.5 | 2 |
| robustness | On | PPO | PID | 5.197 | [3.059, 7.335] | 0.5 | 2 |
| robustness | On | PPO | Feed-forward PID | 5.437 | [3.397, 7.476] | 0.5 | 2 |
| robustness | On | PPO | MPC (known plant) | -5.199 | [-7.057, -3.341] | 0.5 | 2 |

Eligibility for the separate subset: Both complete successfully and candidate outside minutes do not exceed the baseline.
