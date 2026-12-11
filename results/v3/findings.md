# V3 findings

## Archived evidence

All comparisons in this section are exploratory. The new final sets are frozen and unevaluated.

Regenerate these tables with `python -m scripts.evidence_v3`.

[Per-seed outcomes](archived_per_seed.csv) · [Seed spread](archived_seed_spread.csv) · [Paired effects, intervals, and Holm adjustment](archived_paired_holm.csv)

The archived SAC and 12-decision PPO runs are two-scenario smoke tests, not comparative evidence. Their rows are labeled pilot in the per-seed table and omitted from inference.

| Archived study | Split | Supervision | Baseline | PPO cost saved | 95% CI | Raw p | Holm p |
|---|---|---|---|---:|---|---:|---:|
| tariff_frozen_24_ppo | test | False | Thermostat | 8.963 | [7.230, 10.705] | 3.052e-05 | 0.0002441 |
| tariff_frozen_24_ppo | test | False | PID | 5.077 | [3.589, 6.553] | 3.052e-05 | 0.0002441 |
| tariff_frozen_24_ppo | test | False | Feed-forward PID | 5.973 | [4.387, 7.585] | 3.052e-05 | 0.0002441 |
| tariff_frozen_24_ppo | test | False | MPC (known plant) | -7.997 | [-8.625, -7.277] | 3.052e-05 | 0.0002441 |
| tariff_frozen_24_ppo | test | True | Thermostat | 8.963 | [7.230, 10.705] | 3.052e-05 | 0.0002441 |
| tariff_frozen_24_ppo | test | True | PID | 5.077 | [3.589, 6.553] | 3.052e-05 | 0.0002441 |
| tariff_frozen_24_ppo | test | True | Feed-forward PID | 5.973 | [4.387, 7.585] | 3.052e-05 | 0.0002441 |
| tariff_frozen_24_ppo | test | True | MPC (known plant) | -7.942 | [-8.550, -7.237] | 3.052e-05 | 0.0002441 |
| tariff_frozen_24_ppo | robustness | False | Thermostat | 8.719 | [6.107, 11.579] | 6.147e-08 | 2.459e-07 |
| tariff_frozen_24_ppo | robustness | False | PID | 5.169 | [3.238, 7.282] | 5.718e-07 | 1.144e-06 |
| tariff_frozen_24_ppo | robustness | False | Feed-forward PID | 5.808 | [3.950, 7.838] | 4.657e-08 | 2.328e-07 |
| tariff_frozen_24_ppo | robustness | False | MPC (known plant) | -7.056 | [-7.990, -6.107] | 1.863e-09 | 1.49e-08 |
| tariff_frozen_24_ppo | robustness | True | Thermostat | 8.460 | [5.932, 11.327] | 1.863e-08 | 9.313e-08 |
| tariff_frozen_24_ppo | robustness | True | PID | 4.927 | [3.103, 6.902] | 8.326e-07 | 1.665e-06 |
| tariff_frozen_24_ppo | robustness | True | Feed-forward PID | 5.777 | [3.962, 7.722] | 6.147e-08 | 2.459e-07 |
| tariff_frozen_24_ppo | robustness | True | MPC (known plant) | -6.948 | [-7.848, -6.049] | 1.863e-09 | 1.49e-08 |
| tariff_randomized_24_ppo | test_v2 | False | Thermostat | -2.715 | [-4.634, -0.942] | 0.009186 | 0.03674 |
| tariff_randomized_24_ppo | test_v2 | False | PID | -7.516 | [-13.027, -2.922] | 0.005157 | 0.02579 |
| tariff_randomized_24_ppo | test_v2 | False | Feed-forward PID | -6.867 | [-12.455, -2.148] | 0.03864 | 0.03864 |
| tariff_randomized_24_ppo | test_v2 | False | MPC (known plant) | -18.878 | [-24.515, -13.994] | 3.052e-05 | 0.0002441 |
| tariff_randomized_24_ppo | test_v2 | True | Thermostat | -3.135 | [-5.205, -1.242] | 0.006287 | 0.02579 |
| tariff_randomized_24_ppo | test_v2 | True | PID | -7.447 | [-12.901, -2.934] | 0.005157 | 0.02579 |
| tariff_randomized_24_ppo | test_v2 | True | Feed-forward PID | -6.804 | [-12.311, -2.156] | 0.03864 | 0.03864 |
| tariff_randomized_24_ppo | test_v2 | True | MPC (known plant) | -18.715 | [-24.211, -13.955] | 3.052e-05 | 0.0002441 |
| tariff_randomized_24_ppo | test_ood | False | Thermostat | -7.283 | [-12.374, -2.914] | 0.0009518 | 0.001744 |
| tariff_randomized_24_ppo | test_ood | False | PID | -13.218 | [-19.851, -7.619] | 9.22e-06 | 3.997e-05 |
| tariff_randomized_24_ppo | test_ood | False | Feed-forward PID | -13.007 | [-19.619, -7.479] | 5.145e-06 | 3.087e-05 |
| tariff_randomized_24_ppo | test_ood | False | MPC (known plant) | -26.815 | [-34.015, -20.248] | 1.863e-09 | 1.49e-08 |
| tariff_randomized_24_ppo | test_ood | True | Thermostat | -4.049 | [-7.913, -0.393] | 0.03272 | 0.03272 |
| tariff_randomized_24_ppo | test_ood | True | PID | -13.346 | [-19.896, -7.883] | 1.419e-06 | 8.516e-06 |
| tariff_randomized_24_ppo | test_ood | True | Feed-forward PID | -13.047 | [-19.609, -7.640] | 2.349e-06 | 1.174e-05 |
| tariff_randomized_24_ppo | test_ood | True | MPC (known plant) | -26.364 | [-33.441, -19.896] | 1.863e-09 | 1.49e-08 |
