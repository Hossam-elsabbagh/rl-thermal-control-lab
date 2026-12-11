# V3 baseline audit

Regenerate the measured baseline with `python -m scripts.baseline_v3`. The snapshot carries the individual scenario and seed group counts, the saved goal training diagnostics, tariff costs and comfort, and the same-case sensitivity replays.

- The approximate goal and nominal tariff values in the brief agree with the archived episode tables. The 29-minute PPO result is conditional on winning with supervision off.
- On randomized test cases with supervision off, PPO cost more than Thermostat, but PPO had fewer outside minutes and a higher success fraction. This comparison depends on the outcome.
- The nominal known-plant MPC cost depends on supervision. The brief's 26.5 figure rounds the unsupervised result.
- SAC smoke comparisons show a raw p-value of 0.5. The short-forecast PPO smoke comparisons include both 0.5 and 1.0. Neither run supplies headline evidence.
- Repository size is measured as tracked checkout bytes plus the Git directory, excluding local environments and ignored logs. The snapshot provides exact byte counts. All archived checkpoint cleanup candidates remain present.
- Fresh pinned environment, Windows, Python 3.11.9. Pytest passed 56 tests with 14 warnings. The mentor table retains its pending rows, and the independent-machine and live Colab items remain pending.

The [CPU budget](cpu_budget.json) records observed archived durations and separates them from projections.
