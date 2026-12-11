# V2 experiment guide

## Environment and commands

Install the unchanged pinned requirements with Python 3.11. Use the project's virtual environment.

Windows PowerShell

```powershell
uv venv --python 3.11 .venv-v2
uv pip sync --python .venv-v2/Scripts/python.exe requirements-lock.txt
$py = '.\.venv-v2\Scripts\python.exe'
& $py -m pytest -q
& $py -m streamlit run app.py
```

Linux bash

```bash
uv venv --python 3.11 .venv-v2
uv pip sync --python .venv-v2/bin/python requirements-lock.txt
py=.venv-v2/bin/python
"$py" -m pytest -q
"$py" -m streamlit run app.py
```

Run the smoke pipeline with `python -m scripts.run_v2`. Pass `--full` for five-seed goal, frozen tariff PPO, randomized tariff PPO and the sensitivity replay. Add `--include-sac` or `--include-forecast-ablation` to include those full experiment budgets. In the commands below, use `& $py` in PowerShell or `"$py"` in bash in place of `python`.

| Evidence | Command |
|---|---|
| Frozen baseline snapshot | `python -m scripts.baseline_v2` |
| Reward failure modes | `python -m scripts.diagnose_goal_reward` |
| Corrected goal training and test | `python -m scripts.train --mode full --variant goal_reward_fixed --resume`, then `python -m scripts.evaluate_goal_v2` |
| Potential-shaping validation pilot | `python -m scripts.train --mode quick --variant goal_reward_shaped --workers 8 --steps 4000 --resume`, then `python -m scripts.train --mode full --variant goal_reward_shaped --seed 11 --steps 100000 --resume` |
| New splits and feature diagnostics | `python -m environment.scenarios_v2`, then `python -m scripts.check_forecast_features` |
| Frozen tariff PPO and comparisons | `python -m scripts.train_tariff --resume`, then `python -m scripts.evaluate_tariff` |
| Generalization | Append `--split-profile randomized` to the tariff training and evaluator, then run `python -m scripts.sensitivity_v2` |
| SAC smoke run and comparison | `python -m scripts.train_tariff --algorithm sac --smoke --resume`, then `python -m scripts.evaluate_tariff --smoke --algorithm ppo --algorithm sac` |
| Forecast-length smoke run | `python -m scripts.train_tariff --forecast 12 --smoke --resume`, then `python -m scripts.evaluate_tariff --forecast 12 --smoke` |
| Figures and Markdown | `python -m scripts.plot_tariff_v2 tariff_frozen_24_ppo`, then `python -m scripts.v2_summary` |
| Checkpoint cleanup candidates | `python -m scripts.list_checkpoint_candidates` |

Run a 4,000-step smoke test before starting a full run. The training run uses sequential environments batched through DummyVecEnv. Tariff evaluations expect completed runs for all five seeds when the smoke flag is absent.

## Design and scope

- The v2 generator draws capacity, conductance, heating power and cooling power as multipliers, and efficiency, COP and ramp from absolute ranges. The ranges are defined in `environment/scenarios_v2.py`. OOD uses wider ranges, different weather shape and every archived stress category.
- Forecast errors are seeded per scenario. PID and Thermostat use sensor feedback. Feed-forward PID uses the same issued forecasts and a nominal plant. The MPC benchmark is a two-hour receding-horizon beam search with ramp limits and predicted comfort constraints. It receives the actual plant parameters as an explicitly stronger benchmark.
- Tariff success requires a full episode and at most 14.4 minutes outside the safe band. The sensitivity replay also reports the original study rule including MAE ≤ 0.8 °C. It evaluates each deterministic baseline once per case and repeats it only in the paired denominators.
- Bootstrap resampling uses 10,000 scenario draws with policy seeds kept together within each scenario. Signed ranks operate on the scenario-level paired differences. Per-seed effects are reported separately. These comparisons are exploratory and share test scenarios.
- Archived result files and checkpoint references are preserved. New releases add best and final checkpoints where available, validation logs, and results tables. Intermediate v2 files stay local. No archived candidate has been removed.
- The model is a synthetic single-zone simulator. Mentor sign-off, an independent-machine reproduction, and a live Colab run remain team work. The CI configuration is separate from those tasks.

Results are generated under [results/v2](../results/v2/). Start with the [measured summary](../results/v2/findings.md).
