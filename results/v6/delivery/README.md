# V6 guarded tariff delivery evaluation

Guarded V6 keeps the five released recurrent tariff actors and adds feedback using indoor readings, temperature trend, and the applied command. The controller limits the actor's authority near comfort boundaries and holds the last command when the simulator reports an invalid sample. This is a hybrid controller. The pure V6 policy, goal task, frozen evaluation, and checkpoints remain available in their original form.

Each row averages a fresh family of 120 scenarios. Both learned methods replayed the same five released seeds per scenario. PID and nominal MPC ran once per scenario. Simulator supervision was disabled. The metrics and full episode rows are in [holdout summary](holdout_summary.csv), [episode data](holdout_episodes.csv.gz), [seed results](holdout_per_seed.csv), and [stress breakdown](holdout_by_stress.csv).

| Family | Pure V6 success | Guarded V6 success | PID success | Outside minutes, pure to guarded | Bill, pure to guarded | Bill, PID |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 100.00% | 100.00% | 100.00% | 0.00 to 0.00 | 29.56 to 31.13 | 31.76 |
| Randomized | 97.17% | 98.33% | 98.33% | 6.26 to 2.68 | 37.01 to 39.19 | 39.96 |
| Stress | 79.17% | 80.00% | 80.00% | 16.36 to 14.09 | 31.31 to 34.72 | 34.81 |
| OOD | 47.50% | 53.83% | 54.17% | 133.20 to 120.45 | 48.68 to 55.16 | 54.83 |

OOD success improved by **6.33 percentage points** relative to pure V6, with a paired bootstrap interval of **2.50 to 10.50 points** and Holm-adjusted signed-rank `p = 0.0214`. Guarded seed success ranged from **53.33% to 54.17%**. Shutdowns fell from **75 to 67 of 600** OOD runs. Stress shutdowns rose from **60 to 65 of 600** despite a lower mean time outside the band. The stress success difference was **0.83 points**, with a paired interval of **−2.17 to 3.83 points**. [Paired comparisons](holdout_paired.csv) · [Seed results](holdout_per_seed.csv)

Nominal MPC remained cheaper at **24.38** simulated tariff units. It recorded no time outside the nominal band and had higher mean temperature MAE than Guarded V6. On OOD scenarios completed by every method and seed, Guarded V6 cost **60.25** versus PID's **59.77** and Pure V6's **53.73**. Early shutdown can shorten the billed day, so the completed-day table accompanies the all-scenario table. [Completed-day comparisons](holdout_completed_days.csv)

The simulator's physical envelope certified **41 of 120 OOD scenarios** and **17 of 120 stress scenarios** as unable to satisfy the tariff success rule with the specified equipment. It certified **12 forced shutdown cases** in each family. Failures outside this certificate remain open for analysis. The evidence supports an OOD comfort improvement in simulation, with a cost trade-off and remaining shutdown risk. The project has no real-equipment validation. Independent reproduction, live Colab execution, and mentor approval still require evidence. [Physical envelope](holdout_capacity.csv) · [Manual verification](../../../docs/Manual_Verification_Checklist.md)

## Protocol and verification

The initial feedback experiment is retained under [residual pilot](residual_pilot/). Its validation B replay reduced OOD shutdowns but had weaker stress comfort. Candidate selection for delivery used [validation A](validation_a.csv) and the frozen [selection record](selection.json). The selected configuration was checked on [validation B](validation_b_summary.csv) and evaluated once on the fresh [holdout manifest](holdout.json). The earlier pilot had already used validation B, so the delivery holdout provides the independent comparison. The code does not decode the delivery scenarios during selection.

Run these commands from the repository root with the pinned Python 3.11 environment active on Windows or Linux.

```sh
python -m pytest -q
python -m pytest -q tests/test_guarded_control_v6.py
python -m scripts.audit_release_v6
python -m scripts.check_dashboard_v6
python -m streamlit run app_v6.py
```

The delivery tests recalculate summary and paired statistics from the episode rows, verify scenario hashes, and exercise the dashboard. The experiment ran `python -m scripts.compare_guard_v6 select`, `python -m scripts.compare_guard_v6 validation_b`, and `python -m scripts.compare_guard_v6 holdout` in that order. The selection and holdout commands refuse to overwrite the published run.

Execute the released notebook from the repository root so its cells can
resolve the sealed V6 inputs.

```sh
python -c "from pathlib import Path; import nbformat; from nbclient import NotebookClient; n=nbformat.read('results/v6/qualification_replay.ipynb', as_version=4); NotebookClient(n, timeout=180, kernel_name='python3', resources={'metadata': {'path': str(Path.cwd())}}).execute()"
```
