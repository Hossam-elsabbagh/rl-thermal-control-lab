# Dual T4 training review

[Kaggle version 1](https://www.kaggle.com/code/hossamnabil202202228/thermal-v4-dual-t4-training) completed in 394.2 seconds. The run covered 25 model and seed combinations. Each used 5,013,504 training steps or window positions, up from 50,688 on the CPU. Smoke runs of 4,608 positions preceded every full job. BPTT uses short differentiable windows. Its count is a compute budget, not a count of on-policy decisions.

All models were replayed on the same CPU with 80 scenarios in each validation A domain, 5 matched training seeds per learned controller and supervision off. These are development comparisons. The nominal domain is labelled `test` in the CSVs because that is the simulator family name. Only the validation A split was used. The frozen finals and the separate goal task were left alone.

![Training trade-offs](tradeoff.png)

## Nominal tariff results

The tariff rule allows up to 14.4 minutes outside 20–24 °C over a completed day without shutdown. The stricter study rule adds mean absolute error at most 0.8 °C relative to 22 °C. Cost uses simulator tariff units. Changes below compare each method with its own short run.

| Model | Cost, old → new | Change | 95% CI for cost difference | Seeds cheaper | Tariff, old → new | Study, old → new | MAE °C, old → new |
|---|---:|---:|---:|---:|---:|---:|---:|
| PPO | 36.21 → 35.56 | -1.78% | [-0.757, -0.539] | 5/5 | 100.00% → 100.00% | 99.75% → 99.25% | 0.333 → 0.308 |
| GRU PPO | 36.15 → 36.04 | -0.32% | [-0.157, -0.080] | 3/5 | 100.00% → 100.00% | 100.00% → 100.00% | 0.187 → 0.217 |
| DAgger-style | 35.08 → 32.07 | -8.57% | [-3.302, -2.733] | 5/5 | 100.00% → 100.00% | 96.00% → 56.75% | 0.400 → 0.792 |
| BPTT | 34.97 → 31.19 | -10.82% | [-4.265, -3.328] | 5/5 | 100.00% → 100.00% | 96.00% → 55.00% | 0.320 → 0.803 |
| TD3 | 30.01 → 29.34 | -2.24% | [-0.749, -0.596] | 4/5 | 88.00% → 82.50% | 5.50% → 0.00% | 1.420 → 1.680 |

## What changed

- PPO reduced both cost and average error. It passed the strict rule on 397 of 400 trials. PID had lower error at 0.087 °C.
- GRU PPO retained perfect nominal pass rates. Its average error rose slightly and the cost reduction was small.
- BPTT and expert-guided PPO (DAgger-style) made the largest cost cuts. Their tracking performance fell. The tariff objective rewards cheaper operation within the band and does not directly penalize distance from the midpoint. BPTT uses a smooth comfort penalty.
- TD3 spent 25.93 minutes per day outside the band, up from 15.42. Low cost alone would favor an unreliable controller.

## Previous controls on the same nominal days

| Control | Cost | MAE °C | Minutes outside | Tariff | Study |
|---|---:|---:|---:|---:|---:|
| Feed-forward PID | 36.94 | 0.085 | 0.000 | 100.00% | 100.00% |
| Nominal MPC | 25.39 | 1.483 | 0.568 | 100.00% | 0.00% |
| Oracle MPC | 25.40 | 1.482 | 0.220 | 100.00% | 0.00% |
| PID | 36.19 | 0.087 | 0.000 | 100.00% | 100.00% |
| Thermostat | 39.30 | 0.222 | 0.000 | 100.00% | 100.00% |
| V4 guarded parameter PPO | 25.96 | 1.380 | 0.000 | 100.00% | 0.00% |

## Generalization

Tariff success on validation A. V4 uses the selected search recipe for each domain. PID and MPC retain the same nominal tariff settings across all domains. The oracle sees the true equipment.

| Control | Nominal | Randomized | Stress | OOD |
|---|---:|---:|---:|---:|
| Short · PPO | 100.00% | 97.50% | 84.00% | 54.00% |
| Short · GRU PPO | 100.00% | 97.50% | 84.25% | 55.75% |
| Short · DAgger-style | 100.00% | 97.50% | 82.25% | 49.75% |
| Short · BPTT | 100.00% | 97.50% | 82.75% | 51.50% |
| Short · TD3 | 88.00% | 67.75% | 52.00% | 27.00% |
| Long · PPO | 100.00% | 97.50% | 83.50% | 53.75% |
| Long · GRU PPO | 100.00% | 97.50% | 84.50% | 55.75% |
| Long · DAgger-style | 100.00% | 87.00% | 72.75% | 42.75% |
| Long · BPTT | 100.00% | 87.75% | 73.50% | 44.25% |
| Long · TD3 | 82.50% | 55.75% | 42.25% | 19.75% |
| PID | 100.00% | 97.50% | 85.00% | 53.75% |
| V4 structured policy | 100.00% | 96.25% | 85.00% | 53.75% |
| Nominal MPC | 100.00% | 58.75% | 51.25% | 16.25% |

GRU PPO had 55.75% OOD success against 53.75% for PID. The paired interval for the difference is [-1.50, 6.25] percentage points. Success was 12.50% on OOD cold starts. All shutdowns of Kaggle policies occurred under infeasible_load. Costs stop at shutdown. Avoid interpreting low costs on aborted days as savings.

## Evidence and reproducibility

- Hardware, software, batch size and updates changed together. The experiment cannot isolate a GPU effect. The update count went from 8 to 34 and lanes from 22 to 512. The nominal training distribution stayed fixed.
- All 16 bundled source files match. Generated ambient values differed by at most 7.1e-15 °C. Other input fields were equal. CPU replay preserved the success, study and shutdown labels of every nominal trial.
- Paired bootstrap intervals use 10,000 whole-day resamples after averaging over the seeds. Signed-rank p-values use Holm correction across 560 paired tests. Intervals are pointwise and conditional on these seeds. They do not quantify uncertainty across future training runs.
- [Summary and ranges](summary.csv) · [Seed results](per_seed.csv) · [Paired comparisons](paired.csv) · [Stress causes](stress_types.csv) · [Training times](kaggle_training.csv) · [Native GPU results](source/gpu_per_seed.csv) · [Replay differences](kaggle_max_replay_difference.csv) · [Runtime](kaggle_run.json) · [Archive checks](archive.json)

Run in the pinned project environment on Windows or Linux. The saved source files and inference weights are sufficient. To import the original Kaggle ZIP, append `--archive path/to/results.zip` to the first command.

```sh
python -m scripts.v4_kaggle_compare
python -m scripts.v4_kaggle_report
```
