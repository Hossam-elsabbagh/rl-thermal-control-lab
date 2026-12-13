# V4 results

On the new nominal scenarios, residual control won 400 of 400 goal trials with a median of 19.20 min versus 71.66 for PID. The separate guarded tariff policy reduced mean cost by 29.40% against PID. Its MAE was 1.357 °C and 0.00% passed the stricter study rule. Cross-plant success still fell short.

Supervision is off. All rows are synthetic. The goal interval is for the mean success difference. Tariff intervals are for mean cost differences. Both use paired scenario clusters against PID.

| Task and domain | Success | PID | Shutdowns | Metric | Seed range | 95% difference interval | Holm p | Confirmation seconds |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| goal test | 100.00% | 100.00% | 0/400 | success | 1.0000 to 1.0000 | [0.0000, 0.0000] | 1 | 1.15 |
| goal robustness | 99.25% | 100.00% | 0/400 | success | 0.9750 to 1.0000 | [-0.0200, 0.0000] | 1 | 1.15 |
| tariff test | 100.00% | 100.00% | 0/400 | cost | 22.5617 to 22.5629 | [-10.1906, -8.6151] | 3.11e-22 | 11.03 |
| tariff randomized | 98.75% | 100.00% | 0/400 | cost | 40.2412 to 40.2476 | [-0.5881, -0.2616] | 0.000155 | 5.81 |
| tariff ood | 58.75% | 60.00% | 40/400 | cost | 47.0704 to 47.0828 | [-2.4318, -0.3817] | 1 | 5.81 |
| tariff robustness | 81.25% | 81.25% | 40/400 | cost | 31.7893 to 31.7979 | [-2.9157, -0.8569] | 1.41e-05 | 5.07 |

G1 met · G2 met · G3 unmet · G4 met · G5 met · G6 met

The same confirmed goal policy is evaluated in the first two rows. The cross-plant controller is also shared. Training times include all seeds of the confirmation recipe and should not be added twice. Cost is recorded until termination. Aborted episodes can look cheap. Compare them together with shutdown counts and success.

The guarded policy cost 2.54% more than the nominal shooting MPC. This new controller uses a short candidate plan search with a terminal energy estimate. It differs from the archived beam search, so this gap cannot be used as a direct comparison against the older MPC. The oracle uses privileged plant parameters as a reference.

## Failure analysis

All learned shutdowns in the stress and OOD tariff suites came from infeasible loads. On randomized equipment, the buffer policy missed nominal-1540059 under every seed. In OOD it lost a cold start, a heat pulse and a low-capacity case that PID handled, and rescued two sensor-noise cases. The policy trades tracking for cost and remains sensitive to disturbance timing. No post-test adjustment was made.

The paired cost interval, signed rank effect, corrected test, separate comfort report, clocks and full seed table are in [final](../results/v4/final/). A degenerate bootstrap interval for identical paired outcomes is not a guarantee on unseen rooms. The original report counted one too few tariff baselines. The corrected reader checks every expected seed and scenario key and the original lock and batch hashes. The original failure is preserved in [the log](../results/v4/report_attempt1.txt).

## Development results

![Training curves](../results/v4/learning.png)

![Stress operating points](../results/v4/stress_pareto.png)

![Validation day](../results/v4/day.png)

Training curves use pointwise Student intervals across seeds. See [all trials](../results/v4/attempts_per_seed.csv), [architecture comparison](../results/v4/neural_per_seed.csv), [price mechanism](../results/v4/price_summary.csv) and [the protocol](V4_Experiments.md). The second validation set is still development evidence.

## Reproduce

Use Python 3.11 in the repository root. In PowerShell run

```powershell
py -3.11 -m venv .venv-v4-replay
$p = '.\.venv-v4-replay\Scripts\python.exe'
& $p -m pip install -r requirements-lock.txt
& $p -m pytest -q
& $p -m scripts.v4_reproduce --smoke
& $p -m scripts.v4_report
& $p -m scripts.v4_publish
& $p -m scripts.v4_reproduce --search-in output/reproduction-v4
& $p -m streamlit run app_v4.py
```

On Linux run

```bash
python3.11 -m venv .venv-v4-replay
p=.venv-v4-replay/bin/python
"$p" -m pip install -r requirements-lock.txt
"$p" -m pytest -q
"$p" -m scripts.v4_reproduce --smoke
"$p" -m scripts.v4_report
"$p" -m scripts.v4_publish
"$p" -m scripts.v4_reproduce --search-in output/reproduction-v4
"$p" -m streamlit run app_v4.py
```

The optional search command requires a new path. It trains on isolated copies of development inputs only. The public verification and report commands read locked results. Never call the original locked evaluator to reproduce a table. Use `python -m scripts.v4_baseline` for the archive, `python -m scripts.v4_equivalence` for speed, `python -m scripts.v4_analysis` for curves and mechanisms and `python -m scripts.v4_dashboard_check` for the app. For notebooks use `python -m scripts.v4_notebooks` with jupyter-nbconvert and the local rl-thermal-control kernel available.

## Limits

The simulator assumes a single well-mixed zone. No physical measurement, mentor approval, independent-machine check or live Colab execution is claimed. GPU training is a separate development experiment. The structured controller uses a restricted policy family. Its learned coefficients, initial feedback design and safety logic all contribute. The study does not isolate the effect of reinforcement learning alone. The short neural trial measured a fixed budget and cannot establish performance at convergence. An automated Optuna sweep, asymmetric critic, full privileged distillation and an ensemble were not run.
