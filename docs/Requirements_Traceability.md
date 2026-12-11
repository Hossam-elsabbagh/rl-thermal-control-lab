# Requirement traceability

Status refers to verification. Implementation evidence is listed separately. The 16 proposal requirements and 12 additional acceptance groups cover the original PDF and the implementation details added by the pasted request.

| ID | Source | Requirement | Implementation | Verification evidence | Status |
|---|---|---|---|---|---|
| P01 | PDF §1 | Configurable single-zone simulation and three-controller application | environment, controllers, app.py | 24 quick nominal runs, automated app flow, live three-controller comparison | PASS |
| P02 | PDF §2 | Heat balance, 24 h, five-minute decisions, substeps and configurable plant | environment/plant.py, environment/temperature_env.py, config/default.json | Physical cases, monotone-step guard and refinement, horizon test | PASS |
| P03 | PDF §2 | Electrical efficiency and integrated energy | environment/plant.py | Hand cases, maximum and cumulative energy tests | PASS |
| P04 | PDF §2 | Observations, continuous action, gamma, episode flags and frozen normalization | environment/temperature_env.py, config/training.json, controllers/ppo_controller.py | Checkers, replay and persisted PPO tests | PASS |
| P05 | PDF §3 | Exact reward, normalized error and checks within each interval | environment/temperature_env.py | Hand-calculated terms and temporary internal breach case | PASS |
| P06 | PDF §3 | Independent limits, deterministic fallback, separate supervised and unsupervised results | environment/temperature_env.py, scripts/experiments.py | Invalid sensor, ramp, ordinary and catastrophic limits tests, smoke comparisons | PASS |
| P07 | PDF §4 | Gymnasium API, diagnostics, deterministic replay and environment checker | environment/temperature_env.py, scripts/check_env.py | Official checkers and seeded replay pass | PASS |
| P08 | PDF §4 | Validation-tuned thermostat and filtered anti-windup PID | controllers, scripts/evaluation.py | Tests and full validation grid CSV | PASS |
| P09 | PDF §4 | PPO five seeds at 500k each, retain outcomes and learning curves | scripts/train.py, models | Five main seeds completed 2,500,000 transitions. Audit passed on model pairs, optimizer settings, selection and TensorBoard losses. | PASS |
| P10 | PDF §5 | Frozen paired held-out evaluation, metrics, separate seed/scenario variability | scripts/experiments.py, scripts/evaluation.py | 224 full episode summaries match trace recomputation. Frozen hashes and saved cases verified. | PASS |
| P11 | PDF §5 | Stress cases, controlled comparisons and representative failures | environment/scenarios.py, scripts/experiments.py | 420 full episodes across 30 scenarios, audit and representative failure plots | PASS |
| P12 | PDF §5 | Separately trained energy and command-variation reward ablations | scripts/train.py, scripts/experiments.py | Ten independent ablation runs at 500,000 transitions each and 480 audited matched comparison episodes | PASS |
| P13 | PDF §5 | Automated checks, save/load and measured CPU inference | tests, scripts/benchmark.py | 23 passing tests, normalized model round-trip and 1,500 CPU timing samples | PASS |
| P14 | PDF §6 | Mentor agreement, checkpoints, final comment and team review | docs/Mentor_Review.md | Template and personnel preserved. Actual participants must sign off. | BLOCKED |
| P15 | PDF §6 | Launchable demo with saved model, reproducible files and installation | app.py, README.md, requirements-lock.txt | Local clean install, app test and live browser flow | PASS |
| P16 | PDF §6 | Final report and nominal/failure-case demo and explanation | docs, notebooks/Project_Demo.ipynb | Full evidence, documented failure cases, locally executed demo and oral defense guide | PASS |
| A01 | Request §4, §27–29 | Plan, traceability, persistent checklist and staged revisions | TASKS.md, PROJECT_STATUS.md, this matrix | Persistent planning files, corrected UI verification, repeat PDF review and full artifact audit | PASS |
| A02 | Request §5 | Scenario generation, saved traces, reserved validation, nominal, stress and smoke sets | environment/scenarios.py, data | Split and exact saved-trace tests | PASS |
| A03 | Request §12–13 | Official PPO, logs, paired checkpoints, quick/full, resume and hardware report | scripts/train.py, scripts/benchmark.py, config/training.json | Quick artifact audit, TensorBoard loss tags, resumed-training test | PASS |
| A04 | Request §14 | Sensor validation, last-known value, deterministic fault handling and override log | environment/temperature_env.py | Invalid and missing readings, band fallback and applied command tests | PASS |
| A05 | Request §15–16 | Full electrical, temperature, actuator, safety and recovery metrics, physically infeasible load test | scripts/evaluation.py, scripts/report.py | Recomputed quick episode metrics and reachable-envelope test | PASS |
| A06 | Request §18 | Actual data figures, full comparison and representative fault traces | scripts/visualize.py | Full learning curves, six comparison figures and 11 nominal and robustness trace figures | PASS |
| A07 | Request §19 | Configurable Streamlit, saved normalization, charts, errors and exported CSV | app.py, .streamlit/config.toml | Automated app tests, local health, 864-row browser CSV, 390 px check | PASS |
| A08 | Request §21 | Reusable Colab demonstration notebook | notebooks/Project_Demo.ipynb | Code cells replayed locally against saved PPO, live Colab unverified | PASS |
| A09 | PDF §6 and request §28 | Independent machine reproduction | README.md, requirements-lock.txt | Fresh Windows venv passed on host. No second host was available. | NOT RUN |
| A10 | Request §22–23 | Dependency pins, actual test counts, CPU and inference evidence | requirements-lock.txt, tests, results/logs | 23 passed in both venvs, full benchmark and raw latency samples | PASS |
| A11 | Request §24–26 | Math, technical, user and defense docs, assumptions and primary references | README.md, docs | Documents and primary links checked against proposal and executed study outputs | PASS |
| A12 | Request §31 | Final evidence ledger and reproduction commands | docs/Verification_Report.md | Executed checks, 15 training records, scenario-level comparison, timing and remaining validation items | PASS |

