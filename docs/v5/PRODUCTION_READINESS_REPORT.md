# V5 production readiness

V5 qualifies a mock software loop. Physical control remains unavailable.
The prior deployments, checkpoints, notebooks and published results are
preserved. The two regressions were reproduced on the V4 implementation
and verified through the separate V5 code path. The forecast replay uses
V4 validation A and a fresh cache identity. Changing from the stale to the
fresh zero-noise forecast changed mean bill from 36.940 to 36.648 simulated
units and tracking error from 0.0854 to 0.0740 °C. This demonstrates the
configuration defect. Zero forecast noise is diagnostic, not a site assumption.
[Replay data](../../results/v5/forecast_replay.csv)

## Matched simulation results

The standard protocol used 24 training days, five candidate setpoint
responses, three learning seeds and 32 new seven-day test scenarios.
The bandit selects a bounded forecast-aware PI setting after observing
one simulated utility per round. This is a V5 low-compute RL experiment.
The archived PPO and GRU weights operate with a different feature contract
and plant, so they were not imported into this control loop. The final
simulation bank was generated with fresh seeds after review of the
engineering run. All 160 final episodes completed.

| Seven-day family | PI cost | Forecast PI cost | Learned forecast PI cost | PI MAE | Learned MAE |
|---|---:|---:|---:|---:|---:|
| Typical | 215.25 | 216.96 | 220.18 | 0.033 | 0.066 |
| Winter | 1060.58 | 1059.08 | 1058.14 | 0.074 | 0.107 |
| Heatwave | 339.35 | 339.02 | 338.90 | 0.202 | 0.198 |
| Unseen synthetic equipment | 222.71 | 221.68 | 220.97 | 0.078 | 0.097 |

The typical learned policy cost 3.22 simulated units more than forecast PI
on average. The pointwise paired 95% interval was [2.73, 3.72] and Holm
adjusted p was 0.3125 over the full family of tests. Winter and unseen
savings were modest and came with higher tracking errors. Retain PI as the
first conventional candidate for controlled qualification. The V4 GRU's
0.27% incremental nominal saving and 60.75% versus 61.75% extreme tariff
success come from the archived study. V4 and V5 bills use different
plants and horizons. Compare methods within each study.

The final study pairs by underlying scenario and averages learning seeds
before paired bootstrap, signed-rank tests, rank-biserial effects and
Holm correction. Eight cases per family give limited statistical power.
The exercised training search space only varies one bounded PI setting.
Observed latency describes mock software decision time on this host.
[Sealed cases](../../results/v5/standard_release/lock.json) ·
[Raw episodes](../../results/v5/standard_release/scenarios.csv) ·
[Paired comparisons](../../results/v5/standard_release/paired.csv) ·
[Fault log](../../results/v5/standard_release/faults.csv) ·
[Trade-off figure](../../results/v5/standard_release/tradeoffs.png)

## Gates

| Gate | Status | Evidence or external requirement |
|---|---|---|
| 1 Research and simulation | VERIFIED IN SIMULATION | New matched study, continuous simulation from one day to one synthetic year, both bug regressions, chronological calibration fixture and preserved V4 archive. |
| 2 Software integration | IN PROGRESS | Mock service, controller handover, loopback monitoring, shadow isolation and dashboard verified. Physical transport, authenticated roles and independent watchdog hardware remain outside the test. Consult CI for platform evidence. |
| 3 Laboratory hardware | BLOCKED BY EXTERNAL REQUIREMENTS | Site-approved specifications and an isolated physical test rig with independent protections. |
| 4 Site shadow | BLOCKED BY EXTERNAL REQUIREMENTS | Authorized real telemetry and verified read-only device integration. Mock shadow is exercised in integration tests. |
| 5 Supervised pilot | BLOCKED BY EXTERNAL REQUIREMENTS | Qualified site owner, operating boundaries, rollback and local override acceptance. |
| 6 Production | BLOCKED BY EXTERNAL REQUIREMENTS | Commissioning, metered and comfort validation in representative conditions, risk acceptance and operations ownership. |

## Reproduction and limitations

Use the pinned research Python for science and tests, and the separate
runtime lock for serving. Prepend `.\.venv-v4-clean\Scripts\` to `python.exe`
on Windows, or use `.venv/bin/python` on Linux in the following commands.

```text
python -m pytest -q
python -m thermal_v5.evaluate --budget standard --workers 3 --output output/v5-repeat
python -m scripts.v5_report
python -m thermal_v5.experiment --days 90 --family heatwave --fault disconnect:601:605
python -m thermal_v5.monitor --shadow --journal output/unique-shadow-run.jsonl
python -m streamlit run app_v5.py --server.address=127.0.0.1 --server.port=8505
```

Standard evidence records a 65-second run on three CPU workers. No CUDA
device was available locally. Check [runtime and counts](../../results/v5/standard_release/runtime.json),
[coverage](../../results/v5/coverage.json), [the research dependency scan](../../results/v5/dependency_audit.json)
and [the serving dependency scan](../../results/v5/runtime_audit.json).
The final Windows suite passed 143 tests. Combined line and branch coverage
was 96% for sensor and forecast input validation, 95% for safety arbitration
and 92% for the service. The mock actuator reached 89%. The V5 notebook
executed locally with the registered project kernel.
[Notebook replay](../../results/v5/qualification_replay.ipynb)

The Linux Docker image built locally. Monitor readiness returned HTTP 200
and the dashboard health endpoint returned `ok` after a Docker Desktop
timeout. A two-day winter simulation completed all 576 decisions inside
the Linux container.

The optional local MLflow import completed after its dependencies finished
installing. Run `97c5784b946f49aabac8644a4b1ae72b` recorded the simulation
metrics and artifact hashes in the local tracking store. The CSV and JSON
evidence remains the portable record.
[Verification receipt](../../results/v5/verification.json)
The archived research lock has known vulnerabilities and remains for
reproduction. The separate runtime lock scan found no known entries at
scan time. Package scanning does not cover system libraries or undisclosed issues.
See [architecture, threat assumptions and safety](SYSTEM_ARCHITECTURE.md),
[thermal assumptions and calibration](THERMAL_MODEL.md),
[deployment and commissioning](DEPLOYMENT_GUIDE.md) and the
[requirements matrix](REQUIREMENTS.md).
