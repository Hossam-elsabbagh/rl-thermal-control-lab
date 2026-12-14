# V5 traceability

The CSV includes individual requests. A mixed section's status is conservative.

| ID | Area | Status | Remaining work and evidence |
|---|---|---|---|
| V5-1 | Engineering scope | IMPLEMENTED | Repository phases implemented with external qualification tracked separately Evidence in `Full suite and V5 integration evidence`. |
| V5-2 | Version isolation | VERIFIED IN SOFTWARE INTEGRATION | V5 branch and additive paths. V4 integrity tests retained. Evidence in `git diff and V4 manifests`. |
| V5-3 | Default operating mode | VERIFIED IN SOFTWARE INTEGRATION | Physical transport is absent. Mock simulation and read-only shadow are available. Evidence in `test_shadow_does_not_call_any_write_method`. |
| V5-4 | Initial audit | VERIFIED IN SOFTWARE INTEGRATION | Baseline suite and root causes recorded. Evidence in `120 baseline tests plus reproduction tests`. |
| V5-5 | Independent safety | IN PROGRESS | Software arbitration and mock ownership are tested. Hardware watchdog and site-specific fallback are external. Evidence in `tests/test_v5_service.py`. |
| V5-6 | Sensor validation | VERIFIED IN SIMULATION | Timestamps and typed health. Drift needs a reference and field thresholds. Evidence in `tests/test_v5_inputs.py`. |
| V5-7 | Forecast fix | IN PROGRESS | Versioned cache, as-issued selection and replay verified. Live forecast clients and error calibration remain. Evidence in `results/v5/forecast_replay.csv`. |
| V5-8 | Thermal physics | IN PROGRESS | Two-zone RC model and variable synthetic efficiency. Humidity and external simulators remain open. Evidence in `test_energy_conservation_and_carryover`. |
| V5-9 | Calibration | IN PROGRESS | CSV/Parquet chronological one-zone calibration with block uncertainty. Site data and multizone identification remain. Evidence in `tests/test_v5_calibration.py`. |
| V5-10 | Actuator model | VERIFIED IN SIMULATION | Mock envelopes, lockouts, readback and faults. Time-averaging and manufacturer limits still need qualification. Evidence in `test_actuator_timing_and_ack_readback`. |
| V5-11 | BMS interfaces | IN PROGRESS | Read-only protocol contract and mock device. BACnet, Modbus and MQTT adapters require separate implementation. Evidence in `test_shadow_does_not_call_any_write_method`. |
| V5-12 | Control service | IN PROGRESS | Independent cycle, PI snapshots and timing checks implemented. Watchdog, hard scheduling and GRU-state restore remain. Evidence in `test_recovery_state_and_corruption`. |
| V5-13 | Controller studies | IN PROGRESS | Paired forecast PI, PI and learned settings on the new plant. PPO and V4 GRU remain archived. Evidence in `results/v5/standard_release`. |
| V5-14 | Reward and constraints | IN PROGRESS | Cost, degree-hours, switching and bound penalty are separable. Reward sensitivity and broader safe RL ablations remain. Evidence in `results/v5/standard_release/paired.csv`. |
| V5-15 | Feasibility | IN PROGRESS | Verified historic bound. V5 records observed failure and interventions but needs a per-device reachability certificate. Evidence in `results/v5/standard_release/v4_reference.json`. |
| V5-16 | Continuous simulations | VERIFIED IN SIMULATION | Continuous state across midnight and long durations. Weather follows a synthetic generator. Evidence in `results/v5/continuous_365.json`. |
| V5-17 | Comfort and energy metrics | VERIFIED IN SIMULATION | Time, errors, dose, energy, peak, interventions, and timing. No humidity or ventilation compliance claim. Evidence in `results/v5/standard_release/scenarios.csv`. |
| V5-18 | Electricity cost | IN PROGRESS | Fixed or scheduled price, peak charge, and wear in simulation units. Measured local tariffs and demand windows remain. Evidence in `results/v5/standard_release/scenarios.csv`. |
| V5-19 | Scientific evaluation | IN PROGRESS | Paired clustered analysis and seed results. Multi-zone V4 policy parity and feasibility subgroup tests remain. Evidence in `results/v5/standard_release/paired.csv`. |
| V5-20 | Fault injection | IN PROGRESS | Combined standard scenarios and multiple independent mock fault types. Hardware faults and some detection types remain unqualified. Evidence in `results/v5/standard_release/faults.csv`. |
| V5-21 | Hardware testing | BLOCKED BY EXTERNAL REQUIREMENTS | Software-in-the-loop verified. Actual rig, independent protection and site authorization required for HIL. Evidence in `test_monitor_http_and_shadow_journal`. |
| V5-22 | Shadow | VERIFIED IN SOFTWARE INTEGRATION | Mock read-only journal has no write and no receipt. Site telemetry is an external prerequisite. Evidence in `test_monitor_http_and_shadow_journal`. |
| V5-23 | Dashboard | IN PROGRESS | 15 tested views and playback. Forecast uncertainty charts, live field data and actual device actions are absent. Evidence in `test_dashboard_navigation`. |
| V5-24 | MLOps | IN PROGRESS | Immutable output directories, source hashes, seed manifests and replay. MLflow, signed promotion, GRU migration and resume are open. Evidence in `results/v5/standard_release/lock.json`. |
| V5-25 | Docker | IN PROGRESS | Mock service, health and isolated local dashboard configuration. Verify full image execution on an available engine. Evidence in `docker compose config`. |
| V5-26 | Cybersecurity | IN PROGRESS | Loopback, nonroot image, input checks, read-only protocol and package audit. Authentication and segmented physical deployment remain. Evidence in `results/v5/runtime_audit.json`. |
| V5-27 | Tests and CI | IN PROGRESS | Local behavioral coverage and platform workflow. Hosted V5 CI depends on branch publication. Evidence in `results/v5/coverage.json`. |
| V5-28 | Training efficiency | IN PROGRESS | CPU worker parallelism and three budgets. V4 CUDA remains separate. Only V5 standard and smoke evaluated. Evidence in `results/v5/standard_release/runtime.json`. |
| V5-29 | Documentation | IN PROGRESS | Architecture, operation, calibration, safety, limitations and tradeoff plot are bundled. V5 notebook and remaining topics tracked. Evidence in `results/v5/standard_release/tradeoffs.png`. |
| V5-30 | Traceability | IMPLEMENTED | Section and detailed item register. Mixed sections retain in-progress status. Evidence in `docs/v5/requirements.csv`. |
| V5-31 | Deployment gates | IN PROGRESS | Simulation passes. Integration is partial. Four site gates require outside evidence. Evidence in `V5 gate table`. |
| V5-32 | Deliverables | IN PROGRESS | Software, artifacts, docs and reports present. Real hardware, provider and promotion lifecycle open. Evidence in `requirements matrix`. |
| V5-33 | Final verification | IN PROGRESS | Local regression, held-out analysis and mock verification. Physical claims withheld. Evidence in `results/v5 and V4 locks`. |
| V5-34 | Report | IMPLEMENTED | Measured results, gaps, commands and gate status are documented. Evidence in `results/v5`. |
| V5-35 | Execution rules | IMPLEMENTED | Existing artifacts preserved and only simulated actuator used. Evidence in `git diff`. |
