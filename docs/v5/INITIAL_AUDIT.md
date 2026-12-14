# V5 initial audit

Base commit `e70dcf9`, branch `production-readiness-v5`. V4 release verification
recorded 120 passing tests locally and passing Windows, Ubuntu and Docker jobs.
The baseline re-run passed 120 tests in 114.47 seconds on Windows in the pinned CPU venv.
Keep all V4 source used
by evaluation locks, datasets, policies, and reports byte-compatible.

| Priority | Finding | Root cause and location |
|---|---|---|
| Critical | The simulator supervisor can be toggled from the UI | `environment/batch_v4.py` mixes observation, dynamics, override and actuator dispatch. V4 is research software. |
| Critical | Repeated valid 22 °C readings never increment the missing counter | `controllers/residual_v4.py` only uses the observation validity flag and has no freshness or excitation check. |
| Critical | A mock-ready software loop and a field-ready device are different deliverables | Dashboard launches synchronous rollouts. There is no persistent control service, confirmed device state or commissioned interlock. |
| High | Changed forecast noise can hit an old cache | `controllers/feedback_v4.py` keys on horizon and prices. Changing noise while reusing a bank produces stale data. |
| High | Synthetic forecasts include future truth plus random noise | `environment/tariff.py` and V4 forecast tables are research inputs. Operational inputs require issue and availability timestamps. |
| High | Day resets and simplified dynamics | `environment/plant.py` uses one thermal mass. V4 jobs reset room and recurrent states daily. Equipment has fixed capacity and conversion efficiency. |
| High | Research cost omits demand and wear | Experimental objectives vary between goal, study and tariff. Termination can truncate billing. Historical metrics are versioned. |
| High | Residual improvement is small | Matched audit reports 0.27% incremental nominal savings and 60.75% versus 61.75% extreme tariff success. Equivalent forecast PI is the relevant ablation. |
| Medium | Existing Docker entry point is a smoke test | Keep it for the archive and add a separate mock control image and read-only monitoring. |

The inventory includes legacy thermostat, PID and SB3 PPO, V2/V3 tariff
forecast feedback and MPC, V3 adaptive MPC and archived learning pipelines,
V4 feedback shooting MPC and adaptation, neural comparison actors and
the constrained GRU residual over PI. V4 locks include comparator source.
Legacy goal rewards use discrete terminal and unsafe terms. Tariff rewards
trade cost, temperature excursions and movement. V4 residual training adds
tracking and exposure multipliers. Software interlocks belong outside these objectives.

Implementation order is typed inputs, forecast and sensor validation,
safety and actuator contracts, control service, continuous RC simulation,
fault tests, comparisons, monitoring and deployment packaging.
Field measurements, device specifications, a physical test rig,
independent protections and site authorization are external prerequisites.
