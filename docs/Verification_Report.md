# Verification report

## Repository release checks

| Check | Release evidence |
|---|---|
| Test suite and clean Git export | 42 tests passed in the final suite, including a chart timing regression test. Both archived-study audits passed from exported files, including checkpoint and input hashes. |
| Jupyter notebooks | The final notebook passed all 8 code cells, replaying 3,232 controller episodes across the study and challenge splits. The demonstration notebook passed all 5 code cells. [Replay coverage](../results/final_notebook/coverage.csv) |
| Dashboard | 88 combinations of ambient profile, disturbance and supervision ran with three controllers for 264 outcomes. [Dashboard preset matrix](../results/final_notebook/dashboard_presets.csv) |
| Goal challenge | 804 episodes passed transition-level reward, termination, heat balance and energy checks. This covers the held-out nominal and robustness splits plus every dashboard preset with default and custom goal settings. [Nominal](../results/goal_challenge/episodes.csv), [robustness](../results/goal_challenge/robustness_episodes.csv), [preset matrix](../results/goal_challenge/preset_matrix.csv) |
| Thermal model | 20 analytical case and solver-step combinations passed. A fresh 1,728-step BOPTEST FMU run matched the saved reference byte for byte. The SimpleRC comparison reproduced an RMSE of 0.010616 °C at the project solver step of 50 s. [Analytical results](../results/accuracy/analytical_summary.csv), [BOPTEST comparison](../results/accuracy/boptest_reference/comparison.csv) |
| Reinforcement learning | Gymnasium and Stable-Baselines3 checks passed. A fresh 4,000-transition goal PPO run saved and reloaded its policy and normalizer and performed held-out inference. The five archived main policies also passed observation normalization checks. |
| Parameter sensitivity | 64 parameter combinations and 640 PPO–PID pairs were rerun. The paired-savings eligibility count stayed at zero under both supervision settings. [Sensitivity summary](../results/accuracy/sensitivity_summary.csv) |
| English interface and charts | All 12 RL lessons were exercised. Browser checks covered worked numerical targets, desktop and mobile chart sizing, fit-to-data, zoom, fullscreen and reset. |

These checks verify the implementation and the documented simulation cases. The BOPTEST evidence compares two simulated models. The retained goal PPO policy reached the goal in 4 of 16 held-out nominal cases per supervision setting.

## Scope

The requirement counts and status definitions are recorded in [Requirement Traceability](Requirements_Traceability.md). PASS requires executed evidence. FAIL means a verification failed. NOT RUN means verification has yet to run. BLOCKED identifies the missing external evidence. Implementation and verification are tracked separately.

The register contains 28 groups. The 26 local implementation and delivery groups were implemented and verified. The independent-machine rehearsal remains NOT RUN and external mentor and team approval is BLOCKED pending the participants. The final register contains zero FAIL entries.

## Checks executed

| Check | Evidence | Status |
|---|---|---|
| Proposal review | Four pages rendered and examined, including original equations, project phases, personnel, references and milestones. Text extracted and reviewed again during implementation audit. | PASS |
| Core and official API checks | Tests cover manual heat and electrical cases, Euler refinement, temporary substep violations, deterministic replay, compliant actions/observations, episode flags, tuning/evaluation guards and nominal replay. Gymnasium and SB3 checkers passed. | PASS |
| Main and clean dependency environments | 23 Pytest tests passed, zero failed. The same suite passed after a new Windows venv was populated from the dependency lock. Third-party deprecation warnings are visible in the logs. | PASS |
| PPO workflow | Three smoke agents each collected 4,000 transitions. Action reproducibility, normalization persistence, constant normalization count during evaluation and resumed training were checked. | PASS |
| Smoke study outputs | 24 paired nominal, 60 robustness and 24 ablation episodes were recomputed from saved step traces and checked against scenario and model hashes. Smoke outcomes only establish execution. | PASS |
| Full PPO budgets | Five main and ten ablation runs reached exactly 500,000 transitions each. Checkpoint choice, saved normalization pairs, optimizer settings and TensorBoard losses were audited. | PASS |
| Frozen full studies | Independently recomputed 224 nominal, 420 robustness and 480 ablation summaries from per-decision traces. Checked identical forcing, unique pair keys, model/normalization hashes and scenario and training config hashes. | PASS |
| Live app | Local health endpoint, Playwright validation of a plotted comparison with all three controllers, CSV download with 288 decisions per controller, and 390 px page width without viewport overflow. Full robustness metrics opened in the research tab. Automated invalid input and unavailable model checks passed. | PASS |
| Demonstration notebook | All five code cells ran in the installed project Jupyter kernel. The saved notebook includes the comparison table and plotted traces from the full seed-11 PPO checkpoint. [Execution log](../results/logs/notebook_jupyter.txt) | PASS |
| Cross-machine installation and Colab execution | A local fresh environment was available. External machine and live Colab execution remain unverified. | NOT RUN |
| Mentor and team approvals | Checklist, milestones and recording template prepared. Actual agreements, feedback and sign-off require the named participants. | BLOCKED |

See [Pytest evidence](../results/logs/pytest.txt), [clean install evidence](../results/logs/fresh_install_pytest.txt), [notebook evidence](../results/logs/notebook_local.txt), [live simulation browser log](../results/logs/playwright.txt), [research tab browser log](../results/logs/research_browser.txt) and [smoke artifact audit](../results/logs/quick_verification.txt).

## Defects and revisions

- Browser review found that temperature scale and legend placement obscured small tracking differences and truncated legend labels on narrow screens. Charts now use data-driven temperature scales, a compact legend, explicit units, consistent controller colors and unique shared ambient and load traces.
- The browser initially emitted Vega extent warnings during loading and re-rendered after CSV export. Explicit chart domains and a download-only action removed those issues in the final browser run.
- Early pipeline rehearsal used the designated final nominal file for API/output checks. No value from that rehearsal informed tuning or training. Separate synthetic smoke splits are now the default for every quick experiment.
- A timing pilot measured roughly 13 seconds per 25,000 transitions with eight batched environments, versus roughly 37 seconds using a single environment under concurrent CPU load. Single-environment attempts were preserved as pilots. All full evidence uses the eight-environment protocol.
- Model-load errors, missing model pairs and invalid temperature limits now produce visible errors in the application. Changes in the scenario and plant relative to the training distribution are flagged.

## Scientific results and latency

Each seed (11, 29, 47, 71 and 101) collected 500,000 transitions per variant. The main experiment collected 2,500,000 transitions and ablations collected 5,000,000. All 15 full runs completed. Per-seed training duration, checkpoint selection, model hashes and the complete result tables are in [Experimental Results](Experimental_Results.md) and the [full audit log](../results/logs/full_evaluation_and_verification.txt).

The 16 nominal scenarios had no operating-band violations for any controller. Mean electricity was 29.46 kWh for thermostat, 27.49 kWh for PID and 27.37 kWh for PPO. Mean eligible paired savings were 10.43% and 0.47% versus thermostat and PID respectively. The 30 robustness cases exercised 10 stress types. PPO's single dropout catastrophe disappeared with supervision, while infeasible loads caused catastrophes for all controllers. Removing the energy penalty increased mean nominal consumption by 0.124 kWh. Removing the command variation penalty increased mean variation by 12.57.

On the Intel Core i5-1135G7 with one Torch thread, 1,500 measurements followed 200 warm-up calls. Normalization and prediction took 0.381 ms median and 0.996 ms p95. End-to-end prediction plus one simulator decision took 0.441 ms median and 1.183 ms p95. The seed-11 policy file was 76,238 bytes and its normalization file 2,821 bytes. [Machine and benchmark details](../results/full/benchmark.json).

## Reproduction and remaining validation

See [Install and launch](../README.md#install-and-launch-on-windows) and [Reproduce](../README.md#reproduce) for exact PowerShell commands. Use the [Mentor Review](Mentor_Review.md) to validate capacity, conductance, equipment power, efficiency, COP, operating and catastrophic bounds, ramp, sensor assumptions and reward priorities. See the [Technical Report](Technical_Report.md) for the assumptions and study design.

