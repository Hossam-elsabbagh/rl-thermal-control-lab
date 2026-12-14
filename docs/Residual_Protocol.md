# Constrained recurrent control

This is a follow-up to the V4 tariff study. The goal policy and all V4 final runs stay locked.
The training configuration is [residual_v4.json](../config/residual_v4.json). The
[preflight record](../results/v4/residual/protocol.json) fixes the source hashes.

## Before evaluation

* The GRU receives measured temperature and trend, the integral term, applied power fraction,
  issued weather and load forecasts, time and tariff information, estimated noise, response
  and missing-sensor duration. The actor samples a latent setpoint correction every half hour.
  A bounded transform adds at most 0.38 °C in either direction before risk attenuation.
  The inner loop uses anti-windup PI, the project's PID convention with derivative gain zero.
  It applies a thermal guard, anticipates load peaks, recovers from cold starts and estimates
  forcing during missing readings. Evaluate it with zero learned correction as an ablation.
* Each five-minute reward is the negative sum of tariff cost, absolute tracking error,
  quadratic excess error above 0.66 °C, command variation, fraction outside and shutdown cost.
  Add two Lagrangian penalties on error and exposure relative to 0.65 °C and 0.5%.
  Update nonnegative multipliers by projected ascent on the mean observed episode violations.
  These are training targets. Success still requires a completed day without shutdown and
  at most 14.4 minutes outside 20–24 °C. Study additionally requires MAE at most 0.8 °C.
* Sample nominal cases first, then increase the mixture of randomized equipment,
  stress cases and extreme equipment until the four groups have equal sampling probability.
  The extreme family is now represented in training. Its new cases test transfer to
  different rooms in that family. They do not establish transfer to an unseen distribution.
* A 16-room smoke test must reach 4,000 active decisions before each full job.
  Compare 68 updates with 256 rooms against 136 updates with 128 rooms. Each PPO epoch
  processes 64 complete room trajectories per minibatch. These recipes match the planned
  decision budget and optimizer step count. The smaller rollout refreshes the on-policy
  data twice as often. Early shutdowns reduce the active count below the scheduled count.
* Both search candidates use the original five neural search seeds and advance from
  validation A to a disjoint validation B. On B, score 100 × tariff success + 50 × study
  success − cost − 0.08 × minutes outside − 150 × shutdown. Rank the mean across domains
  by its lower 2.5th bootstrap percentile. Sample whole scenarios within domain, averaging
  over seeds first. Retrain the selected recipe on five independent training seeds.

## Audit

Freeze the selected weights, comparators, cases and code before opening any new audit
trajectory. Compare the confirmation runs with the prior Kaggle actors, original structured
V4 confirmation policies, PID, feed-forward PID, thermostat, nominal MPC, the explicitly
privileged MPC and the zero-correction controller. Supervision is off. Compare old and
new search runs separately on A. No replacement or post-audit tuning.

Calculate paired differences by scenario with all seeds retained. Use 10,000 bootstrap
replicates, signed-rank tests and Holm correction. Report the seed spread separately.
Audit equipment limits after evaluation using maximum feasible heating and cooling,
including ramp limits. The resulting bound can certify some failures as unavoidable.
An inconclusive bound does not establish that a failed episode was controllable.

The new bank contains 80 days per family. The disjointness check uses both seeds and
scenario fingerprints. In the CSVs, `test` denotes the nominal family and `ood` denotes
extreme equipment. Use the family-specific V4 baseline settings. The prior GPU weights
use the earlier search seeds. Only the comparison on development A matches training
seeds between experiments. The audit pairs scenarios, averaging over each algorithm's
own seeds first. The bootstrap intervals describe variation across days at those weights.

For reproduction on B, a confirmation seed must lose at most five percentage points
in tariff success, increase mean cost by at most 5% and add at most ten minutes of
exposure, relative to the selected search average, in every domain. These are the V4
tolerances. A failed seed stays in the audit. The cost analysis includes all runs and
an additional table restricted to scenarios completed by every seed in each comparison.
The latter table addresses truncated bills, with different subsets possible by comparator.

## Reproduction

Use Python 3.11 with `requirements-lock.txt`. On Windows, replace `python` with
`.\.venv-v4-clean\Scripts\python.exe` and on Linux use `.venv/bin/python`.

* `python -m scripts.v4_residual_audit freeze` checks the audit archive. On first use
  in an empty study it generates that archive without running any controllers.
* Run [the bundled notebook](../notebooks/Thermal_Residual_PPO_T4.ipynb) on Kaggle
  on two T4 GPUs. Two workers distribute separate seeds across the devices. NumPy
  integrates the rooms on CPU and PyTorch trains the GRU on CUDA. Each worker
  checkpoints its optimizer, random states, training curve and multipliers every ten
  updates and at completion. Resume uses the same working directory and configuration.
* In an independent output directory, import with
  `python -m scripts.v4_residual_audit validate --archive "results.zip"`.
  Imported raw files are immutable. A new training run needs a separate checkout
  without the previous GPU outputs. GPU kernels and Kaggle's image can change.
* To check the saved weights, run `python -m scripts.v4_residual_audit validate`.
  This repeats development inference on CPU, checks selection and reports the maximum
  absolute CPU versus GPU discrepancy for each metric. It never simulates audit cases.
* The original evaluator used `python -m scripts.v4_residual_audit audit` once,
  after validation. A digest lock precedes all trajectories. Never rerun it for the release.
  Use `python -m scripts.v4_residual_audit tables` to check and summarize cached
  trajectories. The latter command never calls the simulator.
* `python -m scripts.v4_residual_cpu --summarize` verifies the separate CPU search,
  compares its validation A trials to the prior GRU and to zero correction, and joins
  CPU and GPU development scores by recipe, seed, split and family when available.
  The repeat ran while waiting for Kaggle. Its results have no role in selection.
  To train the CPU repeat from scratch in a study without those outputs, omit
  `--summarize`. Both workers resume from checkpoints. The raw CPU curves and
  validation rows are archived under `results/v4/residual/cpu/`.
* `python -m scripts.v4_residual_effect` compares the selected GRU and zero correction
  on validation B. Within each day it pairs decisions only while both trajectories
  are active. `python -m scripts.v4_residual_report` draws the figure and renders
  the tables from cached results. `python -m scripts.v4_residual_dashboard` runs
  headless UI checks. To explore development scenarios, launch
  `python -m streamlit run app_v4.py`.

## Outcome

The [Kaggle run](https://www.kaggle.com/code/hossamnabil202202228/thermal-lab-constrained-gru-ppo-and-pid)
completed on two Tesla T4 devices. The selected frequent-update recipe replicated on
all five fresh training seeds on B. The recorded software versions differ from the
pinned local CPU environment. CPU development replay reproduced every tariff, study
and shutdown label. See the [audit and seed tables](../results/v4/residual/tables.md).

The hybrid improved nominal and stress cost against the earlier GRU, while the earlier
GRU still tracked 22 °C more closely in both families and passed more stress days.
On randomized equipment, the hybrid matched PID's pass rate at lower cost but had
higher tracking error. Nominal MPC and structured V4 retained lower nominal costs
with larger tracking errors. The learned correction added 0.27% nominal savings over
the same forecast PI loop with correction disabled. Success and safety were nearly
identical with either loop. The batch comparison estimates the combined effect of
parallel rollout width and update frequency. The hybrid combines several other
changes, so the experiment does not isolate each contribution.

On extreme equipment, the hybrid passed 60.75% under the tariff rule, compared with
61.75% for the earlier GRU and 61.25% with the correction disabled. The physical
bound rules out passing at least 24 of 80 extreme days. The hybrid still failed 37
of 400 extreme runs beyond that bound. Heat pulses and sensor noise produced most
of these additional failures. All observed hybrid shutdowns were physically forced.
The evaluation is synthetic and single-zone. This experiment covers tariff and study.
The separate goal evidence remains in the [V4 results](V4_Results.md).
