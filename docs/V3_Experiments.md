# V3 experiment protocol

The archived goal, tariff, randomized, and robustness splits are development evidence. Training and model selection use train and validation only. The final splits are reserved until Phase 9. They have independent seed ranges and byte-level hashes in the [holdout manifest](../results/v3/final_split_manifest.json).

Before Phase 9, record the selected configurations, policy file hashes, baseline parameters, safety flags and metric definitions using validation results. Evaluate each frozen scenario and controller once at the locked operating point. Record every termination. Publish those measurements as the headline tables. Keep all earlier test-split analyses exploratory. No retuning follows the final evaluation.

For each archived study, split, supervision mode and eligibility subset, Holm adjustment covers every baseline, candidate and reported cost and electricity metric in that family. Report raw signed-rank p-values, adjusted p-values, scenario-cluster bootstrap intervals, effect sizes and per-seed results. The smoke studies have no inferential role.

On the final nominal scenarios, replay the archived tariff PPO at each seed's earlier validation-selected checkpoint. Pair each new policy with the corresponding archived seed and scenario. This measures the change in policy cost with weather, plant, tariff and baseline calibration held fixed. Report it alongside T3's original percentage thresholds against PID and oracle MPC. For T4, report the PID success and cost contrasts on both the archived robustness split and the independent robustness holdout.

## Commands

Create the pinned environment with `uv venv --python 3.11 .venv` and `uv pip sync --python .venv/Scripts/python.exe requirements-lock.txt` on Windows. On Linux use `.venv/bin/python` for the environment interpreter. Substitute the project interpreter for `python` below.

```text
python -m pytest -q
python -m scripts.baseline_v3
python -m scripts.final_splits_v3
python -m scripts.evidence_v3
```

The baseline audit preserves the archived evidence. The [CPU budget](../results/v3/cpu_budget.json) distinguishes observed runtimes from projections.

## Goal-task experiments

The [archived diagnostic summary](../results/v3/goal_diagnostics_summary.json)
shows that the three low-success seeds still had much higher critic loss and
action dispersion late in training than the two consistent seeds. That pattern
motivates the ablations. The archived association alone cannot establish which
training intervention will help.

The [paired supervisor replay](../results/v3/goal_supervisor_audit.csv) records
the first episode's end, the matched supervised episode's end, and the energy
consumed during and after interventions. The supervisor uses proportional
temperature correction outside the measured band and hands control back to PPO
on re-entry. The excess electricity was concentrated after the unsupervised
episode would already have ended, particularly when the supervised policy ran
out the horizon without achieving the required hold. Energy on override steps
also includes work needed to recover from the policy's excursions. An observed
energy gap by itself does not establish an error in the thermal model.


The corrected reward charges a small time penalty per safe nonterminal decision and
pays a separate terminal goal bonus. All goal variants are evaluated under the
same physical goal, hold rule and corrected reference reward. The confirmation
starts from new model initializations using reproducible offsets to the five
candidate seed identities. It evaluates on the archived goal test for development
only, with both supervisor settings. The four v3 holdouts remain untouched.

Generate the diagnostics from the raw archived TensorBoard and episode logs:

```text
python -m scripts.goal_diagnostics_v3
```

The frozen release omits some raw training logs. On a clone, reproduce those
logs separately with `python -m scripts.train --mode full --variant goal_reward_fixed --model-root models/v3/archive_replay`,
then use `python -m scripts.goal_diagnostics_v3 --archive models/v3/archive_replay/goal_reward_fixed`.
Platform and resumed-training differences can affect regenerated trajectories.

Run each variant's smoke first, then start the full transition budget. Add
`--resume` after an interruption. Resume restores policy and optimizer weights and
normalization statistics, and starts fresh simulator episodes rather than
restoring the in-flight trajectories. The smoke CSV is execution evidence.

```text
python -m scripts.train_goal_v3 --smoke --variant goal_reference --variant goal_normalized --variant goal_optimizer --variant goal_entropy --variant goal_scaled --variant goal_shaped --variant goal_curriculum
python -m scripts.goal_report_v3 --smoke
python -m scripts.train_goal_v3 --variant goal_normalized --variant goal_optimizer --variant goal_entropy --variant goal_scaled --variant goal_shaped --variant goal_curriculum --variant goal_reference --resume
python -m scripts.goal_report_v3 --select
python -m scripts.train_goal_v3 --stage confirm --variant SELECTED_VARIANT --resume
python -m scripts.goal_report_v3 --evaluate-confirmation --validation-energy
python -m scripts.goal_evidence_v3
python -m scripts.goal_training_windows_v3
```

## Cross-plant experiments

The randomized reference and diagnostic oracle use identical train and validation
splits and training budgets. The oracle receives seven true plant and equipment
parameters, including the ramp limit. It has diagnostic value only. An oracle
gain would support partial observability as a contributor. A weak oracle would
leave training, reward and objective choices open as alternative explanations.

All deployable candidates receive the same measured temperature, applied
command, sensor validity, hour features and tariff forecast as the randomized
reference. The finite-history candidate adds past measurements, applied
commands, nominal thermal power estimates, measurement validity and a
temperature difference. The recurrent variant carries an LSTM state within each
episode. The identification variant uses forecast forcing and nominal command
power to update two effective thermal response coefficients. Those estimates
combine envelope and equipment uncertainty. The curriculum changes only
training scenario resets. The test and validation plants remain explicit.

The [feature audit](../results/v3/forecast_feature_ranges.csv) records ranges
for the training and validation splits. These are fixed-scale continuous
transforms without clipping. The audit reconstructs expected inputs from
sensor readings, issued forecasts, applied commands and estimator state. It
fails if more than 1% of any feature reaches its declared bounds or differs
from the unclipped physical transform beyond floating-point tolerance. It
also rejects non-finite values.

```text
python -m scripts.check_forecast_features_v3
python -m scripts.train_tariff_v3 --smoke --variant randomized_oracle --resume
python -m scripts.train_tariff_v3 --variant randomized_oracle --resume
python -m scripts.train_tariff_v3 --smoke --variant randomized_history --variant randomized_recurrent --variant randomized_identification --variant randomized_curriculum --variant randomized_reference --resume
python -m scripts.train_tariff_v3 --variant randomized_history --variant randomized_recurrent --variant randomized_identification --variant randomized_curriculum --variant randomized_reference --resume
python -m scripts.tariff_report_v3 --evaluate --sensitivity
```

The archived contrast table can be generated independently with
`python -m scripts.target_baseline_v3`. Confidence intervals resample scenarios,
with each scenario retaining all learned seeds. The table gives per-seed ranges
beside these intervals.


## Reproduce the work

Use the Python interpreter from the 3.11 CPU environment. The stage commands
use the same five training seed identities and checkpoint every validation
interval. Re-running a stage resumes partial runs. Run only one copy of a
given stage in the same workspace. The full and stage commands default to
three independent CPU seed workers. Use --jobs 1 when memory is constrained.
Every seed still runs its own smoke and full transition budget. Independent
SAC runs are scheduled early in the algorithm stage because they take the
longest on this CPU. The [SAC resume check](../results/v3/sac_resume_verification.json)
records the initial checkpoint failure and recovery. On resume, the optimizer
and replay buffer are restored and the simulator starts a fresh episode.
The [interruption record](../results/v3/training_interruptions.json) includes the
saved SAC replay and policy hashes for the two runs interrupted by a restart.
The timing tables count work through saved checkpoints. Discarded partial
windows and downtime are excluded. A resumed trajectory can change because
new episodes and random streams start after restoration.

On the training machine, `python -m scripts.training_audit_v3` checks each
full run against its local smoke reload, validation history and selected
policy bytes. The release keeps this audit in `results/v3/training_audit.csv`
and `results/v3/training_audit.json`. Training times for concurrent workers
overlap. Their sum measures worker time, so it exceeds elapsed wall time.
A released checkout omits intermediate training artifacts. Use the release
audit on that checkout to verify the reported comparisons without retraining.

| Workflow | Windows PowerShell | Linux |
| --- | --- | --- |
| Locked environment | `uv pip sync --python .venv\Scripts\python.exe requirements-lock.txt` | `uv pip sync --python .venv/bin/python requirements-lock.txt` |
| CI smoke | `.\.venv\Scripts\python.exe -m scripts.reproduce_v3 --smoke` | `.venv/bin/python -m scripts.reproduce_v3 --smoke` |
| Full run | `.\.venv\Scripts\python.exe -m scripts.reproduce_v3 --full` | `.venv/bin/python -m scripts.reproduce_v3 --full` |
| Dashboard | `.\.venv\Scripts\python.exe -m streamlit run app_v3.py` | `.venv/bin/python -m streamlit run app_v3.py` |
| Headless dashboard | `.\.venv\Scripts\python.exe -m scripts.check_dashboard_v3` | `.venv/bin/python -m scripts.check_dashboard_v3` |
| Tariff selectors | `.\.venv\Scripts\python.exe -m scripts.check_dashboard_v3 --matrix` | `.venv/bin/python -m scripts.check_dashboard_v3 --matrix` |
| Final readiness | `.\.venv\Scripts\python.exe -m scripts.final_evaluation_v3 --check-readiness` | `.venv/bin/python -m scripts.final_evaluation_v3 --check-readiness` |

The full budget can take more than a day on a single CPU. The SAC time in
[the budget estimate](../results/v3/cpu_budget.json) is an extrapolation from an
archived smoke run. There are separately resumable stages for goal, cross_plant,
control, stress and algorithms. Change the full-run flag to the desired stage,
for example `--stage cross_plant`.

The tariff selector check picks the last development scenario in each
profile, changes the price schedule and toggles supervision. It checks the
selected case, price sequence, controller identities, trace coverage and
finite metrics. It uses a fixed training seed for every available full
policy family. These are interface checks and carry no inferential weight.

### Notebook verification on a separate copy

The original notebooks write replay evidence to their own results directory.
Run from a clean release checkout. Export the Git index into a fresh temporary
folder so the notebook outputs leave all published artifacts intact. The
notebook kernel uses the project environment. The converter runs in an
isolated, versioned uv tool environment.

Windows PowerShell

```powershell
$copy = Join-Path $env:TEMP ('rl-notebooks-' + [guid]::NewGuid().ToString('N'))
$out = Join-Path (Get-Location).Path 'results/v3/notebook_checks/recheck'
New-Item -ItemType Directory -Force -Path $copy,$out
$prefix = $copy.Replace('\','/') + '/'
git checkout-index --all --prefix=$prefix
.\.venv\Scripts\python.exe -m ipykernel install --user --name rl-thermal-control
Push-Location $copy
try {
    foreach ($book in 'Project_Demo','Final_Project') {
        uv tool run --python 3.11 --from nbconvert==7.16.6 jupyter-nbconvert --to notebook --execute "notebooks/$book.ipynb" --ExecutePreprocessor.kernel_name=rl-thermal-control --ExecutePreprocessor.timeout=900 --output "$book.executed" --output-dir $out
        if ($LASTEXITCODE -ne 0) { throw "$book failed" }
    }
} finally { Pop-Location }
```

Linux

```bash
copy=$(mktemp -d)
out="$PWD/results/v3/notebook_checks/recheck"
mkdir -p "$out"
git checkout-index --all --prefix="$copy/"
.venv/bin/python -m ipykernel install --user --name rl-thermal-control
(
  set -e
  cd "$copy"
  for book in Project_Demo Final_Project; do
    uv tool run --python 3.11 --from nbconvert==7.16.6 jupyter-nbconvert --to notebook --execute "notebooks/$book.ipynb" --ExecutePreprocessor.kernel_name=rl-thermal-control --ExecutePreprocessor.timeout=900 --output "$book.executed" --output-dir "$out"
  done
)
```

The [notebook verification table](../results/v3/notebook_checks.csv) counts
executed code cells and error outputs. This check uses a local kernel.
The team must still verify Colab in a live runtime.

### Validation and archive reporting

Use `python -m scripts.goal_report_v3 --validation-energy` after training to
replay the selected goal checkpoints on validation and verify each recorded
win and emergency-stop count. The [per-seed table](../results/v3/goal_validation_per_seed.csv)
includes elapsed time because the electricity total stops at termination.
Goal runs use kWh. Tariff runs additionally report price-weighted cost.

Use `python -m scripts.thermal_audit_v3` to recalculate the physical accounting
checks and discount constants. To regenerate the validation-selected tariff
interventions and stress breakdown from completed runs, execute

```text
python -m scripts.tariff_mechanism_v3 --v3-control
python -m scripts.stress_breakdown_v3 --require-v3-stress
```

The published goal and tariff tables use a single Holm family over all final
paired contrasts. Each bootstrap draw resamples scenarios with all their
training seeds. A zero baseline has no defined percentage change.

### Residual policy comparison

The full-budget residual trial adds a bounded correction to feed-forward PID.
An MPC-based residual also passed the execution smoke. Its use of a beam search
at every environment step would substantially extend the CPU run. It remains
a smoke test and has no role in the efficacy comparison.

### Measured exploratory results

Archived PPO's tariff savings persisted under flat pricing. They fell slightly
when the schedule became steeper and the policy could respond to the new
prices. Repricing the original traces produced a different pattern. The
[paired tariff table](../results/v3/tariff_mechanism_summary.csv) separates these
effects and reports comfort, scenario-cluster intervals and Holm-adjusted
p-values. The [day trace](../results/v3/tariff_mechanism_day.png) shows the
predeclared first scenario.

The [MPC comparisons](../results/v3/mpc_randomized_summary.csv) give separate
results for fixed nominal, adaptive, and true-plant models. Model knowledge
provides an information advantage in the last setup. The finite beam search
does not guarantee an optimization bound for every scenario. The
[stress breakdown](../results/v3/stress_failure_breakdown.csv) separates
catastrophic endings, excess time outside the band and stress category.

### Artifact retention

The confirmation diagnostics and raw episode returns are available as gzip files.
The [confirmation log manifest](../results/v3/goal_confirmation_log_manifest.csv)
records SHA-256 digests and byte counts for both representations. Rebuild the
training windows with `python -m scripts.goal_training_windows_v3`. Use
`--archive-confirmation-logs` to check or regenerate the compressed copies.

After final publication, `python -m scripts.final_evaluation_v3 --verify-published`
checks the release tables, frozen scenarios and locked policy files without
opening simulator episodes. JSON hashes use LF line endings on both platforms.
Run `python -m scripts.audit_release_v3` to verify the complete scenario,
controller and seed grid, both success rules, the per-seed aggregates,
paired tests and target decisions. The release machine also runs
`python -m scripts.audit_release_v3 --ledger` to compare against the local
SQLite record of episode attempts. All these checks reuse recorded outcomes.
The complete reproduction script verifies these published measurements when
run from a released checkout.

Keep frozen artifacts in their existing paths. Publish small validation
summaries, paired comparisons and example figures with the branch. The raw
v3 smoke, intermediate checkpoint, replay-buffer and notebook outputs can be
regenerated. Keep those local or attach an appropriate versioned release asset
after confirming which artifacts are needed for independent reproduction.
[The size report](../results/v3/size_report.csv) and
[candidate list](../results/v3/deletion_candidates.csv) record what to review.
Regenerate them with `python -m scripts.size_report_v3`. Entries marked
**keep frozen** are inherited checkpoint directories. The local SAC buffer
estimate excludes the latest and validation-selected checkpoints and any
recovery points named in the interruption record. Removing a replay buffer
would prevent resuming that particular intermediate state. The inventory
command never removes files.
Team-side mentor, independent-machine and live Colab checks are in the
[manual checklist](Manual_Verification_Checklist.md).
