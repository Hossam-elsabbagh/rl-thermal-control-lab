# V3 experiment protocol

The archived goal, tariff, randomized, and robustness splits are development evidence. Training and model selection use train and validation only. The final splits are reserved until Phase 9. They have independent seed ranges and byte-level hashes in the [holdout manifest](../results/v3/final_split_manifest.json).

Before Phase 9, record the selected configurations, policy file hashes, baseline parameters, safety flags and metric definitions using validation results. Evaluate each frozen scenario and controller once at the locked operating point. Record every termination. Publish those measurements as the headline tables. Keep all earlier test-split analyses exploratory. No retuning follows the final evaluation.

For each archived study, split, supervision mode and eligibility subset, Holm adjustment covers every baseline, candidate and reported cost and electricity metric in that family. Report raw signed-rank p-values, adjusted p-values, scenario-cluster bootstrap intervals, effect sizes and per-seed results. The smoke studies have no inferential role.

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

\`\`\`text
python -m scripts.goal_diagnostics_v3
\`\`\`

The frozen release omits some raw training logs. On a clone, reproduce those
logs separately with \`python -m scripts.train --mode full --variant goal_reward_fixed --model-root models/v3/archive_replay\`,
then use \`python -m scripts.goal_diagnostics_v3 --archive models/v3/archive_replay/goal_reward_fixed\`.
Platform and resumed-training differences can affect regenerated trajectories.

Run each variant's smoke first, then start the full transition budget. Add
\`--resume\` after an interruption. Resume restores policy and optimizer weights and
normalization statistics, and starts fresh simulator episodes rather than
restoring the in-flight trajectories. The smoke CSV is execution evidence.

\`\`\`text
python -m scripts.train_goal_v3 --smoke --variant goal_reference --variant goal_normalized --variant goal_optimizer --variant goal_entropy --variant goal_scaled --variant goal_shaped --variant goal_curriculum
python -m scripts.goal_report_v3 --smoke
python -m scripts.train_goal_v3 --variant goal_normalized --variant goal_optimizer --variant goal_entropy --variant goal_scaled --variant goal_shaped --variant goal_curriculum --variant goal_reference --resume
python -m scripts.goal_report_v3 --select
python -m scripts.train_goal_v3 --stage confirm --variant SELECTED_VARIANT --resume
python -m scripts.goal_report_v3 --evaluate-confirmation
\`\`\`
