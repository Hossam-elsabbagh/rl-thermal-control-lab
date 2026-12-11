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
