# V6 reproducibility and remaining checks

The V6 branch starts at V4 commit `e70dcf9`. Use the repository's pinned
Python 3.11 environment. The training protocol uses CPU, explicit training
seeds and scoped scenario RNG. PyTorch's deterministic mode is enabled in
the campaign workers. One regression saves and resumes a seed and compares
the resulting CPU actor parameters exactly.

## Windows PowerShell

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.audit_release_v6
.\.venv\Scripts\python.exe -m pure_v6.final summarize
.\.venv\Scripts\python.exe -m scripts.v6_protocol output/v6-independent --workers 4
.\.venv\Scripts\python.exe -m streamlit run app_v6.py
```

## Linux

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m scripts.audit_release_v6
.venv/bin/python -m pure_v6.final summarize
.venv/bin/python -m scripts.v6_protocol output/v6-independent --workers 4
.venv/bin/python -m streamlit run app_v6.py
```

The audit recalculates statistics from immutable episode rows. Independent
training writes under `output/`, uses only development sets and can
resume optimizer state. Inference and endpoint optimizer artifacts have
separate files. Git line endings are canonicalized for text manifests.
Training duration is host dependent. Workflow status reports cross-platform
verification.

## Scope limits

- The learned actors use one synthetic building zone. The forecast is a
  noisy persistence surrogate and does not establish field performance.
- Training budgets, a bounded GRU history, three algorithms, five forecast
  horizons, reward shaping and one constraint multiplier were examined.
  An exhaustive architecture sweep, automatic hyperparameter optimization,
  privileged critic training and adversarial curricula remain open.
- Expert-based and differentiable methods are represented by the archived
  Tier B runs. V6 includes a matched residual hybrid reference but did not
  train new expert-guided recipes.
- The approved campaign uses the local CPU. There is no V6 GPU convergence
  comparison.
- An independent physical machine reproduction, live Colab execution and
  mentor approval require separate evidence. See the
  [manual checklist](../../../docs/Manual_Verification_Checklist.md).
