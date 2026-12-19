# Comfort parity experiment

Eight causal configurations of the existing Comfort controller were screened on validation A. The five shortlisted settings were evaluated on validation B using all released checkpoint seeds. The ranking preferred unchanged shutdowns and bills at or below both PID and Comfort Follow-up, including matched completed days, then the smallest comfort deficit versus PID. No shortlisted configuration met the combined development constraints. The least-violating candidate, smooth_balance, used stronger ordinary noise filtering, less temperature setback and more model weight during outages. It was frozen as an experimental candidate.

| Family | PID success | Comfort Follow-up success | Experimental success | Follow-up shutdowns | Experimental shutdowns |
|---|---:|---:|---:|---:|---:|
| OOD | 56.25% | 54.95% | 55.52% | 205/1,920 | 204/1,920 |
| Stress | 77.34% | 76.56% | 76.56% | 190/1,920 | 190/1,920 |

Success stayed below PID in both priority families. Shutdowns met the criterion relative to Comfort Follow-up. Mean bills remained below PID but increased relative to Comfort Follow-up, from 50.61 to 51.03 in OOD and from 36.76 to 37.14 under stress. The combined target was missed. Comfort Follow-up remains the incumbent. [Summary](summary.csv) · [Paired intervals](paired.csv) · [Cost bounds against PID](cost_bounds.csv) · [Matched completed days](completed_days.csv)

The fresh holdout has 384 independent scenarios per priority family and 96 each for nominal and randomized checks. Five released actor seeds share each scenario. [Selection](selection.json) · [Holdout manifest](holdout.json) · [Per-seed outcomes](per_seed.csv)

Run from the repository root in the pinned Python environment. The selection and holdout commands protect the published run from replacement.

```sh
python -m scripts.comfort_parity_v6 select
python -m scripts.comfort_parity_v6 holdout
python -m pytest -q
python -m streamlit run app_v6.py
```
