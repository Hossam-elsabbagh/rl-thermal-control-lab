# Comfort V6 holdout evaluation

Comfort V6 uses the released five tariff actors and the sensor-recovery observer. It smooths noisy readings, combines measured temperature movement with an estimated thermal response, and reserves more corrective action as the projected temperature approaches the comfort boundary. During an outage, the feedback uses an estimated temperature and blends the last valid effort with an estimated balancing action. It uses the controller's causal observations. [Controller source](../../../scripts/comfort_control_v6.py)

## Measured results

The fresh evaluation contains 192 OOD, 192 stress, 96 randomized, and 96 nominal scenarios. The learned controllers each ran the same five seeds per scenario and PID ran once. Simulator supervision was disabled. A tariff success requires completing the day without shutdown and spending at most 14.4 minutes outside the comfort band. [Episode rows](episodes.csv.gz) · [Summary](summary.csv) · [Seed results](per_seed.csv)

| Family | Guarded V6 success | Recovery V6 success | Comfort V6 success | Shutdowns per learned controller | Comfort V6 bill | PID bill |
|---|---:|---:|---:|---:|---:|---:|
| OOD | 51.56% | 49.38% | 50.31% | 115/960 | 50.78 | 51.16 |
| Stress | 82.81% | 80.94% | 83.02% | 95/960 | 33.37 | 34.33 |
| Randomized | 96.88% | 96.88% | 96.88% | 0/480 | 37.36 | 38.94 |
| Nominal | 100.00% | 100.00% | 100.00% | 0/480 | 29.25 | 30.63 |

Against Recovery V6, tariff success improved by **0.94 percentage points** in OOD and **2.08 points** in stress. The paired scenario bootstrap intervals were **0.00 to 2.19** and **0.52 to 4.17** points, respectively. Both Holm-adjusted signed-rank p-values for success were **1.0**, so the observed success gains remain uncertain. Mean outside time fell from **131.01 to 125.30 minutes** in OOD and from **15.50 to 13.50 minutes** under stress. Guarded V6 still had higher observed OOD success, while its OOD bill exceeded PID's on these scenarios. [Paired comparisons](paired.csv) · [Summary](summary.csv)

Comfort V6's mean bill stayed under PID in both priority families. For days completed by PID and all five Comfort V6 seeds, mean costs were **55.57 versus 55.92** in OOD and **35.57 versus 36.58** in stress. The all-run paired mean bill difference was **−0.39** in OOD (95% interval **−1.08 to +0.40**) and **−0.97** in stress (**−1.16 to −0.76**). The OOD interval allows the population mean cost to exceed PID's. [Completed days](completed_days.csv) · [Paired comparisons](paired.csv)

Both shutdown counts matched Guarded and Recovery. The offline physical envelope certified **110 of 115** OOD shutdown runs and **all 95** stress shutdown runs as forced by the simulated conditions and available HVAC power. The remaining five OOD shutdowns lack that certificate. Nominal and randomized success matched both earlier controllers. [Failure breakdown](by_stress.csv) · [Decision](decision.json)

## Selection and verification

Ten settings were screened on validation A using two checkpoint seeds. Five progressed to validation B using all five seeds. Selection required both priority families to remain within PID's mean bill, including on jointly completed days. It also required shutdown rates at or below both earlier learned controllers. The score maximized the smaller comfort success improvement over Recovery V6 across the two priority families. The balanced setting was locked before reading the new scenarios. [Validation A ranking](rank_a.csv) · [Validation B ranking](rank_b.csv) · [Selection](selection.json) · [Holdout manifest](holdout.json)

Use the pinned Python 3.11 environment from the repository root on Windows or Linux.

```sh
python -m pytest -q tests/test_comfort_control_v6.py
python -m pytest -q
python -m scripts.audit_release_v6
python -m streamlit run app_v6.py
```

The experiment ran `python -m scripts.compare_comfort_v6 select` followed by `python -m scripts.compare_comfort_v6 holdout`. Those commands refuse to replace the published selection or rerun the published holdout in place. The dashboard provides the holdout summary and a separate development replay. Results describe the synthetic simulator. [Manual verification](../../../docs/Manual_Verification_Checklist.md)
