# V6 tariff recovery under sensor faults

Recovery V6 estimates the indoor temperature during a dropout or suspected stuck reading from the last available temperatures, outdoor temperature, and actually applied command. The estimate adapts from consecutive usable readings and is bounded around the last usable reading during an outage. The released RL actor supplies a limited economic correction to feedback in normal operation. The original Guarded V6 and the original checkpoints remain available for comparison.

## Fresh comparison

Each family contains 144 newly generated scenarios. All learned controllers ran the same five released seeds per scenario, with a separate PID run per scenario. Simulator supervision was disabled. Bills are in simulated tariff units. [Episodes](episodes.csv.gz) · [Summary](summary.csv) · [Seed results](per_seed.csv)

| Family | Shutdowns, Guarded to Recovery | PID shutdowns | Bill, Guarded to Recovery | PID bill | Tariff success, Guarded to Recovery |
|---|---:|---:|---:|---:|---:|
| OOD | 83/720 to 80/720 | 16/144 | 52.16 to 50.38 | 50.68 | 45.56% to 44.58% |
| Stress | 70/720 to 70/720 | 14/144 | 36.33 to 35.11 | 36.50 | 76.53% to 74.03% |
| Randomized | 0/720 to 0/720 | 0/144 | 38.72 to 37.30 | 39.49 | 99.31% to 99.31% |
| Nominal | 0/720 to 0/720 | 0/144 | 29.44 to 28.26 | 30.08 | 100.00% to 100.00% |

The OOD shutdown reduction was **0.42 percentage points**, with a paired scenario bootstrap interval of **−1.11 to 0.00 points** for Recovery minus Guarded V6 and Holm-adjusted signed-rank `p = 1.0`. Recovery recorded 16 OOD shutdowns for each seed, compared with 16–18 for Guarded V6. Fourteen OOD scenarios forced shutdown in the offline physical envelope and accounted for 70 shutdown runs. The other ten Recovery shutdowns were under heat pulses or stuck sensors. The certificate alone cannot establish whether each of those ten was avoidable. [Paired contrasts](paired.csv) · [Stress breakdown](by_stress.csv)

In the stress family, the physical envelope certified all 70 shutdown runs as forced by the simulated loads and HVAC capacity. Recovery retained the same shutdown count as both baselines per seed. It accumulated more out-of-band time than Guarded V6 in both priority families, from **142.57 to 147.91 minutes** in OOD and from **20.83 to 21.27 minutes** under stress. [Summary](summary.csv)

On days completed by PID and every Recovery seed, Recovery cost **53.62** versus **53.85** for PID in OOD, and **37.18** versus **38.63** under stress. On the full fresh split, the paired mean bill difference versus PID was **−0.30** in OOD (95% interval **−1.51 to +1.12**) and **−1.39** under stress (**−1.72 to −1.03**). The observed mean stayed below PID in both families. The OOD interval still allows higher mean cost on other samples. [Completed-day costs](completed_days.csv) · [Paired contrasts](paired.csv)

## Selection and reproducibility

The experiment screened candidate recovery rules on validation A with two released seeds. The leading four by the screening decision were then replayed with all five seeds on validation B. Selection required the mean bill to stay within PID's observed bill in each priority family, across all scenarios and the subset of days completed by both methods. Among candidates meeting that budget, the score favored fewer shutdowns and better comfort. The protocol and selected parameters were locked before reading the fresh scenarios. [Screening](screen_rank.csv) · [Selection](selection.json) · [Holdout manifest](holdout.json)

From the repository root with the pinned environment active, use the same commands on Windows or Linux.

```sh
python -m pytest -q tests/test_recovery_control_v6.py
python -m pytest -q
python -m scripts.audit_release_v6
python -m streamlit run app_v6.py
```

The experiment ran `python -m scripts.compare_recovery_v6 select`, followed by `python -m scripts.compare_recovery_v6 holdout`. Both commands protect the published run from replacement. The dashboard includes the fresh results and a development-scenario replay. All results describe the synthetic single-zone simulator; manual and equipment verification are tracked separately. [Manual verification](../../../docs/Manual_Verification_Checklist.md)
