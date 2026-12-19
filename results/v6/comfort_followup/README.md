# Comfort V6 follow-up

This experiment evaluated eight settings of the released causal Comfort V6 controller. The selection used two checkpoint seeds on validation A and all five seeds for the shortlist on validation B. The conservative setting kept the observed bills below PID and matched Comfort V6's shutdown and comfort rates on both development families. With no development gain, it progressed as an experimental candidate. The holdout contained 384 scenarios per priority family plus 96 each for nominal and randomized regression checks. The larger priority samples reduce scenario-level cost uncertainty. The selection record includes projected precision from paired development variability.

| Family | Comfort Follow-up | Comfort V6 | Guarded V6 | Recovery V6 | PID |
|---|---:|---:|---:|---:|---:|
| OOD tariff success | 54.17% | 52.92% | 54.11% | 50.05% | 55.73% |
| Stress tariff success | 75.78% | 76.15% | 75.63% | 73.70% | 76.30% |

The follow-up recorded 223 OOD shutdowns versus 224 for Comfort V6 and 190 stress shutdowns for both. OOD success improved in the sample, with PID still leading. Stress success fell versus Comfort V6. The joint comfort target was missed, so the experiment remains an alternative in the dashboard.

The overall mean bill was 48.36 versus PID's 49.56 in OOD and 35.18 versus PID's 36.01 under stress. All four one-sided cost checks met the criterion, including jointly completed days. On those days the bill differences versus PID were −1.40 in OOD and −0.88 under stress, with upper 95% bounds of −1.07 and −0.79. The 1.25 percentage point OOD success gain versus Comfort V6 was inconclusive after adjustment (Holm p = 1.0, pointwise paired 95% interval +0.05 to +2.60 points). [One-sided bounds](cost_bounds.csv) · [Paired evidence](paired.csv) · [Seed summaries](per_seed.csv)

The five historical uncertified OOD shutdown runs came from one heat-pulse scenario replayed with all five seeds. The sensor remained usable and the HVAC command reached saturation in every replay. The historical trace includes step-level excursions, sensor and observer state, requested and applied commands, slew, weather, hidden load and shutdown timing. Simulator truth fields are offline diagnostics. The physical envelope did not establish that these runs were unavoidable. [Failure traces](historical_shutdown_traces.csv) · [Completed comfort failures](historical_completed_failures.csv) · [Recomputed baseline](historical_baseline.csv)

From the repository root in the pinned Python environment on Windows or Linux, the campaign used:

```sh
python -m scripts.trace_comfort_followup_v6
python -m scripts.comfort_followup_v6 select
python -m scripts.comfort_followup_v6 holdout
python -m pytest -q
python -m scripts.audit_release_v6
python -m scripts.check_dashboard_v6
```

Selection and holdout execution protect the published run from replacement. The existing releases stay available. Results apply to the synthetic simulator.
