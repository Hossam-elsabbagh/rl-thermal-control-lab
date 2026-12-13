# Development diagnosis

Archived nominal goal runs had 100 shutdowns in 160 trials.
96 reached the cold stop. Mean saturation during failures
was 52.968% versus 0.000% in wins.
The old terminal cost did not distinguish a shutdown from another unsafe step.
This is consistent with poor recovery incentives. It does not establish intent or prove causality.
On OOD the longest mean excursions in minutes were

stress_type
high_conductance    334.772430
ambient_jump        329.533010
unseen_weather      313.409067
sensor_noise        309.504261
sensor_dropout      266.992760
infeasible_load     185.073014
cold_start          144.442382
high_capacity        80.311126
low_capacity         75.765128
heat_pulse           58.379068

Control priorities are feedback with limited changes, a terminal cost, a dense potential,
and a separate comfort budget. True parameters previously failed to remove the validation gap.
Loss and exploration windows are archived in archived_training.csv. The old tariff runs did
not store advantages or full per-update optimizer diagnostics. They cannot be reconstructed
from checkpoints. New policy searches report their own update statistics.

![Same input for each seed and PID](failure_traces.png)
