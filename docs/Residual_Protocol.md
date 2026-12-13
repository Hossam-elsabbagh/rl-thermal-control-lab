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
