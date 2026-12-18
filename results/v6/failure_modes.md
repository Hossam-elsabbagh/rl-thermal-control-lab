# Failure modes and interventions

The archived V4 neural experiments combine learned actions with a fixed
controller. Their numerical performance does not isolate learning. This
matters when a pure actor starts with near-zero actions and poor returns.

The prior model used fixed exploration and generated forecasts from realized
future disturbances plus noise. V6 separates the effects by using a direct
actor, bounded sampled exploration and a causal observation contract.

A low truncated bill can reflect an early shutdown. Report success, exposure
and catastrophes together. Evaluation compares identical scenario IDs.
Legacy aggregate differences cannot establish a causal contribution of any
single architectural or optimization change.

The archived comparator table separates expert training, differentiable physics
and fixed-skip references. The new final comparison adds the archived residual
hybrid using the shared causal comparison input contract.

New training curves record explained variance, entropy, action scale,
saturation, reversals, advantage spread, returns and catastrophic episodes.
The archived model and seed spread is in historical_seed_spread.csv.
