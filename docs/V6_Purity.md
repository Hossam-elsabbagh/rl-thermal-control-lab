# V6 Tier A policy contract

The actor receives an array conforming to
[`observation_contract_v6.json`](../config/observation_contract_v6.json).
Its direct command is the hyperbolic tangent of a learned scalar. During
exploration the training code uses a sampled Gaussian followed by the
same bounded transform. Equipment slew and saturation stay in the verified
plant. There is no adaptive control, MPC, feedback rule or expert action in
the actor. The rollout bootstrap, critic and reward are separate.

Current room temperature is filtered for sensor validity. Invalid
samples preserve the last accepted value and increment an age feature.
Freeze detection uses sustained actuator activity to flag suspicious
flatlining. Sustained equilibrium can still produce a false positive.

Future ambient values are persistence forecasts using the current measured
temperature and deterministic synthetic error available at issue time.
Future prices are a published schedule. The noise cache stores only offsets
with a horizon, model, provider, noise level and issue-step key, scoped to
one ordered sequence of scenario identities. Inputs and prices are combined
with the offsets afresh on each call.

A recurrent variant retains a four-observation window in order. The GRU
encodes this window with learned weights and consumes the same measurement
channels as the feed-forward actor.

`tests/test_purity_v6.py` checks imports, zero-weight action behavior,
and identical initial observations under hidden plant, load and future
weather changes. V4 structured, residual and neural-skip policies are
comparison references. Oracle MPC uses simulation-only knowledge.
