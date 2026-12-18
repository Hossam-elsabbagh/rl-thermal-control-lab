# V6 reward-trained room control

The project treats room control as a partially observed episodic problem.
The plant evolves with thermal state, equipment and disturbances. The
actor receives current telemetry, causal derived features and whichever
forecast horizon the recipe declares. The action is a bounded scalar.
The plant independently enforces slew and capacity limits.

Goal success is the V4 verified hold of 900 seconds inside 21.8–22.2 °C.
The dense goal reward adds a discounted potential difference
`γ Φ(next) − Φ(current)` with `Φ = −0.45 min(|T−target|, 10)`. The win
bonus is 18 and elapsed time costs 0.07 per five minutes. True terminal
potential is zero. Holding the physical outcome fixed, delaying success
receives additional time penalties and discounts the bonus. The no-shaping
recipe provides a direct attribution check.

Tariff reward is negative bill, outside-band duration, quadratic
excess error and action movement. A shutdown is penalized separately.
One variant updates an exposure multiplier across training rollouts.
The simulation returns a separate termination mask for physical ends and
the final time limit. PPO GAE bootstraps through truncation and breaks
the backward recursion at both kinds of episode boundary. SAC and TD3
targets bootstrap through the time limit and exclude true terminations.

PPO optimizes a clipped policy ratio and a separate value objective.
SAC uses two target critics and the log probability of the squashed
action. TD3 uses target smoothing and delayed actor updates, with a
twin-critic minimum for the target. Observation scaling is fixed by the
contract. Advantage normalization occurs only in PPO updates.

Historical V3 and V4 metrics use different test banks. Their results
represent historical comparisons. V6 matched comparisons use the same
scenarios, declared seeds and primary simulated supervisor-off setting.
Classical references use causal weather persistence and published
prices in the new comparison. Oracle MPC additionally sees plant
parameters. The structured V4 policy has its historical parameters.
PID and both MPC variants each receive four predeclared validation A
settings. Ranking uses the same scenario utility as the corresponding
learned task. The archived V4 hybrid retains its five confirmation weights.

Confirmation checks apply per family. Goal replication allows a loss
of at most 5 percentage points compared with the search cohort on B.
Tariff replication allows the same success loss, at most a 5% cost
increase and at most 10 additional minutes outside per episode.
Goal confirmation also reports the number of fresh seeds reaching 90%
validation success regardless of the relative comparison.
The tariff randomization jobs train on ordinary randomized equipment and
stress cases. The wider OOD equipment family is reserved for evaluation.
The goal wide ablation adds the wider equipment family during training.

Use the repository Python 3.11 venv. Commands below show a portable
module invocation. On Windows substitute `.\.venv\Scripts\python.exe`,
and on Linux use `.venv/bin/python`.

```text
python -m pure_v6.data
python -m pure_v6.benchmark
python -m pure_v6.campaign smoke --recipes goal_dense tariff_ppo_h6 tariff_sac tariff_td3 --workers 1
python -m pure_v6.campaign search --recipes goal_dense goal_no_shaping goal_wide --workers 3
python -m pure_v6.selection goal b --recipes goal_dense goal_no_shaping goal_wide
python -m pure_v6.final summarize
python -m pure_v6.report
python -m streamlit run app_v6.py
```

Running the saved summary command verifies checksums and recalculates
results without reopening evaluation scenarios. Evaluation and policy
artifacts belong to the sealed run. Resume files with optimizer and random
state are written periodically under `output/v6_resume`.
The selected PPO endpoint optimizer bundles and inference weights are
stored in Git. Verify their bytes against the optimizer checkpoint
and experiment manifests.

To reproduce training without replacing the published artifacts, run
`python -m scripts.v6_protocol output/v6-independent --workers 4` with the
project venv. This is a long campaign with 20 million active steps per seed
for each extended tariff cohort. The independent output directory also
contains optimizer resume files. Review independently trained policies
on development data. Recompute the published final tables from their
locked episode files with `python -m pure_v6.final summarize`.
