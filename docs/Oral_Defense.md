
# Oral defense

1. **Why use PPO for the project?** It provides a continuous HVAC command and
   a reproducible reference. Full SAC and PPO comparisons must use matched
   environment transitions and report CPU time. Smoke runs only verify that the
   training and checkpoint paths work.
2. **Why test recurrence?** Different plants can look identical at the current
   measurement and respond differently to the same input. Within an episode,
   recurrence can use past responses to reduce ambiguity.
3. **What makes the randomized tariff task a POMDP?** The simulator knows the
   plant and disturbances. The policy sees sensor, command, time and forecast
   data. It must infer the hidden plant response from observations.
4. **Why use a discount below one?** Later rewards still contribute, but with
   lower weight. For day-ahead control, disclose the training discount, the
   decision interval and the undiscounted evaluation metrics. A lower discount
   can underweight late costs or recovery.
5. **What was the reward-hacking incident?** Accumulating safe-step rewards
   could make staying in the band preferable to ending successfully. The
   corrected objective charges safe waiting and gives a distinct terminal
   bonus for completing the hold. Regression tests compare the returns.
6. **Did the goal stabilization hold up?** Normalization and clipping produced
   three candidate seeds above the threshold. None of the five independent
   confirmation seeds cleared it. In archived unsupervised test replay,
   confirmed PPO won 43.75% versus 100% for PID.
   [Goal validation and test evidence](../results/v3/goal_confirmation_validation.csv),
   [paired test contrasts](../results/v3/goal_archived_confirmation_comparisons.csv).
7. **Why did archived PPO beat PID but trail MPC on the original tariff?**
   Forecasts help schedule demand, and cost can also fall through different
   temperature trajectories. MPC explicitly searches actions. Archived PPO cost
   34.51 versus 39.59 for PID and 26.52 for the true-plant MPC.
   [Paired archived contrasts](../results/v3/target_baseline_intervals.csv).
8. **Did true plant parameters solve the randomized problem?** On randomized
   validation, the oracle preserved comfort but cost 8.46 more than PID.
   The 95% paired interval was 4.52 to 13.88. Privileged observations alone
   did not close that gap. The nominal and adaptive baselines use information
   available outside an oracle simulation.
   [Plant oracle evidence](../results/v3/oracle_validation_comparisons.csv).
9. **Does the tariff mechanism prove load shifting explains the savings?**
   Savings remained 14.34% under flat pricing and were 12.68% under the steeper
   schedule, versus 12.82% under the original schedule. That result does not
   support load shifting as the sole explanation.
   [Tariff counterfactuals](../results/v3/tariff_mechanism_summary.csv).
10. **How should we read significance and limitations?** Compare the same
    scenarios, resample them as clusters, show seed ranges and adjust across
    comparisons with Holm. The archive is exploratory. The single-zone
    simulator with assumed equipment does not replace hardware validation,
    independent-machine checks or live Colab verification.
    [Experiment and holdout protocol](V3_Experiments.md).
