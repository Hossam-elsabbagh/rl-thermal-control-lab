# Oral defense

1. **Why compare PPO and SAC, and which policy should we use?** PPO updates from current-policy rollouts. SAC reuses past transitions from a replay buffer. With identical forecast length and transition budgets, PPO averaged 42.14 and SAC 44.23 cost units on validation. The prespecified ranking also checks catastrophes and comfort. It selected frozen_ppo_12. [Algorithm comparison](V3_Final_Results.md#algorithm-and-forecast-comparison).

2. **What makes this a POMDP, and what does recurrence buy us?** Two plants at the same measured temperature can react differently to one command. Recurrent PPO carries hidden state across decisions in each episode. On randomized validation its cost ranged from 41.28 to 56.94 across seeds. [Validation by observation model](../results/v3/crossplant_completed_validation_spread.csv).

3. **How far ahead does the discount look?** The tariff task has 288 decisions per day. With gamma 0.99, a reward at the final decision has 0.056 of the weight of the first reward. The effective geometric horizon is 8.33 hours. Evaluation sums the whole day at face value. [Discount and simulator constants](../results/v3/rl_equation_constants.json).

4. **How could the original goal reward encourage avoiding a win?** Collecting positive rewards inside the safe band could pay more than ending the episode. The corrected goal task pays -0.01 for a safe waiting step and +10 for completing the hold. The regression tests compare finishing with waiting under identical conditions. [Reward constants](../results/v3/rl_equation_constants.json).

5. **Did the goal-task improvement survive independent training seeds?** 0 confirmation seeds reached the validation threshold. On the nominal final set, goal success differed from PID by -62.5 percentage points and the learned policy had 100 catastrophic endings. [Confirmation](../results/v3/goal_confirmation_validation.csv), [final outcomes](../results/v3/final/goal_episodes.csv).

6. **How did the learned controller compare with PID and MPC?** frozen_ppo_12 had a final nominal mean cost difference of -3.17 versus PID, +5.69 versus nominal MPC and +5.72 versus oracle MPC. Only the oracle receives the actual plant parameters. Nominal MPC uses a fixed model and the issued forecasts. [Paired cost, comfort and energy contrasts](../results/v3/final/paired_comparisons.csv).

7. **Did identifying the plant fix generalization?** Giving PPO the true plant parameters still left a validation cost difference of +8.46 versus PID, with a 95% interval of [4.52, 13.88]. Validation selected randomized_curriculum for deployment testing. Its cross-plant target was not met. [Oracle ablation](../results/v3/oracle_validation_comparisons.csv), [target outcomes](../results/v3/final/target_status.json).

8. **Do the tariff experiments support a load-shifting explanation?** On the same archive scenarios, the PID-relative savings for frozen_ppo_24 were 14.34% under flat pricing, 12.82% on the original tariff and 12.68% under the steeper schedule. Repricing the original actions isolates the price effect. Replaying the controller also captures changes in energy use and comfort. [Matched tariff interventions](../results/v3/control_500000_tariff_mechanism_summary.csv).

9. **How did you measure stress safety and uncertainty?** On the final robustness split the chosen policy differed from PID by -10.5 percentage points in tariff success and +9.24 cost units. The paired intervals resample scenarios with all their seeds, and the p-values use a Holm correction across final contrasts. [Stress causes](../results/v3/stress_failure_breakdown.csv), [paired final results](../results/v3/final/paired_comparisons.csv).

10. **What conclusions can we transfer to a physical building?** The results describe a synthetic single-zone building with assumed thermal and equipment parameters. The thermal audit checks heat balance and electricity accounting. Hardware validation, independent-machine reproduction, live Colab execution and mentor sign-off require separate evidence. [Thermal audit](../results/v3/thermal_accounting_summary.json), [manual verification](Manual_Verification_Checklist.md).
