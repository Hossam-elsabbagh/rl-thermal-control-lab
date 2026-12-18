# Oral defense · V4

## V6 discussion questions

1. **Where does reinforcement learning enter?** The optimizer changes
   neural actor weights from simulator outcomes. Inference consumes
   measured features and emits a single bounded action.
2. **Why Tier A?** The deployed actor contains learned layers and a
   bounded output. It has no PID or MPC terms, optimizer, teacher action
   or emergency-rescue rule.
3. **How is RL's contribution isolated?** Compare trained and untrained
   actors on development A, then compare locked policies with PID and
   MPC on matched final cases.
4. **Why did prior results vary?** Small validation families amplified
   selection noise. V4 neural references also used manually specified
   feedback and forecasts derived from realized disturbances.
5. **Does waiting earn more goal return?** There is a cost for elapsed
   time and a discounted terminal bonus. With equivalent success and
   no intervening failure, telescoping potential shaping preserves the
   preference for earlier success.
6. **What prevents leakage?** The code audits seeds and content hashes,
   enforces a separate final manifest, and uses current measured
   weather to construct issued forecasts.
7. **What constitutes generalization?** Outcomes on new equipment,
   independent cases and stress families. Broader training exposure
   must be distinguished from evaluation on a genuinely shifted family.
8. **Can the training be reproduced?** Pinned dependencies, saved
   training recipes and seeds, optimizer snapshots, and checksum-based
   verification make the result auditable. A same-seed resume regression
   compares the resulting weights exactly on CPU.
9. **Which result determines the best algorithm?** Validation A screens,
   then the confidence-bound rule chooses from the shortlist on B. Final
   evidence reports what happened after fresh training seeds.
10. **What are the main limits?** Synthetic forecasts and a single-zone
    plant bound the scientific scope. Some severe scenarios exceed
    actuator capacity. Simulation alone provides no field-safety evidence.

1. **What does the controller optimize?** Goal control minimizes time to a sustained hold. Tariff control minimizes electricity cost under comfort constraints.
2. **What caused reward hacking?** Accumulating the legacy safe reward could outweigh winning. A time charge, zero terminal potential and explicit shutdown penalty remove the waiting bonus.
3. **Why did the old validation result collapse?** An easy small set and noisy initialization favored lucky checkpoints. Screening and confirmation now use separate validation and training seeds.
4. **What improved the goal?** A bounded learned correction to feedback achieved a median of 19.20 min. Credit is shared between feedback and learning.
5. **Why PPO and why compare TD3?** Clipped updates suit the structured actor. TD3 had lower short-run cost but lost comfort in the matched development trial. SAC evidence remains archived.
6. **Why a recurrent policy?** The problem is partially observable. A GRU summarizes earlier readings. It did not close the cost gap in the short trial. Discounting matters for long episodes. The neural PPO trial used 0.99 while the structured policy scores a full episode.
7. **Why does tariff success differ from study success?** A controller can stay in the comfort band while exceeding 0.8 °C MAE. The guarded policy passed 0.00% under the stricter rule.
8. **Did price shifting explain the saving?** The saving persisted under flat prices on validation B. Allowing larger tracking errors also reduces energy.
9. **Did we beat MPC fairly?** Cost remained 2.54% above the tuned nominal planner. The oracle has privileged parameters. The V4 planner differs from the V3 beam search.
10. **What is still unresolved?** Randomized and OOD success fell below PID. Scenario-cluster intervals and Holm corrections account for repeated measurements and multiplicity. External validation is pending.

[Measured evidence and commands](V4_Results.md)

<!-- archived -->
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
