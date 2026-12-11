# Oral defense

1. **Research question** · Can PPO reduce electrical use while matching a tuned thermostat and PID on tracking and safety?
2. **Plant** · Show the heat-balance terms, the sign of the command, the difference between thermal watts and electrical kWh, and how the ramp bounds the applied command.
3. **Controller logic** · The thermostat uses two thresholds per direction; PID reacts to estimated error and keeps state across decisions; PPO learns an actor and critic from interacting with the single zone. Show the reward and checkpoint selection.
4. **Demonstration** · Run nominal conditions with all three controllers, then select missing sensing or infeasible load. Point to temperature, requested/applied actions, energy, and actual safety events. Compare completion and error before comparing consumption.
5. **Conclusions** · Present [Experimental Results](Experimental_Results.md), the seed variability and the ablation outcomes. Use a representative failed trajectory and explain what would be necessary for real-world use.

| Likely question | Answer |
|---|---|
| Why PPO? | Gaussian policy actions support continuous modulation. The clipped update limits the optimization incentive for large policy changes. |
| Is the observation Markov? | Full simulator state can predict transitions. Unseen traces and faults create partial observability for the controller. |
| Does reward guarantee safety? | Physical limits are enforced independently and a deterministic supervisor can intervene. Capacity, actuator ramp and sensing can still leave violations. |
| How do you prevent leakage? | Tune and select only with validation, freeze policy and normalization, then replay untouched test objectives with identical saved traces. |
| What is a valid savings claim? | Both runs must succeed. PPO may not increase violations or severity, and its MAE must be comparable. |
| What does an ablation change? | A separate policy trains with one zeroed penalty while every other condition and budget are matched. Physical evaluation metrics remain shared. |
| Can the controller go onto hardware? | Measured plant identification, engineering review and deployment safety verification are still required. |

