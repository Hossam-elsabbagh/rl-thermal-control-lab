# Mathematical background

## V6 policy updates

For a transition with true termination indicator (d_t), the critic
target uses (r_t + \gamma(1-d_t)V(s_{t+1})). A time limit stops the
advantage recursion while retaining this bootstrap term. GAE sums the
resulting residuals with decay (\gamma\lambda). The critic sees the same
information contract as the actor in the released recipes.
[Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)

PPO maximizes the smaller of the unclipped likelihood-ratio objective
and the clipped ratio objective. The action transformation is the same
under both policies, so its Jacobian cancels in their probability ratio.
The entropy bonus is measured in the latent Gaussian.
[PPO paper](https://arxiv.org/abs/1707.06347)

SAC uses the minimum target critic value minus an entropy term scaled by
a fixed temperature. Its transformed action log density subtracts the
log Jacobian of the tanh transform. TD3 applies bounded noise to the target
action and updates the actor less often than the two critics.
[SAC paper](https://arxiv.org/abs/1801.01290) · [TD3 paper](https://arxiv.org/abs/1802.09477)

[V6 simulator, reward and comparison protocol](V6_Experiments.md)

<!-- v4 -->
## Current V4 study

The hidden state includes plant parameters, forcing and hold time. The actor receives observed temperature, validity,
previous input and causal measurements or issued forecasts. Commands are signed fractions of installed power.
For substep length h, T' = T + h[G(A − T) + Q(u) + L]/C. Electrical demand divides heating by efficiency
and cooling magnitude by COP. The batch model matches the scalar substep and fractional boundary accounting.

For goal training Φ = −0.25 max(|T−22|−0.2,0) + 0.15 hold/900. The reward adds Φ'−Φ,
sets terminal Φ' to zero, charges 0.01 per decision, 0.02 for a breach, 0.005 for saturation
and 0.005 times the action change. A win adds 20 and shutdown subtracts 25.
The undiscounted training score subtracts 0.01 per elapsed minute and 2 for an unresolved short rollout.
Goal training caps the screening horizon at 24 decisions. Evaluation allows the full day.
The residual controller limits the adjustment to PI feedback before slew and hardware limits.

Structured PPO samples a parameter vector per episode and clips the likelihood ratio across updates.
The residual and buffer policies use antithetic Gaussian parameter search on paired disturbances.
The dual experiment updates a nonnegative comfort multiplier from time outside relative to 14.4 minutes.
The neural ablation uses GRU state for memory, TD3 twin critics, a DAgger-style expert loss on visited states,
and truncated gradients through the Euler model over 12 decisions. The gradient experiment starts independent
short windows from initial conditions and uses a smooth cost surrogate. Its reported validation uses full days.

[Results, limitations and reproduction commands](V4_Results.md). Launch with `python -m streamlit run app_v4.py`. The sections below preserve the archive.
<!-- /v4 -->

## Heat and electricity

$T$ and $T^a$ denote indoor and ambient temperature in °C, $C$ is heat capacity in J/K, $UA$ is conductance in W/K, and $Q^c$ and $Q^d$ are control and disturbance powers in W.

$$
C\frac{T_{t+1}-T_t}{\Delta t}=UA(T_t^a-T_t)+Q_t^c+Q_t^d.
$$

Explicit Euler adds $\Delta t[UA(T^a-T)+Q^c+Q^d]/C$ six times per five-minute interval. Positive power adds heat. Heat exchange drives the indoor temperature toward ambient. Watts times seconds over J/K yields a temperature increment. With fixed forcing and positive conductance, the exact trajectory decays toward $T^a+(Q^c+Q^d)/UA$ with time constant $C/UA$. The allowed Euler decay factor $1-\Delta t UA/C$ is in [0, 1], which ensures monotone substeps for fixed forcing. An automated refinement test compares against the analytical trajectory.

Electrical draw is $P=Q^c/\eta$ while heating and $P=|Q^c|/COP$ while cooling. The interval consumption is $\sum_i P_i\Delta t_i/3{,}600{,}000$ kWh. $E_{\max}$ uses the greater of maximum heating and cooling electrical draw for a full 300 seconds. It remains positive when ramping or early termination limits actual consumption. For example, 3,600 W of heating at 90% efficiency draws 4,000 W or $1/3$ kWh per interval. 7,200 W of cooling at COP 3 draws 2,400 W.

## Controlled process

The MDP is $(S,A,P,R,\gamma)$ with continuous action in [-1, 1], negative for cooling and positive for heating. The simulator state includes the true temperature, elapsed episode index, previous actuator command, plant parameters, exogenous trace and sensor memory. The 17 observations used in the 24-hour study include imputed indoor temperature, current ambient and heat load, the previous applied command, target and both bounds, cosine and sine of time, progress through the day, sensor validity, capacity in MJ/K, conductance, both thermal power capacities, efficiency divided by COP and ramp. The current load and ambient values represent shared sensors. The controller interface receives only the observation. Unobserved future profiles can differ for the same visible state, and faults obscure actual temperature. The observation therefore yields a partially observable control problem. The full simulator state with its trace and time is Markov.

Each step validates the request, applies limits and optional fallback, advances the plant, integrates energy, records safety and reward, and advances the observation. A catastrophic temperature breach terminates the episode. A completed 24-hour episode truncates. Ordinary violations are recorded as the run continues. The discounted return is $G_t=\sum_{k\ge 0}\gamma^k r_{t+k}$ with $\gamma=0.99$.

## Goal challenge

The safe band, nested goal band and uninterrupted hold duration are experiment inputs. The midpoint of the goal band sets the controller reference. The default bands are [20, 24] °C and [21.8, 22.2] °C with a 900-second hold. The goal observation adds elapsed hold divided by required hold to the 17 study observations. The saved PPO policy was trained with the default inputs.

The interpolated Euler trajectory determines band crossings between solver samples. A winning step receives +10 total and terminates when the required hold elapses. Other steps receive +1 when the entire step is safe and −5 when it includes an unsafe temperature. Unsafe time remains recorded if a winning step began outside the safe band. Energy, elapsed time and the thermal balance stop at the actual goal or emergency crossing in this mode.

The experiment reports signed heat transferred through the envelope, added by internal loads and delivered by HVAC. Their sum equals the stored heat change C(Tend − Tstart) in the single-zone model. Electrical energy is calculated separately from equipment efficiency and elapsed time. The archived 24-hour study retains its original sampled accounting.

## Weighted reward in the 24-hour study

$$
r_t=I_{\mathrm{safe},t}-4e_t^2-0.5E_t/E_{\max}
-0.1|\bar u_t-\bar u_{t-1}|-20I_{\mathrm{unsafe},t},
\qquad
e_t=\frac{T_{t+1}-T^*}{(T_{\max}-T_{\min})/2}.
$$

The safety bonus applies only when the interval start and all checked internal temperatures lie in the inclusive operating band. The complement carries the unsafe penalty. Squared normalized error penalizes large target misses more heavily. Energy prices actual electricity. The variation term discourages abrupt changes in applied commands, including fallback actions. With 23 °C at the end, target 22 °C, band [20, 24], half maximum energy and a command change from −0.5 to +0.5, the terms are $1,-1,-0.25,-0.1,0$, summing to $-0.35$. A temporary breach changes the first and last terms to $0,-20$, yielding $-21.35$.

## Feedback and PPO

Thermostat hysteresis uses separate entry and exit thresholds, which suppress repeated switches near one temperature. PID uses setpoint minus the measured temperature. The proportional term responds to the current error, the integral accumulates error in hours to address persistent loads, and the filtered derivative attenuates measurement noise. Conditional integration suppresses windup when the output saturates or the prior applied command lags in the error direction.

The actor defines a Gaussian action policy $\pi_\theta(a|s)$ and the critic estimates $V(s)$, the expected discounted return. Training draws actions from the current stochastic policy to explore; evaluation uses its deterministic prediction. Each rollout records rewards and value estimates. With temporal difference residual $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$, generalized advantage estimation uses a weighted sum of future residuals with factor $\gamma\lambda$. Advantage compares an action to the critic baseline. Policy gradients make higher-advantage actions more likely.

$$
L^{CLIP}(\theta)=\mathbb E_t\left[\min\left(\rho_t(\theta) A_t,
\operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)A_t\right)\right],
\qquad
\rho_t=\pi_\theta(a_t|s_t)/\pi_{\theta_{\mathrm{old}}}(a_t|s_t).
$$

The actor minimizes the negative clipped objective. Clipping limits the incentive for extreme changes in likelihood ratio. The weighted value loss fits critic targets. Entropy describes distribution spread. The study sets the entropy bonus coefficient to zero and retains stochastic Gaussian exploration. A Gaussian policy supports partial heating and cooling without discretizing the command.

## Metrics

- MAE and RMSE weight interval-end error by actual interval duration. Overshoot is the maximum positive interval-end deviation above target. Peak electrical power is the maximum finite draw in any elapsed interval.
- Safe and outside minutes count right-endpoint internal substeps. Safe percentage divides by actual elapsed time. Severity uses the worst bound deviation over checked samples, including interval start. Violation episodes are contiguous runs of flagged decision intervals.
- Recovery runs from the start of a flagged interval through the first fully safe interval's end. The longest recovered duration and an unrecovered flag are saved separately.
- Heating, cooling and idle times use applied command sign. Mode changes include transitions from the initial idle state. Frequency is changes per elapsed hour. Saturation is the time fraction at absolute command at least 0.999. Variation sums consecutive applied-command differences from initial idle.
- Fallback counts active supervision conditions, even if the applied command coincides with the requested one. A successful run completes 24 hours with MAE at most 0.8 °C and no more than 14.4 minutes outside the band.
- Savings are $(E_{\mathrm{baseline}}-E_{\mathrm{PPO}})/E_{\mathrm{baseline}}\times100$. Eligibility requires positive baseline energy, success for both controllers, no greater PPO out-of-band time or deviation, and PPO MAE no more than 0.15 °C above baseline. Blanks indicate ineligible comparisons and negative values indicate higher PPO energy.
- Scenario variability uses sample SD across scenario means after averaging policies within each scenario. Seed variability uses sample SD across seed means after averaging scenarios within each policy. The CSVs retain individual outcomes and leave single-sample SD undefined.

## V2 reward and information

Let E be electrical energy for the decision and p its known price. The tariff stage reward is −pE − 65 times hours outside the operating band − 0.025 times absolute applied-action change. An emergency termination adds −1000. No target-error term is included. The explicit task shares the Euler heat balance and actuator limits with the archived study.

The forecast observation has scaled measured temperature, applied action, sensor-valid flag, cyclic time, current price and N triplets of future price, ambient forecast and internal-load forecast. N is 12 or 24. Future weather and load are noisy, and neither an exact contemporaneous load measurement nor raw plant parameters appears in this observation. The observed process is partially observable. The known-plant MPC receives the same forecast and separately receives plant parameters as a benchmark advantage.

The corrected goal reward assigns −0.01 to a safe nonterminal decision, −5 to an unsafe decision and +10 to a win. The alternative adds one future safe-step credit per decision remaining. Potential shaping adds gamma times the next potential minus the current potential, with the potential proportional to negative distance to the target.

## V3 policy and constraint definitions

For a decision interval with substep duration \(\Delta t\), the simulator
uses \(T_{j+1}=T_j+\Delta t [G(T_{\rm out}-T_j)+Q_{\rm HVAC}+Q_{\rm int}]/C\).
The simulator state determines the next simulated state given an action and
exogenous forcing. The tariff policy's observation omits true \(C,G\) and the
equipment parameters. In the randomized setting that gives a POMDP.
The history policy sees finite measured temperature and applied action
history. The recurrent policy resets its hidden and cell state at episode
boundaries and uses the previous recurrence state within an episode.

The corrected goal reward uses a small negative safe nonterminal reward, a
larger unsafe penalty, and a separate positive reward when the hold is
completed. Potential shaping adds \(\gamma\Phi(s')-\Phi(s)\) and uses zero
potential at terminal states. In the tariff task the objective deducts
electric cost, out-of-band time and command movement, with a distinct
emergency penalty. The constrained experiment updates its comfort multiplier
toward a target outside-time fraction. The nominal projection solves the
one-step comfort interval for a feasible command using forecast forcing
and the actuator ramp. Plant or sensor mismatch can still cause violations.
[Experiment definitions and commands](V3_Experiments.md).

### Physical model and measured cost

With signed HVAC command \(u_t\), the nominal thermal power is \(u_t Q_h\) in
heating and \(u_t Q_c\) in cooling. The equipment ramp constrains successive
applied commands. Electrical power is \(q_t/\eta\) in heating and \(-q_t/\mathrm{COP}\)
in cooling. Electrical energy in kWh is \(P_{\rm elec}\Delta t/(3.6\cdot10^6)\)
when \(\Delta t\) is in seconds and \(P_{\rm elec}\) is in watts. The tariff step
cost is electrical energy multiplied by the price at the start of the step.
The simulator splits the control interval into thermal integration substeps.
Its [development accounting audit](../results/v3/thermal_accounting_summary.json)
checks stored heat against envelope, HVAC, and internal transfers, including
early episode termination.

### Observation and recurrence

Use \(T_m\) for the latest valid measured temperature and \(v_t\) for sensor
validity. A tariff policy sees normalized \(T_m\), the previous applied command,
\(v_t\), sine and cosine of time of day, and normalized price. Forecast leads
add price, ambient temperature, and heat load in that order. The history policy
adds the past measured temperature, applied command, nominal HVAC thermal
power, and validity for each lag. A validity mask distinguishes missing
measurements and unavailable history. The recurrent model updates
\((h_t,c_t)=\mathrm{LSTM}(z_t,h_{t-1},c_{t-1})\) and resets both states at episode
boundaries. Capacity, conductance, and the remaining plant truth are only
present in the diagnostic oracle policy.

The identification variant regresses the observed temperature change on two
scaled terms. The first combines nominal HVAC power and forecast internal
load. The second is the forecast ambient-to-indoor temperature difference.
For regressor \(x_t\), covariance \(P_t\), forgetting factor \(\rho\), and observed
temperature difference \(y_t\),

\[
K_t = P_t x_t/(\rho+x_t^\top P_t x_t),\qquad
\hat\theta_{t+1}=\hat\theta_t+K_t(y_t-x_t^\top\hat\theta_t).
\]

The covariance update is \(P_{t+1}=(P_t-K_t x_t^\top P_t)/\rho\).
Updates require valid measurements at both ends. The fitted coefficients
estimate effective response because the regressor uses nominal equipment and
forecast forcing.

### Returns, reward terms, and constraints

The Bellman equation is
\(V^\pi(s)=\mathbb E_\pi[r_t+\gamma V^\pi(s_{t+1})\mid s_t=s]\).
The terminal continuation value is zero. PPO and SAC use the same configured
per-decision discount for the main comparison. The
[calculated discount weights](../results/v3/rl_equation_constants.json) give the
effective discount horizon and the weight of a reward at the end of a full day.
Home energy and cost are evaluated in undiscounted physical units.

In the corrected goal task, a winning step pays the terminal bonus. Otherwise
a safe step pays the waiting cost and an unsafe step pays the unsafe penalty.
The potential variant adds \(\gamma\Phi(s')-\Phi(s)\), where \(\Phi(s)\) penalizes
distance to the temperature target and the terminal potential is zero.
The tariff reward is

\[
r_t=-p_t E_t-w_c\,\tau_{\rm outside,t}
-w_a\lvert u_t-u_{t-1}\rvert-w_e\mathbf{1}_{\rm catastrophic,t},
\]

where outside time is in hours. For the constrained variant, \(w_c\) updates by
projected ascent proportional to the excess outside-time fraction over the
target. A catastrophic episode also accounts for the uncompleted day. The
action projection variant instead restricts the proposed command to the
nominal model's next-temperature interval after applying the equipment ramp.
When a safety and equipment constraint cannot both be satisfied, it takes
the feasible command closest to that thermal interval. The
[reward and discount constants](../results/v3/rl_equation_constants.json) are
generated from the experiment configuration and simulator.

[Locked V3 holdout results](V3_Final_Results.md) give the target decisions, paired confidence intervals and seed ranges from the frozen holdouts.
