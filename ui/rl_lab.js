(() => {
  const get = id => document.getElementById(id);
  const config = JSON.parse(get('rl-data').textContent);
  const concept = get('concept'), episode = get('episode'), step = get('step'), range = get('trace-range');
  const gammaInput = get('gamma'), alphaInput = get('alpha'), actionInput = get('action');
  const play = get('play'), prev = get('prev'), next = get('next'), restart = get('restart');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const format = new Intl.NumberFormat('en', {maximumFractionDigits: 4, useGrouping: false});
  const n = x => format.format(Math.abs(x) < 1e-10 ? 0 : x).replace('-', '−');
  const signed = x => (x > 0 ? '+' : '') + n(x);
  const term = x => x < 0 ? '(' + n(x) + ')' : n(x);
  const interval = limits => '[' + limits.map(n).join(', ') + '] °C';
  const labels = ['Cooling', 'Idle', 'Heating'];
  const sampleValues = [2, 4, 1];
  const show = (id, value) => { get(id).textContent = value; };
  const options = (el, names) => el.replaceChildren(...names.map(name => new Option(name)));
  const estimate = 'V and Q values here are teaching inputs. Rewards and temperatures come from the selected simulation trace.';
  let calculation = [], frame = 0, timer = null;

  const lessons = {
    'MDP': {
      meaning: 'The full state includes the actual room temperature, equipment state, time and goal timer. The controller sees sensor readings and other observations, so different full states can look alike. Each control decision lasts up to five simulated minutes.',
      equation: 'MDP = (S, A, P, R, γ)   ·   A = [−1, 1]',
      fn: 'P(s′, r | s, a)   ·   oₜ = observe(sₜ)   ·   Vπ(s) = Eπ[Gₜ | Sₜ = s]',
      build: c => [
        ['State s', n(c.r.start_temperature) + ' °C indoors · ' + n(c.r.ambient) + ' °C outside · ' + n(c.r.load_w) + ' W load'],
        ['Action a', 'Request ' + signed(c.r.requested) + ' → applied ' + signed(c.r.applied)],
        ['Transition sample s′', n(c.r.start_temperature) + ' °C → ' + n(c.r.temperature) + ' °C in ' + n(c.duration) + ' min'],
        ['Reward and episode', 'R = ' + signed(c.r.reward) + ' · ' + c.outcome],
      ],
    },
    'Heat balance': {
      meaning: 'Outdoor heat exchange, internal loads and HVAC all change the temperature. Heat transferred into or out of the room and electricity drawn by the equipment are measured separately.',
      equation: 'C ΔT = ∫ [UA(Tₐ − T) + Qinternal + QHVAC] dt',
      fn: 'Eelectrical = Pelectrical × elapsed seconds / 3,600,000   [kWh]',
      build: c => [
        ['Thermal terms (J)', 'Envelope ' + signed(c.r.envelope_j) + ' · Internal ' + signed(c.r.internal_j) +
          ' · HVAC ' + signed(c.r.hvac_j)],
        ['Net heat (J)', n(c.r.envelope_j) + ' + ' + term(c.r.internal_j) + ' + ' + term(c.r.hvac_j) +
          ' = ' + n(c.r.envelope_j + c.r.internal_j + c.r.hvac_j)],
        ['Stored heat (J)', n(c.r.stored_j) + ' · room temperature ' + n(c.r.start_temperature) +
          ' → ' + n(c.r.temperature) + ' °C'],
        ['Electrical energy (kWh)', n(c.r.energy_kwh) + ' over ' + n(c.r.duration_s) + ' s'],
      ],
    },
    'Reward & return': {
      meaning: 'A reward applies to one step. Return G adds the current and future rewards, discounting rewards further ahead. Leaving the goal band resets the hold timer.',
      equation: c => {
        if (!c.objective.goal) return 'R = I_safe − 4e² − 0.5 E/Emax − 0.1|Δu| − 20 I_unsafe';
        const safe = c.objective.rewardMode === 'time_penalty' ? -.01 : config.safeReward;
        const bonus = c.objective.rewardMode === 'terminal_bonus' ? ' + remaining decisions' : '';
        return 'R = ' + signed(config.goalReward) + bonus + ' at goal; ' + signed(config.unsafeReward) +
          ' on unsafe step; ' + signed(safe) + ' otherwise';
      },
      fn: 'Gₜ = Rₜ₊₁ + γGₜ₊₁',
      build: c => [
        ['Safe band', interval(c.objective.safe) + ' · ' + (c.r.violation ? 'Exceeded at some point' : 'Inside for the entire step')],
        c.objective.goal ? ['Goal band', interval(c.objective.goal) + ' · held ' + n(c.r.goal_hold_s / 60) +
          ' / ' + n(c.objective.hold) + ' min'] : ['Control period', n(c.r.duration_s) + ' s · weighted study reward'],
        ['Step reward', 'R = ' + signed(c.r.reward)],
        ['Discounted return', 'G = ' + c.expansion + ' = ' + n(c.ret)],
      ],
    },
    'Bellman': {
      meaning: 'A state value is the expected immediate reward plus discounted next-state value under the policy and room dynamics. This worked example assigns probabilities to two possible transitions.',
      equation: 'Vπ(s) = Eπ[Rₜ₊₁ + γVπ(Sₜ₊₁) | Sₜ=s]',
      fn: 'Qπ(s,a) = Eπ[Rₜ₊₁ + γQπ(Sₜ₊₁,Aₜ₊₁) | s,a]   ·   V*(s) = maxₐ E[Rₜ₊₁ + γV*(Sₜ₊₁) | s,a]',
      note: estimate + ' Branch probabilities 0.75 and 0.25 are illustrative.',
      build(c) {
        const observed = c.target(c.vNext);
        const penalty = c.objective.goal ? config.unsafeReward : config.legacyPenalty;
        const alternate = penalty + c.g * 2;
        return [
          ['Recorded branch · 75%', c.substitute(c.vNext) + ' = ' + n(observed)],
          ['Alternate branch · 25%', n(penalty) + ' + ' + n(c.g) + ' × 2 = ' + n(alternate)],
          ['Expected value Vπ(s)', '0.75 × ' + term(observed) + ' + 0.25 × ' + term(alternate) + ' = ' + n(.75 * observed + .25 * alternate)],
        ];
      },
    },
    'Monte Carlo (MC)': {
      meaning: 'Wait for the episode to finish, then add the observed rewards starting at the selected decision. Use that sampled return to update the average for the state.',
      equation: 'Gₜ = Σₖ γᵏRₜ₊ₖ₊₁   ·   V(s) ← V(s) + (Gₜ − V(s)) / N(s)',
      fn: 'Gₜ uses rewards through the end of the recorded episode.',
      note: 'The example average uses 3 previous returns with mean 3. N = 4 after adding this sample.',
      build: c => [
        ['Recorded rewards remaining', c.rewards.slice(0, 8).map(signed).join(', ') + (c.rewards.length > 8 ? ', …' : '')],
        ['Return sample Gₜ', c.expansion + ' = ' + n(c.ret)],
        ['Average update V(s)', '3 + (' + n(c.ret) + ' − 3) / 4 = ' + n(3 + (c.ret - 3) / 4)],
      ],
    },
    'Temporal Difference (TD)': {
      meaning: 'Update the room\'s estimated value after one transition. Add the observed reward to the discounted next-state value, then compare that target with the old estimate.',
      equation: 'y = Rₜ₊₁ + γV(s′)   ·   δ = y − V(s)',
      fn: 'V(s) ← V(s) + αδ',
      note: estimate,
      alpha: true,
      build: c => update(c, c.vNext, 3, 'V'),
    },
    'SARSA': {
      meaning: 'SARSA updates the current action value using the next action selected by the behavior policy. Change Next behavior action to see how the teaching target changes.',
      equation: 'y = Rₜ₊₁ + γQ(s′, a′),   a′ ∼ π(·|s′)',
      fn: 'Q(s,a) ← Q(s,a) + α[y − Q(s,a)]',
      note: estimate + ' The three discrete commands form a teaching example.',
      alpha: true, action: true,
      build: c => [
        ['Behavior action a′', c.r.terminated ? 'Terminal · no next action' : labels[c.action] + ' → Q(s′, a′) = ' + n(sampleValues[c.action])],
        ...update(c, c.q[c.action], 2.5, 'Q'),
      ],
    },
    'Q-learning': {
      meaning: 'Q-learning uses the highest action value in the next state as its target, even when the behavior policy explores another action. This makes it an off-policy method.',
      equation: 'y = Rₜ₊₁ + γ maxᵦ Q(s′, b)',
      fn: 'Q(s,a) ← Q(s,a) + α[y − Q(s,a)]',
      note: estimate + ' The three discrete commands form a teaching example.',
      alpha: true, action: true,
      build: c => [
        ['Behavior vs greedy target', c.r.terminated ? 'Terminal · no next action' :
          labels[c.action] + ' observed · Idle has max(2, 4, 1) = 4'],
        ...update(c, Math.max(...c.q), 2.5, 'Q'),
      ],
    },
    'DQN': {
      meaning: 'A Q-network estimates a value for each discrete action. The example takes a transition from replay memory and uses a separate target network to produce the learning target.',
      equation: 'y = Rₜ₊₁ + γ(1 − terminated) maxᵦ Qθ⁻(s′, b)',
      fn: 'Qθ(s) → [Qcool, Qidle, Qheat]   ·   L(θ) = E[(y − Qθ(s,a))²]',
      note: estimate + ' DQN is a discrete-action example. The project controller uses PPO.',
      build(c) {
        const best = Math.max(...c.q);
        const action = c.r.applied < -.25 ? 'Cooling' : c.r.applied > .25 ? 'Heating' : 'Idle';
        return [
          ['Replay sample', '(' + n(c.r.start_temperature) + ' °C, ' + action + ' [from ' + signed(c.r.applied) + '], ' +
            signed(c.r.reward) + ', ' + n(c.r.temperature) + ' °C)'],
          ['Target network', c.r.terminated ? 'Terminal · bootstrap = 0' : 'max(2, 4, 1) = ' + n(best)],
          ['Target y', c.substitute(best) + ' = ' + n(c.target(best))],
          ['Squared loss', '(' + n(c.target(best)) + ' − 2.5)² = ' + n((c.target(best) - 2.5) ** 2)],
        ];
      },
    },
    'On-policy': {
      meaning: 'The same policy collects the data and is evaluated or improved. SARSA uses the next action selected by that policy when it calculates its target.',
      equation: 'μ = π   ·   Aₜ₊₁ ∼ π(·|s′)',
      fn: 'y = Rₜ₊₁ + γQ(s′, Aₜ₊₁)',
      note: estimate,
      action: true,
      build: c => [
        ['Behavior and target', c.r.terminated ? 'Terminal · no next action' : 'μ = π → both use ' + labels[c.action]],
        ['Next action value', 'Q(s′, a′) = ' + n(c.q[c.action])],
        ['On-policy target', c.substitute(c.q[c.action]) + ' = ' + n(c.target(c.q[c.action]))],
      ],
    },
    'Off-policy': {
      meaning: 'A behavior policy can collect experience while the algorithm learns about a different target policy. Compare the Q-learning and SARSA targets on the same transition.',
      equation: 'μ can differ from π   ·   π(s′) = argmaxᵦ Q(s′, b)',
      fn: 'yoff = Rₜ₊₁ + γ maxᵦQ(s′, b)   ·   yon = Rₜ₊₁ + γQ(s′, a′)',
      note: estimate,
      action: true,
      build: c => [
        ['Behavior μ vs target π', c.r.terminated ? 'Terminal · no next action' : labels[c.action] + ' vs Idle'],
        ['Behavior-action target', c.substitute(c.q[c.action]) + ' = ' + n(c.target(c.q[c.action]))],
        ['Greedy target', c.substitute(Math.max(...c.q)) + ' = ' + n(c.target(Math.max(...c.q)))],
      ],
    },
    'PPO in this project': {
      meaning: 'PPO uses an actor to select continuous heating or cooling commands and a critic to estimate state value. It collects rollouts under the current policy and clips the incentive for large changes in action likelihood.',
      equation: 'δₜ = Rₜ₊₁ + γ(1 − terminated)V(s′) − V(s)   ·   Âₜ = Σₖ(γλ)ᵏδₜ₊ₖ',
      fn: 'ρ = πθ(a|s)/πold(a|s)   ·   Lclip = min(ρÂ, clip(ρ, 1−ε, 1+ε)Â)',
      note: estimate + ' The worked item uses a one-residual advantage (the last item of a rollout). Density ratio 1.3 is illustrative; λ and ε below are the project settings.',
      build(c) {
        const advantage = c.target(c.vNext) - 3;
        const ratio = 1.3;
        const clip = Math.min(1 + config.clip, Math.max(1 - config.clip, ratio));
        return [
          ['Critic residual δ', c.substitute(c.vNext) + ' − 3 = ' + n(advantage)],
          ['GAE advantage Â', 'δ (last rollout item) = ' + n(advantage) + ' · λ = ' + n(config.gae)],
          ['Policy ratio and clip', 'ρ = 1.3 → clip(ρ, ' + n(1 - config.clip) + ', ' + n(1 + config.clip) + ') = ' + n(clip)],
          ['Clipped actor objective', 'min(1.3 × ' + term(advantage) + ', ' + n(clip) + ' × ' + term(advantage) + ') = ' +
            n(Math.min(ratio * advantage, clip * advantage))],
        ];
      },
    },
  };

  function update(c, nextValue, old, name) {
    const target = c.target(nextValue);
    const error = target - old;
    return [
      ['One-step target y', c.substitute(nextValue) + ' = ' + n(target)],
      ['Prediction error δ', n(target) + ' − ' + n(old) + ' = ' + n(error)],
      [name + ' after update', n(old) + ' + ' + n(c.alpha) + ' × ' + term(error) + ' = ' + n(old + c.alpha * error)],
    ];
  }

  function summarizeContext() {
    const rows = config.episodes[episode.value];
    const i = Math.min(rows.length, Math.max(1, Math.round(step.valueAsNumber || 1))) - 1;
    const r = rows[i];
    const bound = (value, initial) => Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : initial;
    const g = bound(gammaInput.valueAsNumber, config.gamma);
    const rewards = rows.slice(i).map(row => row.reward);
    const ret = rewards.reduceRight((next, reward) => reward + g * next, 0);
    const expansion = rewards.slice(0, 4).map((reward, k) => k === 0 ? n(reward) :
      n(g) + (k > 1 ? '^' + k : '') + ' × ' + term(reward)).join(' + ') + (rewards.length > 4 ? ' + …' : '');
    const outcome = {goal: 'Goal reached · terminal', catastrophic: 'Safety stop · terminal',
      horizon: 'Time limit · truncated'}[r.end_reason] || 'Episode continues';
    return {
      i, rows, r, g, rewards, ret, expansion, outcome, objective: config.objectives[episode.value], action: Number(actionInput.value),
      duration: r.seconds - (rows[i - 1]?.seconds || 0), alpha: bound(alphaInput.valueAsNumber, .2),
      vNext: r.terminated ? 0 : 4,
      q: r.terminated ? [0, 0, 0] : sampleValues,
      target: v => r.reward + g * v,
      substitute: v => n(r.reward) + ' + ' + n(g) + ' × ' + n(v),
    };
  }

  function stop() {
    clearTimeout(timer);
    timer = null;
  }

  function paint(animate) {
    const children = Array.from(get('work-steps').children);
    children.forEach((row, i) => {
      row.setAttribute('aria-hidden', String(i > frame));
      row.dataset.active = String(i === frame);
    });
    const current = children[frame];
    if (animate && !reduced.matches) {
      current.getAnimations().forEach(animation => animation.cancel());
      current.animate([{opacity: .42, transform: 'translateY(5px)'}, {opacity: 1, transform: 'translateY(0)'}],
                      {duration: 250, easing: 'cubic-bezier(.23,1,.32,1)'});
    }
    show('counter', (frame + 1) + ' / ' + calculation.length);
    play.textContent = timer !== null ? 'Pause' : frame === calculation.length - 1 ? 'Replay calculation' : 'Play calculation';
    prev.disabled = frame === 0;
    next.disabled = frame === calculation.length - 1;
  }

  function refresh() {
    stop();
    const c = summarizeContext();
    const lesson = lessons[concept.value];
    get('alpha-control').hidden = !lesson.alpha;
    get('action-control').hidden = !lesson.action;
    step.max = range.max = c.rows.length;
    range.value = c.i + 1;
    show('step-caption', 'Decision ' + (c.i + 1) + ' of ' + c.rows.length + ' · ' + n(c.r.seconds / 60) + ' min');
    show('before', n(c.r.start_temperature) + ' °C');
    show('applied', signed(c.r.applied));
    show('after', n(c.r.temperature) + ' °C');
    show('reward', signed(c.r.reward));
    show('hold', c.objective.goal ? n(c.r.goal_hold_s / 60) + ' / ' + n(c.objective.hold) + ' min' : '—');
    show('lab-mode', c.objective.goal ? 'Goal challenge' : '24-hour study');
    show('trace-note', c.outcome + ' · ' + interval(c.objective.safe) + ' safe' +
         (c.objective.goal ? ' · ' + interval(c.objective.goal) + ' goal' : ''));
    show('topic', concept.value);
    show('meaning', lesson.meaning);
    show('equation', typeof lesson.equation === 'function' ? lesson.equation(c) : lesson.equation);
    show('function', lesson.fn);
    show('estimate', lesson.note || '');
    calculation = lesson.build(c);
    const items = calculation.map(([label, number]) => {
      const item = document.createElement('li');
      const title = document.createElement('span'), value = document.createElement('code');
      title.textContent = label;
      value.textContent = number;
      item.append(title, value);
      return item;
    });
    get('work-steps').replaceChildren(...items);
    frame = 0;
    paint(false);
  }

  function queue() {
    timer = setTimeout(() => {
      frame++;
      if (frame === calculation.length - 1) stop();
      else queue();
      paint(true);
    }, 1050);
  }

  options(concept, Object.keys(lessons));
  options(episode, Object.keys(config.episodes));
  gammaInput.value = config.gamma;
  for (const field of [concept, episode, step, gammaInput, alphaInput, actionInput]) {
    field.addEventListener('input', () => {
      if (field === episode) step.value = 1;
      refresh();
    });
  }
  step.addEventListener('change', () => { step.value = range.value; });
  range.addEventListener('input', () => { step.value = range.value; refresh(); });
  prev.addEventListener('click', () => { stop(); frame--; paint(true); });
  next.addEventListener('click', () => { stop(); frame++; paint(true); });
  restart.addEventListener('click', () => { stop(); frame = 0; paint(true); });
  play.addEventListener('click', () => {
    if (timer !== null) stop();
    else {
      if (frame === calculation.length - 1) frame = 0;
      queue();
    }
    paint(true);
  });
  refresh();
})();
