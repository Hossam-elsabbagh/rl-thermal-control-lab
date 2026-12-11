# Goal reward diagnosis

- The archived PPO reached the goal in 2 of 16 validation runs and 8 of 32 test runs, including both supervision settings.
- The other 14 validation runs and 24 test runs timed out. None stopped catastrophically.
- The test wins ended on decisions 252, 278, 284 and 288, each observed with both supervision settings.
- On those same 32 test runs, PID averaged a discounted return of 17.788 under the legacy reward. A hypothetical 288 safe steps with no win would return 94.467 at gamma 0.99. The hypothetical return demonstrates the incentive and does not establish that every scenario can attain it.
- The fixed-policy experiment uses a safe nonterminal reward of −0.01, an unsafe-step penalty of −5 and a terminal goal reward of +10. The legacy mode keeps its original rewards.
- The alternative terminal bonus pays 10 plus the number of decision intervals remaining. At gamma 1 it ties across perfectly safe wins and still strictly prefers any safe win to timing out. At gamma 0.99 it prefers an earlier safe win.

Source: `results/v2/goal_diagnosis.csv`. Regenerate with `python -m scripts.diagnose_goal_reward`.
