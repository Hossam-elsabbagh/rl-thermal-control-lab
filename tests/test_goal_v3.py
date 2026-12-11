import numpy as np
import pytest

from environment.goal_v3 import GoalEnvV3
from environment.plant import HORIZON, Plant
from environment.scenarios import Scenario
from environment.temperature_env import FIXED_GOAL, goal_reward_terms
from scripts.goal_report_v3 import select


def stationary_case(initial):
    zeros = [0.] * (HORIZON + 1)
    return Scenario(71, "nominal", Plant(), initial, [initial] * (HORIZON + 1),
                    zeros, zeros, [False] * (HORIZON + 1))


@pytest.mark.parametrize("options", [{}, {"shaped": True}, {"goal_bonus_scale": 1.5, "unsafe_scale": .5}])
def test_corrected_rewards_prefer_prompt_goal_to_safe_wait(options):
    def rollout(initial):
        env = GoalEnvV3(**options)
        env.reset(options={"scenario": stationary_case(initial)})
        total = 0.
        for index in range(HORIZON):
            _, reward, terminated, truncated, info = env.step(np.array([0.], dtype=np.float32))
            assert reward == pytest.approx(sum(value for key, value in info.items() if key.startswith("reward_")))
            total += .99 ** index * reward
            if terminated or truncated:
                return total, info

    win, won = rollout(22.)
    wait, waited = rollout(23.)
    assert won["goal_reached"] and won["seconds"] == 900
    assert waited["truncated"]
    assert win > wait


def test_goal_time_cost_and_unsafe_penalty_are_distinct():
    assert goal_reward_terms(FIXED_GOAL, 1, True, False)["reward_safe"] == -.01
    assert goal_reward_terms(FIXED_GOAL, 1, False, False)["reward_unsafe"] == -5
    assert goal_reward_terms(FIXED_GOAL, HORIZON, True, True)["reward_goal"] == 10


def test_curriculum_changes_training_resets_and_preserves_explicit_cases():
    case = stationary_case(23.)
    env = GoalEnvV3([case], curriculum=True)
    assert env.reset(seed=11)[0][0] == pytest.approx(22.25)
    env.set_curriculum_progress(1.)
    assert env.reset()[0][0] == pytest.approx(23.)
    env.set_curriculum_progress(0.)
    assert env.reset(options={"scenario": case})[0][0] == pytest.approx(23.)


def test_selection_requires_all_seeds_and_favors_consistently_high_win_rates():
    def row(variant, seed, success):
        return {"variant": variant, "seed": seed, "validation_success": success, "validation_catastrophic": 0}

    runs = [row("a", 11, 1.), row("a", 29, .8), row("b", 11, .9), row("b", 29, .9)]
    with pytest.raises(ValueError, match="all seeds"):
        select(runs[:-1], ("a", "b"), (11, 29))
    assert select(runs, ("a", "b"), (11, 29)) == "b"