from dataclasses import replace

import pytest
from streamlit.testing.v1 import AppTest

from controllers.ppo_controller import PPOController
from environment.plant import Plant
from environment.scenarios import ROOT, generate
from environment.temperature_env import GoalSettings, RewardWeights, TemperatureEnv, goal_hold
from scripts.evaluation import simulate
from scripts.train import load_record, settings
from ui.rl_lab import examples, lab_payload


def stationary(initial):
    return replace(generate(3, plant=Plant(conductance=0), initial=initial, noise_sd=0.), load=[0.] * 289)


@pytest.mark.parametrize("initial,reward", [(20., 1), (24., 1), (21., 1), (23.5, 1), (19.99, -5), (24.01, -5)])
def test_safe_band_reward_is_inclusive_and_independent_of_target_error(initial, reward):
    env = TemperatureEnv(supervise=False)
    env.reset(options={"scenario": stationary(initial)})
    _, result, terminated, truncated, _ = env.step([0.])
    assert result == reward
    assert not terminated and not truncated


@pytest.mark.parametrize("initial", [21.8, 22., 22.2])
def test_three_consecutive_steps_end_with_ten_total(initial):
    env = TemperatureEnv(supervise=False)
    env.reset(options={"scenario": stationary(initial)})
    for hold in (300, 600):
        obs, reward, terminated, truncated, info = env.step([0.])
        assert (reward, terminated, truncated, info["goal_hold_s"]) == (1., False, False, hold)
        assert obs[-1] == pytest.approx(hold / 900)
    _, reward, terminated, truncated, info = env.step([0.])
    assert (reward, terminated, truncated) == (10., True, False)
    assert info["end_reason"] == "goal" and info["goal_hold_s"] == 900
    assert info["reward_safe"] == 0 and info["reward_goal"] == 10
    with pytest.raises(RuntimeError):
        env.step([0.])


def test_goal_clock_resets_and_credits_fractional_entry():
    held, _, won = goal_hold(21.6, 22., 50., 0.)
    assert held == pytest.approx(25.) and not won
    assert goal_hold(22., 22.3, 50., held)[0] == 0.
    held, used, won = goal_hold(22., 22.3, 50., 880.)
    assert (held, used, won) == (900., 20., True)


def test_brief_safe_band_breach_counts_even_if_step_ends_in_range():
    class PulseEnv(TemperatureEnv):
        def forcings(self, index, substep):
            return 22, 40000 if substep == 0 else -40000

    scenario = replace(stationary(22.), plant=Plant(capacity=1e6, conductance=0, substeps=2))
    env = PulseEnv(supervise=False)
    env.reset(options={"scenario": scenario})
    _, reward, terminated, truncated, info = env.step([0.])
    assert reward == -5 and info["temperature"] == 22
    assert info["outside_s"] == pytest.approx(200.)
    assert not terminated and not truncated


def test_dashboard_goal_task_and_checkpoint():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    assert app.radio(key="objective").value == "Goal challenge"
    number = lambda label: next(item for item in app.number_input if item.label == label)
    assert number("Minimum operating temperature (°C)").value == 20
    assert number("Maximum operating temperature (°C)").value == 24
    assert number("Goal minimum (°C)").value == 21.8
    assert number("Goal maximum (°C)").value == 22.2
    assert number("Consecutive goal hold (min)").value == 15
    path = ROOT / "models/quick/goal_reward/seed_11"
    if (path / "progress.json").is_file():
        policy = PPOController.load(path / load_record(path)["best"])
        assert policy.model.observation_space.shape == (18,)
        rows, record = simulate(policy, stationary(22.), False, weights=None)
        assert rows[-1]["end_reason"] in ("goal", "horizon", "catastrophic")
        assert record["successful"] == record["goal_reached"]
        app.multiselect[0].set_value(["PID", "PPO"])
    app.button[0].click().run()
    assert not app.error and not app.exception
    records, traces, *_ = app.session_state["simulation_result"]
    assert all("goal_reached" in record for record in records)
    assert all(row["reward"] in (-5., 1., 10.) for row in traces)
    number("Minimum operating temperature (°C)").set_value(19.)
    number("Maximum operating temperature (°C)").set_value(27.)
    number("Goal minimum (°C)").set_value(22.)
    number("Goal maximum (°C)").set_value(24.)
    number("Consecutive goal hold (min)").set_value(7.5)
    app.multiselect[0].set_value(["PID"])
    app.button[0].click().run()
    assert not app.error and not app.exception
    result = app.session_state["simulation_result"]
    assert result.goal == GoalSettings((19., 27.), (22., 24.), 450.)
    assert result.manifest["scenario"]["plant"]["target"] == 23.
    assert {row["experiment_id"] for row in result.traces} == {result.identifier}
    assert sum(result.identifier in item.value for item in app.caption) == 3
    payload = lab_payload(result.traces, settings()["ppo"])
    assert next(iter(payload["episodes"])) == "Latest run · PID"
    assert payload["objectives"]["Latest run · PID"] == {"safe": (19., 27.), "goal": (22., 24.), "hold": 7.5, "rewardMode": "legacy"}
    assert payload["objectives"]["Hold the target"]["hold"] == 15
    number("Goal maximum (°C)").set_value(29.)
    app.button[0].click().run()
    assert any("contained in the safe band" in error.value for error in app.error)
    assert app.session_state["simulation_result"].identifier == result.identifier
    app.radio(key="objective").set_value("24-hour study").run()
    assert "simulation_result" not in app.session_state


def test_learning_lab_uses_goal_rewards_and_accepts_latest_trace():
    examples_by_name = examples()
    steady = examples_by_name["Hold the target"]
    recovery = examples_by_name["Recover from overheating"]
    assert [row["reward"] for row in steady] == [1, 1, 10]
    assert recovery[0]["reward"] == -5
    assert steady[-1]["end_reason"] == recovery[-1]["end_reason"] == "goal"

    config = settings()["ppo"]
    latest = [{"Controller": "PID", **row} for row in steady]
    payload = lab_payload([*latest, {"Controller": "PPO", "reward": 1}], config)
    assert payload["episodes"]["Latest run · PID"][-1]["terminated"]
    assert "Latest run · PPO" not in payload["episodes"]
    assert payload["gamma"] == config["gamma"]


def test_partial_winning_step_takes_priority_and_tracks_exact_heat():
    # At 1 °C/min, it takes 30 s to enter both bands and another 12 s to win.
    goal = GoalSettings((21.5, 24.), (21.5, 22.5), 12.)
    plant = Plant(conductance=0., capacity=180_000, heat_w=3000, ramp=1.)
    scenario = replace(stationary(21.), plant=plant)
    env = TemperatureEnv(supervise=False, goal=goal)
    observation, _ = env.reset(options={"scenario": scenario})
    assert tuple(observation[4:7]) == (22., 21.5, 24.)
    observation, reward, terminated, truncated, row = env.step([1.])
    assert reward == 10 and terminated and not truncated
    assert observation[-1] == 1
    assert row["duration_s"] == pytest.approx(42.)
    assert row["outside_s"] == pytest.approx(30.)
    assert row["temperature"] == pytest.approx(21.7)
    assert row["energy_kwh"] == pytest.approx(3000 * 42 / .98 / 3_600_000)
    assert row["stored_j"] == pytest.approx(row["hvac_j"])


def test_emergency_cutoff_uses_crossing_time_for_energy():
    plant = Plant(conductance=0., capacity=180_000, heat_w=3000, ramp=1.)
    env = TemperatureEnv(supervise=False)
    env.reset(options={"scenario": replace(stationary(37.5), plant=plant)})
    _, reward, terminated, truncated, row = env.step([1.])
    assert terminated and not truncated and row["end_reason"] == "catastrophic"
    assert reward == -5
    assert row["duration_s"] == pytest.approx(30.)
    assert row["outside_s"] == pytest.approx(30.)
    assert row["temperature"] == pytest.approx(38.)
    assert row["hvac_j"] == pytest.approx(row["stored_j"])


@pytest.mark.parametrize("reward_mode", ["terminal_bonus", "time_penalty"])
@pytest.mark.parametrize("gamma", [.99, 1.])
def test_corrected_reward_prefers_earlier_safe_wins(reward_mode, gamma):
    from environment.plant import HORIZON
    from environment.temperature_env import goal_reward_terms
    from scripts.diagnose_goal_reward import discounted

    goal = GoalSettings(reward_mode=reward_mode)

    def total(win):
        end = win or HORIZON
        rewards = [sum(goal_reward_terms(goal, step, True, step == win).values())
                   for step in range(1, end + 1)]
        return discounted(rewards, gamma)

    assert total(3) >= total(8) > total(None)
    if gamma < 1 or reward_mode == "time_penalty":
        assert total(3) > total(8)
    else:
        assert total(3) == total(8)


def test_time_penalty_mode_runs_through_the_environment():
    env = TemperatureEnv(goal=GoalSettings(reward_mode="time_penalty"))
    env.reset(options={"scenario": stationary(22.)})
    assert [env.step([0.])[1] for _ in range(3)] == [-.01, -.01, 10.]


def test_explicit_task_preserves_archived_observations():
    scenario = stationary(22.)
    for explicit, archived in [(TemperatureEnv(task="goal"), TemperatureEnv()),
                               (TemperatureEnv(task="study"), TemperatureEnv(weights=RewardWeights()))]:
        obs, _ = explicit.reset(options={"scenario": scenario})
        old_obs, _ = archived.reset(options={"scenario": scenario})
        assert obs.tolist() == old_obs.tolist()
        assert explicit.step([0.])[1:4] == archived.step([0.])[1:4]
    with pytest.raises(ValueError, match="Unknown"):
        TemperatureEnv(task="unknown")


def test_potential_shaping_telescopes_at_a_goal():
    env = TemperatureEnv(goal=GoalSettings(reward_mode="time_penalty", potential_scale=2.))
    env.reset(options={"scenario": stationary(22.1)})
    rewards = [env.step([0.])[4]["reward_potential"] for _ in range(3)]
    assert sum(.99 ** i * reward for i, reward in enumerate(rewards)) == pytest.approx(.05)
