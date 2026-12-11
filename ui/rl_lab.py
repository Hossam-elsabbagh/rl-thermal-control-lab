import json
from dataclasses import replace
from functools import lru_cache

from streamlit.components.v1 import html

from environment.plant import DECISION_SECONDS, HORIZON, Plant
from environment.scenarios import generate
from environment.temperature_env import (
    GOAL_REWARD, SAFE_REWARD, UNSAFE_REWARD, RewardWeights, TemperatureEnv,
)
from ui.charts import ASSETS


@lru_cache(maxsize=1)
def examples():
    """Generate reproducible demonstrations using the dashboard environment."""
    plant = Plant(conductance=0.)
    episodes = {}
    for label, start, commands in (
        ("Hold the target", 22., ()),
        ("Recover from overheating", 24.1, (-.65, -.95, -.45)),
    ):
        scenario = generate(11, plant=plant, initial=start, noise_sd=0.)
        scenario = replace(scenario, load=[0.] * (HORIZON + 1))
        env = TemperatureEnv(supervise=False)
        env.reset(options={"scenario": scenario})
        rows = []
        while True:
            index = len(rows)
            action = commands[index] if index < len(commands) else 0.
            _, _, terminated, truncated, row = env.step([action])
            rows.append(row)
            if terminated or truncated:
                break
        episodes[label] = rows
    return episodes


def lab_payload(traces, ppo):
    episodes = {}
    for trace in traces:
        if "start_temperature" in trace:
            episodes.setdefault(f"Latest run · {trace['Controller']}", []).append(trace)
    episodes.update(examples())
    keys = ("start_temperature", "temperature", "requested", "applied", "ambient", "load_w", "reward",
            "goal_hold_s", "seconds", "violation", "terminated", "truncated", "end_reason",
            "duration_s", "outside_s", "envelope_j", "internal_j", "hvac_j", "stored_j", "energy_kwh")
    return {
        "episodes": {name: [{key: row.get(key) for key in keys} for row in rows] for name, rows in episodes.items()},
        "objectives": {
            name: {
                "safe": (rows[0]["lower"], rows[0]["upper"]),
                "goal": ((rows[0]["goal_lower"], rows[0]["goal_upper"]) if "goal_lower" in rows[0] else None),
                "hold": rows[0].get("goal_required_s", 0.) / 60,
                "rewardMode": rows[0].get("goal_reward_mode", "legacy"),
            }
            for name, rows in episodes.items()
        },
        "minutes": DECISION_SECONDS / 60,
        "safeReward": SAFE_REWARD, "unsafeReward": UNSAFE_REWARD, "goalReward": GOAL_REWARD,
        "legacyPenalty": -RewardWeights().unsafe,
        "gamma": ppo["gamma"], "gae": ppo["gae_lambda"], "clip": ppo["clip_range"],
    }


@lru_cache(maxsize=1)
def assets():
    return tuple((ASSETS / name).read_text(encoding="utf-8") for name in ("rl_lab.html", "rl_lab.css", "rl_lab.js"))


def learning_lab(traces, ppo):
    markup, css, js = assets()
    data = json.dumps(lab_payload(traces, ppo), allow_nan=False).replace("<", "\\u003c")
    html(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Reinforcement learning lab</title>
<style>{css}</style></head><body>{markup}
<script id="rl-data" type="application/json">{data}</script><script>{js}</script></body></html>""",
         height=890, scrolling=True)
