"""Train-only nominal MPC demonstrations for action-regularized PPO."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch

from controllers.tariff import ThermalMPC
from environment.scenarios import ROOT, default_plant, read_split
from environment.tariff import load_tariff
from environment.tariff_v3 import TariffEnvV3


DEST = ROOT / "results/v3/tariff_nominal_mpc_demonstrations.npz"


def generate():
    tariff = load_tariff()
    controller = ThermalMPC(default_plant(), tariff, margin=.35)
    environment = TariffEnvV3(tariff=tariff)
    train = read_split("train")
    cases = np.random.default_rng(716).choice(train, size=12, replace=False)
    observations, actions, case_names = [], [], []
    start = perf_counter()
    for scenario in cases:
        observation, _ = environment.reset(options={"scenario": scenario})
        controller.reset()
        while True:
            action = np.array([controller(observation)], dtype=np.float32)
            observations.append(observation)
            actions.append(action)
            case_names.append(scenario.identifier)
            observation, _, terminated, truncated, _ = environment.step(action)
            if terminated or truncated:
                break
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open("wb") as file:
        np.savez_compressed(file, observation=np.asarray(observations), action=np.asarray(actions),
                            scenarios=np.asarray(case_names))
    DEST.with_suffix(".json").write_text(json.dumps({"transitions": len(actions),
        "scenarios": sorted(set(case_names)), "teacher": "nominal MPC",
        "seconds": perf_counter() - start}, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(actions)} nominal MPC training demonstrations.")


class ActionImitation:
    def __init__(self, shape, *, weight, seed):
        with np.load(DEST, allow_pickle=False) as data:
            self.obs = data["observation"]
            self.target = data["action"]
        if self.obs.shape[1:] != tuple(shape):
            raise ValueError("MPC demonstrations and PPO observation schemas differ.")
        self.weight = weight
        self.seed = seed

    def update(self, model, step, batches, weight):
        model.policy.set_training_mode(True)
        rng = np.random.default_rng([self.seed, step])
        losses = []
        for _ in range(batches):
            index = rng.integers(len(self.obs), size=128)
            obs = torch.as_tensor(self.obs[index], device=model.device)
            target = torch.as_tensor(self.target[index], device=model.device)
            mean = model.policy.get_distribution(obs).distribution.mean
            loss = torch.mean((mean - target) ** 2)
            model.policy.optimizer.zero_grad()
            (weight * loss).backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), .5)
            model.policy.optimizer.step()
            losses.append(loss.detach().item())
        return float(np.mean(losses))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    generate()