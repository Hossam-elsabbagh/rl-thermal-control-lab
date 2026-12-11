import argparse
import json
from dataclasses import replace
from math import expm1, sqrt

import numpy as np
import torch

from controllers import PID
from controllers.ppo_controller import PPOController
from environment.plant import DECISION_SECONDS
from environment.scenarios import ROOT, default_plant, read_split
from environment.temperature_env import RewardWeights, TemperatureEnv
from scripts.evaluation import savings, simulate, write_csv
from scripts.train import load_record, settings

OUTPUT = ROOT / "results/accuracy"
RANGES = {
    "capacity": (.70, 1.30), "conductance": (.70, 1.30),
    "heat_w": (.75, 1.25), "cool_w": (.75, 1.25),
    "efficiency": (.90, 1.00), "cop": (2.4, 4.0),
}
CASES = {
    "free_float": (24., 12., 0., 0.),
    "heating": (20., 12., 3000., 250.),
    "cooling": (25., 34., -4500., 750.),
    "equilibrium": (22., 12., 2200., 0.),
    "zero_conductance": (22., 12., 1000., 100.),
}


def exact_temperature(plant, start, ambient, thermal_w, load, seconds):
    rate = (plant.conductance * (ambient - start) + thermal_w + load) / plant.capacity
    if plant.conductance == 0:
        return start + rate * seconds
    inverse_time_constant = plant.conductance / plant.capacity
    return start - rate * expm1(-inverse_time_constant * seconds) / inverse_time_constant


def analytical(output):
    summaries, traces = [], []
    for name, (start, ambient, power, load) in CASES.items():
        for substeps in (1, 6, 12, 24):
            plant = replace(default_plant(), substeps=substeps)
            if name == "zero_conductance":
                plant = replace(plant, conductance=0)
            dt = DECISION_SECONDS / substeps
            numeric = start
            energy = 0.
            errors = []
            for step in range(1, 73):
                for _ in range(substeps):
                    numeric = plant.advance(numeric, ambient, power, load, dt)
                    energy += plant.electrical_w(power) * dt / 3_600_000
                seconds = step * DECISION_SECONDS
                exact = exact_temperature(plant, start, ambient, power, load, seconds)
                errors.append(numeric - exact)
                traces.append(dict(case=name, dt_s=dt, seconds=seconds, euler_c=numeric,
                                   exact_c=exact, error_c=errors[-1], electricity_kwh=energy))
            expected_energy = (max(power, 0) / plant.efficiency + max(-power, 0) / plant.cop) * 6 / 1000
            assert abs(energy - expected_energy) < 1e-9
            summaries.append(dict(case=name, dt_s=dt, max_error_c=max(map(abs, errors)),
                                  rmse_c=sqrt(np.mean(np.square(errors))), final_error_c=errors[-1],
                                  energy_kwh=energy, exact_energy_kwh=expected_energy))
    for name in CASES:
        maxima = [r["max_error_c"] for r in summaries if r["case"] == name]
        if name in ("equilibrium", "zero_conductance"):
            assert max(maxima) < 1e-9
        else:
            assert all(left > right for left, right in zip(maxima, maxima[1:]))
    write_csv(output / "analytical_summary.csv", summaries)
    write_csv(output / "analytical_traces.csv", traces)
    print(f"Analytical audit passed {len(summaries)} case / step-size combinations.", flush=True)


def parameter_cases(count, seed=64091):
    base_cases = read_split("test")
    if count < len(base_cases) or count % len(base_cases):
        raise ValueError(f"Use a positive multiple of {len(base_cases)} to balance weather traces.")
    rng = np.random.default_rng(seed)
    weather = rng.permutation(np.tile(np.arange(len(base_cases)), count // len(base_cases)))
    strata = {name: low + (high - low) * (rng.permutation(count) + rng.random(count)) / count
              for name, (low, high) in RANGES.items()}
    cases, inputs = [], []
    for i, index in enumerate(weather):
        base = base_cases[index]
        standard = base.plant
        changes = {name: float(values[i] * (getattr(standard, name) if name not in ("efficiency", "cop") else 1.))
                   for name, values in strata.items()}
        cases.append(replace(base, seed=90000 + i, kind="sensitivity", plant=replace(standard, **changes)))
        inputs.append(dict(case=cases[-1].identifier, source_scenario=base.identifier, **changes,
                           **{f"{name}_factor": changes[name] / getattr(standard, name)
                              for name in ("capacity", "conductance", "heat_w", "cool_w")}))
    return cases, inputs


def sensitivity(output, count):
    torch.set_num_threads(1)
    cases, inputs = parameter_cases(count)
    parameters = json.loads((ROOT / "results/metrics/baseline_parameters.json").read_text())
    pid = PID(**parameters["PID"])
    seeds = settings()["seeds"]
    policies = {}
    checkpoints = {}
    for seed in seeds:
        source = ROOT / "models/full/full_reward" / f"seed_{seed}"
        record = load_record(source)
        if not record["complete"]:
            raise RuntimeError(f"PPO seed {seed} has no completed checkpoint.")
        selected = source / record["best"]
        policies[seed] = PPOController.load(selected)
        checkpoints[seed] = selected.relative_to(ROOT).as_posix()
    write_csv(output / "sensitivity_inputs.csv", inputs)
    pairs = []
    for index, case in enumerate(cases, 1):
        for supervised in (False, True):
            _, baseline = simulate(pid, case, supervised)
            for seed, policy in policies.items():
                _, candidate = simulate(policy, case, supervised)
                pct = savings(baseline, candidate)
                row = dict(case=case.identifier, supervised=supervised, seed=seed,
                           qualifies=pct is not None, qualifying_savings_pct=pct,
                           ppo_wins=pct is not None and pct > 0)
                rows = {"pid": baseline, "ppo": candidate}
                for prefix, metrics in rows.items():
                    for metric in ("kwh", "mae", "minutes_outside", "max_deviation", "completed", "successful", "catastrophic"):
                        row[f"{prefix}_{metric}"] = metrics[metric]
                pairs.append(row)
        if index % 8 == 0:
            print(f"Completed {index}/{count} sensitivity cases.", flush=True)
    write_csv(output / "sensitivity_pairs.csv", pairs)
    summary = []
    for supervised in (False, True):
        group = [r for r in pairs if r["supervised"] == supervised]
        comparable = [r["qualifying_savings_pct"] for r in group if r["qualifies"]]
        by_case = [[r for r in group if r["case"] == case.identifier] for case in cases]
        summary.append(dict(
            supervised=supervised, cases=count, pairs=len(group), eligible_pairs=len(comparable),
            savings_pairs=sum(r["ppo_wins"] for r in group),
            cases_with_majority_wins=sum(sum(r["ppo_wins"] for r in rows) > len(seeds) / 2 for rows in by_case),
            cases_with_all_seeds_winning=sum(all(r["ppo_wins"] for r in rows) for rows in by_case),
            min_eligible_pct=min(comparable, default=None), max_eligible_pct=max(comparable, default=None),
            median_eligible_pct=float(np.median(comparable)) if comparable else None,
            pid_successes=sum(r["pid_successful"] for r in group),
            ppo_successes=sum(r["ppo_successful"] for r in group),
        ))
    assert len({(r["case"], r["supervised"], r["seed"]) for r in pairs}) == count * len(seeds) * 2
    write_csv(output / "sensitivity_summary.csv", summary)
    metadata = dict(case_count=count, sampler_seed=64091, ranges=RANGES, baseline_pid=parameters["PID"],
                    selected_checkpoints=checkpoints, weather="All 16 held-out profiles, balanced across cases",
                    savings_rule="Both runs successful; PPO has no more outside minutes or max deviation; "
                                 "PPO MAE no more than 0.15 C higher; PID energy positive.")
    (output / "sensitivity_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def normalization_diagnostic(output, count):
    cases, _ = parameter_cases(count)
    env = TemperatureEnv(supervise=False, weights=RewardWeights())
    fields = {11: "capacity_mj_k", 12: "conductance_w_k", 13: "heat_w",
              14: "cool_w", 15: "efficiency_over_cop"}
    compare = []
    for seed in settings()["seeds"]:
        folder = ROOT / "models/full/full_reward" / f"seed_{seed}"
        norm = PPOController.load(folder / load_record(folder)["best"]).normalization
        assert not norm.training
        obs = np.stack([env.reset(options={"scenario": case})[0] for case in cases])
        standardized = norm.normalize_obs(obs)
        for index, field in fields.items():
            compare.append(dict(seed=seed, feature=field, cases=count,
                                training_mean=norm.obs_rms.mean[index],
                                training_sd=float(np.sqrt(norm.obs_rms.var[index])),
                                clipped_at_bound=int(np.isclose(np.abs(standardized[:, index]), norm.clip_obs).sum()),
                                clip_limit=norm.clip_obs))
    write_csv(output / "normalization_diagnostic.csv", compare)
    print(f"Verified observation clipping on {count} case starts for all PPO seeds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=("analytical", "sensitivity", "normalization"))
    parser.add_argument("--cases", type=int, default=64)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.study == "analytical":
        analytical(OUTPUT)
    elif args.study == "sensitivity":
        sensitivity(OUTPUT, args.cases)
    else:
        normalization_diagnostic(OUTPUT, args.cases)

