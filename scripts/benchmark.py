import argparse
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import psutil
import torch

from controllers.ppo_controller import PPOController
from environment.scenarios import ROOT, read_split
from environment.temperature_env import RewardWeights, TemperatureEnv
from scripts.train import load_record, save_json


def benchmark(mode, seed, repeats=1500, warmup=200, *, output=None):
    torch.set_num_threads(1)
    source = ROOT / "models" / mode / "full_reward" / f"seed_{seed}"
    record = load_record(source)
    path = source / record["best"]
    controller = PPOController.load(path)
    s = read_split("validation")[0]
    env = TemperatureEnv(supervise=True, weights=RewardWeights())
    obs, _ = env.reset(options={"scenario": s})
    action_times = []
    end_to_end_times = []
    for index in range(warmup + repeats):
        start = perf_counter_ns()
        action = controller(obs)
        middle = perf_counter_ns()
        obs, _, terminated, truncated, _ = env.step([action])
        end = perf_counter_ns()
        if index >= warmup:
            action_times.append((middle - start) / 1e6)
            end_to_end_times.append((end - start) / 1e6)
        if terminated or truncated:
            obs, _ = env.reset(options={"scenario": s})
    cpu = platform.processor()
    gpu = []
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        adapter = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_VideoController).Name"], capture_output=True, text=True, check=False)
        gpu = adapter.stdout.strip().splitlines()
    report = dict(mode=mode, seed=seed, checkpoint=record["best"], cpu=cpu,
                  memory_bytes=psutil.virtual_memory().total, available_memory_bytes=psutil.virtual_memory().available,
                  os=platform.platform(), python=platform.python_version(),
                  gpu_adapters=gpu, cuda_available=torch.cuda.is_available(), device="CPU", torch_threads=1,
                  package_versions={k: version(k) for k in ["torch", "gymnasium", "stable-baselines3", "numpy",
                                                            "pandas", "matplotlib", "streamlit", "pytest", "tensorboard"]},
                  policy_bytes=(path / "policy.zip").stat().st_size,
                  normalization_bytes=(path / "normalization.pkl").stat().st_size,
                  training_seconds=record["seconds"], collected_transitions=record["steps"],
                  warmup=warmup, measurements=repeats)
    for name, values in [("action", action_times), ("end_to_end", end_to_end_times)]:
        report[f"{name}_median_ms"] = float(np.median(values))
        report[f"{name}_p95_ms"] = float(np.percentile(values, 95))
    output = output or ROOT / "results" / mode
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "benchmark.json", report)
    save_json(output / "benchmark_samples.json", {"action_ms": action_times, "end_to_end_ms": end_to_end_times})
    print(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    benchmark(args.mode, args.seed, output=args.output)

