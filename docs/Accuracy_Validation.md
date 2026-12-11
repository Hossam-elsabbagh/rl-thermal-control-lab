# Thermal simulation accuracy checks

Three software experiments measure numerical error, agreement with the independent BOPTEST single-zone emulator, and sensitivity of controller performance to assumed equipment and building parameters.

## 1. Exact analytical solution

The room follows a first-order heat balance. For constant ambient temperature, actuator power and heat load, the exact temperature approaches the equilibrium exponentially with time constant C/UA. With zero conductance, temperature changes linearly. The experiment integrates six hours in each of five conditions: free float, heating, cooling, thermal equilibrium, and zero conductance. Error is evaluated at the same five-minute output times for every internal step size.

| Internal step | Largest temperature error across the five cases |
|---:|---:|
| 300 s | 0.082197 °C |
| 50 s (current default) | 0.013523 °C |
| 25 s | 0.006753 °C |
| 12.5 s | 0.003374 °C |

Errors decrease with step size in every nontrivial case. Equilibrium and zero-conductance results agree to floating-point precision. Integrated input energy agrees with the closed-form energy in every constant-command run. [Case summary](../results/accuracy/analytical_summary.csv) · [Per-decision traces](../results/accuracy/analytical_traces.csv)

## 2. Official BOPTEST R1C1 FMU

The Linux FMU from the official [IBPSA testcase1 source at the pinned commit](https://github.com/ibpsa/project1-boptest/tree/e25894864610548f3f1b3be517f73efb83752b22/testcases/testcase1) ran in a network-disabled Linux container using FMPy. The FMU ran 1,728 communication steps over 24 hours. The project replay used identical thermal power commands, the FMU's initial room temperature, the same continuous sinusoidal outdoor forcing, 1 MJ/K thermal capacity, 100 W/K conductance and zero internal load. Modelica's actuator overwrite applied the commanded signed power. Every command and ambient sample was checked before the comparison.

| Internal project step | Temperature RMSE | Maximum absolute difference | Project outside 20–24 °C | FMU outside 20–24 °C |
|---:|---:|---:|---:|---:|
| 50 s | 0.010616 °C | 0.023762 °C | 998.248 min | 998.352 min |
| 25 s | 0.005300 °C | 0.011859 °C | 998.299 min | 998.352 min |
| 12.5 s | 0.002646 °C | 0.005915 °C | 998.324 min | 998.352 min |

Outside-band duration is estimated by linear interpolation between the shared 50-second observation times. The input schedule includes open-loop drift and intentionally crosses the band. Input energy was 19.898990 kWh on both sides using the reference's conversion of absolute commanded thermal power divided by 0.99. The official model labels this energy as gas input. Matching it verifies the common power conversion and integration in this experiment. Accuracy for a particular building and device requires data for that equipment and building. [FMU measurements](../results/accuracy/boptest_reference/reference_trace.csv) · [Aligned outputs](../results/accuracy/boptest_reference/aligned_traces.csv) · [Comparison summary](../results/accuracy/boptest_reference/comparison.csv) · [Repeatability check](../results/accuracy/boptest_reference/repeatability.txt)

## 3. Controller sensitivity

A seeded Latin hypercube covered 64 parameter combinations. The ranges were ±30% around each source case for thermal capacity and conductance, ±25% for both thermal output capacities, heating efficiency 0.90–1.00, and cooling COP 2.4–4.0. All 16 held-out weather traces appear four times. The comparison paired the tuned PID with each of five frozen full PPO policies for each case and supervision setting. It used the existing thermal comparability rule and positive PID energy requirement.

| Supervision | Matched pairs | PID meeting success criteria | PPO meeting success criteria | Eligible savings comparisons |
|---|---:|---:|---:|---:|
| Off | 320 | 320 | 30 | 0 |
| On | 320 | 320 | 32 | 0 |

The prior small nominal electricity advantage over PID did not carry over under those parameter changes. At case start all 320 policy observations in the diagnostic hit the observation-normalization bound for both heater and cooler capacities, and 310 of 320 hit the bound for efficiency divided by COP. Capacity and conductance stayed away from the clipping limit in those observations. These observations identify an out-of-training-distribution shift. An isolation study could quantify the separate influence of each input. The absolute parameter ranges are exploratory assumptions around the simulator configurations. [Sampling configuration](../results/accuracy/sensitivity_config.json) · [Scenario parameters](../results/accuracy/sensitivity_inputs.csv) · [Pair outcomes](../results/accuracy/sensitivity_pairs.csv) · [Normalization diagnostic](../results/accuracy/normalization_diagnostic.csv)

## Reproduce on Windows

The BOPTEST step uses a running Docker Linux engine, Python 3.11 and the existing project venv. The script keeps the FMI packages and native dependencies in its isolated Linux container.

```powershell
.\.venv\Scripts\python.exe -m scripts.accuracy analytical
.\scripts\run_boptest_reference.ps1
.\.venv\Scripts\python.exe -m scripts.accuracy sensitivity
.\.venv\Scripts\python.exe -m scripts.accuracy normalization
.\.venv\Scripts\python.exe -m scripts.plot_accuracy
.\.venv\Scripts\python.exe -m pytest -q
```

[Combined figure](../results/accuracy/accuracy_checks.png) · [Test log](../results/accuracy/pytest.txt)

