# Project status

## Completed

- Reviewed the original four-page proposal twice and preserved the source. The pasted request adds implementation detail to the proposal. No conflicting requirement was identified.
- Built and verified the simulator, electrical model, reward, safety supervisor, training/evaluation pipeline, Streamlit dashboard and Colab demonstration notebook.
- Installed two independent Windows virtual environments from pinned dependencies. Both environment checkers and 23 Pytest tests passed. The notebook's five code cells executed in the project Jupyter kernel with a saved PPO model and its normalization. The results and plot are saved in the notebook.
- Validation tuned the thermostat to 0.25 °C on / 0.15 °C off at 0.8 command. PID uses gains 0.55, 1.2 and 0.0 with a configurable derivative filter.
- Completed five PPO seeds for each of three reward variants at exactly 500,000 transitions. Total scientific budget was 7,500,000 transitions, consisting of 2,500,000 main and 5,000,000 ablation transitions. Single-environment performance pilots and 4,000-transition smoke runs are retained separately.
- Audited 224 nominal, 420 robustness and 480 ablation episode summaries against the frozen inputs and saved per-decision traces. All nominal trajectories stayed in band. PPO used 27.37 kWh on average versus 29.46 for the thermostat and 27.49 for PID.
- Benchmarked a saved full policy on the Intel i5-1135G7 CPU. Median / p95 inference was 0.381 / 0.996 ms for normalization and prediction.
- Verified the dashboard on desktop and mobile-size Chromium. The three-controller nominal CSV includes 864 rows. The final browser check at 390 px had no page overflow or browser console problems.

## Evidence

- [Experimental results and per-seed budgets](docs/Experimental_Results.md)
- [Verification report and reproduction](docs/Verification_Report.md)
- [Frozen evaluation audit log](results/logs/full_evaluation_and_verification.txt)
- [Requirement traceability](docs/Requirements_Traceability.md)

## External verification

Actual mentor agreement, checkpoint responses, final comments and team sign-off are open. Local notebook rehearsal passed. Live Colab and independent-machine execution remain unverified.

