# V4 protocol

The scenario manifest stores a digest and seed for every case. Archive V3 results are development
evidence only. Validation A screens all structured policy recipes. Validation B is independent.
Keep the two highest lower confidence limits from A and choose the largest lower limit on B.
The lower limit is the 2.5th percentile of 10,000 scenario bootstrap means with seed observations
kept together. These are selection heuristics, not test confidence bounds.

The utility in scripts/v4_selection.py rewards goal success, penalizes shutdown and elapsed
minutes, and prioritizes no excursion on the nominal tariff task. Cross-plant and stress utility
penalizes cost, exposure and shutdown and rewards completed comfort-compliant days.
The architecture benchmark uses a common short budget as a separate development ablation.
It is excluded from deployment selection, as are the oracle and GPU experiments.
The training and evaluation inputs and predeclared reproducibility tolerances are in config/search_v4.json.
After selection, train from scratch with the independent confirmation seeds. Measure one-sided
degradation on B relative to the selected search mean per domain. A seed must pass every
domain in its family. Report unsuccessful replication without replacing the selected recipe.
Test on the confirmed policies, even if replication fails.

For each final comparison, average paired differences within scenario before resampling.
Report two-sided signed-rank tests on scenario differences, signed rank-biserial effect sizes
and Holm adjustment over the entire comparison family including supervised results.
The headline uses supervision off. The release lock identifies all selected coefficients,
fixed scaling code, tariff, plant, baseline gains and split digests. Each supervised or
unsupervised scenario-policy pair is run once. An interrupted unrecorded batch blocks
resumption. Completed batches can be summarized again without calling the simulator.

Run `python -m scripts.v4_data` to audit the manifest. Run `python -m scripts.v4_selection --resume`
only in a fresh study before locking. Keep the Kaggle notebook separate from the final release.
