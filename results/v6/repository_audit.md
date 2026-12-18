# Prior selection and purity audit

The V3, V4 and prior Kaggle policies use different policy classes, holdouts and budgets.
See the recomputed [archived aggregates](baseline_snapshot.json) before applying a historical label.
The V4 neural command includes a hand-coded feedback and feedforward skip connection.
Its features include a forecast formed from realized future loads plus noise.
The nominal archived CPU aggregates are reference evidence outside Tier A.

The archived selection data illustrates winner's curse. Screening many seeds creates an
upward bias in the maximum validation score. A disjoint B set and fresh training seeds
measure transfer of the recipe. Bootstrap intervals resample whole scenarios, with seeds
kept together. Identical-seed repeats measure implementation determinism separately.

The archived [selection-noise data](../v4/selection_noise.csv) contains 5 rows.
