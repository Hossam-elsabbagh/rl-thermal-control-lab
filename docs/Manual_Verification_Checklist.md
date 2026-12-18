# Manual verification

For V6, compare an independent machine's inference summary and seed ledger
with the published manifest. Open the V6 notebook in a live Colab session
and retain its independent run receipt if that check is performed.
[V6 reproducibility commands](V6_Experiments.md)

- Schedule and conduct the mentor review. Discuss the archived goal instability, randomized-plant difficulty, negative tariff-mechanism result and the limits of a synthetic simulator. A team member must obtain and record the mentor's sign-off personally.
- Ask a team member to clone the exact release commit on a different computer with Python 3.11. Run the independent check using the commands below and review the exit statuses, commit and SHA-256 list. Use a machine label that does not identify a person.
- Open the final notebook in a live Colab CPU runtime. Use the matching release commit. Execute all cells, review errors and compare saved summaries to the released artifacts. Record any differences and the runtime details.
- Record the independent machine and live Colab evidence only after the team has completed the checks.

## Independent machine

Windows PowerShell:

```powershell
py -3.11 -m scripts.independent_machine_check --machine second-computer
```

Linux:

```bash
python3.11 -m scripts.independent_machine_check --machine second-computer
```

The script writes the command outputs, statuses, commit and checksums to
`results/v4/independent_check_second-computer.json`. The checklist tracks
external verification that a local run cannot establish.
