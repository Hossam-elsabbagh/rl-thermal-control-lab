"""Report v2 evidence under the v3 statistical protocol."""
import json
from collections import defaultdict
from statistics import mean, stdev

from environment.scenarios import ROOT
from scripts.baseline_v3 import OUTPUT, read
from scripts.evaluation import write_csv


def holm(p_values):
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError("P-values must be finite and in [0, 1].")
    count = len(p_values)
    adjusted = [0.] * count
    maximum = 0.
    for rank, index in enumerate(sorted(range(count), key=p_values.__getitem__)):
        maximum = max(maximum, min(1., (count - rank) * p_values[index]))
        adjusted[index] = maximum
    return adjusted


def compare_archives():
    output = []
    for root in sorted((ROOT / "results/v2").glob("tariff_*_24_ppo")):
        comparisons = json.loads((root / "paired_summary.json").read_text(encoding="utf-8"))["comparisons"]
        groups = defaultdict(list)
        for r in comparisons:
            if not r["summary"]:
                continue
            groups[(r["split"], r["supervised"], r["subset"])].append(r)
        for (split, safety, subset), family in groups.items():
            p_values = [r["summary"]["wilcoxon"]["p"] for r in family]
            for r, p, corrected in zip(family, p_values, holm(p_values)):
                s = r["summary"]
                percent = r["percent_savings_positive_baseline"]
                output.append(dict(study=root.name, split=split, supervised=safety, subset=subset,
                                   metric=r["metric"], candidate=r["candidate"], baseline=r["baseline"],
                                   scenarios=s["cases"], pairs=s["pairs"], difference=s["difference"],
                                   ci_low=s["ci95"][0], ci_high=s["ci95"][1],
                                   percent_change=percent["difference"] if percent else None,
                                   percent_ci_low=percent["ci95"][0] if percent else None,
                                   percent_ci_high=percent["ci95"][1] if percent else None,
                                   p_raw=p, p_holm=corrected, family_size=len(family),
                                   rank_biserial=s["wilcoxon"]["rank_biserial"], effect_dz=s["effect_dz"],
                                   seed_sd=s["seed_sd"],
                                   seed_range_min=min(s["per_seed"].values()),
                                   seed_range_max=max(s["per_seed"].values()),
                                   inference=("adjusted p below 0.05 and CI excludes zero"
                                              if corrected < .05 and s["ci95"][0] * s["ci95"][1] > 0
                                              else "no significant difference")))
    return output


def per_seed():
    groups = defaultdict(list)
    roots = [*sorted((ROOT / "results/v2").glob("tariff_*")), ROOT / "results/v2/goal_challenge"]
    for root in roots:
        path = root / "episodes.csv"
        if not path.is_file():
            continue
        for row in read(path.relative_to(ROOT)):
            if not row.get("seed"):
                continue
            groups[(root.name, row["split"], row["supervised"], row["controller"], int(row["seed"]))].append(row)
    rows = []
    for (study, split, supervised, controller, seed), batch in sorted(groups.items()):
        count = sum(r.get("successful", r.get("success")) == "True" for r in batch)
        rows.append(dict(study=study, split=split, supervised=supervised,
                         controller=controller, seed=seed, scenarios=len(batch),
                         pilot="smoke" in study, success_rate=count / len(batch),
                         mean_cost=mean(float(r["cost"]) for r in batch) if "cost" in batch[0] else None,
                         mean_kwh=mean(float(r["kwh"]) for r in batch),
                         mean_minutes_outside=mean(float(r["minutes_outside"]) for r in batch)))
    return rows


def seed_spread(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in ("study", "split", "supervised", "controller", "pilot"))].append(row)
    output = []
    for key, group in sorted(groups.items()):
        values = dict(zip(("study", "split", "supervised", "controller", "pilot"), key))
        for metric in ("success_rate", "mean_cost", "mean_minutes_outside"):
            data = [row[metric] for row in group if row[metric] is not None]
            if data:
                output.append(values | {"metric": metric, "seeds": len(data),
                                        "minimum": min(data), "maximum": max(data),
                                        "sd": stdev(data) if len(data) > 1 else None})
    return output


def main():
    paired = compare_archives()
    seeds = per_seed()
    write_csv(OUTPUT / "archived_paired_holm.csv", paired)
    write_csv(OUTPUT / "archived_per_seed.csv", seeds)
    write_csv(OUTPUT / "archived_seed_spread.csv", seed_spread(seeds))
    lines = [
        "# V3 findings", "", "## Archived evidence", "",
        "All comparisons in this section are exploratory. The new final sets are frozen and unevaluated.", "",
        "Regenerate these tables with `python -m scripts.evidence_v3`.", "",
        "[Per-seed outcomes](archived_per_seed.csv) · [Seed spread](archived_seed_spread.csv) · "
        "[Paired effects, intervals, and Holm adjustment](archived_paired_holm.csv)", "",
        "The archived SAC and 12-decision PPO runs are two-scenario smoke tests, not comparative evidence. "
        "Their rows are labeled pilot in the per-seed table and omitted from inference.", "",
        "| Archived study | Split | Supervision | Baseline | PPO cost saved | 95% CI | Raw p | Holm p |",
        "|---|---|---|---|---:|---|---:|---:|",
    ]
    for r in paired:
        if r["metric"] == "cost" and r["subset"] == "all":
            lines.append(f"| {r['study']} | {r['split']} | {r['supervised']} | {r['baseline']} | "
                         f"{r['difference']:.3f} | [{r['ci_low']:.3f}, {r['ci_high']:.3f}] | "
                         f"{r['p_raw']:.4g} | {r['p_holm']:.4g} |")
    (OUTPUT / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
