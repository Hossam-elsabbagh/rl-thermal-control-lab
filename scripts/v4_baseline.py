"""Recompute the archived V3 development results from episode records."""
import json
import pandas as pd
from scripts.v4_data import ROOT, OUT, write
from scripts.paired_statistics import paired_summary
from scripts.evidence_v3 import holm

SOURCE = ROOT / "results/v3"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    read = lambda f: pd.read_csv(SOURCE / (f + ".csv"))
    g, t = (read(f"final/{name}_episodes") for name in ("goal", "tariff"))
    val = read("goal_validation_per_seed").query("variant == 'goal_normalized'")
    noise = val.pivot(index="seed", columns="stage", values="validation_success")
    noise["change"] = noise.confirm - noise.candidate
    noise.to_csv(OUT / "selection_noise.csv")
    tables = {}
    for df, task in [(g, "goal"), (t, "tariff")]:
        fields = ["successful", "minutes_outside", "mae", "kwh", "saturation_pct"]
        fields += ["cost", "study_rule_success"] if task == "tariff" else []
        groups = df.groupby(["split","controller"])
        summary = groups[fields].mean()
        summary["n"] = groups.size()
        summary["catastrophes"] = groups.catastrophic.sum()
        tables[task] = summary.reset_index().to_dict("records")
    f = g.query("controller == 'goal_normalized'")
    example = f.query("scenario == 'nominal-81000' and seed == 11").iloc[0]
    alg = pd.concat([read(f"{s}_500000_validation_per_seed") for s in ("control","algorithms","stress")])
    by = alg.groupby("variant").agg(cost=("cost","mean"), sd=("cost","std"), seeds=("seed","nunique"),
                                    seconds=("seconds","mean"), budget=("budget","min"),
                                    scenarios=("validation_scenarios","min"))
    # Rebuild the archived comparison family using its original bootstrap and seed pairing.
    comparisons = []
    for r in read("final/paired_comparisons").itertuples():
        d = (g if r.task == "goal" else t)
        d = d[d.split == r.split]
        l, b = [d[d.controller == c] for c in (r.candidate, r.baseline)]
        keys = ["scenario","seed"] if b.seed.notna().any() else ["scenario"]
        joined = l.merge(b[keys+[r.metric]], on=keys, suffixes=("", "_base"), validate="many_to_one")
        pairs = [(x["scenario"],x["seed"],{"v":float(x[r.metric])},{"v":float(x[r.metric+"_base"])})
                 for x in joined.to_dict("records")]
        z = paired_summary(pairs, "v")
        comparisons.append(dict(task=r.task,split=r.split,controller=r.candidate,baseline=r.baseline,
                                metric=r.metric,delta=z["difference"],ci=z["ci95"],p=z["wilcoxon"]["p"],
                                pct=100*z["difference"]/b[r.metric].mean() if b[r.metric].mean() else None))
    for row, p in zip(comparisons,holm([x["p"] for x in comparisons])):
        row["holm"] = p
    rescue = read("goal_supervisor_audit").query("unsupervised_end == 'catastrophic'")
    config = json.loads((SOURCE/"rl_equation_constants.json").read_text())
    oracle = read("oracle_validation_episodes")
    tables.update(settings=config, goal_counts={"all":len(f),"all_catastrophic":int(f.catastrophic.sum()),
                  "example":example[["scenario","seed","mae","saturation_pct"]].to_dict()},
                  selection=noise.reset_index().to_dict("records"), seed_sd=noise.std().to_dict(),
                  validation_n=sorted(map(int,val.validation_scenarios.unique())),
                  reproduced90=(noise>=.9).sum().to_dict(), algorithms=by.reset_index().to_dict("records"),
                  rescued_kwh=rescue[["unsupervised_kwh","supervised_kwh","supervised_kwh_after_original_end"]].mean().to_dict(),
                  oracle_cost_by_controller=oracle.groupby("controller").cost.mean().to_dict(),
                  comparisons=comparisons, notes=["V3 is development only. Nominal goal and stress have separate denominators.",
                  "The archived oracle gap does not identify a single causal mechanism."])
    write(OUT/"baseline_snapshot.json",tables)
    print(tables["goal_counts"],tables["oracle_cost_by_controller"],noise,by)


if __name__ == "__main__":
    main()
