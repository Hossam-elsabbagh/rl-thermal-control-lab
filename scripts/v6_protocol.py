"""Reproduce the approved campaign in an independent, resumable output directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


GROUPS=(
    ("goal_dense","goal_no_shaping","goal_wide"),
    ("tariff_ppo_h0","tariff_ppo_h6","tariff_ppo_h12","tariff_ppo_h24","tariff_ppo_h48",
     "tariff_sac","tariff_td3"),
    ("tariff_wide","tariff_recurrent"),
    ("tariff_constrained",)
)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path,help="Independent directory under output/")
    parser.add_argument("--workers",type=int,default=4)
    opts=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    env=os.environ|{"V6_EXPERIMENT_OUTPUT":opts.output.as_posix()}
    settings=json.loads((root/"config/training_v6.json").read_text())
    out=(root/opts.output).resolve()/"results"

    def cmd(module,*args):
        subprocess.run([sys.executable,"-u","-m",module,*map(str,args)],cwd=root,env=env,check=True)

    cmd("pure_v6.data")
    cmd("pure_v6.campaign","smoke","--recipes","goal_dense","tariff_ppo_h6","tariff_sac","tariff_td3",
        "tariff_recurrent","--workers",1)
    for group in GROUPS:
        cmd("pure_v6.campaign","search","--recipes",*group,"--workers",opts.workers)
    for task,recipes in (("goal",GROUPS[0]),("tariff",tuple(x for group in GROUPS[1:] for x in group))):
        selection=out/"selection"/f"{task}.json"
        if not selection.exists():
            cmd("pure_v6.selection",task,"b","--recipes",*recipes)
        name=json.loads(selection.read_text())["winner"]
        if task=="goal":
            cmd("pure_v6.campaign","confirm","--recipes",name,"--workers",opts.workers)
        else:
            cmd("pure_v6.campaign","tariff_full","--recipes",name,"--workers",opts.workers,
                "--steps",settings["tariff_extension_steps"])
    if not (out/"baseline_selection.json").exists():
        cmd("pure_v6.tune_baselines")
    cmd("pure_v6.mechanism")
    print("Independent development run complete. Verify the published sealed evidence with pure_v6.final summarize.")


if __name__=="__main__":
    main()
