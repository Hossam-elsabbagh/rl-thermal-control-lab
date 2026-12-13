"""Verify a release in place or repeat the search in isolation. No fresh final calls."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from scripts.v4_data import ROOT, OUT, MODELS, audit


def verify():
    from scripts.v4_final import seal, FINAL, digest
    import csv
    import gzip
    import pandas as pd
    from scripts.v4_report import check_grid
    from scripts.v4_final import paired
    if not (FINAL/"evaluation_lock.json").is_file():
        raise ValueError("Only a released evaluation can be verified")
    seal()
    tables=[]
    for p in sorted(FINAL.glob("*.csv.gz")):
        if p.with_name(p.name[:-7]+".started").read_text()!=digest(p):
            raise ValueError(p)
        tables.append(pd.read_csv(p))
    episodes=pd.concat(tables)
    check_grid(episodes,save=False)
    pd.testing.assert_frame_equal(paired(episodes),pd.read_csv(FINAL/"paired_comparisons.csv"),
                                  check_dtype=False,rtol=1e-10,atol=1e-12)
    print("Locked episodes and paired statistics verified",len(episodes))


def rerun(path):
    if path.exists():
        raise FileExistsError("Use a new directory for independent training")
    path.mkdir(parents=True)
    for folder in ("scripts","config","environment","controllers"):
        shutil.copytree(ROOT/folder,path/folder,ignore=shutil.ignore_patterns("__pycache__"))
    for folder in sorted((ROOT/"data").iterdir()):
        if folder.is_dir() and "final" not in folder.name:
            shutil.copytree(folder,path/"data"/folder.name)
    dest=path/"results/v4"
    dest.mkdir(parents=True)
    shutil.copyfile(OUT/"split_manifest.json",dest/"split_manifest.json")
    def run(module,*args):
        subprocess.run([sys.executable,"-m","scripts."+module,*args],cwd=path,check=True)
    for family in ("goal","tariff","cross","stress"):
        run("v4_tune",family)
        for p in sorted(MODELS.glob(family+"_*.json")):
            m=json.loads(p.read_text())
            if not (m["confirm"] or m["smoke"] or "repeat" in p.name):
                run("v4_train",family,m["name"]+":"+str(m["horizon"]),"--budget",str(m["budget"]),"--resume")
    run("v4_neural","--resume")
    run("v4_pareto")
    run("v4_selection","--resume")
    run("v4_analysis")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--search-in",type=Path)
    args=p.parse_args()
    audit()
    if args.smoke:
        from scripts.v4_equivalence import check
        for task in ("study","goal","tariff"):
            print(check(task,n=1000,length=8))
    verify()
    if args.search_in:
        rerun(args.search_in.resolve())
