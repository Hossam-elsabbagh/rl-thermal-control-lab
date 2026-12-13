"""Summarize stored development evidence and list local-only removal candidates. No deletion."""
from pathlib import Path
import csv
import subprocess
from scripts.v4_data import ROOT,OUT


def sizes():
    tracked=set(subprocess.check_output(["git","ls-files","-z"],cwd=ROOT).decode().split("\0"))
    rows,review=[],[]
    paths=[ROOT/name for name in ("results/v4","models/v4","models/v4/work",".venv-v4")]
    paths += sorted((ROOT/"output").glob("notebooks_v4_*"))+sorted((ROOT/"output").glob("gpu_setup_*"))
    paths += sorted((ROOT/"data").glob("*_v4"))
    for p in paths:
        if not p.is_dir():
            continue
        relative=p.relative_to(ROOT).as_posix()
        files=[f for f in p.rglob("*") if f.is_file()]
        total=sum(f.stat().st_size for f in files)
        rows.append([relative,len(files),total])
        if (relative.startswith("output/") or relative in (".venv-v4","models/v4/work")) and not any(
                f.relative_to(ROOT).as_posix() in tracked for f in files):
            review.append([relative,total,"Local scratch or optimizer state. Review resume needs before removal."])
    for name,headers,values in [("size_report",["path","files","bytes"],rows),
                                 ("deletion_candidates",["path","bytes","reason"],review)]:
        with (OUT/(name+".csv")).open("w",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(headers)
            writer.writerows(values)


if __name__=="__main__":
    sizes()
