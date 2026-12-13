"""Run both legacy notebooks against private copies to preserve frozen evidence."""
import shutil
import subprocess
import time
from pathlib import Path
from scripts.v4_data import ROOT,OUT,write

if __name__=="__main__":
    scratch = ROOT/"output"/("notebooks_v4_"+str(time.time_ns()))
    scratch.mkdir(parents=True)
    # Final_Project invokes pytest. Include all tracked test fixtures, never the project venv.
    names=subprocess.check_output(["git","ls-files","-z"],cwd=ROOT).decode().split("\0")
    for name in filter(None,names):
        dest=scratch/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,dest)
    rows=[]
    for name in ("Project_Demo","Final_Project"):
        start=time.perf_counter()
        cmd=[shutil.which("jupyter-nbconvert"),"--to","notebook","--execute","--ExecutePreprocessor.timeout=1800",
             "--ExecutePreprocessor.kernel_name=rl-thermal-control","--output-dir",str(OUT),
             str(scratch/"notebooks"/(name+".ipynb"))]
        with (OUT/(name+".log")).open("w") as log:
            r=subprocess.run(cmd,cwd=scratch,stdout=log,stderr=subprocess.STDOUT)
        rows.append(dict(notebook=name,status=r.returncode,seconds=time.perf_counter()-start))
        write(OUT/"notebook_checks.json",rows)
        print(rows,flush=True)
    if any(r["status"] for r in rows):
        raise SystemExit(1)
