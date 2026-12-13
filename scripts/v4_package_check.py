"""Test the exact exported notebook setup in isolation, without access to any final data."""
import json
import subprocess
import sys
import time
from scripts.v4_data import ROOT,OUT,write

if __name__=="__main__":
    path=ROOT/"output"/f"gpu_setup_{time.time_ns()}"
    path.mkdir(parents=True)
    cells=json.loads((ROOT/"notebooks/Thermal_V4_Kaggle.ipynb").read_text(encoding="utf8"))["cells"]
    source="".join(cells[1]["source"]).replace("Path('/kaggle/working/thermal_v4')","Path.cwd()")
    work=path/"setup.py"
    work.write_text(source+"\n"+"".join(cells[2]["source"]),encoding="utf8")
    subprocess.run([sys.executable,str(work)],cwd=path,check=True)
    subprocess.run([sys.executable,"-m","scripts.v4_neural","--seeds","11","--methods","ppo",
                    "--lanes","16","--updates","1"],cwd=path,check=True)
    data=json.loads((path/"results/v4/split_manifest.json").read_text())
    ref=json.loads((OUT/"split_manifest.json").read_text())
    assert set(data)=={"test_train_v4","test_a_v4"}
    assert all(r["identities"]==ref[k]["identities"] for k,r in data.items())
    write(OUT/"gpu_package_check.json",dict(verified_on="Windows CPU",development_only=True,
                                            gpu_run_verified=False,smoke="passed"))
