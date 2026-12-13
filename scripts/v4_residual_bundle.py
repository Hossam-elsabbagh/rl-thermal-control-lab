"""Build an offline notebook with two independent GPU workers and no audit data."""
import json
from scripts.v4_data import ROOT, write, sha
from scripts.v4_kaggle import FILES

SOURCES = (*[f for f in FILES if f not in ("scripts/v4_neural.py","scripts/v4_train.py",
                                          "config/search_v4.json","controllers/adaptive_v4.py")],
           "config/residual_v4.json","controllers/residual_v4.py","scripts/v4_residual.py")

LAUNCH = """
import platform, sys, subprocess, hashlib, time
import numpy as np, pandas as pd, torch
from scripts.v4_residual import CFG, OUT, MODELS, choose
from scripts.v4_data import write, sha
devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print('Visible GPUs', devices, flush=True)
if len(devices)!=2 or not all('T4' in d for d in devices):
    raise RuntimeError('Choose GPU T4 x2')
started = time.perf_counter()
OUT.mkdir(parents=True,exist_ok=True)
write(OUT/'hardware.json',dict(devices=devices,torch=str(torch.__version__),
    python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
    sources={f:sha(Path(f).read_bytes()) for f in sources}))

def phase(stage,jobs):
    launched=[]
    logs=[]
    for device in range(2):
        log = OUT/f'{stage}_{device}.log'
        logs.append(log)
        tasks=jobs[device::2]
        print('GPU', device, stage, tasks, flush=True)
        with log.open('a') as stream:
            launched.append(subprocess.Popen([sys.executable,'-u','-m','scripts.v4_residual',
                 '--device',f'cuda:{device}','--stage',stage,'--resume','--jobs',*tasks],
                 stdout=stream,stderr=subprocess.STDOUT))
    while any(p.poll() is None for p in launched):
        time.sleep(15)
        for i,log in enumerate(logs):
            lines=log.read_text().splitlines()
            if lines: print(stage,i,lines[-1], flush=True)
    for p,log in zip(launched,logs):
        if p.returncode:
            print(log.read_text()[-2500:])
            raise RuntimeError('Worker stopped. See saved checkpoint and log.')
    print('Completed',stage,round(time.perf_counter()-started,1),'s since launch',flush=True)

phase('search',[f'{r}:{s}' for r in CFG['recipes'] for s in CFG['search']])
best = choose()
print(pd.read_csv(OUT/'selection.csv'),flush=True)
print('Fresh confirmation',best,flush=True)
phase('confirm',[f'{best}:{s}' for s in CFG['confirm']])
files=sorted(OUT.glob('confirm_*_b.csv'))
assert len(files)==len(CFG['confirm'])
report=pd.concat([pd.read_csv(f) for f in files])
assert not report.duplicated(['seed','scenario']).any()
report.groupby(['domain','seed']).mean(numeric_only=True).to_csv(OUT/'confirmation.csv')
print(report.groupby('domain')[['success','study','mae','outside','cost','catastrophic']].mean())
write(OUT/'completed.json',dict(selected=best,seconds=time.perf_counter()-started,
      files={p.name:sha(p.read_bytes()) for p in [*OUT.glob('*.csv'),*MODELS.glob('*.pt')]}))
"""


def bundle():
    sources = {name:(ROOT/name).read_text(encoding="utf8") for name in SOURCES}
    bootstrap = ("from pathlib import Path\nimport os,sys\n"
                 "root=Path('/kaggle/working/residual')\nroot.mkdir(parents=True,exist_ok=True)\n"
                 "os.chdir(root)\nsys.path.insert(0,str(root))\n"
                 "sources="+repr(sources)+"\n"
                 "for name,text in sources.items():\n"
                 "    path=Path(name)\n    path.parent.mkdir(exist_ok=True,parents=True)\n"
                 "    path.write_text(text,encoding='utf8')\n")
    title = ("# Thermal control | Constrained recurrent PPO and residual PID\n"
             "The independent workers compare two batch sizes using a staged mixture of synthetic "
             "rooms. Both recipes advance from validation A to B. The larger lower confidence "
             "bound on B selects the recipe for fresh training seeds. No final evaluation runs here.")
    cells = [dict(cell_type="markdown",metadata={},id="overview",source=title.splitlines(True))]
    for key, text in (("code",bootstrap),("train",LAUNCH)):
        compile(text,key,"exec")
        cells.append(dict(cell_type="code",metadata={},id=key,source=text.splitlines(True),
                          execution_count=None,outputs=[]))
    path = ROOT/"notebooks/Thermal_Residual_PPO_T4.ipynb"
    write(path,dict(cells=cells,metadata=dict(kernelspec=dict(name="python3",language="python",
          display_name="Python 3")),nbformat=4,nbformat_minor=5))
    print(path,sha(path.read_bytes()))


if __name__=="__main__":
    bundle()
