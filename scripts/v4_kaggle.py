"""Create a self-contained GPU notebook using training code and synthetic generators only."""
import json
from scripts.v4_data import ROOT, OUT, write, sha

FILES = ("environment/__init__.py","environment/plant.py","environment/scenarios.py",
         "environment/scenarios_v2.py","environment/tariff.py","environment/batch_v4.py",
         "controllers/__init__.py","controllers/feedback_v4.py","controllers/adaptive_v4.py",
         "scripts/__init__.py","scripts/v4_data.py","scripts/v4_train.py","scripts/v4_neural.py",
         "config/default.json","config/tariff.json","config/search_v4.json")

PREPARE = """
from scripts.v4_data import ROOT, OUT, MANIFEST, generate_cases, write, identifiers, sha
from dataclasses import asdict
import gzip, json
records = {}
for stage, first, count in [('train',1400000,320),('a',1440000,80)]:
    name = 'test_'+stage+'_v4'
    path = ROOT/'data'/name/'cases.json.gz'
    path.parent.mkdir(parents=True,exist_ok=True)
    rows = [asdict(c) for c in generate_cases('test',first,count)]
    payload = gzip.compress(json.dumps(rows,separators=(',',':')).encode(),compresslevel=3,mtime=0)
    path.write_bytes(payload)
    records[name] = dict(path=path.relative_to(ROOT).as_posix(),count=count,sha256=sha(payload),
                         identities=identifiers(rows))
write(MANIFEST,records)
"""
LAUNCH = """
import subprocess,sys,torch,platform,numpy,pandas
from pathlib import Path
print('Development only. CPU and GPU results must be labelled separately.')
devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print('Visible GPUs',devices)
if len(devices)<2 or not all('T4' in d for d in devices[:2]):
    raise RuntimeError('Select two T4 GPUs before running training.')
from scripts.v4_data import OUT,write
write(OUT/'hardware.json',dict(devices=devices,torch=str(torch.__version__),numpy=numpy.__version__,
      python=platform.python_version(),pandas=pandas.__version__))
print('Each method gets 34 updates of 512 lanes. Check smoke measurements for projected time.')
workers=[]
for device,seeds in enumerate([['11','47','101'],['29','71']]):
    log = (OUT/f'worker_{device}.log').open('w')
    args=[sys.executable,'-u','-m','scripts.v4_neural','--device',f'cuda:{device}','--lanes','512',
          '--updates','34','--resume','--seeds',*seeds]
    workers.append(subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT))
codes=[p.wait() for p in workers]
for i in range(2):
    print((OUT/f'worker_{i}.log').read_text()[-1200:])
if any(codes):
    raise RuntimeError(codes)
dfs=[pandas.read_csv(p) for p in OUT.glob('*_development.csv')]
assert len(dfs)==25
report=pandas.concat(dfs).groupby(['method','seed']).mean(numeric_only=True)
report.to_csv(OUT/'gpu_per_seed.csv')
print(report)
"""


def bundle():
    sources = {p:(ROOT/p).read_text(encoding="utf8") for p in FILES}
    bootstrap = ("from pathlib import Path\nimport os,sys\n"
                 "root=Path('/kaggle/working/thermal_v4')\nroot.mkdir(parents=True,exist_ok=True)\n"
                 "os.chdir(root)\nsys.path.insert(0,str(root))\n"
                 "sources="+repr(sources)+"\n"
                 "for name,text in sources.items():\n"
                 "    path=Path(name)\n    path.parent.mkdir(exist_ok=True,parents=True)\n"
                 "    path.write_text(text,encoding='utf8')\n")
    cells = [dict(cell_type="markdown",id="about",metadata={},source=[
        "# Thermal control lab · dual T4 development trials\n",
        "Five independent seeds, shared synthetic training and validation A scenarios. "
        "The primary CPU study is frozen separately. No final scenarios or account credentials are included."])]
    for key,code in [("setup",bootstrap),("generate",PREPARE),("train",LAUNCH)]:
        compile(code,key,"exec")
        cells.append(dict(cell_type="code",id=key,metadata={},source=code.splitlines(keepends=True),
                          execution_count=None,outputs=[]))
    path = ROOT/"notebooks/Thermal_V4_Kaggle.ipynb"
    write(path,dict(cells=cells,metadata=dict(kernelspec=dict(name="python3",language="python",
          display_name="Python 3")),nbformat=4,nbformat_minor=5))
    write(OUT/"gpu_bundle.json",dict(source_sha256={p:sha(s.encode()) for p,s in sources.items()},
          status="packaged only",devices_requested=["T4","T4"],steps_per_seed=34*512*288))
    print(path)


if __name__=="__main__":
    bundle()
