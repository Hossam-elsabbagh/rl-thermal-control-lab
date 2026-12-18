"""Independent partitions with explicit sealed-test access."""
import argparse
from dataclasses import asdict, replace
import gzip
import json
import os
from pathlib import Path

from scripts.v4_data import ROOT, MANIFEST as V4, distinct, generate_cases, identifiers, decode, sha, write

MANIFEST = ROOT/"results/v6/split_manifest.json"
OUTPUT = os.environ.get("V6_EXPERIMENT_OUTPUT")
if OUTPUT:
    TRIAL_ROOT = (ROOT/OUTPUT).resolve()
    if not TRIAL_ROOT.is_relative_to((ROOT/"output").resolve()) or TRIAL_ROOT==(ROOT/"output").resolve():
        raise ValueError("V6_EXPERIMENT_OUTPUT must identify a new run folder under output/")
    RESULTS,MODELS,RESUME=TRIAL_ROOT/"results",TRIAL_ROOT/"models",TRIAL_ROOT/"resume"
else:
    RESULTS,MODELS,RESUME=ROOT/"results/v6",ROOT/"models/v6",ROOT/"output/v6_resume"
FAMILIES = ("test","robustness","randomized","ood")
DEVELOPMENT = ("test","robustness","randomized","ood","goal_test","goal_robustness")
STAGES = ("train","a","b","final")


def matrix():
    for stage_no,stage in enumerate(STAGES):
        for family_no,family in enumerate(FAMILIES if stage=="final" else DEVELOPMENT):
            yield family,stage,6_000_000+stage_no*100_000+family_no*10_000,320 if stage=="train" else 80


def split_name(family,stage):
    return f"{family}_{stage}_v6"


def manifest_digest():
    return sha(MANIFEST.read_bytes().replace(b"\r\n",b"\n"))


def freeze():
    if MANIFEST.exists():
        return verify()
    records = {}
    for family,stage,start,count in matrix():
        name = split_name(family,stage)
        cases = list(generate_cases(family.removeprefix("goal_"),start,count))
        if family.endswith("robustness") or family=="ood":
            # Add frozen-sensor episodes alongside the original ten stress types.
            for j in range(4,count,13):
                cases[j] = replace(cases[j],kind="stuck_sensor")
        rows = [asdict(case) for case in cases]
        payload = gzip.compress(json.dumps(rows,separators=(",",":")).encode(),compresslevel=3,mtime=0)
        path = ROOT/"data"/name/"cases.json.gz"
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            if path.read_bytes()!=payload:
                raise FileExistsError(path)
        else:
            with path.open("xb") as stream:
                stream.write(payload)
        records[name] = {"path":path.relative_to(ROOT).as_posix(),"sha256":sha(payload),
                         "count":count,"identities":identifiers(rows)}
    write(MANIFEST,records)
    return verify()


def verify():
    records = json.loads(MANIFEST.read_text())
    old = {n:r["identities"] for n,r in json.loads(V4.read_text()).items()}
    old["residual_audit_v4"] = json.loads((V4.parent/"residual/cases.json").read_text())["identities"]
    for path in (ROOT/"data").glob("*/synthetic*.json"):
        old[str(path.relative_to(ROOT))] = identifiers(json.loads(path.read_bytes()))
    assert set(records)=={split_name(f,s) for f,s,_,_ in matrix()}
    for family,stage,start,n in matrix():
        record = records[split_name(family,stage)]
        blob = (ROOT/record["path"]).read_bytes()
        assert sha(blob)==record["sha256"] and record["count"]==n
        assert [row[0] for row in record["identities"]]==list(range(start,start+n))
        if stage!="final":
            assert identifiers(json.loads(gzip.decompress(blob)))==record["identities"]
    distinct(old|{name:r["identities"] for name,r in records.items()})
    return records


def load(family,stage, *, seal=None):
    if stage=="final":
        lock=RESULTS/"final/evaluation_lock.json"
        if (seal is None or seal.get("split_manifest_sha256")!=manifest_digest()
                or not lock.is_file() or json.loads(lock.read_text())!=seal):
            raise PermissionError("Final cases require the locked evaluation manifest")
    elif stage not in ("train","a","b"):
        raise ValueError(stage)
    entry = json.loads(MANIFEST.read_text())[split_name(family,stage)]
    payload = (ROOT/entry["path"]).read_bytes()
    if sha(payload)!=entry["sha256"]:
        raise ValueError("Changed split")
    return decode(payload)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze",action="store_true")
    args = parser.parse_args()
    records = freeze() if args.freeze else verify()
    print("Verified",len(records),"partitions with",sum(r["count"] for r in records.values()),"cases")
