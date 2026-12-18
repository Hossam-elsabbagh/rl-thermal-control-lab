"""Check the released V6 result tables, policy hashes and split integrity from disk."""
import json

import pandas as pd

from pure_v6.checkpoints import checksum
from pure_v6.data import ROOT,RESULTS,verify
from pure_v6.final import FINAL,FIELDS,KEYS,contrasts,digest,read_results


def main():
    splits=verify()
    rows=read_results()
    seeds=pd.read_csv(FINAL/"per_seed.csv").set_index(KEYS+["seed"])
    calculated=rows.groupby(KEYS+["seed"])[FIELDS].mean()
    pd.testing.assert_frame_equal(seeds[FIELDS],calculated,atol=1e-10,rtol=1e-10,check_dtype=False)
    observed=pd.read_csv(FINAL/"paired.csv")
    expected=contrasts(rows)
    pd.testing.assert_frame_equal(observed,expected,atol=1e-10,rtol=1e-10,check_dtype=False)
    report=json.loads((FINAL/"experiment_manifest.json").read_text())
    for name,expected_hash in report["files"].items():
        if digest(ROOT/name)!=expected_hash:
            raise ValueError(f"File hash mismatch: {name}")
    index=json.loads((RESULTS/"optimizer_checkpoint_manifest.json").read_text())
    for blob in index["artifacts"]:
        file=ROOT/blob["path"]
        if file.stat().st_size!=blob["bytes"] or checksum(file)!=blob["sha256"]:
            raise ValueError(f"Optimizer object mismatch: {blob['path']}")
    print(f"Verified {len(splits)} partitions and {len(rows)} saved final outcomes")


if __name__=="__main__":
    main()
