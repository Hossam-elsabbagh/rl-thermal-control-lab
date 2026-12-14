"""Import a reviewed simulation run into a local MLflow SQLite store."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from thermal_v5.inputs import fingerprint


def track(evidence, store):
    import mlflow

    manifest=json.loads((evidence/"lock.json").read_text(encoding="utf8"))
    seal=manifest.pop("sha256")
    if fingerprint(manifest)!=seal or set(manifest["test"])&set(manifest["training"]):
        raise ValueError("Experiment integrity check failed")
    rows=pd.read_csv(evidence/"scenarios.csv")
    if set(rows.seed)!=set(manifest["test"]) or not rows.complete.all():
        raise ValueError("Incomplete or mismatched simulation results")
    store.mkdir(parents=True,exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(store/'tracking.db').resolve().as_posix()}")
    client=mlflow.MlflowClient()
    name="Thermal Control Lab V5"
    experiment=client.get_experiment_by_name(name)
    experiment_id=(experiment.experiment_id if experiment else
                   client.create_experiment(name,artifact_location=(store/"artifacts").resolve().as_uri()))
    with mlflow.start_run(experiment_id=experiment_id,run_name=f"simulation-{seal[:10]}") as run:
        mlflow.set_tags({"evaluation_sha256":seal,"qualification":"mock-only","promotion":"disabled"})
        mlflow.log_params({"budget":manifest["budget"],"days":manifest["days"],
                           "learning_seeds":len(manifest["models"]),"scenarios":len(manifest["test"])})
        names=("lock.json","scenarios.csv","paired.csv","runtime.json","learning.csv","faults.csv")
        for name in names:
            artifact=evidence/name
            if artifact.is_file():
                mlflow.log_artifact(str(artifact))
                mlflow.set_tag("sha256."+name,sha256(artifact.read_bytes()).hexdigest())
        for method,group in rows.groupby("controller"):
            for metric in ("cost","kwh","mae","outside_minutes","peak_kw"):
                mlflow.log_metric(f"{method}.{metric}",float(group[metric].mean()))
        return run.info.run_id


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--evidence",type=Path,default=Path("results/v5/standard_release"))
    parser.add_argument("--store",type=Path,default=Path("output/v5-mlflow"))
    opts=parser.parse_args()
    print(track(opts.evidence,opts.store))
