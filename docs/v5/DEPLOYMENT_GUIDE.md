# Local mock deployment and qualification

Use the pinned research requirements for historical training, reproducibility
and tests. The V5 monitor and dashboard have a separate runtime lock.

```powershell
py -3.11 -m venv .venv-v5
.\.venv-v5\Scripts\python.exe -m pip install -r requirements-v5-runtime.txt
.\.venv-v5\Scripts\python.exe -m thermal_v5.monitor --journal output/v5-monitor.jsonl
.\.venv-v5\Scripts\python.exe -m streamlit run app_v5.py --server.address=127.0.0.1 --server.port=8505
```

```bash
python3.11 -m venv .venv-v5
.venv-v5/bin/python -m pip install -r requirements-v5-runtime.txt
.venv-v5/bin/python -m thermal_v5.monitor --journal output/v5-monitor.jsonl
.venv-v5/bin/python -m streamlit run app_v5.py --server.address=127.0.0.1 --server.port=8505
```

Run monitor and dashboard in separate terminals. Add `--shadow` to the
monitor invocation for read-only mock shadow. Use a fresh journal name
each run. Back up the journal volume and reviewed source commit. Rollback
for the mock uses the previous image and a fresh journal. External backup,
retention and signing policies are site-owned.

```bash
docker compose -f compose.v5.yaml config --quiet
docker compose -f compose.v5.yaml up --build -d
docker compose -f compose.v5.yaml logs
docker compose -f compose.v5.yaml down
```

The UI is at `http://127.0.0.1:8505`. Compose creates a new journal
directory on each start. The published port is loopback-only. The monitor
health interface stays inside the shared local network namespace.

## Optional local MLflow

In a separate Python 3.11 environment, install `requirements-v5-tracking.txt`
and run `python -m scripts.v5_tracking --store output/v5-mlflow`. The import
validates the scenario manifest and logs metrics, file hashes and source
evidence to SQLite and a local artifact directory. It never promotes a
policy or opens a network service. For reproducible research the independent
CSV and JSON manifests remain the source of record.

## Lab and field progression

1. Run the tests and review the issue log and graph. Use identical
   telemetry playback against the candidate and the existing controller.
2. Use an isolated lab rig and verified equipment specifications. Confirm
   signal direction, units, expiry, readback, rejected commands and
   verified reversal lockout. Inject failures and confirm local authority
   survives process interruption and stale telemetry.
3. Review independent protections and commission the facility with an
   authorized engineer. Run an authenticated read-only site shadow and
   separate estimates from metered outcomes.
4. Approve limits, authorization, stop criteria, duty owner and rollback
   before a supervised pilot. Observe measured energy and comfort over
   representative conditions before widening deployment.

No lab hardware, site telemetry or physical approvals were supplied.
