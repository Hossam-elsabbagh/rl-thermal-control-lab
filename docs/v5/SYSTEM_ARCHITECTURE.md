# V5 software architecture

```mermaid
flowchart LR
    S[Timestamped telemetry] --> V[Sensor quality]
    F[As-issued forecast history] --> C[Forecast validation]
    V --> P[Controller proposal]
    C --> P
    V --> A[Independent supervisor]
    P --> A
    A --> M[Mock command transport]
    M --> D[Mock equipment and RC zones]
    D --> S
    D --> R[JSONL evidence]
    A --> R
    R --> U[Read-only monitoring]
    A --> X[Shadow proposal log]
```

`inputs`, `safety`, `device` and `service` own distinct contracts. The supervisor
receives quality and equipment health. Proposals cannot submit directly.
`experiment` drives the mock device and numerical plant. `monitor` provides
loopback HTTP health and status, while `app_v5.py` reads status, archived results
and its own simulation. Decision timestamps and monotonic deadline timing use
separate clocks.

### Telemetry and forecasts

Temperatures are Celsius and observation times are UTC-compatible epoch seconds.
The monitor reports missing, invalid, delayed, stale, out-of-order, duplicated,
out-of-range and nonfinite data. Suspicious flatlining uses resolution, a
window, actuator excitation and independent references when available.
Room equilibrium at constant load can still resemble flatlining. Reference
disagreement and monotonic relative drift are diagnostic. Noise inference
uses repeated reversals to reduce transient false alarms. Thresholds need
site calibration and independent sensor placement.

A forecast contains issue time, arrival time, valid times and provider and
model versions. An available issue must arrive before the current decision.
Future validity times are expected. Future issue and arrival times are rejected.
The generic cache hashes normalized configuration and inputs with issue time
and a schema version, has bounded size and TTL, and supports invalidation.
The synthetic provider uses issued occupancy schedules and persistence of
currently observable weather. Archived historical forecasts can be supplied
through the same typed contract. External provider clients need site adapters.
There is a forecast-free PI path. Oracle forecasts are confined to research.
The archived V4 cached implementation is reproduced by a regression test.

### State, command transport and shadow

```mermaid
stateDiagram-v2
    [*] --> INITIALIZING
    INITIALIZING --> RECOVERY: healthy permitted samples
    RECOVERY --> NORMAL: sample count reached
    NORMAL --> DEGRADED: late or invalid inference
    NORMAL --> FALLBACK: telemetry or link lost
    NORMAL --> MANUAL_OVERRIDE: manual ownership
    NORMAL --> EMERGENCY: trip
    EMERGENCY --> RECOVERY: authorized acknowledgment and healthy data
    FALLBACK --> RECOVERY: healthy data
    DEGRADED --> RECOVERY: healthy data
    MANUAL_OVERRIDE --> RECOVERY: local operator releases
```

A latched independent interlock or emergency limit precedes local/manual
ownership. A health failure delegates to local control. With usable
telemetry a late or invalid proposal can route to conventional PI. A
temperature guard vetoes commands in the wrong direction on the comfort
boundary. The actuator can still be subject to timing limits. The simulator
models a local owner with separate telemetry. A zero software command is
never assumed to make a physical installation safe.

Issued, approved, submitted, acknowledged and later applied actions have
separate fields. The mock uses command expiry, duplicate detection, ramp,
capacity, start/stop delays, mode interlocks, readback and simulated faults.
An acknowledgment confirms receipt. State readback reports applied action.
Shadow accepts a read-only adapter and dispatches and releases nothing.
Changing the mode to physical raises a configuration error. No BACnet,
Modbus or MQTT endpoint is bundled.

The service stores PI integrals with schema, config fingerprint and trip
state in an atomic replacement file. Restoration validates the snapshot,
releases prior mock ownership, requires healthy recovery and preserves a
trip. Corrupt state latches. This synchronous software deadline checks
elapsed time before dispatch. A process hang still requires an independent
watchdog. The monitor demonstrates a continuous simulation loop. It does
not persist the complete multi-zone clock, plant or a GRU between processes.

### Qualification and security

The loopback HTTP service exposes GET health, readiness and status. There
is no control endpoint, shared secret or public listener. Docker drops
capabilities and exports only the dashboard on host loopback. User code
can still alter the host and local filesystem. Hashes identify revisions
and detect corruption. They are not signatures or protection from a privileged attacker.

External deployment would require authenticated roles, isolated networks,
allowlisted telemetry, authenticated command identities, independent watchdog
and interlocks, and site-managed credentials with audit and rotation. See
[NIST SP 800-82 Rev. 3](https://csrc.nist.gov/pubs/sp/800/82/r3/final).
An engineer must verify the device's units, temperature limits, authority,
restart behavior and emergency handover using the manufacturer's
specifications. See [DOE HVAC commissioning](https://www.energy.gov/cmei/buildings/hvac-commissioning).
