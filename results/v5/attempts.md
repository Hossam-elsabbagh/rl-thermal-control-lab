# V5 experiment attempts

The first standard attempt stopped during training-rollout aggregation
because a NumPy boolean was passed to the Python statistics module. It
produced no measurements. The aggregate converts each comfort result to
a Python boolean before reduction.

The next run used a preliminary sensor health heuristic on seeds 51000
onward. Its files are retained in `standard_verified/`. That run showed
many fallback cycles, including normal thermal transients. The heuristic
was adjusted to require alternating noise for the noise flag and to use
reference observations for diagnosing an apparently frozen signal. Freeze
detection remains conservative when no independent reference is available.

The release used a fresh evaluation seed range starting at 61000 and
sealed the candidate settings and source before evaluation. The first
forecast replay attempt also failed its difference assertion. The helper
was getting the same cached V4 bank twice. The corrected replay constructs
an independent bank for the fresh-cache control.

The first container start used an image built before the cooperative
shutdown entry point was added. Its monitor failed to import that entry
point. The image was rebuilt from the current Dockerfile before retrying.
The retry initially returned a Docker Desktop API error during Compose
startup. The running rebuilt monitor later returned HTTP 200 for
readiness, and a separate dashboard request returned `ok`.
