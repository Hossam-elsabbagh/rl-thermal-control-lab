# Thermal model, calibration and experimental limits

For each zone, air and wall have capacities in J/K. The air balance is
`Ca × dTa/dt = Gaw(Tw−Ta) + (Ginf+Gvent)(To−Ta) + Σ Gij(Tj−Ta) + Qinternal + Qpeople + Qhvac`.
The wall balance is `Cw × dTw/dt = Gaw(Ta−Tw) + Gwo(To−Tw) + Aeff × irradiance`.
Conductances are in W/K, area in m² and heat flow in W. Symmetric
inter-zone conductance conserves exchanged heat. Explicit Euler uses
enough substeps that at most half of the largest node time constant passes
per substep. Command state and weather forcing are averaged approximately
by holding the sampled actuator output over each five-minute integration.
The thermal envelope and device derating curves are assumed, not calibrated.
Pressure, latent heat, duct losses, humidity and indoor air quality remain
outside this numerical plant. A synthetic repeating season is not measured weather.

For identification, provide CSV or Parquet columns `timestamp`, `indoor_c`,
`outdoor_c`, `thermal_w` and `internal_w`. Timestamps include an explicit
offset. Align measurements by interval externally and supply delivered
thermal power rather than electrical consumption. Unusable transitions and
gaps are counted or excluded from identification within each partition.
The first 60% estimates coefficients, the next 20% reports validation error
and the final 20% independently reports one-step error. Contiguous-block
bootstrap gives approximate uncertainty on positive one-zone estimates.
The model cannot infer both parameters without sufficiently independent
forcing. It also does not identify multi-zone or humidity parameters.

```text
python -m thermal_v5.calibration data.csv --provenance supplied-measurements
```

Use nameplate limits and a separate capacity envelope when judging failures
and safety. V4 includes an optimistic capacity certificate. V5 does not
infer physical infeasibility from failed runs and keeps every injected
scenario in the operational aggregate. A future capacity solver must
account for actuator, zone coupling and prediction uncertainty.

Comfort is reported separately from cost. Degree-hours integrate absolute
excursion outside 20–24 °C. Longest violation and recovery use five-minute
samples. Time inside requires both zones to comply. Fixed, time-varying
energy rates, a peak-demand charge and per-transition wear cost are
supported in simulated units. The default price cycle is a toy tariff.
The charge is per experiment peak and is not an actual monthly demand tariff.
See [ASHRAE 55 and 62.1 scope](https://www.ashrae.org/technical-resources/standards-and-guidelines/titles-purposes-and-scopes)
for site-specific comfort and ventilation qualification.
