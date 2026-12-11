import json
from functools import lru_cache
from html import escape
from pathlib import Path

import pandas as pd
from streamlit.components.v1 import html

ASSETS = Path(__file__).parent
COLORS = {"Thermostat": "#a54d20", "PID": "#147859", "PPO": "#185cce",
          "Target": "#506ca1", "Minimum": "#73829a", "Maximum": "#50627a",
          "Goal minimum": "#007a71", "Goal maximum": "#007a71", "Ambient": "#236bb4", "Internal load": "#6745bc", "full_reward": "#185cce",
          "no_energy": "#9f426e", "no_variation": "#76601d"}
PALETTE = ("#185cce", "#147859", "#a54d20", "#6745bc", "#9f426e")


@lru_cache(maxsize=1)
def assets():
    return tuple((ASSETS / name).read_text(encoding="utf-8") for name in ("chart.css", "chart.js"))


def chart(wide, title, units, *, clock=True, zero=False, kind="line", stepped=False, clock_end=24):
    if wide.empty or not wide.notna().any().any():
        return
    index = [str(x) if kind == "bar" else float(x) for x in wide.index]
    series = []
    for offset, (name, values) in enumerate(wide.items()):
        series.append({"name": str(name), "color": COLORS.get(name, PALETTE[offset % len(PALETTE)]),
                       "dash": name in ("Target", "Minimum", "Maximum", "Goal minimum", "Goal maximum"), "band": name == "Minimum",
                       "y": [float(value) if pd.notna(value) else None for value in values]})
    values = [value for line in series for value in line["y"] if value is not None]
    low, high = min(values), max(values)
    if zero or kind == "bar":
        low, high = min(low, 0.), max(high, 0.)
    pad = max((high - low) * .065, .01)
    xmin, xmax = (0., float(clock_end)) if clock else (0., float(len(index))) if kind == "bar" else (min(index), max(index))
    spec = {"kind": kind, "clock": clock, "units": units, "x": index, "series": series, "stepped": stepped,
            "xMin": xmin, "xMax": xmax if xmax > xmin else xmin + 1.,
            "yMin": 0. if (zero or kind == "bar") and low == 0 else low - pad, "yMax": high + pad}
    data = json.dumps(spec, allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    css, js = assets()
    instructions = "Pinch over the plot to zoom · Drag to pan · Arrow keys inspect · + / − zoom · 0 resets"
    fit_button = ('<button type="button" data-fit="true" title="Fit the vertical axis to visible data">Fit data</button>'
                  if any(line["dash"] for line in series) else "")
    document = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{escape(title)}</title><style>{css}</style>
</head><body><div class="chart-shell">
<header class="chart-toolbar">
 <strong id="chart-title">{escape(title)}</strong>
 <div class="chart-actions" role="group" aria-label="Chart view">
  <button type="button" data-zoom="out" aria-label="Zoom out" title="Zoom out">−</button>
  <button type="button" data-zoom="in" aria-label="Zoom in" title="Zoom in">+</button>
  {fit_button}
  <button type="button" data-zoom="reset" aria-label="Reset zoom" title="Reset zoom">Reset</button>
  <button type="button" class="chart-expand" aria-label="Expand chart" aria-pressed="false">⛶ <span>Expand</span></button>
 </div>
</header>
<div class="chart-stage" tabindex="0" role="slider" aria-label="{escape(title)}"
 aria-valuemin="0" aria-valuemax="{len(index) - 1}" aria-valuenow="0" aria-describedby="chart-hint">
 <canvas aria-hidden="true"></canvas><canvas aria-hidden="true"></canvas><canvas aria-hidden="true"></canvas>
 <div class="chart-reader" data-visible="false" aria-hidden="true"></div>
</div>
<div class="chart-controls" role="group" aria-label="Chart series"></div>
<small id="chart-hint" class="chart-hint">{instructions}</small>
<output class="chart-status" role="status"></output>
</div><script type="application/json" id="chart-data">{data}</script><script>{js}</script></body></html>"""
    html(document, height=530)
