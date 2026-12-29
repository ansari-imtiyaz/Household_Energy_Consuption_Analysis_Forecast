"""Compute the findings shown in the README and dashboard. Writes data/clean/findings.json."""
import json

import numpy as np
import pandas as pd

from config import CLEAN

h = pd.read_csv(CLEAN / "substation_heat_hourly.csv", parse_dates=["timestamp_local"])
d = pd.read_csv(CLEAN / "substation_heat_daily.csv", parse_dates=["date"])
q = pd.read_csv(CLEAN / "data_quality_summary.csv").set_index("substation_id")
m = h[h.data_status == "measured"].copy()
m["hour"], m["weekend"] = m.timestamp_local.dt.hour, m.timestamp_local.dt.dayofweek >= 5
out = {}
for sid, g in m.groupby("substation_id"):
    dd = d[(d.substation_id == sid) & (d.measured_hours >= 22)]
    # daily load = base load + slope * degrees below the heating limit; limit chosen by best fit
    best = None
    for lim in np.arange(10, 20.5, 0.5):
        X = np.column_stack([np.ones(len(dd)), np.clip(lim - dd.mean_outdoor_temp_c, 0, None)])
        b, *_ = np.linalg.lstsq(X, dd.heat_energy_kwh, rcond=None)
        sse = ((X @ b - dd.heat_energy_kwh) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, lim, b)
    sse, lim, b = best
    prof = g.groupby("hour").heat_power_kw.mean()
    we = g.groupby("weekend").heat_power_kw.mean()
    # flow-weighted temperatures: what the network really gets back
    vol = g.flow_rate_m3h if g.flow_rate_m3h.notna().any() else g.heat_power_kw
    w = vol.where(g.temp_spread_c.notna()).fillna(0)
    top = g.loc[g.heat_power_kw.idxmax()]
    out[int(sid)] = dict(
        meter_total_kwh=float(q.meter_total_kwh[sid]), days=int((d.substation_id == sid).sum()),
        base_load_kwh_per_day=round(b[0]), heating_limit_c=float(lim), kwh_per_day_per_degree=round(b[1]),
        r2_temperature=round(1 - sse / ((dd.heat_energy_kwh - dd.heat_energy_kwh.mean()) ** 2).sum(), 3),
        peak_hour_kw=float(top.heat_power_kw), peak_at=str(top.timestamp_local),
        busiest_hour=int(prof.idxmax()), busiest_kw=round(prof.max(), 1), quietest_hour=int(prof.idxmin()), quietest_kw=round(prof.min(), 1),
        weekday_kw=round(we[False], 1), weekend_kw=round(we[True], 1),
        supply_temp_c=round(np.average(g.supply_temp_c.fillna(0), weights=w), 1),
        return_temp_c=round(np.average(g.return_temp_c.fillna(0), weights=w), 1),
        measured_share=round(len(g) / (h.substation_id == sid).sum(), 3))
json.dump(out, open(CLEAN / "findings.json", "w"), indent=1)
print(pd.DataFrame(out).to_string())
