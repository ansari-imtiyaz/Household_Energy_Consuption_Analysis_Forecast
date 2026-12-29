"""Rename the raw files and columns, clean the readings, build hourly and daily tables.

Usage: python src/01_prepare_data.py <folder with example_substation_*.csv>
The original files are only read, never changed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import CLEAN, COLUMNS, COUNTERS, FILES, RENAMED, TZ, WEATHER

FROZEN_HOURS = 2      # both temperatures unchanged this long = logger is repeating old values
MAX_HOLD_MIN = 15     # a reading stays valid at most this long
MIN_VALID_MIN = 45    # valid minutes needed for a measured hour
SHORT_GAP_H = 3       # gaps up to this length are interpolated


def load_and_rename(src: Path, old: str, new: str) -> pd.DataFrame:
    df = pd.read_csv(src / old, encoding="utf-8-sig")
    df = df.rename(columns={df.columns[0]: "timestamp", **COLUMNS})
    df["_utc"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("_utc", kind="stable")
    first = [c for c in COLUMNS.values() if c in df]
    df[["timestamp", *first]].to_csv(RENAMED / new, index=False)
    return df.set_index("_utc")[first].rename_axis("timestamp_utc")


def frozen_periods(s: pd.Series) -> list:
    """Runs in which a temperature repeats exactly the same value for FROZEN_HOURS or more."""
    s = s.dropna()
    run = (s != s.shift()).cumsum()
    t = s.index.to_series().groupby(run).agg(["min", "max"])
    return [(a, b) for a, b in t.itertuples(index=False) if b - a >= pd.Timedelta(hours=FROZEN_HOURS)]


def clean(df: pd.DataFrame, sid: int):
    df = df.copy()
    n = {}

    # 1. meter dropouts: temperatures collapse to 0 or the error code -0.02 (and drag all channels along)
    grid = df["supply_temp_c"].ffill(limit=200)
    drop = (grid < 40) | (df[COUNTERS[0]] <= 0)
    drop |= drop.shift(1, fill_value=False) | drop.shift(-1, fill_value=False)
    n["dropout"] = int(drop.sum())
    df.loc[drop] = np.nan

    # 2. frozen logger: supply AND return temperature stuck at the same time
    ret = frozen_periods(df["return_temp_c"])
    frozen = pd.Series(False, index=df.index)
    for a, b in frozen_periods(df["supply_temp_c"]):
        for c, d in ret:
            lo, hi = max(a, c), min(b, d)
            if hi - lo >= pd.Timedelta(hours=FROZEN_HOURS):
                frozen |= (df.index > lo) & (df.index <= hi)
    n["frozen"] = int(frozen.sum())
    df.loc[frozen] = np.nan

    # 3. impossible values
    limit = 1.4 * df["heat_power_kw"].quantile(0.999)
    spike = (df["heat_power_kw"] < 0) | (df["heat_power_kw"] > limit)
    if "flow_rate_m3h" in df:
        bad = (df["flow_rate_m3h"] < 0) | (df["flow_rate_m3h"] > 5)
        n["spike"] = int(spike.sum() + bad.sum())
        df.loc[bad, "flow_rate_m3h"] = np.nan
    else:
        n["spike"] = int(spike.sum())
    df.loc[spike, "heat_power_kw"] = np.nan

    # 4. counters may only go up
    for c in COUNTERS:
        s = df[c].dropna()
        s = s[(s >= s.iloc[0]) & (s <= s.iloc[-1])]
        s = s[s >= s.cummax()]
        n["counter"] = n.get("counter", 0) + int(df[c].notna().sum() - len(s))
        df[c] = s.reindex(df.index)
    return df, dict(substation_id=sid, readings=len(df), **{f"{k}_removed": v for k, v in n.items()})


def to_hourly(df: pd.DataFrame, temp: pd.Series, sid: int) -> pd.DataFrame:
    signals = [c for c in df if c not in COUNTERS]
    # Values are logged on change, so hold the last one on a 1-minute grid: a time-weighted mean.
    grid = pd.date_range(df.index[0].ceil("h"), df.index[-1].floor("min"), freq="1min")
    minute = pd.DataFrame(index=grid)
    for c in signals:
        s = df[c].dropna()
        minute[c] = s.reindex(grid, method="ffill", tolerance=pd.Timedelta(minutes=MAX_HOLD_MIN))
    h = minute.resample("h").mean().where(minute.resample("h").count() >= MIN_VALID_MIN)

    edges = h.index.union([h.index[-1] + pd.Timedelta(hours=1)])
    reads = {}
    for c in COUNTERS:
        s = df[c].dropna()
        s = s[~s.index.duplicated(keep="last")]
        reads[c] = s.reindex(edges, method="ffill")
        h[c] = reads[c].reindex(h.index)

    h["outdoor_temp_hamburg_c"] = temp.reindex(h.index)
    h["data_status"] = np.where(h["heat_power_kw"].notna(), "measured", "missing")

    # short gaps: straight line; long gaps: estimate with the shape of the load, scaled to the meter total
    gap = h["heat_power_kw"].isna()
    run = (gap != gap.shift()).cumsum()
    local = h.index.tz_convert(TZ)
    X = design(h["outdoor_temp_hamburg_c"], local)
    ok = ~gap
    beta = np.linalg.lstsq(X[ok], h.loc[ok, "heat_power_kw"], rcond=None)[0]
    shape = pd.Series(np.clip(X @ beta, 1, None), index=h.index)
    line = h["heat_power_kw"].interpolate("time")
    energy = df[COUNTERS[0]].dropna()
    for _, idx in h[gap].groupby(run[gap]).groups.items():
        if len(idx) <= SHORT_GAP_H:
            h.loc[idx, "heat_power_kw"] = line[idx]
            h.loc[idx, "data_status"] = "interpolated"
        else:
            # Match the first valid meter read after the gap: total minus the measured part in between.
            a, b = idx[0], idx[-1] + pd.Timedelta(hours=1)
            before, after = energy[energy.index <= a], energy[energy.index >= b]
            scale = 1.0
            if len(before) and len(after):
                t0, t1 = before.index[-1], after.index[0]
                total = after.iloc[0] - before.iloc[-1]
                span = (t1 - t0).total_seconds() / 3600
                extra = max(span - len(idx), 0) * shape[idx].mean()
                if extra < 0.5 * total:
                    scale = (total - extra) / shape[idx].sum()
            h.loc[idx, "heat_power_kw"] = shape[idx] * scale
            h.loc[idx, "data_status"] = "estimated"

    h["heat_energy_kwh"] = h["heat_power_kw"]          # mean kW over one hour = kWh
    h["temp_spread_c"] = h["supply_temp_c"] - h["return_temp_c"]
    h.insert(0, "substation_id", sid)
    h.insert(1, "timestamp_local", local.strftime("%Y-%m-%d %H:%M:%S"))
    return h.rename_axis("timestamp_utc")


def design(temp, local):
    """Heating degrees and hour of day, for filling long gaps only."""
    hdd = np.clip(16 - temp.to_numpy(), 0, None)
    hours = np.eye(24)[local.hour]
    return np.column_stack([hours, hdd])


def load_weather() -> pd.Series:
    w = pd.read_csv(WEATHER / "hamburg_airport_temperature_hourly.csv", index_col=0)
    w.index = pd.to_datetime(w.index, utc=True)
    return w["outdoor_temp_c"]


def main(src: Path):
    temp = load_weather()
    hourly, quality = [], []
    for sid, (old, new) in enumerate(FILES.items(), 1):
        raw = load_and_rename(src, old, new)
        c, q = clean(raw, sid)
        h = to_hourly(c, temp, sid)
        e = c[COUNTERS[0]].dropna()
        q["meter_total_kwh"] = e.iloc[-1] - e.iloc[0]
        q["hourly_total_kwh"] = h["heat_energy_kwh"].sum()
        for st in ("measured", "interpolated", "estimated"):
            q[f"hours_{st}"] = int((h["data_status"] == st).sum())
        quality.append(q)
        hourly.append(h)
    h = pd.concat(hourly)
    order = ["substation_id", "timestamp_local", "heat_energy_kwh", "heat_power_kw", "flow_rate_m3h", "supply_temp_c",
             "return_temp_c", "temp_spread_c", "outdoor_temp_hamburg_c", "outdoor_temp_c",
             "heating_return_temp_primary_c", "heating_supply_temp_secondary_c", "control_valve_pct",
             *COUNTERS, "data_status"]
    h = h[order].round(3)
    out = h.reset_index()
    out["timestamp_utc"] = out["timestamp_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_csv(CLEAN / "substation_heat_hourly.csv", index=False)

    out["date"] = out["timestamp_local"].str[:10]
    d = out.groupby(["substation_id", "date"]).agg(
        heat_energy_kwh=("heat_energy_kwh", "sum"), peak_power_kw=("heat_power_kw", "max"),
        mean_outdoor_temp_c=("outdoor_temp_hamburg_c", "mean"), mean_supply_temp_c=("supply_temp_c", "mean"),
        mean_return_temp_c=("return_temp_c", "mean"), hours=("heat_energy_kwh", "size"),
        measured_hours=("data_status", lambda s: int((s == "measured").sum()))).round(2).reset_index()
    d[d.hours >= 23].to_csv(CLEAN / "substation_heat_daily.csv", index=False)
    pd.DataFrame(quality).round(1).to_csv(CLEAN / "data_quality_summary.csv", index=False)
    print(pd.DataFrame(quality).T.to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
