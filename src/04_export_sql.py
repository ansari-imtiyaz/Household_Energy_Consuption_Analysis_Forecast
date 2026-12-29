"""Write sql/substation_heat.sql: tables, data and analysis views (PostgreSQL and SQLite)."""
import pandas as pd

from config import CLEAN, ROOT

h = pd.read_csv(CLEAN / "substation_heat_hourly.csv").drop(columns="heat_power_kw")
sub = pd.DataFrame(dict(substation_id=[1, 2, 3], substation_name=["Substation 1", "Substation 2", "Substation 3"]))
sub["first_hour"] = h.groupby("substation_id").timestamp_utc.min().values
sub["last_hour"] = h.groupby("substation_id").timestamp_utc.max().values
sub["meter_total_kwh"] = pd.read_csv(CLEAN / "data_quality_summary.csv").meter_total_kwh
TABLES = {
    "substations": (sub, "PRIMARY KEY (substation_id)"),
    "heat_hourly": (h, "PRIMARY KEY (substation_id, timestamp_utc)"),
    "backtest_day_ahead": (pd.read_csv(CLEAN / "backtest_day_ahead.csv"), "PRIMARY KEY (substation_id, timestamp_utc)"),
    "heat_forecast": (pd.read_csv(CLEAN / "forecast_next_7_days.csv"), "PRIMARY KEY (substation_id, timestamp_utc)"),
    "model_scores": (pd.read_csv(CLEAN / "model_scores.csv"), "PRIMARY KEY (horizon_group, substation_id, test_period, model)"),
}


def sql_type(name, s):
    if name.startswith("timestamp") or name.endswith("_hour"):
        return "TIMESTAMP NOT NULL" if name != "timestamp_local" else "VARCHAR(19) NOT NULL"
    if name == "substation_id" and pd.api.types.is_integer_dtype(s):
        return "INTEGER NOT NULL"
    if pd.api.types.is_integer_dtype(s):
        return "INTEGER"
    if pd.api.types.is_float_dtype(s):
        return "DECIMAL(14,3)"
    return "VARCHAR(60) NOT NULL"


def lit(v):
    if pd.isna(v):
        return "NULL"
    return "'" + v.replace("'", "''") + "'" if isinstance(v, str) else repr(v.item() if hasattr(v, "item") else v)


VIEWS = """
-- ---------------------------------------------------------------- views

CREATE VIEW v_daily_heat AS
SELECT substation_id, SUBSTR(timestamp_local, 1, 10) AS local_date,
       SUM(heat_energy_kwh) AS heat_kwh, MAX(heat_energy_kwh) AS peak_kw,
       AVG(outdoor_temp_hamburg_c) AS outdoor_temp_c,
       SUM(CASE WHEN data_status = 'measured' THEN 1 ELSE 0 END) AS measured_hours
FROM heat_hourly GROUP BY substation_id, SUBSTR(timestamp_local, 1, 10);

CREATE VIEW v_monthly_heat AS
SELECT substation_id, SUBSTR(timestamp_local, 1, 7) AS local_month,
       SUM(heat_energy_kwh) AS heat_kwh, MAX(heat_energy_kwh) AS peak_kw,
       AVG(outdoor_temp_hamburg_c) AS outdoor_temp_c,
       100.0 * SUM(CASE WHEN data_status = 'measured' THEN 1 ELSE 0 END) / COUNT(*) AS measured_pct
FROM heat_hourly GROUP BY substation_id, SUBSTR(timestamp_local, 1, 7);

CREATE VIEW v_hour_of_day_profile AS
SELECT substation_id, SUBSTR(timestamp_local, 12, 2) AS local_hour, AVG(heat_energy_kwh) AS mean_kw
FROM heat_hourly WHERE data_status = 'measured'
GROUP BY substation_id, SUBSTR(timestamp_local, 12, 2);

CREATE VIEW v_model_ranking AS
SELECT horizon_group, model_name, mae_kw, wape_pct, r2,
       RANK() OVER (PARTITION BY horizon_group ORDER BY mae_kw) AS model_rank
FROM model_scores WHERE substation_id = 'all' AND test_period = 'all';

-- ---------------------------------------------------------------- example queries

-- Heat use per month
-- SELECT * FROM v_monthly_heat ORDER BY substation_id, local_month;

-- Ten days with the highest demand
-- SELECT * FROM v_daily_heat ORDER BY heat_kwh DESC LIMIT 10;

-- Which model forecasts best?
-- SELECT * FROM v_model_ranking ORDER BY horizon_group, model_rank;

-- Forecast heat for the next 7 days
-- SELECT substation_id, SUBSTR(timestamp_local, 1, 10) AS day, SUM(forecast_kw) AS forecast_kwh
-- FROM heat_forecast GROUP BY substation_id, SUBSTR(timestamp_local, 1, 10) ORDER BY 1, 2;
"""

with open(ROOT / "sql" / "substation_heat.sql", "w") as f:
    f.write("-- Substation heat consumption: cleaned hourly data, model scores and forecasts.\n"
            "-- Runs on PostgreSQL and SQLite. Load it into an empty database, for example:\n"
            "--   sqlite3 substation_heat.db < substation_heat.sql\n--   psql -d substation_heat -f substation_heat.sql\n"
            "-- Energy is in kWh, power in kW (the mean over one hour, so both have the same number).\n"
            "-- timestamp_local is text (Europe/Berlin); one hour repeats when summer time ends.\n\n")
    for name, (df, key) in TABLES.items():
        cols = ",\n".join(f"    {c} {sql_type(c, df[c])}" for c in df)
        f.write(f"CREATE TABLE {name} (\n{cols},\n    {key}\n);\n\n")
    f.write("BEGIN;\n")
    for name, (df, _) in TABLES.items():
        rows = [f"({', '.join(map(lit, r))})" for r in df.itertuples(index=False)]
        for i in range(0, len(rows), 500):
            f.write(f"INSERT INTO {name} ({', '.join(df)}) VALUES\n" + ",\n".join(rows[i:i + 500]) + ";\n")
    f.write("COMMIT;\n" + VIEWS)
print("written", {k: len(v[0]) for k, v in TABLES.items()})
