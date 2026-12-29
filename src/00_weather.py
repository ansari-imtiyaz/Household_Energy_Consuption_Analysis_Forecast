"""Hourly air temperature, Hamburg airport (NOAA Integrated Surface Database, station 10147)."""
import pandas as pd

from config import WEATHER

URL = "https://noaa-global-hourly-pds.s3.amazonaws.com/{}/10147099999.csv"

w = pd.concat([pd.read_csv(URL.format(y), usecols=["DATE", "TMP"]) for y in (2022, 2023)])
w["outdoor_temp_c"] = w.TMP.str[:5].astype(float) / 10
w = w[(w.outdoor_temp_c < 90) & w.TMP.str[6].isin(list("01459"))]
w.index = pd.to_datetime(w.DATE, utc=True)
t = w.outdoor_temp_c.resample("h").mean().interpolate(limit=12).round(2)
t = t["2022-08-20":"2023-11-25"].rename_axis("timestamp_utc")
t.to_csv(WEATHER / "hamburg_airport_temperature_hourly.csv")
print(len(t), "hours,", int(t.isna().sum()), "missing")
