"""Shared paths, names and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RENAMED = ROOT / "data" / "renamed_raw"
CLEAN = ROOT / "data" / "clean"
WEATHER = ROOT / "data" / "weather"
TZ = "Europe/Berlin"

# original file -> new file
FILES = {
    "example_substation_1.csv": "substation_1_heat_meter_2022-08_to_2023-08.csv",
    "example_substation_2.csv": "substation_2_heat_meter_2022-08_to_2023-08.csv",
    "example_substation_3.csv": "substation_3_heat_meter_2023-09_to_2023-11.csv",
}

# German data point -> new column (unit in the name)
COLUMNS = {
    "Waermemengenzaehler-Heizleistung-Ist": "heat_power_kw",
    "Waermemengenzaehler-Arbeit": "heat_energy_total_kwh",
    "Waermemengenzaehler-Volumen": "water_volume_total_m3",
    "Waermemengenzaehler-Volumenstrom-Ist": "flow_rate_m3h",
    "Waermemengenzaehler-Temperatur-Ist-Vorlauf": "supply_temp_c",
    "Waermemengenzaehler-Temperatur-Ist-Ruecklauf": "return_temp_c",
    "Allgemein-Temperatur-Ist-Aussen": "outdoor_temp_c",
    "Heizwasser-Temperatur-Ist-Ruecklauf_Primaer": "heating_return_temp_primary_c",
    "Heizwasser-Temperatur-Ist-Vorlauf_Sekundaer": "heating_supply_temp_secondary_c",
    "Regelventil-Stellung-Ist": "control_valve_pct",
}
COUNTERS = ["heat_energy_total_kwh", "water_volume_total_m3"]
