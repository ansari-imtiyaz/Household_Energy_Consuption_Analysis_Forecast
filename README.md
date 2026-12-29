<div align="center">

# Household Energy Consumption Analysis and Forecasting

**Cleans raw heat meter logs from three district heating substations and forecasts their heat demand up to 7 days ahead, for energy analysts and building operators.**

Python · Streamlit · Power BI · SQL · ARIMAX · LightGBM · LSTM

[Key results](#key-results) · [How it works](#how-it-works) · [Run it yourself](#run-it-yourself) · [Limitations](#limitations-and-next-steps)

![Dashboard demo](docs/dashboard_demo.gif)

</div>

> **About the data:** the meters record **heat** (space heating and hot water) per substation. It is not electricity, and not single households.
>
> **Live demo:** not published yet. See [Run it yourself](#run-it-yourself).

## Key results

- **Next-day forecasts are off by 5.5 kW per hour on average (13.5%).** That is 21% better than assuming tomorrow repeats today. Daily totals are off by 4.6%.
- **Outdoor temperature explains 86 to 91% of the daily variation in heat use.** Each degree colder adds about 70 to 90 kWh per day per substation.
- **The simpler model beat deep learning.** ARIMAX had the lowest next-day error overall, ahead of LightGBM and an LSTM.
- **6.2% of the raw readings were unusable.** 197,688 of 3,187,191 were removed, mostly because the log kept repeating old values.

### Forecast accuracy

| Average error per hour (kW)       | Next day | 2 to 7 days ahead |
|:----------------------------------|---------:|------------------:|
| ARIMAX                            | **5.61** |              6.65 |
| LightGBM                          |     5.88 |          **6.44** |
| LSTM (deep learning)              |     6.28 |              7.01 |
| 7-day average for the same hour   |     6.35 |              7.54 |
| LightGBM without weather forecast |     6.61 |              8.89 |
| Same hour yesterday               |     6.96 |              8.26 |

Each month was forecast by models trained only on earlier months. All were scored on the same 11,558 next-day hours between December 2022 and November 2023. The 5.5 kW result uses the best model for each substation: ARIMAX for 1 and 2, LightGBM for 3.

### Substation comparison

|                          |         Substation 1 |         Substation 2 |      Substation 3 |
|:-------------------------|---------------------:|---------------------:|------------------:|
| Period                   | Aug 2022 to Aug 2023 | Aug 2022 to Aug 2023 |   Sep to Nov 2023 |
| Heat used (meter)        |          329,540 kWh |          353,130 kWh |        42,040 kWh |
| Highest hour             |               108 kW |                93 kW |             69 kW |
| Load without heating     |          326 kWh/day |          423 kWh/day |       330 kWh/day |
| Extra heat per °C colder |           81 kWh/day |           71 kWh/day |        92 kWh/day |
| Heating starts below     |              17.5 °C |                18 °C |           15.5 °C |
| Return temperature       |                45 °C |                50 °C |             56 °C |
| **7-day forecast**       |        **2,367 kWh** |        **3,018 kWh** |     **8,595 kWh** |
| Forecast period          | 28 Aug to 3 Sep 2023 | 28 Aug to 3 Sep 2023 | 13 to 19 Nov 2023 |

- **Demand is lowest at night** and rises between 5 and 9 in the morning. Weekdays and weekends differ little.
- **Substation 3 returns the warmest water (56 °C).** That usually means heat is used less efficiently, so its control valve and heat exchanger are worth a check. Its data covers autumn only, so compare it with care.

## Why I built this

Heat suppliers need to know tomorrow's demand to plan production, but raw meter logs contain gaps, error codes and frozen values. Forecasts built on such data can be wrong without anyone noticing. This project turns the raw logs into data that can be trusted, then tests which forecasting model works best on it.

## How it works

```mermaid
flowchart LR
    A[Raw meter logs: 3.19 million readings] --> B[Clean the readings]
    B --> C[Hourly table: 19,031 hours]
    W[Hamburg airport temperature] --> C
    C --> D[Test 3 models month by month]
    D --> E[7-day forecast]
    C --> F[Streamlit, Power BI, SQL]
    E --> F
```

1. **Clean:** remove bad readings, then average what is left per hour. 85% of the hours are measured. Almost all the rest are estimated from the weather and scaled to the meter total.
2. **Check:** the hourly totals match each substation's own energy counter within 0.2%.
3. **Forecast:** ARIMAX, LightGBM and an LSTM learn from past demand, temperature and the calendar. Estimated hours are never used for training or scoring.
4. **Show:** the results feed a Streamlit dashboard, a Power BI project and an SQL file.

<details>
<summary><b>Cleaning rules</b></summary>

<br>

| Step                 | Rule                                                                                           | Readings removed |
|:---------------------|:-----------------------------------------------------------------------------------------------|-----------------:|
| 1. Meter dropouts    | Remove values that fall to 0 or an error code                                                  |           30,479 |
| 2. Frozen log        | Remove rows while supply and return temperature both stay exactly the same for 2 hours or more |          167,110 |
| 3. Impossible values | Remove negative values and values far above the normal peak                                    |                6 |
| 4. Counter errors    | Remove meter totals that go backwards, because a counter can only go up                        |               93 |

- **Hourly averages:** values are logged when they change, so the averages are weighted by time.
- **Gaps up to 3 hours** are interpolated.
- **Longer gaps** are estimated from temperature and hour, scaled to the meter total, and marked `estimated` in `data_status`.
- **Longest bad stretches:** the log repeated old values from 24 October to 4 November 2022 and from 24 March to 25 April 2023. Substation 1 also dropped out for most of 13 July to 1 August 2023.

</details>

<details>
<summary><b>File and column names</b></summary>

<br>

| Original file            | New file                                         |
|:-------------------------|:-------------------------------------------------|
| example_substation_1.csv | `substation_1_heat_meter_2022-08_to_2023-08.csv` |
| example_substation_2.csv | `substation_2_heat_meter_2022-08_to_2023-08.csv` |
| example_substation_3.csv | `substation_3_heat_meter_2023-09_to_2023-11.csv` |

| Original column (German)                     | New column                        |
|:---------------------------------------------|:----------------------------------|
| (no name)                                    | `timestamp`                       |
| Waermemengenzaehler-Heizleistung-Ist         | `heat_power_kw`                   |
| Waermemengenzaehler-Arbeit                   | `heat_energy_total_kwh`           |
| Waermemengenzaehler-Volumen                  | `water_volume_total_m3`           |
| Waermemengenzaehler-Volumenstrom-Ist         | `flow_rate_m3h`                   |
| Waermemengenzaehler-Temperatur-Ist-Vorlauf   | `supply_temp_c`                   |
| Waermemengenzaehler-Temperatur-Ist-Ruecklauf | `return_temp_c`                   |
| Allgemein-Temperatur-Ist-Aussen              | `outdoor_temp_c`                  |
| Heizwasser-Temperatur-Ist-Ruecklauf_Primaer  | `heating_return_temp_primary_c`   |
| Heizwasser-Temperatur-Ist-Vorlauf_Sekundaer  | `heating_supply_temp_secondary_c` |
| Regelventil-Stellung-Ist                     | `control_valve_pct`               |

The source does not state units. They were checked by comparing power summed over time with the energy counter in kWh.

</details>

## Run it yourself

You need Python 3.11 or newer (tested on 3.13).

### Streamlit dashboard

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

### Power BI (Windows, Power BI Desktop)

1. Open `powerbi/Substation Heat.pbip`. If it does not open, turn on "Power BI Project (.pbip) save option" under Options > Preview features.
2. Go to Transform data > Edit parameters and set `DataFolder` to the full path of the `powerbi\data` folder on your computer.
3. Click Refresh. To get a single file, use Save as > `.pbix`.

### SQL

The file creates the tables, loads the data and adds four views. It was tested on PostgreSQL 16 and SQLite.

```bash
psql -d <empty_database> -f sql/substation_heat.sql
```

<details>
<summary><b>Rebuild everything from the raw files (optional)</b></summary>

<br>

```bash
pip install -r requirements-training.txt
python src/00_weather.py
python src/01_prepare_data.py "path/to/folder/with/example_substation_files"
python src/02_analysis.py
python src/03_train_models.py
python src/04_export_sql.py
python src/05_export_powerbi.py
```

</details>

## Project structure

```text
├── app.py               Streamlit dashboard
├── src/                 Scripts, numbered in the order they run
├── data/
│   ├── renamed_raw/     Raw logs with clear file and column names
│   ├── clean/           Hourly and daily data, forecasts, model scores
│   └── weather/         Hourly outdoor temperature
├── models/              Trained LightGBM and LSTM (ARIMAX refits in seconds)
├── sql/                 Tables, data and views in one .sql file
├── powerbi/             Power BI project
└── docs/                Dashboard GIF and reference notes
```

## What I learned

- **Check the data before the model.** For about a month in spring 2023 the log repeated old values while the meter kept counting. Taken at face value, Substation 2 used 11.7 MWh in April 2023. The estimate based on its meter is 32.9 MWh.
- **A bigger model is not always better.** With only one year of data, the LSTM was barely better than a 7-day average for the next day.
- **The best model depends on the history available.** Substation 3 has only nine weeks of data. LightGBM learns from all three substations at once and beat ARIMAX there (4.07 against 5.26 kW).
- **Weather matters more the further ahead you look.** Without temperature for the forecast period, LightGBM's error rises by 12% for the next day and by 38% for days 2 to 7.

## Limitations and next steps

- **Weather was known in the tests.** They used measured temperature, so errors will be somewhat larger with a real weather forecast. Next step: connect one.
- **The data is short.** Two substations have one year and the third has nine weeks, so the project cannot show changes from year to year or forecast beyond 7 days.
- **The scores are slightly optimistic.** The model for each substation was chosen on the same months that are reported.
- **The 80% range is a little too narrow.** It contained 78% of the tested hours.
- **The location is assumed.** Hamburg weather is used for all three. Substation 3's own sensor follows it closely (correlation 0.97), but Substations 1 and 2 have no sensor to check.
- **Power BI needs a check.** The project files pass Microsoft's format checks but have not been opened in Power BI Desktop.

## Credits

- **Meter logs:** Three example substations.
- **Weather:** NOAA Integrated Surface Database, Hamburg airport (station 10147).
- **Libraries:** pandas, NumPy, statsmodels, LightGBM, PyTorch, Plotly, Streamlit, holidays.
- **Help:** built with Claude, an AI assistant by Anthropic.