"""Write the Power BI project (powerbi/) and the CSV files it reads (powerbi/data/)."""
import json
import shutil
import uuid

import pandas as pd

from config import CLEAN, ROOT

OUT, NAME = ROOT / "powerbi", "Substation Heat"
DATA, MODEL, REPORT = OUT / "data", OUT / f"{NAME}.SemanticModel", OUT / f"{NAME}.Report"
SCHEMA = "https://developer.microsoft.com/json-schemas/fabric/"
info = json.load(open(CLEAN / "model_info.json"))
guid = lambda s: str(uuid.uuid5(uuid.NAMESPACE_URL, "substation-heat/" + s))

for p in (DATA, MODEL, REPORT):
    shutil.rmtree(p, ignore_errors=True)
DATA.mkdir(parents=True)

# ---------------------------------------------------------------- data
names = {1: "Substation 1", 2: "Substation 2", 3: "Substation 3"}
h = pd.read_csv(CLEAN / "substation_heat_hourly.csv")
d = pd.read_csv(CLEAN / "substation_heat_daily.csv")
f = pd.read_csv(CLEAN / "forecast_next_7_days.csv")
b = pd.read_csv(CLEAN / "backtest_day_ahead.csv")
sc = pd.read_csv(CLEAN / "model_scores.csv")

T = {}
T["Substation"] = pd.DataFrame({"substation_id": names.keys(), "Substation": names.values()})
T["Hourly heat"] = pd.DataFrame({"substation_id": h.substation_id, "Timestamp": h.timestamp_local, "Month": h.timestamp_local.str[:7],
                                 "Hour": h.timestamp_local.str[11:13].astype(int), "Heat kWh": h.heat_energy_kwh, "Outdoor temperature": h.outdoor_temp_hamburg_c,
                                 "Supply temperature": h.supply_temp_c, "Return temperature": h.return_temp_c, "Status": h.data_status})
T["Daily heat"] = pd.DataFrame({"substation_id": d.substation_id, "Date": d.date, "Daily heat kWh": d.heat_energy_kwh,
                                "Daily outdoor temperature": d.mean_outdoor_temp_c, "Measured hours": d.measured_hours})
rows = []
for sid, g in f.groupby("substation_id"):
    start = pd.Timestamp(g.timestamp_local.iloc[0])
    past = h[(h.substation_id == sid) & (pd.to_datetime(h.timestamp_local) >= start - pd.Timedelta(days=7)) & (pd.to_datetime(h.timestamp_local) < start)]
    rows += [pd.DataFrame({"substation_id": sid, "Timestamp": past.timestamp_local, "Measured": past.heat_energy_kwh}),
             pd.DataFrame({"substation_id": sid, "Timestamp": g.timestamp_local, "Forecast": g.forecast_kw, "Low": g.low_kw, "High": g.high_kw})]
T["Forecast"] = pd.concat(rows)
T["Backtest"] = pd.DataFrame({"substation_id": b.substation_id, "Timestamp": b.timestamp_local, "Test month": b.timestamp_local.str[:7],
                              "Actual": b.actual_kw, "Predicted": b.selected_kw, "Yesterday": b.naive_yesterday_kw})
s = sc[(sc.substation_id == "all") & (sc.test_period == "all")]
T["Model score"] = pd.DataFrame({"Model": s.model_name, "Horizon": s.horizon_group, "Error kW": s.mae_kw, "Error percent": s.wape_pct, "R2": s.r2})
FILES = {k: k.lower().replace(" ", "_") + ".csv" for k in T}
for k, v in T.items():
    v.to_csv(DATA / FILES[k], index=False)

# ---------------------------------------------------------------- semantic model (TMDL)
MEASURES = {
    "Hourly heat": [("Heat MWh", "SUM('Hourly heat'[Heat kWh]) / 1000", "#,0.0"), ("Mean load kW", "CALCULATE(AVERAGE('Hourly heat'[Heat kWh]), 'Hourly heat'[Status] = \"measured\")", "0.0"),
                    ("Peak hour kW", "CALCULATE(MAX('Hourly heat'[Heat kWh]), 'Hourly heat'[Status] = \"measured\")", "0.0"),
                    ("Measured share", "DIVIDE(CALCULATE(COUNTROWS('Hourly heat'), 'Hourly heat'[Status] = \"measured\"), COUNTROWS('Hourly heat'))", "0%"),
                    ("Mean return temperature", "AVERAGE('Hourly heat'[Return temperature])", "0.0")],
    "Daily heat": [("Heat per day kWh", "SUM('Daily heat'[Daily heat kWh])", "#,0"), ("Mean outdoor temperature", "AVERAGE('Daily heat'[Daily outdoor temperature])", "0.0")],
    "Forecast": [("Measured kW", "SUM(Forecast[Measured])", "0.0"), ("Forecast kW", "SUM(Forecast[Forecast])", "0.0"), ("Low estimate kW", "SUM(Forecast[Low])", "0.0"),
                 ("High estimate kW", "SUM(Forecast[High])", "0.0"), ("Forecast total kWh", "SUM(Forecast[Forecast])", "#,0")],
    "Backtest": [("Actual kW", "AVERAGE(Backtest[Actual])", "0.0"), ("Predicted kW", "AVERAGE(Backtest[Predicted])", "0.0"),
                 ("Forecast error kW", "AVERAGEX(Backtest, ABS(Backtest[Actual] - Backtest[Predicted]))", "0.00"),
                 ("Error if repeating yesterday kW", "AVERAGEX(Backtest, ABS(Backtest[Actual] - Backtest[Yesterday]))", "0.00")],
    "Model score": [("Average error kW", "AVERAGE('Model score'[Error kW])", "0.00")],
}
q = lambda n: f"'{n}'" if not n.replace("_", "").isalnum() or n[0].isdigit() else n


def kind(col, s):
    if col in ("Timestamp", "Date"):
        return "dateTime", "type datetime" if col == "Timestamp" else "type date"
    if pd.api.types.is_integer_dtype(s):
        return "int64", "Int64.Type"
    if pd.api.types.is_float_dtype(s):
        return "double", "type number"
    return "string", "type text"


def table_tmdl(name, df):
    L = [f"table {q(name)}", f"\tlineageTag: {guid(name)}", ""]
    for m, dax, fmt in MEASURES.get(name, []):
        L += [f"\tmeasure {q(m)} = {dax}", f"\t\tformatString: {fmt}", f"\t\tlineageTag: {guid(name + m)}", ""]
    for c in df:
        t, _ = kind(c, df[c])
        L += [f"\tcolumn {q(c)}", f"\t\tdataType: {t}"]
        if c == "substation_id":
            L += ["\t\tisHidden"] + (["\t\tisKey"] if name == "Substation" else [])
        if t == "dateTime":
            L += ["\t\tformatString: " + ("yyyy-mm-dd hh:nn" if c == "Timestamp" else "yyyy-mm-dd")]
        L += [f"\t\tlineageTag: {guid(name + '.' + c)}", "\t\tsummarizeBy: none", f"\t\tsourceColumn: {c}", "", "\t\tannotation SummarizationSetBy = User", ""]
    types = ", ".join(f'{{"{c}", {kind(c, df[c])[1]}}}' for c in df)
    L += [f"\tpartition {q(name)} = m", "\t\tmode: import", "\t\tsource =", "\t\t\t\tlet",
          f'\t\t\t\t    Source = Csv.Document(File.Contents(DataFolder & "\\{FILES[name]}"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),',
          "\t\t\t\t    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),",
          f'\t\t\t\t    Typed = Table.TransformColumnTypes(Headers, {{{types}}}, "en-US")', "\t\t\t\tin", "\t\t\t\t    Typed", ""]
    return "\n".join(L)


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content, indent=2), encoding="utf-8", newline="\n")


D = MODEL / "definition"
for k, v in T.items():
    write(D / "tables" / f"{k}.tmdl", table_tmdl(k, v))
write(D / "database.tmdl", "database\n\tcompatibilityLevel: 1567\n")
write(D / "model.tmdl", "model Model\n\tculture: en-US\n\tdefaultPowerBIDataSourceVersion: powerBI_V3\n\tsourceQueryCulture: en-US\n\n"
      "annotation __PBI_TimeIntelligenceEnabled = 0\n\n" + "\n".join(f"ref table {q(k)}" for k in T) + "\n")
write(D / "expressions.tmdl", 'expression DataFolder = "C:\\substation_energy_forecast\\powerbi\\data" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]\n'
      f"\tlineageTag: {guid('DataFolder')}\n\n\tannotation PBI_ResultType = Text\n")
write(D / "relationships.tmdl", "\n".join(f"relationship {guid('rel' + k)}\n\tfromColumn: {q(k)}.substation_id\n\ttoColumn: Substation.substation_id\n"
                                           for k in T if k != "Substation" and "substation_id" in T[k]))
write(MODEL / "definition.pbism", {"$schema": SCHEMA + "item/semanticModel/definitionProperties/1.0.0/schema.json", "version": "4.2", "settings": {}})
platform = lambda t: {"$schema": SCHEMA + "gitIntegration/platformProperties/2.0.0/schema.json", "metadata": {"type": t, "displayName": NAME},
                      "config": {"version": "2.0", "logicalId": guid(t)}}
write(MODEL / ".platform", platform("SemanticModel"))

# ---------------------------------------------------------------- report (PBIR)
BLUE, ORANGE, AQUA, INK = "#257de0", "#f47230", "#00b894", "#555b61"
R = REPORT / "definition"
lit = lambda v: {"expr": {"Literal": {"Value": v}}}
txt = lambda v: lit("'" + v.replace("'", "''") + "'")
colour = lambda c: {"solid": {"color": lit(f"'{c}'")}}
MEAS = {(t, m) for t, ms in MEASURES.items() for m, *_ in ms}


def field(t, c):
    return {"Measure" if (t, c) in MEAS else "Column": {"Expression": {"SourceRef": {"Entity": t}}, "Property": c}}


def proj(t, c, label=None):
    p = {"field": field(t, c), "queryRef": f"{t}.{c}", "nativeQueryRef": c}
    return {**p, "displayName": label} if label else p


def visual(page, name, kind, box, roles=None, title=None, sort=None, objects=None, filters=None):
    x, y, w, hgt = box
    v = {"visualType": kind}
    if roles:
        v["query"] = {"queryState": {r: {"projections": ps} for r, ps in roles.items()}}
        if sort:
            v["query"]["sortDefinition"] = {"sort": [{"field": field(*sort[:2]), "direction": sort[2]}], "isDefaultSort": False}
    if objects:
        v["objects"] = objects
    v["visualContainerObjects"] = {"title": [{"properties": {"show": lit("true"), "text": txt(title)} if title else {"show": lit("false")}}]}
    v["drillFilterOtherVisuals"] = True
    c = {"$schema": SCHEMA + "item/report/definition/visualContainer/2.1.0/schema.json", "name": name,
         "position": {"x": x, "y": y, "z": 1000, "width": w, "height": hgt, "tabOrder": int(y * 10 + x)}, "visual": v}
    if filters:
        c["filterConfig"] = {"filters": [
            {"name": f"{name}_f{i}", "field": field(t, col), "type": "Categorical",
             "filter": {"Version": 2, "From": [{"Name": "s", "Entity": t, "Type": 0}],
                        "Where": [{"Condition": {"In": {"Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "s"}}, "Property": col}}],
                                                         "Values": [[{"Literal": {"Value": f"'{val}'"}}]]}}}]}} for i, (t, col, val) in enumerate(filters)]}
    write(R / "pages" / page / "visuals" / name / "visual.json", c)


def series_colours(pairs):
    return [{"properties": {"fill": colour(c)}, "selector": {"metadata": ref}} for ref, c in pairs]


def by_substation():
    return [{"properties": {"fill": colour(c)}, "selector": {"data": [{"scopeId": {"Comparison": {"ComparisonKind": 0, "Left": field("Substation", "Substation"),
             "Right": {"Literal": {"Value": f"'{n}'"}}}}}]}} for n, c in zip(names.values(), (BLUE, ORANGE, AQUA))]


def heading(page, text):
    visual(page, "heading", "textbox", (24, 12, 800, 52), objects={"general": [{"properties": {"paragraphs": [
        {"textRuns": [{"value": text, "textStyle": {"fontSize": "20pt", "fontWeight": "bold", "color": "#191919"}}]}]}}]})


def slicer(page):
    visual(page, "substation_slicer", "slicer", (900, 12, 356, 64), {"Values": [proj("Substation", "Substation")]},
           objects={"data": [{"properties": {"mode": lit("'Dropdown'")}}], "header": [{"properties": {"show": lit("true")}}]})


def page(pid, title):
    write(R / "pages" / pid / "page.json", {"$schema": SCHEMA + "item/report/definition/page/2.0.0/schema.json", "name": pid, "displayName": title,
                                            "displayOption": "FitToPage", "height": 720, "width": 1280})
    heading(pid, title)


line = lambda pairs: {"dataPoint": series_colours(pairs), "lineStyles": [{"properties": {"strokeWidth": lit("2D")}}]}
page("overview", "Heat use at three substations"); slicer("overview")
for i, (m, t) in enumerate([("Heat MWh", "Heat used (MWh)"), ("Peak hour kW", "Highest hour (kW)"), ("Mean return temperature", "Mean return temperature (°C)"), ("Measured share", "Hours really measured")]):
    visual("overview", f"card_{i + 1}", "card", (24 + i * 310, 84, 302, 100), {"Values": [proj("Hourly heat", m)]}, t,
           objects={"categoryLabels": [{"properties": {"show": lit("false")}}]})
visual("overview", "heat_by_month", "clusteredColumnChart", (24, 196, 1232, 250),
       {"Category": [proj("Hourly heat", "Month")], "Y": [proj("Hourly heat", "Heat MWh")], "Series": [proj("Substation", "Substation")]},
       "Heat used per month (MWh)", ("Hourly heat", "Month", "Ascending"), {"dataPoint": by_substation()})
visual("overview", "heat_vs_temperature", "scatterChart", (24, 458, 610, 250),
       {"Category": [proj("Daily heat", "Date")], "X": [proj("Daily heat", "Mean outdoor temperature", "Outdoor temperature (°C)")],
        "Y": [proj("Daily heat", "Heat per day kWh", "Heat per day (kWh)")], "Series": [proj("Substation", "Substation")]}, "Colder days need more heat", objects={"dataPoint": by_substation()})
visual("overview", "load_by_hour", "lineChart", (646, 458, 610, 250),
       {"Category": [proj("Hourly heat", "Hour")], "Y": [proj("Hourly heat", "Mean load kW")], "Series": [proj("Substation", "Substation")]},
       "Mean load by hour of day (kW)", ("Hourly heat", "Hour", "Ascending"), {"dataPoint": by_substation()})

page("forecast", "Forecast for the next 7 days")
visual("forecast", "substation_slicer", "slicer", (900, 12, 356, 64), {"Values": [proj("Substation", "Substation")]},
       objects={"data": [{"properties": {"mode": lit("'Dropdown'")}}], "selection": [{"properties": {"singleSelect": lit("true")}}],
                "general": [{"properties": {"filter": {"filter": {"Version": 2, "From": [{"Name": "s", "Entity": "Substation", "Type": 0}], "Where": [{"Condition": {"In": {
                    "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "s"}}, "Property": "Substation"}}], "Values": [[{"Literal": {"Value": "'Substation 1'"}}]]}}}]}}}}]})
visual("forecast", "forecast_line", "lineChart", (24, 84, 1232, 400),
       {"Category": [proj("Forecast", "Timestamp")], "Y": [proj("Forecast", m) for m in ("Measured kW", "Forecast kW", "Low estimate kW", "High estimate kW")]},
       "Last 7 measured days, then the forecast with its 80% range (kW)", ("Forecast", "Timestamp", "Ascending"),
       line([("Forecast.Measured kW", INK), ("Forecast.Forecast kW", BLUE), ("Forecast.Low estimate kW", "#a9ccf5"), ("Forecast.High estimate kW", "#a9ccf5")]))
visual("forecast", "forecast_total", "card", (24, 496, 300, 212), {"Values": [proj("Forecast", "Forecast total kWh")]}, "Forecast heat, 7 days (kWh)",
       objects={"categoryLabels": [{"properties": {"show": lit("false")}}]})
visual("forecast", "forecast_table", "tableEx", (336, 496, 920, 212),
       {"Values": [proj("Forecast", c) for c in ("Timestamp", "Measured kW", "Forecast kW", "Low estimate kW", "High estimate kW")]}, "Hour by hour", ("Forecast", "Timestamp", "Descending"))

page("accuracy", "How accurate are the forecasts?"); slicer("accuracy")
visual("accuracy", "error_best", "card", (24, 84, 302, 100), {"Values": [proj("Backtest", "Forecast error kW")]}, "Average error next day, model in use (kW)",
       objects={"categoryLabels": [{"properties": {"show": lit("false")}}]})
visual("accuracy", "error_naive", "card", (334, 84, 302, 100), {"Values": [proj("Backtest", "Error if repeating yesterday kW")]}, "Error if repeating yesterday (kW)",
       objects={"categoryLabels": [{"properties": {"show": lit("false")}}]})
visual("accuracy", "model_error", "clusteredBarChart", (24, 196, 612, 250), {"Category": [proj("Model score", "Model")], "Y": [proj("Model score", "Average error kW")]},
       "Average error next day, all substations (kW)", ("Model score", "Average error kW", "Ascending"),
       {"labels": [{"properties": {"show": lit("true")}}], "dataPoint": [{"properties": {"fill": colour(BLUE)}}]}, [("Model score", "Horizon", "day 1")])
visual("accuracy", "model_error_week", "clusteredBarChart", (644, 196, 612, 250), {"Category": [proj("Model score", "Model")], "Y": [proj("Model score", "Average error kW")]},
       "Average error 2 to 7 days ahead, all substations (kW)", ("Model score", "Average error kW", "Ascending"),
       {"labels": [{"properties": {"show": lit("true")}}], "dataPoint": [{"properties": {"fill": colour(BLUE)}}]}, [("Model score", "Horizon", "days 2-7")])
visual("accuracy", "error_by_month", "clusteredColumnChart", (24, 458, 1232, 250),
       {"Category": [proj("Backtest", "Test month")], "Y": [proj("Backtest", "Forecast error kW"), proj("Backtest", "Error if repeating yesterday kW")]},
       "Average next-day error by month (kW)", ("Backtest", "Test month", "Ascending"),
       {"dataPoint": series_colours([("Backtest.Forecast error kW", BLUE), ("Backtest.Error if repeating yesterday kW", "#9aa0a6")])})

write(R / "pages" / "pages.json", {"$schema": SCHEMA + "item/report/definition/pagesMetadata/1.0.0/schema.json", "pageOrder": ["overview", "forecast", "accuracy"], "activePageName": "overview"})
write(R / "version.json", {"$schema": SCHEMA + "item/report/definition/versionMetadata/1.0.0/schema.json", "version": "2.0.0"})
write(R / "report.json", {"$schema": SCHEMA + "item/report/definition/report/1.2.0/schema.json",
    "themeCollection": {"baseTheme": {"name": "CY24SU06", "reportVersionAtImport": "5.55", "type": "SharedResources"}}, "layoutOptimization": "None"})
write(REPORT / "definition.pbir", {"$schema": SCHEMA + "item/report/definitionProperties/2.0.0/schema.json", "version": "4.0", "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}}})
write(REPORT / ".platform", platform("Report"))
write(OUT / f"{NAME}.pbip", {"$schema": SCHEMA + "pbip/pbipProperties/1.0.0/schema.json", "version": "1.0", "artifacts": [{"report": {"path": f"{NAME}.Report"}}], "settings": {"enableAutoRecovery": True}})
print("written", OUT)
