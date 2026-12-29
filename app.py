"""Household Energy Consumption Analysis and Forecasting Dashboard. Run with: streamlit run app.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data" / "clean"
COLORS = {1: "#257de0", 2: "#f47230", 3: "#00b894"}
TITLE = "Household Energy Consumption Analysis and Forecasting"
BLUE, DARK, GREY = "#257de0", "#555b61", "#9aa0a6"
MODELS = {"Best for each substation": "selected", "ARIMAX": "arimax", "LightGBM": "lightgbm", "LSTM (deep learning)": "lstm"}
STEPS = {  # column with the count after the step: (short name, what the step does)
    "after_dropouts": ("Meter dropouts", "Remove readings where the meter fell to 0 or sent an error code"),
    "after_frozen": ("Frozen log", "Remove readings while the log repeated the same values for 2 hours or more"),
    "after_impossible": ("Impossible values", "Remove negative values and values far above the normal peak"),
    "after_counters": ("Counter errors", "Remove meter totals that go backwards, because a counter can only go up")}
SEASONS = {"All year": range(1, 13), "Winter (Dec to Feb)": (12, 1, 2), "Spring (Mar to May)": (3, 4, 5),
           "Summer (Jun to Aug)": (6, 7, 8), "Autumn (Sep to Nov)": (9, 10, 11)}

st.set_page_config(page_title=TITLE, page_icon="🔥", layout="wide", initial_sidebar_state="expanded")


@st.cache_data
def load(version):  # version changes when the files change, so new results show up
    hourly = pd.read_csv(DATA / "substation_heat_hourly.csv", parse_dates=["timestamp_local"])
    backtest = pd.read_csv(DATA / "backtest_day_ahead.csv", parse_dates=["timestamp_local"])
    forecast = pd.read_csv(DATA / "forecast_next_7_days.csv", parse_dates=["timestamp_local"])
    cleaning = pd.read_csv(DATA / "cleaning_steps_daily.csv", parse_dates=["date"]).rename(columns={"date": "timestamp_local"})
    return hourly, backtest, forecast, cleaning, json.loads((DATA / "model_info.json").read_text())


hourly, backtest, forecast, cleaning, info = load(max(p.stat().st_mtime for p in DATA.iterdir()))
name = lambda s: f"Substation {s}"

# ------------------------------------------------------------ left panel
with st.sidebar:
    st.title("Filters")
    picked = st.multiselect("Substations", [1, 2, 3], default=[1, 2, 3], format_func=name)
    months = pd.date_range("2022-08-01", "2023-11-01", freq="MS")
    first, last = st.select_slider("Period", list(months), value=(months[0], months[-1]), format_func=lambda m: f"{m:%b %Y}")
    season = st.selectbox("Season", list(SEASONS))
    days = st.radio("Days", ["All", "Weekdays", "Weekends"], horizontal=True)

    st.divider()
    st.subheader("Data")
    step = st.radio("Show heat per", ["Day", "Week", "Month"], index=2, horizontal=True)
    estimated = st.toggle("Include estimated hours", value=True, help="Hours missing from the log, estimated so that totals match the meter")

    st.divider()
    st.subheader("Forecast model")
    model_name = st.selectbox("Model", list(MODELS))
    focus = st.selectbox("Substation to forecast", picked or [1], format_func=name)
    st.caption("Heat meters at three district heating substations. Outdoor temperature: Hamburg airport.")

if not picked:
    st.info("Choose at least one substation in the left panel.")
    st.stop()
picked = sorted(picked)


def filtered(df):
    t = df.timestamp_local
    keep = df.substation_id.isin(picked) & (t >= first) & (t < last + pd.DateOffset(months=1)) & t.dt.month.isin(SEASONS[season])
    if days != "All":
        keep &= (t.dt.dayofweek >= 5) == (days == "Weekends")
    return df[keep]


def panel(title, fig, shows, seen, y, x=None, height=330, legend=True):
    """One chart with its title, what it shows and what can be seen in it."""
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=30, b=8), plot_bgcolor="#fff", paper_bgcolor="#fff", showlegend=legend,
                      font=dict(color="#444", size=13), barcornerradius=4, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    fig.update_xaxes(showgrid=False, linecolor="#d0d4d9", title=x)
    fig.update_yaxes(gridcolor="#eceef1", zeroline=False, title=y, rangemode="tozero")
    with st.container(border=True):
        st.subheader(title)
        st.caption(shows)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=title)
        st.markdown(f"**What we see:** {seen}")


data = filtered(hourly)
if not estimated:
    data = data[data.data_status != "estimated"]
real = data[data.data_status == "measured"]

# ------------------------------------------------------------ right panel
st.title(TITLE)
if real.empty:
    st.info("There is no data for these filters. Choose a longer period or another season.")
    st.stop()
picked = [s for s in picked if s in set(real.substation_id)]

total = data.groupby("substation_id").heat_energy_kwh.sum() / 1000
peak = real.loc[real.heat_energy_kwh.idxmax()]
a, b, c, d = st.columns(4)
a.metric("Heat used", f"{total.sum():,.0f} MWh")
b.metric("Average load", f"{real.heat_energy_kwh.mean():.1f} kW", help="Per substation")
c.metric("Highest hour", f"{peak.heat_energy_kwh:.0f} kW", help=f"{name(peak.substation_id)}, {peak.timestamp_local:%d %b %Y %H:%M}")
d.metric("Really measured", f"{100 * len(real) / len(data):.0f}%", help="Share of the hours shown that come from the meter log")

# ---- data cleaning
st.header("Data cleaning")
counts = filtered(cleaning).groupby("substation_id")[["raw", *STEPS]].sum()
left_over = counts.sum()
tiles = st.columns(5)
tiles[0].metric("Raw readings", f"{left_over.raw:,.0f}")
before, table = left_over.raw, []
for tile, (col, (short, does)) in zip(tiles[1:], STEPS.items()):
    tile.metric(f"After: {short.lower()}", f"{left_over[col]:,.0f}", f"{left_over[col] - before:,.0f}" if left_over[col] < before else "0",
                delta_color="off", help=does)
    table.append({"Step": short, "What it does": does, "Before": f"{before:,.0f}", "Removed": f"{before - left_over[col]:,.0f}", "After": f"{left_over[col]:,.0f}"})
    before = left_over[col]
gone = -counts.diff(axis=1)[list(STEPS)]
a, b = st.columns(2)
with a:
    fig = go.Figure()
    for s in picked:
        fig.add_bar(x=[v[0] for v in STEPS.values()], y=gone.loc[s], name=name(s), marker_color=COLORS[s], hovertemplate="%{y:,.0f} readings")
    fig.update_layout(hovermode="x unified")
    worst = gone.sum().idxmax()
    panel("Readings removed in each step", fig, "One reading is one value from one sensor. The counts follow the filters on the left.",
          f"{left_over.raw - before:,.0f} of {left_over.raw:,.0f} readings were removed ({100 * (1 - before / left_over.raw):.1f}%). "
          f"The step that removed most was \"{STEPS[worst][0].lower()}\"." if left_over.raw > before else "nothing had to be removed in this selection.",
          "Readings", legend=len(picked) > 1)
with b:
    kinds = {"measured": ("Measured", BLUE), "interpolated": ("Short gap, filled with a straight line", "#f2a600"), "estimated": ("Long gap, estimated", GREY)}
    hours = filtered(hourly).groupby(["substation_id", "data_status"]).size().unstack(fill_value=0).reindex(index=picked, columns=kinds, fill_value=0)
    fig = go.Figure()
    for k, (text, colour) in kinds.items():
        fig.add_bar(x=[name(s) for s in picked], y=hours[k], name=text, marker_color=colour, hovertemplate="%{y:,.0f} hours")
    fig.update_layout(barmode="stack", hovermode="x unified")
    n = hours.sum()
    panel("Hours after cleaning", fig, "The cleaned readings are averaged per hour, and missing hours are filled in.",
          f"of {n.sum():,} hours, {n.measured:,} were measured, {n.interpolated:,} were interpolated and {n.estimated:,} were estimated.", "Hours")
with st.expander("Show each cleaning step with its counts"):
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")

# ---- analysis
st.header("Analysis")
# 1. heat over time
period = data.timestamp_local.dt.to_period({"Day": "D", "Week": "W", "Month": "M"}[step]).dt.start_time.rename("start")
use = data.groupby(["substation_id", period]).heat_energy_kwh.sum().div(1000).reset_index(name="mwh")
fig = go.Figure()
for s in picked:
    g = use[use.substation_id == s]
    if step == "Day":
        g = g.set_index("start").asfreq("D").reset_index()
        fig.add_scatter(x=g.start, y=g.mwh, name=name(s), line=dict(color=COLORS[s], width=2), hovertemplate="%{y:.2f} MWh")
    else:
        fig.add_bar(x=g.start, y=g.mwh, name=name(s), marker_color=COLORS[s], hovertemplate="%{y:.1f} MWh")
fig.update_layout(hovermode="x unified")
top = use.loc[use.mwh.idxmax()]
when = f"{top.start:%B %Y}" if step == "Month" else f"{'the week of ' if step == 'Week' else ''}{top.start:%d %B %Y}"
panel("Heat used over time", fig, f"Total heat per {step.lower()} at each substation. The first and last periods can be incomplete.",
      f"the highest use was {top.mwh:.1f} MWh at {name(top.substation_id)} in {when}." if step != "Day" else
      f"the highest use was {top.mwh:.2f} MWh at {name(top.substation_id)} on {when}.", "MWh", legend=len(picked) > 1)

left, right = st.columns(2)
# 2. temperature
with left:
    day = real.groupby(["substation_id", real.timestamp_local.dt.normalize().rename("date")]).agg(
        kwh=("heat_energy_kwh", "sum"), temp=("outdoor_temp_hamburg_c", "mean"), hours=("heat_energy_kwh", "size")).reset_index()
    day = day[day.hours >= 22]
    fig, slopes = go.Figure(), []
    for s in picked:
        g = day[day.substation_id == s]
        fig.add_scatter(x=g.temp, y=g.kwh, mode="markers", name=name(s), text=g.date.dt.strftime("%d %b %Y"),
                        marker=dict(color=COLORS[s], size=8, opacity=.65, line=dict(color="#fff", width=1)), hovertemplate="%{text}, %{x:.1f} °C, %{y:,.0f} kWh")
        cold = g[g.temp < 15]
        if len(cold) >= 10:
            slopes.append(f"{-np.polyfit(cold.temp, cold.kwh, 1)[0]:.0f} kWh at {name(s)}")
    panel("Heat and outdoor temperature", fig, "Each dot is one day. Further left is colder, higher up is more heat.",
          f"below 15 °C, each degree colder goes with this much more heat per day: {', '.join(slopes)}." if slopes else
          "there are too few cold days in this selection to see the effect of temperature.", "kWh per day", "Daily mean temperature (°C)", legend=len(picked) > 1)
# 3. hour of day
with right:
    prof = real.groupby(["substation_id", real.timestamp_local.dt.hour.rename("hour")]).heat_energy_kwh.mean().reset_index(name="kw")
    fig = go.Figure()
    for s in picked:
        g = prof[prof.substation_id == s]
        fig.add_scatter(x=g.hour, y=g.kw, name=name(s), line=dict(color=COLORS[s], width=2), hovertemplate="%{y:.1f} kW")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(dtick=3, ticksuffix=":00")
    mean = prof.groupby("hour").kw.mean()
    panel("Load over the day", fig, "Average load for each hour of the day.",
          f"demand is lowest around {mean.idxmin()}:00 ({mean.min():.0f} kW) and highest around {mean.idxmax()}:00 ({mean.max():.0f} kW).", "kW", "Hour of day", legend=len(picked) > 1)

# ---- forecasting
st.header("Forecasting")
# 4. forecast
model = MODELS[model_name]
f = forecast[forecast.substation_id == focus]
start = f.timestamp_local.iloc[0]
past = hourly[(hourly.substation_id == focus) & hourly.timestamp_local.between(start - pd.Timedelta(days=7), start, inclusive="left")]
line = f.forecast_kw if model == "selected" else f[f"{model}_kw"]
label = info["used_name"][str(focus)] if model == "selected" else model_name
fig = go.Figure()
if model == "selected":
    fig.add_scatter(x=f.timestamp_local, y=f.high_kw, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=f.timestamp_local, y=f.low_kw, line=dict(width=0), fill="tonexty", fillcolor="rgba(37,125,224,.16)", name="Likely range (80%)",
                    customdata=f.high_kw.round().astype(int), hovertemplate="%{y:.0f} to %{customdata} kW")
fig.add_scatter(x=past.timestamp_local, y=past.heat_energy_kwh, name="Measured", line=dict(color=DARK, width=2), hovertemplate="%{y:.1f} kW")
fig.add_scatter(x=f.timestamp_local, y=line, name=f"Forecast ({label})", line=dict(color=BLUE, width=2), hovertemplate="%{y:.1f} kW")
fig.update_layout(hovermode="x unified")
fig.update_xaxes(tickformat="%d %b")
change = 100 * (line.mean() / past.heat_energy_kwh.mean() - 1)
panel(f"7-day forecast for {name(focus)}", fig, f"The last 7 days of the log, then the forecast for the 7 days after it ends ({start:%d %b %Y}). The period filters do not apply here.",
      f"{line.sum():,.0f} kWh is expected, {abs(change):.0f}% {'more' if change >= 0 else 'less'} per hour than in the week before. "
      f"The average temperature is {f.outdoor_temp_c.mean():.1f} °C, against {past.outdoor_temp_hamburg_c.mean():.1f} °C.", "kW", height=370)

# 5 and 6. accuracy
bt = filtered(backtest)
if bt.empty:
    st.info("The models were tested from December 2022. Choose a later period to see their accuracy.")
    st.stop()
left, right = st.columns(2)
with left:
    cols = {**{v: k for k, v in MODELS.items()}, "naive_yesterday": "Repeating yesterday"}
    err = pd.Series({label: (bt[f"{col}_kw"] - bt.actual_kw).abs().mean() for col, label in cols.items()}).sort_values(ascending=False)
    fig = go.Figure(go.Bar(x=err.values, y=err.index, orientation="h", name="Average error", text=[f"{v:.1f}" for v in err], textposition="outside",
                           marker_color=[BLUE if k == model_name else GREY for k in err.index], hovertemplate="%{x:.2f} kW"))
    fig.update_xaxes(range=[0, err.max() * 1.15])
    gain = 100 * (1 - err[model_name] / err["Repeating yesterday"])
    panel("Which model is most accurate?", fig, "Average error per hour, one day ahead. Shorter bars are better, and blue is the chosen model.",
          f"the chosen model is off by {err[model_name]:.1f} kW on average, {abs(gain):.0f}% {'better' if gain >= 0 else 'worse'} than repeating yesterday.",
          None, "kW", height=350, legend=False)
with right:
    g = bt[bt.substation_id == focus]
    fig = go.Figure()
    if len(g):
        daily = g.groupby(g.timestamp_local.dt.normalize()).agg(actual=("actual_kw", "mean"), pred=(f"{model}_kw", "mean"), n=("actual_kw", "size"))
        daily = daily[daily.n >= 20].asfreq("D")
        fig.add_scatter(x=daily.index, y=daily.actual, name="Measured", line=dict(color=DARK, width=2), hovertemplate="%{y:.1f} kW")
        fig.add_scatter(x=daily.index, y=daily.pred, name="Forecast", line=dict(color=BLUE, width=2), hovertemplate="%{y:.1f} kW")
        miss = 100 * (daily.pred - daily.actual).abs().sum() / daily.actual.sum()
        seen = f"daily averages are off by {miss:.1f}%. Gaps are days without reliable measurements."
    else:
        seen = f"there are no tests for {name(focus)} in this selection."
    fig.update_layout(hovermode="x unified")
    panel(f"Forecast against measurement, {name(focus)}", fig, "Daily average load, each day forecast one day ahead by a model that had not seen that month.", seen, "kW", height=350)