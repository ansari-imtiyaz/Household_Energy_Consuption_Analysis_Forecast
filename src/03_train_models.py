"""Backtest all models month by month, pick the best one and forecast the next 7 days.

Each test month is predicted by models trained only on data from before that month.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

import forecasting as f
from config import CLEAN, ROOT, TZ

FOLDS = [("2022-12-01", "2023-01-01"), ("2023-01-01", "2023-02-01"), ("2023-02-01", "2023-03-01"),
         ("2023-03-01", "2023-03-24"), ("2023-05-01", "2023-06-01"), ("2023-06-01", "2023-07-01"),
         ("2023-07-01", "2023-08-28"), ("2023-10-01", "2023-11-01"), ("2023-11-01", "2023-11-13")]
MODELS = {"naive_yesterday": "Same hour yesterday", "mean_7d": "7-day same-hour mean", "arimax": "ARIMAX",
          "lightgbm": "LightGBM", "lightgbm_no_weather": "LightGBM without weather forecast", "lstm": "LSTM"}
CANDIDATES = ["arimax", "lightgbm", "lstm"]


def series():
    load, temp = f.load()
    return [f.Series(sid, y, temp) for sid, y in load.items()]


def run(job):
    model, k = job
    start, stop = (pd.Timestamp(x, tz=TZ) for x in FOLDS[k])
    ss, rows = series(), []
    todo = [(s, [o for o in range(s.pos(start), min(s.pos(stop), s.n)) if s.is_midnight[o] and s.usable(o)]) for s in ss]
    todo = [(s, os_) for s, os_ in todo if os_]
    if model == "lightgbm":
        fit = f.lgb_fit(ss, start)
    elif model == "lightgbm_no_weather":
        fit = f.lgb_fit(ss, start, weather=False)
    elif model == "lstm":
        fit = f.lstm_fit(ss, start)
    for s, origins in todo:
        if model == "arimax":
            fit = f.arimax_fit(s, start)
        for o in origins:
            if model == "naive_yesterday":
                p = s.history(o)[0]
            elif model == "mean_7d":
                p = s.history(o)[1]
            else:
                p = {"arimax": f.arimax_predict, "lstm": f.lstm_predict}.get(model, f.lgb_predict)(fit, s, o)
            t = np.arange(o, o + f.H)
            rows.append(pd.DataFrame(dict(substation_id=s.sid, fold=k, issued_utc=s.idx[o], timestamp_utc=s.idx[t],
                                          horizon=t - o + 1, actual=s.y[t], base=s.history(o)[1], model=model, pred=p)))
    print("done", model, FOLDS[k][0], flush=True)
    return pd.concat(rows) if rows else None


def metrics(g):
    e = g.pred - g.actual
    return pd.Series(dict(mae_kw=e.abs().mean(), rmse_kw=np.sqrt((e ** 2).mean()),
                          wape_pct=100 * e.abs().sum() / g.actual.sum(), bias_kw=e.mean(),
                          r2=1 - (e ** 2).sum() / ((g.actual - g.actual.mean()) ** 2).sum(), n_hours=len(g)))


def main(workers):
    jobs = [(m, k) for m in ("lstm", "arimax", "lightgbm", "lightgbm_no_weather", "naive_yesterday", "mean_7d") for k in reversed(range(len(FOLDS)))]
    with ProcessPoolExecutor(workers) as ex:
        bt = pd.concat([r for r in ex.map(run, jobs) if r is not None], ignore_index=True)
    # score every model on exactly the same hours
    wide = bt.pivot_table(index=["substation_id", "fold", "issued_utc", "timestamp_utc", "horizon", "actual", "base"],
                          columns="model", values="pred").dropna().reset_index()
    wide.to_pickle("/tmp/backtest_wide.pkl")
    finish(wide)


def finish(wide):
    long = wide.melt(["substation_id", "fold", "issued_utc", "timestamp_utc", "horizon", "actual", "base"], list(MODELS), "model", "pred")
    long["horizon_group"] = np.where(long.horizon <= 24, "day 1", "days 2-7")
    long["test_period"] = long.fold.map(lambda k: FOLDS[k][0][:7])
    def table(keys):
        return long.groupby(keys)[["pred", "actual"]].apply(metrics).reset_index()
    out = pd.concat([table(["horizon_group", "model"]).assign(substation_id="all", test_period="all"),
                     table(["horizon_group", "model", "substation_id"]).assign(test_period="all"),
                     table(["horizon_group", "model", "test_period"]).assign(substation_id="all")])
    out["model_name"] = out.model.map(MODELS)
    out = out[["horizon_group", "substation_id", "test_period", "model", "model_name", "mae_kw", "rmse_kw", "wape_pct", "bias_kw", "r2", "n_hours"]].round(3)
    out.to_csv(CLEAN / "model_scores.csv", index=False)
    top = out[(out.substation_id == "all") & (out.test_period == "all")]
    print(top.drop(columns=["substation_id", "test_period"]).to_string())
    best = top[(top.horizon_group == "day 1") & top.model.isin(CANDIDATES)].sort_values("mae_kw").model.iloc[0]
    # each substation uses the model with the lowest next-day error there
    s1 = out[(out.horizon_group == "day 1") & (out.substation_id != "all") & out.model.isin(CANDIDATES)]
    use = s1.sort_values("mae_kw").groupby("substation_id").model.first().to_dict()
    wide["selected"] = np.choose(wide.substation_id.map(lambda i: CANDIDATES.index(use[i])), [wide[m] for m in CANDIDATES])

    # 80% range: spread of past errors relative to load level, by forecast day; checked on held-out months
    b = wide.assign(day=(wide.horizon - 1) // 24 + 1, r=(wide.actual - wide.selected) / wide.selected.clip(lower=5))
    q = lambda g: g.groupby("day").r.quantile([.1, .9]).unstack()
    inside = []
    for k, g in b.groupby("fold"):
        lim = q(b[b.fold != k]).reindex(g.day).to_numpy()
        inside.append(pd.DataFrame(dict(day=g.day, ok=(g.r.to_numpy() >= lim[:, 0]) & (g.r.to_numpy() <= lim[:, 1]))))
    cover = pd.concat(inside).groupby("day").ok.mean()
    lim = q(b)

    d1 = wide[wide.horizon <= 24].drop(columns=["base", "fold", "issued_utc", "horizon"]).round({"actual": 2, "selected": 2, **{m: 2 for m in MODELS}})
    d1.insert(2, "timestamp_local", d1.timestamp_utc.dt.tz_convert(TZ).dt.strftime("%Y-%m-%d %H:%M:%S"))
    d1["timestamp_utc"] = d1.timestamp_utc.dt.strftime("%Y-%m-%d %H:%M:%S")
    d1.rename(columns={"actual": "actual_kw", "selected": "selected_kw", **{m: f"{m}_kw" for m in MODELS}}).to_csv(CLEAN / "backtest_day_ahead.csv", index=False)

    # final models on all data
    ss = series()
    end = pd.Timestamp("2024-01-01", tz=TZ)
    lg = f.lgb_fit(ss, end); lg.save_model(ROOT / "models" / "lightgbm.txt")
    net = f.lstm_fit(ss, end)
    import torch
    torch.save({"weights": net[0].state_dict(), "scale": net[1]}, ROOT / "models" / "lstm.pt")
    rows = []
    for s in ss:
        o = s.pos(s.idx[s.n - 1]) + 1
        o = max(i for i in range(o - 24, o + 1) if s.is_midnight[i])
        preds = dict(arimax=f.arimax_predict(f.arimax_fit(s, end), s, o), lightgbm=f.lgb_predict(lg, s, o), lstm=f.lstm_predict(net, s, o))
        t = s.idx[o:o + f.H]
        p = preds[use[s.sid]]; day = np.arange(f.H) // 24 + 1; L = lim.loc[day].to_numpy()
        w = np.maximum(p, 5)
        rows.append(pd.DataFrame(dict(substation_id=s.sid, model=use[s.sid], timestamp_utc=t.strftime("%Y-%m-%d %H:%M:%S"),
            timestamp_local=t.tz_convert(TZ).strftime("%Y-%m-%d %H:%M:%S"), forecast_kw=p, low_kw=np.clip(p + L[:, 0] * w, 0, None),
            high_kw=p + L[:, 1] * w, outdoor_temp_c=s.t[o:o + f.H], **{f"{k}_kw": v for k, v in preds.items()})))
    pd.concat(rows).round(2).to_csv(CLEAN / "forecast_next_7_days.csv", index=False)
    imp = pd.Series(lg.feature_importance("gain"), lg.feature_name()); imp = (imp / imp.sum() * 100).round(1)
    json.dump(dict(best=best, best_name=MODELS[best], used={int(k): v for k, v in use.items()}, used_name={int(k): MODELS[v] for k, v in use.items()}, coverage_80=cover.round(3).to_dict(), importance=imp.sort_values(ascending=False).to_dict(),
                   n_origins=int(wide[["substation_id", "issued_utc"]].drop_duplicates().shape[0])), open(CLEAN / "model_info.json", "w"), indent=1)
    print(open(CLEAN / "model_info.json").read())


if __name__ == "__main__":
    if "--finish" in sys.argv:
        finish(pd.read_pickle("/tmp/backtest_wide.pkl"))
    else:
        main(os.cpu_count())
