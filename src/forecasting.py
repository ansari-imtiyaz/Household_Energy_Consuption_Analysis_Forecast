"""Data access, features and the forecasting models.

A forecast is issued at local midnight for the next 168 hours, using only heat readings
from before that moment. Outdoor temperature over the forecast period is treated as known
(in live use it would come from a weather forecast).
"""
import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd

from config import CLEAN, TZ
from importlib import import_module

H = 168
HAMBURG = holidays.country_holidays("DE", subdiv="HH", years=range(2022, 2025))


def load():
    """Hourly heat load per substation. Only measured or briefly interpolated hours; long gaps stay empty."""
    d = pd.read_csv(CLEAN / "substation_heat_hourly.csv", parse_dates=["timestamp_utc"])
    d["timestamp_utc"] = d["timestamp_utc"].dt.tz_localize("UTC")
    out = {}
    for sid, g in d.groupby("substation_id"):
        g = g.set_index("timestamp_utc")
        out[sid] = g["heat_power_kw"].where(g["data_status"].isin(["measured", "interpolated"])).asfreq("h")
    return out, import_module("01_prepare_data").load_weather()


def calendar(idx):
    loc = idx.tz_convert(TZ)
    free = (loc.dayofweek >= 5) | np.array([d in HAMBURG for d in loc.date])
    return loc.hour.to_numpy(), loc.dayofweek.to_numpy(), free.astype(int)


class Series:
    """One substation as arrays, extended by H hours so future temperature and calendar are available."""

    def __init__(self, sid, load, temp):
        self.sid = sid
        self.idx = pd.date_range(load.index[0], load.index[-1] + pd.Timedelta(hours=H), freq="h")
        self.y = load.reindex(self.idx).to_numpy()
        self.n = len(load)
        t = temp.reindex(self.idx)
        self.t = t.to_numpy()
        self.t24 = temp.rolling(24).mean().reindex(self.idx).to_numpy()
        self.hour, self.dow, self.free = calendar(self.idx)
        self.is_midnight = self.idx.tz_convert(TZ).hour == 0

    def pos(self, when):
        return int(self.idx.searchsorted(when))

    def usable(self, o):
        """Enough recent history at origin o, and a full forecast window."""
        return o >= 14 * 24 and o + H <= len(self.idx) and np.isfinite(self.y[o - 24:o]).sum() >= 12

    def history(self, o):
        """Same-hour history at origin o, for the 24 hours of a day: latest value and 7-day mean."""
        past = self.y[o - 14 * 24:o].reshape(14, 24)
        last = np.full(24, np.nan)
        for row in past:                       # oldest to newest
            last = np.where(np.isfinite(row), row, last)
        week = past[7:]
        cnt = np.isfinite(week).sum(0)
        mean = np.where(cnt > 0, np.nansum(week, 0) / np.maximum(cnt, 1), last)
        rep = lambda a: np.tile(a, H // 24)
        return rep(last), rep(mean)


# ---------- LightGBM ----------
FEATURES = ["substation", "horizon", "hour", "dow", "free_day", "last_same_hour", "mean_same_hour_7d", "mean_24h",
            "mean_7d", "latest", "temp_past_24h", "temp_past_7d"]
WEATHER_FEATURES = ["temp", "temp_24h", "temp_change"]


def features(s, o):
    last, base = s.history(o)
    f = slice(o, o + H)
    with np.errstate(all="ignore"):
        m24, m168 = np.nanmean(s.y[o - 24:o]), np.nanmean(s.y[o - 168:o])
    ok = s.y[o - 24:o][np.isfinite(s.y[o - 24:o])]
    tp7 = s.t[o - 168:o].mean()
    c = lambda v: np.full(H, v, float)
    return np.column_stack([
        c(s.sid), np.arange(1, H + 1), s.hour[f], s.dow[f], s.free[f], last, base, c(m24), c(m168), c(ok[-1]),
        c(s.t[o - 24:o].mean()), c(tp7), s.t[f], s.t24[f], s.t24[f] - tp7])


def lgb_fit(series, end, weather=True):
    """Learns the correction to the 7-day same-hour mean, so it can go beyond loads seen in training."""
    X, Y = [], []
    for s in series:
        stop = min(s.pos(end), s.n)
        for o in range(14 * 24, stop, 6):
            if not s.usable(o):
                continue
            x, y = features(s, o), s.y[o:o + H].copy()
            y[max(stop - o, 0):] = np.nan
            keep = np.isfinite(y) & np.isfinite(x[:, 6])
            keep[(o // 6) % 2::2] = False
            X.append(x[keep]); Y.append(y[keep] - x[keep, 6])
    X, Y = np.vstack(X), np.concatenate(Y)
    k = len(FEATURES) + (len(WEATHER_FEATURES) if weather else 0)
    params = dict(objective="l1", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.7, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=1, seed=1)
    names = (FEATURES + WEATHER_FEATURES)[:k]
    return lgb.train(params, lgb.Dataset(X[:, :k], Y, feature_name=names, categorical_feature=["substation"]), 300)


def lgb_predict(model, s, o):
    x = features(s, o)
    return np.clip(x[:, 6] + model.predict(x[:, :model.num_feature()], num_threads=1), 0, None)


# ---------- ARIMAX ----------
def arimax_exog(s, a, b):
    hdd = lambda t: np.clip(16 - t[a:b], 0, None)
    hours = np.eye(24)[s.hour[a:b]]
    return np.column_stack([hours, s.free[a:b], hdd(s.t), hdd(s.t24)])


def arimax_fit(s, end, days=90):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    b = min(s.pos(end), s.n)
    a = max(b - days * 24, 0)
    m = SARIMAX(s.y[a:b], arimax_exog(s, a, b), order=(2, 0, 1), enforce_stationarity=True)
    return m.fit(disp=False, maxiter=200), a


def arimax_predict(fit, s, o):
    res, _ = fit
    a = max(o - 28 * 24, 0)
    r = res.apply(s.y[a:o], arimax_exog(s, a, o))       # same parameters, latest four weeks of data
    return np.clip(r.forecast(H, exog=arimax_exog(s, o, o + H)), 0, None)


# ---------- LSTM ----------
def lstm_arrays(s, o, scale):
    p = slice(o - H, o); f = slice(o, o + H)
    _, base = s.history(o)
    y = s.y[p] / scale
    ang = lambda q: 2 * np.pi * s.hour[q] / 24
    enc = np.column_stack([np.nan_to_num(y), np.isfinite(y), s.t[p] / 10, s.t24[p] / 10, np.sin(ang(p)), np.cos(ang(p)), s.free[p]])
    dec = np.column_stack([base / scale, s.t[f] / 10, s.t24[f] / 10, (s.t24[f] - s.t[p].mean()) / 10,
                           np.sin(ang(f)), np.cos(ang(f)), s.free[f], np.arange(H) / H])
    return enc.astype("float32"), dec.astype("float32")


def lstm_net():
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self, hidden=48):
            super().__init__()
            self.enc = nn.LSTM(7, hidden, batch_first=True)
            self.dec = nn.LSTM(8, hidden, batch_first=True)
            self.out = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, 1))

        def forward(self, e, d):
            _, state = self.enc(e)
            h, _ = self.dec(d, state)
            return d[..., 0] + self.out(h).squeeze(-1)     # correction to the 7-day same-hour mean
    return Net()


def lstm_fit(series, end, epochs=12, seed=1):
    import torch
    torch.manual_seed(seed); torch.set_num_threads(1)
    scale, E, D, Y = {}, [], [], []
    for s in series:
        stop = min(s.pos(end), s.n)
        if stop <= 14 * 24:
            continue
        scale[s.sid] = float(np.nanmean(s.y[:stop]))
        for o in range(14 * 24, stop - 24, 4):
            if s.usable(o) and np.isfinite(s.history(o)[1]).all():
                e, d = lstm_arrays(s, o, scale[s.sid])
                y = s.y[o:o + H] / scale[s.sid]
                y = np.where(np.arange(o, o + H) < stop, y, np.nan)
                E.append(e); D.append(d); Y.append(y.astype("float32"))
    E, D, Y = (torch.from_numpy(np.stack(a)) for a in (E, D, Y))
    net = lstm_net(); opt = torch.optim.Adam(net.parameters(), 3e-3, weight_decay=1e-5)
    steps = epochs * int(np.ceil(len(E) / 64))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=steps)
    net.train()
    for _ in range(epochs):
        for b in torch.randperm(len(E)).split(64):
            pred, y = net(E[b], D[b]), Y[b]
            ok = torch.isfinite(y)
            loss = (pred[ok] - y[ok]).abs().mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
    net.eval()
    return net, scale


def lstm_predict(fit, s, o):
    import torch
    net, scale = fit
    e, d = lstm_arrays(s, o, scale[s.sid])
    with torch.no_grad():
        return np.clip(net(torch.from_numpy(e)[None], torch.from_numpy(d)[None])[0].numpy() * scale[s.sid], 0, None)
