"""
SE2 - Smart HVAC for machine zones: predict each zone's temperature 15 min .. 12 h ahead, alert before
equipment limits are reached, detect cooling faults early and recommend the response that prevents an outage.

Quick start
    python SE2.py --csv DATASET.csv --fast --outdir out

Default modules (--modules forecast,anomaly,protect)
    forecast  one model per 15-min horizon (1..48) -> predicted temperature per zone, printed for the issue time
              (zone_forecast_now.csv), for every hold-out timestamp (zone_forecast_holdout.csv), with conformal
              intervals and alerts against the machine limits (equipment_alerts.csv)
    anomaly   healthy digital twin + residual / CUSUM detectors -> cooling faults found before they bite
    protect   physics heat-balance twin -> AC-failure scenarios: time to warning / critical limit, detection lead
              time, cheapest response that keeps the machines safe (protect_summary.csv, protect_responses.csv)
    Machine limits per zone: MACHINE_LIMITS (override with --limits 'WELDING=31/36').
    'prescriptive' (energy-cost / CO2 optimiser with an occupant comfort band) is optional and off by default.

What is new vs v1 (see CHANGES in the chat / README):
    * weather-forecast noise (no perfect-foresight leakage)           --weather-noise
    * conformal 90 % prediction intervals on every forecast            --alpha
    * rolling-origin cross-validation                                  --cv-folds
    * robust (uncertainty-aware) comfort constraint in the optimiser   --robust-z / --robust-cap
    * receding-horizon MPC vs open-loop under plant disturbance        --mpc
    * savings vs measured / replayed actual operation + rule baseline
    * 5 fault types x magnitudes, CUSUM detector, 15-min early warning  --sweep-mags / --warn-steps
    * neighbour-zone thermal coupling feature                          --no-coupling to disable
    * native-XGBoost SHAP explainability                               --no-explain to disable
    * Ridge / LightGBM baselines                                       --no-baselines to disable
    * tariff / carbon CSV hooks (replace the illustrative numbers)     --tariff-csv --carbon-csv --grid-ef
    * importable API for the Streamlit app: parse_args, run, live_fault_demo, forecast_fan
    * equipment protection (module 4): overheat risk + time-to-limit per zone, per-forecast "why"
      (local SHAP grouped into drivers), physics heat-balance twin and a cooling-fault response planner
"""
import argparse
import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import lsq_linear
from scipy.stats import norm
from xgboost import XGBRegressor, DMatrix
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:                                                  # optional extra baseline
    import lightgbm as lgb
except Exception:                                     # pragma: no cover
    lgb = None

ZONES = ["ASSEMBLY", "CONTROL", "ELECTRICAL", "MACHINING", "STORAGE", "WELDING"]
ZONE_IDS = {z: i for i, z in enumerate(ZONES)}      # label encoding used as the `zone_id` feature
ANY = "ANY"                                         # zone-agnostic placeholder name (see canon_view)
OUTDOOR = "Site Outdoor Air Drybulb Temperature [C]"
NBR = "NBR_T_mean"                                  # mean temperature of the OTHER zones (thermal coupling)
CAL = ["tod_sin", "tod_cos", "month_sin", "month_cos", "daytype_code"]
DT_H = 0.25  # hours per step
N_FITS = {"n": 0}                                   # counts trained models (MLOps footprint)
FAULT_KINDS = ["ramp", "step", "drift", "load_dep", "flatline"]
FAULT_DESC = {"ramp": "gradual loss of cooling capacity", "step": "sudden compressor / damper failure",
              "drift": "slow sensor drift", "load_dep": "capacity loss that only shows at high outdoor temp",
              "flatline": "temperature sensor stuck at last value"}


def progress(a, frac, msg=""):
    cb = getattr(a, "progress", None)
    if cb:
        cb(float(min(max(frac, 0.0), 1.0)), msg)


# ---------------------------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------------------------

def temp_col(z):
    return f"ZONE_{z} | Zone Mean Air Temperature [C]"


def clean_name(c):
    """XGBoost forbids [ ] < in feature names."""
    return c.replace("[", "(").replace("]", ")").replace("<", "lt").replace("|", "-")


def prepare(df):
    """Calendar features computed once for the whole frame."""
    d = df.copy().reset_index(drop=True)
    tod = (d["Hour"] % 24) + d["Minute"] / 60.0
    d["tod"] = tod
    d["tod_sin"] = np.sin(2 * np.pi * tod / 24)
    d["tod_cos"] = np.cos(2 * np.pi * tod / 24)
    d["month_sin"] = np.sin(2 * np.pi * d["Month"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["Month"] / 12)
    d["daytype_code"] = d["DayType"].astype("category").cat.codes.astype(float)
    return d


def split_masks(index, n):
    """Chronological 70/15/15 split defined on ORIGINAL row positions (consistent across horizons
    and across zones - the pooled global dataset repeats each position once per zone)."""
    a, b = int(n * 0.70), int(n * 0.85)
    idx = np.asarray(index)
    return idx < a, (idx >= a) & (idx < b), idx >= b


def mono_str(cols, mapping):
    return "(" + ",".join(str(mapping.get(c, 0)) for c in cols) + ")"


def fit_xgb(Xtr, ytr, Xva, yva, fast=False, mono=None):
    params = dict(n_estimators=2000, learning_rate=0.03, max_depth=6, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0, tree_method="hist",
                  early_stopping_rounds=50, random_state=42, n_jobs=-1)
    if fast:
        params.update(n_estimators=400, learning_rate=0.08, early_stopping_rounds=30)
    if mono:
        params["monotone_constraints"] = mono
    m = XGBRegressor(**params)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    N_FITS["n"] += 1
    return m


# ---- uncertainty: split-conformal prediction intervals ---------------------------------------

def conformal_q(y_val, pred_val, alpha):
    """Half-width q such that |y - pred| <= q with probability >= 1-alpha (split conformal)."""
    r = np.abs(np.asarray(y_val, float) - np.asarray(pred_val, float))
    if len(r) == 0:
        return float("nan")
    k = min(1.0, np.ceil((len(r) + 1) * (1 - alpha)) / len(r))
    return float(np.quantile(r, k))


def pi_stats(yt, pred, q, a):
    return {"PI_level_%": 100 * (1 - a.alpha),
            "PI_coverage_%": 100 * float(np.mean(np.abs(np.asarray(yt, float) - pred) <= q)),
            "PI_width_C": 2 * q}


# ---- baselines + explainability --------------------------------------------------------------

def baseline_preds(Xtr, ytr, Xte, a):
    """Ridge (always) and LightGBM (if installed) predictions on the test rows."""
    out = {}
    if not a.baselines:
        return out
    try:
        r = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xtr.values, np.asarray(ytr))
        out["ridge"] = r.predict(Xte.values)
    except Exception as e:                            # pragma: no cover
        print(f"  [baseline] ridge failed: {e}")
    if lgb is not None:
        try:
            g = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.06, num_leaves=63, subsample=0.8,
                                  colsample_bytree=0.8, verbose=-1, random_state=42, n_jobs=-1)
            g.fit(Xtr.values, np.asarray(ytr))
            out["lgbm"] = g.predict(Xte.values)
        except Exception as e:                        # pragma: no cover
            print(f"  [baseline] lightgbm failed: {e}")
    return out


def shap_importance(model, X, a, name, top=12, sample=2000):
    """Mean |SHAP| per feature using XGBoost's native TreeSHAP (no extra dependency)."""
    if not a.explain or len(X) == 0:
        return None
    try:
        feats = model.get_booster().feature_names
        Xs = X[feats]
        if len(Xs) > sample:
            Xs = Xs.sample(sample, random_state=0)
        contrib = model.get_booster().predict(DMatrix(Xs), pred_contribs=True)
        imp = pd.Series(np.abs(contrib[:, :-1]).mean(0), index=feats).sort_values(ascending=False)
        imp.rename("mean_abs_shap").to_csv(f"{a.outdir}/shap_{name}.csv")
        t = imp.head(top)[::-1]
        fig, ax = plt.subplots(figsize=(8, 0.4 * len(t) + 1.5))
        ax.barh(t.index, t.values, color="tab:blue")
        ax.set_xlabel("mean |SHAP value|"); ax.set_title(f"What drives the {name.replace('_', ' ')} model")
        plt.tight_layout(); plt.savefig(f"{a.outdir}/shap_{name}.png", dpi=120); plt.close()
        return imp
    except Exception as e:                            # pragma: no cover
        print(f"  [explain:{name}] skipped ({type(e).__name__}: {e})")
        return None


# ---------------------------------------------------------------------------------------------
# Zone-agnostic schema + pooling (the core of the global-model architecture)
# ---------------------------------------------------------------------------------------------

def nbr_series(df, zone):
    """Mean temperature of the other zones: captures heat flow between adjacent zones."""
    cols = [temp_col(z) for z in ZONES if z != zone and temp_col(z) in df.columns]
    return df[cols].mean(axis=1) if cols else None


def with_nbr(df, zone, a):
    if not getattr(a, "coupling", True):
        return df
    s = nbr_series(df, zone)
    if s is None:
        return df
    d = df.copy()
    d[NBR] = s.values
    return d


def canon_view(df, zone, coupling=True):
    """Zone-agnostic view of ONE zone: its columns are renamed  ZONE_<zone> | x -> ZONE_ANY | x  (same for
    PTAC_), other zones' columns are dropped (their mean temperature is kept as the NBR coupling feature).
    Every per-zone function can then run on any zone with zone="ANY", and the feature matrices have
    identical column names across zones - a prerequisite for pooling them into one global model."""
    zp, pp = f"ZONE_{zone} |", f"PTAC_{zone} |"
    keep, ren = [], {}
    for c in df.columns:
        if c.startswith(zp):
            keep.append(c); ren[c] = c.replace(zp, f"ZONE_{ANY} |", 1)
        elif c.startswith(pp):
            keep.append(c); ren[c] = c.replace(pp, f"PTAC_{ANY} |", 1)
        elif c.startswith(("ZONE_", "PTAC_")):
            continue                                  # another zone's column
        else:
            keep.append(c)                            # site-wide / calendar columns
    out = df[keep].rename(columns=ren)
    if coupling:
        s = nbr_series(df, zone)
        if s is not None:
            out[NBR] = s.values
    return out


def stack_frames(frames):
    """frames: [(zone, X, y)] built from canon_view data -> one long pooled dataset.
    Keeps only the columns common to all zones, adds the `zone_id` feature and returns
    (X, y, pos, zid): pos = original time position of every row (for the chronological split),
    zid = zone code of every row."""
    common = [c for c in frames[0][1].columns if all(c in f[1].columns for f in frames)]
    Xs, ys, ps, zs = [], [], [], []
    for z, X, y in frames:
        Xz = X[common].copy()
        Xz["zone_id"] = float(ZONE_IDS[z])
        Xs.append(Xz.reset_index(drop=True)); ys.append(pd.Series(np.asarray(y, dtype=float)))
        ps.append(np.asarray(X.index)); zs.append(np.full(len(X), ZONE_IDS[z]))
    return pd.concat(Xs, ignore_index=True), pd.concat(ys, ignore_index=True), np.concatenate(ps), np.concatenate(zs)


# ---------------------------------------------------------------------------------------------
# Column auto-detection (override from CLI if needed)
# ---------------------------------------------------------------------------------------------

def detect_setpoint(df, zone, override=None):
    if override:
        c = override.format(zone=zone)
        return c if c in df.columns else None
    cands = [c for c in df.columns
             if (c.startswith(f"ZONE_{zone} |") or c.startswith(f"PTAC_{zone} |")) and "setpoint" in c.lower()]
    cool = [c for c in cands if "cool" in c.lower()]
    return (cool or cands or [None])[0]


def detect_power_cols(df, zone, override=None):
    if override:
        cols = [p.strip().format(zone=zone) for p in override.split(";")]
        return [c for c in cols if c in df.columns]
    elec = [c for c in df.columns if c.startswith(f"PTAC_{zone} |") and "electricity" in c.lower()]
    rate = [c for c in elec if any(k in c.lower() for k in ("rate", "[w]", "[kw]"))]
    return rate or elec          # avoid double counting rate + energy columns


def detect_site_solar(df):
    return [c for c in df.columns if "solar" in c.lower() and not c.startswith(("ZONE_", "PTAC_"))][:2]


def detect_zone_loads(df, zone, exclude=()):
    """Internal heat gains: people, lights, equipment AND machine / process power (heat from machines)."""
    keys = ("people", "occupant", "lights", "lighting", "equipment", "solar", "machine", "weld", "process")
    return [c for c in df.columns
            if c.startswith(f"ZONE_{zone} |") and any(k in c.lower() for k in keys)
            and "temperature" not in c.lower() and "setpoint" not in c.lower() and c not in exclude][:6]


def to_kwh(series, col):
    """Convert an EnergyPlus-style column to kWh per 15-min step."""
    c = col.lower()
    if "[kwh]" in c:
        return series
    if "[j]" in c:
        return series / 3.6e6
    if "[kw]" in c:
        return series * DT_H
    return series / 1000.0 * DT_H        # assume W


# ---------------------------------------------------------------------------------------------
# Tariff / carbon  (defaults ILLUSTRATIVE - plug in the real ones with --tariff-csv / --carbon-csv / --grid-ef)
# ---------------------------------------------------------------------------------------------
_TABLES = {}


def _lookup(path, col, tod):
    """Step lookup of a (hour, <col>) CSV table at the given times of day."""
    if path not in _TABLES:
        _TABLES[path] = pd.read_csv(path).sort_values("hour").reset_index(drop=True)
    t = _TABLES[path]
    idx = np.searchsorted(t["hour"].values, np.asarray(tod), side="right") - 1
    return t[col].values[np.clip(idx, 0, None)].astype(float)


def tariff(tod, a):
    tod = np.asarray(tod)
    if getattr(a, "tariff_csv", None):                 # CSV columns: hour, price
        price = _lookup(a.tariff_csv, "price", tod)
        hi, lo = price.max(), price.min()
        peak = (price == hi) if hi > lo else np.zeros(len(tod), bool)
        off = (price == lo) if hi > lo else np.zeros(len(tod), bool)
        return price, peak, off
    price = np.full(len(tod), a.price_std, dtype=float)
    if a.offpeak_start > a.offpeak_end:
        off = (tod >= a.offpeak_start) | (tod < a.offpeak_end)
    else:
        off = (tod >= a.offpeak_start) & (tod < a.offpeak_end)
    peak = (tod >= a.peak_start) & (tod < a.peak_end)
    price[off] = a.price_off
    price[peak] = a.price_peak
    return price, peak, off


def carbon_factor(tod, a=None):
    """Grid emission factor, kgCO2/kWh. Priority: --grid-ef (flat) > --carbon-csv (hour, ef) > illustrative curve."""
    tod = np.asarray(tod)
    if a is not None and getattr(a, "grid_ef", None) is not None:
        return np.full(len(tod), float(a.grid_ef))
    if a is not None and getattr(a, "carbon_csv", None):
        return _lookup(a.carbon_csv, "ef", tod)
    ef = np.full(len(tod), 0.70)
    ef[(tod >= 10) & (tod < 16)] = 0.60
    ef[(tod >= 18) & (tod < 22)] = 0.85
    return ef


# ---------------------------------------------------------------------------------------------
# MODULE 2 - Multi-horizon forecast (up to 12 h) with conformal intervals, CV, baselines, coupling
# ---------------------------------------------------------------------------------------------

def weather_noise(n, h, sd0, seed):
    """Forecast-error model for 'known in advance' weather: sd grows with sqrt(lead time), capped at 3x."""
    if sd0 <= 0:
        return np.zeros(n)
    return np.random.default_rng(seed + h).normal(0.0, sd0 * min(3.0, np.sqrt(h * DT_H)), n)


def forecast_features(df, zone, h, site_solar, noise=0.0):
    """Features at time t (+ NOISY weather/calendar forecast for t+h) -> zone temp at t+h.
    noise = sd [C] of the 1-h-ahead weather-forecast error (0 = perfect foresight, i.e. the v1 behaviour)."""
    t = temp_col(zone)
    zone_cols = [c for c in df.columns if c.startswith(f"ZONE_{zone} |")]
    ptac_cols = [c for c in df.columns if c.startswith(f"PTAC_{zone} |")]
    X = df[CAL + [OUTDOOR] + zone_cols + ptac_cols].copy()
    T, out = df[t], df[OUTDOOR]
    for lag in (1, 2, 4, 8, 96):                       # 15m, 30m, 1h, 2h, 1 day
        X[f"T_lag{lag}"] = T.shift(lag)
    X["out_lag4"] = out.shift(4)
    X["T_diff1"] = T - T.shift(1)
    X["T_roll4"] = T.rolling(4).mean()
    X["T_roll16"] = T.rolling(16).mean()
    X["out_roll16"] = out.rolling(16).mean()
    X["out_minus_T"] = out - T
    if NBR in df.columns:                              # thermal coupling with neighbouring zones
        X["nbr_T"] = df[NBR]
        X["nbr_minus_T"] = df[NBR] - T
        X["nbr_lag4"] = df[NBR].shift(4)
    # drivers known in advance at the target time (calendar + weather forecast WITH forecast error)
    for c in CAL:
        X[f"fut_{c}"] = df[c].shift(-h)
    X["fut_out"] = out.shift(-h) + weather_noise(len(df), h, noise, 1000)
    X["fut_out_minus_T"] = X["fut_out"] - T
    for c in site_solar:
        rel = weather_noise(len(df), h, 0.05 * noise, 2000)
        X[f"fut_{c}"] = df[c].shift(-h) * (1.0 + rel)
    X = X.select_dtypes(include=[np.number])
    X.columns = [clean_name(c) for c in X.columns]
    return X, T.shift(-h)


def forecast_row(zone, scope, h, yt, pred, persist, extra=None):
    mae, pmae = mean_absolute_error(yt, pred), mean_absolute_error(yt, persist)
    row = {"zone": zone, "scope": scope, "horizon_steps": h, "horizon_h": h * DT_H, "MAE": mae,
           "RMSE": float(np.sqrt(mean_squared_error(yt, pred))), "R2": r2_score(yt, pred),
           "persistence_MAE": pmae, "skill_vs_persistence_%": 100 * (1 - mae / pmae) if pmae > 0 else np.nan}
    if extra:
        row.update(extra)
    return row


def explain_h(a):
    return min(a.horizon_list, key=lambda x: abs(x - 16))              # ~4 h ahead


KEY_H = (1, 4, 16, 48)          # 15 min, 1 h, 4 h, 12 h: baselines + console summaries (all horizons are still trained)


def run_forecast(df, zone, a, site_solar):
    """PER-ZONE: one model per (zone, horizon). Returns models, metric rows, conformal half-widths {h: q} and
    the hold-out predictions [DataFrame(scope, zone, row, h, pred)]."""
    n, t = len(df), temp_col(zone)
    T = df[t]
    models, rows, pi, preds = {}, [], {}, []
    for h in a.horizon_list:
        X, y = forecast_features(df, zone, h, site_solar, a.weather_noise)
        m = X.notna().all(axis=1) & y.notna()
        X, y = X[m], y[m]
        tr, va, te = split_masks(X.index, n)
        model = fit_xgb(X.loc[tr], y.loc[tr], X.loc[va], y.loc[va], a.fast)
        pred = model.predict(X.loc[te])
        q = conformal_q(y.loc[va].values, model.predict(X.loc[va]), a.alpha)
        persist = T.loc[X.index[te]].values
        extra = pi_stats(y.loc[te].values, pred, q, a)
        for nm, p in (baseline_preds(X.loc[tr], y.loc[tr], X.loc[te], a) if h in KEY_H else {}).items():
            extra[f"{nm}_MAE"] = mean_absolute_error(y.loc[te], p)
        rows.append(forecast_row(zone, "per-zone", h, y.loc[te], pred, persist, extra))
        preds.append(pd.DataFrame({"scope": "per-zone", "zone": zone, "row": X.index[te], "h": h, "pred": pred}))
        models[h] = (model, list(X.columns)); pi[h] = q
        if h == explain_h(a):
            shap_importance(model, X.loc[te], a, f"forecast_{zone.lower()}")
    return models, rows, pi, preds


def run_forecast_global(views, train_zones, report, n, a, site_solar):
    """GLOBAL: one model per horizon, trained on all zones pooled (zone_id is a feature)."""
    models, rows, pi, preds = {}, [], {}, []
    for h in a.horizon_list:
        frames = []
        for z in train_zones:
            X, y = forecast_features(views[z], ANY, h, site_solar, a.weather_noise)
            ok = X.notna().all(axis=1) & y.notna()
            frames.append((z, X[ok], y[ok]))
        Xg, yg, pos, zid = stack_frames(frames)
        tr, va, te = split_masks(pos, n)
        model = fit_xgb(Xg[tr], yg[tr], Xg[va], yg[va], a.fast)
        models[h] = (model, list(Xg.columns))
        Xt, yt, zt, pt = Xg[te], yg[te], zid[te], pos[te]
        pred = model.predict(Xt)
        bp = baseline_preds(Xg[tr], yg[tr], Xt, a) if h in KEY_H else {}
        keep = np.isin(zt, [ZONE_IDS[z] for z in report])
        preds.append(pd.DataFrame({"scope": "global", "zone": [ZONES[i] for i in zt[keep]], "row": pt[keep], "h": h, "pred": pred[keep]}))
        pv, yv, zv = model.predict(Xg[va]), yg[va].values, zid[va]
        pi[h] = {z: conformal_q(yv[zv == ZONE_IDS[z]], pv[zv == ZONE_IDS[z]], a.alpha) for z in train_zones}
        for z in report:
            s = zt == ZONE_IDS[z]
            if not s.any():
                continue
            persist = views[z][temp_col(ANY)].values[pt[s]]
            extra = pi_stats(yt[s], pred[s], pi[h][z], a)
            for nm, p in bp.items():
                extra[f"{nm}_MAE"] = mean_absolute_error(yt[s], p[s])
            rows.append(forecast_row(z, "global", h, yt[s], pred[s], persist, extra))
        if h == explain_h(a):
            shap_importance(model, Xt, a, "forecast_global")
    return models, rows, pi, preds


def run_forecast_cv(views, train_zones, report, n, a, site_solar):
    """Rolling-origin (expanding window) CV of the GLOBAL forecast model: k test blocks between 55 % and 100 %
    of the timeline, each predicted by a model trained only on the past (with an h-step gap)."""
    k = a.cv_folds
    hs = [h for h in (4, 16, 48) if h in a.horizon_list] or sorted({min(a.horizon_list), max(a.horizon_list)})
    w = (1 - 0.55) / k
    rows = []
    for h in hs:
        frames = []
        for z in train_zones:
            X, y = forecast_features(views[z], ANY, h, site_solar, a.weather_noise)
            ok = X.notna().all(axis=1) & y.notna()
            frames.append((z, X[ok], y[ok]))
        Xg, yg, pos, zid = stack_frames(frames)
        for f in range(k):
            t0, t1 = int((0.55 + f * w) * n), int((0.55 + (f + 1) * w) * n)
            end_tr = t0 - h
            va_lo = int(0.85 * end_tr)
            tr, va, te = pos < va_lo, (pos >= va_lo) & (pos < end_tr), (pos >= t0) & (pos < t1)
            if tr.sum() < 100 or va.sum() < 10 or te.sum() < 10:
                continue
            model = fit_xgb(Xg[tr], yg[tr], Xg[va], yg[va], a.fast)
            pred, yt, zt, pt = model.predict(Xg[te]), yg[te], zid[te], pos[te]
            for z in report:
                s = zt == ZONE_IDS[z]
                if s.any():
                    persist = views[z][temp_col(ANY)].values[pt[s]]
                    rows.append({"zone": z, "horizon_h": h * DT_H, "fold": f + 1, "n_test": int(s.sum()),
                                 "MAE": mean_absolute_error(yt[s], pred[s]),
                                 "persistence_MAE": mean_absolute_error(yt[s], persist)})
    return rows


def _fan_frame(df, bundle, zone, i0, a):
    """Rows around i0 (history for the lags, future for the targets) in the view the bundle's models expect.
    Live inference then touches ~250 rows instead of the whole file."""
    w = df.iloc[max(0, i0 - 200):min(len(df), i0 + max(bundle["forecast"]) + 1)]
    if bundle["mode"] == "global":
        return canon_view(w, zone, a.coupling), ANY, ZONE_IDS[zone]
    return with_nbr(w, zone, a), zone, None


def _fan_row(view, zc, zid, h, feats, i0, a, site_solar):
    X, _ = forecast_features(view, zc, h, site_solar, a.weather_noise)
    if zid is not None:
        X["zone_id"] = float(zid)
    return X.loc[[i0], feats]


def forecast_fan(df, bundle, zone, i0, a):
    """Inference-only: forecast fan (all horizons) issued at row position i0 using SAVED models.
    df must be the output of prepare(). Returns DataFrame[horizon_h, pred, lo, hi, actual]."""
    site_solar = detect_site_solar(df)
    view, zc, zid = _fan_frame(df, bundle, zone, i0, a)
    T = view[temp_col(zc)]
    rows = []
    for h, (model, feats) in sorted(bundle["forecast"].items()):
        row = _fan_row(view, zc, zid, h, feats, i0, a, site_solar)
        if not row.notna().all(axis=1).iloc[0]:
            continue
        p = float(model.predict(row)[0])
        pi = bundle.get("forecast_pi", {}).get(h, np.nan)
        q = pi.get(zone, np.nan) if isinstance(pi, dict) else pi
        rows.append({"horizon_h": h * DT_H, "pred": p, "lo": p - q, "hi": p + q, "actual": float(T.get(i0 + h, np.nan))})
    return pd.DataFrame(rows)


def plot_forecast(df, zone, models, rows, a, site_solar, label=None, zid=None, sfx="", pi=None):
    lab = label or zone
    n, t = len(df), temp_col(zone)
    S = max(models)
    tod, out = df["tod"].values, df[OUTDOOR].values
    start = int(n * 0.85)
    cand = [i for i in range(start, n - S - 2) if tod[i] == 6.0]    # forecast issued at 06:00 (morning start-up)
    if not cand:
        return
    i0 = max(cand, key=lambda i: out[i:i + S].max())               # hottest test day
    hs, preds, los, his = [], [], [], []
    for h, (model, feats) in sorted(models.items()):
        X, _ = forecast_features(df, zone, h, site_solar, a.weather_noise)
        if zid is not None:
            X["zone_id"] = float(zid)
        row = X.loc[[i0], feats]
        if row.notna().all(axis=1).iloc[0]:
            hs.append(h)
            p = float(model.predict(row)[0]); preds.append(p)
            q = pi.get(h, np.nan) if pi else np.nan
            los.append(p - q); his.append(p + q)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    hrs = np.arange(0, S + 1) * DT_H
    ax[0].plot(hrs, df[t].values[i0:i0 + S + 1], "k", lw=2, label="actual")
    ax[0].plot([0] + [h * DT_H for h in hs], [df[t].iat[i0]] + preds, "o-", color="tab:red",
               label="XGBoost forecast (issued 06:00)" + (" [global model]" if zid is not None else ""))
    if pi and not np.isnan(los).all():
        ax[0].fill_between([h * DT_H for h in hs], los, his, color="tab:red", alpha=0.15,
                           label=f"{100 * (1 - a.alpha):.0f}% conformal interval")
    warn, crit = limits_for(a, lab)[:2]
    ax[0].axhline(warn, color="orange", ls="--", label=f"equipment warning {warn:g} C")
    ax[0].axhline(crit, color="red", ls="--", label=f"equipment critical {crit:g} C")
    ax[0].set_xlabel("hours ahead of 06:00"); ax[0].set_ylabel("Zone temp [C]")
    ax[0].set_title(f"{lab}: {S * DT_H:.0f}-h forecast on hottest test day")
    a2 = ax[0].twinx(); a2.plot(hrs, out[i0:i0 + S + 1], "--", color="tab:orange", alpha=0.6); a2.set_ylabel("Outdoor [C]", color="tab:orange")
    ax[0].legend(loc="upper left")
    r = pd.DataFrame(rows)
    r = r[r["zone"] == lab]
    ax[1].plot(r["horizon_h"], r["MAE"], "o-", label="XGBoost")
    ax[1].plot(r["horizon_h"], r["persistence_MAE"], "s--", label="persistence baseline")
    if "ridge_MAE" in r:
        ax[1].plot(r["horizon_h"], r["ridge_MAE"], "^:", label="ridge baseline")
    if "lgbm_MAE" in r:
        ax[1].plot(r["horizon_h"], r["lgbm_MAE"], "v:", label="LightGBM")
    ax[1].set_xlabel("forecast horizon [h]"); ax[1].set_ylabel("MAE [C]"); ax[1].set_title("Hold-out error vs horizon"); ax[1].legend()
    plt.tight_layout(); plt.savefig(f"{a.outdir}/{lab.lower()}_forecast_12h{sfx}.png", dpi=120); plt.close()


def run_zero_shot(views, zones, n, a, site_solar):
    """Leave-one-zone-out: a global forecast model trained WITHOUT zone z (and without zone_id) is
    evaluated on z's hold-out period. Shows how the pooled model transfers to a zone it has never seen
    - the evidence that one global model can onboard new zones without retraining from scratch."""
    if len(zones) < 2:
        return []
    h = min(a.horizon_list, key=lambda x: abs(x - 16))              # ~4 h ahead
    frames = {}
    for z in zones:
        X, y = forecast_features(views[z], ANY, h, site_solar, a.weather_noise)
        ok = X.notna().all(axis=1) & y.notna()
        frames[z] = (X[ok], y[ok])
    common = [c for c in frames[zones[0]][0].columns if all(c in frames[o][0].columns for o in zones)]
    rows = []
    for z in zones:
        Xg, yg, pos, _ = stack_frames([(o, frames[o][0][common], frames[o][1]) for o in zones if o != z])
        Xg = Xg.drop(columns="zone_id")
        tr, va, _ = split_masks(pos, n)
        model = fit_xgb(Xg[tr], yg[tr], Xg[va], yg[va], a.fast)
        Xz, yz = frames[z]
        te = split_masks(Xz.index, n)[2]
        pred = model.predict(Xz[common][te])
        persist = views[z][temp_col(ANY)].values[np.asarray(Xz.index)[te]]
        rows.append(forecast_row(z, "zero-shot", h, yz[te], pred, persist))
    return rows


# ---------------------------------------------------------------------------------------------
# MODULE 1 - Prescriptive optimisation (robust, receding-horizon MPC)
# ---------------------------------------------------------------------------------------------

def dyn_matrix(T, Tm1, Tm3, out, sp, cal, exog, index=None):
    """State/control feature matrix shared by training and the batched roll-out."""
    T = np.asarray(T, dtype=float)
    N = len(T)
    bc = lambda v: np.array(np.broadcast_to(np.asarray(v, dtype=float), (N,)))
    Tm1, Tm3, out, sp = bc(Tm1), bc(Tm3), bc(out), bc(sp)
    cols = {"T": T, "dT1": T - Tm1, "dT3": T - Tm3, "out": out, "out_minus_T": out - T,
            "setpoint": sp, "gap": T - sp}
    for k, v in cal.items():
        cols[k] = bc(v)
    for k, v in exog.items():
        cols[k] = bc(v)
    return pd.DataFrame(cols, index=index)


def rollout(ctx, i0, sp_sched, hist=None, noise=None):
    """Batched recursive simulation. sp_sched: (N candidates, S steps). Returns temps (N,S+1), kWh (N,S).
    hist = [T_t, T_t-1, T_t-2, T_t-3] to start from a simulated state (MPC) instead of the recorded one;
    noise (S,) or (N,S) = additive plant disturbance per step (used to emulate model mismatch)."""
    N, S = sp_sched.shape
    if hist is None:
        h = [np.full(N, ctx["T"][i0 - k]) for k in range(4)]          # T_t, T_t-1, T_t-2, T_t-3
    else:
        h = [np.full(N, float(v)) for v in hist]
    nz = None if noise is None else np.broadcast_to(np.asarray(noise, float), (N, S))
    temps = np.zeros((N, S + 1)); temps[:, 0] = h[0]
    energy = np.zeros((N, S))
    for k in range(S):
        i = i0 + k
        Xd = dyn_matrix(h[0], h[1], h[3], ctx["out"][i], sp_sched[:, k],
                        {c: ctx["cal"][c][i] for c in CAL}, {nm: v[i] for nm, v in ctx["exog"].items()})[ctx["feats"]]
        energy[:, k] = np.clip(ctx["energy_fn"](Xd), 0, None)
        Tn = h[0] + ctx["dyn"].predict(Xd)
        if nz is not None:
            Tn = Tn + nz[:, k]
        h = [Tn, h[0], h[1], h[2]]
        temps[:, k + 1] = Tn
    return temps, energy


def build_candidates(tod, peak, off, a):
    """Constant baseline first, then night cooling x pre-cool window x peak relaxation (de-duplicated)."""
    S, base = len(tod), a.base_setpoint
    pre_opts = np.arange(a.sp_min, base + 1e-9, 0.5)
    peak_opts = np.arange(base, a.sp_max + 1e-9, 0.5)
    off_opts = sorted({base, max(a.sp_min, base - 1), max(a.sp_min, base - 2)}, reverse=True)
    pk0 = float(tod[peak].min()) if peak.any() else None
    scheds, params = [np.full(S, base)], [dict(u_offpeak=base, precool_h=0, u_precool=base, u_peak=base)]
    for u_off in off_opts:
        for pre_h in ((0, 1, 2, 3, 4) if pk0 is not None else (0,)):
            for u_pre in (pre_opts if pre_h > 0 else [base]):
                pre = (tod >= pk0 - pre_h) & (tod < pk0) if pre_h > 0 else np.zeros(S, bool)
                for u_peak in peak_opts:
                    sp = np.full(S, base)
                    sp[off] = u_off
                    sp[pre] = u_pre
                    sp[peak] = u_peak
                    scheds.append(sp)
                    params.append(dict(u_offpeak=u_off, precool_h=pre_h, u_precool=u_pre, u_peak=u_peak))
    arr = np.array(scheds)
    _, keep = np.unique(arr, axis=0, return_index=True)
    keep = np.sort(keep)                                 # index 0 (baseline) always survives
    return arr[keep], [params[i] for i in keep]


def rule_schedule(tod, peak, a):
    """Typical rule-based BMS strategy: pre-cool 1 h before the peak window, relax by 1 C during it."""
    sp = np.full(len(tod), a.base_setpoint)
    if peak.any():
        pk0 = float(tod[peak].min())
        sp[(tod >= pk0 - 1) & (tod < pk0)] = max(a.sp_min, a.base_setpoint - 1)
        sp[peak] = min(a.sp_max, a.base_setpoint + 1)
    return sp


def plan_window(ctx, i0, a, j=0, hist=None, with_rule=False):
    """Best schedule for steps j..S-1 of the day starting at row i0 (j=0: day-ahead plan, j>0: MPC re-plan).
    Comfort is a ROBUST constraint: the band is tightened by margin_k = min(cap, z * sigma * sqrt(k)),
    the 1-sigma random-walk growth of the dynamics-model error."""
    S = int(a.opt_hours / DT_H)
    tod = ctx["tod"][i0 + j:i0 + S]
    price, peak, off = tariff(tod, a)
    ef = carbon_factor(tod, a)
    scheds, params = build_candidates(tod, peak, off, a)
    temps, en = rollout(ctx, i0 + j, scheds, hist)
    cost, co2 = (en * price).sum(1), (en * ef).sum(1)
    marg = ctx["margin"][:len(tod)]
    lo = a.comfort_low + a.comfort_margin + marg
    hi = a.comfort_high - a.comfort_margin - marg
    viol = (np.clip(lo - temps[:, 1:], 0, None) + np.clip(temps[:, 1:] - hi, 0, None)).sum(1)
    obj = cost + a.carbon_price * co2
    # feasible = comfort not worse than baseline, and no "cheating" by ending the day hotter than baseline
    feas = (viol <= max(1e-9, viol[0])) & (temps[:, -1] <= temps[0, -1] + 0.3)
    k = int(np.argmin(np.where(feas, obj, np.inf)))
    out = dict(tod=tod, peak=peak, price=price, ef=ef, scheds=scheds, params=params, temps=temps, en=en,
               cost=cost, co2=co2, viol=viol, feas=feas, k=k, sp_opt=scheds[k])
    if with_rule:
        rsp = rule_schedule(tod, peak, a)
        rT, rE = rollout(ctx, i0 + j, rsp[None, :], hist)
        rviol = (np.clip(lo - rT[0, 1:], 0, None) + np.clip(rT[0, 1:] - hi, 0, None)).sum()
        out.update(sp_rule=rsp, T_rule=rT[0], E_rule=rE[0], cost_rule=float((rE[0] * price).sum()), viol_rule=float(rviol))
    return out


def optimise_day(ctx, i0, a):
    S = int(a.opt_hours / DT_H)
    p = plan_window(ctx, i0, a, 0, None, with_rule=True)
    k, temps, en = p["k"], p["temps"], p["en"]
    rep_T, rep_E = rollout(ctx, i0, ctx["sp"][i0:i0 + S][None, :])      # replay of what really happened
    em = ctx.get("E_meas")
    meas = float((em[i0:i0 + S] * p["price"]).sum()) if em is not None and not np.isnan(em[i0:i0 + S]).any() else np.nan
    return dict(i0=i0, tod=p["tod"], peak=p["peak"], price=p["price"], sp_base=p["scheds"][0], sp_opt=p["sp_opt"], params=p["params"][k],
                T_base=temps[0], T_opt=temps[k], E_base=en[0], E_opt=en[k],
                cost_base=p["cost"][0], cost_opt=p["cost"][k], co2_base=p["co2"][0], co2_opt=p["co2"][k],
                peak_kwh_base=en[0][p["peak"]].sum(), peak_kwh_opt=en[k][p["peak"]].sum(),
                kwh_base=en[0].sum(), kwh_opt=en[k].sum(), viol_base=p["viol"][0], viol_opt=p["viol"][k],
                cost_rule=p["cost_rule"], viol_rule=p["viol_rule"], T_rule=p["T_rule"],
                cost_replay=float((rep_E[0] * p["price"]).sum()), cost_measured=meas,
                replay_mae=float(np.abs(rep_T[0, 1:] - ctx["T"][i0 + 1:i0 + S + 1]).mean()),
                n_candidates=len(p["scheds"]), n_feasible=int(p["feas"].sum()))


def band_violation(T, a):
    """Degree-hours outside the HARD comfort band (no safety margin) and fraction of steps outside it."""
    v = np.clip(a.comfort_low - T, 0, None) + np.clip(T - a.comfort_high, 0, None)
    return float(v.sum() * DT_H), float((v > 0).mean())


def evaluate_mpc(ctx, days, a, sigma, lab):
    """Closed-loop test of receding-horizon MPC. The 'plant' is the dynamics model PLUS random disturbance
    (sd = sigma, optional persistent bias) so the planner's model is deliberately wrong - exactly the situation
    where re-planning with fresh state beats an open-loop day-ahead schedule."""
    S = int(a.opt_hours / DT_H)
    step = max(1, int(round(a.mpc_step_h / DT_H)))
    res, last = [], None
    for d_i, i0 in enumerate(days[:a.mpc_days]):
        rng = np.random.default_rng(7 + i0)
        noise = rng.normal(0.0, sigma, S) + rng.uniform(-1, 1) * sigma * a.mpc_bias
        price = tariff(ctx["tod"][i0:i0 + S], a)[0]
        base = np.full((1, S), a.base_setpoint)
        Tb, Eb = rollout(ctx, i0, base, noise=noise)
        ol = plan_window(ctx, i0, a, 0)["sp_opt"][None, :]
        To, Eo = rollout(ctx, i0, ol, noise=noise)
        traj = [ctx["T"][i0 - k] for k in (3, 2, 1, 0)]              # T_t-3 .. T_t
        E_m, sp_m, j = [], [], 0
        while j < S:
            hist = [traj[-1], traj[-2], traj[-3], traj[-4]]
            pw = plan_window(ctx, i0, a, j, hist)
            seg = min(step, S - j)
            Ts, Es = rollout(ctx, i0 + j, pw["sp_opt"][:seg][None, :], hist=hist, noise=noise[j:j + seg])
            traj += list(Ts[0, 1:]); E_m.append(Es[0]); sp_m.append(pw["sp_opt"][:seg]); j += seg
        Tm, Em = np.array(traj[3:]), np.concatenate(E_m)
        r = {}
        for nm, T, E in (("base", Tb[0], Eb[0]), ("openloop", To[0], Eo[0]), ("mpc", Tm, Em)):
            r[f"cost_{nm}"] = float((E * price).sum()); r[f"kwh_{nm}"] = float(E.sum())
            r[f"viol_degh_{nm}"], r[f"viol_frac_{nm}"] = band_violation(T[1:], a)
        res.append(r); last = (Tb[0], To[0], Tm, np.concatenate(sp_m), ol[0])
    if not res:
        return None
    m = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
    row = {"zone": lab, "days": len(res), "replan_every_h": a.mpc_step_h, "disturbance_sd_C": sigma, **m,
           "mpc_cost_saving_vs_base_%": 100 * (1 - m["cost_mpc"] / m["cost_base"]) if m["cost_base"] > 0 else np.nan,
           "openloop_cost_saving_vs_base_%": 100 * (1 - m["cost_openloop"] / m["cost_base"]) if m["cost_base"] > 0 else np.nan}
    hrs = np.arange(S + 1) * DT_H
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(hrs, last[0], color="gray", label="baseline (constant setpoint)")
    ax.plot(hrs, last[1], color="tab:orange", label="open-loop day-ahead plan")
    ax.plot(hrs, last[2], color="tab:green", lw=2, label=f"MPC (re-plan every {a.mpc_step_h:g} h)")
    ax.axhspan(a.comfort_low, a.comfort_high, color="green", alpha=0.08)
    ax.set_xlabel("hours from 00:00"); ax.set_ylabel("zone temp [C]")
    ax.set_title(f"{lab}: closed-loop test with model-mismatch disturbance (sd {sigma:.3f} C/step)")
    ax.legend(loc="upper left"); plt.tight_layout(); plt.savefig(f"{a.outdir}/{lab.lower()}_mpc.png", dpi=120); plt.close()
    print(f"  [mpc:{lab}] violation deg-h  base {row['viol_degh_base']:.2f} | open-loop {row['viol_degh_openloop']:.2f} | "
          f"MPC {row['viol_degh_mpc']:.2f};  cost saving MPC {row['mpc_cost_saving_vs_base_%']:.1f}% vs open-loop "
          f"{row['openloop_cost_saving_vs_base_%']:.1f}%")
    return row


def plot_prescriptive(best, zone, a, sfx=""):
    S = len(best["tod"]); hrs = np.arange(S) * DT_H
    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    shade = lambda x: x.fill_between(hrs, 0, 1, where=best["peak"], transform=x.get_xaxis_transform(), step="post", color="red", alpha=0.10)
    ax[0].step(hrs, best["sp_base"], where="post", label="baseline (constant)", color="gray")
    ax[0].step(hrs, best["sp_opt"], where="post", label="optimised schedule", color="tab:green", lw=2)
    ax[0].set_ylabel("Setpoint [C]"); ax[0].legend(loc="upper left"); shade(ax[0])
    ax[0].set_title(f"{zone}: prescriptive setpoint schedule (red = peak-price window)")
    ax[1].plot(np.arange(S + 1) * DT_H, best["T_base"], color="gray", label="baseline")
    ax[1].plot(np.arange(S + 1) * DT_H, best["T_rule"], color="tab:orange", ls="--", label="rule-based")
    ax[1].plot(np.arange(S + 1) * DT_H, best["T_opt"], color="tab:green", lw=2, label="optimised")
    ax[1].axhspan(a.comfort_low, a.comfort_high, color="green", alpha=0.08, label="comfort band")
    ax[1].set_ylabel("Predicted zone temp [C]"); ax[1].legend(loc="upper left"); shade(ax[1])
    w = DT_H * 0.4
    ax[2].bar(hrs - w / 2, best["E_base"], w, color="gray", label="baseline")
    ax[2].bar(hrs + w / 2, best["E_opt"], w, color="tab:green", label="optimised")
    ax[2].set_ylabel("HVAC kWh / 15 min"); ax[2].set_xlabel("hours from 00:00"); ax[2].legend(loc="upper left"); shade(ax[2])
    a2 = ax[2].twinx(); a2.step(hrs, best["price"], where="post", color="tab:red", alpha=0.6); a2.set_ylabel("price / kWh", color="tab:red")
    ax[2].set_xticks(range(0, int(a.opt_hours) + 1, 2))
    plt.tight_layout(); plt.savefig(f"{a.outdir}/{zone.lower()}_prescriptive{sfx}.png", dpi=120); plt.close()


def prescriptive_data(df, zone, a, zid=None, label=None):
    """Detect columns and build the dynamics / energy training data for one zone.
    zid is not None -> a constant `zone_id` feature is added (global model)."""
    lab, t = label or zone, temp_col(zone)
    sp_col = detect_setpoint(df, zone, a.setpoint_col)
    if sp_col is None:
        print(f"  [prescriptive:{lab}] no setpoint column found -> skipped (use --setpoint-col)"); return None
    sp = df[sp_col].astype(float)
    if sp.nunique() < 3:
        print(f"  [prescriptive:{lab}] setpoint '{sp_col}' is (almost) constant -> the model cannot learn its effect; skipped"); return None
    power_cols = detect_power_cols(df, zone, a.power_col)
    exog_cols = detect_site_solar(df) + detect_zone_loads(df, zone, exclude=[sp_col] + power_cols)
    print(f"  [prescriptive:{lab}] setpoint col : {sp_col}  (observed range {sp.min():.1f}-{sp.max():.1f} C)")
    print(f"  [prescriptive:{lab}] energy cols  : {power_cols if power_cols else 'NONE -> relative-energy proxy (savings in % only)'}")
    print(f"  [prescriptive:{lab}] exogenous    : {exog_cols}")
    if a.sp_min < sp.quantile(0.01) - 0.5 or a.sp_max > sp.quantile(0.99) + 0.5:
        print(f"  [prescriptive:{lab}] WARNING: candidate setpoints go beyond the range seen in the data; "
              "trees cannot extrapolate -> narrow --sp-min/--sp-max.")
    T, out = df[t].astype(float), df[OUTDOOR]
    cal = {c: df[c] for c in CAL}
    exog = {clean_name(c): df[c] for c in exog_cols}
    if zid is not None:
        exog["zone_id"] = pd.Series(float(zid), index=df.index)
    Xd = dyn_matrix(T, T.shift(1), T.shift(3), out, sp, cal, exog, index=df.index)
    y = T.shift(-1) - T                                     # model the change, much better for recursion
    E = sum(to_kwh(df[c], c) for c in power_cols) if power_cols else None
    m = Xd.notna().all(axis=1) & y.notna()
    if E is not None:
        m &= E.notna()
    return dict(zone=zone, label=lab, sp_col=sp_col, sp=sp, power_cols=power_cols, exog_cols=exog_cols, exog=exog,
                T=T, out=out, Xd=Xd[m], y=y[m], E=(E[m] if E is not None else None))


def fit_prescriptive(Xd, y, E, tr, va, te, a, tag="", zname=""):
    """Fit the dynamics model (+ energy model when E is given) on the masked rows.
    Returns dyn, power model, feature list and sigma = sd of the 1-step dT error on validation data."""
    feats = list(Xd.columns)
    # physics priors: higher setpoint / hotter outdoor -> warmer next step; bigger (T - setpoint) -> more cooling
    dyn = fit_xgb(Xd[tr], y[tr], Xd[va], y[va], a.fast,
                  mono_str(feats, {"setpoint": 1, "gap": -1, "out": 1, "out_minus_T": 1}))
    print(f"  [prescriptive{tag}] dynamics model 1-step dT MAE (test): {mean_absolute_error(y[te], dyn.predict(Xd[te])):.4f} C")
    sigma = float(np.std(np.asarray(y[va]) - dyn.predict(Xd[va])))
    Xp, Xm = Xd[te].copy(), Xd[te].copy()
    Xp["setpoint"] += 1; Xp["gap"] -= 1; Xm["setpoint"] -= 1; Xm["gap"] += 1
    sens = float((dyn.predict(Xp[feats]) - dyn.predict(Xm[feats])).mean() / 2)
    print(f"  [prescriptive{tag}] learned sensitivity: +1 C setpoint -> {sens:+.4f} C next-15-min temp change")
    if sens < 1e-3:
        print(f"  [prescriptive{tag}] WARNING: model sees almost no setpoint effect in this data - treat savings as indicative only.")
    shap_importance(dyn, Xd[te], a, "dynamics_" + (zname.lower() if zname else (tag.strip(":").lower() or "zone")))
    pw = None
    if E is not None:
        pw = fit_xgb(Xd[tr], E[tr], Xd[va], E[va], a.fast,
                     mono_str(feats, {"setpoint": -1, "gap": 1, "out": 1}))
        print(f"  [prescriptive{tag}] energy model R2 (test): {r2_score(E[te], pw.predict(Xd[te])):.3f}")
    return dyn, pw, feats, sigma


def evaluate_prescriptive(df, a, d, dyn, pw, feats, scope, sigma, sfx="", mpc_sink=None):
    """Optimise the hottest hold-out days for one zone with already-fitted models."""
    lab, n = d["label"], len(df)
    if pw is not None:
        energy_fn, basis = (lambda X: pw.predict(X)), "measured (XGBoost energy model)"
    else:
        energy_fn = lambda X: np.clip(X["out"] - X["setpoint"], 0, None) + 2 * np.clip(X["T"] - X["setpoint"], 0, None)
        basis = "relative proxy"
    T, out, sp = d["T"], d["out"], d["sp"]
    S = int(a.opt_hours / DT_H)
    margin = np.minimum(a.robust_cap, a.robust_z * sigma * np.sqrt(np.arange(1, S + 1)))
    ctx = dict(dyn=dyn, feats=feats, energy_fn=energy_fn, T=T.values, out=out.values, sp=sp.values, margin=margin,
               tod=df["tod"].values, cal={c: df[c].values for c in CAL}, exog={k: v.values for k, v in d["exog"].items()},
               E_meas=(d["E"].reindex(df.index).values if d["E"] is not None else None))
    tod, outv, start = df["tod"].values, out.values, int(n * 0.85)
    days = [i for i in range(max(start, 4), n - S - 2) if tod[i] == 0.0]
    days = sorted(days, key=lambda i: outv[i:i + 96].max(), reverse=True)[:a.opt_days]      # hottest test days
    if not days:
        print(f"  [prescriptive:{lab}] no full 24-h test day found"); return None
    res = [optimise_day(ctx, i, a) for i in days]
    best = max(res, key=lambda r: r["cost_base"] - r["cost_opt"])
    plot_prescriptive(best, lab, a, sfx)
    if a.mpc and mpc_sink is not None:
        mr = evaluate_mpc(ctx, days, a, sigma, lab)
        if mr:
            mr["scope"] = scope; mpc_sink.append(mr)

    mean = lambda k: float(np.nanmean([r[k] for r in res]))
    cb, co, cr, cp = mean("cost_base"), mean("cost_opt"), mean("cost_rule"), mean("cost_replay")
    cm = mean("cost_measured") if not np.isnan([r["cost_measured"] for r in res]).all() else np.nan
    pct = lambda ref: 100 * (ref - co) / ref if ref and ref > 0 else np.nan
    row = {"zone": lab, "scope": scope, "days_evaluated": len(res), "energy_basis": basis,
           "kWh_base/day": mean("kwh_base"), "kWh_opt/day": mean("kwh_opt"),
           "peak_kWh_base/day": mean("peak_kwh_base"), "peak_kWh_opt/day": mean("peak_kwh_opt"),
           "cost_base/day": cb, "cost_opt/day": co, "cost_saving_%": pct(cb),
           "cost_rule_based/day": cr, "saving_vs_rule_%": pct(cr),
           "cost_actual_replay/day": cp, "saving_vs_actual_replay_%": pct(cp),
           "cost_actual_measured/day": cm, "opt_vs_measured_%": pct(cm),
           "CO2_base_kg/day": mean("co2_base"), "CO2_opt_kg/day": mean("co2_opt"),
           "comfort_violation_base": mean("viol_base"), "comfort_violation_opt": mean("viol_opt"),
           "comfort_violation_rule": mean("viol_rule"),
           "dyn_sigma_C": sigma, "robust_margin_max_C": float(margin.max()),
           "roll-out_replay_MAE_C": mean("replay_mae"),
           "best_schedule": str(best["params"])}
    print(f"  [prescriptive:{lab}] {len(res)} hot days: cost {cb:.2f} -> {co:.2f}/day ({row['cost_saving_%']:.1f}% saving; "
          f"{row['saving_vs_rule_%']:.1f}% vs rule-based), peak kWh {row['peak_kWh_base/day']:.1f} -> {row['peak_kWh_opt/day']:.1f}, "
          f"24-h roll-out MAE vs reality {row['roll-out_replay_MAE_C']:.2f} C")
    return row


def run_prescriptive(df, zone, a, mpc_sink=None):
    """PER-ZONE: dynamics + energy model for this zone only."""
    d = prescriptive_data(df, zone, a)
    if d is None:
        return None, None
    tr, va, te = split_masks(d["Xd"].index, len(df))
    dyn, pw, feats, sigma = fit_prescriptive(d["Xd"], d["y"], d["E"], tr, va, te, a, zname=zone)
    row = evaluate_prescriptive(df, a, d, dyn, pw, feats, "per-zone", sigma, mpc_sink=mpc_sink)
    if row is None:
        return None, None
    return row, dict(dyn=dyn, power=pw, feats=feats, sigma=sigma, setpoint_col=d["sp_col"], power_cols=d["power_cols"], exog_cols=d["exog_cols"])


def run_prescriptive_global(views, train_zones, report, n, a, mpc_sink=None):
    """GLOBAL: ONE dynamics model + ONE energy model for all zones (zone_id feature)."""
    data = {}
    for z in train_zones:
        d = prescriptive_data(views[z], ANY, a, zid=ZONE_IDS[z], label=z)
        if d is None:
            continue
        if d["E"] is None:
            print(f"  [prescriptive:{z}] no power columns -> excluded from the global model (use --power-col or --scope per-zone)")
            continue
        data[z] = d
    if not data:
        return [], None
    Xg, yg, pos, zid = stack_frames([(z, d["Xd"], d["y"]) for z, d in data.items()])
    Eg = pd.concat([pd.Series(np.asarray(d["E"], dtype=float)) for d in data.values()], ignore_index=True)
    tr, va, te = split_masks(pos, n)
    print(f"  [prescriptive:GLOBAL] one dynamics + one energy model on {len(Xg):,} pooled rows from {len(data)} zones")
    dyn, pw, feats, sigma = fit_prescriptive(Xg, yg, Eg, tr, va, te, a, tag=":GLOBAL")
    rows = []
    for z in report:
        if z in data:
            r = evaluate_prescriptive(views[z], a, data[z], dyn, pw, feats, "global", sigma, sfx="_global", mpc_sink=mpc_sink)
            if r:
                rows.append(r)
    return rows, dict(dyn=dyn, power=pw, feats=feats, sigma=sigma, zones=list(data))


# ---------------------------------------------------------------------------------------------
# MODULE 3 - Predictive maintenance: residual-based anomaly detection (rolling mean + CUSUM + early warning)
# ---------------------------------------------------------------------------------------------

def twin_features(df, sp_col, exog_cols):
    """Commands + weather + calendar ONLY - no zone-temperature history, so the twin cannot follow a fault."""
    out = df[OUTDOOR]
    X = df[CAL].copy()
    X[OUTDOOR] = out
    for w in (4, 12, 24, 48):
        X[f"out_roll{w}"] = out.rolling(w, min_periods=1).mean()
    X["out_lag4"] = out.shift(4).fillna(out)
    if sp_col:
        X["setpoint"] = df[sp_col]
        X["setpoint_roll8"] = df[sp_col].rolling(8, min_periods=1).mean()
    for c in exog_cols:
        X[c] = df[c]
        X[f"{c}_roll8"] = df[c].rolling(8, min_periods=1).mean()
    X.columns = [clean_name(c) for c in X.columns]
    return X


def inject_fault(n, onset, ramp=24, hold=72, magnitude=2.0):
    """Gradual loss of cooling capacity (refrigerant leak / failing compressor / stuck damper): +magnitude C."""
    off = np.zeros(n)
    r_end = min(onset + ramp, n)
    off[onset:r_end] = np.linspace(0, magnitude, r_end - onset)
    off[r_end:min(r_end + hold, n)] = magnitude
    return off


def fault_offset(kind, n, onset, magnitude, out_arr, y_arr):
    """Additive error on the measured zone temperature for 5 realistic fault types."""
    if kind == "ramp":
        return inject_fault(n, onset, magnitude=magnitude)
    off = np.zeros(n)
    if kind == "step":                                   # sudden compressor / damper failure
        off[onset:onset + 96] = magnitude
    elif kind == "drift":                                # sensor drift: slow linear creep, then holds
        L = min(96, n - onset)
        off[onset:onset + L] = np.linspace(0, magnitude, L)
        off[onset + L:onset + L + 48] = magnitude
    elif kind == "load_dep":                             # only bites when it is hot outside
        w = np.clip((out_arr - 24.0) / 6.0, 0, 1)
        off[onset:onset + 144] = magnitude * w[onset:onset + 144]
    elif kind == "flatline":                             # sensor stuck at last good value
        seg = slice(onset, min(onset + 96, n))
        off[seg] = y_arr[onset - 1] - y_arr[seg]
    return off


def segments(flag):
    """Contiguous True runs of a boolean array -> [(start_pos, end_pos)]."""
    f = np.concatenate([[False], flag, [False]]).astype(int)
    d = np.diff(f)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def cusum_stat(r, k):
    """Two-sided CUSUM statistic max(S+, S-) of residuals r with allowance k."""
    sp = sn = 0.0
    out = np.empty(len(r))
    for i, v in enumerate(r):
        sp = max(0.0, sp + v - k); sn = max(0.0, sn - v - k)
        out[i] = sp if sp > sn else sn
    return out


def anomaly_data(df, zone, a):
    """Twin features X and target y (actual zone temperature) for one zone."""
    sp_col = detect_setpoint(df, zone, a.setpoint_col)
    power_cols = detect_power_cols(df, zone, a.power_col)
    exog_cols = (detect_site_solar(df) + detect_zone_loads(df, zone, exclude=[c for c in [sp_col] + power_cols if c]))
    X = twin_features(df, sp_col, exog_cols)
    y = df[temp_col(zone)].astype(float)
    m = X.notna().all(axis=1) & y.notna()
    return X[m], y[m]


def plot_sweep(rows, zone, a, sfx):
    r = pd.DataFrame(rows)
    kinds = [k for k in FAULT_KINDS if k in set(r["fault"])]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for k in kinds:
        s = r[(r["fault"] == k)].sort_values("magnitude_C")
        ax[0].plot(s["magnitude_C"], s["delay_rolling_h"], "o-", label=k)
        ax[1].plot(s["magnitude_C"], s["delay_cusum_h"], "o-", label=k)
    for x, t in zip(ax, ("rolling-mean detector", "CUSUM detector")):
        x.set_xlabel("fault magnitude [C]"); x.set_ylabel("detection delay [h]  (missing point = not detected)")
        x.set_title(f"{zone}: {t}"); x.legend()
    plt.tight_layout(); plt.savefig(f"{a.outdir}/{zone.lower()}_anomaly_sweep{sfx}.png", dpi=120); plt.close()


def analyse_anomaly(df, a, X, y, exp, label, sfx="", scope="per-zone"):
    """Residual analysis for one zone given the twin's expected temperature `exp` (Series on X.index).
    The alarm threshold is calibrated PER ZONE on that zone's healthy validation residuals, so a single
    global twin still gets zone-appropriate sensitivity. Two detectors run side by side:
    rolling-mean residual (robust, interpretable) and CUSUM (faster on small persistent shifts), plus a
    15-min early warning that extrapolates the residual trend."""
    n, zone = len(df), label
    tr, va, te = split_masks(X.index, n)
    res = y - exp
    W = max(2, int(a.anom_hours / DT_H))
    mu = res[va].median()
    rm = (res - mu).rolling(W).mean()
    thr = max(a.anom_min_dev, 1.25 * float(np.nanquantile(np.abs(rm[va]), 0.995)))
    # CUSUM calibrated on healthy validation data (zero false alarms on val by construction)
    r0 = (res - mu).values
    sig = float(np.nanstd(r0[va]))
    k_c = a.cusum_k * sig
    i0v = int(np.where(va)[0][0])
    st_h = cusum_stat(r0[i0v:], k_c)
    h_c = max(1.25 * float(st_h[:int(va.sum())].max()), 1e-6)
    healthy_c = float((st_h[te[i0v:]] > h_c).mean())
    print(f"  [anomaly:{zone}] twin MAE (test) {mean_absolute_error(y[te], exp[te]):.3f} C | alarm if |{a.anom_hours:.0f}-h mean residual| > {thr:.2f} C | CUSUM h={h_c:.2f}")

    idx_te = X.index[te]
    healthy_alarm = float((rm[te].abs() > thr).mean())
    cands = [i for i in idx_te[int(len(idx_te) * 0.3):] if df["tod"].iat[i] == 6.0]
    onset = int(cands[0]) if cands else int(idx_te[len(idx_te) // 3])
    out_full, y_full = df[OUTDOOR].values, y.reindex(range(n)).ffill().bfill().values

    def run_fault(kind, mag):
        off = pd.Series(fault_offset(kind, n, onset, mag, out_full, y_full), index=range(n)).loc[X.index]
        y_f = y + off
        r_f = (y_f - exp) - mu
        rm_f = r_f.rolling(W).mean()
        flag = (rm_f.abs() > thr).values & te
        fc = np.zeros(len(X), bool)
        fc[i0v:] = cusum_stat(r_f.values[i0v:], k_c) > h_c
        fc &= te
        slope = rm_f.diff(4) / 4.0
        fw = ((rm_f + slope * a.warn_steps).abs() > thr).values & te
        first = lambda f: next((int(i) for i in X.index[f] if i >= onset), None)
        return y_f, rm_f, flag, fc, fw, first(flag), first(fc), first(fw)

    y_f, rm_f, flag, flag_c, flag_w, first, first_c, first_w = run_fault("ramp", a.fault_magnitude)
    delay = (first - onset) * DT_H if first is not None else np.nan
    delay_c = (first_c - onset) * DT_H if first_c is not None else np.nan
    lead = (first - first_w) * DT_H if (first is not None and first_w is not None and first_w <= first) else np.nan
    peak_resid = float(rm_f[te].abs().max())

    events = []
    pos = np.where(te)[0]
    for s, e in segments(flag[pos[0]:pos[-1] + 1]):
        seg = rm_f.iloc[pos[0] + s: pos[0] + e + 1]
        pk = seg.loc[seg.abs().idxmax()]
        events.append({"zone": zone, "scope": scope, "start_idx": int(seg.index[0]), "end_idx": int(seg.index[-1]),
                       "duration_h": (e - s + 1) * DT_H, "peak_dev_C": round(float(pk), 2),
                       "severity": "CRITICAL" if abs(pk) > 2 * thr else "WARNING",
                       "diagnosis_hint": ("warmer than twin: loss of cooling capacity (compressor / refrigerant leak / stuck damper)"
                                          if pk > 0 else "colder than twin: overcooling (stuck-open valve/damper, sensor drift)")})
    print(f"  [anomaly:{zone}] healthy false-alarm {100 * healthy_alarm:.2f}% (CUSUM {100 * healthy_c:.2f}%) | injected +{a.fault_magnitude:.1f} C ramp: "
          + (f"DETECTED {delay:.2f} h after onset" if first is not None else "NOT detected")
          + (f" | CUSUM {delay_c:.2f} h" if first_c is not None else " | CUSUM missed")
          + (f" | early warning {lead:.2f} h before alarm" if not np.isnan(lead) else ""))

    # ----- fault-type x magnitude sweep -----
    sweep = []
    if a.sweep_list:
        for kind in FAULT_KINDS:
            for mag in (a.sweep_list if kind != "flatline" else [0.0]):
                _, _, f1, f2, f3, d1, d2, d3 = run_fault(kind, mag)
                sweep.append({"zone": zone, "scope": scope, "fault": kind, "magnitude_C": mag,
                              "detected_rolling": d1 is not None, "delay_rolling_h": (d1 - onset) * DT_H if d1 is not None else np.nan,
                              "detected_cusum": d2 is not None, "delay_cusum_h": (d2 - onset) * DT_H if d2 is not None else np.nan,
                              "warn_lead_h": (d1 - d3) * DT_H if (d1 is not None and d3 is not None and d3 <= d1) else np.nan})
        plot_sweep(sweep, zone, a, sfx)

    # ----- plot -----
    lo, hi = max(X.index[0], onset - 192), min(X.index[-1], onset + 480)
    sel = (X.index >= lo) & (X.index <= hi)
    xs = X.index[sel] - onset
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax[0].plot(xs * DT_H, y_f[sel], color="tab:red", label="actual (with injected fault)")
    ax[0].plot(xs * DT_H, exp[sel], color="tab:blue", alpha=0.8, label="healthy digital twin (expected)")
    ax[0].set_ylabel("Zone temp [C]"); ax[0].legend(loc="upper left"); ax[0].set_title(f"{zone}: AI fault detection on residuals")
    ax[1].plot(xs * DT_H, rm_f[sel], color="k", label=f"{a.anom_hours:.0f}-h rolling residual")
    ax[1].axhline(thr, color="orange", ls="--", label="alarm threshold"); ax[1].axhline(-thr, color="orange", ls="--")
    ax[1].fill_between(xs * DT_H, 0, 1, where=flag_w[sel], transform=ax[1].get_xaxis_transform(), color="gold", alpha=0.35, label="EARLY WARNING")
    ax[1].fill_between(xs * DT_H, 0, 1, where=flag[sel], transform=ax[1].get_xaxis_transform(), color="red", alpha=0.2, label="ALARM")
    for x in ax:
        x.axvline(0, color="red", ls=":")
    ax[1].set_ylabel("residual [C]"); ax[1].set_xlabel("hours since fault onset"); ax[1].legend(loc="upper left")
    plt.tight_layout(); plt.savefig(f"{a.outdir}/{zone.lower()}_anomaly{sfx}.png", dpi=120); plt.close()

    summary = {"zone": zone, "scope": scope, "twin_MAE_C": mean_absolute_error(y[te], exp[te]), "alarm_threshold_C": thr,
               "healthy_false_alarm_%": 100 * healthy_alarm, "injected_fault_C": a.fault_magnitude,
               "detected": first is not None, "detection_delay_h": delay, "peak_residual_C": peak_resid,
               "cusum_detected": first_c is not None, "cusum_delay_h": delay_c, "cusum_false_alarm_%": 100 * healthy_c,
               "early_warning_lead_h": lead}
    return summary, events, dict(threshold=thr, mu=float(mu), window=W, cusum_k=float(k_c), cusum_h=float(h_c)), sweep


def run_anomaly(df, zone, a):
    """PER-ZONE: one healthy twin per zone."""
    X, y = anomaly_data(df, zone, a)
    tr, va, te = split_masks(X.index, len(df))
    twin = fit_xgb(X[tr], y[tr], X[va], y[va], a.fast)
    exp = pd.Series(twin.predict(X), index=X.index)
    shap_importance(twin, X[te], a, f"twin_{zone.lower()}")
    summary, events, info, sweep = analyse_anomaly(df, a, X, y, exp, zone)
    return summary, events, dict(twin=twin, features=list(X.columns), **info), sweep


def run_anomaly_global(views, train_zones, report, n, a):
    """GLOBAL: ONE healthy twin for all zones (zone_id feature); thresholds stay per zone."""
    frames = {z: anomaly_data(views[z], ANY, a) for z in train_zones}
    Xg, yg, pos, zid = stack_frames([(z, X, y) for z, (X, y) in frames.items()])
    tr, va, te = split_masks(pos, n)
    twin = fit_xgb(Xg[tr], yg[tr], Xg[va], yg[va], a.fast)
    feats = list(Xg.columns)
    shap_importance(twin, Xg[te], a, "twin_global")
    print(f"  [anomaly:GLOBAL] one healthy twin on {len(Xg):,} pooled rows from {len(frames)} zones")
    summaries, events, per_zone, sweeps = [], [], {}, []
    for z in report:
        X, y = frames[z]
        Xz = X.copy(); Xz["zone_id"] = float(ZONE_IDS[z])
        exp = pd.Series(twin.predict(Xz[feats]), index=X.index)
        s, ev, info, sw = analyse_anomaly(views[z], a, X, y, exp, z, sfx="_global", scope="global")
        summaries.append(s); events += ev; per_zone[z] = info; sweeps += sw
    return summaries, events, dict(twin=twin, features=feats, zones=per_zone), sweeps


def live_fault_demo(df, bundle, zone, a, kind="ramp", magnitude=2.0, onset_pos=None, offset=None):
    """Inference-only fault injection on SAVED models (for the live demo). df = prepare(raw csv).
    offset (length len(df)) replaces the synthetic fault profile, e.g. the physics twin's cooling-fault response.
    Returns (DataFrame[pos, hours, actual, expected, residual, thr, alarm, alarm_cusum, warning], info dict)."""
    n = len(df)
    if bundle["mode"] == "global":
        X, y = anomaly_data(canon_view(df, zone, a.coupling), ANY, a)
        meta = bundle["anomaly"]; info = meta["zones"][zone]
        Xz = X.copy(); Xz["zone_id"] = float(ZONE_IDS[zone])
        exp = pd.Series(meta["twin"].predict(Xz[meta["features"]]), index=X.index)
    else:
        X, y = anomaly_data(df, zone, a)
        info = meta = bundle["anomaly"]
        exp = pd.Series(meta["twin"].predict(X[meta["features"]]), index=X.index)
    tr, va, te = split_masks(X.index, n)
    if onset_pos is None:
        cands = [i for i in X.index[te][int(te.sum() * 0.3):] if df["tod"].iat[i] == 6.0]
        onset_pos = int(cands[0]) if cands else int(X.index[te][te.sum() // 3])
    out_full, y_full = df[OUTDOOR].values, y.reindex(range(n)).ffill().bfill().values
    if offset is None:
        offset = fault_offset(kind, n, onset_pos, magnitude, out_full, y_full)
    off = pd.Series(offset, index=range(n)).loc[X.index]
    y_f = y + off
    r_f = (y_f - exp) - info["mu"]
    rm = r_f.rolling(info["window"]).mean()
    thr = info["threshold"]
    slope = rm.diff(4) / 4.0
    ok = np.asarray((X.index >= onset_pos - 192) & (X.index <= onset_pos + 480))
    out = pd.DataFrame({"pos": X.index, "hours": (X.index - onset_pos) * DT_H, "actual": y_f.values, "expected": exp.values,
                        "residual": rm.values, "thr": thr, "alarm": (rm.abs() > thr).values,
                        "warning": ((rm + slope * a.warn_steps).abs() > thr).values})[ok].reset_index(drop=True)
    out["alarm_cusum"] = cusum_stat(r_f.values[ok], info["cusum_k"]) > info["cusum_h"]
    after = out[(out["hours"] >= 0)]
    d = lambda c: float(after.loc[after[c], "hours"].min()) if after[c].any() else np.nan
    return out.reset_index(drop=True), dict(onset=onset_pos, delay_rolling_h=d("alarm"), delay_cusum_h=d("alarm_cusum"), first_warning_h=d("warning"))


# ---------------------------------------------------------------------------------------------
# MODULE 4 - Equipment protection: overheat risk, per-forecast "why", physics twin + fault response
# ---------------------------------------------------------------------------------------------

# Equipment temperature limits [C] per zone: (WARNING, CRITICAL, what they protect). Defaults follow common
# equipment ratings - confirm against your machines' datasheets and override with --limits.
MACHINE_LIMITS = {
    "CONTROL":    (27.0, 32.0, "PLCs, HMIs, servers (ASHRAE A1: recommended <= 27 C, allowable <= 32 C)"),
    "ELECTRICAL": (30.0, 35.0, "drives, switchgear, UPS (typically rated for 40 C ambient; UPS batteries age fast when hot)"),
    "MACHINING":  (28.0, 32.0, "CNC machines (thermal growth costs precision; spindle / drive cabinets)"),
    "ASSEMBLY":   (28.0, 32.0, "assembly tools, conveyors, test benches"),
    "WELDING":    (30.0, 35.0, "welding power sources (duty cycle rated at 40 C) and operator heat stress"),
    "STORAGE":    (30.0, 35.0, "stored materials, adhesives, battery packs"),
}
ALERT_P = 0.5      # alert when P(T > limit) >= ALERT_P; WATCH when P(T > warning) >= 0.1


def limits_for(a, zone):
    return a.limits.get(zone, (28.0, 32.0))


def _crossing(hours, temps, limit):
    """First time [h] the piecewise-linear path (hours, temps) goes above limit; NaN if it never does."""
    above = np.asarray(temps) > limit
    if not above.any():
        return np.nan
    k = int(np.argmax(above))
    if k == 0:
        return float(hours[0])
    h0, h1, t0, t1 = hours[k - 1], hours[k], temps[k - 1], temps[k]
    return float(h0 + (limit - t0) / (t1 - t0) * (h1 - h0))


def alert_level(p_warn, p_crit):
    return ("CRITICAL" if p_crit >= ALERT_P else "WARNING" if p_warn >= ALERT_P
            else "WATCH" if p_warn >= 0.1 else "OK")


SEVERITY = {"OK": 0, "WATCH": 1, "WARNING": 2, "CRITICAL": 3}


def overheat_risk(fan, t_now, limits, alpha):
    """Equipment-protection view of a forecast fan. The conformal half-width is read as a two-sided normal
    (1-alpha) interval (sd = q / z_(1-alpha/2)) to get P(T > warning) and P(T > critical) at every horizon.
    Adds p_warning, p_critical, status to the fan; the summary holds the worst status, the peak and when the
    forecast first crosses each limit (linear between horizons, starting from the temperature now)."""
    warn, crit = limits[0], limits[1]
    sd = ((fan["hi"] - fan["pred"]) / norm.ppf(1 - alpha / 2)).clip(lower=1e-6)
    f = fan.copy()
    f["p_warning"] = norm.sf((warn - f["pred"]) / sd)
    f["p_critical"] = norm.sf((crit - f["pred"]) / sd)
    f["status"] = [alert_level(w, c) for w, c in zip(f["p_warning"], f["p_critical"])]
    hrs, path = np.r_[0.0, f["horizon_h"]], np.r_[t_now, f["pred"]]
    worst = max(f["status"], key=SEVERITY.get, default="OK")
    if t_now > crit:
        worst = "CRITICAL"
    elif t_now > warn and SEVERITY[worst] < 2:
        worst = "WARNING"
    k = int(f["pred"].values.argmax()) if len(f) else 0
    return f, dict(status=worst, t_now=float(t_now), peak=float(f["pred"].max()), peak_at_h=float(f["horizon_h"].iat[k]) if len(f) else np.nan,
                   p_warning=float(f["p_warning"].max()), p_critical=float(f["p_critical"].max()),
                   warning_in_h=_crossing(hrs, path, warn), critical_in_h=_crossing(hrs, path, crit))


WHY_GROUPS = (("Machine / equipment heat", ("equipment", "machine", "weld", "process")),
              ("Lighting heat", ("lights", "lighting")),
              ("People in the zone", ("people", "occupant")),
              ("AC unit activity", ("packaged terminal", "ptac")),
              ("Humidity", ("humidity",)),
              ("Neighbouring zones", ("nbr",)),
              ("Outdoor weather (forecast)", ("outdoor", "out_", "solar")),
              ("Recent zone temperature", ("mean air temperature", "t_lag", "t_diff", "t_roll")),
              ("Time of day / calendar", ("tod", "month", "daytype")),
              ("Zone type", ("zone_id",)))


def why_group(feature):
    f = feature.lower()
    return next((g for g, keys in WHY_GROUPS if any(k in f for k in keys)), "Other")


def forecast_why(df, bundle, zone, i0, h, a):
    """Local explanation of ONE forecast (issued at row i0, h steps ahead): exact TreeSHAP contributions of the
    saved model, summed into human-readable driver groups. Returns (prediction, model average, Series[group -> C])."""
    model, feats = bundle["forecast"][h]
    view, zc, zid = _fan_frame(df, bundle, zone, i0, a)
    row = _fan_row(view, zc, zid, h, feats, i0, a, detect_site_solar(df))
    best = getattr(model, "best_iteration", None)
    kw = {"iteration_range": (0, best + 1)} if best is not None else {}
    c = model.get_booster().predict(DMatrix(row), pred_contribs=True, **kw)[0]
    s = pd.Series(c[:-1], index=feats).groupby(why_group).sum()
    return float(c.sum()), float(c[-1]), s.reindex(s.abs().sort_values(ascending=False).index)


def _kw(df, cols, rows=slice(None)):
    """Sum of power columns (W unless the name says kW) over the given rows, in kW."""
    tot = np.zeros(len(df.index[rows]))
    for c in cols:
        tot += df[c].values[rows].astype(float) / (1.0 if "[kw]" in c.lower() else 1000.0)
    return tot


def fit_thermal_twin(df, zone):
    """Grey-box heat balance of one zone per 15-min step, fitted on the training period (first 70 %):
        dT = k_out (T_out - T) + k_nbr (T_nbr - T) + k_gain * internal heat [kW] - k_cool * AC cooling [kW] + c
    with every k >= 0 (physics signs). The AC is a thermostat at the learned setpoint whose capacity is the
    largest cooling rate seen in training. Unlike the tree models it extrapolates to temperatures never
    observed, which is what a cooling-failure scenario needs. None if the zone has no cooling data."""
    t = temp_col(zone)
    heat = [c for c in df.columns if c.startswith(f"ZONE_{zone} |") and "heating rate" in c.lower()]
    machine = [c for c in heat if any(k in c.lower() for k in ("equipment", "machine", "weld", "process"))]
    cool = [c for c in df.columns if c.startswith(f"PTAC_{zone} |") and "cooling rate" in c.lower()]
    if t not in df.columns or not cool:
        return None
    n, tr = len(df), int(len(df) * 0.70)
    T = df[t].values.astype(float)
    nb = nbr_series(df, zone)
    nb = T if nb is None else nb.values
    q_m, q_c = _kw(df, machine), _kw(df, cool)
    gain = q_m + _kw(df, [c for c in heat if c not in machine])
    X = np.c_[df[OUTDOOR].values - T, nb - T, gain, -q_c, np.ones(n)][:-1]
    y = np.diff(T)
    ok = (np.arange(n - 1) < tr) & np.isfinite(X).all(axis=1) & np.isfinite(y)
    k = lsq_linear(X[ok], y[ok], bounds=([0, 0, 0, 0, -np.inf], [np.inf] * 5)).x
    cap = float(np.nanmax(q_c[:tr]))
    on = q_c[:tr] > 0.05 * cap
    sp = float(np.median(T[:tr][on])) if on.any() else float(np.nanpercentile(T[:tr], 99))
    return dict(zone=zone, k_out=k[0], k_nbr=k[1], k_gain=k[2], k_cool=k[3], c=k[4], setpoint=sp, cap_kw=cap,
                machine_cols=machine, other_cols=[c for c in heat if c not in machine],
                machine_max_kw=float(np.nanmax(q_m[:tr])) if machine else 0.0)


def simulate_thermal(tw, df, i0, steps, cap_frac=1.0, machine_mult=1.0, extra_cool_kw=0.0):
    """Closed-loop roll-out of the physics twin from the recorded state at row i0, using the recorded weather,
    neighbour temperatures and machine schedule. Scenario / action knobs are scalars or per-step arrays:
    cap_frac = share of the AC capacity still working, machine_mult = machine heat multiplier (slow-down),
    extra_cool_kw = backup cooling added to the thermostat's capacity. Returns temperatures (steps + 1,)."""
    steps = min(steps, len(df) - i0 - 1)
    s = slice(i0, i0 + steps)
    out = df[OUTDOOR].values[s]
    nb = nbr_series(df, tw["zone"])
    nb = df[temp_col(tw["zone"])].values[s] if nb is None else nb.values[s]
    q_m, q_o = _kw(df, tw["machine_cols"], s), _kw(df, tw["other_cols"], s)
    cap = np.broadcast_to(cap_frac, (steps,)) * tw["cap_kw"] + np.broadcast_to(extra_cool_kw, (steps,))
    mm = np.broadcast_to(machine_mult, (steps,))
    T = np.empty(steps + 1)
    T[0] = df[temp_col(tw["zone"])].iat[i0]
    for j in range(steps):
        free = (T[j] + tw["k_out"] * (out[j] - T[j]) + tw["k_nbr"] * (nb[j] - T[j])
                + tw["k_gain"] * (mm[j] * q_m[j] + q_o[j]) + tw["c"])
        need = max(0.0, (free - tw["setpoint"]) / tw["k_cool"]) if tw["k_cool"] > 0 else 0.0
        T[j + 1] = free - tw["k_cool"] * min(need, cap[j])
    return T


def thermal_validation(tw, df, steps=48, every=8):
    """12-h closed-loop roll-outs started every 2 h of the hold-out period: MAE vs reality and vs persistence."""
    T, n = df[temp_col(tw["zone"])].values, len(df)
    starts = range(int(n * 0.85), n - steps - 1, every)
    err = [np.abs(simulate_thermal(tw, df, i, steps)[1:] - T[i + 1:i + steps + 1]).mean() for i in starts]
    pers = [np.abs(T[i] - T[i + 1:i + steps + 1]).mean() for i in starts]
    return dict(zone=tw["zone"], twin_12h_MAE=float(np.mean(err)), persistence_12h_MAE=float(np.mean(pers)), starts=len(err))


# name, machine heat multiplier, backup cooling on/off - each applied from the alarm until the repair
RESPONSES = (("No action", 1.0, 0.0),
             ("Backup cooling unit", 1.0, 1.0),
             ("Slow machines to 75 %", 0.75, 0.0),
             ("Slow machines to 50 %", 0.5, 0.0),
             ("Pause machines", 0.0, 0.0),
             ("Backup cooling + machines at 75 %", 0.75, 1.0))


def plan_response(tw, df, onset, act_step, limit, cap_frac=0.0, repair_h=4.0, steps=48, backup_frac=0.5,
                  outage_cost_h=0.0, production_cost_h=0.0, backup_cost_h=0.0, warn_limit=None, warning_cost_h=0.0):
    """Cooling fault from row `onset`: the AC keeps cap_frac of its capacity until it is repaired after repair_h.
    Every response starts at step act_step (when the detector alarms; None = never detected) and lasts until
    the repair. Paths are reported as recorded temperature + (scenario - healthy twin), so the twin's own bias
    cancels. Cost = hours above the CRITICAL limit (`limit`) x outage cost + hours above the warning limit x
    equipment-stress cost + full-production hours lost (slow-down weighted by the recorded machine schedule)
    x production value + backup-unit hours x its cost.
    Returns (DataFrame one row per response, {response: temperature path}, hours since onset)."""
    steps = min(steps, len(df) - onset - 1)
    k = np.arange(steps)
    fault = k < int(round(repair_h / DT_H))
    acting = fault & (k >= act_step) if act_step is not None else np.zeros(steps, bool)
    cap = np.where(fault, cap_frac, 1.0)
    base = df[temp_col(tw["zone"])].values[onset:onset + steps + 1] - simulate_thermal(tw, df, onset, steps)
    share = _kw(df, tw["machine_cols"], slice(onset, onset + steps)) / max(tw["machine_max_kw"], 1e-9)
    hrs = np.arange(steps + 1) * DT_H
    rows, paths = [], {}
    for name, mm, bk in RESPONSES:          # never alarmed (act_step None) -> every response equals "No action"
        mult = np.where(acting, mm, 1.0)
        xc = np.where(acting & (bk > 0), backup_frac * tw["cap_kw"], 0.0)
        T = base + simulate_thermal(tw, df, onset, steps, cap, mult, xc)
        over_h = float((T[1:] > limit).sum() * DT_H)
        warn_h = float((T[1:] > warn_limit).sum() * DT_H) if warn_limit is not None else 0.0
        lost_h = float(((1 - mult) * share).sum() * DT_H)
        backup_h = float((xc > 0).sum() * DT_H)
        rows.append({"response": name, "peak_C": float(T.max()), "critical_reached_after_h": _crossing(hrs, T, limit),
                     "hours_above_critical": over_h, "hours_above_warning": warn_h,
                     "production_hours_lost": lost_h, "backup_hours": backup_h,
                     "outage_cost": over_h * outage_cost_h, "stress_cost": warn_h * warning_cost_h,
                     "production_cost": lost_h * production_cost_h, "backup_cost": backup_h * backup_cost_h})
        paths[name] = T
    out = pd.DataFrame(rows)
    out["total_cost"] = out[["outage_cost", "stress_cost", "production_cost", "backup_cost"]].sum(axis=1)
    out["recommended"] = False
    out.loc[out.sort_values(["total_cost", "hours_above_critical"], kind="stable").index[0], "recommended"] = True
    return out, paths, hrs


def stamp(df, i):
    r = df.iloc[i]
    return f"{str(r['DayType'])[:3]} {int(r['Day']):02d}/{int(r['Month']):02d} {int(r['Hour']):02d}:{int(r['Minute']):02d}"


def issue_row(df, a):
    """Row the 'live' forecast is issued at: --issue-at 'MM-DD HH:MM', else the latest row that still has the
    next 12 h of weather in the file (in production that weather comes from a forecast service)."""
    last = len(df) - 1 - max(a.horizon_list)
    if not a.issue_at:
        return last
    try:
        md, hm = a.issue_at.split()
        (mo, d), (hh, mm) = map(int, md.split("-")), map(int, hm.split(":"))
        m = (df["Month"] == mo) & (df["Day"] == d) & (df["Hour"] == hh) & (df["Minute"] == mm)
        return min(int(df.index[m][0]), last)
    except (ValueError, IndexError):
        print(f"NOTE: --issue-at '{a.issue_at}' not found (format 'MM-DD HH:MM') -> using the latest time")
        return last


def zone_forecast_now(df, bundles, zones, i0, a):
    """Forecast issued at row i0 for every zone and horizon (15 min .. 12 h) checked against the machine limits.
    Zones that are not OK get their main drivers (local SHAP at the peak horizon).
    Returns (long DataFrame zone x horizon, DataFrame one summary row per zone)."""
    rows, summ = [], []
    for z in zones:
        b = bundles.get(z)
        if b is None or "forecast" not in b:
            continue
        fan = forecast_fan(df, b, z, i0, a)
        if fan.empty:
            continue
        lim = limits_for(a, z)
        f, s = overheat_risk(fan, df[temp_col(z)].iat[i0], lim, a.alpha)
        f.insert(0, "zone", z)
        f.insert(1, "time", [stamp(df, i0 + int(round(h / DT_H))) for h in f["horizon_h"]])
        f["warning_C"], f["critical_C"] = lim[0], lim[1]
        drivers = ""
        if s["status"] != "OK":
            _, _, why = forecast_why(df, b, z, i0, int(round(s["peak_at_h"] / DT_H)), a)
            drivers = ", ".join(f"{g} {v:+.2f} C" for g, v in why.head(3).items())
        rows.append(f)
        summ.append({"zone": z, "issued_at": stamp(df, i0), **s, "warning_C": lim[0], "critical_C": lim[1], "main_drivers": drivers})
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), pd.DataFrame(summ)


MARK = {"OK": "", "WATCH": "~", "WARNING": "!", "CRITICAL": "!!"}


def print_zone_forecast(long, summ):
    zs = list(summ["zone"])
    print(f"\n=== ZONE TEMPERATURE FORECAST issued {summ['issued_at'].iat[0]} - predicted temp [C] every 15 min for 12 h ===")
    print("    (~ = WATCH: >=10 % chance above warning   ! = WARNING   !! = CRITICAL)")
    print(f"{'ahead':>6}  {'time':<16}" + "".join(f"{z:>13}" for z in zs))
    for h, g in long.groupby("horizon_h", sort=True):
        g = g.set_index("zone")
        cells = "".join((f"{g.at[z, 'pred']:10.2f} {MARK[g.at[z, 'status']]:<2}" if z in g.index else f"{'-':>13}") for z in zs)
        print(f"{h:5.2f}h  {g['time'].iat[0]:<16}{cells}")
    print(f"{'limits':>6}  {'warning/critical':<16}" + "".join(f"{f'{w:g}/{c:g}':>13}" for w, c in zip(summ["warning_C"], summ["critical_C"])))
    print("\n=== EQUIPMENT ALERTS ===")
    for _, s in summ.iterrows():
        g = long[long["zone"] == s["zone"]].set_index("horizon_h")["pred"]
        at = lambda h: f"{g.get(h, np.nan):.1f} C in {h:g} h"
        when = lambda t: "not within 12 h" if np.isnan(t) else f"in {t:.2f} h"
        print(f"  [{s['status']:>8}] {s['zone']:<10} now {s['t_now']:.1f} C | predicted {at(1.0)}, {at(4.0)}, {at(12.0)} | "
              f"peak {s['peak']:.1f} C at +{s['peak_at_h']:g} h | warning {s['warning_C']:g} C {when(s['warning_in_h'])}, "
              f"critical {s['critical_C']:g} C {when(s['critical_in_h'])} | P(>warning) {100 * s['p_warning']:.0f} %"
              + (f"\n{'':13}drivers: {s['main_drivers']}" if s["main_drivers"] else ""))


def holdout_forecast_table(df, preds, a):
    """One row per (zone, hold-out timestamp): predicted temperature for every horizon (T+15min .. T+720min) plus
    the alert the forecast would have raised at that moment (point forecast vs the zone's machine limits)."""
    L = pd.concat(preds, ignore_index=True)
    w = L.pivot_table(index=["scope", "zone", "row"], columns="h", values="pred").sort_index(axis=1)
    hrs = np.asarray(w.columns, float) * DT_H
    P = w.values
    w.columns = [f"T+{int(h)* 15}min" for h in w.columns]
    w = w.reset_index()
    lim = np.array([limits_for(a, z)[:2] for z in w["zone"]], float)
    first = lambda th: np.where((P >= th[:, None]).any(1), hrs[(P >= th[:, None]).argmax(1)], np.nan)
    stamp_cols = df.loc[w["row"], ["Month", "Day", "Hour", "Minute", "DayType"]].reset_index(drop=True)
    t_now = [df[temp_col(z)].iat[r] for z, r in zip(w["zone"], w["row"])]
    w = pd.concat([w[["scope", "zone", "row"]], stamp_cols, pd.Series(t_now, name="T_now"), w.drop(columns=["scope", "zone", "row"])], axis=1)
    w["peak_12h"] = np.nanmax(P, axis=1)
    w["warning_C"], w["critical_C"] = lim[:, 0], lim[:, 1]
    w["first_warning_in_h"], w["first_critical_in_h"] = first(lim[:, 0]), first(lim[:, 1])
    w["alert"] = np.where(w["first_critical_in_h"].notna(), "CRITICAL", np.where(w["first_warning_in_h"].notna(), "WARNING", "OK"))
    return w.round(3)


def protect_starts(df, tw, hour, k, steps=48):
    """Hold-out weekdays with the fault at `hour`; the k with the most heat load in the next 12 h (worst cases)."""
    n, tod = len(df), df["tod"].values
    cand = [i for i in range(int(n * 0.85), n - steps - 1)
            if tod[i] == hour and df["DayType"].iat[i] not in ("Saturday", "Sunday")]
    load = lambda i: _kw(df, tw["machine_cols"] + tw["other_cols"], slice(i, i + steps)).sum()
    return sorted(sorted(cand, key=load, reverse=True)[:k])


def plot_protect(zone, hrs, paths, warn, crit, detect_h, repair_h, a, title):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for name, T in paths.items():
        ax.plot(hrs, T, lw=2.5 if name == "No action" else 1.5, color="black" if name == "No action" else None, label=name)
    ax.axhline(warn, color="orange", ls="--", label=f"warning {warn:g} C")
    ax.axhline(crit, color="red", ls="--", label=f"critical {crit:g} C")
    ax.axvspan(0, repair_h, color="gray", alpha=0.08, label="AC fault (until repair)")
    if np.isfinite(detect_h):
        ax.axvline(detect_h, color="tab:purple", ls=":", lw=2, label=f"fault detected (+{detect_h:g} h)")
    ax.set_xlabel("hours since cooling fault"); ax.set_ylabel("zone temp [C]"); ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8); plt.tight_layout()
    plt.savefig(f"{a.outdir}/{zone.lower()}_protect.png", dpi=120); plt.close()


def run_protect(df, zone, a, bundle=None):
    """Outage prevention for one zone. Physics twin -> AC fault (capacity --fault-capacity until --repair-h) on the
    busiest hold-out weekdays -> when the warning / critical limits are reached with no action, when the
    anomaly twin in `bundle` raises the alarm (no detector -> act at the warning limit), the lead time that
    leaves, and the response that keeps the equipment safe at the lowest total cost.
    Returns (summary row, response rows averaged over the days)."""
    warn, crit = limits_for(a, zone)[:2]
    tw = fit_thermal_twin(df, zone)
    if tw is None:
        print(f"  [protect:{zone}] no AC cooling-rate column -> skipped")
        return None, []
    val = thermal_validation(tw, df)
    starts = protect_starts(df, tw, a.protect_hour, a.protect_days)
    if not starts:
        print(f"  [protect:{zone}] no hold-out weekday at {a.protect_hour:g} h -> skipped")
        return None, []
    T, n = df[temp_col(zone)].values, len(df)
    days, resp, worst = [], [], None
    for on in starts:
        steps = min(48, n - on - 1)
        cap = np.where(np.arange(steps) < int(round(a.repair_h / DT_H)), a.fault_capacity, 1.0)
        dev = simulate_thermal(tw, df, on, steps, cap) - simulate_thermal(tw, df, on, steps)
        det = np.nan
        if bundle is not None and "anomaly" in bundle:
            off = np.zeros(n)
            off[on:on + steps + 1] = dev
            _, info = live_fault_demo(df, bundle, zone, a, onset_pos=on, offset=off)
            hits = [v for v in (info["delay_rolling_h"], info["delay_cusum_h"]) if np.isfinite(v) and v <= steps * DT_H]
            det = min(hits) if hits else np.nan
        hrs = np.arange(steps + 1) * DT_H
        path = T[on:on + steps + 1] + dev
        t_w, t_c = _crossing(hrs, path, warn), _crossing(hrs, path, crit)
        act = det if np.isfinite(det) else t_w
        r, paths, _ = plan_response(tw, df, on, int(np.ceil(act / DT_H)) if np.isfinite(act) else None, crit,
                                    a.fault_capacity, a.repair_h, steps, a.backup_frac, a.outage_cost,
                                    a.production_cost, a.backup_cost, warn, a.warning_cost)
        resp.append(r)
        days.append({"peak_C": path.max(), "warning_h": t_w, "critical_h": t_c, "detect_h": det,
                     "lead_to_warning_h": t_w - det, "lead_to_critical_h": t_c - det})
        if worst is None or path.max() > worst[0]:
            worst = (path.max(), on, paths, hrs, det)
    R = pd.concat(resp, ignore_index=True)
    agg = (R.groupby("response", sort=False)[["peak_C", "hours_above_warning", "hours_above_critical",
                                              "production_hours_lost", "backup_hours", "total_cost"]].mean().reset_index())
    best = agg.sort_values(["total_cost", "hours_above_critical"], kind="stable").iloc[0]
    none = agg.iloc[0]
    D = pd.DataFrame(days)
    pk, on, paths, hrs, det = worst
    plot_protect(zone, hrs, paths, warn, crit, det, a.repair_h, a,
                 f"{zone}: AC at {100 * a.fault_capacity:.0f} % from {stamp(df, on)} (worst of {len(D)} busy weekdays)")
    summary = {"zone": zone, "protects": MACHINE_LIMITS.get(zone, (0, 0, ""))[2], "warning_C": warn, "critical_C": crit,
               "twin_12h_MAE_C": val["twin_12h_MAE"], "persistence_12h_MAE_C": val["persistence_12h_MAE"],
               "fault_AC_capacity_%": 100 * a.fault_capacity, "repair_h": a.repair_h, "days": len(D),
               "peak_no_action_C": D["peak_C"].mean(), "time_to_warning_h": D["warning_h"].median(),
               "time_to_critical_h": D["critical_h"].median(), "days_reaching_critical": int(D["critical_h"].notna().sum()),
               "detected_after_h": D["detect_h"].median(), "lead_to_warning_h": D["lead_to_warning_h"].median(),
               "lead_to_critical_h": D["lead_to_critical_h"].median(),
               "recommended_response": best["response"] if none["total_cost"] > 0 else "No action needed",
               "peak_with_response_C": best["peak_C"], "cost_no_action/day": none["total_cost"],
               "cost_with_response/day": best["total_cost"]}
    agg.insert(0, "zone", zone)
    agg["recommended"] = agg["response"] == best["response"]
    f = lambda v, txt: txt if pd.isna(v) else f"{v:.2f} h"
    print(f"  [protect:{zone}] physics twin 12-h MAE {val['twin_12h_MAE']:.2f} C (persistence {val['persistence_12h_MAE']:.2f} C) | "
          f"AC at {100 * a.fault_capacity:.0f} % for {a.repair_h:g} h, {len(D)} busy weekdays: peak {summary['peak_no_action_C']:.1f} C, "
          f"warning {warn:g} C reached after {f(summary['time_to_warning_h'], 'never')}, "
          f"critical {crit:g} C after {f(summary['time_to_critical_h'], 'never')}")
    print(f"  [protect:{zone}] fault detected after {f(summary['detected_after_h'], 'n/a (too small to matter)')} | "
          f"lead time before warning {f(summary['lead_to_warning_h'], 'n/a')}, before critical {f(summary['lead_to_critical_h'], 'n/a')} | "
          f"RECOMMENDED: {summary['recommended_response']} "
          f"(peak {best['peak_C']:.1f} C, cost {best['total_cost']:,.0f} vs {none['total_cost']:,.0f} with no action)")
    return summary, agg.to_dict("records")



# ---------------------------------------------------------------------------------------------
# CLI / pipeline
# ---------------------------------------------------------------------------------------------

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="DATASET.csv")
    ap.add_argument("--zone", default="ALL", help="|".join(ZONES) + "|ALL  (with --scope global: zones to report; model always trains on all)")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--modules", default="forecast,anomaly,protect",
                    help="forecast, anomaly, protect (outage prevention); 'prescriptive' = optional energy-cost optimiser "
                         "(needs a setpoint column, not part of the outage-prevention goal)")
    ap.add_argument("--scope", default="global", choices=["global", "per-zone", "both"],
                    help="global = one pooled model per task with zone_id feature (default); per-zone = one model per zone; both = benchmark")
    ap.add_argument("--zero-shot", action="store_true", dest="zero_shot",
                    help="leave-one-zone-out forecast test (how well the global model transfers to an unseen zone)")
    ap.add_argument("--fast", action="store_true", help="fewer trees / faster learning rate (demo mode)")
    ap.add_argument("--horizons", default="1-48", help="forecast horizons in 15-min steps, list and/or ranges (1-48 = every 15 min up to 12 h)")
    ap.add_argument("--issue-at", default=None, dest="issue_at",
                    help="'MM-DD HH:MM' the zone forecast + alerts are issued at (default: latest time with 12 h of weather in the file)")
    # equipment protection
    ap.add_argument("--limits", default="", dest="limit_overrides",
                    help="override machine limits, e.g. 'WELDING=31/36,CONTROL=26/30' (warning/critical C); defaults in MACHINE_LIMITS")
    ap.add_argument("--fault-capacity", type=float, default=0.0, dest="fault_capacity",
                    help="protect: share of AC cooling capacity left during the simulated fault (0 = total AC failure)")
    ap.add_argument("--repair-h", type=float, default=4.0, dest="repair_h", help="protect: hours until the AC is repaired")
    ap.add_argument("--protect-days", type=int, default=5, dest="protect_days", help="protect: busiest hold-out weekdays to test")
    ap.add_argument("--protect-hour", type=float, default=10.0, dest="protect_hour", help="protect: time of day the fault starts")
    ap.add_argument("--backup-frac", type=float, default=0.5, dest="backup_frac", help="protect: backup cooling unit size as a share of the zone's AC")
    ap.add_argument("--outage-cost", type=float, default=50000, dest="outage_cost", help="cost per hour above the CRITICAL limit (equipment trip / outage)")
    ap.add_argument("--warning-cost", type=float, default=5000, dest="warning_cost", help="cost per hour above the WARNING limit (equipment stress / derating)")
    ap.add_argument("--production-cost", type=float, default=10000, dest="production_cost", help="value of one hour of full production in the zone")
    ap.add_argument("--backup-cost", type=float, default=1500, dest="backup_cost", help="cost per hour of running a backup cooling unit")
    # forecast robustness / uncertainty
    ap.add_argument("--weather-noise", type=float, default=1.0, dest="weather_noise",
                    help="sd [C] of 1-h-ahead weather-forecast error fed to the model (0 = perfect foresight, the v1 behaviour)")
    ap.add_argument("--alpha", type=float, default=0.10, help="conformal miscoverage: 0.10 -> 90%% prediction intervals")
    ap.add_argument("--cv-folds", type=int, default=0, dest="cv_folds", help="rolling-origin CV folds for the global forecast (0 = off)")
    ap.add_argument("--no-coupling", action="store_false", dest="coupling", help="drop the neighbour-zone temperature feature")
    ap.add_argument("--no-baselines", action="store_false", dest="baselines", help="skip Ridge / LightGBM baseline models")
    ap.add_argument("--no-explain", action="store_false", dest="explain", help="skip SHAP importance plots")
    # optional energy-cost optimiser (module 'prescriptive'): occupant comfort band, setpoints, tariff, MPC
    ap.add_argument("--comfort-low", type=float, default=22.0, dest="comfort_low")
    ap.add_argument("--comfort-high", type=float, default=26.0, dest="comfort_high")
    ap.add_argument("--comfort-margin", type=float, default=0.3, dest="comfort_margin", help="safety margin inside the band [C]")
    ap.add_argument("--base-setpoint", type=float, default=24.0, dest="base_setpoint")
    ap.add_argument("--sp-min", type=float, default=22.0, dest="sp_min")
    ap.add_argument("--sp-max", type=float, default=26.0, dest="sp_max")
    # tariff (illustrative defaults) + hooks for the real ones
    ap.add_argument("--peak-start", type=float, default=14.0, dest="peak_start")
    ap.add_argument("--peak-end", type=float, default=18.0, dest="peak_end")
    ap.add_argument("--offpeak-start", type=float, default=22.0, dest="offpeak_start")
    ap.add_argument("--offpeak-end", type=float, default=6.0, dest="offpeak_end")
    ap.add_argument("--price-peak", type=float, default=0.20, dest="price_peak")
    ap.add_argument("--price-std", type=float, default=0.12, dest="price_std")
    ap.add_argument("--price-off", type=float, default=0.08, dest="price_off")
    ap.add_argument("--tariff-csv", default=None, dest="tariff_csv", help="CSV with columns hour,price (step function over the day)")
    ap.add_argument("--carbon-csv", default=None, dest="carbon_csv", help="CSV with columns hour,ef (kgCO2/kWh)")
    ap.add_argument("--grid-ef", type=float, default=None, dest="grid_ef", help="flat grid emission factor kgCO2/kWh (overrides the curve)")
    ap.add_argument("--carbon-price", type=float, default=0.0, dest="carbon_price", help="cost per kg CO2 added to the objective")
    ap.add_argument("--opt-days", type=int, default=5, dest="opt_days")
    ap.add_argument("--opt-hours", type=float, default=24.0, dest="opt_hours")
    # robust optimisation + MPC
    ap.add_argument("--robust-z", type=float, default=1.0, dest="robust_z", help="comfort band tightened by z*sigma*sqrt(k) (0 = nominal)")
    ap.add_argument("--robust-cap", type=float, default=0.5, dest="robust_cap", help="max tightening [C]")
    ap.add_argument("--mpc", action="store_true", help="also run the closed-loop receding-horizon MPC test (slower)")
    ap.add_argument("--mpc-days", type=int, default=2, dest="mpc_days")
    ap.add_argument("--mpc-step-h", type=float, default=2.0, dest="mpc_step_h", help="re-plan interval [h]")
    ap.add_argument("--mpc-bias", type=float, default=0.5, dest="mpc_bias", help="persistent plant bias as a fraction of sigma")
    # anomaly
    ap.add_argument("--anom-hours", type=float, default=3.0, dest="anom_hours", help="persistence window for the alarm")
    ap.add_argument("--anom-min-dev", type=float, default=0.5, dest="anom_min_dev", help="minimum deviation [C] to alarm")
    ap.add_argument("--fault-magnitude", type=float, default=2.0, dest="fault_magnitude")
    ap.add_argument("--sweep-mags", default="0.5,1,2,3", dest="sweep_mags", help="fault magnitudes for the detection sweep ('' = off)")
    ap.add_argument("--cusum-k", type=float, default=0.75, dest="cusum_k", help="CUSUM allowance in units of healthy residual sd")
    ap.add_argument("--warn-steps", type=int, default=1, dest="warn_steps", help="early-warning look-ahead in 15-min steps (1 = 15 min)")
    # column overrides
    ap.add_argument("--setpoint-col", default=None, dest="setpoint_col")
    ap.add_argument("--power-col", default=None, dest="power_col", help="';'-separated, {zone} placeholder")
    return ap


def parse_args(argv=None):
    a = build_parser().parse_args(argv)
    hs = set()
    for tok in a.horizons.split(","):
        lo, _, hi = tok.strip().partition("-")
        if lo:
            hs.update(range(int(lo), int(hi or lo) + 1))
    a.horizon_list = sorted(hs)
    a.limits = {z: v[:2] for z, v in MACHINE_LIMITS.items()}
    for tok in a.limit_overrides.split(","):
        if "=" in tok:
            z, v = tok.split("=")
            a.limits[z.strip().upper()] = tuple(float(x) for x in v.split("/"))[:2]
    a.sweep_list = [float(x) for x in a.sweep_mags.split(",") if x.strip()]
    a.progress = None
    return a


def run(a):
    """Execute the pipeline for parsed args `a`; returns a dict of result DataFrames + the output folder."""
    os.makedirs(a.outdir, exist_ok=True)
    mods = {m.strip() for m in a.modules.split(",")}
    df = prepare(pd.read_csv(a.csv))
    n = len(df)
    site_solar = detect_site_solar(df)

    want = ZONES if a.zone.upper() == "ALL" else [a.zone.upper()]
    valid = [z for z in ZONES if temp_col(z) in df.columns]
    for z in want:
        if z not in valid:
            print(f"\n=== {z}: temperature column not found, skipped ===")
    report = [z for z in want if z in valid]
    if not report:
        print("No usable zones found - check the CSV column names."); return {"outdir": a.outdir, "ok": False}
    scopes = ["per-zone", "global"] if a.scope == "both" else [a.scope]
    if a.weather_noise <= 0:
        print("NOTE: --weather-noise 0 -> forecasts assume a PERFECT future weather forecast (optimistic).")

    fc_rows, pr_rows, an_rows, an_events, sweep_rows, mpc_rows, cv_rows, model_counts = [], [], [], [], [], [], [], {}
    preds, bundles = [], {}                      # hold-out predictions; zone -> bundle used live (global preferred)
    stages = len(scopes) * len(mods - {"protect"}) + 2
    done = 0
    key = lambda r: r["horizon_steps"] in KEY_H
    for scope in scopes:
        fits0 = N_FITS["n"]
        if scope == "per-zone":
            for z in report:
                print(f"\n=== {z} (per-zone models) ===")
                dfz = with_nbr(df, z, a)
                bundle = {"mode": "per-zone", "zone": z}
                if "forecast" in mods:
                    models, rows, pi, pr = run_forecast(dfz, z, a, site_solar)
                    plot_forecast(dfz, z, models, rows, a, site_solar, pi=pi)
                    fc_rows += rows; preds += pr; bundle["forecast"] = models; bundle["forecast_pi"] = pi
                    print("  [forecast] " + " | ".join(f"{r['horizon_h']:g}h MAE {r['MAE']:.2f}C" for r in rows if key(r)))
                if "prescriptive" in mods:
                    row, mdl = run_prescriptive(df, z, a, mpc_rows)
                    if row:
                        pr_rows.append(row); bundle["prescriptive"] = mdl
                if "anomaly" in mods:
                    s, ev, mdl, sw = run_anomaly(df, z, a)
                    s["scope"] = "per-zone"
                    for e in ev:
                        e["scope"] = "per-zone"
                    an_rows.append(s); an_events += ev; sweep_rows += sw; bundle["anomaly"] = mdl
                joblib.dump(bundle, f"{a.outdir}/models_{z.lower()}.joblib")
                bundles.setdefault(z, bundle)
                progress(a, (done + (report.index(z) + 1) / len(report) * len(mods)) / stages, f"per-zone: {z}")
            done += len(mods)
        else:
            print(f"\n=== GLOBAL MODEL: all {len(valid)} zones pooled, zone_id as a feature (reporting: {', '.join(report)}) ===")
            views = {z: canon_view(df, z, a.coupling) for z in valid}
            bundle = {"mode": "global", "zone_ids": {z: ZONE_IDS[z] for z in valid}}
            if "forecast" in mods:
                progress(a, done / stages, "global forecast")
                models, rows, pi, pr = run_forecast_global(views, valid, report, n, a, site_solar)
                for z in report:
                    plot_forecast(views[z], ANY, models, rows, a, site_solar, label=z, zid=ZONE_IDS[z], sfx="_global",
                                  pi={h: pi[h][z] for h in pi})
                    print(f"  [forecast:{z}] " + " | ".join(f"{r['horizon_h']:g}h MAE {r['MAE']:.2f}C" for r in rows if r["zone"] == z and key(r)))
                fc_rows += rows; preds += pr; bundle["forecast"] = models; bundle["forecast_pi"] = pi
                if a.cv_folds > 0:
                    print(f"\n  [forecast:CV] rolling-origin CV, {a.cv_folds} folds")
                    cv_rows = run_forecast_cv(views, valid, report, n, a, site_solar)
                done += 1
            if "prescriptive" in mods:
                progress(a, done / stages, "global prescriptive optimisation" + (" + MPC" if a.mpc else ""))
                rows, mdl = run_prescriptive_global(views, valid, report, n, a, mpc_rows)
                pr_rows += rows
                if mdl:
                    bundle["prescriptive"] = mdl
                done += 1
            if "anomaly" in mods:
                progress(a, done / stages, "global anomaly twin + fault sweep")
                ss, ev, mdl, sw = run_anomaly_global(views, valid, report, n, a)
                an_rows += ss; an_events += ev; sweep_rows += sw; bundle["anomaly"] = mdl
                done += 1
            joblib.dump(bundle, f"{a.outdir}/models_global.joblib")
            bundles.update({z: bundle for z in report})
        model_counts[scope] = N_FITS["n"] - fits0
        print(f"\n  >> {scope}: {model_counts[scope]} XGBoost models trained for {len(report) if scope == 'per-zone' else len(valid)} zone(s)")

    zs_rows = []
    if a.zero_shot and "global" in scopes and "forecast" in mods:
        print("\n=== ZERO-SHOT TRANSFER (leave-one-zone-out, global model without zone_id) ===")
        views = {z: canon_view(df, z, a.coupling) for z in valid}
        zs_rows = [r for r in run_zero_shot(views, valid, n, a, site_solar) if r["zone"] in report]

    res = {"outdir": a.outdir, "ok": True}
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 60)

    # ---- equipment protection: zone forecast + alerts now, per-timestamp hold-out forecasts, fault response
    if "forecast" in mods:
        progress(a, done / stages, "zone forecast + equipment alerts")
        now_long, now_sum = zone_forecast_now(df, bundles, report, issue_row(df, a), a)
        if len(now_sum):
            now_long.round(3).to_csv(f"{a.outdir}/zone_forecast_now.csv", index=False)
            now_sum.round(3).to_csv(f"{a.outdir}/equipment_alerts.csv", index=False)
            print_zone_forecast(now_long, now_sum)
            res["forecast_now"], res["alerts"] = now_long, now_sum
        if preds:
            hold = holdout_forecast_table(df, preds, a)
            hold.to_csv(f"{a.outdir}/zone_forecast_holdout.csv", index=False); res["forecast_holdout"] = hold
            print(f"\n  Hold-out forecasts for every timestamp x zone x 15-min horizon -> zone_forecast_holdout.csv "
                  f"({len(hold):,} rows); alerts raised: " + ", ".join(f"{k} {v:,}" for k, v in hold["alert"].value_counts().items()))
    done += 1
    if "protect" in mods:
        progress(a, done / stages, "equipment protection: cooling-fault scenarios")
        print(f"\n=== EQUIPMENT PROTECTION: AC fault scenarios, early detection and best response ===")
        pt_rows, pt_resp = [], []
        for z in report:
            s, r = run_protect(df, z, a, bundles.get(z))
            if s:
                pt_rows.append(s); pt_resp += r
        if pt_rows:
            out = pd.DataFrame(pt_rows).round(3); out.to_csv(f"{a.outdir}/protect_summary.csv", index=False); res["protect"] = out
            pd.DataFrame(pt_resp).round(3).to_csv(f"{a.outdir}/protect_responses.csv", index=False)
            res["protect_responses"] = pd.DataFrame(pt_resp)
            print("\n" + out[["zone", "warning_C", "critical_C", "peak_no_action_C", "time_to_warning_h", "time_to_critical_h",
                              "detected_after_h", "lead_to_warning_h", "recommended_response", "peak_with_response_C"]].to_string(index=False))

    if fc_rows:
        out = pd.DataFrame(fc_rows).round(4); out.to_csv(f"{a.outdir}/forecast_metrics.csv", index=False); res["forecast"] = out
        print("\n=== FORECAST ACCURACY on the hold-out (MAE [C]; all horizons in forecast_metrics.csv) ===\n"
              + out[out["horizon_steps"].isin(KEY_H)].pivot_table(index="zone", columns=["scope", "horizon_h"], values="MAE").round(3).to_string())
        if out["scope"].nunique() > 1:
            p = out.pivot_table(index=["zone", "horizon_h"], columns="scope", values="MAE")
            p["global_vs_perzone_%"] = 100 * (p["global"] / p["per-zone"] - 1)
            p = p.round(3); p.to_csv(f"{a.outdir}/scope_comparison_forecast.csv")
            print("\n=== GLOBAL vs PER-ZONE forecast MAE (negative % = global model is better) ===\n" + p.to_string())
    if cv_rows:
        c = pd.DataFrame(cv_rows).round(4); c.to_csv(f"{a.outdir}/cv_forecast.csv", index=False)
        s = c.groupby(["zone", "horizon_h"]).agg(MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
                                                 persistence_MAE=("persistence_MAE", "mean"), folds=("fold", "count")).round(4).reset_index()
        s.to_csv(f"{a.outdir}/cv_forecast_summary.csv", index=False); res["cv"] = s
        print("\n=== ROLLING-ORIGIN CV (global model) ===\n" + s.to_string(index=False))
    if zs_rows:
        out = pd.DataFrame(zs_rows).round(4); out.to_csv(f"{a.outdir}/zero_shot_forecast.csv", index=False); res["zero_shot"] = out
        print(out[["zone", "horizon_h", "MAE", "persistence_MAE", "skill_vs_persistence_%"]].to_string(index=False))
    if pr_rows:
        out = pd.DataFrame(pr_rows).round(3); out.to_csv(f"{a.outdir}/prescriptive_summary.csv", index=False); res["prescriptive"] = out
        print("\n=== PRESCRIPTIVE OPTIMISATION (per day, hottest hold-out days) ===\n"
              + out.drop(columns=["best_schedule"]).to_string(index=False))
    if mpc_rows:
        out = pd.DataFrame(mpc_rows).round(3); out.to_csv(f"{a.outdir}/mpc_comparison.csv", index=False); res["mpc"] = out
        print("\n=== CLOSED-LOOP MPC vs OPEN-LOOP vs BASELINE (with model-mismatch disturbance) ===\n" + out.to_string(index=False))
    if an_rows:
        out = pd.DataFrame(an_rows).round(3); out.to_csv(f"{a.outdir}/anomaly_summary.csv", index=False); res["anomaly"] = out
        print("\n=== ANOMALY DETECTION (synthetic fault injected in hold-out) ===\n" + out.to_string(index=False))
        if an_events:
            pd.DataFrame(an_events).to_csv(f"{a.outdir}/anomaly_events.csv", index=False); res["events"] = pd.DataFrame(an_events)
    if sweep_rows:
        out = pd.DataFrame(sweep_rows).round(3); out.to_csv(f"{a.outdir}/anomaly_sweep.csv", index=False); res["sweep"] = out
        print("\n=== FAULT-TYPE x MAGNITUDE DETECTION SWEEP ===\n" + out.to_string(index=False))
    if len(model_counts) > 1 or "global" in model_counts:
        print("\n=== MLOps FOOTPRINT: models trained === " + " | ".join(f"{k}: {v}" for k, v in model_counts.items()))
    cfg = {k: v for k, v in vars(a).items() if k != "progress"}
    cfg["csv"] = os.path.abspath(a.csv)
    with open(f"{a.outdir}/run_config.json", "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    progress(a, 1.0, "done")
    print(f"\nCharts, CSV summaries and models saved to: {os.path.abspath(a.outdir)}")
    return res


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
