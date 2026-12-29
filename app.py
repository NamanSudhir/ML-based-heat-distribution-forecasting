import glob
import io
import json
import os
import shutil
import tempfile
import zipfile
from contextlib import redirect_stdout

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import SE2

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except Exception:                                     # the app still works without plotly (native charts)
    HAS_PLOTLY = False

CACHE_DIR = "demo_cache"
# `use_container_width` is deprecated in recent Streamlit; use the new `width="stretch"` when available
_V = tuple(int(x) for x in st.__version__.split(".")[:2] if x.isdigit())
STRETCH = {"width": "stretch"} if _V >= (1, 50) else {"use_container_width": True}

st.set_page_config(page_title="Smart HVAC - Forecast / Optimise / Anomaly", layout="wide")
st.title("Smart HVAC: Forecasting, Robust MPC Optimisation & Anomaly Detection")


# ------------------------------------------------------------------ helpers
def read_csv(outdir, name):
    p = os.path.join(outdir, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def images(outdir, pattern, cols=2):
    files = sorted(glob.glob(os.path.join(outdir, pattern)))
    for i in range(0, len(files), cols):
        for c, f in zip(st.columns(cols), files[i:i + cols]):
            c.image(f, caption=os.path.basename(f), **STRETCH)
    return bool(files)


def lines(df, x, ycols, title, ylab):
    ycols = [c for c in ycols if c in df.columns]
    if HAS_PLOTLY:
        fig = go.Figure()
        for c in ycols:
            fig.add_trace(go.Scatter(x=df[x], y=df[c], mode="lines+markers", name=c))
        fig.update_layout(title=title, xaxis_title=x, yaxis_title=ylab, height=380, margin=dict(t=50, b=30))
        st.plotly_chart(fig, **STRETCH)
    else:
        st.caption(title)
        st.line_chart(df.set_index(x)[ycols])


def bars(df, x, ycols, title, ylab):
    ycols = [c for c in ycols if c in df.columns]
    if HAS_PLOTLY:
        fig = go.Figure([go.Bar(x=df[x], y=df[c], name=c) for c in ycols])
        fig.update_layout(barmode="group", title=title, yaxis_title=ylab, height=380, margin=dict(t=50, b=30))
        st.plotly_chart(fig, **STRETCH)
    else:
        st.caption(title)
        st.bar_chart(df.set_index(x)[ycols])


STATUS_BG = {"CRITICAL": "background-color:#f4b6b6;color:#000", "WARNING": "background-color:#fbd5a5;color:#000",
             "WATCH": "background-color:#fff0a8;color:#000"}


def status_table(df, col="status"):
    """Dataframe with the alert-status column coloured (CRITICAL red, WARNING orange, WATCH yellow)."""
    sty = df.style
    fn = getattr(sty, "map", None) or sty.applymap      # Styler.applymap was renamed to map in pandas 2.1
    st.dataframe(fn(lambda v: STATUS_BG.get(v, ""), subset=[col]) if col in df.columns else df, **STRETCH)


def risk_fan(f, warn, crit, title):
    """Forecast path with its interval against the zone's warning / critical limits."""
    has_actual = "actual" in f.columns and f["actual"].notna().any()
    if HAS_PLOTLY:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=f["horizon_h"], y=f["hi"], line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=f["horizon_h"], y=f["lo"], fill="tonexty", line=dict(width=0),
                                 fillcolor="rgba(31,119,180,0.2)", name="prediction interval"))
        fig.add_trace(go.Scatter(x=f["horizon_h"], y=f["pred"], mode="lines+markers", name="forecast", line=dict(color="#1f77b4")))
        if has_actual:
            fig.add_trace(go.Scatter(x=f["horizon_h"], y=f["actual"], mode="lines", name="actual", line=dict(color="black")))
        fig.add_hline(y=warn, line_dash="dash", line_color="orange", annotation_text=f"warning {warn:g} C")
        fig.add_hline(y=crit, line_dash="dash", line_color="red", annotation_text=f"critical {crit:g} C")
        fig.update_layout(title=title, xaxis_title="hours ahead", yaxis_title="zone temp [C]", height=400, margin=dict(t=50, b=30))
        st.plotly_chart(fig, **STRETCH)
    else:
        st.caption(title)
        d = f.set_index("horizon_h")[["lo", "pred", "hi"] + (["actual"] if has_actual else [])].assign(warning=warn, critical=crit)
        st.line_chart(d)


def fmt_h(v, none="not within 12 h"):
    return none if pd.isna(v) else f"{v:.2f} h"


def pick_scope(df, key):
    """Let the user choose global / per-zone when the result holds both."""
    if df is not None and "scope" in df.columns and df["scope"].nunique() > 1:
        s = st.radio("Scope", sorted(df["scope"].unique(), reverse=True), horizontal=True, key=key)
        return df[df["scope"] == s]
    return df


@st.cache_data(show_spinner=False)
def load_df(path, mtime):
    return SE2.prepare(pd.read_csv(path))


@st.cache_resource(show_spinner=False)
def load_bundle(path, mtime):
    return joblib.load(path)


def live_args(outdir, csv):
    a = SE2.parse_args(["--csv", csv])
    cfg_p = os.path.join(outdir, "run_config.json")
    if os.path.exists(cfg_p):
        for k, v in json.load(open(cfg_p)).items():
            if hasattr(a, k) and k != "csv":
                setattr(a, k, v)
    a.csv = csv
    return a


# ------------------------------------------------------------------ sidebar
sb = st.sidebar
mode = sb.radio("Mode", ["Run pipeline", "Load saved results"], horizontal=True)

if mode == "Load saved results":
    sb.caption("Instant demo: opens a finished run (charts, tables and saved models) without retraining.")
    folder = sb.text_input("Results folder", CACHE_DIR)
    if sb.button("Load", type="primary", **STRETCH):
        if os.path.exists(os.path.join(folder, "run_config.json")):
            lp = os.path.join(folder, "run_log.txt")
            st.session_state["result"] = dict(outdir=folder, ok=True, csv=None,
                                              log=open(lp).read() if os.path.exists(lp) else "(no log saved)")
        else:
            sb.error(f"No finished run found in '{folder}'.")
    run = False
else:
    sb.header("Data")
    up = sb.file_uploader("Dataset CSV (15-min data)", type=["csv"])
    csv_path = sb.text_input("Default path to CSV", "DATASET.csv")

    sb.header("Run")
    zone = sb.selectbox("Zone", ["ALL"] + SE2.ZONES)
    modules = sb.multiselect("Modules", ["forecast", "anomaly", "protect", "prescriptive"],
                             default=["forecast", "anomaly", "protect"],
                             help="'prescriptive' needs a varying setpoint column in the data, otherwise it is skipped")
    scope = sb.selectbox("Scope", ["global", "per-zone", "both"])
    fast = sb.checkbox("Fast mode (demo)", value=True)
    zero_shot = sb.checkbox("Zero-shot transfer test", value=False)
    horizons = sb.text_input("Horizons (15-min steps)", "1,2,4,8,12,16,24,32,40,48")

    with sb.expander("Forecast robustness"):
        weather_noise = st.number_input("Weather-forecast error sd [C] (0 = perfect foresight)", value=1.0, min_value=0.0, step=0.5)
        alpha = st.number_input("Interval miscoverage alpha (0.10 = 90% PI)", value=0.10, min_value=0.01, max_value=0.5, step=0.01)
        cv_folds = st.number_input("Rolling-origin CV folds (0 = off)", value=0, min_value=0, max_value=6, step=1)
        coupling = st.checkbox("Neighbour-zone coupling feature", value=True)
        baselines = st.checkbox("Ridge / LightGBM baselines", value=True)
        explain = st.checkbox("SHAP explainability", value=True)

    with sb.expander("Comfort / setpoints"):
        comfort_low = st.number_input("Comfort low [C]", value=22.0)
        comfort_high = st.number_input("Comfort high [C]", value=26.0)
        comfort_margin = st.number_input("Comfort margin [C]", value=0.3)
        base_setpoint = st.number_input("Base setpoint [C]", value=24.0)
        sp_min = st.number_input("Setpoint min [C]", value=22.0)
        sp_max = st.number_input("Setpoint max [C]", value=26.0)

    with sb.expander("Tariff / carbon"):
        peak_start = st.number_input("Peak start [h]", value=14.0)
        peak_end = st.number_input("Peak end [h]", value=18.0)
        offpeak_start = st.number_input("Off-peak start [h]", value=22.0)
        offpeak_end = st.number_input("Off-peak end [h]", value=6.0)
        price_peak = st.number_input("Price peak", value=0.20, format="%.3f")
        price_std = st.number_input("Price standard", value=0.12, format="%.3f")
        price_off = st.number_input("Price off-peak", value=0.08, format="%.3f")
        tariff_csv = st.text_input("Tariff CSV (hour,price) - overrides the above", "")
        carbon_csv = st.text_input("Carbon CSV (hour,ef)", "")
        grid_ef = st.text_input("Flat grid emission factor kgCO2/kWh (optional)", "")
        carbon_price = st.number_input("Carbon price (per kg CO2)", value=0.0, format="%.3f")
        opt_days = st.number_input("Days to optimise", value=5, min_value=1, step=1)
        opt_hours = st.number_input("Optimisation horizon [h]", value=24.0)

    with sb.expander("Robust optimisation / MPC"):
        robust_z = st.number_input("Robust z (comfort band shrink; 0 = nominal)", value=1.0, min_value=0.0, step=0.5)
        robust_cap = st.number_input("Max band shrink [C]", value=0.5, min_value=0.0, step=0.1)
        mpc = st.checkbox("Closed-loop receding-horizon MPC test (slower)", value=False)
        mpc_days = st.number_input("MPC test days", value=2, min_value=1, step=1)
        mpc_step_h = st.number_input("Re-plan every [h]", value=2.0, min_value=0.25, step=0.25)

    with sb.expander("Anomaly detection"):
        anom_hours = st.number_input("Persistence window [h]", value=3.0)
        anom_min_dev = st.number_input("Min deviation [C]", value=0.5)
        fault_magnitude = st.number_input("Injected fault [C]", value=2.0)
        sweep_mags = st.text_input("Sweep magnitudes (blank = off)", "0.5,1,2,3")
        cusum_k = st.number_input("CUSUM allowance (x residual sd)", value=0.75, step=0.25)
        warn_steps = st.number_input("Early-warning look-ahead (15-min steps)", value=1, min_value=1, step=1)

    with sb.expander("Equipment protection / risk"):
        st.caption("Default limits (warning / critical C): "
                   + ", ".join(f"{z} {w:g}/{c:g}" for z, (w, c, _) in SE2.MACHINE_LIMITS.items()))
        limit_overrides = st.text_input("Limit overrides, e.g. WELDING=31/36,CONTROL=26/30", "")
        issue_at = st.text_input("Issue alerts at 'MM-DD HH:MM' (blank = latest)", "")
        fault_capacity = st.number_input("AC capacity during fault (0 = total failure)", value=0.0, min_value=0.0, max_value=1.0, step=0.1)
        repair_h = st.number_input("Hours until the AC is repaired", value=4.0, min_value=0.25, step=0.5)
        protect_days = st.number_input("Busy weekdays to test", value=5, min_value=1, step=1)
        protect_hour = st.number_input("Fault starts at hour", value=10.0, min_value=0.0, max_value=23.75, step=0.25)
        backup_frac = st.number_input("Backup unit size (share of zone AC)", value=0.5, min_value=0.0, max_value=2.0, step=0.1)
        outage_cost = st.number_input("Cost per hour above CRITICAL", value=50000.0, step=1000.0)
        warning_cost = st.number_input("Cost per hour above WARNING", value=5000.0, step=500.0)
        production_cost = st.number_input("Value of one production hour", value=10000.0, step=500.0)
        backup_cost = st.number_input("Backup unit cost per hour", value=1500.0, step=100.0)

    with sb.expander("Column overrides"):
        setpoint_col = st.text_input("Setpoint column ({zone} placeholder)", "")
        power_col = st.text_input("Power columns (';'-separated, {zone} placeholder)", "")

    run = sb.button("Run pipeline", type="primary", **STRETCH)

# ------------------------------------------------------------------ run
if run:
    if not modules:
        st.error("Select at least one module.")
        st.stop()
    outdir = tempfile.mkdtemp(prefix="se2_out_")
    data_copy = os.path.join(outdir, "dataset_used.csv")
    if up is not None:
        with open(data_copy, "wb") as f:
            f.write(up.getbuffer())
    else:
        if not os.path.exists(csv_path):
            st.error(f"CSV not found: {csv_path}")
            st.stop()
        shutil.copyfile(csv_path, data_copy)

    argv = ["--csv", data_copy, "--zone", zone, "--outdir", outdir,
            "--modules", ",".join(modules), "--scope", scope, "--horizons", horizons,
            "--weather-noise", str(weather_noise), "--alpha", str(alpha), "--cv-folds", str(int(cv_folds)),
            "--comfort-low", str(comfort_low), "--comfort-high", str(comfort_high),
            "--comfort-margin", str(comfort_margin), "--base-setpoint", str(base_setpoint),
            "--sp-min", str(sp_min), "--sp-max", str(sp_max),
            "--peak-start", str(peak_start), "--peak-end", str(peak_end),
            "--offpeak-start", str(offpeak_start), "--offpeak-end", str(offpeak_end),
            "--price-peak", str(price_peak), "--price-std", str(price_std), "--price-off", str(price_off),
            "--carbon-price", str(carbon_price), "--opt-days", str(int(opt_days)), "--opt-hours", str(opt_hours),
            "--robust-z", str(robust_z), "--robust-cap", str(robust_cap),
            "--mpc-days", str(int(mpc_days)), "--mpc-step-h", str(mpc_step_h),
            "--anom-hours", str(anom_hours), "--anom-min-dev", str(anom_min_dev),
            "--fault-magnitude", str(fault_magnitude), "--sweep-mags", sweep_mags,
            "--cusum-k", str(cusum_k), "--warn-steps", str(int(warn_steps)),
            "--fault-capacity", str(fault_capacity), "--repair-h", str(repair_h),
            "--protect-days", str(int(protect_days)), "--protect-hour", str(protect_hour),
            "--backup-frac", str(backup_frac), "--outage-cost", str(outage_cost), "--warning-cost", str(warning_cost),
            "--production-cost", str(production_cost), "--backup-cost", str(backup_cost)]
    for flag, on in (("--fast", fast), ("--zero-shot", zero_shot), ("--mpc", mpc),
                     ("--no-coupling", not coupling), ("--no-baselines", not baselines), ("--no-explain", not explain)):
        if on:
            argv.append(flag)
    for flag, val in (("--setpoint-col", setpoint_col), ("--power-col", power_col), ("--tariff-csv", tariff_csv),
                      ("--carbon-csv", carbon_csv), ("--grid-ef", grid_ef),
                      ("--limits", limit_overrides), ("--issue-at", issue_at)):
        if val.strip():
            argv += [flag, val.strip()]

    SE2.N_FITS["n"] = 0
    bar = st.progress(0.0, text="Starting...")
    a = SE2.parse_args(argv)                          # no sys.argv patching: the pipeline takes explicit arguments
    a.progress = lambda f, m: bar.progress(f, text=m or "Working...")
    buf, ok = io.StringIO(), True
    try:
        with redirect_stdout(buf):
            ok = bool(SE2.run(a).get("ok", True))
    except Exception as e:                            # show the error but keep the log
        ok = False
        buf.write(f"\nERROR: {type(e).__name__}: {e}\n")
    bar.empty()
    with open(os.path.join(outdir, "run_log.txt"), "w") as f:
        f.write(buf.getvalue())
    st.session_state["result"] = dict(outdir=outdir, log=buf.getvalue(), ok=ok, csv=data_copy)

# ------------------------------------------------------------------ results
res = st.session_state.get("result")
if not res:
    st.info("Pick **Run pipeline** (set options, click Run) or **Load saved results** for an instant demo.")
    st.stop()

outdir = res["outdir"]
(st.success if res["ok"] else st.error)("Run finished." if res["ok"] else "Run failed - see the Log tab.")

csv = res.get("csv")
if not csv or not os.path.exists(csv):
    cand = os.path.join(outdir, "dataset_used.csv")
    csv = cand if os.path.exists(cand) else (json.load(open(os.path.join(outdir, "run_config.json"))).get("csv")
                                              if os.path.exists(os.path.join(outdir, "run_config.json")) else None)

fc, pr, an = read_csv(outdir, "forecast_metrics.csv"), read_csv(outdir, "prescriptive_summary.csv"), read_csv(outdir, "anomaly_summary.csv")
mpc_df, sweep = read_csv(outdir, "mpc_comparison.csv"), read_csv(outdir, "anomaly_sweep.csv")
alerts, fc_now = read_csv(outdir, "equipment_alerts.csv"), read_csv(outdir, "zone_forecast_now.csv")
pt, pt_resp = read_csv(outdir, "protect_summary.csv"), read_csv(outdir, "protect_responses.csv")

tabs = st.tabs(["Overview", "Risk & protection", "Forecast", "Prescriptive", "Anomaly", "Explainability", "Log", "Downloads"])

# ---- Overview: KPI cards
with tabs[0]:
    if alerts is not None or pt is not None:
        c = st.columns(4)
        if alerts is not None and len(alerts):
            at_risk = alerts[alerts["status"].isin(["WARNING", "CRITICAL"])]
            c[0].metric(f"Zones at risk ({alerts['issued_at'].iat[0]})", f"{len(at_risk)} / {len(alerts)}",
                        ", ".join(at_risk["zone"]) or "all within limits", delta_color="off")
            c[1].metric("Earliest warning-limit crossing", fmt_h(alerts["warning_in_h"].min()))
        if pt is not None and len(pt):
            c[2].metric("AC failure: median time to critical", fmt_h(pt["time_to_critical_h"].median(), "never reached"))
            c[3].metric("Fault detected before warning limit", fmt_h(pt["lead_to_warning_h"].median(), "n/a"))
    c = st.columns(4)
    prs, ans, fcs = pick_scope(pr, "ov_pr"), (an[an["scope"] == pr["scope"].iloc[0]] if (an is not None and pr is not None and "scope" in an) else an), fc
    if prs is not None and len(prs):
        c[0].metric("Cost saving vs baseline", f"{prs['cost_saving_%'].mean():.1f}%")
        c[1].metric("Saving vs rule-based BMS", f"{prs['saving_vs_rule_%'].mean():.1f}%")
        pk = 100 * (1 - prs["peak_kWh_opt/day"].sum() / prs["peak_kWh_base/day"].sum()) if prs["peak_kWh_base/day"].sum() > 0 else np.nan
        c[2].metric("Peak-hour kWh cut", f"{pk:.1f}%")
        co2 = 100 * (1 - prs["CO2_opt_kg/day"].sum() / prs["CO2_base_kg/day"].sum()) if prs["CO2_base_kg/day"].sum() > 0 else np.nan
        c[3].metric("CO2 cut", f"{co2:.1f}%")
    c = st.columns(4)
    if fcs is not None:
        f4 = fcs[fcs["horizon_h"] == fcs["horizon_h"].iloc[(fcs["horizon_h"] - 4).abs().argmin()]]
        c[0].metric(f"Forecast MAE @ {f4['horizon_h'].iloc[0]:g} h", f"{f4['MAE'].mean():.3f} C",
                    f"{-f4['skill_vs_persistence_%'].mean():.0f}% vs persistence", delta_color="inverse")
        if "PI_coverage_%" in f4:
            c[1].metric("90% interval coverage", f"{f4['PI_coverage_%'].mean():.1f}%")
    if ans is not None and len(ans):
        c[2].metric("Fault detection delay", f"{ans['detection_delay_h'].mean():.2f} h")
        if "cusum_delay_h" in ans:
            c[3].metric("CUSUM detection delay", f"{ans['cusum_delay_h'].mean():.2f} h")
    if mpc_df is not None:
        m = pick_scope(mpc_df, "ov_mpc")
        st.caption(f"Closed-loop test with model-mismatch disturbance: comfort violation (deg-h) baseline "
                   f"{m['viol_degh_base'].mean():.2f} | open-loop {m['viol_degh_openloop'].mean():.2f} | MPC {m['viol_degh_mpc'].mean():.2f}; "
                   f"cost saving MPC {m['mpc_cost_saving_vs_base_%'].mean():.1f}% vs open-loop {m['openloop_cost_saving_vs_base_%'].mean():.1f}%.")
    if prs is not None and len(prs):
        st.caption("Savings are model-based (digital-twin simulation on hold-out days); tariff and carbon figures are illustrative "
                   "unless a tariff / carbon file was supplied.")

# ---- Risk & protection
with tabs[1]:
    if alerts is None and pt is None:
        st.write("No risk output. Run with the 'forecast' and 'protect' modules (runs saved before this tab existed don't include it).")

    if alerts is not None and len(alerts):
        st.subheader(f"Equipment alerts - forecast issued {alerts['issued_at'].iat[0]}")
        st.caption("WATCH = at least 10 % chance of passing the warning limit within 12 h; WARNING / CRITICAL = the limit is "
                   "more likely than not to be passed. Drivers are the biggest contributions to the peak forecast.")
        view = alerts.rename(columns={"t_now": "now_C", "peak": "peak_12h_C", "peak_at_h": "peak_in_h",
                                      "warning_in_h": "warning_in_h", "critical_in_h": "critical_in_h",
                                      "p_warning": "P(>warning)", "p_critical": "P(>critical)"})
        status_table(view[[c for c in ["zone", "status", "now_C", "peak_12h_C", "peak_in_h", "warning_C", "warning_in_h",
                                       "critical_C", "critical_in_h", "P(>warning)", "P(>critical)", "main_drivers"] if c in view.columns]])
        if fc_now is not None and len(fc_now):
            zr = st.selectbox("Zone", list(alerts["zone"]), key="risk_zone")
            f = fc_now[fc_now["zone"] == zr].sort_values("horizon_h")
            s = alerts[alerts["zone"] == zr].iloc[0]
            risk_fan(f, s["warning_C"], s["critical_C"], f"{zr}: next 12 h vs equipment limits ({s['status']})")
            lines(f, "horizon_h", ["p_warning", "p_critical"], f"{zr}: probability of exceeding each limit", "probability")

    hp = os.path.join(outdir, "zone_forecast_holdout.csv")
    if os.path.exists(hp):
        h = pd.read_csv(hp, usecols=lambda c: c in ("scope", "zone", "alert"))
        st.subheader("Alerts the forecast would have raised over the hold-out period")
        ct = pd.crosstab([h["scope"], h["zone"]] if "scope" in h and h["scope"].nunique() > 1 else h["zone"], h["alert"])
        ct = ct.reindex(columns=[c for c in ["OK", "WARNING", "CRITICAL"] if c in ct.columns])
        st.dataframe(ct, **STRETCH)
        st.caption("Counts of 15-min issue times; full per-timestamp forecasts are in zone_forecast_holdout.csv (Downloads).")

    st.subheader("Live risk check (saved models, no retraining)")
    rz = st.selectbox("Zone", SE2.ZONES, key="live_risk_zone")
    rp = {s_: p_ for s_, p_ in (("global", os.path.join(outdir, "models_global.joblib")),
                                ("per-zone", os.path.join(outdir, f"models_{rz.lower()}.joblib"))) if os.path.exists(p_)}
    if csv and rp:
        sc = st.radio("Models", list(rp), horizontal=True, key="risk_scope")
        b = load_bundle(rp[sc], os.path.getmtime(rp[sc]))
        if "forecast" in b:
            dfp = load_df(csv, os.path.getmtime(csv))
            n = len(dfp)
            i0 = st.slider("Forecast issued at row (hold-out period)", int(n * 0.85), n - 60, int(n * 0.9), step=4, key="risk_row")
            la = live_args(outdir, csv)
            fan = SE2.forecast_fan(dfp, b, rz, i0, la)
            if len(fan):
                lim = SE2.limits_for(la, rz)
                f, s = SE2.overheat_risk(fan, dfp[SE2.temp_col(rz)].iat[i0], lim, la.alpha)
                m = st.columns(4)
                m[0].metric(f"Status at {SE2.stamp(dfp, i0)}", s["status"])
                m[1].metric("Peak in next 12 h", f"{s['peak']:.1f} C", f"at +{s['peak_at_h']:g} h", delta_color="off")
                m[2].metric(f"Warning {lim[0]:g} C reached", fmt_h(s["warning_in_h"]))
                m[3].metric(f"Critical {lim[1]:g} C reached", fmt_h(s["critical_in_h"]))
                risk_fan(f, lim[0], lim[1], f"{rz}: forecast vs limits")
        else:
            st.caption("Forecast module was not run for these models.")
    else:
        st.caption("No saved models for this zone in the results folder.")

    if pt is not None and len(pt):
        r0 = pt.iloc[0]
        st.subheader("AC failure scenarios and recommended response")
        st.caption(f"Physics twin: AC at {r0['fault_AC_capacity_%']:.0f} % capacity for {r0['repair_h']:g} h on the "
                   f"{int(r0['days'])} busiest hold-out weekdays. Blank bars = limit never reached.")
        bars(pt, "zone", ["detected_after_h", "time_to_warning_h", "time_to_critical_h"],
             "Fault detection vs time to each limit (median, hours after the fault)", "hours")
        st.dataframe(pt[[c for c in ["zone", "protects", "warning_C", "critical_C", "peak_no_action_C", "time_to_warning_h",
                                     "time_to_critical_h", "days_reaching_critical", "detected_after_h", "lead_to_warning_h",
                                     "lead_to_critical_h", "recommended_response", "peak_with_response_C",
                                     "cost_no_action/day", "cost_with_response/day"] if c in pt.columns]], **STRETCH)
        if pt_resp is not None and len(pt_resp):
            zp = st.selectbox("Responses for zone", list(pt["zone"]), key="resp_zone")
            rr = pt_resp[pt_resp["zone"] == zp].drop(columns=["zone"])
            bars(rr, "response", ["total_cost"], f"{zp}: expected cost per response (lower is better)", "cost / day")
            st.dataframe(rr.style.apply(lambda r: ["font-weight:bold;background-color:#c8ecc8;color:#000" if r.get("recommended") else ""] * len(r),
                                        axis=1), **STRETCH)
        with st.expander("Saved charts"):
            images(outdir, "*_protect.png")

# ---- Forecast
with tabs[2]:
    if fc is None:
        st.write("No forecast output (module not run).")
    else:
        f = pick_scope(fc, "fc_scope")
        zsel = st.selectbox("Zone", sorted(f["zone"].unique()), key="fc_zone")
        z = f[f["zone"] == zsel].sort_values("horizon_h")
        lines(z, "horizon_h", ["MAE", "persistence_MAE", "ridge_MAE", "lgbm_MAE"], f"{zsel}: hold-out MAE vs horizon [C]", "MAE [C]")
        cols = [c for c in ["horizon_h", "MAE", "RMSE", "R2", "skill_vs_persistence_%", "PI_level_%", "PI_coverage_%", "PI_width_C"] if c in z.columns]
        st.dataframe(z[cols], **STRETCH)
        for fn, t in (("cv_forecast_summary.csv", "Rolling-origin cross-validation (global model)"),
                      ("scope_comparison_forecast.csv", "Global vs per-zone MAE"),
                      ("zero_shot_forecast.csv", "Zero-shot transfer")):
            d = read_csv(outdir, fn)
            if d is not None:
                st.subheader(t); st.dataframe(d, **STRETCH)
        with st.expander("Saved charts"):
            images(outdir, "*_forecast_12h*.png")

        st.subheader("Live forecast with 90% interval (saved models, no retraining)")
        bpaths = {s: p for s, p in (("global", os.path.join(outdir, "models_global.joblib")),
                                    ("per-zone", os.path.join(outdir, f"models_{zsel.lower()}.joblib"))) if os.path.exists(p)}
        if csv and bpaths:
            sc = st.radio("Models", list(bpaths), horizontal=True, key="fan_scope")
            b = load_bundle(bpaths[sc], os.path.getmtime(bpaths[sc]))
            if "forecast" in b:
                dfp = load_df(csv, os.path.getmtime(csv))
                n = len(dfp)
                i0 = st.slider("Forecast issued at row (hold-out period)", int(n * 0.85), n - 60, int(n * 0.9), step=4)
                fan = SE2.forecast_fan(dfp, b, zsel, i0, live_args(outdir, csv))
                if len(fan):
                    t_col = SE2.temp_col(zsel)
                    if HAS_PLOTLY:
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=fan["horizon_h"], y=fan["hi"], line=dict(width=0), showlegend=False))
                        fig.add_trace(go.Scatter(x=fan["horizon_h"], y=fan["lo"], fill="tonexty", line=dict(width=0),
                                                 fillcolor="rgba(214,39,40,0.2)", name="prediction interval"))
                        fig.add_trace(go.Scatter(x=fan["horizon_h"], y=fan["pred"], mode="lines+markers", name="forecast", line=dict(color="#d62728")))
                        fig.add_trace(go.Scatter(x=fan["horizon_h"], y=fan["actual"], mode="lines+markers", name="actual", line=dict(color="black")))
                        fig.update_layout(xaxis_title="hours ahead", yaxis_title=f"{t_col} [C]", height=380, margin=dict(t=30, b=30))
                        st.plotly_chart(fig, **STRETCH)
                    else:
                        st.line_chart(fan.set_index("horizon_h")[["lo", "pred", "hi", "actual"]])
                    st.caption(f"Actual temperature stayed inside the interval for {100 * ((fan['actual'] >= fan['lo']) & (fan['actual'] <= fan['hi'])).mean():.0f}% of these horizons.")
            else:
                st.caption("Forecast module was not run for these models.")

# ---- Prescriptive
with tabs[3]:
    if pr is None:
        st.write("No prescriptive output (module not run, or the setpoint column was missing/constant - see Log).")
    else:
        p = pick_scope(pr, "pr_scope")
        bars(p, "zone", ["cost_saving_%", "saving_vs_rule_%", "saving_vs_actual_replay_%"], "Cost saving per zone [%]", "%")
        st.dataframe(p.drop(columns=["best_schedule"], errors="ignore"), **STRETCH)
        if mpc_df is not None:
            st.subheader("Closed-loop MPC vs open-loop plan vs baseline (plant = model + random disturbance)")
            m = pick_scope(mpc_df, "mpc_scope")
            bars(m, "zone", ["viol_degh_base", "viol_degh_openloop", "viol_degh_mpc"], "Comfort violation [deg-C hours outside band]", "deg-h")
            bars(m, "zone", ["mpc_cost_saving_vs_base_%", "openloop_cost_saving_vs_base_%"], "Cost saving vs baseline under disturbance [%]", "%")
            st.dataframe(m, **STRETCH)
        with st.expander("Saved charts"):
            images(outdir, "*_prescriptive*.png")
            images(outdir, "*_mpc.png")

# ---- Anomaly
with tabs[4]:
    if an is None:
        st.write("No anomaly output (module not run).")
    else:
        s = pick_scope(an, "an_scope")
        st.dataframe(s, **STRETCH)
        ev = read_csv(outdir, "anomaly_events.csv")
        if ev is not None:
            st.subheader("Detected events"); st.dataframe(ev, **STRETCH)
        if sweep is not None:
            st.subheader("Detection delay by fault type and magnitude")
            sw = pick_scope(sweep, "sw_scope")
            zs = st.selectbox("Zone", sorted(sw["zone"].unique()), key="sw_zone")
            sz = sw[sw["zone"] == zs]
            c1, c2 = st.columns(2)
            for col, det, t in ((c1, "delay_rolling_h", "Rolling-mean detector [h]"), (c2, "delay_cusum_h", "CUSUM detector [h]")):
                pv = sz.pivot_table(index="magnitude_C", columns="fault", values=det)
                with col:
                    lines(pv.reset_index(), "magnitude_C", list(pv.columns), t, "hours to alarm")
            st.caption("Missing points = fault not detected. " + " | ".join(f"{k}: {v}" for k, v in SE2.FAULT_DESC.items()))
        with st.expander("Saved charts"):
            images(outdir, "*_anomaly*.png")

        st.subheader("Live fault injection (saved digital twin, no retraining)")
        zl = st.selectbox("Zone", sorted(an["zone"].unique()), key="live_zone")
        bp = {s_: p_ for s_, p_ in (("global", os.path.join(outdir, "models_global.joblib")),
                                    ("per-zone", os.path.join(outdir, f"models_{zl.lower()}.joblib"))) if os.path.exists(p_)}
        if csv and bp:
            c = st.columns(3)
            sc = c[0].radio("Twin", list(bp), horizontal=True, key="live_scope")
            kind = c[1].selectbox("Fault type", SE2.FAULT_KINDS, format_func=lambda k: f"{k} - {SE2.FAULT_DESC[k]}")
            mag = c[2].slider("Magnitude [C]", 0.25, 4.0, 2.0, 0.25)
            b = load_bundle(bp[sc], os.path.getmtime(bp[sc]))
            if "anomaly" in b:
                dfp = load_df(csv, os.path.getmtime(csv))
                d, info = SE2.live_fault_demo(dfp, b, zl, live_args(outdir, csv), kind, mag)
                m = st.columns(3)
                fmt = lambda v: "not detected" if np.isnan(v) else f"{v:.2f} h"
                m[0].metric("Rolling-mean alarm after", fmt(info["delay_rolling_h"]))
                m[1].metric("CUSUM alarm after", fmt(info["delay_cusum_h"]))
                m[2].metric("First early warning at", fmt(info["first_warning_h"]))
                if HAS_PLOTLY:
                    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                                        subplot_titles=("Zone temperature: measured vs healthy twin", "Residual and alarms"))
                    fig.add_trace(go.Scatter(x=d["hours"], y=d["actual"], name="measured (faulty)", line=dict(color="#d62728")), 1, 1)
                    fig.add_trace(go.Scatter(x=d["hours"], y=d["expected"], name="twin (expected)", line=dict(color="#1f77b4")), 1, 1)
                    fig.add_trace(go.Scatter(x=d["hours"], y=d["residual"], name="rolling residual", line=dict(color="black")), 2, 1)
                    for sgn in (1, -1):
                        fig.add_trace(go.Scatter(x=d["hours"], y=sgn * d["thr"], name="threshold", showlegend=sgn == 1,
                                                 line=dict(color="orange", dash="dash")), 2, 1)
                    al = d[d["alarm"]]
                    fig.add_trace(go.Scatter(x=al["hours"], y=al["residual"], mode="markers", name="ALARM", marker=dict(color="red", size=6)), 2, 1)
                    fig.add_vline(x=0, line_dash="dot", line_color="red")
                    fig.update_xaxes(title_text="hours since fault onset", row=2, col=1)
                    fig.update_layout(height=620, margin=dict(t=40, b=30))
                    st.plotly_chart(fig, **STRETCH)
                else:
                    st.line_chart(d.set_index("hours")[["actual", "expected"]])
                    st.line_chart(d.set_index("hours")[["residual", "thr"]])

# ---- Explainability
with tabs[5]:
    if not images(outdir, "shap_*.png"):
        st.write("No SHAP output (disabled or no models trained).")

# ---- Log
with tabs[6]:
    st.code(res["log"] or "(no output)", language="text")

# ---- Downloads
with tabs[7]:
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(glob.glob(os.path.join(outdir, "*"))):
            if os.path.basename(f) != "dataset_used.csv":
                z.write(f, os.path.basename(f))
    st.download_button("Download all outputs (zip: charts, CSVs, models)", zbuf.getvalue(),
                       file_name="se2_outputs.zip", mime="application/zip")
    if st.button(f"Save this run as the instant-demo cache ('{CACHE_DIR}/')"):
        if os.path.abspath(outdir) != os.path.abspath(CACHE_DIR):
            shutil.rmtree(CACHE_DIR, ignore_errors=True)
            shutil.copytree(outdir, CACHE_DIR)
        st.success(f"Saved. Next time choose 'Load saved results' - everything (including the live demos) opens instantly.")
