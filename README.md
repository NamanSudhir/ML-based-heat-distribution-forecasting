# Smart HVAC: Forecasting, Anomaly Detection and Equipment Protection

Predicts the temperature of each machine zone in a factory up to 12 hours ahead, flags cooling faults early, and recommends a response before equipment overheats. Finalist project, Schneider Electric Hackathon.

**Hold-out forecast error, across six zones** (quick `--fast` run, simulated building data):

| Horizon | Model MAE (°C) | "No change" baseline (°C) | Error reduction |
|---|---|---|---|
| 15 min | 0.02–0.03 | 0.07–0.09 | 59–73% |
| 1 h | 0.05–0.08 | 0.22–0.35 | 76–80% |
| 12 h | 0.35–0.69 | 1.16–1.86 | 63–70% |

![12-hour temperature forecast for the welding zone](docs/welding_forecast.png)

## What it does

Using 15-minute building data, the pipeline:

- **Forecasts** each zone's temperature from 15 min up to 12 h ahead, with conformal 90% prediction intervals.
- **Alerts** before a zone reaches its equipment warning or critical temperature limit.
- **Detects cooling faults** early using a digital twin of the healthy system plus residual and CUSUM detectors.
- **Protects equipment** by simulating AC failures with a physics heat-balance twin. It estimates the time to each limit and recommends the cheapest response that keeps the machines safe.
- Optionally **optimises** setpoints for energy cost and CO2 with robust receding-horizon MPC.

It runs as a command-line pipeline (`SE2.py`) or as a Streamlit web app (`app.py`).

## Project structure

| File | Description |
|---|---|
| `SE2.py` | Core pipeline: feature engineering, XGBoost forecasting, conformal intervals, anomaly detection, protection planner, optional MPC optimiser. Runs from the command line and can be imported by the app. |
| `app.py` | Streamlit dashboard to run the pipeline or open saved results, with tabs for Overview, Forecast, Prescriptive, Anomaly, Explainability, Log and Downloads. |
| `DATASET.csv` | One year of 15-minute data (35,040 rows): calendar fields, outdoor dry-bulb temperature, and per-zone temperature, humidity, heat gains and PTAC electricity and cooling rates. |
| `requirements.txt` | Python dependencies. |

### Zones and default machine limits

| Zone | Warning / Critical (°C) | Equipment |
|---|---|---|
| CONTROL | 27 / 32 | PLCs, HMIs, servers |
| ELECTRICAL | 30 / 35 | Drives, switchgear, UPS |
| MACHINING | 28 / 32 | CNC machines |
| ASSEMBLY | 28 / 32 | Assembly tools, conveyors, test benches |
| WELDING | 30 / 35 | Welding power sources |
| STORAGE | 30 / 35 | Stored materials, adhesives, battery packs |

Override the limits with `--limits "WELDING=31/36,CONTROL=26/30"`.

## Installation

```bash
git clone https://github.com/NamanSudhir/ML-based-heat-distribution-forecasting.git
cd ML-based-heat-distribution-forecasting
```

Requires Python 3.10 or newer (developed on 3.11).

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

`lightgbm` and `plotly` are optional. Without them, the pipeline skips the LightGBM baseline and the app uses Streamlit's built-in charts.

## Usage

### Command line

Quick demo run:

```bash
python SE2.py --csv DATASET.csv --fast --outdir out
```

Results (CSVs, PNG plots, saved models, `run_config.json` and `run_log.txt`) are written to `--outdir`.

Common options:

| Option | Default | Description |
|---|---|---|
| `--modules` | `forecast,anomaly,protect` | Modules to run. Add `prescriptive` for the energy-cost/CO2 optimiser. |
| `--zone` | `ALL` | One zone or `ALL`. |
| `--scope` | `global` | `global` (one pooled model), `per-zone`, or `both` (benchmark). |
| `--fast` | off | Fewer trees for a faster demo run. |
| `--horizons` | `1-48` | Forecast horizons in 15-min steps (e.g. `1,4,8,48` or `1-48`). |
| `--issue-at` | latest | Forecast issue time, `"MM-DD HH:MM"`. |
| `--alpha` | `0.10` | Conformal miscoverage (0.10 = 90% intervals). |
| `--weather-noise` | `1.0` | Weather-forecast error sd in °C (0 = perfect foresight). |
| `--cv-folds` | `0` | Rolling-origin cross-validation folds. |
| `--zero-shot` | off | Leave-one-zone-out transfer test. |
| `--mpc` | off | Also run the closed-loop MPC test (slower). |
| `--no-baselines` / `--no-explain` / `--no-coupling` | | Skip Ridge/LightGBM baselines, SHAP plots, or the neighbour-zone feature. |

Run `python SE2.py --help` for the full list, including protection costs, tariff and carbon inputs, and anomaly detector settings.

### Main outputs

- `zone_forecast_now.csv`: forecast per zone at the issue time
- `zone_forecast_holdout.csv`: forecasts for every hold-out timestamp
- `equipment_alerts.csv`: alerts against the machine limits
- `protect_summary.csv`, `protect_responses.csv`: AC-failure scenarios and recommended responses
- `models_*.joblib`: trained models, reused by the app for live forecasts and fault injection

### Web app

```bash
streamlit run app.py
```

In the sidebar:

- **Run pipeline**: upload a CSV or give its path, choose zone, modules and settings, then run.
- **Load saved results**: open a finished run folder (default `demo_cache/`) without retraining.

The **Risk & protection** tab shows:

- current equipment alerts per zone, with drivers
- the 12-hour forecast against the warning and critical limits, and the probability of exceeding each one
- alert counts over the hold-out period
- a live risk check using the saved models
- AC-failure scenarios with the recommended response and its cost

It needs the `forecast` and `protect` modules, which run by default. Protection settings (limits, fault size, repair time, costs) are under **Equipment protection / risk** in the sidebar.

After a run, use **Save this run as the instant-demo cache** to make it the default saved result.

## Data format

The input CSV has one row per 15-minute step. It needs `Month`, `Day`, `Hour`, `Minute` and `DayType` columns, `Site Outdoor Air Drybulb Temperature [C]`, and EnergyPlus-style per-zone columns such as `ZONE_<NAME> | ... [C]` and `PTAC_<NAME> | Zone Packaged Terminal Air Conditioner Electricity Rate [W]`. See `DATASET.csv` for the full layout.

## Limitations

- The data is one simulated year for one building, not live sensor data.
- Nominal 90% prediction intervals cover 80–88% at the 15-minute horizon, so they are slightly too narrow there.
- In the default AC-failure scenario (total loss for 4 hours), no zone reaches its warning limit. Harsher scenarios need a longer repair time or tighter limits.
