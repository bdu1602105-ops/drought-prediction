# app.py
# Drought Risk Prediction and Crop Advisory Dashboard
# Compatible with artifacts produced by train_model.py in the supplied training project.

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore", category=UserWarning)

st.set_page_config(
    page_title="Drought Intelligence | Risk & Crop Advisory",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# Theme and constants
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp { background: #07110d; color: #edf5ef; }
      [data-testid="stSidebar"] { background: #0c1912; border-right: 1px solid #1e3828; }
      [data-testid="stHeader"] { background: rgba(7,17,13,.92); }
      h1, h2, h3 { font-family: 'Manrope', sans-serif; letter-spacing: -.025em; }
      .hero {
        padding: 1.45rem 1.6rem; border: 1px solid #244632;
        border-radius: 18px; background: linear-gradient(120deg,#102b1b,#102019 58%,#172b1d);
        margin-bottom: 1.2rem;
      }
      .eyebrow { color: #69d391; text-transform: uppercase; letter-spacing: .14em;
        font-size: .72rem; font-weight: 700; }
      .hero h1 { margin: .25rem 0 .35rem 0; font-size: 2.15rem; }
      .hero p { color: #b6c9bb; margin: 0; }
      .metric-card {
        background: #102018; border: 1px solid #244632; border-radius: 15px;
        padding: 1rem 1.1rem; min-height: 112px;
      }
      .metric-label { color: #a8c0ae; font-size: .82rem; }
      .metric-value { color: #f1fff4; font-family: 'Manrope'; font-size: 1.8rem;
        font-weight: 800; margin-top: .25rem; }
      .metric-note { color: #7fa98b; font-size: .76rem; margin-top: .1rem; }
      .section-kicker { color: #68d28f; font-size: .75rem; letter-spacing: .12em;
        text-transform: uppercase; font-weight: 700; margin-bottom: -.35rem; }
      .info-card { background: #0e1d15; border: 1px solid #203c2b; border-radius: 14px;
        padding: 1rem 1.1rem; }
      .risk-pill { display:inline-block; padding:.3rem .7rem; border-radius:99px;
        font-size:.78rem; font-weight:700; }
      div[data-testid="stPlotlyChart"] { border: 1px solid #203c2b; border-radius: 14px;
        padding: .35rem; background: #0c1912; }
      .small-muted { color: #a5b9aa; font-size: .85rem; }
      div.stButton > button[kind="primary"] { background:#1d9d57; border-color:#1d9d57; }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_NUMERIC = [
    "Rainfall_mm", "Max_Temp_C", "Min_Temp_C",
    "Humidity_pct", "Evapotranspiration_mm", "Soil_Moisture_pct",
]
CAT_FEATURES = ["Region", "Agro_Ecological_Zone"]
ENGINEERED = [
    "Mean_Temp_C", "Temperature_Range_C",
    "Rainfall_Anomaly_pct", "SPI_3_Month",
]
MODEL_FEATURES = CAT_FEATURES + BASE_NUMERIC + ENGINEERED
RISK_COLORS = {
    "No Drought": "#43c77a",
    "Moderate Drought": "#f2b84b",
    "Severe Drought": "#f06464",
}
RISK_EMOJI = {"No Drought": "🟢", "Moderate Drought": "🟠", "Severe Drought": "🔴"}

# ---------------------------------------------------------------------
# Artifact discovery / loading
# ---------------------------------------------------------------------
def find_file(filename):
    candidates = [
        Path(filename),
        Path("outputs") / filename,
        Path("output") / filename,
        Path("artifacts") / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


@st.cache_resource(show_spinner="Loading trained drought model...")
def load_model(model_path, modified_time):
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def load_artifacts(artifact_path, modified_time):
    with open(artifact_path, "r", encoding="utf-8") as file:
        return json.load(file)


model_file = find_file("drought_model.pkl")
artifact_file = find_file("model_artifacts.json")
if model_file is None or artifact_file is None:
    st.error(
        "Model files were not found. Upload **drought_model.pkl** and "
        "**model_artifacts.json** to the repository root or an `outputs/` folder."
    )
    st.code(
        "drought-prediction/\n"
        "├── app.py\n"
        "├── requirements.txt\n"
        "├── runtime.txt\n"
        "└── outputs/\n"
        "    ├── drought_model.pkl\n"
        "    └── model_artifacts.json"
    )
    st.stop()

try:
    model = load_model(str(model_file), model_file.stat().st_mtime)
    artifacts = load_artifacts(str(artifact_file), artifact_file.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not load the trained model: {type(exc).__name__}: {exc}")
    st.warning(
        "The Python, scikit-learn, XGBoost and NumPy versions used to load the "
        "model must be compatible with the versions used to train and save it. "
        "Use Python 3.12 and the pinned requirements supplied with this app."
    )
    st.stop()

risk_labels = [str(x) for x in artifacts.get("risk_labels", [])]
if not risk_labels:
    st.error("`risk_labels` is missing from model_artifacts.json. Please rerun training.")
    st.stop()

options = artifacts.get("categorical_options", {})
regions = options.get("Region", [])
# Keep the complete set of agro-ecological zones available in the UI.
# "Woina Dega" is the category spelling used by the training dataset;
# it is also commonly referred to as Wenadega / Woyna Dega.
trained_zones = list(options.get("Agro_Ecological_Zone", []))
zones = list(trained_zones)
for required_zone in ["Bereha", "Kolla", "Woina Dega", "Dega"]:
    if required_zone not in zones:
        zones.append(required_zone)
zones_by_region = artifacts.get("zones_by_region", {})
numeric_ranges = artifacts.get("numeric_ranges", {})
spi_reference = artifacts.get("spi_reference", {})
metrics = pd.DataFrame(artifacts.get("metrics", []))
best_model_name = artifacts.get("best_model_name", "Selected model")

# ---------------------------------------------------------------------
# Feature preparation: must match train_model.py
# ---------------------------------------------------------------------
def make_model_frame(raw_df):
    """Build exactly the feature columns expected by the saved sklearn Pipeline."""
    frame = raw_df.copy()
    for col in CAT_FEATURES:
        if col not in frame:
            frame[col] = "Unknown"
        frame[col] = frame[col].fillna("Unknown").astype(str)

    for col in BASE_NUMERIC:
        if col not in frame:
            frame[col] = np.nan
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    frame["Mean_Temp_C"] = (frame["Max_Temp_C"] + frame["Min_Temp_C"]) / 2
    frame["Temperature_Range_C"] = frame["Max_Temp_C"] - frame["Min_Temp_C"]

    rain_median = float(spi_reference.get("rain_median", 0) or 0)
    rain_mean = float(spi_reference.get("rain_mean", 0) or 0)
    rain_std = float(spi_reference.get("rain_std", 1) or 1)
    if rain_median:
        frame["Rainfall_Anomaly_pct"] = (
            (frame["Rainfall_mm"] - rain_median) / rain_median * 100
        )
    else:
        frame["Rainfall_Anomaly_pct"] = 0.0
    frame["SPI_3_Month"] = (frame["Rainfall_mm"] - rain_mean) / rain_std

    return frame[MODEL_FEATURES]


def predict_frame(raw_df):
    model_frame = make_model_frame(raw_df)
    encoded_predictions = model.predict(model_frame)
    decoded_predictions = [risk_labels[int(i)] for i in encoded_predictions]
    probabilities = model.predict_proba(model_frame)
    probability_df = pd.DataFrame(probabilities, columns=risk_labels, index=raw_df.index)
    return decoded_predictions, probability_df


def numeric_input(label, column, default_fallback=0.0):
    bounds = numeric_ranges.get(column, {})
    min_value = float(bounds.get("min", default_fallback))
    max_value = float(bounds.get("max", max(default_fallback + 1, 100)))
    median = float(bounds.get("median", default_fallback))
    if not np.isfinite(min_value):
        min_value = default_fallback
    if not np.isfinite(max_value) or max_value <= min_value:
        max_value = min_value + 1
    if not np.isfinite(median):
        median = (min_value + max_value) / 2
    # A modest margin allows users to explore values beyond the training range.
    span = max_value - min_value
    return st.number_input(
        label,
        min_value=float(min_value - span * 0.25),
        max_value=float(max_value + span * 0.25),
        value=float(np.clip(median, min_value - span * 0.25, max_value + span * 0.25)),
        step=0.1,
        help=f"Training-data range: {min_value:.2f} to {max_value:.2f}",
    )


def chart_layout(fig, height=340):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#dcebe0", family="DM Sans"),
        margin=dict(l=18, r=18, t=42, b=18),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="#20382a", zerolinecolor="#20382a")
    fig.update_yaxes(gridcolor="#20382a", zerolinecolor="#20382a")
    return fig


def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def hero(number, title, subtitle, visual):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">DROUGHT INTELLIGENCE / {number}</div>'
        f'<h1>{visual} &nbsp;{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# Risk Analysis helpers (page 03)
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
      .src-badge { display:inline-block; border-radius:6px; padding:.12rem .55rem;
        font-size:.68rem; font-weight:800; letter-spacing:.08em; vertical-align:middle;
        margin-left:.35rem; }
      .src-obs   { color:#43c77a; border:1px solid #43c77a; background:rgba(67,199,122,.10); }
      .src-syn   { color:#e9b44c; border:1px solid #e9b44c; background:rgba(233,180,76,.10); }
      .src-train { color:#68a9e8; border:1px solid #68a9e8; background:rgba(104,169,232,.10); }
      .src-ref   { color:#c9a7e8; border:1px solid #c9a7e8; background:rgba(201,167,232,.10); }
      .demo-banner { border:1px dashed #e9b44c; background:rgba(233,180,76,.08);
        border-radius:12px; padding:.75rem 1rem; color:#f3dca8; margin:.4rem 0 1rem 0; }
      .crop-chip { display:inline-block; border-radius:99px; padding:.3rem .8rem;
        margin:.18rem .3rem .18rem 0; font-weight:700; font-size:.9rem; }
      .card-label { font-size:.7rem; letter-spacing:.12em; text-transform:uppercase;
        color:#a8c0ae; font-weight:700; margin-bottom:.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

ZONE_ORDER = ["Bereha", "Kolla", "Woina Dega", "Dega"]
ZONE_ORDER += [z for z in zones if z not in ZONE_ORDER]
ZONE_INFO = {
    "Bereha": "Hot arid lowland · below ~500 m",
    "Kolla": "Warm semi-arid lowland · ~500–1,500 m",
    "Woina Dega": "Temperate mid-altitude (Wenadega) · ~1,500–2,300 m",
    "Dega": "Cool highland · ~2,300–3,200 m",
}
ZONE_COLORS = {"Bereha": "#e07a5f", "Kolla": "#f2cc8f", "Woina Dega": "#81b29a", "Dega": "#7fa7d9"}
HEATMAP_SCALE = [[0.0, "#0f2418"], [0.25, "#2f5a3a"], [0.5, "#b8913a"],
                 [0.75, "#d2662f"], [1.0, "#c0392b"]]
SOURCE_OBS, SOURCE_SYN = "Observed", "Synthetic demo"


def risk_rank(label):
    """0 = no drought, 1 = moderate/mild, 2 = severe/extreme."""
    text = str(label).lower()
    if "severe" in text or "extreme" in text:
        return 2
    if "moderate" in text or "mild" in text:
        return 1
    if text.startswith("no"):
        return 0
    return 1


RISK_ORDER = sorted(risk_labels, key=risk_rank)
CANONICAL_RISK = {0: "No Drought", 1: "Moderate Drought", 2: "Severe Drought"}

# Agronomic reference list. ILLUSTRATIVE general guidance written for this dashboard;
# it is NOT derived from the training dataset. Confirm with local extension services.
CROP_GUIDE = {
    "Bereha": {
        "No Drought": (["Sorghum", "Sesame (riverine/irrigated)", "Cowpea"],
                       "Use the good season for grain and build fodder reserves."),
        "Moderate Drought": (["Pearl millet", "Short-cycle cowpea", "Drought-tolerant fodder grasses"],
                             "Reduce rainfed area; prioritise fodder and water harvesting."),
        "Severe Drought": (["Fodder only where moisture allows", "Pearl millet (water-harvesting sites)"],
                           "Avoid rainfed grain; protect livestock with feed and water reserves."),
    },
    "Kolla": {
        "No Drought": (["Maize", "Sorghum", "Sesame", "Groundnut"],
                       "Full-season varieties are viable; consider cash crops."),
        "Moderate Drought": (["Early-maturing sorghum", "Cowpea", "Mung bean"],
                             "Shift maize area to sorghum; tie-ridge to hold soil moisture."),
        "Severe Drought": (["Pearl millet", "Cowpea", "Mung bean"],
                           "Plant only the hardiest short-cycle crops; plan for replanting."),
    },
    "Woina Dega": {
        "No Drought": (["Teff", "Maize", "Wheat", "Faba bean"],
                       "Normal cropping calendar; optimise fertiliser timing."),
        "Moderate Drought": (["Early teff varieties", "Chickpea (residual moisture)", "Sorghum"],
                             "Use early varieties; plant chickpea on residual moisture."),
        "Severe Drought": (["Chickpea", "Grass pea", "Early-maturing sorghum"],
                           "Rely on drought-hardy pulses; delay high-input crops."),
    },
    "Dega": {
        "No Drought": (["Wheat", "Barley", "Faba bean", "Field pea"],
                       "Normal highland rotation; watch for waterlogging and frost."),
        "Moderate Drought": (["Early barley", "Lentil", "Field pea"],
                             "Barley tolerates dry spells better than wheat; mulch to conserve moisture."),
        "Severe Drought": (["Early-maturing barley", "Grass pea", "Lentil"],
                           "Minimise inputs on rainfed fields; prioritise food-security crops."),
    },
}

# Where each zone's synthetic inputs sit inside the training range (0 = min, 1 = max).
ZONE_CLIMATE = {
    "Bereha":     {"rain": .15, "temp": .85, "hum": .20, "et": .85, "soil": .15},
    "Kolla":      {"rain": .35, "temp": .65, "hum": .40, "et": .65, "soil": .35},
    "Woina Dega": {"rain": .60, "temp": .45, "hum": .60, "et": .45, "soil": .60},
    "Dega":       {"rain": .75, "temp": .25, "hum": .75, "et": .30, "soil": .70},
}
CLIMATE_KEY = {"Rainfall_mm": "rain", "Max_Temp_C": "temp", "Min_Temp_C": "temp",
               "Humidity_pct": "hum", "Evapotranspiration_mm": "et", "Soil_Moisture_pct": "soil"}
FALLBACK_RANGES = {"Rainfall_mm": (0, 300), "Max_Temp_C": (15, 42), "Min_Temp_C": (2, 28),
                   "Humidity_pct": (10, 95), "Evapotranspiration_mm": (1, 10),
                   "Soil_Moisture_pct": (5, 60)}
SYN_SIZES = {"Bereha": 150, "Kolla": 220, "Woina Dega": 260, "Dega": 200}


def src_badge(source):
    css = {SOURCE_OBS: "src-obs", SOURCE_SYN: "src-syn",
           "training": "src-train", "reference": "src-ref"}[source]
    text = {SOURCE_OBS: "OBSERVED", SOURCE_SYN: "SYNTHETIC DEMO",
            "training": "TRAINING DATASET", "reference": "ILLUSTRATIVE REFERENCE"}[source]
    return f'<span class="src-badge {css}">{text}</span>'


def provenance_badges(frame):
    kinds = set(frame["Data_Source"].unique()) if len(frame) else set()
    html = "".join(src_badge(k) for k in [SOURCE_OBS, SOURCE_SYN] if k in kinds)
    if len(kinds) == 2:
        share = (frame["Data_Source"] == SOURCE_SYN).mean()
        html += f' <span class="small-muted">({share:.0%} synthetic)</span>'
    return html


@st.cache_data(show_spinner="Generating synthetic demonstration records...")
def make_synthetic_predictions(_model, artifact_mtime, seed=42):
    """Run the trained model on randomly generated weather inputs (clearly synthetic)."""
    rng = np.random.default_rng(seed)
    rows = []
    for zone_name in ZONE_ORDER:
        n = SYN_SIZES.get(zone_name, 150)
        climate = ZONE_CLIMATE.get(zone_name, {k: .5 for k in ["rain", "temp", "hum", "et", "soil"]})
        compatible = [r for r, zs in zones_by_region.items() if zone_name in [str(z) for z in zs]]
        region_pool = compatible or regions or ["Unknown"]
        block = {"Region": rng.choice(region_pool, size=n), "Agro_Ecological_Zone": zone_name}
        for col in BASE_NUMERIC:
            bounds = numeric_ranges.get(col, {})
            lo = float(bounds.get("min", FALLBACK_RANGES[col][0]))
            hi = float(bounds.get("max", FALLBACK_RANGES[col][1]))
            if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
                lo, hi = FALLBACK_RANGES[col]
            span = hi - lo
            centre = lo + climate[CLIMATE_KEY[col]] * span
            if col == "Min_Temp_C":
                centre -= 0.15 * span
            block[col] = np.clip(rng.normal(centre, 0.18 * span, n), lo, hi)
        rows.append(pd.DataFrame(block))
    synthetic = pd.concat(rows, ignore_index=True)
    hi_t = np.maximum(synthetic["Max_Temp_C"], synthetic["Min_Temp_C"])
    lo_t = np.minimum(synthetic["Max_Temp_C"], synthetic["Min_Temp_C"])
    synthetic["Max_Temp_C"], synthetic["Min_Temp_C"] = hi_t, lo_t

    preds, probs = predict_frame(synthetic)
    synthetic["Predicted_Drought_Risk"] = preds
    synthetic["Model_Confidence_Score"] = probs.max(axis=1).values
    for label in risk_labels:
        synthetic[f"Score_{str(label).replace(' ', '_')}"] = probs[label].values
    synthetic.insert(0, "Data_Source", SOURCE_SYN)
    return synthetic


@st.cache_data(show_spinner=False)
def cached_predict(frame, model_mtime):
    return predict_frame(frame)


def validate_batch(data):
    """Normalise and validate an uploaded CSV. Returns a clean DataFrame or None."""
    required_columns = CAT_FEATURES + BASE_NUMERIC
    data.columns = [str(c).strip() for c in data.columns]
    alias_lookup = {
        "region": "Region",
        "agro ecological zone": "Agro_Ecological_Zone",
        "agro-ecological zone": "Agro_Ecological_Zone",
        "agro_ecological_zone": "Agro_Ecological_Zone",
        "zone": "Agro_Ecological_Zone",
        "rainfall": "Rainfall_mm", "rainfall mm": "Rainfall_mm", "rainfall_mm": "Rainfall_mm",
        "maximum temperature": "Max_Temp_C", "max temperature": "Max_Temp_C", "max_temp_c": "Max_Temp_C",
        "minimum temperature": "Min_Temp_C", "min temperature": "Min_Temp_C", "min_temp_c": "Min_Temp_C",
        "relative humidity": "Humidity_pct", "humidity": "Humidity_pct", "humidity_pct": "Humidity_pct",
        "evapotranspiration": "Evapotranspiration_mm", "evapotranspiration_mm": "Evapotranspiration_mm",
        "soil moisture": "Soil_Moisture_pct", "soil_moisture_pct": "Soil_Moisture_pct",
    }
    rename_map = {}
    for col in data.columns:
        key = col.lower().replace("__", "_")
        rename_map[col] = alias_lookup.get(key, alias_lookup.get(key.replace("_", " "), col))
    data = data.rename(columns=rename_map)

    duplicate_cols = data.columns[data.columns.duplicated()].tolist()
    if duplicate_cols:
        st.error("The CSV has duplicate columns after header normalization: "
                 + ", ".join(map(str, duplicate_cols)))
        return None
    missing = [c for c in required_columns if c not in data.columns]
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
        st.caption("Required columns: " + ", ".join(required_columns))
        return None

    zone_aliases = {"wenadega": "Woina Dega", "woyna dega": "Woina Dega", "woina dega": "Woina Dega",
                    "woinadega": "Woina Dega", "weynadega": "Woina Dega", "wenad ega": "Woina Dega",
                    "weyna dega": "Woina Dega", "bereha": "Bereha", "kolla": "Kolla", "dega": "Dega"}
    data["Agro_Ecological_Zone"] = (
        data["Agro_Ecological_Zone"].fillna("Unknown").astype(str).str.strip()
        .apply(lambda value: zone_aliases.get(value.lower(), value))
    )

    invalid_numeric, blank_numeric = {}, {}
    for col in BASE_NUMERIC:
        original = data[col]
        converted = pd.to_numeric(original, errors="coerce")
        invalid_mask = original.notna() & original.astype(str).str.strip().ne("") & converted.isna()
        if invalid_mask.any():
            invalid_numeric[col] = (invalid_mask[invalid_mask].index[:10] + 2).tolist()
        blank_mask = original.isna() | original.astype(str).str.strip().eq("")
        if blank_mask.any():
            blank_numeric[col] = int(blank_mask.sum())
        data[col] = converted
    if invalid_numeric:
        st.error("Some weather/soil values are not numeric. Correct these CSV rows "
                 "(row numbers include the header):")
        for col, rows in invalid_numeric.items():
            st.write(f"- **{col}:** rows {', '.join(map(str, rows))}")
        return None
    if blank_numeric:
        st.warning("Blank numeric cells were found. The model's preprocessing will impute them; "
                   "results may be less reliable. "
                   + "; ".join(f"{k}: {v}" for k, v in blank_numeric.items()))

    unknown_messages = []
    for col, known_values in [("Region", regions), ("Agro_Ecological_Zone", trained_zones)]:
        known = {str(v).strip().lower() for v in known_values}
        supplied = set(data[col].fillna("Unknown").astype(str).str.strip().str.lower())
        unknown = sorted(v for v in supplied if v not in known and v != "unknown")
        if unknown:
            unknown_messages.append(f"{col}: {', '.join(unknown[:8])}")
    if unknown_messages:
        st.warning("The file contains categories not listed in the training metadata ({}). "
                   "The model may treat them as unseen categories, which can reduce prediction "
                   "reliability.".format("; ".join(unknown_messages)))

    range_warnings = []
    for col in BASE_NUMERIC:
        bounds = numeric_ranges.get(col, {})
        low, high = bounds.get("min"), bounds.get("max")
        if low is not None and high is not None:
            outside = data[col].notna() & ((data[col] < float(low)) | (data[col] > float(high)))
            if outside.any():
                range_warnings.append(f"{col}: {int(outside.sum())} row(s) outside "
                                      f"{float(low):.2f}–{float(high):.2f}")
    if range_warnings:
        st.warning("Some measurements are outside the training-data ranges. Predictions for these "
                   "rows are extrapolations: " + "; ".join(range_warnings))
    return data


def risk_heatmap(frame, selected_zone):
    counts = (frame.groupby(["Agro_Ecological_Zone", "Predicted_Drought_Risk"]).size()
              .unstack(fill_value=0).reindex(index=ZONE_ORDER, columns=RISK_ORDER, fill_value=0))
    syn = (frame[frame["Data_Source"] == SOURCE_SYN]
           .groupby(["Agro_Ecological_Zone", "Predicted_Drought_Risk"]).size()
           .unstack(fill_value=0).reindex(index=ZONE_ORDER, columns=RISK_ORDER, fill_value=0))
    totals = counts.sum(axis=1).replace(0, np.nan)
    pct = counts.div(totals, axis=0) * 100

    text, hover = [], []
    for z in ZONE_ORDER:
        t_row, h_row = [], []
        for r in RISK_ORDER:
            p, n, s = pct.loc[z, r], int(counts.loc[z, r]), int(syn.loc[z, r])
            if np.isnan(p):
                t_row.append("<span style='color:#7fa98b'>No data</span>")
                h_row.append(f"<b>{z}</b><br>No predictions for this zone in the current view")
                continue
            dagger = " †" if s > 0 else ""
            t_row.append(f"<b>{p:.0f}%</b>{dagger}<br><span style='font-size:11px'>n = {n:,}</span>")
            if n == 0:
                prov = "no records"
            elif s == n:
                prov = "all synthetic demo"
            elif s == 0:
                prov = "all observed"
            else:
                prov = f"{s:,} of {n:,} synthetic demo"
            h_row.append(f"<b>{z} · {r}</b><br>{p:.1f}% of this zone's predictions"
                         f"<br>n = {n:,} ({prov})")
        text.append(t_row)
        hover.append(h_row)

    fig = go.Figure(go.Heatmap(
        z=pct.values, x=RISK_ORDER, y=ZONE_ORDER, zmin=0, zmax=100,
        colorscale=HEATMAP_SCALE, text=text, texttemplate="%{text}",
        textfont=dict(color="#ffffff", size=13), customdata=hover,
        hovertemplate="%{customdata}<extra></extra>", xgap=4, ygap=4,
        colorbar=dict(title="% of zone", ticksuffix="%", thickness=12, outlinewidth=0),
    ))
    if selected_zone in ZONE_ORDER:
        i = ZONE_ORDER.index(selected_zone)
        fig.add_shape(type="rect", xref="paper", yref="y", x0=0, x1=1,
                      y0=i - 0.5, y1=i + 0.5, line=dict(color="#ffffff", width=2.5))
    fig.update_yaxes(autorange="reversed", title=None, showgrid=False)
    fig.update_xaxes(side="top", title=None, showgrid=False)
    chart_layout(fig, 380)
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return fig


def stacked_prediction_counts(frame, selected_zone):
    agg = (frame.groupby(["Predicted_Drought_Risk", "Agro_Ecological_Zone", "Data_Source"])
           .size().rename("n").reset_index())
    fig = go.Figure()
    for zone_name in ZONE_ORDER:
        for source in [SOURCE_OBS, SOURCE_SYN]:
            sub = (agg[(agg["Agro_Ecological_Zone"] == zone_name) & (agg["Data_Source"] == source)]
                   .set_index("Predicted_Drought_Risk")["n"].reindex(RISK_ORDER, fill_value=0))
            if sub.sum() == 0:
                continue
            is_selected = zone_name == selected_zone
            fig.add_bar(
                x=RISK_ORDER, y=sub.values,
                name=zone_name + (" · synthetic" if source == SOURCE_SYN else " · observed"),
                legendgroup=zone_name,
                marker=dict(
                    color=ZONE_COLORS.get(zone_name, "#9aa59d"),
                    opacity=1.0 if is_selected else 0.35,
                    pattern=dict(shape="/" if source == SOURCE_SYN else "",
                                 fgcolor="rgba(7,17,13,.55)", size=7, solidity=0.35),
                    line=dict(color="#ffffff" if is_selected else "rgba(0,0,0,0)", width=1.5),
                ),
                hovertemplate=(f"<b>{zone_name}</b> · %{{x}}<br>%{{y:,}} predictions"
                               f"<br>{source}<extra></extra>"),
            )
    totals = frame.groupby("Predicted_Drought_Risk").size().reindex(RISK_ORDER, fill_value=0)
    for label, total in totals.items():
        fig.add_annotation(x=label, y=total, text=f"<b>{total:,}</b>", showarrow=False,
                           yshift=12, font=dict(color="#edf5ef"))
    chart_layout(fig, 380)
    fig.update_layout(barmode="stack", margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=-0.2, x=0, title=None, font=dict(size=11)))
    fig.update_yaxes(title="Number of predictions")
    fig.update_xaxes(title=None)
    return fig

# ---------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------
st.sidebar.markdown("## 🌾 Drought Intelligence")
st.sidebar.caption("Risk monitoring • Prediction • Crop advisory")
st.sidebar.divider()
pages = [
    "01  Overview Dashboard",
    "02  Drought Prediction",
    "03  Risk Analysis",
    "04  Crop Recommendation",
    "05  Agricultural Actions",
    "06  Model Performance",
]
page = st.sidebar.radio("NAVIGATION", pages, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.markdown("**Selected model**")
st.sidebar.markdown(f"### {best_model_name}")
if not metrics.empty and "Macro F1" in metrics:
    best_row = metrics.iloc[0]
    st.sidebar.metric("Test Macro F1", f"{float(best_row['Macro F1']):.3f}")
    st.sidebar.metric("Test accuracy", f"{float(best_row['Accuracy']):.3f}")
st.sidebar.caption(
    "SPI_3_Month is a rainfall z-score proxy calculated from training data, "
    "not official SPI."
)

# ---------------------------------------------------------------------
# PAGE 01 — Overview
# ---------------------------------------------------------------------
if page.startswith("01"):
    hero("01", "Overview Dashboard",
         "A clear view of the drought-risk model, its evaluation and decision-support workflow.",
         "🌍")

    if not metrics.empty:
        best_row = metrics.sort_values("CV Macro F1", ascending=False).iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("Selected model", best_model_name)
        with c2: metric_card("Test accuracy", f"{best_row['Accuracy']:.1%}")
        with c3: metric_card("Test Macro F1", f"{best_row['Macro F1']:.3f}")
        with c4: metric_card("Balanced accuracy", f"{best_row['Balanced Accuracy']:.1%}")
    else:
        st.info("Model evaluation metrics are not present in model_artifacts.json.")

    st.subheader("Drought intelligence at a glance")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("**Model comparison visual**")
        if not metrics.empty and {"Model", "Macro F1", "CV Macro F1"}.issubset(metrics.columns):
            melt = metrics.melt(
                id_vars="Model", value_vars=["Macro F1", "CV Macro F1"],
                var_name="Evaluation", value_name="Score"
            )
            fig = px.bar(
                melt, x="Model", y="Score", color="Evaluation", barmode="group",
                range_y=[0, 1], color_discrete_sequence=["#4ecb83", "#e9b44c"],
                title="Test Macro F1 vs cross-validation Macro F1"
            )
            st.plotly_chart(chart_layout(fig), use_container_width=True)
        else:
            st.info("Model comparison metrics will appear here after training.")
    with right:
        st.markdown("**Prediction workflow**")
        workflow = pd.DataFrame({
            "Stage": ["Weather & soil", "ML model", "Risk category", "Farm advice"],
            "Step": [1, 2, 3, 4],
            "Description": ["Enter local conditions", "XGBoost / selected model",
                            "No / Moderate / Severe", "Crop and mitigation guidance"],
        })
        fig = px.scatter(
            workflow, x="Step", y=[1, 1, 1, 1], text="Stage", size=[24, 24, 24, 24],
            color="Stage", hover_data=["Description"], title="Interactive decision pathway"
        )
        fig.update_traces(textposition="top center")
        fig.update_yaxes(visible=False)
        fig.update_xaxes(title="Workflow stage", tickvals=[1, 2, 3, 4])
        st.plotly_chart(chart_layout(fig, 340), use_container_width=True)

    st.markdown(
        '<div class="info-card"><b>Interpretation note</b><br>'
        '<span class="small-muted">The supplied workbook describes the drought labels as '
        'provisional, rule-derived labels. Reported scores measure agreement with those '
        'labels; they are not proof of independently verified real-world drought accuracy. '
        'Validate with observed drought records before operational use.</span></div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------
# PAGE 02 — Single prediction
# ---------------------------------------------------------------------
elif page.startswith("02"):
    hero("02", "Drought Prediction",
         "Enter local weather and soil conditions to estimate the drought-risk category.",
         "🔎")
    st.markdown("#### Location and environmental conditions")
    with st.form("single_prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            region = st.selectbox("Region", regions if regions else ["Unknown"])
            # Offer every agro-ecological zone present in the training dataset.
            # The model was trained with zone categories globally, not only
            # the zones observed for the currently selected region.
            zone_options = zones if zones else ["Unknown"]
            zone = st.selectbox(
                "Agro-ecological zone",
                zone_options,
                help=(
                    "Choose one of the four zones represented in the training data. "
                    "The dataset records Wenadega as 'Woina Dega'."
                ),
            )
            rainfall = numeric_input("Rainfall (mm)", "Rainfall_mm", 50)
            max_temp = numeric_input("Maximum temperature (°C)", "Max_Temp_C", 30)
        with c2:
            min_temp = numeric_input("Minimum temperature (°C)", "Min_Temp_C", 18)
            humidity = numeric_input("Humidity (%)", "Humidity_pct", 50)
            evap = numeric_input("Evapotranspiration (mm)", "Evapotranspiration_mm", 5)
            soil = numeric_input("Soil moisture (%)", "Soil_Moisture_pct", 30)
        submitted = st.form_submit_button("Predict drought risk", type="primary", use_container_width=True)

    if submitted:
        if min_temp > max_temp:
            st.error("Minimum temperature cannot be higher than maximum temperature.")
        else:
            one = pd.DataFrame([{
                "Region": region, "Agro_Ecological_Zone": zone,
                "Rainfall_mm": rainfall, "Max_Temp_C": max_temp,
                "Min_Temp_C": min_temp, "Humidity_pct": humidity,
                "Evapotranspiration_mm": evap, "Soil_Moisture_pct": soil,
            }])
            try:
                predictions, probs = predict_frame(one)
                predicted = predictions[0]
                confidence = float(probs.iloc[0][predicted])
                st.session_state["last_prediction"] = {
                    "risk": predicted, "confidence": confidence,
                    "region": region, "zone": zone,
                    "inputs": one.iloc[0].to_dict(),
                    "probabilities": probs.iloc[0].to_dict(),
                }
                st.divider()
                st.subheader("Prediction result")
                col1, col2 = st.columns([1, 1.35])
                with col1:
                    st.markdown(f"### {RISK_EMOJI.get(predicted, '🌾')} {predicted}")
                    st.metric("Model confidence", f"{confidence:.1%}")
                    st.caption("Confidence is the model's predicted class probability, not a guarantee.")
                with col2:
                    p = probs.iloc[0].rename_axis("Risk category").reset_index(name="Probability")
                    fig = px.bar(
                        p, x="Risk category", y="Probability", color="Risk category",
                        color_discrete_map=RISK_COLORS, range_y=[0, 1],
                        title="Predicted probability by drought-risk category"
                    )
                    st.plotly_chart(chart_layout(fig, 320), use_container_width=True)
            except Exception as exc:
                st.error(f"Prediction failed: {type(exc).__name__}: {exc}")

    if "last_prediction" in st.session_state:
        last = st.session_state["last_prediction"]
        st.caption(f"Last prediction: {last['region']} · {last['zone']} · {last['risk']}")

# ---------------------------------------------------------------------
# PAGE 03 — Agricultural drought-risk analysis
# ---------------------------------------------------------------------
elif page.startswith("03"):
    hero(
        "03",
        "Agricultural Risk Analysis",
        "Compare predicted drought risk across the four agro-ecological zones and get "
        "zone- and risk-specific crop guidance.",
        "📊",
    )

    # ---------------- Step 1: data source ----------------
    st.markdown('<div class="section-kicker">Step 1 · Choose the data</div>', unsafe_allow_html=True)
    st.markdown("#### Data source")

    observed = None
    with st.expander("Upload observed weather & soil measurements (CSV)", expanded=False):
        template_rows = []
        for zone_name in ["Bereha", "Kolla", "Woina Dega", "Dega"]:
            compatible_regions = [
                region_name for region_name, region_zones in zones_by_region.items()
                if zone_name in [str(z) for z in region_zones]
            ]
            template_rows.append({
                "Region": compatible_regions[0] if compatible_regions
                else (regions[0] if regions else "Unknown"),
                "Agro_Ecological_Zone": zone_name,
                "Rainfall_mm": 50.0, "Max_Temp_C": 30.0, "Min_Temp_C": 18.0,
                "Humidity_pct": 50.0, "Evapotranspiration_mm": 5.0, "Soil_Moisture_pct": 30.0,
            })
        t_left, t_right = st.columns([1, 2])
        with t_left:
            st.download_button(
                "⬇️ Download 4-zone CSV template",
                pd.DataFrame(template_rows).to_csv(index=False).encode("utf-8"),
                file_name="drought_prediction_4_zone_template.csv",
                mime="text/csv", use_container_width=True,
            )
        with t_right:
            st.caption("Columns: Region, Agro_Ecological_Zone and the six weather/soil measurements. "
                       "Wenadega / Woyna Dega are accepted and converted to the training spelling "
                       "**Woina Dega**.")

        uploaded = st.file_uploader("Choose weather and soil CSV", type=["csv"], key="risk_csv")
        if uploaded is not None:
            if uploaded.size > 20 * 1024 * 1024:
                st.error("This CSV is larger than 20 MB. Please split it into smaller files.")
            else:
                try:
                    raw = pd.read_csv(uploaded, encoding="utf-8-sig")
                    if raw.empty:
                        st.warning("The uploaded CSV contains no data rows.")
                    elif len(raw) > 100000:
                        st.error("The file contains more than 100,000 rows. Split it into smaller files.")
                    else:
                        clean = validate_batch(raw)
                        if clean is not None:
                            with st.spinner(f"Analyzing {len(clean):,} records..."):
                                preds, probs = cached_predict(clean, model_file.stat().st_mtime)
                            observed = clean.copy()
                            observed["Predicted_Drought_Risk"] = preds
                            observed["Model_Confidence_Score"] = probs.max(axis=1).values
                            for label in risk_labels:
                                observed[f"Score_{str(label).replace(' ', '_')}"] = probs[label].values
                            observed.insert(0, "Data_Source", SOURCE_OBS)
                            st.success(f"Predicted drought risk for {len(observed):,} observed records.")
                except UnicodeDecodeError:
                    st.error("The CSV encoding could not be read. Save it as UTF-8 CSV and upload again.")
                except pd.errors.ParserError as exc:
                    st.error(f"The CSV structure is invalid: {exc}")
                except Exception as exc:
                    st.error(f"Prediction failed: {type(exc).__name__}: {exc}")

    if observed is not None:
        mode_options = ["Observed only", "Observed + synthetic demo", "Synthetic demo only"]
    else:
        mode_options = ["Synthetic demo only"]
    data_mode = st.radio("Records included in the analysis", mode_options, horizontal=True,
                         key="risk_data_mode")

    parts = []
    if observed is not None and data_mode != "Synthetic demo only":
        parts.append(observed)
    if data_mode != "Observed only":
        try:
            parts.append(make_synthetic_predictions(model, artifact_file.stat().st_mtime))
        except Exception as exc:
            st.error(f"Could not generate synthetic demonstration data: {type(exc).__name__}: {exc}")
    if not parts:
        st.stop()
    analysis = pd.concat(parts, ignore_index=True)

    if data_mode == "Synthetic demo only":
        st.markdown(
            '<div class="demo-banner"><b>⚠️ DEMONSTRATION MODE: every figure below is synthetic.</b><br>'
            'Weather and soil inputs were randomly generated (fixed seed) and passed through the trained '
            'model to show how this page works. Do not use these figures for decisions. '
            'Upload observed measurements above to analyse real locations.</div>',
            unsafe_allow_html=True,
        )
    elif data_mode == "Observed + synthetic demo":
        st.markdown(
            '<div class="demo-banner">Synthetic demonstration records are mixed with your observed data. '
            'Hatched bar segments and † marks show where synthetic records contribute.</div>',
            unsafe_allow_html=True,
        )

    # ---------------- Step 2: zone & risk selection ----------------
    st.markdown('<div class="section-kicker">Step 2 · Select zone and risk level</div>',
                unsafe_allow_html=True)
    sel_left, sel_right = st.columns([3, 2])
    with sel_left:
        selected_zone = st.radio("Agro-ecological zone", ZONE_ORDER, horizontal=True, key="ra_zone")
    with sel_right:
        default_risk = next((r for r in RISK_ORDER if risk_rank(r) == 1), RISK_ORDER[0])
        selected_risk = st.select_slider("Drought-risk level", RISK_ORDER, value=default_risk,
                                         key="ra_risk")
    st.caption(f"**{selected_zone}**: {ZONE_INFO.get(selected_zone, 'Agro-ecological zone')}")

    zone_df = analysis[analysis["Agro_Ecological_Zone"] == selected_zone]
    n_zone = len(zone_df)
    severe_labels = [r for r in RISK_ORDER if risk_rank(r) == 2]
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        metric_card("Predictions in zone", f"{n_zone:,}", provenance_badges(zone_df) if n_zone else "")
    with k2:
        metric_card("Severe risk share",
                    f"{zone_df['Predicted_Drought_Risk'].isin(severe_labels).mean():.0%}" if n_zone else "—")
    with k3:
        metric_card("Most common level",
                    zone_df["Predicted_Drought_Risk"].mode().iat[0] if n_zone else "—")
    with k4:
        metric_card("Mean model confidence",
                    f"{zone_df['Model_Confidence_Score'].mean():.0%}" if n_zone else "—",
                    "Not a calibrated probability")
    with k5:
        metric_card("Synthetic share",
                    f"{(zone_df['Data_Source'] == SOURCE_SYN).mean():.0%}" if n_zone else "—")

    # ---------------- Step 3: charts ----------------
    st.markdown('<div class="section-kicker" style="margin-top:1.2rem">Step 3 · Compare zones</div>',
                unsafe_allow_html=True)
    chart_left, chart_right = st.columns([1.1, 1])
    with chart_left:
        st.markdown(f"#### Drought-risk heatmap {provenance_badges(analysis)}", unsafe_allow_html=True)
        st.caption("Share of each zone's predictions in each risk level (rows sum to 100%). "
                   "White outline = selected zone. † = cell includes synthetic records.")
        st.plotly_chart(risk_heatmap(analysis, selected_zone), use_container_width=True,
                        config={"displayModeBar": False})
    with chart_right:
        st.markdown(f"#### Predictions per risk category {provenance_badges(analysis)}",
                    unsafe_allow_html=True)
        st.caption("Stacked by zone; the selected zone is highlighted. "
                   "Solid = observed, hatched = synthetic demo.")
        st.plotly_chart(stacked_prediction_counts(analysis, selected_zone), use_container_width=True,
                        config={"displayModeBar": False})

    # ---------------- Step 4: crop guidance ----------------
    st.markdown('<div class="section-kicker" style="margin-top:1.2rem">Step 4 · Crop guidance</div>',
                unsafe_allow_html=True)
    st.markdown(f"#### {RISK_EMOJI.get(selected_risk, '🌾')} {selected_zone} · {selected_risk}")
    risk_color = RISK_COLORS.get(selected_risk, "#43c77a")
    canonical = CANONICAL_RISK[risk_rank(selected_risk)]
    guide = CROP_GUIDE.get(selected_zone, {}).get(canonical)

    crop_left, crop_mid, crop_right = st.columns([1.3, 1, 1])
    with crop_left:
        if guide:
            crops, advice = guide
            chips = "".join(
                f'<span class="crop-chip" style="background:{risk_color}22;border:1px solid {risk_color};'
                f'color:#f1fff4">{c}</span>' for c in crops)
            st.markdown(
                f'<div class="info-card" style="border-color:{risk_color}">'
                f'<div class="card-label">Suggested crops {src_badge("reference")}</div>'
                f'{chips}<p style="margin:.7rem 0 .4rem 0">{advice}</p>'
                f'<div class="small-muted">General agronomic guidance for this zone and risk level, '
                f'written for this dashboard and not derived from the dataset. Confirm with your local '
                f'agricultural extension office.</div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.info("No reference guidance is defined for this zone.")
    with crop_mid:
        recorded = artifacts.get("crops_by_zone_risk", {}).get(f"{selected_zone}|{selected_risk}")
        body = (f'<h3 style="margin:.2rem 0 .5rem 0">🌾 {recorded}</h3>'
                '<div class="small-muted">Most frequently recorded crop for this zone and risk class '
                'in the supplied training data (provisional, rule-derived labels).</div>'
                if recorded else
                '<div class="small-muted">No crop was recorded for this zone and risk class '
                'in the training artifacts.</div>')
        st.markdown(f'<div class="info-card"><div class="card-label">Recorded in data '
                    f'{src_badge("training")}</div>{body}</div>', unsafe_allow_html=True)
    with crop_right:
        cell = zone_df[zone_df["Predicted_Drought_Risk"] == selected_risk]
        share = len(cell) / n_zone if n_zone else 0
        st.markdown(
            f'<div class="info-card"><div class="card-label">How often this applies '
            f'{provenance_badges(cell) if len(cell) else ""}</div>'
            f'<div class="metric-value" style="color:{risk_color}">{share:.0%}</div>'
            f'<div class="small-muted">{len(cell):,} of {n_zone:,} predictions in {selected_zone} '
            f'are <b>{selected_risk}</b> in the current view.</div></div>',
            unsafe_allow_html=True,
        )

    # ---------------- Results table ----------------
    with st.expander(f"Prediction records ({len(analysis):,})"):
        st.caption("The Data_Source column marks every row as Observed or Synthetic demo. "
                   "Model_Confidence_Score is the highest class score, not a calibrated probability.")
        st.dataframe(analysis.head(1000), use_container_width=True, hide_index=True)
        if len(analysis) > 1000:
            st.caption("Showing the first 1,000 rows. The download contains all rows.")
        st.download_button(
            "⬇️ Download records shown in this analysis",
            analysis.to_csv(index=False).encode("utf-8"),
            file_name="drought_risk_analysis.csv", mime="text/csv", type="primary",
        )

    st.caption(
        "OBSERVED = model predictions for measurements you uploaded. "
        "SYNTHETIC DEMO = model predictions for randomly generated inputs, shown only to demonstrate the page. "
        "TRAINING DATASET = values recorded in the supplied training data. "
        "ILLUSTRATIVE REFERENCE = general guidance, not derived from data. "
        "All risk levels are model predictions, not measured drought outcomes."
    )

# ---------------------------------------------------------------------
# PAGE 04 — Crop recommendation
# ---------------------------------------------------------------------
elif page.startswith("04"):
    hero("04", "Crop Recommendation",
         "Explore the crop recommendation recorded for a selected agro-ecological zone and risk class.",
         "🌱")
    c1, c2 = st.columns(2)
    with c1:
        selected_zone = st.selectbox("Select agro-ecological zone", zones if zones else ["Unknown"])
    with c2:
        selected_risk = st.selectbox("Select drought-risk category", risk_labels)
    crop_map = artifacts.get("crops_by_zone_risk", {})
    crop_value = crop_map.get(f"{selected_zone}|{selected_risk}")
    if crop_value:
        st.markdown("### Recommended crop from the training dataset")
        st.markdown(
            f'<div class="info-card"><div class="eyebrow">ZONE / {selected_zone}</div>'
            f'<h2>🌾 {crop_value}</h2><p class="small-muted">Recorded most frequently '
            f'for this zone and risk category in the supplied dataset.</p></div>',
            unsafe_allow_html=True,
        )
    else:
        st.warning("No crop recommendation was recorded for this zone/risk combination in the training artifacts.")
    st.subheader("Explore available zone recommendations")
    rows = []
    for key, value in crop_map.items():
        if "|" in key:
            z, r = key.split("|", 1)
            rows.append({"Agro-ecological zone": z, "Risk category": r, "Recorded crop recommendation": value})
    if rows:
        crop_df = pd.DataFrame(rows)
        fig = px.scatter(
            crop_df, x="Agro-ecological zone", y="Risk category",
            color="Risk category", color_discrete_map=RISK_COLORS,
            hover_data=["Recorded crop recommendation"],
            title="Interactive crop recommendation explorer"
        )
        st.plotly_chart(chart_layout(fig, 380), use_container_width=True)
        st.dataframe(crop_df, use_container_width=True, hide_index=True)
    else:
        st.info("Crop recommendations will be displayed when the training dataset contains `Recommended_Crops`.")

# ---------------------------------------------------------------------
# PAGE 05 — Agricultural actions
# ---------------------------------------------------------------------
elif page.startswith("05"):
    hero("05", "Agricultural Actions",
         "Review risk-linked actions and build a practical field checklist.",
         "🚜")
    risk_for_actions = st.selectbox("Choose risk category", risk_labels, key="actions_risk")
    action_map = artifacts.get("actions_by_risk", {})
    recorded_action = action_map.get(risk_for_actions)
    st.subheader(f"{RISK_EMOJI.get(risk_for_actions, '🌾')} {risk_for_actions}")
    if recorded_action:
        st.markdown("**Most frequently recorded action in the training dataset**")
        st.markdown(f'<div class="info-card">{recorded_action}</div>', unsafe_allow_html=True)
    else:
        st.info("No action text was saved for this category in the model artifacts.")

    general_actions = {
        "No Drought": [
            "Continue routine crop and soil-moisture monitoring.",
            "Maintain soil cover and reduce unnecessary water loss.",
            "Keep seasonal rainfall and farm observations recorded.",
        ],
        "Moderate Drought": [
            "Monitor soil moisture and crop stress more frequently.",
            "Prioritize available water for sensitive crop growth stages.",
            "Use mulching and other locally suitable moisture-conservation practices.",
            "Review planting dates and locally validated drought-tolerant varieties.",
        ],
        "Severe Drought": [
            "Assess water availability and prioritize essential farm needs.",
            "Contact local agricultural extension services for area-specific advice.",
            "Consider locally suitable short-season or drought-tolerant crops.",
            "Avoid making major planting decisions from this model prediction alone.",
            "Track crop condition and available water sources frequently.",
        ],
    }
    st.subheader("Interactive farm action checklist")
    st.caption("General planning prompts; confirm recommendations with local agricultural experts.")
    tasks = general_actions.get(risk_for_actions, [])
    completed = []
    for i, task in enumerate(tasks):
        done = st.checkbox(task, key=f"action_{risk_for_actions}_{i}")
        completed.append(done)
    progress = sum(completed) / max(len(completed), 1)
    st.progress(progress, text=f"{sum(completed)} of {len(completed)} actions completed")
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=progress * 100,
        title={"text": "Action checklist completion"},
        number={"suffix": "%"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": "#43c77a"},
               "bgcolor": "#14271b",
               "steps": [{"range": [0, 50], "color": "#1c3324"},
                         {"range": [50, 100], "color": "#254632"}]}
    ))
    st.plotly_chart(chart_layout(fig, 280), use_container_width=True)

# ---------------------------------------------------------------------
# PAGE 06 — Model performance
# ---------------------------------------------------------------------
elif page.startswith("06"):
    hero("06", "Model Performance",
         "Review the saved holdout-test and cross-validation metrics for each trained model.",
         "📈")
    if metrics.empty:
        st.warning("No model metrics were found. Rerun train_model.py to generate metrics.")
    else:
        st.subheader("Model comparison")
        st.dataframe(
            metrics.style.format({
                c: "{:.4f}" for c in metrics.columns
                if c != "Model" and pd.api.types.is_numeric_dtype(metrics[c])
            }),
            use_container_width=True,
            hide_index=True,
        )
        numeric_metric_cols = [
            c for c in ["Accuracy", "Balanced Accuracy", "Macro Precision",
                        "Macro Recall", "Macro F1", "CV Macro F1"]
            if c in metrics.columns
        ]
        if numeric_metric_cols:
            chosen_metric = st.selectbox("Choose evaluation metric", numeric_metric_cols, index=numeric_metric_cols.index("Macro F1") if "Macro F1" in numeric_metric_cols else 0)
            fig = px.bar(
                metrics.sort_values(chosen_metric, ascending=False),
                x="Model", y=chosen_metric, color="Model",
                range_y=[0, 1], title=f"{chosen_metric} by model",
                color_discrete_sequence=["#43c77a", "#e9b44c", "#68a9e8"],
            )
            st.plotly_chart(chart_layout(fig, 360), use_container_width=True)

    st.subheader("Confusion matrix")
    cm_file = find_file("confusion_matrix.csv")
    if cm_file is not None:
        try:
            cm = pd.read_csv(cm_file, index_col=0)
            fig = px.imshow(
                cm, text_auto=True, aspect="auto",
                color_continuous_scale=["#102018", "#2b8752", "#a5edbd"],
                labels=dict(x="Predicted class", y="Actual class", color="Records"),
                title="Holdout test confusion matrix"
            )
            st.plotly_chart(chart_layout(fig, 400), use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not read confusion_matrix.csv: {exc}")
    else:
        st.info("Add `confusion_matrix.csv` from the training outputs folder to display the confusion matrix.")

    st.markdown(
        '<div class="info-card"><b>Scientific interpretation</b><br>'
        '<span class="small-muted">The workbook describes the target labels as provisional, '
        'rule-derived labels. A strong test score indicates the model reproduces those labels '
        'on a held-out split. It does not establish predictive skill against observed drought '
        'events. Independent ground-truth and geographic/time-based validation are recommended.</span></div>',
        unsafe_allow_html=True,
    )

st.sidebar.divider()
st.sidebar.caption("Drought Intelligence • Decision-support prototype")
st.sidebar.caption("Use local observations and expert guidance for operational decisions.")
