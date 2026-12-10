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
      /* ---- upgrade: compact hero, cards, chips, grid ---- */
      .hero { padding: 1.05rem 1.4rem; margin-top: .4rem; }
      .hero h1 { font-size: 1.85rem; }
      .side-model { background:#102018; border:1px solid #244632; border-radius:12px;
        padding:.8rem .9rem; margin:.2rem 0 .6rem 0; }
      .side-model .name { font-family:'Manrope'; font-weight:800; font-size:1.15rem; color:#f1fff4; }
      .side-model .row { display:flex; justify-content:space-between; font-size:.84rem;
        color:#a8c0ae; margin-top:.35rem; }
      .side-model .row b { color:#f1fff4; }
      .step-card { background:#0e1d15; border:1px solid #203c2b; border-radius:14px;
        padding:.9rem 1rem; height:100%; }
      .step-num { color:#69d391; font-family:'Manrope'; font-weight:800; font-size:.8rem;
        letter-spacing:.12em; }
      .step-title { font-weight:700; font-size:1.02rem; margin:.25rem 0 .2rem 0; color:#f1fff4; }
      .risk-banner { border-radius:16px; padding:1.1rem 1.3rem; color:#fff; }
      .risk-banner .big { font-family:'Manrope'; font-size:1.7rem; font-weight:800; }
      .crop-chip { display:inline-block; border-radius:99px; padding:.32rem .85rem;
        margin:.2rem .35rem .2rem 0; font-weight:700; font-size:.92rem;
        background:rgba(67,199,122,.12); border:1px solid #43c77a; color:#eafff0; }
      .src-tag { display:inline-block; font-size:.66rem; font-weight:800; letter-spacing:.08em;
        color:#68a9e8; border:1px solid #68a9e8; border-radius:6px; padding:.08rem .45rem;
        vertical-align:middle; margin-left:.4rem; }
      table.crop-grid { width:100%; border-collapse:separate; border-spacing:6px; }
      table.crop-grid th { color:#a8c0ae; font-size:.8rem; font-weight:700; text-align:left;
        padding:.3rem .5rem; }
      table.crop-grid td { background:#0e1d15; border:1px solid #203c2b; border-radius:10px;
        padding:.6rem .7rem; font-size:.86rem; vertical-align:top; color:#dcebe0; }
      table.crop-grid td.sel { border:2px solid #f1fff4; background:#173322; }
      table.crop-grid td.zone { background:transparent; border:none; font-weight:800;
        color:#f1fff4; white-space:nowrap; }
      .visual-shell {
        background: linear-gradient(135deg, #10271a, #0d1b14);
        border: 1px solid #244632; border-radius: 16px;
        padding: .8rem; margin: .35rem 0 1.25rem 0;
      }
      .visual-heading { color:#69d391; font-size:.72rem; font-weight:800;
        letter-spacing:.13em; text-transform:uppercase; margin:.15rem 0 .35rem 0; }
      .visual-copy { background:#102018; border:1px solid #244632;
        border-radius:14px; padding:1rem 1.1rem; min-height:100%; }
      .visual-copy h3 { color:#f1fff4; margin:.15rem 0 .45rem 0; }
      .visual-copy p { color:#b6c9bb; margin:0; line-height:1.55; }
      .visual-caption { color:#8eaa98; font-size:.78rem; margin-top:.45rem; }
      div[role="radiogroup"] { gap:.45rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Premium visual system (overrides legacy styling without changing logic)
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
      :root {
        --ink: #173329;
        --muted: #65786f;
        --green: #176b45;
        --green-dark: #104a32;
        --green-soft: #eaf4ed;
        --line: #dce7df;
        --surface: #ffffff;
        --canvas: #f4f7f4;
      }
      .stApp { background: var(--canvas); color: var(--ink); }
      [data-testid="stAppViewContainer"] { background: var(--canvas); }
      [data-testid="stHeader"] { background: rgba(244,247,244,.94); }
      [data-testid="stSidebar"] {
        background: #102f24;
        border-right: 1px solid #214b39;
      }
      [data-testid="stSidebar"] * { color: #edf7f0 !important; }
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #bdd2c4 !important;
      }
      [data-testid="stSidebar"] div[role="radiogroup"] label {
        background: rgba(255,255,255,.045);
        border: 1px solid rgba(255,255,255,.08);
        border-radius: 10px;
        padding: .55rem .7rem;
        margin-bottom: .35rem;
      }
      [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: rgba(104,190,135,.18);
        border-color: #69be87;
      }
      h1, h2, h3, h4 { color: var(--ink) !important; letter-spacing: -.025em; }
      p, label, span, li { color: inherit; }
      .block-container { max-width: 1500px; padding-top: 1.7rem; padding-bottom: 3rem; }
      .hero {
        background: linear-gradient(115deg, #123e2c 0%, #176b45 58%, #2c8056 100%);
        border: 0; border-radius: 20px; padding: 1.65rem 1.8rem;
        box-shadow: 0 12px 30px rgba(22,78,51,.13);
        margin: .2rem 0 1.15rem 0;
      }
      .hero .eyebrow { color: #b8e8c8; }
      .hero h1 { color: #fff !important; font-size: 2rem; margin: .3rem 0 .45rem; }
      .hero p { color: #e0f0e5; font-size: 1rem; }
      .metric-card {
        background: var(--surface); border: 1px solid var(--line);
        border-radius: 16px; padding: 1.05rem 1.15rem; min-height: 112px;
        box-shadow: 0 4px 14px rgba(25,60,42,.045);
      }
      .metric-label { color: var(--muted); font-size: .82rem; font-weight: 600; }
      .metric-value { color: var(--green-dark); font-size: 1.75rem; font-weight: 800; }
      .metric-note { color: #84958b; font-size: .76rem; }
      .info-card, .step-card, .visual-copy {
        background: var(--surface); border: 1px solid var(--line);
        border-radius: 16px; padding: 1.05rem 1.15rem;
        box-shadow: 0 4px 14px rgba(25,60,42,.04);
      }
      .visual-heading { color: var(--green); margin: .2rem 0 .45rem; }
      .visual-copy h3 { color: var(--ink) !important; }
      .visual-copy p, .small-muted { color: var(--muted); }
      .visual-shell { background: transparent; border: 0; padding: 0; }
      .visual-caption { color: #7b8d83; }
      .section-kicker { color: var(--green); }
      .side-model { background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14); }
      .side-model .name, .side-model .row b { color: #fff; }
      .side-model .row, .side-model .metric-label { color: #bdd2c4; }
      div[data-testid="stPlotlyChart"] {
        background: #fff; border: 1px solid var(--line); border-radius: 16px;
        padding: .4rem; box-shadow: 0 4px 14px rgba(25,60,42,.04);
      }
      div[data-testid="stDataFrame"], div[data-testid="stTable"] {
        background: #fff; border: 1px solid var(--line); border-radius: 14px;
      }
      div[data-testid="stForm"] {
        background: #fff; border: 1px solid var(--line); border-radius: 18px;
        padding: 1.1rem 1.2rem;
        box-shadow: 0 5px 18px rgba(25,60,42,.045);
      }
      div[data-testid="stVerticalBlock"] > div:has(> div[data-testid="stMetric"]) {
        background: #fff; border: 1px solid var(--line); border-radius: 14px;
        padding: .8rem;
      }
      div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
      div[data-baseweb="textarea"] > div {
        background: #fff; border-color: #cbd9d0; border-radius: 10px;
      }
      div.stButton > button, div.stFormSubmitButton > button {
        background: var(--green); color: #fff; border: 1px solid var(--green);
        border-radius: 10px; font-weight: 700; min-height: 2.7rem;
      }
      div.stButton > button:hover, div.stFormSubmitButton > button:hover {
        background: var(--green-dark); color: #fff; border-color: var(--green-dark);
      }
      .crop-chip {
        background: var(--green-soft); border: 1px solid #b9d9c4;
        color: var(--green-dark); border-radius: 9px; padding: .42rem .75rem;
      }
      table.crop-grid td { background: #fff; border-color: var(--line); color: var(--ink); }
      table.crop-grid td.sel { background: #eaf4ed; border: 2px solid var(--green); }
      table.crop-grid td.zone { color: var(--green-dark); }
      .risk-banner { box-shadow: 0 8px 22px rgba(20,50,35,.12); }
      [data-testid="stAlert"] { border-radius: 12px; }
      hr { border-color: var(--line); }
      @media (max-width: 900px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        .hero { padding: 1.2rem; }
        .hero h1 { font-size: 1.55rem; }
      }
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
ZONE_DISPLAY_ORDER = ["Bereha", "Kolla", "Woina Dega", "Dega"]


def risk_rank(label):
    text = str(label).lower()
    if "severe" in text or "extreme" in text:
        return 2
    if "moderate" in text or "mild" in text:
        return 1
    return 0 if text.startswith("no") else 1


def split_items(value):
    if isinstance(value, (list, tuple, set)):
        items = [str(x).strip() for x in value]
    else:
        items = [x.strip(" •-*\t") for x in str(value).replace(";", ",").replace("\n", ",").split(",")]
    return [x for x in items if x and x != "-"]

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
RISK_ORDER = sorted(risk_labels, key=risk_rank)          # No -> Moderate -> Severe
ZONES_SORTED = [z for z in ZONE_DISPLAY_ORDER if z in zones] + [
    z for z in zones if z not in ZONE_DISPLAY_ORDER]
crop_map = artifacts.get("crops_by_zone_risk", {})
action_map = artifacts.get("actions_by_risk", {})
if not metrics.empty and "Model" in metrics.columns and best_model_name in set(metrics["Model"]):
    best_metrics = metrics[metrics["Model"] == best_model_name].iloc[0]
elif not metrics.empty:
    best_metrics = metrics.iloc[0]
else:
    best_metrics = None


def metric_value(name, fmt="{:.3f}"):
    if best_metrics is None or name not in best_metrics.index:
        return "—"
    try:
        return fmt.format(float(best_metrics[name]))
    except (TypeError, ValueError):
        return "—"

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
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font=dict(color="#294438", family="DM Sans"),
        margin=dict(l=18, r=18, t=42, b=18),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="#e5ece7", zerolinecolor="#d7e2da")
    fig.update_yaxes(gridcolor="#e5ece7", zerolinecolor="#d7e2da")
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
# Interactive page image galleries
# Each page has its own small visual gallery. Users can switch the image
# with the radio controls; the ML prediction workflow remains unchanged.
# ---------------------------------------------------------------------
PAGE_VISUALS = {
    "overview": {
        "heading": "Explore Ethiopia's agricultural landscape",
        "items": [
            ("Green farmland", "https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=1500&q=85",
             "Agricultural landscapes and productive farmland across different growing environments."),
            ("Fields and hills", "https://images.unsplash.com/photo-1470071459604-3b5ec3a7fe05?auto=format&fit=crop&w=1500&q=85",
             "Landscape context helps communicate why drought monitoring matters across regions."),
            ("Crop production", "https://images.unsplash.com/photo-1464226184884-fa280b87c399?auto=format&fit=crop&w=1500&q=85",
             "Crop production is central to food security and agricultural livelihoods."),
        ],
    },
    "prediction": {
        "heading": "Weather conditions and drought monitoring",
        "items": [
            ("Dry conditions", "https://images.unsplash.com/photo-1509316785289-025f5b846b35?auto=format&fit=crop&w=1500&q=85",
             "Dry landscapes illustrate the environmental pressure that drought-risk monitoring seeks to assess."),
            ("Rainfall and fields", "https://images.unsplash.com/photo-1519692933481-e162a57d6721?auto=format&fit=crop&w=1500&q=85",
             "Rainfall patterns are important inputs when interpreting seasonal agricultural conditions."),
            ("Farm landscape", "https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=1500&q=85",
             "Combine model estimates with local observations before making farm decisions."),
        ],
    },
    "crops": {
        "heading": "Crops and agro-ecological suitability",
        "items": [
            ("Growing crops", "https://images.unsplash.com/photo-1499529112087-3e396c9a39a9?auto=format&fit=crop&w=1500&q=85",
             "Crop choices should reflect local agro-ecological conditions and available water."),
            ("Maize field", "https://images.unsplash.com/photo-1551754655-cd27e38d2076?auto=format&fit=crop&w=1500&q=85",
             "Maize is one example of a crop whose performance depends on rainfall and growing conditions."),
            ("Harvest", "https://images.unsplash.com/photo-1500937386664-56d1dfef3854?auto=format&fit=crop&w=1500&q=85",
             "Use the recommendations as decision support and confirm suitability with local experts."),
        ],
    },
    "actions": {
        "heading": "Practical farm water-management actions",
        "items": [
            ("Watering crops", "https://images.unsplash.com/photo-1523348837708-15d4a09cfac2?auto=format&fit=crop&w=1500&q=85",
             "Efficient water use and timely field monitoring can help farmers manage dry periods."),
            ("Farm irrigation", "https://images.unsplash.com/photo-1530836369250-ef72a3f5cda8?auto=format&fit=crop&w=1500&q=85",
             "Consider locally appropriate irrigation and soil-moisture conservation practices."),
            ("Healthy farmland", "https://images.unsplash.com/photo-1464226184884-fa280b87c399?auto=format&fit=crop&w=1500&q=85",
             "Adapt farm actions to crop stage, water availability and advice from extension services."),
        ],
    },
    "performance": {
        "heading": "Machine learning and model evaluation",
        "items": [
            ("Data analysis", "https://images.unsplash.com/photo-1551288049-bebda4e38f71?auto=format&fit=crop&w=1500&q=85",
             "Compare model metrics and examine errors, not accuracy alone."),
            ("Digital agriculture", "https://images.unsplash.com/photo-1516321318423-f06f85e504b3?auto=format&fit=crop&w=1500&q=85",
             "Machine-learning outputs should be validated against independent drought observations."),
            ("Field research", "https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=1500&q=85",
             "Good evaluation connects model performance with evidence from real agricultural conditions."),
        ],
    },
}


def show_page_visuals(page_key):
    """Render a compact, polished page-specific image feature with a simple selector."""
    gallery = PAGE_VISUALS[page_key]
    labels = [item[0] for item in gallery["items"]]
    selected_label = st.selectbox(
        gallery["heading"],
        labels,
        key=f"visual_gallery_{page_key}",
        label_visibility="visible",
    )
    selected = next(item for item in gallery["items"] if item[0] == selected_label)

    image_col, text_col = st.columns([1.35, 1], gap="large")
    with image_col:
        st.image(selected[1], use_container_width=True)
    with text_col:
        st.markdown(
            f'<div class="visual-copy" style="min-height:100%">'
            f'<div class="eyebrow">FIELD INSIGHT / {selected[0].upper()}</div>'
            f'<h3 style="margin:.4rem 0 .6rem">{selected[0]}</h3>'
            f'<p>{selected[2]}</p>'
            '<div class="visual-caption">Use the selector to explore another visual for this section.</div>'
            '</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------
st.sidebar.markdown("## 🌿 Drought Intelligence")
st.sidebar.caption("ETHIOPIA  /  AGRICULTURAL RISK ANALYTICS")
st.sidebar.divider()
pages = [
    "01  Overview Dashboard",
    "02  Drought Prediction",
    "03  Crop Recommendation",
    "04  Agricultural Actions",
    "05  Model Performance",
]
page = st.sidebar.radio("NAVIGATION", pages, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.markdown(
    f'<div class="side-model"><div class="metric-label">Selected model</div>'
    f'<div class="name">{best_model_name}</div>'
    f'<div class="row"><span>Test macro F1</span><b>{metric_value("Macro F1")}</b></div>'
    f'<div class="row"><span>Test accuracy</span><b>{metric_value("Accuracy")}</b></div>'
    f'<div class="row"><span>CV macro F1</span><b>{metric_value("CV Macro F1")}</b></div></div>',
    unsafe_allow_html=True,
)
if metric_value("Macro F1") not in ("—",) and float(metric_value("Macro F1")) >= 0.99:
    st.sidebar.caption("⚠️ Near-perfect scores: labels are rule-derived, so check for leakage "
                       "before reporting results.")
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
    show_page_visuals("overview")

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Selected model", best_model_name, "Chosen during training")
    with c2: metric_card("Test accuracy", metric_value("Accuracy", "{:.1%}"), "Held-out test split")
    with c3: metric_card("Test macro F1", metric_value("Macro F1"), "Class-balanced score")
    with c4: metric_card("Coverage", f"{len(ZONES_SORTED)} zones · {len(RISK_ORDER)} classes",
                         f"{len(regions)} regions in training data")
    if best_metrics is None:
        st.info("Model evaluation metrics are not present in model_artifacts.json.")

    st.markdown("#### How the dashboard works")
    steps = [
        ("01", "Enter conditions", "Rainfall, temperature, humidity, evapotranspiration and soil moisture."),
        ("02", "Predict risk", f"The {best_model_name} model estimates the drought-risk class."),
        ("03", "Choose crops", "See crops recorded for the zone and predicted risk level."),
        ("04", "Act", "Follow the risk-specific field checklist and confirm locally."),
    ]
    for col, (num, title, text) in zip(st.columns(4), steps):
        col.markdown(f'<div class="step-card"><div class="step-num">STEP {num}</div>'
                     f'<div class="step-title">{title}</div>'
                     f'<div class="small-muted">{text}</div></div>', unsafe_allow_html=True)
    st.write("")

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
        st.markdown("**Recorded crops by zone and risk level**")
        coverage = pd.DataFrame(
            [[len(split_items(crop_map.get(f"{z}|{r}", ""))) for r in RISK_ORDER] for z in ZONES_SORTED],
            index=ZONES_SORTED, columns=RISK_ORDER,
        )
        if coverage.values.sum() > 0:
            fig = px.imshow(
                coverage, text_auto=True, aspect="auto",
                color_continuous_scale=["#0e1d15", "#2b8752", "#a5edbd"],
                labels=dict(x="Risk level", y="Zone", color="Crops"),
                title="Number of recorded crop options",
            )
            fig.update_xaxes(side="top", title=None)
            fig.update_yaxes(title=None)
            st.plotly_chart(chart_layout(fig, 340), use_container_width=True)
        else:
            st.info("No zone-specific crop records were found in the model artifacts.")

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
    show_page_visuals("prediction")
    with st.form("single_prediction_form"):
        c_loc, c_climate, c_soil = st.columns(3)
        with c_loc:
            st.markdown("##### 📍 Location")
            region = st.selectbox("Region", regions if regions else ["Unknown"])
            zone = st.selectbox(
                "Agro-ecological zone",
                ZONES_SORTED if ZONES_SORTED else ["Unknown"],
                help="The training data spells Wenadega as 'Woina Dega'.",
            )
            st.caption("Defaults below are the training-data medians.")
        with c_climate:
            st.markdown("##### 🌦️ Climate")
            rainfall = numeric_input("Rainfall (mm)", "Rainfall_mm", 50)
            max_temp = numeric_input("Maximum temperature (°C)", "Max_Temp_C", 30)
            min_temp = numeric_input("Minimum temperature (°C)", "Min_Temp_C", 18)
        with c_soil:
            st.markdown("##### 💧 Water & soil")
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
            except Exception as exc:
                st.error(f"Prediction failed: {type(exc).__name__}: {exc}")

    if "last_prediction" in st.session_state:
        last = st.session_state["last_prediction"]
        predicted, confidence = last["risk"], last["confidence"]
        color = RISK_COLORS.get(predicted, "#43c77a")
        st.divider()
        st.subheader("Prediction result" if submitted else "Most recent prediction")
        col1, col2 = st.columns([1, 1.35])
        with col1:
            st.markdown(
                f'<div class="risk-banner" style="background:linear-gradient(120deg,{color},{color}aa)">'
                f'<div style="font-size:.8rem;opacity:.9">{last["region"]} · {last["zone"]}</div>'
                f'<div class="big">{RISK_EMOJI.get(predicted, "🌾")} {predicted}</div>'
                f'<div>Model confidence <b>{confidence:.0%}</b></div></div>',
                unsafe_allow_html=True,
            )
            st.caption("Confidence is the model's highest class probability, not a guarantee.")
            crops = split_items(crop_map.get(f"{last['zone']}|{predicted}", ""))
            st.markdown("**🌱 Crops recorded for this zone and risk**"
                        '<span class="src-tag">TRAINING DATASET</span>', unsafe_allow_html=True)
            if crops:
                st.markdown("".join(f'<span class="crop-chip">{c}</span>' for c in crops),
                            unsafe_allow_html=True)
            else:
                st.caption("No crop was recorded for this combination.")
            if action_map.get(predicted):
                st.markdown(f"**🛠️ Recorded action:** {action_map[predicted]}")
        with col2:
            p = (pd.Series(last["probabilities"]).reindex(RISK_ORDER).fillna(0)
                 .rename_axis("Risk category").reset_index(name="Probability"))
            fig = px.bar(
                p, x="Risk category", y="Probability", color="Risk category",
                color_discrete_map=RISK_COLORS, text="Probability",
                title="Predicted probability by drought-risk category",
            )
            fig.update_traces(texttemplate="%{text:.0%}", textposition="outside")
            fig.update_yaxes(range=[0, 1.1], tickformat=".0%")
            fig.update_layout(showlegend=False)
            st.plotly_chart(chart_layout(fig, 320), use_container_width=True)

        outside = []
        for col_name, label in [("Rainfall_mm", "Rainfall"), ("Max_Temp_C", "Max temperature"),
                                ("Min_Temp_C", "Min temperature"), ("Humidity_pct", "Humidity"),
                                ("Evapotranspiration_mm", "Evapotranspiration"),
                                ("Soil_Moisture_pct", "Soil moisture")]:
            bounds = numeric_ranges.get(col_name, {})
            value = last["inputs"].get(col_name)
            if value is not None and "min" in bounds and "max" in bounds:
                if not float(bounds["min"]) <= float(value) <= float(bounds["max"]):
                    outside.append(label)
        if outside:
            st.warning("Outside the training-data range (prediction is an extrapolation): "
                       + ", ".join(outside))
        st.caption("Open **Crop Recommendation** or **Agricultural Actions** in the sidebar; "
                   "they start on this prediction's zone and risk level.")

# ---------------------------------------------------------------------
# PAGE 03 — Crop recommendation
# ---------------------------------------------------------------------
elif page.startswith("03"):
    hero("03", "Crop Recommendation",
         "Explore the crop recommendation recorded for a selected agro-ecological zone and risk class.",
         "🌱")
    show_page_visuals("crops")
    last = st.session_state.get("last_prediction", {})
    zone_list = ZONES_SORTED if ZONES_SORTED else ["Unknown"]
    zone_index = zone_list.index(last["zone"]) if last.get("zone") in zone_list else 0
    risk_default = last.get("risk") if last.get("risk") in RISK_ORDER else RISK_ORDER[0]

    c1, c2 = st.columns([3, 2])
    with c1:
        selected_zone = st.radio("Agro-ecological zone", zone_list, index=zone_index,
                                 horizontal=True, key="crop_zone")
    with c2:
        selected_risk = st.select_slider("Drought-risk level", RISK_ORDER, value=risk_default,
                                         key="crop_risk")
    if last:
        st.caption(f"Started from your last prediction: {last['zone']} · {last['risk']}")

    color = RISK_COLORS.get(selected_risk, "#43c77a")
    crops = split_items(crop_map.get(f"{selected_zone}|{selected_risk}", ""))
    left, right = st.columns([1.4, 1])
    with left:
        if crops:
            chips = "".join(f'<span class="crop-chip" style="border-color:{color};'
                            f'background:{color}22">{c}</span>' for c in crops)
            body = (f'{chips}<p class="small-muted" style="margin-top:.7rem">Crops recorded most often '
                    f'for this zone and risk level in the training dataset.</p>')
        else:
            body = ('<p class="small-muted">No crop was recorded for this zone and risk level '
                    'in the training dataset.</p>')
        st.markdown(
            f'<div class="info-card" style="border-color:{color}">'
            f'<div class="eyebrow">{selected_zone} · {selected_risk}'
            f'<span class="src-tag">TRAINING DATASET</span></div>'
            f'<h3 style="margin:.4rem 0 .6rem 0">{RISK_EMOJI.get(selected_risk, "🌾")} Recommended crops</h3>'
            f'{body}</div>',
            unsafe_allow_html=True,
        )
    with right:
        action = action_map.get(selected_risk)
        st.markdown(
            f'<div class="info-card"><div class="eyebrow">Linked action'
            f'<span class="src-tag">TRAINING DATASET</span></div>'
            f'<p style="margin:.5rem 0 0 0">{action if action else "No action recorded for this risk level."}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("#### Crop recommendation matrix")
    st.caption("Compare the crop records across agro-ecological zones and drought-risk categories.")
    header = "".join(f"<th>{RISK_EMOJI.get(r, '')} {r}</th>" for r in RISK_ORDER)
    body_rows = []
    for z in ZONES_SORTED:
        cells = []
        for r in RISK_ORDER:
            items = split_items(crop_map.get(f"{z}|{r}", ""))
            css = ' class="sel"' if (z == selected_zone and r == selected_risk) else ""
            cells.append(f"<td{css}>{', '.join(items) if items else '<span class=small-muted>—</span>'}</td>")
        body_rows.append(f'<tr><td class="zone">{z}</td>{"".join(cells)}</tr>')
    st.markdown(f'<table class="crop-grid"><tr><th></th>{header}</tr>{"".join(body_rows)}</table>',
                unsafe_allow_html=True)
    st.caption("Recommendations reflect what the dataset recorded, not field-tested suitability. "
               "Confirm with your local agricultural extension office.")

# ---------------------------------------------------------------------
# PAGE 04 — Agricultural actions
# ---------------------------------------------------------------------
elif page.startswith("04"):
    hero("04", "Agricultural Actions",
         "Review risk-linked actions and build a practical field checklist.",
         "🚜")
    show_page_visuals("actions")
    last_risk = st.session_state.get("last_prediction", {}).get("risk")
    risk_for_actions = st.select_slider(
        "Drought-risk level", RISK_ORDER,
        value=last_risk if last_risk in RISK_ORDER else RISK_ORDER[0], key="actions_risk")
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
    canonical_risk = ["No Drought", "Moderate Drought", "Severe Drought"][risk_rank(risk_for_actions)]
    tasks = general_actions.get(risk_for_actions, general_actions[canonical_risk])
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
# PAGE 05 — Model performance
# ---------------------------------------------------------------------
elif page.startswith("05"):
    hero("05", "Model Performance",
         "Review the saved holdout-test and cross-validation metrics for each trained model.",
         "📈")
    show_page_visuals("performance")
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

    baseline = artifacts.get("baseline_rainfall_only")
    unseen = artifacts.get("unseen_location_check")
    if baseline or unseen:
        b_col, u_col = st.columns(2)
        with b_col:
            st.subheader("Baseline: rainfall-only rule")
            if baseline:
                st.dataframe(pd.DataFrame([baseline] if isinstance(baseline, dict) else baseline),
                             use_container_width=True, hide_index=True)
                st.caption("If the model barely beats this simple rule, the labels are probably "
                           "driven mostly by rainfall.")
            else:
                st.caption("Not saved in the artifacts.")
        with u_col:
            st.subheader("Unseen-location check")
            if unseen:
                st.dataframe(pd.DataFrame(unseen if isinstance(unseen, list) else [unseen]),
                             use_container_width=True, hide_index=True)
                st.caption("Scores on locations held out from training: a more honest test.")
            else:
                st.caption("Not saved in the artifacts.")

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
