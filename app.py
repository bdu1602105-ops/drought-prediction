# -*- coding: utf-8 -*-
"""
Drought Risk Prediction Dashboard (Streamlit)

Pages
    01 Overview Dashboard     - project summary, KPIs and drought statistics
    02 Drought Prediction     - enter weather data and predict drought risk (single + CSV batch)
    03 Risk Analysis          - analyze No, Moderate and Severe Drought (what-if + data charts)
    04 Crop Recommendation    - suitable crops for each zone and drought level
    05 Agricultural Actions   - drought prevention and mitigation recommendations
    06 Model Performance      - model comparison, baseline and unseen-location check

Files the app uses (anywhere in the repo, e.g. next to app.py or in outputs/):
    drought_model.pkl       (required)  trained pipeline from cell 19 of the notebook
    model_artifacts.json    (required)  settings, options, metrics, recommendations
    data.xlsx               (optional)  the training dataset -> enables statistics and charts

Run locally:  streamlit run app.py
"""
import json
import os
import re

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

try:
    import streamlit.components.v1 as components
except Exception:  # very new Streamlit versions
    components = None

# ==================================================================
# Page settings and constants
# ==================================================================
st.set_page_config(page_title="Drought Risk Dashboard", page_icon="🌽", layout="wide")

TARGET_COLUMN = "Drought_Risk_Category"
RISK_COLORS = {"No Drought": "#2e7d32", "Moderate Drought": "#f9a825", "Severe Drought": "#c62828"}
RISK_ICONS = {"No Drought": "🟢", "Moderate Drought": "🟡", "Severe Drought": "🔴"}
BASE_INPUTS = ["Rainfall_mm", "Max_Temp_C", "Min_Temp_C", "Humidity_pct",
               "Evapotranspiration_mm", "Soil_Moisture_pct"]
FEATURE_HELP = {
    "Rainfall_mm": ("Rainfall (mm)", "Total rainfall for the period."),
    "Max_Temp_C": ("Maximum temperature (°C)", "Average daily maximum temperature."),
    "Min_Temp_C": ("Minimum temperature (°C)", "Average daily minimum temperature."),
    "Humidity_pct": ("Relative humidity (%)", "Average relative humidity."),
    "Evapotranspiration_mm": ("Evapotranspiration (mm/day)", "Water lost from soil and plants."),
    "Soil_Moisture_pct": ("Soil moisture (%)", "Volumetric soil moisture."),
}
PAGES = [
    ("01", "Overview Dashboard", "Project summary, KPIs and drought statistics"),
    ("02", "Drought Prediction", "Enter weather data and predict drought risk"),
    ("03", "Risk Analysis", "Analyze No, Moderate and Severe Drought"),
    ("04", "Crop Recommendation", "Recommend suitable crops for drought conditions"),
    ("05", "Agricultural Actions", "Drought prevention and mitigation recommendations"),
    ("06", "Model Performance", "Model comparison, baseline and reliability checks"),
]
BEST_CELL_STYLE = "background-color: rgba(46, 125, 50, 0.45); font-weight: 700;"
WORST_CELL_STYLE = "background-color: rgba(198, 40, 40, 0.35); font-weight: 700;"


def stretch(fn, *args, **kwargs):
    """Calls a Streamlit element at full width on both new and old Streamlit versions."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)


# ==================================================================
# Global style
# ==================================================================
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1300px;}
[data-testid="stMetric"] {
    background: rgba(46, 125, 50, 0.10); border: 1px solid rgba(74, 222, 128, 0.25);
    border-radius: 14px; padding: 14px 18px;
}
[data-testid="stMetricLabel"] p {font-size: 0.85rem; opacity: 0.85;}
.dw-card {
    border-radius: 14px; padding: 16px 18px; margin-bottom: 12px;
    background: rgba(127, 127, 127, 0.08); border: 1px solid rgba(127, 127, 127, 0.22);
}
.dw-card h4 {margin: 0 0 8px 0;}
.dw-badge {
    padding: 16px; border-radius: 14px; color: #fff; text-align: center;
    font-size: 1.6rem; font-weight: 700; margin-bottom: 12px;
}
.dw-chip {
    display: inline-block; padding: 6px 14px; margin: 4px 6px 4px 0; border-radius: 999px;
    background: rgba(46, 125, 50, 0.18); border: 1px solid rgba(74, 222, 128, 0.35); font-weight: 600;
}
.dw-prob {margin: 6px 0 10px 0;}
.dw-prob-row {display: flex; justify-content: space-between; font-size: 0.92rem; margin-bottom: 3px;}
.dw-prob-track {height: 12px; border-radius: 6px; background: rgba(127, 127, 127, 0.22); overflow: hidden;}
.dw-prob-fill {height: 100%; border-radius: 6px; transition: width 0.6s ease;}
.dw-step {display: flex; gap: 12px; align-items: flex-start; margin: 8px 0;}
.dw-step-num {
    flex: 0 0 28px; height: 28px; border-radius: 50%; display: flex; align-items: center;
    justify-content: center; font-weight: 700; color: #fff;
}
.dw-nav-num {color: #22c55e; font-weight: 700; margin-right: 6px;}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: 8px 10px; border-radius: 10px; margin-bottom: 2px; width: 100%;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {background: rgba(34, 197, 94, 0.12);}
</style>
""", unsafe_allow_html=True)


# ==================================================================
# Find and load files
# ==================================================================
APP_DIR = os.path.dirname(os.path.abspath(__file__))
SKIP_DIRS = {".git", "__pycache__", ".streamlit", "venv", ".venv", "node_modules"}


def all_repo_files():
    """Every file in the repo (all folders), as paths relative to app.py."""
    found = []
    for root, dirs, files in os.walk(APP_DIR):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            found.append(os.path.relpath(os.path.join(root, f), APP_DIR))
    return sorted(found)


def find_file(name, prefix=None, extensions=()):
    """1) exact name, 2) a renamed copy such as 'drought_model (1).pkl', 3) the only file with that extension."""
    files = all_repo_files()
    exact = [f for f in files if os.path.basename(f) == name]
    if exact:
        return os.path.join(APP_DIR, sorted(exact, key=len)[0])
    if prefix:
        similar = [f for f in files if os.path.basename(f).lower().startswith(prefix.lower())
                   and f.lower().endswith(extensions or (os.path.splitext(name)[1],))]
        if similar:
            return os.path.join(APP_DIR, similar[0])
    if extensions:
        any_ext = [f for f in files if f.lower().endswith(extensions)]
        if len(any_ext) == 1:
            return os.path.join(APP_DIR, any_ext[0])
    return None


@st.cache_resource
def load_model_and_artifacts():
    model_path = find_file("drought_model.pkl", prefix="drought_model", extensions=(".pkl", ".joblib"))
    artifacts_path = find_file("model_artifacts.json", prefix="model_artifacts", extensions=(".json",))
    if model_path is None or artifacts_path is None:
        return None, None, model_path, artifacts_path
    model = joblib.load(model_path)
    with open(artifacts_path, "r", encoding="utf-8") as f:
        artifacts = json.load(f)
    return model, artifacts, model_path, artifacts_path


@st.cache_data
def load_dataset():
    """Loads data.xlsx (optional). Returns (DataFrame or None, message)."""
    path = find_file("data.xlsx", prefix="data", extensions=(".xlsx",))
    if path is None:
        return None, "missing"
    try:
        sheets = pd.ExcelFile(path).sheet_names
        sheet = "Enhanced_Dataset" if "Enhanced_Dataset" in sheets else sheets[0]
        data = pd.read_excel(path, sheet_name=sheet)
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    if TARGET_COLUMN not in data.columns:
        return None, f"column '{TARGET_COLUMN}' not found"
    for col in data.columns:
        if data[col].dtype == object:
            data[col] = data[col].astype(str).str.strip()
    for col in BASE_INPUTS:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.drop_duplicates().reset_index(drop=True)
    data["Risk"] = data[TARGET_COLUMN]
    return data, "ok"


try:
    model, artifacts, model_path, artifacts_path = load_model_and_artifacts()
except Exception as e:
    st.error(f"The model file was found but could not be loaded: `{type(e).__name__}: {e}`")
    st.info("This usually means the scikit-learn / xgboost version here is different from Colab. "
            "In Colab run `import sklearn, xgboost; print(sklearn.__version__, xgboost.__version__)` "
            "and put those exact versions in requirements.txt, e.g. `scikit-learn==1.6.1`.")
    st.stop()

if model is None:
    missing = [n for n, p in [("**drought_model.pkl**", model_path), ("**model_artifacts.json**", artifacts_path)]
               if p is None]
    st.error(f"Not found in the GitHub repo: {' and '.join(missing)}. "
             "Upload it to the repo (in an `outputs/` folder or next to `app.py`), then reboot the app.")
    st.write("Files the app can see in your repo:")
    st.code("\n".join(all_repo_files()) or "(no files)")
    st.stop()

df, data_status = load_dataset()

RISK_ORDER = artifacts["risk_labels"]
ALL_FEATURES = artifacts["all_features"]
NUMERIC_RANGES = artifacts["numeric_ranges"]
SPI_REF = artifacts["spi_reference"]
ZONES_BY_REGION = artifacts["zones_by_region"]
REGIONS = artifacts["categorical_options"]["Region"]
ALL_ZONES = artifacts["categorical_options"]["Agro_Ecological_Zone"]
METRICS = pd.DataFrame(artifacts["metrics"]).set_index("Model")
BEST_NAME = artifacts["best_model_name"]
RISK_SCALE = alt.Scale(domain=RISK_ORDER, range=[RISK_COLORS.get(r, "#888") for r in RISK_ORDER])


# ==================================================================
# Model helpers (same logic as the notebook)
# ==================================================================
def add_derived_features(frame):
    """Adds Mean_Temp_C, Temperature_Range_C, Rainfall_Anomaly_pct and SPI_3_Month."""
    frame = frame.copy()
    frame["Mean_Temp_C"] = (frame["Max_Temp_C"] + frame["Min_Temp_C"]) / 2
    frame["Temperature_Range_C"] = frame["Max_Temp_C"] - frame["Min_Temp_C"]
    frame["Rainfall_Anomaly_pct"] = (frame["Rainfall_mm"] - SPI_REF["rain_median"]) / SPI_REF["rain_median"] * 100
    frame["SPI_3_Month"] = (frame["Rainfall_mm"] - SPI_REF["rain_mean"]) / SPI_REF["rain_std"]
    return frame


def predict(frame):
    """Returns the input frame with derived features, predicted risk and class probabilities."""
    full = add_derived_features(frame)
    proba = model.predict_proba(full[ALL_FEATURES])
    out = full.copy()
    out["Predicted_Risk"] = [RISK_ORDER[i] for i in proba.argmax(axis=1)]
    for i, risk in enumerate(RISK_ORDER):
        out[f"Prob_{risk}"] = proba[:, i].round(3)
    return out


def recommend(risk_label, zone):
    crops = artifacts["crops_by_zone_risk"].get(f"{zone}|{risk_label}",
                                                artifacts["crops_by_risk"].get(risk_label, "-"))
    actions = artifacts["actions_by_risk"].get(risk_label, "-")
    return crops, actions


def split_items(text, crops=False):
    """Turns 'Maize, Sorghum and Teff' or 'Do X; Do Y.' into a clean list."""
    if not isinstance(text, str) or not text.strip() or text.strip() == "-":
        return []
    pattern = r"[,;/|\n]|\band\b" if crops else r"[;|\n]|\.\s+|,\s*(?=[A-Z])"
    items = [i.strip(" .-•") for i in re.split(pattern, text)]
    return [i[0].upper() + i[1:] for i in items if len(i) > 1]


def health_from_proba(probs):
    """1 = healthy (No Drought), 0.5 = moderate, 0 = severe."""
    p = dict(zip(RISK_ORDER, probs))
    return float(np.clip(p.get(RISK_ORDER[0], 0) + 0.5 * p.get(RISK_ORDER[1], 0), 0, 1))


def risk_health(risk):
    return {RISK_ORDER[0]: 0.95, RISK_ORDER[1]: 0.5, RISK_ORDER[2]: 0.08}.get(risk, 0.6)


# ==================================================================
# Interactive illustrations (animated SVG; hover the plants and crops)
# ==================================================================
def _mix(c1, c2, t):
    t = float(np.clip(t, 0, 1))
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def _by_health(h, healthy, moderate, severe):
    return _mix(moderate, healthy, (h - 0.5) * 2) if h >= 0.5 else _mix(severe, moderate, h * 2)


def _leaf(sx, sy, side, length, droop, fill, rib):
    ex, ey = sx + side * length, sy - length * 0.25 + droop * length * 0.85
    c1x, c1y = sx + side * length * 0.45, sy - length * 0.55 + droop * length * 0.35
    c2x, c2y = sx + side * length * 0.55, sy - length * 0.22 + droop * length * 0.45
    return (f'<path d="M{sx:.1f},{sy:.1f} Q{c1x:.1f},{c1y:.1f} {ex:.1f},{ey:.1f} '
            f'Q{c2x:.1f},{c2y:.1f} {sx:.1f},{sy + 5:.1f} Z" fill="{fill}"/>'
            f'<path d="M{sx:.1f},{sy + 2:.1f} Q{(c1x + c2x) / 2:.1f},{(c1y + c2y) / 2:.1f} {ex:.1f},{ey:.1f}" '
            f'stroke="{rib}" stroke-width="1" fill="none" opacity="0.6"/>')


def maize_plant(x, base, scale, h, tip="Maize"):
    """A maize (corn) plant: green and upright when healthy, yellow/brown and drooping when dry."""
    leaf = _by_health(h, "#43a047", "#c9b037", "#9c7a4a")
    stem = _by_health(h, "#2e7d32", "#9e8a2a", "#7a5c37")
    rib = _by_health(h, "#a5d6a7", "#f0e08a", "#d7b98a")
    height = 150 * scale * (0.72 + 0.28 * h)
    bend = (1 - h) * 22 * scale
    top_x, top_y = x + bend, base - height
    droop = 0.12 + (1 - h) * 0.9
    parts = [f'<path d="M{x},{base} Q{x + bend * 0.2:.1f},{base - height * 0.6:.1f} {top_x:.1f},{top_y:.1f}" '
             f'stroke="{stem}" stroke-width="{6 * scale:.1f}" fill="none" stroke-linecap="round"/>']
    for i, frac in enumerate([0.16, 0.3, 0.44, 0.58, 0.72, 0.84]):
        side = -1 if i % 2 == 0 else 1
        sx = x + bend * frac * frac
        sy = base - height * frac
        length = 72 * scale * (0.85 + 0.15 * h) * (1 - frac * 0.45)
        parts.append(_leaf(sx, sy, side, length, droop, leaf, rib))
    if h > 0.2:  # cob with husk
        cy, cx = base - height * 0.5, x + bend * 0.25 + 9 * scale
        size = scale * (0.55 + 0.45 * h)
        cob = _by_health(h, "#f6c945", "#e0b85a", "#c49a5a")
        parts.append(f'<g transform="translate({cx:.1f},{cy:.1f}) rotate(22) scale({size:.2f})">'
                     f'<ellipse cx="6" cy="-18" rx="7" ry="20" fill="{cob}"/>'
                     f'<path d="M0,6 Q-6,-14 2,-38 Q4,-14 12,6 Z" fill="{leaf}" opacity="0.95"/>'
                     f'<path d="M6,-38 Q10,-48 14,-50" stroke="#a1662f" stroke-width="2" fill="none"/></g>')
    tassel = _by_health(h, "#d9b45a", "#c9a24a", "#a07c4a")
    for a in (-35, -15, 0, 15, 35):
        rad = np.radians(a - 90)
        parts.append(f'<line x1="{top_x:.1f}" y1="{top_y:.1f}" x2="{top_x + np.cos(rad) * 16 * scale:.1f}" '
                     f'y2="{top_y + np.sin(rad) * 16 * scale + (1 - h) * 8:.1f}" stroke="{tassel}" '
                     f'stroke-width="{2 * scale:.1f}" stroke-linecap="round"/>')
    return _plant_group(x, base, "".join(parts), tip, amp=1 + 2.5 * h)


def _plant_group(x, base, inner, tip, amp=2.0, dur=None):
    dur = dur or round(2.6 + (x % 7) * 0.25, 2)
    delay = round((x % 5) * -0.4, 2)
    return (f'<g class="dw-plant" style="transform-origin:{x}px {base}px"><title>{tip}</title>'
            f'<g class="dw-sway" style="transform-origin:{x}px {base}px;--amp:{amp:.1f}deg;'
            f'animation-duration:{dur}s;animation-delay:{delay}s">{inner}</g></g>')


def crop_icon(name, x, base, scale=1.0):
    """Draws a crop by its name (maize, sorghum, teff, wheat, legumes, millet, root crops, coffee...)."""
    n = name.lower()
    if any(k in n for k in ["maize", "corn", "በቆሎ"]):
        return maize_plant(x, base, scale * 0.9, 0.95, tip=name)
    g = "#43a047"
    if "sorghum" in n or "millet" in n:
        head = "#a0522d" if "sorghum" in n else "#d4a548"
        inner = [f'<path d="M{x},{base} L{x},{base - 120 * scale}" stroke="#2e7d32" stroke-width="{5 * scale}"/>']
        for i, frac in enumerate([0.2, 0.38, 0.56, 0.72]):
            inner.append(_leaf(x, base - 120 * scale * frac, -1 if i % 2 else 1, 55 * scale * (1 - frac * 0.4),
                               0.25, g, "#a5d6a7"))
        if "sorghum" in n:
            for dx, dy in [(0, 0), (-6, 8), (6, 8), (-4, 17), (4, 17), (0, 24), (-7, -6), (7, -6), (0, -12)]:
                inner.append(f'<circle cx="{x + dx * scale}" cy="{base - 132 * scale + dy * scale}" '
                             f'r="{5 * scale}" fill="{head}"/>')
        else:
            inner.append(f'<rect x="{x - 6 * scale}" y="{base - 160 * scale}" width="{12 * scale}" '
                         f'height="{42 * scale}" rx="{6 * scale}" fill="{head}"/>')
        return _plant_group(x, base, "".join(inner), name)
    if "teff" in n or "grass" in n:
        inner = []
        for a in range(-50, 55, 10):
            rad = np.radians(a - 90)
            ex, ey = x + np.cos(rad) * 95 * scale, base + np.sin(rad) * 95 * scale
            inner.append(f'<path d="M{x},{base} Q{x + (ex - x) * 0.3:.1f},{base - 60 * scale:.1f} {ex:.1f},{ey:.1f}" '
                         f'stroke="#7cb342" stroke-width="{1.6 * scale}" fill="none"/>'
                         f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="{2.4 * scale}" fill="#c8a165"/>')
        return _plant_group(x, base, "".join(inner), name)
    if any(k in n for k in ["wheat", "barley", "oat"]):
        inner = []
        for dx in (-14, 0, 14):
            sx = x + dx * scale
            inner.append(f'<path d="M{x},{base} Q{sx},{base - 70 * scale} {sx},{base - 120 * scale}" '
                         f'stroke="#9e9d24" stroke-width="{2.5 * scale}" fill="none"/>')
            for k in range(6):
                for s in (-1, 1):
                    inner.append(f'<ellipse cx="{sx + s * 4 * scale}" cy="{base - (122 + k * 8) * scale}" '
                                 f'rx="{3 * scale}" ry="{5.5 * scale}" fill="#e2b54a" '
                                 f'transform="rotate({s * 25} {sx + s * 4 * scale} {base - (122 + k * 8) * scale})"/>')
        return _plant_group(x, base, "".join(inner), name)
    if any(k in n for k in ["bean", "pea", "lentil", "haricot", "chickpea", "soy", "groundnut", "peanut",
                            "legume", "pulse", "vetch"]):
        inner = [f'<path d="M{x},{base} Q{x - 10 * scale},{base - 50 * scale} {x},{base - 85 * scale}" '
                 f'stroke="#558b2f" stroke-width="{3 * scale}" fill="none"/>']
        for dx, dy in [(-22, -40), (20, -50), (-16, -70), (16, -82), (0, -95), (-28, -60), (28, -66)]:
            inner.append(f'<ellipse cx="{x + dx * scale}" cy="{base + dy * scale}" rx="{12 * scale}" '
                         f'ry="{8 * scale}" fill="{g}"/>')
        for dx, dy in [(-8, -30), (10, -38), (-2, -55)]:
            inner.append(f'<path d="M{x + dx * scale},{base + dy * scale} q{6 * scale},{14 * scale} '
                         f'{2 * scale},{26 * scale}" stroke="#8bc34a" stroke-width="{5 * scale}" '
                         f'stroke-linecap="round" fill="none"/>')
        return _plant_group(x, base, "".join(inner), name)
    if any(k in n for k in ["cassava", "potato", "yam", "enset", "taro"]):
        inner = [f'<ellipse cx="{x + 8 * scale}" cy="{base + 10 * scale}" rx="{22 * scale}" ry="{8 * scale}" '
                 f'fill="#8d6e63" transform="rotate(15 {x} {base})"/>',
                 f'<path d="M{x},{base} L{x},{base - 90 * scale}" stroke="#6d4c41" stroke-width="{3 * scale}"/>']
        for cx_, cy_ in [(x, base - 95 * scale), (x - 20 * scale, base - 60 * scale), (x + 20 * scale, base - 70 * scale)]:
            for a in range(-60, 61, 30):
                inner.append(f'<ellipse cx="{cx_}" cy="{cy_ - 14 * scale}" rx="{4 * scale}" ry="{15 * scale}" '
                             f'fill="{g}" transform="rotate({a} {cx_} {cy_})"/>')
        return _plant_group(x, base, "".join(inner), name)
    if "coffee" in n:
        inner = [f'<path d="M{x},{base} L{x},{base - 100 * scale}" stroke="#5d4037" stroke-width="{4 * scale}"/>']
        for k in range(5):
            y = base - (25 + k * 17) * scale
            w = (40 - k * 6) * scale
            inner.append(f'<ellipse cx="{x - w / 2}" cy="{y}" rx="{w / 2}" ry="{6 * scale}" fill="#2e7d32"/>'
                         f'<ellipse cx="{x + w / 2}" cy="{y}" rx="{w / 2}" ry="{6 * scale}" fill="#388e3c"/>'
                         f'<circle cx="{x + 4 * scale}" cy="{y + 7 * scale}" r="{3.5 * scale}" fill="#c62828"/>')
        return _plant_group(x, base, "".join(inner), name)
    # vegetables / anything else: a seedling
    inner = (f'<path d="M{x},{base} Q{x - 4 * scale},{base - 40 * scale} {x},{base - 70 * scale}" '
             f'stroke="#558b2f" stroke-width="{3.5 * scale}" fill="none"/>'
             + _leaf(x, base - 55 * scale, -1, 42 * scale, 0.1, g, "#a5d6a7")
             + _leaf(x, base - 65 * scale, 1, 46 * scale, 0.05, "#66bb6a", "#c8e6c9"))
    return _plant_group(x, base, inner, name)


SCENE_CSS = """
<style>
.dw-sway {animation-name: dwSway; animation-timing-function: ease-in-out; animation-iteration-count: infinite;
          animation-direction: alternate; transform-box: view-box;}
@keyframes dwSway {from {transform: rotate(calc(var(--amp) * -1));} to {transform: rotate(var(--amp));}}
.dw-plant {transform-box: view-box; transition: transform .35s ease, filter .35s ease; cursor: pointer;}
.dw-plant:hover {transform: scale(1.08); filter: brightness(1.18) drop-shadow(0 0 6px rgba(255,255,255,.35));}
.dw-spin {transform-box: fill-box; transform-origin: center; animation: dwSpin 18s linear infinite;}
@keyframes dwSpin {to {transform: rotate(360deg);}}
.dw-cloud {animation: dwCloud 26s ease-in-out infinite alternate;}
@keyframes dwCloud {from {transform: translateX(-30px);} to {transform: translateX(40px);}}
.dw-rain {animation: dwRain 1.1s linear infinite;}
@keyframes dwRain {from {transform: translateY(-30px); opacity: 0;} 20% {opacity: .9;}
                   to {transform: translateY(150px); opacity: 0;}}
.dw-heat {animation: dwHeat 2.6s ease-in-out infinite;}
@keyframes dwHeat {from {transform: translateY(10px); opacity: 0;} 50% {opacity: .7;}
                   to {transform: translateY(-30px); opacity: 0;}}
.dw-pulse {transform-box: fill-box; transform-origin: center; animation: dwPulse 2.4s ease-in-out infinite;}
@keyframes dwPulse {0%,100% {transform: scale(1);} 50% {transform: scale(1.08);}}
.dw-grow {transform-box: fill-box; transform-origin: bottom; animation: dwGrow 3s ease-in-out infinite alternate;}
@keyframes dwGrow {from {transform: scaleY(.35);} to {transform: scaleY(1);}}
.dw-drip {animation: dwDrip 1.6s ease-in infinite;}
@keyframes dwDrip {from {transform: translateY(0); opacity: 1;} to {transform: translateY(34px); opacity: 0;}}
.dw-draw {stroke-dasharray: 600; stroke-dashoffset: 600; animation: dwDraw 4s ease forwards infinite;}
@keyframes dwDraw {to {stroke-dashoffset: 0;}}
.dw-bird {animation: dwBird 30s linear infinite;}
@keyframes dwBird {from {transform: translateX(-80px);} to {transform: translateX(680px);}}
.dw-hover {transition: transform .3s ease; transform-box: fill-box; transform-origin: center; cursor: pointer;}
.dw-hover:hover {transform: scale(1.12);}
</style>
"""


def _sky(w, h, top, bottom, uid):
    return (f'<defs><linearGradient id="sky{uid}" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0" stop-color="{top}"/><stop offset="1" stop-color="{bottom}"/></linearGradient></defs>'
            f'<rect width="{w}" height="{h}" fill="url(#sky{uid})"/>')


def _sun(cx, cy, r, color="#ffd54f", glow=0.35):
    rays = "".join(f'<line x1="{cx}" y1="{cy - r - 6}" x2="{cx}" y2="{cy - r - 16}" stroke="{color}" '
                   f'stroke-width="3" stroke-linecap="round" transform="rotate({a} {cx} {cy})"/>'
                   for a in range(0, 360, 30))
    return (f'<circle cx="{cx}" cy="{cy}" r="{r * 1.9}" fill="{color}" opacity="{glow * 0.5:.2f}"/>'
            f'<g class="dw-spin">{rays}</g><circle cx="{cx}" cy="{cy}" r="{r}" fill="{color}"><title>Sun</title></circle>')


def _cloud(x, y, s=1.0, color="#ffffff", op=0.9):
    return (f'<g class="dw-cloud" opacity="{op}"><ellipse cx="{x}" cy="{y}" rx="{30 * s}" ry="{13 * s}" fill="{color}"/>'
            f'<ellipse cx="{x + 18 * s}" cy="{y - 9 * s}" rx="{20 * s}" ry="{14 * s}" fill="{color}"/>'
            f'<ellipse cx="{x - 16 * s}" cy="{y - 5 * s}" rx="{15 * s}" ry="{11 * s}" fill="{color}"/></g>')


def scene_field():
    """Overview hero: a healthy maize field."""
    w, h = 600, 260
    s = [_sky(w, h, "#5fb0e8", "#d6efff", "f"), _sun(510, 58, 26), _cloud(150, 60, 1.1), _cloud(330, 40, 0.8),
         '<g class="dw-bird"><path d="M40,70 q6,-6 12,0 q6,-6 12,0" stroke="#37474f" stroke-width="2" fill="none"/>'
         '<path d="M70,56 q5,-5 10,0 q5,-5 10,0" stroke="#37474f" stroke-width="2" fill="none"/></g>',
         f'<path d="M0,190 Q150,150 300,180 T600,170 L600,{h} L0,{h} Z" fill="#9ccc65"/>',
         f'<path d="M0,212 Q200,195 400,210 T600,205 L600,{h} L0,{h} Z" fill="#6d4c2f"/>']
    for i, (x, sc) in enumerate([(60, 0.75), (140, 0.95), (225, 0.8), (310, 1.05), (395, 0.85), (475, 1.0), (555, 0.78)]):
        s.append(maize_plant(x, 222 + (i % 2) * 6, sc, 0.97 - (i % 3) * 0.03, tip="Healthy maize (በቆሎ)"))
    return f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">{SCENE_CSS}{"".join(s)}</svg>'


def scene_plant(health):
    """Prediction page: maize that reacts to the drought risk (health 1 = wet, 0 = severe drought)."""
    w, hgt = 360, 300
    top = _by_health(health, "#4fa3e0", "#f2c46b", "#e8894a")
    bottom = _by_health(health, "#d4ecff", "#fde9b8", "#f9d3a1")
    soil = _by_health(health, "#5d4037", "#8d6e4f", "#b08a5a")
    s = [_sky(w, hgt, top, bottom, "p"),
         _sun(300, 52, 22 + (1 - health) * 14, "#ffca28" if health > 0.4 else "#ff9800", 0.25 + (1 - health) * 0.5)]
    if health > 0.55:
        s.append(_cloud(110, 50, 1.2, "#eceff1", 0.95))
        for i in range(14):
            x = 60 + i * 11
            s.append(f'<line class="dw-rain" x1="{x}" y1="70" x2="{x - 3}" y2="82" stroke="#1e88e5" '
                     f'stroke-width="2" stroke-linecap="round" style="animation-delay:{(i * 0.17) % 1.1:.2f}s"/>')
    elif health > 0.3:
        s.append(_cloud(110, 55, 0.9, "#fff8e1", 0.7))
    if health < 0.45:
        for i in range(5):
            x = 40 + i * 65
            s.append(f'<path class="dw-heat" d="M{x},230 q6,-8 0,-16 q-6,-8 0,-16" stroke="#ff7043" '
                     f'stroke-width="2" fill="none" style="animation-delay:{i * 0.5}s"/>')
    s.append(f'<rect y="238" width="{w}" height="{hgt - 238}" fill="{soil}"/>')
    crack_op = max(0.0, (0.5 - health) / 0.5)
    if crack_op > 0:
        s.append(f'<g stroke="#4e342e" stroke-width="1.6" fill="none" opacity="{crack_op:.2f}">'
                 '<path d="M30,250 l12,10 l-6,12 l14,10"/><path d="M120,245 l-8,14 l10,8 l-4,16"/>'
                 '<path d="M215,250 l14,8 l-4,14 l12,8"/><path d="M300,246 l-10,12 l8,12 l-6,14"/></g>')
    if health > 0.6:
        s.append(f'<ellipse cx="180" cy="246" rx="120" ry="5" fill="#1e88e5" opacity="0.25"/>')
    s.append(maize_plant(85, 242, 0.85, health, tip="Neighbour plant"))
    s.append(maize_plant(285, 242, 0.8, health, tip="Neighbour plant"))
    s.append(maize_plant(185, 246, 1.35, health, tip=f"Crop health: {health * 100:.0f}%"))
    return f'<svg viewBox="0 0 {w} {hgt}" xmlns="http://www.w3.org/2000/svg">{SCENE_CSS}{"".join(s)}</svg>'


def scene_analysis():
    """Risk analysis: sun, thermometer, risk bars and a trend line."""
    s = [_sky(360, 220, "#ffb74d", "#fff3e0", "a"), _sun(60, 55, 22, "#ff9800", 0.5),
         '<rect y="185" width="360" height="35" fill="#a1887f"/>',
         '<g class="dw-hover"><title>Temperature</title><rect x="110" y="40" width="18" height="120" rx="9" '
         'fill="#fff" stroke="#6d4c41" stroke-width="2"/><circle cx="119" cy="168" r="15" fill="#e53935" '
         'stroke="#6d4c41" stroke-width="2"/><rect class="dw-grow" x="114" y="70" width="8" height="95" rx="4" '
         'fill="#e53935"/></g>']
    for i, (risk, hh) in enumerate(zip(RISK_ORDER, [55, 90, 125])):
        x = 170 + i * 52
        s.append(f'<g class="dw-hover"><title>{risk}</title><rect class="dw-grow" x="{x}" y="{185 - hh}" width="36" '
                 f'height="{hh}" rx="6" fill="{RISK_COLORS.get(risk, "#888")}" style="animation-delay:{i * 0.4}s"/></g>')
    s.append('<polyline class="dw-draw" points="160,120 200,100 240,108 280,70 330,50" stroke="#37474f" '
             'stroke-width="3" fill="none" stroke-linecap="round" stroke-linejoin="round"/>')
    return f'<svg viewBox="0 0 360 220" xmlns="http://www.w3.org/2000/svg">{SCENE_CSS}{"".join(s)}</svg>'


def scene_crops(crop_names, risk=None):
    """Crop page: draws each recommended crop; hover a crop to see its name."""
    names = (crop_names or ["Maize", "Sorghum", "Teff", "Haricot bean"])[:6]
    w = max(360, 120 * len(names))
    health = risk_health(risk) if risk else 0.9
    top = _by_health(health, "#81c784", "#ffe082", "#ffab91")
    s = [_sky(w, 240, top, "#f1f8e9", "c"), _sun(w - 45, 42, 18, "#ffd54f", 0.3),
         f'<rect y="200" width="{w}" height="40" fill="#6d4c2f"/>']
    step = w / len(names)
    for i, name in enumerate(names):
        x = step * i + step / 2
        s.append(crop_icon(name, x, 202, 0.95))
        label = name if len(name) <= 16 else name[:15] + "…"
        s.append(f'<text x="{x:.0f}" y="226" text-anchor="middle" font-size="13" font-weight="700" '
                 f'fill="#fff" font-family="sans-serif">{label}</text>')
    return f'<svg viewBox="0 0 {w} 240" xmlns="http://www.w3.org/2000/svg">{SCENE_CSS}{"".join(s)}</svg>'


def scene_actions(risk=None):
    """Actions page: water tank, drip irrigation, mulch and growing seedlings."""
    level = {RISK_ORDER[0]: 0.85, RISK_ORDER[1]: 0.5, RISK_ORDER[2]: 0.2}.get(risk, 0.6)
    tank_h = 100
    water_h = tank_h * level
    s = [_sky(360, 220, "#90caf9", "#e3f2fd", "x"), _cloud(250, 40, 1.0),
         '<rect y="180" width="360" height="40" fill="#6d4c2f"/>',
         '<g fill="#a1887f">' + "".join(f'<ellipse cx="{x}" cy="182" rx="7" ry="3"/>' for x in range(100, 350, 18)) + '</g>',
         f'<g class="dw-hover"><title>Water storage: {level * 100:.0f}% full</title>'
         f'<rect x="20" y="{175 - tank_h}" width="60" height="{tank_h}" rx="6" fill="#eceff1" stroke="#546e7a" stroke-width="2"/>'
         f'<rect x="22" y="{175 - water_h}" width="56" height="{water_h - 2}" rx="4" fill="#42a5f5"/></g>',
         '<path d="M80,160 L345,160" stroke="#37474f" stroke-width="5" stroke-linecap="round"/>']
    for i, x in enumerate(range(120, 345, 50)):
        s.append(f'<circle cx="{x}" cy="160" r="4" fill="#263238"/>'
                 f'<circle class="dw-drip" cx="{x}" cy="166" r="3" fill="#1e88e5" style="animation-delay:{i * 0.3}s"/>')
        s.append(f'<g class="dw-grow" style="animation-delay:{i * 0.5}s"><title>Seedling</title>'
                 f'<path d="M{x + 12},180 L{x + 12},150" stroke="#2e7d32" stroke-width="3"/>'
                 f'<ellipse cx="{x + 4}" cy="152" rx="9" ry="4" fill="#43a047" transform="rotate(-25 {x + 4} 152)"/>'
                 f'<ellipse cx="{x + 20}" cy="148" rx="9" ry="4" fill="#66bb6a" transform="rotate(25 {x + 20} 148)"/></g>')
    return f'<svg viewBox="0 0 360 220" xmlns="http://www.w3.org/2000/svg">{SCENE_CSS}{"".join(s)}</svg>'


def scene_performance():
    """Model performance: animated bar chart, target and check mark."""
    s = [_sky(360, 220, "#26a69a", "#e0f2f1", "m"), '<rect y="190" width="360" height="30" fill="#004d40" opacity=".35"/>']
    for i, (hh, col) in enumerate([(70, "#80cbc4"), (105, "#4db6ac"), (140, "#00897b")]):
        x = 40 + i * 50
        s.append(f'<g class="dw-hover"><title>Model {i + 1}</title><rect class="dw-grow" x="{x}" y="{190 - hh}" '
                 f'width="34" height="{hh}" rx="6" fill="{col}" style="animation-delay:{i * 0.4}s"/></g>')
    s.append('<g class="dw-pulse"><title>Target: high macro F1</title>'
             '<circle cx="270" cy="100" r="55" fill="#fff"/><circle cx="270" cy="100" r="40" fill="#ef5350"/>'
             '<circle cx="270" cy="100" r="26" fill="#fff"/><circle cx="270" cy="100" r="12" fill="#ef5350"/></g>'
             '<path d="M320,40 L276,96" stroke="#37474f" stroke-width="4" stroke-linecap="round"/>'
             '<path d="M320,40 l10,-4 l-4,10 Z" fill="#37474f"/>'
             '<circle cx="320" cy="170" r="18" fill="#2e7d32"/>'
             '<path class="dw-draw" d="M311,170 l6,7 l12,-14" stroke="#fff" stroke-width="4" fill="none" '
             'stroke-linecap="round" stroke-linejoin="round"/>')
    return f'<svg viewBox="0 0 360 220" xmlns="http://www.w3.org/2000/svg">{SCENE_CSS}{"".join(s)}</svg>'


def show_html(html, height):
    if components is not None and hasattr(components, "html"):
        components.html(html, height=height)
    else:
        st.html(html)


def render_scene(svg, height=320):
    show_html("<html><body style='margin:0;background:transparent'>"
              "<style>svg{width:100%;height:" + str(height - 6) + "px;border-radius:16px;display:block}</style>"
              + svg + "</body></html>", height)


def page_banner(num, title, subtitle, svg, height=230):
    css = """<style>
    body {margin:0; font-family: "Source Sans Pro", "Segoe UI", sans-serif;}
    .wrap {display:flex; align-items:center; justify-content:space-between; gap:16px; height:%dpx;
           padding:0 26px; border-radius:18px; color:#fff; overflow:hidden; box-sizing:border-box;
           background:linear-gradient(135deg,#0b3324 0%%,#14532d 55%%,#1b5e20 100%%);}
    .num {color:#4ade80; font-weight:700; font-size:15px; letter-spacing:3px;}
    h1 {margin:6px 0 8px; font-size:32px; line-height:1.15;}
    p {margin:0; color:#d1fae5; font-size:16px; max-width:470px;}
    .art {height:100%%; flex:0 0 48%%; display:flex; align-items:center; justify-content:flex-end;}
    .art svg {height:92%%; width:100%%; border-radius:14px;}
    @media (max-width: 680px) {.art {display:none;} h1 {font-size:24px;}}
    </style>""" % (height - 8)
    show_html(f"<html><head>{css}</head><body><div class='wrap'><div><div class='num'>{num}</div>"
              f"<h1>{title}</h1><p>{subtitle}</p></div><div class='art'>{svg}</div></div></body></html>", height)


# ==================================================================
# Small UI helpers
# ==================================================================
def risk_badge(risk):
    st.markdown(f"<div class='dw-badge' style='background:{RISK_COLORS.get(risk, '#555')}'>"
                f"{RISK_ICONS.get(risk, '')} {risk}</div>", unsafe_allow_html=True)


def probability_bars(probs):
    rows = "".join(
        f"<div class='dw-prob-row'><span>{RISK_ICONS.get(r, '')} {r}</span><b>{p * 100:.1f}%</b></div>"
        f"<div class='dw-prob-track'><div class='dw-prob-fill' style='width:{p * 100:.1f}%;"
        f"background:{RISK_COLORS.get(r, '#888')}'></div></div><div style='height:8px'></div>"
        for r, p in zip(RISK_ORDER, probs))
    st.markdown(f"<div class='dw-prob'>{rows}</div>", unsafe_allow_html=True)


def chips(items):
    st.markdown("".join(f"<span class='dw-chip'>🌱 {i}</span>" for i in items) or "-", unsafe_allow_html=True)


def action_steps(items, color):
    html = "".join(f"<div class='dw-step'><div class='dw-step-num' style='background:{color}'>{k}</div>"
                   f"<div>{text}</div></div>" for k, text in enumerate(items, 1))
    st.markdown(html or "-", unsafe_allow_html=True)


def default_index(options, value, fallback=0):
    return options.index(value) if value in options else fallback


def last_prediction():
    return st.session_state.get("last_prediction", {})


def need_data_message():
    if data_status == "missing":
        st.info("📂 Upload **data.xlsx** (your training dataset) to the GitHub repo next to `app.py` "
                "to see drought statistics and charts here. Add `openpyxl` to requirements.txt.")
    else:
        st.warning(f"data.xlsx was found but could not be read: {data_status}")


# ==================================================================
# Sidebar navigation
# ==================================================================
with st.sidebar:
    st.markdown("## 🌽 DroughtWatch")
    st.caption("Drought risk prediction and crop advice")
    page_labels = [f"{num}  {title}" for num, title, _ in PAGES]
    choice = st.radio("Pages", page_labels, label_visibility="collapsed",
                      index=st.session_state.get("page_index", 0))
    st.session_state["page_index"] = page_labels.index(choice)
    st.divider()
    best_row = METRICS.loc[BEST_NAME] if BEST_NAME in METRICS.index else None
    st.markdown(f"**Model:** {BEST_NAME}")
    if best_row is not None:
        st.markdown(f"**Test macro F1:** {best_row['Macro F1']:.3f}  \n**Test accuracy:** {best_row['Accuracy']:.3f}")
    st.caption("SPI_3_Month is a rainfall z-score proxy computed from the training data, not the official SPI.")

PAGE_NUM, PAGE_TITLE, PAGE_SUB = PAGES[st.session_state["page_index"]]


# ==================================================================
# 01 Overview Dashboard
# ==================================================================
def page_overview():
    page_banner("01 · OVERVIEW", "Drought Risk Prediction &amp; Crop Advice",
                "Machine-learning early warning for drought in Ethiopia's agro-ecological zones, "
                "with crop and action recommendations for farmers.", scene_field(), height=260)

    st.subheader("Key indicators")
    if df is not None:
        k = st.columns(5)
        k[0].metric("Records", f"{len(df):,}")
        k[1].metric("Regions", df["Region"].nunique() if "Region" in df else len(REGIONS))
        k[2].metric("Locations", df["Location"].nunique() if "Location" in df else "-")
        k[3].metric("Avg rainfall", f"{df['Rainfall_mm'].mean():.0f} mm" if "Rainfall_mm" in df else "-")
        severe_share = (df["Risk"] == RISK_ORDER[-1]).mean() * 100
        k[4].metric("Severe drought share", f"{severe_share:.1f}%")
    k = st.columns(4)
    k[0].metric("Best model", BEST_NAME)
    if best_row is not None:
        k[1].metric("Test macro F1", f"{best_row['Macro F1']:.3f}")
        k[2].metric("Test accuracy", f"{best_row['Accuracy']:.3f}")
    k[3].metric("Agro-ecological zones", len(ALL_ZONES))

    if df is None:
        need_data_message()
        return

    st.subheader("Drought statistics")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        counts = df["Risk"].value_counts().reindex(RISK_ORDER, fill_value=0).rename_axis("Risk").reset_index(name="Records")
        counts["Percent"] = (counts["Records"] / counts["Records"].sum() * 100).round(1)
        sel = alt.selection_point(fields=["Risk"], bind="legend")
        donut = (alt.Chart(counts).mark_arc(innerRadius=70, cornerRadius=4, stroke=None)
                 .encode(theta="Records:Q",
                         color=alt.Color("Risk:N", scale=RISK_SCALE, sort=RISK_ORDER, legend=alt.Legend(orient="bottom")),
                         opacity=alt.condition(sel, alt.value(1), alt.value(0.25)),
                         tooltip=["Risk", "Records", alt.Tooltip("Percent:Q", format=".1f", title="Percent (%)")])
                 .add_params(sel).properties(height=320, title="Class distribution (click the legend)"))
        stretch(st.altair_chart, donut)
    with c2:
        grp = df.groupby(["Region", "Risk"]).size().reset_index(name="Records")
        grp["Share"] = grp["Records"] / grp.groupby("Region")["Records"].transform("sum")
        order = (grp[grp["Risk"] == RISK_ORDER[-1]].sort_values("Share", ascending=False)["Region"].tolist()
                 + [r for r in grp["Region"].unique() if r not in grp[grp["Risk"] == RISK_ORDER[-1]]["Region"].tolist()])
        bars = (alt.Chart(grp).mark_bar()
                .encode(y=alt.Y("Region:N", sort=order, title=None),
                        x=alt.X("Share:Q", stack="normalize", axis=alt.Axis(format="%"), title="Share of records"),
                        color=alt.Color("Risk:N", scale=RISK_SCALE, sort=RISK_ORDER, legend=None),
                        order=alt.Order("risk_rank:Q"),
                        tooltip=["Region", "Risk", "Records", alt.Tooltip("Share:Q", format=".1%")])
                .transform_calculate(risk_rank=f"indexof({json.dumps(RISK_ORDER)}, datum.Risk)")
                .properties(height=320, title="Drought risk by region (sorted by severe share)"))
        stretch(st.altair_chart, bars)

    c3, c4 = st.columns(2)
    with c3:
        rain = df.groupby("Region")["Rainfall_mm"].mean().reset_index()
        chart = (alt.Chart(rain).mark_bar(cornerRadiusEnd=4, color="#1e88e5")
                 .encode(x=alt.X("Rainfall_mm:Q", title="Average rainfall (mm)"),
                         y=alt.Y("Region:N", sort="-x", title=None),
                         tooltip=["Region", alt.Tooltip("Rainfall_mm:Q", format=".0f", title="Avg rainfall (mm)")])
                 .properties(height=300, title="Average rainfall by region"))
        stretch(st.altair_chart, chart)
    with c4:
        st.markdown("**Drought hotspots** (zones with the highest severe-drought share)")
        hot = (df.groupby(["Region", "Agro_Ecological_Zone"])
               .agg(Records=("Risk", "size"), Severe_share=("Risk", lambda s: (s == RISK_ORDER[-1]).mean() * 100),
                    Avg_rainfall=("Rainfall_mm", "mean"))
               .reset_index().sort_values("Severe_share", ascending=False).head(8))
        stretch(st.dataframe, hot.style.format({"Severe_share": "{:.1f}%", "Avg_rainfall": "{:.0f} mm"})
                .bar(subset=["Severe_share"], color="rgba(198,40,40,0.55)", vmin=0, vmax=100), hide_index=True)


# ==================================================================
# 02 Drought Prediction
# ==================================================================
def scenario_values(name):
    med = {c: float(NUMERIC_RANGES[c]["median"]) for c in BASE_INPUTS}
    if name == "Typical (median)":
        return med
    target = RISK_ORDER[-1] if name.startswith("Dry") else RISK_ORDER[0]
    if df is not None and (df["Risk"] == target).any():
        vals = df.loc[df["Risk"] == target, BASE_INPUTS].median()
        return {c: float(vals[c]) if pd.notna(vals[c]) else med[c] for c in BASE_INPUTS}
    out = {}
    for c in BASE_INPUTS:
        lo, hi = NUMERIC_RANGES[c]["min"], NUMERIC_RANGES[c]["max"]
        wet_high = c in ("Rainfall_mm", "Soil_Moisture_pct", "Humidity_pct")
        frac = (0.85 if wet_high else 0.25) if target == RISK_ORDER[0] else (0.1 if wet_high else 0.85)
        out[c] = lo + (hi - lo) * frac
    return out


def number_input_for(col, value, key):
    label, help_text = FEATURE_HELP[col]
    r = NUMERIC_RANGES[col]
    low, high = float(r["min"]), float(r["max"])
    pad = (high - low) * 0.25 if high > low else 1.0
    lo_b, hi_b = round(low - pad, 2), round(high + pad, 2)
    return st.number_input(label, min_value=lo_b, max_value=hi_b, value=float(np.clip(round(value, 2), lo_b, hi_b)),
                           help=f"{help_text} Training range: {low:.1f} – {high:.1f}", key=key)


def page_prediction():
    page_banner("02 · PREDICTION", "Drought Prediction",
                "Enter weather and soil data. The maize plant reacts live to the predicted drought risk.",
                scene_plant(0.9), height=220)
    tab_single, tab_batch = st.tabs(["🔍 Single prediction", "📄 Batch prediction (CSV)"])

    with tab_single:
        left, right = st.columns([1.25, 1])
        with left:
            scenario = st.radio("Start from", ["Typical (median)", "Dry season example", "Wet season example"],
                                horizontal=True)
            defaults = scenario_values(scenario)
            c_loc1, c_loc2 = st.columns(2)
            region = c_loc1.selectbox("Region", REGIONS, index=default_index(REGIONS, last_prediction().get("region")))
            zone_options = ZONES_BY_REGION.get(region, ALL_ZONES)
            zone = c_loc2.selectbox("Agro-ecological zone", zone_options,
                                    index=default_index(zone_options, last_prediction().get("zone")))
            st.markdown("**🌦️ Climate**")
            cc = st.columns(3)
            values = {}
            for i, c in enumerate(["Rainfall_mm", "Max_Temp_C", "Min_Temp_C"]):
                with cc[i]:
                    values[c] = number_input_for(c, defaults[c], f"{c}_{scenario}")
            st.markdown("**💧 Water and soil**")
            cc = st.columns(3)
            for i, c in enumerate(["Humidity_pct", "Evapotranspiration_mm", "Soil_Moisture_pct"]):
                with cc[i]:
                    values[c] = number_input_for(c, defaults[c], f"{c}_{scenario}")
            if values["Max_Temp_C"] < values["Min_Temp_C"]:
                st.warning("Maximum temperature is lower than minimum temperature. Please check the values.")

        record = pd.DataFrame([{"Region": region, "Agro_Ecological_Zone": zone, **values}])
        result = predict(record).iloc[0]
        risk = result["Predicted_Risk"]
        probs = [float(result[f"Prob_{r}"]) for r in RISK_ORDER]
        health = health_from_proba(probs)
        st.session_state["last_prediction"] = {"region": region, "zone": zone, "risk": risk, "inputs": values}

        with right:
            render_scene(scene_plant(health), height=300)
            st.caption("🖱️ Hover the plants. Change any value and the field updates instantly.")
            risk_badge(risk)
            probability_bars(probs)

        crops, actions = recommend(risk, zone)
        st.divider()
        r1, r2, r3 = st.columns([1, 1.3, 1])
        with r1:
            st.markdown("#### 🌱 Recommended crops")
            chips(split_items(crops, crops=True) or [crops])
            st.caption("More on page 04 · Crop Recommendation")
        with r2:
            st.markdown("#### 🛠️ Recommended actions")
            action_steps(split_items(actions)[:4] or [actions], RISK_COLORS.get(risk, "#555"))
            st.caption("More on page 05 · Agricultural Actions")
        with r3:
            st.markdown("#### 📐 Derived features")
            st.metric("Rainfall anomaly", f"{result['Rainfall_Anomaly_pct']:+.1f}%")
            st.metric("SPI (3-month proxy)", f"{result['SPI_3_Month']:+.2f}")
            st.metric("Temperature range", f"{result['Temperature_Range_C']:.1f} °C")

        out_of_range = [FEATURE_HELP[c][0] for c in BASE_INPUTS
                        if not (NUMERIC_RANGES[c]["min"] <= values[c] <= NUMERIC_RANGES[c]["max"])]
        if out_of_range:
            st.info("These values are outside the training data range, so the prediction is less reliable: "
                    + ", ".join(out_of_range))

    with tab_batch:
        required = ["Region", "Agro_Ecological_Zone"] + BASE_INPUTS
        st.write("Upload a CSV with these columns:")
        st.code(", ".join(required))
        template = pd.DataFrame([{"Region": REGIONS[0],
                                  "Agro_Ecological_Zone": ZONES_BY_REGION.get(REGIONS[0], ALL_ZONES)[0],
                                  **{c: NUMERIC_RANGES[c]["median"] for c in BASE_INPUTS}}])
        st.download_button("⬇️ Download CSV template", template.to_csv(index=False).encode("utf-8"),
                           "drought_input_template.csv", "text/csv")
        uploaded = st.file_uploader("CSV file", type=["csv"])
        if uploaded is not None:
            data = pd.read_csv(uploaded)
            missing = [c for c in required if c not in data.columns]
            if missing:
                st.error(f"Missing columns: {', '.join(missing)}")
                return
            data = data.copy()
            for c in ["Region", "Agro_Ecological_Zone"]:
                data[c] = data[c].astype(str).str.strip()
            for c in BASE_INPUTS:
                data[c] = pd.to_numeric(data[c], errors="coerce")
            preds = predict(data[required])
            recs = [recommend(r, z) for r, z in zip(preds["Predicted_Risk"], preds["Agro_Ecological_Zone"])]
            preds["Recommended_Crops"] = [r[0] for r in recs]
            preds["Recommended_Actions"] = [r[1] for r in recs]
            show_cols = required + ["Predicted_Risk"] + [f"Prob_{r}" for r in RISK_ORDER] + \
                ["Recommended_Crops", "Recommended_Actions"]
            st.success(f"Predicted {len(preds)} rows.")
            k = st.columns(len(RISK_ORDER))
            for i, r in enumerate(RISK_ORDER):
                k[i].metric(f"{RISK_ICONS.get(r, '')} {r}", int((preds["Predicted_Risk"] == r).sum()))
            stretch(st.dataframe, preds[show_cols], hide_index=True)
            st.download_button("⬇️ Download predictions", preds[show_cols].to_csv(index=False).encode("utf-8"),
                               "drought_predictions.csv", "text/csv")


# ==================================================================
# 03 Risk Analysis
# ==================================================================
def page_analysis():
    page_banner("03 · ANALYSIS", "Risk Analysis",
                "Explore how rainfall, temperature and soil moisture move a location between "
                "No, Moderate and Severe Drought.", scene_analysis(), height=220)

    st.subheader("🔬 What-if analysis")
    st.caption("Change one variable across its full range while keeping the others fixed, "
               "and see how the predicted risk changes.")
    last = last_prediction()
    c1, c2, c3 = st.columns(3)
    labels = {FEATURE_HELP[c][0]: c for c in BASE_INPUTS}
    var_label = c1.selectbox("Variable to change", list(labels))
    var = labels[var_label]
    region = c2.selectbox("Region ", REGIONS, index=default_index(REGIONS, last.get("region")))
    zones = ZONES_BY_REGION.get(region, ALL_ZONES)
    zone = c3.selectbox("Agro-ecological zone ", zones, index=default_index(zones, last.get("zone")))
    base_values = last.get("inputs") or {c: NUMERIC_RANGES[c]["median"] for c in BASE_INPUTS}
    st.caption("Other values: " + ("from your last prediction on page 02." if last.get("inputs")
                                   else "training medians (make a prediction on page 02 to use your own)."))

    lo, hi = NUMERIC_RANGES[var]["min"], NUMERIC_RANGES[var]["max"]
    grid = np.linspace(lo, hi, 80)
    frame = pd.DataFrame([{"Region": region, "Agro_Ecological_Zone": zone, **base_values}] * len(grid))
    frame[var] = grid
    res = predict(frame)
    long = res[[var] + [f"Prob_{r}" for r in RISK_ORDER]].melt(id_vars=var, var_name="Risk", value_name="Probability")
    long["Risk"] = long["Risk"].str.replace("Prob_", "", regex=False)
    hover = alt.selection_point(fields=[var], nearest=True, on="mouseover", empty=False)
    base = alt.Chart(long).encode(x=alt.X(f"{var}:Q", title=var_label))
    lines = base.mark_line(strokeWidth=3).encode(
        y=alt.Y("Probability:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Risk:N", scale=RISK_SCALE, sort=RISK_ORDER, legend=alt.Legend(orient="bottom")))
    points = base.mark_point(size=70, filled=True).encode(
        y="Probability:Q", color=alt.Color("Risk:N", scale=RISK_SCALE, legend=None),
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip(f"{var}:Q", format=".1f", title=var_label), "Risk",
                 alt.Tooltip("Probability:Q", format=".1%")]).add_params(hover)
    rule = base.mark_rule(color="gray").encode(opacity=alt.condition(hover, alt.value(0.5), alt.value(0)))
    layers = [lines, points, rule]
    if last.get("inputs"):
        layers.append(alt.Chart(pd.DataFrame({var: [base_values[var]]})).mark_rule(strokeDash=[6, 4], color="#90a4ae")
                      .encode(x=f"{var}:Q", tooltip=[alt.Tooltip(f"{var}:Q", title="Your value", format=".1f")]))
    stretch(st.altair_chart, alt.layer(*layers).properties(height=340))

    labels_seq = res["Predicted_Risk"].tolist()
    changes = [f"**{labels_seq[i - 1]} → {labels_seq[i]}** at about **{grid[i]:.1f}**"
               for i in range(1, len(grid)) if labels_seq[i] != labels_seq[i - 1]]
    if changes:
        st.markdown("Predicted risk changes: " + " · ".join(changes))
    else:
        st.markdown(f"Across this range the prediction stays **{labels_seq[0]}**.")

    st.divider()
    st.subheader("📊 Dataset analysis")
    if df is None:
        need_data_message()
        return
    regions_sel = st.multiselect("Filter regions", sorted(df["Region"].unique()), default=sorted(df["Region"].unique()))
    data = df[df["Region"].isin(regions_sel)] if regions_sel else df
    k = st.columns(len(RISK_ORDER))
    for i, r in enumerate(RISK_ORDER):
        n = int((data["Risk"] == r).sum())
        k[i].metric(f"{RISK_ICONS.get(r, '')} {r}", f"{n:,}", f"{n / max(len(data), 1) * 100:.1f}% of records",
                    delta_color="off")

    c1, c2 = st.columns(2)
    with c1:
        scatter = (alt.Chart(data).mark_circle(size=45, opacity=0.7)
                   .encode(x=alt.X("Rainfall_mm:Q", title="Rainfall (mm)"),
                           y=alt.Y("Soil_Moisture_pct:Q", title="Soil moisture (%)"),
                           color=alt.Color("Risk:N", scale=RISK_SCALE, sort=RISK_ORDER, legend=alt.Legend(orient="bottom")),
                           tooltip=[c for c in ["Region", "Location", "Agro_Ecological_Zone"] if c in data.columns]
                           + ["Risk", alt.Tooltip("Rainfall_mm:Q", format=".0f"), alt.Tooltip("Soil_Moisture_pct:Q", format=".1f")])
                   .interactive().properties(height=340, title="Rainfall vs soil moisture (scroll to zoom)"))
        stretch(st.altair_chart, scatter)
    with c2:
        feature_label = st.selectbox("Feature by risk class", list(labels), index=0)
        feat = labels[feature_label]
        box = (alt.Chart(data).mark_boxplot(size=50, extent="min-max")
               .encode(x=alt.X("Risk:N", sort=RISK_ORDER, title=None),
                       y=alt.Y(f"{feat}:Q", title=feature_label),
                       color=alt.Color("Risk:N", scale=RISK_SCALE, legend=None))
               .properties(height=290))
        stretch(st.altair_chart, box)

    heat = data.groupby(["Agro_Ecological_Zone", "Risk"]).size().reset_index(name="Records")
    base_h = alt.Chart(heat).encode(x=alt.X("Risk:N", sort=RISK_ORDER, title=None),
                                    y=alt.Y("Agro_Ecological_Zone:N", title=None))
    heatmap = (base_h.mark_rect(cornerRadius=4).encode(color=alt.Color("Records:Q", scale=alt.Scale(scheme="orangered")),
                                                      tooltip=["Agro_Ecological_Zone", "Risk", "Records"])
               + base_h.mark_text(fontWeight="bold").encode(text="Records:Q"))
    stretch(st.altair_chart, heatmap.properties(height=max(200, 34 * heat["Agro_Ecological_Zone"].nunique()),
                                                title="Records per agro-ecological zone and risk class"))

    st.markdown("**Average conditions per risk class**")
    profile = data.groupby("Risk")[BASE_INPUTS].mean().reindex(RISK_ORDER).rename(columns=lambda c: FEATURE_HELP[c][0])
    stretch(st.dataframe, profile.style.format("{:.1f}"))


# ==================================================================
# 04 Crop Recommendation
# ==================================================================
def page_crops():
    last = last_prediction()
    banner_slot = st.container()
    c1, c2 = st.columns([1, 1.3])
    zone = c1.selectbox("Agro-ecological zone", ALL_ZONES, index=default_index(ALL_ZONES, last.get("zone")))
    risk = c2.radio("Drought level", RISK_ORDER, horizontal=True,
                    index=default_index(RISK_ORDER, last.get("risk")))
    crops, _ = recommend(risk, zone)
    crop_list = split_items(crops, crops=True) or [crops]
    with banner_slot:
        page_banner("04 · CROPS", "Crop Recommendation",
                    f"Suitable crops for <b>{zone}</b> under <b>{risk}</b>. Hover a crop to see its name.",
                    scene_crops(crop_list, risk), height=240)
    if last.get("risk"):
        st.caption(f"Your last prediction (page 02): {RISK_ICONS.get(last['risk'], '')} {last['risk']} in "
                   f"{last.get('zone')} - selected by default.")
    st.markdown(f"#### {RISK_ICONS.get(risk, '')} Recommended crops")
    chips(crop_list)

    st.divider()
    st.subheader("All recommendations by zone and drought level")
    rows = {}
    for key, value in artifacts["crops_by_zone_risk"].items():
        z, r = key.split("|", 1)
        rows.setdefault(z, {})[r] = value
    matrix = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=RISK_ORDER).sort_index()
    matrix.index.name = "Agro-ecological zone"
    stretch(st.dataframe, matrix.fillna("-"))

    if df is not None and "Previous_Crop" in df.columns:
        st.subheader(f"Crops previously grown in {zone}")
        prev = (df[df["Agro_Ecological_Zone"] == zone]["Previous_Crop"].value_counts().head(10)
                .rename_axis("Crop").reset_index(name="Records"))
        if len(prev):
            chart = (alt.Chart(prev).mark_bar(cornerRadiusEnd=4, color="#43a047")
                     .encode(x="Records:Q", y=alt.Y("Crop:N", sort="-x", title=None), tooltip=["Crop", "Records"])
                     .properties(height=40 * len(prev) + 40))
            stretch(st.altair_chart, chart)


# ==================================================================
# 05 Agricultural Actions
# ==================================================================
GENERAL_PRACTICE = {
    "Before drought": ["Harvest and store rainwater (ponds, tanks)", "Plant early-maturing, drought-tolerant varieties",
                       "Build soil and water conservation structures (terraces, bunds)"],
    "During drought": ["Use mulching to keep soil moisture", "Prioritise irrigation for critical crop stages",
                       "Reduce plant density and control weeds"],
    "After drought": ["Replant with short-season crops if possible", "Restore soil fertility with manure or compost",
                      "Review early-warning information for the next season"],
}


def page_actions():
    last = last_prediction()
    banner_slot = st.container()
    risk = st.radio("Drought level", RISK_ORDER, horizontal=True, index=default_index(RISK_ORDER, last.get("risk")))
    with banner_slot:
        page_banner("05 · ACTIONS", "Agricultural Actions",
                    f"Drought prevention and mitigation steps for <b>{risk}</b>. "
                    "The water tank shows how much water reserve the situation calls for.",
                    scene_actions(risk), height=220)
    actions = artifacts["actions_by_risk"].get(risk, "-")
    st.markdown(f"#### {RISK_ICONS.get(risk, '')} Recommended actions for {risk}")
    action_steps(split_items(actions) or [actions], RISK_COLORS.get(risk, "#555"))

    st.divider()
    st.subheader("Compare all drought levels")
    cols = st.columns(len(RISK_ORDER))
    for col, r in zip(cols, RISK_ORDER):
        items = split_items(artifacts["actions_by_risk"].get(r, "-")) or [artifacts["actions_by_risk"].get(r, "-")]
        lis = "".join(f"<li>{i}</li>" for i in items)
        col.markdown(f"<div class='dw-card' style='border-top:5px solid {RISK_COLORS.get(r, '#888')}'>"
                     f"<h4>{RISK_ICONS.get(r, '')} {r}</h4><ul style='margin:0;padding-left:18px'>{lis}</ul></div>",
                     unsafe_allow_html=True)

    st.subheader("General drought-management practice")
    st.caption("Standard agronomic guidance, shown for context (not produced by the model).")
    cols = st.columns(3)
    for col, (stage, items) in zip(cols, GENERAL_PRACTICE.items()):
        lis = "".join(f"<li>{i}</li>" for i in items)
        col.markdown(f"<div class='dw-card'><h4>{stage}</h4><ul style='margin:0;padding-left:18px'>{lis}</ul></div>",
                     unsafe_allow_html=True)


# ==================================================================
# 06 Model Performance
# ==================================================================
def page_performance():
    page_banner("06 · PERFORMANCE", "Model Performance",
                "Decision Tree, Random Forest and XGBoost compared on the test set, "
                "against a rainfall-only baseline and on unseen locations.", scene_performance(), height=220)
    k = st.columns(4)
    k[0].metric("Best model", BEST_NAME)
    if best_row is not None:
        k[1].metric("CV macro F1", f"{best_row['CV Macro F1']:.3f}")
        k[2].metric("Test macro F1", f"{best_row['Macro F1']:.3f}")
        k[3].metric("Balanced accuracy", f"{best_row['Balanced Accuracy']:.3f}")

    st.subheader("Model comparison (test set)")
    stretch(st.dataframe, METRICS.style.format("{:.4f}").highlight_max(axis=0, props=BEST_CELL_STYLE))
    st.caption("Highlighted = best value in each column.")
    long = METRICS.reset_index().melt(id_vars="Model", var_name="Metric", value_name="Score")
    low = max(0.0, float(long["Score"].min()) - 0.05)
    chart = (alt.Chart(long).mark_bar(cornerRadiusEnd=3)
             .encode(x=alt.X("Metric:N", title=None), xOffset="Model:N",
                     y=alt.Y("Score:Q", scale=alt.Scale(domain=[low, 1], clamp=True)),
                     color=alt.Color("Model:N", scale=alt.Scale(range=["#00897b", "#f9a825", "#5c6bc0"]),
                                     legend=alt.Legend(orient="bottom")),
                     tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".4f")])
             .properties(height=320))
    stretch(st.altair_chart, chart)

    st.subheader("Baseline: rainfall-only rule")
    st.write("A simple rule that looks only at rainfall. It shows how much the model adds beyond rainfall thresholds.")
    baseline = artifacts["baseline_rainfall_only"]
    stretch(st.dataframe, pd.DataFrame([baseline]).style.format("{:.4f}"), hide_index=True)
    best_f1 = float(METRICS["Macro F1"].max())
    if best_f1 >= 0.99:
        st.info(
            f"**Why are the scores almost perfect ({best_f1:.3f})?** In this dataset the drought label was "
            "created from rainfall-based rules, so the models can learn that rule almost exactly. "
            f"The rainfall-only baseline already reaches a macro F1 of {baseline['Macro F1']:.3f}. "
            "These scores show the model reproduces the dataset's labelling rule; they do not prove the same "
            "accuracy on real field observations. Testing on independently labelled drought data "
            "(e.g. official SPI or reported drought events) is needed for that.")

    st.subheader("Unseen-location check")
    st.write("Macro F1 when the test locations were never seen in training (grouped cross-validation).")
    loc = pd.DataFrame(artifacts["unseen_location_check"])
    if "Model" in loc.columns:
        loc = loc.set_index("Model")
    stretch(st.dataframe, loc.style.format("{:.4f}").highlight_min(axis=0, props=WORST_CELL_STYLE))
    st.caption("Highlighted = lowest value in each column.")
    fold_cols = [c for c in loc.columns if c.startswith("Fold")]
    if fold_cols:
        folds = loc[fold_cols].reset_index().melt(id_vars="Model", var_name="Fold", value_name="Macro F1")
        line = (alt.Chart(folds).mark_line(point=True, strokeWidth=3)
                .encode(x=alt.X("Fold:N", title=None),
                        y=alt.Y("Macro F1:Q", scale=alt.Scale(zero=False)),
                        color=alt.Color("Model:N", scale=alt.Scale(range=["#00897b", "#f9a825", "#5c6bc0"]),
                                        legend=alt.Legend(orient="bottom")),
                        tooltip=["Model", "Fold", alt.Tooltip("Macro F1:Q", format=".4f")])
                .properties(height=280))
        stretch(st.altair_chart, line)

    images = [("01_class_distribution.png", "Class distribution"), ("02_rainfall_by_risk.png", "Rainfall by risk class"),
              ("04_model_comparison.png", "Model comparison"), ("05_confusion_matrices.png", "Confusion matrices"),
              ("06_feature_importance.png", "Feature importance"), ("03_correlation_heatmap.png", "Correlation heatmap")]
    found = [(find_file(f), cap) for f, cap in images if find_file(f)]
    if found:
        st.subheader("Graphs from training")
        cols = st.columns(2)
        for i, (path, cap) in enumerate(found):
            with cols[i % 2]:
                stretch(st.image, path, caption=cap)


# ==================================================================
# Router
# ==================================================================
{
    "01": page_overview, "02": page_prediction, "03": page_analysis,
    "04": page_crops, "05": page_actions, "06": page_performance,
}[PAGE_NUM]()
