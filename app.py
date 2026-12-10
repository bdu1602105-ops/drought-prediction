from __future__ import annotations

import json
import warnings
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st


# ---------------------------------------------------------------------
# Paths and app configuration
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" if (ROOT / "outputs").exists() else ROOT


def find_file(filename: str) -> Path:
    """Prefer outputs/ but also support files stored beside app.py."""
    for candidate in (OUTPUT_DIR / filename, ROOT / filename):
        if candidate.exists():
            return candidate
    return OUTPUT_DIR / filename


MODEL_PATH = find_file("drought_weather_model.joblib")
META_PATH = find_file("model_metadata.json")
STATS_PATH = find_file("dashboard_stats.json")
ZONE_DEMO_PATH = find_file("zone_demo_data.csv")

st.set_page_config(
    page_title="Drought Intelligence | Ethiopia",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

RISK_ORDER = ["No Drought", "Moderate Drought", "Severe Drought"]
RISK_COLORS = {
    "No Drought": "#2E9D69",
    "Moderate Drought": "#E7A93B",
    "Severe Drought": "#D95D5D",
}
ZONE_ORDER = ["Bereha", "Kolla", "Weynadega", "Dega"]
WEATHER_LABELS = {
    "Rainfall_mm": "Rainfall (mm)",
    "Max_Temp_C": "Maximum temperature (°C)",
    "Min_Temp_C": "Minimum temperature (°C)",
    "Humidity_pct": "Humidity (%)",
    "Evapotranspiration_mm": "Evapotranspiration (mm)",
    "Soil_Moisture_pct": "Soil moisture (%)",
}
LOW_CONFIDENCE = 0.60

# Zone recommendations are general decision-support examples, not a
# locally validated agronomic prescription. See the in-app disclaimer.
ZONE_CROPS = {
    "Bereha": [
        "Pearl millet", "Sorghum", "Short-duration sorghum", "Cowpea",
    ],
    "Kolla": [
        "Sorghum", "Pearl millet", "Early-maturing maize", "Cowpea", "Teff",
    ],
    "Weynadega": [
        "Teff", "Early-maturing maize", "Chickpea", "Barley", "Sorghum",
    ],
    "Dega": [
        "Barley", "Wheat", "Chickpea", "Teff", "Common bean",
    ],
}

CROP_INFO = {
    "Pearl millet": ("Very high", "Short", "Heat- and drought-adapted cereal; suitability depends on locally adapted varieties."),
    "Sorghum": ("High", "Medium", "Deep roots and the ability to pause growth during dry spells."),
    "Short-duration sorghum": ("High", "Short", "A shorter maturity option that may reduce exposure to late-season dry spells."),
    "Cowpea": ("High", "Short", "A short-season legume that can also contribute nitrogen to the farming system."),
    "Chickpea": ("Medium-High", "Medium", "Can use residual soil moisture; confirm local variety and planting window."),
    "Early-maturing maize": ("Medium", "Short-Medium", "A shorter-season maize option; still sensitive to moisture stress at flowering."),
    "Teff": ("Medium", "Short-Medium", "An important Ethiopian cereal with flexible local production systems."),
    "Barley": ("Medium", "Short-Medium", "A cereal commonly grown in cooler highland systems; variety choice matters."),
    "Maize": ("Low-Medium", "Medium-Long", "High water demand, particularly around flowering."),
    "Wheat": ("Low-Medium", "Medium", "Needs reliable moisture during grain filling."),
    "Common bean": ("Low-Medium", "Short", "A short-season crop, but sensitive to heat and water stress."),
}
RISK_CROP_FILTER = {
    "No Drought": set(CROP_INFO),
    "Moderate Drought": {
        "Sorghum", "Pearl millet", "Early-maturing maize", "Cowpea", "Chickpea",
    },
    "Severe Drought": {
        "Short-duration sorghum", "Pearl millet", "Cowpea",
    },
}

ACTIONS_BY_CATEGORY = {
    "No Drought": [
        "Use locally recommended planting dates and certified, suitable seed.",
        "Maintain soil fertility with locally appropriate organic and mineral inputs.",
        "Use contour farming, residue retention and other soil-conservation practices.",
        "Monitor rainfall and soil moisture throughout the growing season.",
        "Use integrated pest and disease management.",
    ],
    "Moderate Drought": [
        "Prefer locally tested, early-maturing or drought-tolerant varieties.",
        "Conserve soil moisture with mulch, residue cover and minimum soil disturbance.",
        "Harvest and store runoff using locally approved water-harvesting methods.",
        "Adjust planting decisions to verified onset-of-rain information.",
        "Prioritize limited supplemental irrigation for critical crop-growth stages.",
        "Monitor crop condition and local drought advisories frequently.",
    ],
    "Severe Drought": [
        "Consult local extension staff before committing scarce seed and other inputs.",
        "Use short-duration, locally proven drought-tolerant crops only where conditions remain viable.",
        "Protect remaining soil moisture with mulch and avoid unnecessary soil disturbance.",
        "Prioritize water for household and livestock needs; irrigate only under a safe local water plan.",
        "Consider replanting or alternative livelihood decisions only with local extension guidance.",
        "Monitor food security, livestock condition and official early-warning information.",
    ],
}

PHASE_ACTIONS = {
    "Prevention (before the season)": [
        ("Water harvesting", "Build and maintain locally appropriate ponds, check dams, terraces and tied ridges to capture runoff."),
        ("Drought-tolerant seed", "Choose early-maturing, locally tested varieties and keep a reserve of seed."),
        ("Soil health", "Add organic matter and compost to improve soil structure and water-holding capacity."),
        ("Crop diversification", "Mix cereals with legumes and spread planting dates to reduce exposure to a single risk."),
        ("Early-warning use", "Follow national and regional seasonal forecasts and plan planting around the rainfall outlook."),
        ("Preparedness", "Review household water, fodder, seed and savings plans before the season."),
    ],
    "Mitigation (during a drought)": [
        ("Mulching and residue cover", "Reduce evaporation and help keep the soil surface cooler."),
        ("Efficient irrigation", "Use targeted irrigation at critical growth stages only where water is available and sustainable."),
        ("Weed control", "Remove weeds early so they do not compete with crops for scarce moisture."),
        ("Livestock management", "Plan fodder and water access early and seek local advice on livestock condition."),
        ("Water priorities", "Protect drinking water and essential household and livestock needs."),
        ("Seek support", "Contact extension offices and relevant support services early."),
    ],
    "Recovery (after a drought)": [
        ("Re-establish cover", "Plant suitable cover crops or short-season crops to protect exposed soil."),
        ("Restore soil", "Rebuild fertility with compost, manure and suitable legume rotations."),
        ("Rebuild seed stocks", "Use trusted community seed systems and certified seed suppliers."),
        ("Repair water structures", "Maintain ponds, terraces and other water-harvesting structures."),
        ("Review and learn", "Record what worked and adjust varieties and planting dates for the next season."),
    ],
}


# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root { --deep-green: #103B2D; --leaf: #237A53; --soft: #F3F7F4; }
    .stApp { background: #F6F8F7; }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0C3025 0%, #123F30 100%);
    }
    section[data-testid="stSidebar"] * { color: #F4F8F5 !important; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: rgba(255,255,255,0.07);
        padding: 0.55rem 0.65rem;
        border-radius: 0.6rem;
        margin-bottom: 0.25rem;
    }
    .hero {
        padding: 1.35rem 1.55rem;
        border-radius: 1.05rem;
        color: white;
        background: linear-gradient(115deg, #103B2D 0%, #216B4B 60%, #6D9C68 100%);
        margin-bottom: 1.1rem;
    }
    .hero h1 { color: white; margin: 0 0 .3rem 0; font-size: 2rem; }
    .hero p { color: #E7F1EA; margin: 0; font-size: 1rem; }
    .eyebrow {
        letter-spacing: .11em; text-transform: uppercase;
        color: #CBE5D3; font-size: .72rem; font-weight: 700;
        margin-bottom: .35rem;
    }
    .section-note { color: #65736C; font-size: .88rem; }
    .status-chip {
        display: inline-block; border-radius: 999px; padding: .23rem .62rem;
        font-size: .76rem; font-weight: 700; background: #E4F2E9; color: #216B4B;
    }
    div[data-testid="stMetric"] {
        background: white; padding: .85rem 1rem; border-radius: .8rem;
        border: 1px solid #E5ECE7; box-shadow: 0 2px 10px rgba(16,59,45,.04);
    }
    div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"] {
        background: white; padding: .35rem; border-radius: .8rem;
        border: 1px solid #E5ECE7;
    }
    .small-muted { color: #68766F; font-size: .82rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def hero(title: str, subtitle: str, eyebrow: str = "ETHIOPIA • AGRICULTURAL RISK ANALYTICS") -> None:
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{eyebrow}</div>'
        f'<h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def plotly_theme(fig, height: int = 360):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=48, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial, sans-serif", color="#24372E"),
        legend_title_text="",
    )
    return fig


# ---------------------------------------------------------------------
# Data and model loading
# ---------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_stats():
    if not STATS_PATH.exists():
        return None
    return json.loads(STATS_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_zone_demo():
    if not ZONE_DEMO_PATH.exists():
        return None
    df = pd.read_csv(ZONE_DEMO_PATH)
    required = {"zone", "risk_category", "illustrative_count", "illustrative_percent", "data_status"}
    if not required.issubset(df.columns):
        return None
    return df


@st.cache_resource(show_spinner="Loading the trained drought model...")
def load_model():
    if not MODEL_PATH.exists():
        return None, None, f"Model file not found: {MODEL_PATH.name}"
    if not META_PATH.exists():
        return None, None, f"Metadata file not found: {META_PATH.name}"

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    expected_sklearn = meta.get("software_versions", {}).get("scikit_learn")
    if expected_sklearn and sklearn.__version__ != expected_sklearn:
        return (
            None,
            meta,
            "Environment mismatch: this model was saved with scikit-learn "
            f"{expected_sklearn}, but this app is running {sklearn.__version__}. "
            "Install the supplied requirements.txt and redeploy.",
        )

    expected_xgb = meta.get("software_versions", {}).get("xgboost")
    if expected_xgb:
        try:
            actual_xgb = version("xgboost")
        except PackageNotFoundError:
            return None, meta, "The xgboost package is not installed. Install requirements.txt."
        if actual_xgb != expected_xgb:
            return (
                None,
                meta,
                f"XGBoost version mismatch: model expects {expected_xgb}; app has {actual_xgb}. "
                "Install the supplied requirements.txt and redeploy.",
            )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = joblib.load(MODEL_PATH)
        return model, meta, None
    except Exception as exc:
        return None, meta, f"Could not load the model artifact: {type(exc).__name__}: {exc}"


def fmt(value, suffix=""):
    try:
        return f"{float(value):,.1f}{suffix}"
    except (TypeError, ValueError):
        return "n/a"


def get_model_feature_importance(model, meta):
    """Read importance from the final estimator inside the saved pipeline."""
    if model is None:
        return None
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    values = getattr(estimator, "feature_importances_", None)
    if values is None:
        return None
    names = meta.get("features", [])
    if len(names) != len(values):
        return None
    return pd.DataFrame({"Feature": names, "Importance": values}).sort_values(
        "Importance", ascending=False
    )


def make_model_input(base_values: dict, meta: dict) -> pd.DataFrame:
    """Build features in the exact order declared in model_metadata.json."""
    row = dict(base_values)
    row["Mean_Temp_C"] = (row["Max_Temp_C"] + row["Min_Temp_C"]) / 2
    row["Temperature_Range_C"] = row["Max_Temp_C"] - row["Min_Temp_C"]
    features = meta["features"]
    missing = [name for name in features if name not in row]
    if missing:
        raise ValueError(f"Metadata requests features not created by this app: {missing}")
    return pd.DataFrame([{name: row[name] for name in features}], columns=features)


def recommend_crops(zone: str, risk: str):
    zone_options = ZONE_CROPS.get(zone, [])
    risk_options = RISK_CROP_FILTER.get(risk, set())
    return [name for name in zone_options if name in risk_options]


def log_prediction(zone: str, risk: str, confidence: float, region: str):
    st.session_state.setdefault("prediction_history", [])
    st.session_state.prediction_history.append({
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Zone": zone,
        "Region": region,
        "Predicted risk": risk,
        "Confidence": round(float(confidence), 4),
    })
    # Keep session memory bounded.
    st.session_state.prediction_history = st.session_state.prediction_history[-500:]


def add_download_csv(df: pd.DataFrame, label: str, filename: str):
    st.download_button(
        label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        use_container_width=False,
    )


# ---------------------------------------------------------------------
# Page 1: Overview
# ---------------------------------------------------------------------
def page_overview(stats, model, meta):
    hero(
        "Drought Intelligence Dashboard",
        "Machine-learning drought-risk screening and agricultural decision support for Ethiopia.",
    )
    if stats is None:
        st.warning("dashboard_stats.json was not found. Add it to the outputs folder.")
        return

    metrics = stats.get("model_metrics", [])
    best_name = stats.get("best_model", "n/a")
    best = next((m for m in metrics if m.get("Model") == best_name), None)
    regions = stats.get("region_by_category", {})
    total_regions = len(regions) if regions else "n/a"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Training records", f"{stats.get('total_records', 0):,}")
    k2.metric("Regions represented", total_regions)
    k3.metric("Selected model", best_name)
    k4.metric("Cross-validation macro F1", f"{best.get('CV_Macro_F1', float('nan')):.4f}" if best else "n/a")

    st.subheader("Drought-risk distribution in the supplied dataset")
    counts = pd.Series(stats.get("class_counts", {})).reindex(RISK_ORDER).fillna(0)
    percentages = pd.Series(stats.get("class_pct", {})).reindex(RISK_ORDER).fillna(0)
    left, right = st.columns([1, 1.25])
    with left:
        fig = go.Figure(go.Pie(
            labels=counts.index,
            values=counts.values,
            hole=0.62,
            marker=dict(colors=[RISK_COLORS[x] for x in counts.index]),
            textinfo="label+percent",
            sort=False,
        ))
        fig.update_layout(title="Records by drought category", showlegend=False)
        plotly_theme(fig, 330)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        dist = pd.DataFrame({
            "Risk category": percentages.index,
            "Share (%)": percentages.values,
            "Records": counts.values,
        })
        fig = px.bar(
            dist, x="Risk category", y="Share (%)", color="Risk category",
            color_discrete_map=RISK_COLORS, text="Share (%)",
            hover_data={"Records": True, "Share (%)": ":.2f"},
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(title="Share of each drought category", showlegend=False, yaxis_title="Dataset share (%)")
        plotly_theme(fig, 330)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Weather patterns by drought category")
    means = stats.get("weather_means_by_category", {})
    available = [x for x in WEATHER_LABELS if x in means]
    if available:
        variable = st.selectbox(
            "Choose a weather variable",
            available,
            format_func=lambda x: WEATHER_LABELS[x],
            key="overview_weather_variable",
        )
        values = pd.DataFrame({
            "Risk category": RISK_ORDER,
            WEATHER_LABELS[variable]: [means.get(variable, {}).get(r, np.nan) for r in RISK_ORDER],
        })
        fig = px.bar(
            values, x="Risk category", y=WEATHER_LABELS[variable],
            color="Risk category", color_discrete_map=RISK_COLORS,
            text_auto=".2f",
        )
        fig.update_layout(title=f"Average {WEATHER_LABELS[variable].lower()} by risk category", showlegend=False)
        plotly_theme(fig, 330)
        st.plotly_chart(fig, use_container_width=True)

    if regions:
        st.subheader("Records by region and drought category")
        region_df = pd.DataFrame(regions).T.reindex(columns=RISK_ORDER).fillna(0)
        region_df.index.name = "Region"
        fig = go.Figure()
        for risk in RISK_ORDER:
            fig.add_bar(name=risk, x=region_df.index, y=region_df[risk], marker_color=RISK_COLORS[risk])
        fig.update_layout(barmode="stack", title="Dataset records by region", xaxis_title="", yaxis_title="Records")
        plotly_theme(fig, 410)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("These counts describe the supplied dataset records. They are not population-weighted or live regional drought estimates.")

    st.subheader("Predictions made in this browser session")
    history = st.session_state.get("prediction_history", [])
    if history:
        hdf = pd.DataFrame(history)
        per_risk = hdf.groupby("Predicted risk").size().reindex(RISK_ORDER).fillna(0).reset_index(name="Predictions")
        fig = px.bar(
            per_risk, x="Predicted risk", y="Predictions", color="Predicted risk",
            color_discrete_map=RISK_COLORS, text="Predictions",
        )
        fig.update_layout(title="Your prediction count by risk category", showlegend=False)
        plotly_theme(fig, 300)
        st.plotly_chart(fig, use_container_width=True)
        add_download_csv(hdf, "Download this session's prediction history", "session_prediction_history.csv")
    else:
        st.info("No predictions have been made in this browser session yet. Open Drought Prediction to create one.")

    st.caption(
        "Model evaluation scores are based on the supplied test split and cross-validation results. "
        "They do not establish independent field validation or real-time drought conditions."
    )


# ---------------------------------------------------------------------
# Page 2: Prediction
# ---------------------------------------------------------------------
def page_prediction(model, meta, model_error):
    hero(
        "Drought Prediction",
        "Enter weather and soil-moisture readings to estimate the model's drought-risk class.",
    )
    if model is None:
        st.error(model_error or "The trained model could not be loaded.")
        st.info("Check that the model, metadata and supplied requirements.txt are deployed together.")
        return

    st.markdown(
        '<span class="status-chip">Trained XGBoost pipeline</span> '
        '<span class="small-muted">Zone and region are contextual fields; they are not model input features.</span>',
        unsafe_allow_html=True,
    )
    with st.form("drought_prediction_form"):
        st.subheader("1. Location context")
        z1, z2 = st.columns(2)
        zone = z1.selectbox("Agro-ecological zone", ZONE_ORDER, key="prediction_zone")
        region = z2.selectbox(
            "Region (optional context)",
            ["Not specified", "Afar", "Amhara", "Benishangul-Gumuz", "Dire Dawa",
             "Gambella", "Oromia", "Sidama", "Somali", "South Ethiopia", "Tigray"],
            key="prediction_region",
        )

        st.subheader("2. Weather and soil inputs")
        st.caption("Enter measurements for the same period and location. Use local station or field measurements where possible.")
        a, b, c = st.columns(3)
        rainfall = a.number_input("Rainfall (mm)", min_value=0.0, max_value=5000.0, value=350.0, step=10.0)
        tmax = b.number_input("Maximum temperature (°C)", min_value=-10.0, max_value=55.0, value=32.0, step=0.5)
        tmin = c.number_input("Minimum temperature (°C)", min_value=-10.0, max_value=45.0, value=18.0, step=0.5)
        d, e, f = st.columns(3)
        humidity = d.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=45.0, step=1.0)
        et = e.number_input("Evapotranspiration (mm)", min_value=0.0, max_value=30.0, value=6.0, step=0.1)
        soil = f.number_input("Soil moisture (%)", min_value=0.0, max_value=100.0, value=20.0, step=1.0)
        submitted = st.form_submit_button("Predict drought risk", type="primary", use_container_width=True)

    if not submitted:
        st.info("Complete the inputs and select **Predict drought risk** to run the trained model.")
        return
    if tmax < tmin:
        st.error("Maximum temperature must be greater than or equal to minimum temperature.")
        return

    try:
        base_values = {
            "Rainfall_mm": rainfall,
            "Max_Temp_C": tmax,
            "Min_Temp_C": tmin,
            "Humidity_pct": humidity,
            "Evapotranspiration_mm": et,
            "Soil_Moisture_pct": soil,
        }
        model_input = make_model_input(base_values, meta)
        probabilities = model.predict_proba(model_input)[0]
        classes = getattr(model[-1] if hasattr(model, "steps") else model, "classes_", None)
        labels = meta["risk_labels"]
        if classes is None:
            ordered_labels = labels
        else:
            ordered_labels = [labels[int(class_id)] for class_id in classes]
        if len(probabilities) != len(ordered_labels):
            raise ValueError("Model probability outputs do not match the risk labels in metadata.")

        best_index = int(np.argmax(probabilities))
        risk = ordered_labels[best_index]
        confidence = float(probabilities[best_index])
        st.session_state["last_risk"] = risk
        st.session_state["last_zone"] = zone
        st.session_state["last_prediction"] = {
            "risk": risk,
            "zone": zone,
            "confidence": confidence,
            "probabilities": dict(zip(ordered_labels, [float(x) for x in probabilities])),
            "inputs": base_values,
        }
        log_prediction(zone, risk, confidence, region)

        st.divider()
        st.subheader("Prediction result")
        if risk == "Severe Drought":
            st.error(f"Predicted risk: {risk}")
        elif risk == "Moderate Drought":
            st.warning(f"Predicted risk: {risk}")
        else:
            st.success(f"Predicted risk: {risk}")

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted risk", risk)
        m2.metric("Model confidence", f"{confidence:.1%}")
        m3.metric("Selected zone", zone)

        probability_df = pd.DataFrame({
            "Risk category": ordered_labels,
            "Probability (%)": np.asarray(probabilities) * 100,
        })
        fig = px.bar(
            probability_df, x="Risk category", y="Probability (%)",
            color="Risk category", color_discrete_map=RISK_COLORS,
            text="Probability (%)",
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(title="Predicted class probabilities", showlegend=False, yaxis_range=[0, 110])
        plotly_theme(fig, 350)
        st.plotly_chart(fig, use_container_width=True)

        if confidence < LOW_CONFIDENCE:
            st.warning("Low model confidence: treat this result cautiously and confirm with local experts and observed field conditions.")
        else:
            st.info("Confidence is the model's estimated probability for the selected class; it is not a guarantee of the outcome.")

        st.subheader("Immediate contextual guidance")
        crop_matches = recommend_crops(zone, risk)
        if crop_matches:
            st.write("Potential crops to discuss with local extension staff: " + ", ".join(crop_matches))
        else:
            st.write("The general recommendation rules do not identify a strong zone-and-risk crop match. Seek local agronomic guidance before planting.")
        st.caption("The model itself uses the six weather/soil measurements plus two derived temperature features. Zone is used only to tailor the advisory text; it does not change the model probability.")
    except Exception as exc:
        st.error(f"Prediction could not be completed: {type(exc).__name__}: {exc}")
        st.info("Please verify that the model artifact and metadata belong to the same training run.")


# ---------------------------------------------------------------------
# Page 3: Agro-ecological Zone Analysis
# ---------------------------------------------------------------------
def page_zone_analysis(demo):
    hero(
        "Agro-ecological Zone Analysis",
        "Explore all four requested Ethiopian zones and compare illustrative risk profiles with predictions made in this session.",
    )
    st.warning(
        "Important: no agro-ecological-zone label appears in the supplied training statistics. "
        "The zone heatmap and demonstration counts below are synthetic illustrations, not observed Ethiopian drought rates."
    )
    if demo is None:
        st.error("zone_demo_data.csv is missing or has an unsupported structure.")
        return

    zone = st.selectbox("Explore an agro-ecological zone", ZONE_ORDER, key="zone_analysis_selector")
    selected = demo[demo["zone"] == zone].copy()
    st.markdown(f"**Selected zone: {zone}**")
    risk_order = RISK_ORDER
    pct = selected.set_index("risk_category")["illustrative_percent"].reindex(risk_order).fillna(0)
    cnt = selected.set_index("risk_category")["illustrative_count"].reindex(risk_order).fillna(0)
    a, b = st.columns(2)
    a.metric("Synthetic demonstration records", int(cnt.sum()))
    b.metric("Illustrative severe-risk share", f"{pct.get('Severe Drought', 0):.1f}%")

    heat = demo.pivot(index="zone", columns="risk_category", values="illustrative_percent")
    heat = heat.reindex(index=ZONE_ORDER, columns=RISK_ORDER).fillna(0)
    fig = go.Figure(go.Heatmap(
        z=heat.values,
        x=heat.columns,
        y=heat.index,
        text=[[f"{v:.1f}%" for v in row] for row in heat.values],
        texttemplate="%{text}",
        colorscale=[[0, "#EAF4EE"], [0.5, "#78C79A"], [1, "#145B3E"]],
        colorbar=dict(title="Illustrative<br>share (%)"),
        zmin=0, zmax=100,
    ))
    fig.update_layout(title="Drought-risk heatmap • synthetic demonstration data", xaxis_title="", yaxis_title="")
    plotly_theme(fig, 360)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Synthetic demonstration counts by risk category")
    fig = go.Figure()
    for risk in RISK_ORDER:
        risk_rows = demo[demo["risk_category"] == risk].set_index("zone").reindex(ZONE_ORDER)
        fig.add_bar(
            name=risk,
            x=ZONE_ORDER,
            y=risk_rows["illustrative_count"].fillna(0),
            marker_color=RISK_COLORS[risk],
        )
    fig.update_layout(
        barmode="stack",
        title="Illustrative sample counts per zone (not real model predictions)",
        xaxis_title="Agro-ecological zone",
        yaxis_title="Synthetic demonstration records",
    )
    plotly_theme(fig, 360)
    st.plotly_chart(fig, use_container_width=True)
    add_download_csv(demo, "Download synthetic zone demonstration CSV", "zone_demo_data.csv")

    st.subheader("Actual predictions from this browser session")
    history = st.session_state.get("prediction_history", [])
    if history:
        live = pd.DataFrame(history)
        live = live[live["Zone"] == zone]
        if live.empty:
            st.info("No model predictions have been made for this zone in the current browser session.")
        else:
            counts = live.groupby("Predicted risk").size().reindex(RISK_ORDER).fillna(0).reset_index(name="Predictions")
            fig = px.bar(
                counts, x="Predicted risk", y="Predictions",
                color="Predicted risk", color_discrete_map=RISK_COLORS,
                text="Predictions",
            )
            fig.update_layout(title=f"Model predictions made for {zone} in this session", showlegend=False)
            plotly_theme(fig, 310)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No model predictions have been recorded in this session yet. These will appear after you use the Drought Prediction page.")

    st.subheader("What the supplied dataset can show")
    st.write(
        "The supplied statistics contain counts by administrative region (for example, Afar and Amhara), "
        "but do not contain Bereha, Kolla, Weynadega or Dega labels. Administrative-region counts cannot "
        "be converted into agro-ecological-zone percentages without a location-to-zone crosswalk and the "
        "underlying observation-level data."
    )


# ---------------------------------------------------------------------
# Page 4: Crop Recommendation
# ---------------------------------------------------------------------
def page_crops():
    hero(
        "Crop Recommendation",
        "Filter general crop options using the selected agro-ecological zone and drought-risk category.",
    )
    last = st.session_state.get("last_prediction", {})
    default_zone = last.get("zone", st.session_state.get("last_zone", "Weynadega"))
    default_risk = last.get("risk", st.session_state.get("last_risk", "Moderate Drought"))
    z1, z2 = st.columns(2)
    zone = z1.selectbox("Agro-ecological zone", ZONE_ORDER, index=ZONE_ORDER.index(default_zone) if default_zone in ZONE_ORDER else 2, key="crop_zone")
    risk = z2.selectbox("Drought-risk level", RISK_ORDER, index=RISK_ORDER.index(default_risk) if default_risk in RISK_ORDER else 1, key="crop_risk")

    crops = recommend_crops(zone, risk)
    st.markdown(f"### {zone} • {risk}")
    if crops:
        cols = st.columns(2)
        for idx, name in enumerate(crops):
            tolerance, season, note = CROP_INFO[name]
            with cols[idx % 2].container(border=True):
                st.markdown(f"#### 🌱 {name}")
                st.write(f"**Drought tolerance:** {tolerance}")
                st.write(f"**Season length:** {season}")
                st.caption(note)
    else:
        st.warning(
            "The current general rule set has no crop option that matches both this zone and risk category. "
            "This does not mean that no crop can grow there. Consult local agricultural extension staff "
            "for location-specific advice and locally tested varieties."
        )

    with st.expander("Compare the crop guidance library"):
        table = pd.DataFrame(CROP_INFO, index=["Drought tolerance", "Season length", "Notes"]).T
        table["Zone examples"] = [
            ", ".join(zone_name for zone_name, crop_list in ZONE_CROPS.items() if name in crop_list)
            for name in table.index
        ]
        st.dataframe(table, use_container_width=True)

    st.info(
        "These are general rule-based suggestions, not outputs learned by the XGBoost model. "
        "Check altitude, soil, planting calendar, local variety trials, seed availability and extension advice before use."
    )


# ---------------------------------------------------------------------
# Page 5: Agricultural Actions
# ---------------------------------------------------------------------
def page_actions():
    hero(
        "Agricultural Actions",
        "Practical action prompts grouped by drought-risk level and the agricultural management cycle.",
    )
    tabs = st.tabs(["By drought-risk level", *PHASE_ACTIONS.keys()])
    with tabs[0]:
        last_risk = st.session_state.get("last_risk", "Moderate Drought")
        risk = st.radio(
            "Select drought-risk category",
            RISK_ORDER,
            index=RISK_ORDER.index(last_risk) if last_risk in RISK_ORDER else 1,
            horizontal=True,
            key="action_risk_choice",
        )
        for idx, action in enumerate(ACTIONS_BY_CATEGORY[risk], start=1):
            with st.container(border=True):
                st.markdown(f"**{idx}. {action}**")
    for tab, (phase, items) in zip(tabs[1:], PHASE_ACTIONS.items()):
        with tab:
            for title, description in items:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    st.write(description)
    st.caption("These actions are general guidance. Confirm feasibility, timing and water availability with local extension and water-management authorities.")


# ---------------------------------------------------------------------
# Page 6: Model Performance
# ---------------------------------------------------------------------
def page_model_performance(stats, model, meta):
    hero(
        "Model Performance",
        "Review the saved cross-validation and test metrics, confusion matrix and feature importance.",
    )
    if stats is None:
        st.error("dashboard_stats.json is required for the saved evaluation tables.")
        return

    metrics = pd.DataFrame(stats.get("model_metrics", []))
    if not metrics.empty:
        st.subheader("Model comparison")
        metric_cols = [c for c in ["Model", "CV_Macro_F1", "Test_Accuracy", "Test_Balanced_Accuracy", "Test_Macro_F1"] if c in metrics.columns]
        display = metrics[metric_cols].copy()
        numeric_cols = [c for c in display.columns if c != "Model"]
        display[numeric_cols] = display[numeric_cols].apply(pd.to_numeric, errors="coerce").round(4)
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.caption("Values are copied from dashboard_stats.json and describe the saved evaluation run.")

    matrix = stats.get("confusion_matrix")
    if matrix:
        labels = stats.get("labels", RISK_ORDER)
        matrix_df = pd.DataFrame(matrix, index=labels, columns=labels)
        fig = go.Figure(go.Heatmap(
            z=matrix_df.values,
            x=matrix_df.columns,
            y=matrix_df.index,
            text=matrix_df.values,
            texttemplate="%{text}",
            colorscale="Greens",
            colorbar=dict(title="Records"),
        ))
        fig.update_layout(
            title="Saved test-set confusion matrix",
            xaxis_title="Predicted class",
            yaxis_title="Actual class",
        )
        plotly_theme(fig, 390)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature importance from the uploaded model artifact")
    importance = get_model_feature_importance(model, meta or {})
    stats_importance = pd.DataFrame(stats.get("feature_importance", []))
    if importance is not None:
        importance["Feature label"] = importance["Feature"].map(
            lambda x: WEATHER_LABELS.get(x, x.replace("_", " "))
        )
        fig = px.bar(
            importance.sort_values("Importance", ascending=True),
            x="Importance", y="Feature label", orientation="h",
            text="Importance",
        )
        fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig.update_layout(title="XGBoost feature importance", xaxis_title="Importance (relative)", yaxis_title="")
        plotly_theme(fig, 390)
        st.plotly_chart(fig, use_container_width=True)
        if not stats_importance.empty:
            source_values = dict(zip(stats_importance["Feature"], stats_importance["Importance_Mean"]))
            model_values = dict(zip(importance["Feature"], importance["Importance"]))
            differences = [
                f for f in model_values
                if f in source_values and not np.isclose(float(model_values[f]), float(source_values[f]), atol=0.01)
            ]
            if differences:
                st.warning(
                    "The feature-importance values in dashboard_stats.json do not match the values "
                    "inside the uploaded model artifact for: " + ", ".join(differences) +
                    ". This page displays the importance values stored in the actual model artifact. "
                    "Regenerate dashboard_stats.json from the same training run to make both files consistent."
                )
    else:
        st.info("The uploaded model does not expose feature_importances_ in a format this page can read.")

    st.subheader("Interpretation and validation cautions")
    counts = stats.get("class_counts", {})
    majority_share = stats.get("class_pct", {}).get("No Drought")
    st.write(
        f"The supplied dataset contains {stats.get('total_records', 0):,} records. "
        f"No Drought accounts for {majority_share:.2f}% of records." if majority_share is not None
        else f"The supplied dataset contains {stats.get('total_records', 0):,} records."
    )
    st.write(
        f"Class counts: No Drought {counts.get('No Drought', 'n/a')}, "
        f"Moderate Drought {counts.get('Moderate Drought', 'n/a')}, "
        f"Severe Drought {counts.get('Severe Drought', 'n/a')}."
    )
    st.warning(
        "The reported test scores are perfect (1.0000) for the saved run. Such results should be checked "
        "for target leakage, duplicate or near-duplicate records across the split, and overly direct label "
        "construction. Confirm performance on a time-based or geographically independent dataset before "
        "using predictions for operational decisions."
    )
    st.caption(
        "The dashboard reports the supplied evaluation results transparently; it does not independently "
        "retrain the model or verify the labels against field observations."
    )


# ---------------------------------------------------------------------
# Sidebar navigation and page routing
# ---------------------------------------------------------------------
def main():
    stats = load_stats()
    model, meta, model_error = load_model()

    st.sidebar.markdown("## 🌾 Drought Intelligence")
    st.sidebar.caption("ETHIOPIA • AGRICULTURAL RISK ANALYTICS")
    st.sidebar.divider()
    pages = {
        "01  Overview Dashboard": "overview",
        "02  Drought Prediction": "prediction",
        "03  Agro-ecological Zones": "zones",
        "04  Crop Recommendation": "crops",
        "05  Agricultural Actions": "actions",
        "06  Model Performance": "performance",
    }
    page_label = st.sidebar.radio("NAVIGATION", list(pages), label_visibility="collapsed")
    st.sidebar.divider()
    st.sidebar.markdown("**Model status**")
    if model is not None:
        st.sidebar.success(f"{meta.get('best_model_name', 'Model')} loaded")
        st.sidebar.caption(f"scikit-learn {sklearn.__version__}")
    else:
        st.sidebar.error("Model not loaded")
        st.sidebar.caption(model_error or "Check model files and dependencies.")
    st.sidebar.markdown("---")
    st.sidebar.caption("Zone heatmap figures are synthetic demonstrations. Regional statistics and model metrics come from the uploaded dashboard_stats.json.")

    demo = load_zone_demo()
    selected = pages[page_label]
    if selected == "overview":
        page_overview(stats, model, meta)
    elif selected == "prediction":
        page_prediction(model, meta, model_error)
    elif selected == "zones":
        page_zone_analysis(demo)
    elif selected == "crops":
        page_crops()
    elif selected == "actions":
        page_actions()
    elif selected == "performance":
        page_model_performance(stats, model, meta)


if __name__ == "__main__":
    main()
