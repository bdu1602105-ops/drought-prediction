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
zones = list(options.get("Agro_Ecological_Zone", []))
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
# PAGE 03 — Risk analysis / batch CSV
# ---------------------------------------------------------------------
elif page.startswith("03"):
    hero("03", "Risk Analysis",
         "Explore drought-risk predictions for multiple locations using a CSV upload.",
         "📊")
    st.markdown("**Upload a CSV** containing the six weather/soil columns plus `Region` and `Agro_Ecological_Zone`.")
    template = pd.DataFrame([{
        "Region": regions[0] if regions else "Region A",
        "Agro_Ecological_Zone": zones[0] if zones else "Zone A",
        "Rainfall_mm": 50, "Max_Temp_C": 30, "Min_Temp_C": 18,
        "Humidity_pct": 50, "Evapotranspiration_mm": 5, "Soil_Moisture_pct": 30,
    }])
    st.download_button(
        "Download CSV template", template.to_csv(index=False).encode("utf-8"),
        file_name="drought_prediction_template.csv", mime="text/csv"
    )
    uploaded = st.file_uploader("Choose weather/soil CSV", type=["csv"], key="risk_csv")
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            missing = [c for c in CAT_FEATURES + BASE_NUMERIC if c not in data.columns]
            if missing:
                st.error("Missing required columns: " + ", ".join(missing))
            elif len(data) == 0:
                st.warning("The uploaded CSV has no records.")
            else:
                with st.spinner("Analyzing records..."):
                    preds, probs = predict_frame(data)
                result = data.copy()
                result["Predicted_Drought_Risk"] = preds
                result["Prediction_Confidence"] = probs.max(axis=1).values
                for label in risk_labels:
                    result[f"Probability_{label.replace(' ', '_')}"] = probs[label].values

                st.success(f"Successfully analyzed {len(result):,} records.")
                counts = result["Predicted_Drought_Risk"].value_counts().reindex(risk_labels, fill_value=0)
                a, b = st.columns([1, 1.2])
                with a:
                    fig = px.pie(
                        names=counts.index, values=counts.values, hole=.55,
                        color=counts.index, color_discrete_map=RISK_COLORS,
                        title="Predicted risk distribution"
                    )
                    st.plotly_chart(chart_layout(fig, 350), use_container_width=True)
                with b:
                    if "Region" in result:
                        region_counts = result.groupby(["Region", "Predicted_Drought_Risk"]).size().reset_index(name="Records")
                        fig = px.bar(
                            region_counts, x="Region", y="Records",
                            color="Predicted_Drought_Risk", barmode="stack",
                            color_discrete_map=RISK_COLORS, title="Risk by region"
                        )
                        st.plotly_chart(chart_layout(fig, 350), use_container_width=True)
                st.dataframe(result, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download prediction results",
                    result.to_csv(index=False).encode("utf-8"),
                    file_name="drought_risk_predictions.csv",
                    mime="text/csv",
                    type="primary",
                )
        except Exception as exc:
            st.error(f"Could not analyze this CSV: {type(exc).__name__}: {exc}")
    else:
        st.info("Upload a CSV to generate an interactive risk map-by-region summary and downloadable predictions.")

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
