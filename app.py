# -*- coding: utf-8 -*-
"""
Drought Risk Prediction App (Streamlit)

Uses the files created by cell 19 of the training notebook:
    outputs/drought_model.pkl        -> trained pipeline (preprocessing + model)
    outputs/model_artifacts.json     -> settings, options, metrics, recommendations

Run locally:  streamlit run app.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------
# Page settings
# ------------------------------------------------------------------
st.set_page_config(page_title="Drought Risk Prediction", page_icon="🌾", layout="wide")

RISK_COLORS = {"No Drought": "#2e7d32", "Moderate Drought": "#f9a825", "Severe Drought": "#c62828"}
RISK_ICONS = {"No Drought": "🟢", "Moderate Drought": "🟡", "Severe Drought": "🔴"}

FEATURE_HELP = {
    "Rainfall_mm": ("Rainfall (mm)", "Total rainfall for the period."),
    "Max_Temp_C": ("Maximum temperature (°C)", "Average daily maximum temperature."),
    "Min_Temp_C": ("Minimum temperature (°C)", "Average daily minimum temperature."),
    "Humidity_pct": ("Relative humidity (%)", "Average relative humidity."),
    "Evapotranspiration_mm": ("Evapotranspiration (mm/day)", "Water lost from soil and plants."),
    "Soil_Moisture_pct": ("Soil moisture (%)", "Volumetric soil moisture."),
}


# ------------------------------------------------------------------
# Load model and artifacts
# ------------------------------------------------------------------
def find_file(name):
    """Looks for the file in outputs/ first, then next to app.py."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in [os.path.join(here, "outputs", name), os.path.join(here, name), os.path.join("outputs", name), name]:
        if os.path.exists(path):
            return path
    return None


@st.cache_resource
def load_model_and_artifacts():
    model_path = find_file("drought_model.pkl")
    artifacts_path = find_file("model_artifacts.json")
    if model_path is None or artifacts_path is None:
        return None, None
    model = joblib.load(model_path)
    with open(artifacts_path, "r", encoding="utf-8") as f:
        artifacts = json.load(f)
    return model, artifacts


model, artifacts = load_model_and_artifacts()

if model is None:
    st.error(
        "Model files not found. Put **drought_model.pkl** and **model_artifacts.json** "
        "in an `outputs/` folder next to `app.py` (or next to `app.py` directly)."
    )
    st.stop()

RISK_ORDER = artifacts["risk_labels"]
ALL_FEATURES = artifacts["all_features"]
NUMERIC_RANGES = artifacts["numeric_ranges"]
SPI_REF = artifacts["spi_reference"]
ZONES_BY_REGION = artifacts["zones_by_region"]
REGIONS = artifacts["categorical_options"]["Region"]
ALL_ZONES = artifacts["categorical_options"]["Agro_Ecological_Zone"]
BASE_INPUTS = ["Rainfall_mm", "Max_Temp_C", "Min_Temp_C", "Humidity_pct",
               "Evapotranspiration_mm", "Soil_Moisture_pct"]


# ------------------------------------------------------------------
# Helper functions (same logic as the notebook)
# ------------------------------------------------------------------
def add_derived_features(frame):
    """Adds Mean_Temp_C, Temperature_Range_C, Rainfall_Anomaly_pct and SPI_3_Month."""
    frame = frame.copy()
    frame["Mean_Temp_C"] = (frame["Max_Temp_C"] + frame["Min_Temp_C"]) / 2
    frame["Temperature_Range_C"] = frame["Max_Temp_C"] - frame["Min_Temp_C"]
    frame["Rainfall_Anomaly_pct"] = (frame["Rainfall_mm"] - SPI_REF["rain_median"]) / SPI_REF["rain_median"] * 100
    if "SPI_3_Month" not in frame.columns:
        frame["SPI_3_Month"] = (frame["Rainfall_mm"] - SPI_REF["rain_mean"]) / SPI_REF["rain_std"]
    return frame


def predict(frame):
    """Returns the input frame with predicted risk and class probabilities."""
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


def number_input_for(col, key_prefix=""):
    label, help_text = FEATURE_HELP[col]
    r = NUMERIC_RANGES[col]
    low, high = float(r["min"]), float(r["max"])
    pad = (high - low) * 0.25 if high > low else 1.0
    return st.number_input(label, min_value=round(low - pad, 2), max_value=round(high + pad, 2),
                           value=round(float(r["median"]), 2), help=f"{help_text} Training range: {low:.1f} – {high:.1f}",
                           key=f"{key_prefix}{col}")


# ------------------------------------------------------------------
# Header and sidebar
# ------------------------------------------------------------------
st.title("🌾 Drought Risk Prediction and Crop Advice")
st.caption("Predicts drought risk (No / Moderate / Severe) from climate and soil conditions "
           "and suggests crops and actions.")

with st.sidebar:
    st.header("Model")
    st.metric("Best model", artifacts["best_model_name"])
    best_row = next((m for m in artifacts["metrics"] if m["Model"] == artifacts["best_model_name"]), None)
    if best_row:
        st.metric("Test macro F1", f"{best_row['Macro F1']:.3f}")
        st.metric("Test accuracy", f"{best_row['Accuracy']:.3f}")
    st.divider()
    st.caption("SPI_3_Month here is a rainfall z-score proxy computed from the training data, "
               "not the official SPI.")

tab_single, tab_batch, tab_perf = st.tabs(["🔍 Single prediction", "📄 Batch prediction (CSV)", "📊 Model performance"])

# ------------------------------------------------------------------
# Tab 1: single prediction
# ------------------------------------------------------------------
with tab_single:
    col_loc, col_climate, col_soil = st.columns(3)

    with col_loc:
        st.subheader("Location")
        region = st.selectbox("Region", REGIONS)
        zone_options = ZONES_BY_REGION.get(region, ALL_ZONES)
        zone = st.selectbox("Agro-ecological zone", zone_options)

    with col_climate:
        st.subheader("Climate")
        values = {}
        for c in ["Rainfall_mm", "Max_Temp_C", "Min_Temp_C"]:
            values[c] = number_input_for(c)

    with col_soil:
        st.subheader("Water and soil")
        for c in ["Humidity_pct", "Evapotranspiration_mm", "Soil_Moisture_pct"]:
            values[c] = number_input_for(c)

    if values["Max_Temp_C"] < values["Min_Temp_C"]:
        st.warning("Maximum temperature is lower than minimum temperature. Please check the values.")

    if st.button("Predict drought risk", type="primary", use_container_width=True):
        record = pd.DataFrame([{"Region": region, "Agro_Ecological_Zone": zone, **values}])
        result = predict(record).iloc[0]
        risk = result["Predicted_Risk"]
        crops, actions = recommend(risk, zone)

        st.divider()
        left, right = st.columns([1, 1])
        with left:
            st.markdown(
                f"<div style='padding:18px;border-radius:10px;background:{RISK_COLORS.get(risk, '#555')};"
                f"color:white;text-align:center;font-size:26px;font-weight:600;'>"
                f"{RISK_ICONS.get(risk, '')} {risk}</div>",
                unsafe_allow_html=True,
            )
            st.write("")
            probs = pd.DataFrame({"Risk": RISK_ORDER,
                                  "Probability": [result[f"Prob_{r}"] for r in RISK_ORDER]}).set_index("Risk")
            st.bar_chart(probs, color="#1565c0")

        with right:
            st.subheader("🌱 Recommended crops")
            st.write(crops)
            st.subheader("🛠️ Recommended actions")
            st.write(actions)
            with st.expander("Derived features used by the model"):
                st.write({
                    "Mean temperature (°C)": round(float(result["Mean_Temp_C"]), 2),
                    "Temperature range (°C)": round(float(result["Temperature_Range_C"]), 2),
                    "Rainfall anomaly (%)": round(float(result["Rainfall_Anomaly_pct"]), 1),
                    "SPI (3-month proxy)": round(float(result["SPI_3_Month"]), 2),
                })

        out_of_range = [FEATURE_HELP[c][0] for c in BASE_INPUTS
                        if not (NUMERIC_RANGES[c]["min"] <= values[c] <= NUMERIC_RANGES[c]["max"])]
        if out_of_range:
            st.info("These values are outside the training data range, so the prediction is less reliable: "
                    + ", ".join(out_of_range))

# ------------------------------------------------------------------
# Tab 2: batch prediction
# ------------------------------------------------------------------
with tab_batch:
    required = ["Region", "Agro_Ecological_Zone"] + BASE_INPUTS
    st.write("Upload a CSV with these columns:")
    st.code(", ".join(required))

    template = pd.DataFrame([{"Region": REGIONS[0],
                              "Agro_Ecological_Zone": ZONES_BY_REGION.get(REGIONS[0], ALL_ZONES)[0],
                              **{c: NUMERIC_RANGES[c]["median"] for c in BASE_INPUTS}}])
    st.download_button("Download CSV template", template.to_csv(index=False).encode("utf-8"),
                       "drought_input_template.csv", "text/csv")

    uploaded = st.file_uploader("CSV file", type=["csv"])
    if uploaded is not None:
        data = pd.read_csv(uploaded)
        missing = [c for c in required if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            data = data.copy()
            for c in ["Region", "Agro_Ecological_Zone"]:
                data[c] = data[c].astype(str).str.strip()
            for c in BASE_INPUTS:
                data[c] = pd.to_numeric(data[c], errors="coerce")
            data = data.drop(columns=["SPI_3_Month"], errors="ignore")   # always recompute consistently
            preds = predict(data[required])
            recs = [recommend(r, z) for r, z in zip(preds["Predicted_Risk"], preds["Agro_Ecological_Zone"])]
            preds["Recommended_Crops"] = [r[0] for r in recs]
            preds["Recommended_Actions"] = [r[1] for r in recs]

            show_cols = required + ["Predicted_Risk"] + [f"Prob_{r}" for r in RISK_ORDER] + \
                        ["Recommended_Crops", "Recommended_Actions"]
            st.success(f"Predicted {len(preds)} rows.")
            st.dataframe(preds[show_cols], use_container_width=True)
            st.bar_chart(preds["Predicted_Risk"].value_counts().reindex(RISK_ORDER, fill_value=0))
            st.download_button("Download predictions", preds[show_cols].to_csv(index=False).encode("utf-8"),
                               "drought_predictions.csv", "text/csv")

# ------------------------------------------------------------------
# Tab 3: model performance
# ------------------------------------------------------------------
with tab_perf:
    st.subheader("Model comparison (test set)")
    metrics = pd.DataFrame(artifacts["metrics"]).set_index("Model")
    st.dataframe(metrics.style.format("{:.4f}").highlight_max(axis=0, color="#c8e6c9"),
                 use_container_width=True)

    st.subheader("Baseline: rainfall-only rule")
    st.write("Shows how much the model adds beyond simple rainfall thresholds.")
    st.dataframe(pd.DataFrame([artifacts["baseline_rainfall_only"]]), use_container_width=True)

    st.subheader("Unseen-location check")
    st.write("Macro F1 when the test locations were never seen in training (grouped cross-validation).")
    loc = pd.DataFrame(artifacts["unseen_location_check"])
    if "Model" in loc.columns:
        loc = loc.set_index("Model")
    st.dataframe(loc.style.format("{:.4f}"), use_container_width=True)

    # Show the graphs saved by the notebook, if they were uploaded too
    images = [("01_class_distribution.png", "Class distribution"),
              ("02_rainfall_by_risk.png", "Rainfall by risk class"),
              ("04_model_comparison.png", "Model comparison"),
              ("05_confusion_matrices.png", "Confusion matrices"),
              ("06_feature_importance.png", "Feature importance"),
              ("03_correlation_heatmap.png", "Correlation heatmap")]
    found = [(find_file(f), cap) for f, cap in images if find_file(f)]
    if found:
        st.subheader("Graphs from training")
        cols = st.columns(2)
        for i, (path, cap) in enumerate(found):
            cols[i % 2].image(path, caption=cap, use_container_width=True)
