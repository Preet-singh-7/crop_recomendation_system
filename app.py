"""
Crop Recommendation - Streamlit Web App
Run AFTER train_model.py has been executed.
"""

import streamlit as st
import numpy as np
import joblib
import os

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌱",
    layout="centered"
)

# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists("crop_model.pkl"):
        st.error("❌ Model not found! Please run `train_model.py` first.")
        st.stop()
    return joblib.load("crop_model.pkl")

model = load_model()

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🌱 Intelligent Crop Recommendation System")
st.write("Enter your farm's soil and weather data below to get the best crop recommendation.")
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("🪨 Soil Nutrients")
    N = st.number_input("Nitrogen (N)", min_value=0, max_value=200, value=90,
                        help="Ratio of Nitrogen content in soil (kg/ha)")
    P = st.number_input("Phosphorus (P)", min_value=0, max_value=200, value=42,
                        help="Ratio of Phosphorus content in soil (kg/ha)")
    K = st.number_input("Potassium (K)", min_value=0, max_value=200, value=43,
                        help="Ratio of Potassium content in soil (kg/ha)")
    ph = st.slider("Soil pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1,
                   help="pH value of the soil (0–14)")

with col2:
    st.subheader("🌤️ Weather & Climate")
    temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0,
                                  value=21.0, step=0.1)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0,
                               value=82.0, step=0.1)
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=400.0,
                               value=203.0, step=0.1)

st.markdown("---")

# ── Prediction ────────────────────────────────────────────────────────────────
if st.button("🔍 Recommend Crop", use_container_width=True, type="primary"):
    features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    prediction = model.predict(features)[0]
    proba = model.predict_proba(features)[0]
    confidence = round(max(proba) * 100, 2)

    st.success(f"### ✅ Recommended Crop: **{prediction.upper()}**")
    st.info(f"🎯 Model Confidence: **{confidence}%**")

    # Show top 3 crops
    classes = model.classes_
    top3_idx = np.argsort(proba)[::-1][:3]
    st.markdown("**Top 3 Suggestions:**")
    for rank, idx in enumerate(top3_idx, 1):
        st.write(f"{rank}. {classes[idx].capitalize()} — {round(proba[idx]*100, 1)}%")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
