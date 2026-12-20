"""Optional demonstration dashboard.

Run:  streamlit run dashboard.py      (after python -m src.train)
"""

import json

import joblib
import pandas as pd
import streamlit as st

from src.config import FEATURE_COLUMNS, METADATA_PATH, MODEL_PATH

st.set_page_config(page_title="PredictOps")
st.title("PredictOps: failure-risk demo")
st.caption("Synthetic data and illustrative costs. Not operational advice.")

if not MODEL_PATH.exists():
    st.error("No saved model. Run `python -m src.train` first.")
    st.stop()


@st.cache_resource  # load once, not at every interaction
def load_model():
    return joblib.load(MODEL_PATH), json.loads(METADATA_PATH.read_text(encoding="utf-8"))


pipeline, metadata = load_model()
threshold = metadata["decision_threshold"]

left, right = st.columns(2)
values = {
    "product_type": left.selectbox("Product type", ["L", "M", "H"], index=1),
    "air_temperature": left.slider("Air temperature [K]", 295.0, 305.0, 300.5, 0.1),
    "process_temperature": left.slider("Process temperature [K]", 305.0, 314.0, 310.2, 0.1),
    "rotational_speed": right.slider("Rotational speed [rpm]", 1150, 2900, 1450),
    "torque": right.slider("Torque [Nm]", 3.0, 77.0, 48.5, 0.1),
    "tool_wear": right.slider("Tool wear [min]", 0, 255, 185),
}
score = pipeline.predict_proba(pd.DataFrame([values])[FEATURE_COLUMNS])[0, 1]

left, right = st.columns(2)
left.metric("Risk score (uncalibrated)", f"{score:.3f}")
right.metric("Decision threshold", f"{threshold:g}")
if score >= threshold:
    st.warning("Inspection recommended")
else:
    st.success("No inspection needed")
