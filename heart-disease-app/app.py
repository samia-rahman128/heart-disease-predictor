"""Heart Disease Risk Predictor (educational prototype) - Streamlit app.

Run locally:   streamlit run app.py
"""
import pandas as pd
import streamlit as st
from cardio_utils import THRESHOLD, build_row, explain, load_bundle, predict_risk, risk_label, validate

st.set_page_config(page_title="Heart Disease Risk Predictor", page_icon="\u2764\ufe0f", layout="centered")


@st.cache_resource
def get_bundle():
    return load_bundle("model.joblib")


st.title("Heart Disease Risk Predictor")
st.caption("CSE431 Machine Learning \u00b7 Group 03 \u00b7 Educational prototype, not a medical device. "
           "It must not be used to diagnose, screen or guide treatment.")

try:
    bundle = get_bundle()
except Exception as err:
    st.error(f"Could not load the model: {err}")
    st.stop()

st.markdown(f"Model: **{bundle.get('model_name', 'unknown')}**. Enter the patient's details and press **Predict**.")

with st.form("patient_form"):
    c1, c2 = st.columns(2)
    age = c1.number_input("Age (years)", min_value=18, max_value=100, value=50)
    gender = c2.selectbox("Gender", ["Female", "Male"])
    height = c1.number_input("Height (cm)", min_value=100, max_value=230, value=165)
    weight = c2.number_input("Weight (kg)", min_value=20.0, max_value=250.0, value=70.0)
    ap_hi = c1.number_input("Systolic blood pressure (mmHg)", min_value=50, max_value=300, value=120)
    ap_lo = c2.number_input("Diastolic blood pressure (mmHg)", min_value=30, max_value=250, value=80)
    levels = {1: "Normal", 2: "Above normal", 3: "Well above normal"}
    cholesterol = c1.selectbox("Cholesterol", [1, 2, 3], format_func=lambda x: levels[x])
    gluc = c2.selectbox("Glucose", [1, 2, 3], format_func=lambda x: levels[x])
    s1, s2, s3 = st.columns(3)
    smoke = s1.checkbox("Smoker")
    alco = s2.checkbox("Alcohol intake")
    active = s3.checkbox("Physically active", value=True)
    submitted = st.form_submit_button("Predict")

if submitted:
    raw = {"age": age, "gender": int(gender == "Male"), "height": height, "weight": weight, "ap_hi": ap_hi,
           "ap_lo": ap_lo, "cholesterol": cholesterol, "gluc": gluc, "smoke": int(smoke), "alco": int(alco),
           "active": int(active)}
    problems = validate(raw)
    if problems:
        for message in problems:
            st.error(message)
    else:
        p = predict_risk(bundle, raw)
        label = risk_label(p)
        st.subheader("Result")
        st.metric("Model-estimated probability of cardiovascular disease", f"{p * 100:.1f}%")
        st.progress(min(max(p, 0.0), 1.0))
        (st.warning if p >= THRESHOLD else st.success)(
            f"{label} (decision threshold {THRESHOLD:.2f}). This is a statistical estimate from a public dataset, not a diagnosis.")
        derived = build_row(raw)
        st.write(f"Derived features: BMI = {derived['bmi']:.1f}, pulse pressure = {derived['pulse_pressure']} mmHg")

        with st.expander("Why this estimate? (SHAP explanation)"):
            top = explain(bundle, raw)
            if top is None:
                st.info("SHAP explanation is not available for this model or environment.")
            else:
                st.caption("Positive values push the risk up, negative values push it down.")
                st.bar_chart(top.set_index("feature")["shap"])
                st.dataframe(top.round(3))

st.divider()
st.caption("Data: Kaggle Cardiovascular Disease dataset (70,000 records). Model trained and explained in the project notebooks.")
