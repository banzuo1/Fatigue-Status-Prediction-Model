import streamlit as st
import joblib
import pandas as pd
import numpy as np

st.set_page_config(page_title="Fatigue Status Prediction Model", page_icon="📊", layout="centered")
st.title("📊 Fatigue Status Prediction Model (Random Forest)")
st.markdown("### Enter the following indicators and click 'Predict' to obtain fatigue risk assessment results")

def load_model():
    try:
        model = joblib.load("rf_model.pkl")
        return model
    except FileNotFoundError:
        st.error("❌ Model file 'rf_model.pkl' not found! Please check the file path.")
        return None

model = load_model()

with st.form(key="prediction_form"):
    st.subheader("📈 Physiological Indicator Input")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        SpO2 = st.number_input("SpO₂ (Oxygen Saturation, %)", min_value=80.0, max_value=100.0, value=95.0, step=0.1)
    with col2:
        dSDANN = st.number_input("dSDANN (Diurnal SDANN, ms)", min_value=0.0, value=100.0, step=0.1)
    with col3:
        drMSSD = st.number_input("drMSSD (Diurnal rMSSD, ms)", min_value=0.0, value=50.0, step=0.1)
    with col4:
        dHF = st.number_input("dHF (Diurnal HF, ms²)", min_value=0.0, value=1000.0, step=1.0)
    
    col5, col6, col7, col8 = st.columns(4)
    with col5:
        nSDNNIDX = st.number_input("nSDNNIDX (Nocturnal SDNNIDX, ms)", min_value=0.0, value=80.0, step=0.1)
    with col6:
        nrMSSD = st.number_input("nrMSSD (Nocturnal rMSSD, ms)", min_value=0.0, value=40.0, step=0.1)
    with col7:
        nHF = st.number_input("nHF (Nocturnal HF, ms²)", min_value=0.0, value=800.0, step=1.0)
    with col8:
        Night_ARV_DBP = st.number_input("Night_ARV_DBP (Nocturnal DBP ARV, mmHg)", min_value=0.0, value=5.0, step=0.1)
    
    submit_btn = st.form_submit_button(label="🚀 Predict Fatigue Status", type="primary")

if submit_btn and model is not None:
    feature_order = model.feature_names_in_
    input_data = [nHF, nrMSSD, dHF, drMSSD, SpO2, Night_ARV_DBP, dSDANN, nSDNNIDX]
    input_features = pd.DataFrame([input_data], columns=feature_order)
    
    pred_label = model.predict(input_features)[0]
    pred_prob = model.predict_proba(input_features)[0]
    
    st.markdown("### 📝 Prediction Results")
    col_result, col_prob = st.columns(2)
    with col_result:
        if pred_label == 1:
            st.error(f"Prediction Result: High Fatigue Risk")
        else:
            st.success(f"Prediction Result: Low Fatigue Risk")
    with col_prob:
        st.info(f"Prediction Probability:\n- Low Fatigue: {pred_prob[0]:.4f}\n- High Fatigue: {pred_prob[1]:.4f}")

st.markdown("---")
st.markdown("### ℹ️ Notes")
st.markdown("1. Input values should refer to clinical measurement ranges (the ranges shown are for reference only);")
st.markdown("2. Model predictions are for auxiliary analysis only and do not replace clinical diagnosis;")
st.markdown("3. Feature abbreviations: d=diurnal, n=nocturnal, HRV=Heart Rate Variability, ARV=Absolute Real Variability.")