import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load Model
model = joblib.load("Models/model.pkl")

# ------------------------------
# APP TITLE
# ------------------------------
st.title("🩺 Breast Cancer Prediction")

st.markdown("""
Predict whether a breast tumour is **Benign** or **Malignant** using diagnostic measurements.

Enter the patient's measurements from the sidebar and click **Predict Diagnosis**.
""")

# ------------------------------
# SIDEBAR
# ------------------------------
st.sidebar.title("Patient Information")
st.sidebar.write("Enter the diagnostic measurements.")

# ========= Mean Features =========

radius_mean = st.sidebar.number_input("Radius Mean",6.0,30.0,14.13)
texture_mean = st.sidebar.number_input("Texture Mean",9.0,40.0,19.29)
perimeter_mean = st.sidebar.number_input("Perimeter Mean",40.0,200.0,91.97)
area_mean = st.sidebar.number_input("Area Mean",150.0,2600.0,654.89)
smoothness_mean = st.sidebar.number_input("Smoothness Mean",0.05,0.20,0.096)
compactness_mean = st.sidebar.number_input("Compactness Mean",0.00,0.40,0.104)
concavity_mean = st.sidebar.number_input("Concavity Mean",0.00,0.50,0.089)
concave_points_mean = st.sidebar.number_input("Concave Points Mean",0.00,0.25,0.049)
symmetry_mean = st.sidebar.number_input("Symmetry Mean",0.10,0.35,0.181)
fractal_dimension_mean = st.sidebar.number_input("Fractal Dimension Mean",0.04,0.10,0.063)

# ========= Standard Error =========

radius_se = st.sidebar.number_input("Radius SE",0.10,3.00,0.405)
texture_se = st.sidebar.number_input("Texture SE",0.30,5.00,1.217)
perimeter_se = st.sidebar.number_input("Perimeter SE",0.80,25.00,2.866)
area_se = st.sidebar.number_input("Area SE",5.0,550.0,40.34)
smoothness_se = st.sidebar.number_input("Smoothness SE",0.001,0.040,0.007)
compactness_se = st.sidebar.number_input("Compactness SE",0.001,0.150,0.025)
concavity_se = st.sidebar.number_input("Concavity SE",0.000,0.400,0.032)
concave_points_se = st.sidebar.number_input("Concave Points SE",0.000,0.060,0.012)
symmetry_se = st.sidebar.number_input("Symmetry SE",0.005,0.080,0.021)
fractal_dimension_se = st.sidebar.number_input("Fractal Dimension SE",0.0005,0.030,0.004)

# ========= Worst Features =========

radius_worst = st.sidebar.number_input("Radius Worst",8.0,40.0,16.27)
texture_worst = st.sidebar.number_input("Texture Worst",12.0,50.0,25.68)
perimeter_worst = st.sidebar.number_input("Perimeter Worst",50.0,260.0,107.26)
area_worst = st.sidebar.number_input("Area Worst",200.0,4300.0,880.58)
smoothness_worst = st.sidebar.number_input("Smoothness Worst",0.07,0.25,0.132)
compactness_worst = st.sidebar.number_input("Compactness Worst",0.02,1.20,0.254)
concavity_worst = st.sidebar.number_input("Concavity Worst",0.00,1.30,0.272)
concave_points_worst = st.sidebar.number_input("Concave Points Worst",0.00,0.30,0.115)
symmetry_worst = st.sidebar.number_input("Symmetry Worst",0.15,0.70,0.290)
fractal_dimension_worst = st.sidebar.number_input("Fractal Dimension Worst",0.05,0.25,0.084)

# ------------------------------
# CREATE DATAFRAME
# ------------------------------

sampleData = pd.DataFrame({

    "radius_mean":[radius_mean],
    "texture_mean":[texture_mean],
    "perimeter_mean":[perimeter_mean],
    "area_mean":[area_mean],
    "smoothness_mean":[smoothness_mean],
    "compactness_mean":[compactness_mean],
    "concavity_mean":[concavity_mean],
    "concave points_mean":[concave_points_mean],
    "symmetry_mean":[symmetry_mean],
    "fractal_dimension_mean":[fractal_dimension_mean],

    "radius_se":[radius_se],
    "texture_se":[texture_se],
    "perimeter_se":[perimeter_se],
    "area_se":[area_se],
    "smoothness_se":[smoothness_se],
    "compactness_se":[compactness_se],
    "concavity_se":[concavity_se],
    "concave points_se":[concave_points_se],
    "symmetry_se":[symmetry_se],
    "fractal_dimension_se":[fractal_dimension_se],

    "radius_worst":[radius_worst],
    "texture_worst":[texture_worst],
    "perimeter_worst":[perimeter_worst],
    "area_worst":[area_worst],
    "smoothness_worst":[smoothness_worst],
    "compactness_worst":[compactness_worst],
    "concavity_worst":[concavity_worst],
    "concave points_worst":[concave_points_worst],
    "symmetry_worst":[symmetry_worst],
    "fractal_dimension_worst":[fractal_dimension_worst]

})

# ------------------------------
# PREDICTION
# ------------------------------

if st.button("Predict Diagnosis"):

    prediction = model.predict(sampleData)[0]

    if prediction == "B":
        st.success("🟢 Diagnosis: Benign (Non-Cancerous)")
    else:
        st.error("🔴 Diagnosis: Malignant (Cancerous)")

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(sampleData)
        confidence = np.max(probability) * 100
        st.write(f"Confidence: **{confidence:.2f}%**")

    st.sidebar.success("Prediction completed.")

st.write("Machine Learning Project - Breast Cancer Prediction")