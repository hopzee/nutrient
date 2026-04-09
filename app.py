import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("model.pkl")

st.title("Nutrient Deficiency Predictor")

st.write("Enter environmental data to predict deficiency risk")

# Inputs
rainfall = st.slider("Rainfall (mm)", 0, 500, 100)
temperature = st.slider("Temperature (°C)", 0, 50, 30)
vegetation = st.slider("Vegetation Index (0-1)", 0.0, 1.0, 0.5)
population_density = st.slider("Population Density", 0, 3000, 500)

# Predict
if st.button("Predict"):
    input_data = np.array([[rainfall, temperature, vegetation, population_density]])
    prediction = model.predict(input_data)

    st.success(f"Predicted Risk Level: {prediction[0]}")