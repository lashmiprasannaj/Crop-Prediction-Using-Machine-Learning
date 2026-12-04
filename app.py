
import streamlit as st
import joblib
import pandas as pd

# Load trained model
model = joblib.load("crop_prediction_model.pkl")

st.set_page_config(
    page_title="Crop Prediction System",
    page_icon="🌱",
    layout="centered"
)

st.title("🌱 Crop Prediction System")
st.write("Machine Learning Based Crop Recommendation")

st.markdown("---")

st.subheader("Enter Soil and Weather Details")

N = st.number_input("Nitrogen (N)", min_value=0.0)
P = st.number_input("Phosphorus (P)", min_value=0.0)
K = st.number_input("Potassium (K)", min_value=0.0)

temperature = st.number_input("Temperature (°C)", value=25.0)
humidity = st.number_input("Humidity (%)", value=60.0)
ph = st.number_input("Soil pH", value=6.5)
rainfall = st.number_input("Rainfall (mm)", value=100.0)

if st.button("Predict Crop"):

    input_data = pd.DataFrame(
        [[N, P, K, temperature, humidity, ph, rainfall]],
        columns=['N', 'P', 'K', 'temperature',
                 'humidity', 'ph', 'rainfall']
    )

    prediction = model.predict(input_data)

    st.success("Recommended Crop: " + str(prediction[0]))

st.markdown("---")
st.caption("Crop Prediction Using Machine Learning")
