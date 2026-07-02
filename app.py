import streamlit as st
import pandas as pd
import pickle
import os

st.set_page_config(page_title="Bike Count Prediction")

# Load model
try:
    with open("model_pickle.pkl", "rb") as f:
        model = pickle.load(f)

    with open("poly.pkl", "rb") as f:
        poly = pickle.load(f)

except FileNotFoundError:
    st.error("model_pickle.pkl or poly.pkl not found!")
    st.stop()

st.title("🚲 Bike Sharing Count Prediction")

columns = [
    "instant",
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "casual",
    "registered"
]

instant = st.number_input("Instant", 1)
season = st.selectbox("Season", [1,2,3,4])
yr = st.selectbox("Year", [0,1])
mnth = st.slider("Month",1,12,1)
hr = st.slider("Hour",0,23,12)
holiday = st.selectbox("Holiday",[0,1])
weekday = st.slider("Weekday",0,6,0)
workingday = st.selectbox("Working Day",[0,1])
weathersit = st.selectbox("Weather",[1,2,3,4])
temp = st.number_input("Temperature",0.0,1.0,0.5)
atemp = st.number_input("Feels Like Temp",0.0,1.0,0.5)
hum = st.number_input("Humidity",0.0,1.0,0.5)
windspeed = st.number_input("Wind Speed",0.0,1.0,0.2)
casual = st.number_input("Casual Users",0)
registered = st.number_input("Registered Users",0)

if st.button("Predict"):

    df = pd.DataFrame([[
        instant,
        season,
        yr,
        mnth,
        hr,
        holiday,
        weekday,
        workingday,
        weathersit,
        temp,
        atemp,
        hum,
        windspeed,
        casual,
        registered
    ]], columns=columns)

    x = poly.transform(df)

    prediction = model.predict(x)

    predicted_value = float(prediction.flatten()[0])

    st.success(f"Predicted Bike Count: {predicted_value:.2f}")
