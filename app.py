import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("heart_attack_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Heart Attack Prediction", page_icon="❤️")

st.title("❤️ Heart Attack Prediction System")
st.write("Enter patient details below")

age = st.number_input("Age", 1, 120, 40)
sex = st.selectbox("Sex", [0,1])   # 0=Female, 1=Male
cp = st.selectbox("Chest Pain Type", [0,1,2,3])
trestbps = st.number_input("Resting Blood Pressure", 80,250,120)
chol = st.number_input("Cholesterol",100,600,200)
fbs = st.selectbox("Fasting Blood Sugar >120", [0,1])
restecg = st.selectbox("Resting ECG", [0,1,2])
thalach = st.number_input("Maximum Heart Rate",60,220,150)
exang = st.selectbox("Exercise Induced Angina", [0,1])
oldpeak = st.number_input("Old Peak",0.0,10.0,1.0)
slope = st.selectbox("Slope", [0,1,2])
ca = st.selectbox("Number of Major Vessels", [0,1,2,3,4])
thal = st.selectbox("Thal", [0,1,2,3])

if st.button("Predict"):

    data = np.array([[age, sex, cp, trestbps, chol,
                      fbs, restecg, thalach,
                      exang, oldpeak, slope,
                      ca, thal]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    probability = model.predict_proba(data)[0][1]

    if prediction[0] == 1:
        st.error("⚠ High Risk of Heart Attack")
    else:
        st.success("✅ Low Risk of Heart Attack")

    st.write("Prediction Probability:", round(probability*100,2), "%")