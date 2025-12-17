import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle

# Set page configuration
st.set_page_config(page_title="Lung Cancer Prediction", page_icon="🫁")

# 1. Load the saved model and scaler
@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model('lung_cancer_ann_model.h5')
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

try:
    model, scaler = load_assets()
except:
    st.error("Model or Scaler not found! Please run the training script first.")

st.title("🫁 Lung Cancer Risk Prediction")
st.markdown("""
This app uses an **Artificial Neural Network (ANN)** to predict the likelihood of lung cancer based on survey responses.
Please fill in the details below.
""")

# Create two columns for a better layout
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", min_value=1, max_value=100, value=50)
    smoking = st.selectbox("Smoking", ["No", "Yes"])
    yellow_fingers = st.selectbox("Yellow Fingers", ["No", "Yes"])
    anxiety = st.selectbox("Anxiety", ["No", "Yes"])
    peer_pressure = st.selectbox("Peer Pressure", ["No", "Yes"])
    chronic_disease = st.selectbox("Chronic Disease", ["No", "Yes"])

with col2:
    fatigue = st.selectbox("Fatigue", ["No", "Yes"])
    allergy = st.selectbox("Allergy", ["No", "Yes"])
    wheezing = st.selectbox("Wheezing", ["No", "Yes"])
    alcohol = st.selectbox("Alcohol Consuming", ["No", "Yes"])
    coughing = st.selectbox("Coughing", ["No", "Yes"])
    shortness_breath = st.selectbox("Shortness of Breath", ["No", "Yes"])
    swallowing_difficulty = st.selectbox("Swallowing Difficulty", ["No", "Yes"])
    chest_pain = st.selectbox("Chest Pain", ["No", "Yes"])

# Pre-processing helper function
def map_input(value):
    return 2 if value == "Yes" else 1

if st.button("Analyze Risk"):
    # Prepare the input vector exactly like the training data
    # Order: GENDER, AGE, SMOKING, YELLOW_FINGERS, ANXIETY, PEER_PRESSURE, CHRONIC DISEASE, 
    # FATIGUE , ALLERGY , WHEEZING, ALCOHOL CONSUMING, COUGHING, SHORTNESS OF BREATH, 
    # SWALLOWING DIFFICULTY, CHEST PAIN
    
    input_features = [
        1 if gender == "Male" else 0,
        age,
        map_input(smoking),
        map_input(yellow_fingers),
        map_input(anxiety),
        map_input(peer_pressure),
        map_input(chronic_disease),
        map_input(fatigue),
        map_input(allergy),
        map_input(wheezing),
        map_input(alcohol),
        map_input(coughing),
        map_input(shortness_breath),
        map_input(swallowing_difficulty),
        map_input(chest_pain)
    ]
    
    # Scale inputs
    features_reshaped = np.array(input_features).reshape(1, -1)
    features_scaled = scaler.transform(features_reshaped)
    
    # Prediction
    prediction_prob = model.predict(features_scaled)[0][0]
    prediction_label = "YES" if prediction_prob > 0.5 else "NO"
    
    # Display Result
    st.divider()
    if prediction_label == "YES":
        st.error(f"### Prediction: High Risk (YES)")
        st.write(f"The model is {prediction_prob*100:.2f}% confident that there is a risk of lung cancer.")
    else:
        st.success(f"### Prediction: Low Risk (NO)")
        st.write(f"The model is {(1-prediction_prob)*100:.2f}% confident that there is no significant risk.")

st.info("Note: This is a lab project based on survey data and should not be used for actual medical diagnosis.")