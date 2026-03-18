import streamlit as st
import requests

def compute_probability(payload):
    r = requests.post(url="http://127.0.0.1:8000/compute_probability", json=payload)
    return r.json()

st.set_page_config(page_title="Athlete Injury Risk Predictor", layout="centered")
st.title("🏃 Athlete Injury Risk Predictor")
st.caption("Frontend: Streamlit | Backend: REST API using FastAPI")
st.subheader("Enter Your Athletic Profile Below")

player_age = st.number_input("Age", min_value=15, max_value=60, step=1)
player_weight = st.number_input("Weight (kg)", min_value=30.0, max_value=150.0, step=0.5)
player_height = st.number_input("Height (cm)", min_value=140.0, max_value=220.0, step=0.5)
training_intensity = st.number_input("Training Intensity (0.0 to 1.0)", min_value=0.0, max_value=1.0, step=0.01)
recovery_time = st.number_input("Recovery Time (days)", min_value=0, max_value=30, step=1)

payload = {
    "player_age": player_age,
    "player_weight": player_weight,
    "player_height": player_height,
    "training_intensity": training_intensity,
    "recovery_time": recovery_time
}

result_placeholder = st.empty()
if st.button("Predict Injury Risk"):
    response = compute_probability(payload)
    result_placeholder.text_area(label="Your Injury Risk Result", value=response["result"], height=100)