import streamlit as st
import numpy as np
import pickle
import scipy.stats as s

INJURY_EQUALS_1_PRIOR = 0.5000
NEW_DATA_INPUT_FEATURES_NAME = ["Input_feat_1", "Input_feat_2", "Input_feat_3", "Input_feat_4", "Input_feat_5"]

def determine_normalizing_probability(injury_equals_0_likelihood, injury_equals_1_likelihood):
    return (injury_equals_0_likelihood * (1 - INJURY_EQUALS_1_PRIOR)) + \
        (injury_equals_1_likelihood * INJURY_EQUALS_1_PRIOR)

def determine_injury_posterior_probability(input_features):
    input_features = np.array(input_features)
    input_features = input_features.reshape(1, input_features.shape[0])
    eig_vectors = np.load("eigen_vectors.npy")
    new_input_features = np.matmul(input_features, eig_vectors)

    injury_equals_1_likelihood = 1.0
    injury_equals_0_likelihood = 1.0

    with open("likelihood_distribution_params.pkl", "rb") as file_handle:
        likelihood_distribution_params = pickle.load(file_handle)

    for input_feat, input_feat_value in zip(NEW_DATA_INPUT_FEATURES_NAME, new_input_features[0]):
        mu_0, sigma_0 = likelihood_distribution_params[0][input_feat]
        mu_1, sigma_1 = likelihood_distribution_params[1][input_feat]

        p_input_feature_on_0_injury = s.norm.pdf(input_feat_value, mu_0, sigma_0)
        p_input_feature_on_1_injury = s.norm.pdf(input_feat_value, mu_1, sigma_1)

        injury_equals_0_likelihood = injury_equals_0_likelihood * p_input_feature_on_0_injury
        injury_equals_1_likelihood = injury_equals_1_likelihood * p_input_feature_on_1_injury

    normalizing_probability = determine_normalizing_probability(injury_equals_0_likelihood, injury_equals_1_likelihood)

    injury_equals_0_posterior = injury_equals_0_likelihood * (1 - INJURY_EQUALS_1_PRIOR) / normalizing_probability
    injury_equals_1_posterior = injury_equals_1_likelihood * INJURY_EQUALS_1_PRIOR / normalizing_probability

    return injury_equals_0_posterior, injury_equals_1_posterior


# --- Streamlit UI ---
st.set_page_config(page_title="Athlete Injury Risk Predictor", layout="centered")
st.title("🏃 Athlete Injury Risk Predictor")
st.caption("Built with Gaussian Naive Bayes + PCA | No sklearn used")
st.subheader("Enter Your Athletic Profile Below")

col1, col2 = st.columns(2)

with col1:
    player_age = st.number_input("Age", min_value=15, max_value=100, step=1)

    if player_age > 60:
        st.warning("⚠️ Note: Model was trained on athletes aged 15-60. Predictions above 60 may be less accurate.")
    player_weight = st.number_input("Weight (kg)", min_value=30.0, max_value=150.0, step=0.5)
    training_intensity = st.number_input("Training Intensity (0.0 to 1.0)", min_value=0.0, max_value=1.0, step=0.01)

with col2:
    player_height = st.number_input("Height (cm)", min_value=140.0, max_value=220.0, step=0.5)
    recovery_time = st.number_input("Recovery Time (days)", min_value=0, max_value=30, step=1)

st.divider()

if st.button("🔍 Predict Injury Risk", use_container_width=True):
    input_features = [player_age, player_weight, player_height, training_intensity, recovery_time]
    injury_equals_0_posterior, injury_equals_1_posterior = determine_injury_posterior_probability(input_features)

    st.subheader("Result")

    if injury_equals_1_posterior > injury_equals_0_posterior:
        st.error(f"⚠️ HIGH Risk of Injury — Probability: {injury_equals_1_posterior:.2%}")
    else:
        st.success(f"✅ LOW Risk of Injury — Probability: {injury_equals_1_posterior:.2%}")

    st.divider()
    col3, col4 = st.columns(2)
    with col3:
        st.metric(label="Injury Probability", value=f"{injury_equals_1_posterior:.2%}")
    with col4:
        st.metric(label="Safe Probability", value=f"{injury_equals_0_posterior:.2%}")

st.divider()
st.markdown("<p style='text-align: center; color: grey; font-size: 13px;'>Made by D S R</p>", unsafe_allow_html=True)