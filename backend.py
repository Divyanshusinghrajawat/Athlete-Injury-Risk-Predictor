import numpy as np
import pickle
from config import NEW_DATA_INPUT_FEATURES_NAME, INJURY_EQUALS_1_PRIOR
import scipy.stats as s
from fastapi import FastAPI, Query
from typing import Annotated
from pydantic import BaseModel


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

    if injury_equals_1_posterior > injury_equals_0_posterior:
        return {"result": "Based on your inputs, you are likely at HIGH risk of injury. Probability: {:.2%}".format(injury_equals_1_posterior)}
    else:
        return {"result": "Based on your inputs, you are at LOW risk of injury. Probability of injury: {:.2%}".format(injury_equals_1_posterior)}


class InputFeatureVector(BaseModel):
    player_age: Annotated[int, Query(ge=15, le=60)]
    player_weight: Annotated[float, Query(ge=30.0, le=150.0)]
    player_height: Annotated[float, Query(ge=140.0, le=220.0)]
    training_intensity: Annotated[float, Query(ge=0.0, le=1.0)]
    recovery_time: Annotated[int, Query(ge=0, le=30)]


app = FastAPI()

@app.get("/")
def home_page():
    return "This API predicts the probability of an athlete getting injured based on age, weight, height, training intensity and recovery time."

@app.post("/compute_probability")
def compute_probability(input_features: InputFeatureVector):
    input_features_values_list = []
    for input_feature_name in InputFeatureVector.model_fields.items():
        input_features_values_list.append(getattr(input_features, input_feature_name[0]))

    response = determine_injury_posterior_probability(input_features_values_list)
    return response