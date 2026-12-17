
import json
import numpy as np
import tensorflow as tf

MODEL_PATH = "models/member5/final_model.keras"
CONFIG_PATH = "models/member5/best_configuration.json"

with open(CONFIG_PATH, "r") as f:
    config = json.load(f)

model = tf.keras.models.load_model(MODEL_PATH)

RUL_SCALE = float(config["RUL_SCALE"])
all_features = config["feature_cols"]
selected_features = config["features_used"]

feature_indices = [
    all_features.index(feature)
    for feature in selected_features
]

def predict_rul_from_sequence(sequence):
    sequence = np.asarray(sequence)
    
    if sequence.ndim == 2:
        sequence = sequence[np.newaxis, :, :]
    
    if sequence.ndim != 3:
        raise ValueError("Input must be a 2D or 3D sequence.")
    
    sequence = sequence[:, :, feature_indices]
    
    predictions = model.predict(sequence, verbose=0).ravel()
    
    return predictions * RUL_SCALE
