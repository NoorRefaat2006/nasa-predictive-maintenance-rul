"""Load the deployed GRU and predict RUL from one preprocessed sequence.

Paths are resolved from this file's location, so the module works from any
working directory (`streamlit run src/app.py`, a notebook, or `python -m
src.predict`).

Run `python -m src.predict` for a one-sequence smoke test.
"""

import json
import os

import numpy as np
import tensorflow as tf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(REPO_ROOT, "models", "member5", "final_model.keras")
CONFIG_PATH = os.path.join(REPO_ROOT, "models", "member5", "best_configuration.json")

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
    """Predict RUL in cycles for one sequence (or a batch of them).

    Input is a preprocessed sequence, shape (30, n_features) or
    (n, 30, n_features), in the feature order of `best_configuration.json`.
    """
    sequence = np.asarray(sequence)

    if sequence.ndim == 2:
        sequence = sequence[np.newaxis, :, :]

    if sequence.ndim != 3:
        raise ValueError("Input must be a 2D or 3D sequence.")

    sequence = sequence[:, :, feature_indices]

    predictions = model.predict(sequence, verbose=0).ravel()

    return predictions * RUL_SCALE


if __name__ == "__main__":
    prepared = os.path.join(REPO_ROOT, "artifacts", "prepared_data.npz")
    if os.path.exists(prepared):
        d = np.load(prepared, allow_pickle=True)
        sample, truth = d["X_test_seq"][0], float(d["y_test"][0])
        print(f"Test engine 1 - predicted RUL: {predict_rul_from_sequence(sample)[0]:.2f} "
              f"cycles | actual: {truth:.0f} cycles")
    else:
        rng = np.random.default_rng(0)
        sample = rng.normal(size=(30, len(all_features))).astype("float32")
        print(f"Random sequence - predicted RUL: {predict_rul_from_sequence(sample)[0]:.2f} cycles")
