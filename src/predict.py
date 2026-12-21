"""Load the deployed GRU and predict RUL from one preprocessed sequence.

Paths are resolved from this file's location, so the module works from any
working directory (`streamlit run src/app.py`, a notebook, or `python -m
src.predict`).

Run `python -m src.predict` for a one-sequence smoke test.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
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

# ---------------------------------------------------------------------------
# Saved preprocessing objects
# ---------------------------------------------------------------------------
# models/member5/preprocessing.joblib holds the StandardScaler that was fitted
# on the training engines, the column order it was fitted on, and the window
# size. It is written once (see demo_inputs/make_demo_inputs.py) and only
# loaded here, so raw sensor readings can be prepared without any refitting.
PREPROCESSOR_PATH = os.path.join(REPO_ROOT, "models", "member5", "preprocessing.joblib")

# The columns of the raw C-MAPSS files, in file order.
RAW_COLUMNS = (
    ["id", "cycle", "setting1", "setting2", "setting3"]
    + [f"s{i}" for i in range(1, 22)]
)

preprocessor = joblib.load(PREPROCESSOR_PATH) if os.path.exists(PREPROCESSOR_PATH) else None


def prepare_raw_window(raw, window_size=None):
    """Scale the last `window_size` cycles of one raw engine window.

    `raw` is a DataFrame with the raw C-MAPSS columns (id, cycle, setting1-3,
    s1-s21) or an array with those 24 columns in that order. The scaler and the
    column order come from `preprocessing.joblib`, i.e. from training time;
    nothing is fitted here. Returns a (window_size, 18) float32 array ready for
    `predict_rul_from_sequence`.
    """
    if preprocessor is None:
        raise FileNotFoundError(
            f"{PREPROCESSOR_PATH} is missing, so raw sensor data cannot be scaled. "
            "Upload a prepared .npy/.npz sequence instead."
        )

    fit_columns = list(preprocessor["feature_cols"])
    scaler = preprocessor["scaler"]
    window_size = int(window_size or preprocessor.get("window_size", 30))

    if isinstance(raw, pd.DataFrame):
        frame = raw
    else:
        array = np.asarray(raw, dtype="float64")
        if array.ndim != 2 or array.shape[1] != len(RAW_COLUMNS):
            raise ValueError(
                f"Raw input must have {len(RAW_COLUMNS)} columns "
                "(id, cycle, setting1-3, s1-s21)."
            )
        frame = pd.DataFrame(array, columns=RAW_COLUMNS)

    missing = [c for c in fit_columns if c not in frame.columns]
    if missing:
        raise ValueError("Raw input is missing these columns: " + ", ".join(missing))

    if len(frame) < window_size:
        raise ValueError(
            f"Raw input needs at least {window_size} cycles, it has {len(frame)}."
        )

    # A DataFrame keeps the column names the scaler was fitted with.
    values = frame[fit_columns].astype("float64").tail(window_size)
    return scaler.transform(values).astype("float32")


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
