import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
def calculate_nasa_score(y_true, y_pred):
    errors = np.asarray(y_pred).ravel() - np.asarray(y_true).ravel()
    scores = np.where(
        errors < 0,
        np.exp(-errors / 13) - 1,
        np.exp(errors / 10) - 1

    )

    return float(np.sum(scores))
def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted lengths do not match.")
    return {

        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "NASA Score": calculate_nasa_score(y_true, y_pred)
    }

def evaluate_predictions(y_true, y_pred):
    metrics = calculate_metrics(y_true, y_pred)
    os.makedirs("experiments/member6", exist_ok=True)
    pd.DataFrame([{
        "Model": "Final GRU - Seed 2026",
        **metrics
    }]).to_csv(
        "experiments/member6/standalone_evaluation.csv",
        index=False
    )
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print("Evaluation saved successfully!")
    return metrics
