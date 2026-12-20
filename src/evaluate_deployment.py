"""Member 6's standalone evaluation script, kept as a module.

These three functions are Member 6's own evaluation code from the deployment
notebook. They are kept in their own file so that `src/evaluate.py` stays the
shared helper module every other notebook imports, and this one keeps the
behaviour of the original standalone script: the same formulas, the same CSV
output in `experiments/member6/`, and the same printout.

    calculate_nasa_score(y_true, y_pred)      asymmetric score, one number
    calculate_metrics(y_true, y_pred)         MAE, RMSE, R2 and the NASA score
    evaluate_predictions(y_true, y_pred)      metrics + CSV + printout

The metric names match the columns of `experiments/member6/standalone_evaluation.csv`.
"""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(REPO_ROOT, "experiments", "member6")

MODEL_LABEL = "Final GRU - Seed 2026"


def calculate_nasa_score(y_true, y_pred):
    """NASA asymmetric scoring function: late predictions cost more."""
    errors = np.asarray(y_pred).ravel() - np.asarray(y_true).ravel()
    scores = np.where(
        errors < 0,
        np.exp(-errors / 13) - 1,
        np.exp(errors / 10) - 1,
    )
    return float(np.sum(scores))


def calculate_metrics(y_true, y_pred):
    """MAE, RMSE, R2 and the NASA score as a dict."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted lengths do not match.")
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "NASA Score": calculate_nasa_score(y_true, y_pred),
    }


def evaluate_predictions(y_true, y_pred, output_dir=None, model_label=MODEL_LABEL,
                         verbose=True):
    """Metrics for one set of predictions, saved to the Member 6 CSV.

    Writes `<output_dir>/standalone_evaluation.csv` (one row) and returns the
    metrics dict. `output_dir` defaults to `experiments/member6/` in the
    repository, resolved from this file's location, so it works from any
    working directory.
    """
    metrics = calculate_metrics(y_true, y_pred)

    output_dir = output_dir or OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "standalone_evaluation.csv")
    pd.DataFrame([{
        "Model": model_label,
        **metrics,
    }]).to_csv(csv_path, index=False)

    if verbose:
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")
        print(f"Evaluation saved to {csv_path}")
    return metrics
