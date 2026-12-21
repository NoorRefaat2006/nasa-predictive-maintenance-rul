"""Build the saved preprocessing objects and the demo inputs used by the app.

Run once from the repository root, after ``python data/download_data.py``:

    python demo_inputs/make_demo_inputs.py

It does four things and prints what it did:

1. Rebuilds the training split exactly as ``src/data.py`` does, using
   ``configs/default.json`` (seed 42, 80 training engines / 20 validation
   engines, target capped at 125 cycles).
2. Fits the ``StandardScaler`` on the training engines only and saves it, with
   the column order it was fitted on and the window size, to
   ``models/member5/preprocessing.joblib``. The app and ``src/predict.py`` load
   that file; nothing is refitted at demo time.
3. Checks the saved scaler against ``artifacts/prepared_data.npz`` when that
   file exists: the test windows rebuilt from the raw CSVs with this scaler
   must match the prepared ones exactly.
4. Writes one raw CSV window per demo engine (``demo_inputs/<file>.csv``: 30
   consecutive cycles straight from the raw CSVs, no scaling and no labels)
   and ``demo_inputs/catalog.csv`` with the true RUL of each window and where
   that number comes from.

The demo engines are fixed in ``DEMO_ENGINES`` below, so the same four engines
appear every time. The three kinds are: one engine the model was trained on,
two test engines it never saw, and one clear failure case.
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from src.data import (  # noqa: E402
    add_rul,
    default_data_dir,
    find_constant_features,
    fit_scaler,
    load_config,
    load_raw_data,
    split_by_engine,
)

# The demo engines. Chosen after scoring all 100 test engines and the training
# engines with the deployed GRU (seed 2026); see demo_inputs/README.md for the
# predicted values each of them gives.
DEMO_ENGINES = [
    {
        "file": "engine_train_003.csv",
        "label": "Seen in training \u00b7 engine 3",
        "type": "Seen in training",
        "split": "train",
        "engine_id": 3,
        "cutoff_rul": 60,
        "note": "Engine 3 is one of the 80 training engines; this window ends "
                "60 cycles before it failed.",
    },
    {
        "file": "engine_021.csv",
        "label": "Not seen \u00b7 test engine 21",
        "type": "Not seen (test)",
        "split": "test",
        "engine_id": 21,
        "note": "Test engine 21: held out of training and used only for "
                "evaluation.",
    },
    {
        "file": "engine_088.csv",
        "label": "Not seen \u00b7 test engine 88",
        "type": "Not seen (test)",
        "split": "test",
        "engine_id": 88,
        "note": "Test engine 88: held out of training and used only for "
                "evaluation.",
    },
    {
        "file": "engine_009.csv",
        "label": "Failure case \u00b7 test engine 9",
        "type": "Failure case",
        "split": "test",
        "engine_id": 9,
        "note": "Test engine 9: the case the demo shows as a wrong prediction.",
    },
]

PREPROCESSOR_PATH = os.path.join(REPO_ROOT, "models", "member5", "preprocessing.joblib")
DEMO_DIR = os.path.join(REPO_ROOT, "demo_inputs")
WINDOW = 30


def build_preprocessor():
    """Fit the scaler on the training engines and save it with its column order."""
    cfg = load_config()
    window_size = int(cfg["window_size"])
    cap = cfg.get("rul_cap")

    train_df, _, _ = load_raw_data(default_data_dir())
    train_df = add_rul(train_df, cap=cap)
    train_idx, _ = split_by_engine(train_df, val_size=cfg["val_size"], seed=cfg["seed"])

    feature_cols = [c for c in train_df.columns if c not in ("id", "RUL")]
    dropped = find_constant_features(train_df.iloc[train_idx][feature_cols])
    feature_cols = [c for c in feature_cols if c not in dropped]

    scaler = fit_scaler(train_df.iloc[train_idx][feature_cols])

    bundle = {
        "scaler": scaler,
        "feature_cols": feature_cols,
        "dropped_constant_features": dropped,
        "window_size": window_size,
        "rul_cap": cap,
        "seed": cfg["seed"],
        "val_size": cfg["val_size"],
        "n_train_engines": int(train_df.iloc[train_idx]["id"].nunique()),
        "fitted_on": "StandardScaler fitted on the training engines of src/data.py",
    }
    os.makedirs(os.path.dirname(PREPROCESSOR_PATH), exist_ok=True)
    joblib.dump(bundle, PREPROCESSOR_PATH)
    print(f"Saved {os.path.relpath(PREPROCESSOR_PATH, REPO_ROOT)}")
    print(f"  {len(feature_cols)} features, window {window_size}, "
          f"{bundle['n_train_engines']} training engines")
    print(f"  dropped as constant: {', '.join(dropped)}")
    return bundle


def check_against_prepared(bundle):
    """The rebuilt test windows must equal the ones the notebooks already use."""
    prepared = os.path.join(REPO_ROOT, "artifacts", "prepared_data.npz")
    if not os.path.exists(prepared):
        print("artifacts/prepared_data.npz not found - check skipped.")
        return

    data = np.load(prepared, allow_pickle=True)
    X_test_seq = data["X_test_seq"]
    y_test = data["y_test"]
    test_df = pd.read_csv(os.path.join(default_data_dir(), "PM_test.csv"))

    scaler = bundle["scaler"]
    feature_cols = bundle["feature_cols"]
    rebuilt = []
    for _, engine in test_df.groupby("id"):
        engine = engine.sort_values("cycle")
        values = engine[feature_cols].astype("float64").tail(bundle["window_size"])
        rebuilt.append(scaler.transform(values))
    rebuilt = np.asarray(rebuilt)

    same = bool(np.allclose(rebuilt, X_test_seq, atol=1e-5))
    print(f"Saved scaler reproduces artifacts/prepared_data.npz test windows: {same}")
    if not same:
        raise SystemExit("The saved scaler does not match the prepared data.")
    print(f"  {len(y_test)} test engines, max |difference| "
          f"{np.abs(rebuilt - X_test_seq).max():.2e}")


def write_demo_inputs():
    """One raw window CSV per demo engine, plus a catalogue with the true RULs."""
    data_dir = default_data_dir()
    train_df = pd.read_csv(os.path.join(data_dir, "PM_train.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "PM_test.csv"))
    truth_df = pd.read_csv(os.path.join(data_dir, "PM_truth.csv"))
    test_truth = dict(zip(truth_df["id"].astype(int), truth_df["cycle"].astype(float)))

    os.makedirs(DEMO_DIR, exist_ok=True)
    rows = []

    for spec in DEMO_ENGINES:
        engine_id = spec["engine_id"]

        if spec["split"] == "train":
            engine = train_df[train_df["id"] == engine_id].sort_values("cycle")
            if engine.empty:
                raise SystemExit(f"Engine {engine_id} is not in data/PM_train.csv.")
            last_cycle = int(engine["cycle"].max())
            cutoff_cycle = last_cycle - int(spec["cutoff_rul"])
            window = engine[engine["cycle"] <= cutoff_cycle].tail(WINDOW)
            true_rul = float(last_cycle - cutoff_cycle)
            source = (f"PM_train.csv: engine {engine_id} runs to failure at cycle "
                      f"{last_cycle}; this window ends at cycle {cutoff_cycle}, "
                      f"so {true_rul:.0f} cycles were left")
        else:
            engine = test_df[test_df["id"] == engine_id].sort_values("cycle")
            if engine.empty:
                raise SystemExit(f"Engine {engine_id} is not in data/PM_test.csv.")
            window = engine.tail(WINDOW)
            true_rul = float(test_truth[engine_id])
            source = (f"PM_truth.csv (RUL_FD001.txt), test engine {engine_id}")

        if len(window) != WINDOW:
            raise SystemExit(f"Engine {engine_id} has fewer than {WINDOW} cycles.")

        path = os.path.join(DEMO_DIR, spec["file"])
        window.to_csv(path, index=False)
        rows.append(
            {
                "file": spec["file"],
                "label": spec["label"],
                "type": spec["type"],
                "true_rul": true_rul,
                "source": source,
                "note": spec["note"],
            }
        )
        print(f"Wrote {spec['file']} ({len(window)} cycles, true RUL {true_rul:.0f})")

    catalog_path = os.path.join(DEMO_DIR, "catalog.csv")
    pd.DataFrame(rows).to_csv(catalog_path, index=False)
    print(f"Wrote {os.path.relpath(catalog_path, REPO_ROOT)}")


def main():
    bundle = build_preprocessor()
    check_against_prepared(bundle)
    write_demo_inputs()
    print("Done.")


if __name__ == "__main__":
    main()
