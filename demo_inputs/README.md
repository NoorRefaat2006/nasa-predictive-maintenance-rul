# Demo inputs

Four engines the dashboard in `src/app.py` can load with one click, plus the
true RUL of each one and where that number comes from.

Nothing here is scaled and nothing here is a label file: each `engine_*.csv` is
30 consecutive raw cycles copied out of `data/PM_test.csv` or
`data/PM_train.csv`, with the same 24 columns as the original files. The app
scales them with the saved `models/member5/preprocessing.joblib` and predicts.

## The four engines

| File | Kind | Predicted RUL | True RUL | Error |
|---|---|---:|---:|---:|
| `engine_train_003.csv` | seen in training (engine 3, window ending 60 cycles before failure) | 58.90 | 60.00 | -1.10 |
| `engine_021.csv` | not seen: test engine 21 | 59.04 | 57.00 | +2.04 |
| `engine_088.csv` | not seen: test engine 88 | 116.70 | 115.00 | +1.70 |
| `engine_009.csv` | failure case: test engine 9 | 165.51 | 111.00 | **+54.51** |

The failure case is a late prediction: the model gives this engine 165 cycles
when only 111 were left, the direction the project treats as the costly one.

`catalog.csv` is what the app reads. For each file it records the label shown
in the app, the kind of engine, the true RUL, the source of that RUL, and a
short note:

| Column | Meaning |
|---|---|
| `file` | the CSV in this folder |
| `label` | what the drop-down shows |
| `type` | `Seen in training`, `Not seen (test)` or `Failure case` |
| `true_rul` | the true RUL of the window, in cycles |
| `source` | where that number comes from: `PM_truth.csv` for a test engine, or the failure cycle of the training engine in `PM_train.csv` |
| `note` | the sentence shown under the chips in the app |

The predictions in the table above are what the deployed GRU (seed 2026) gives
for these windows; the app recomputes them on every run.

## Rebuilding this folder

```bash
python data/download_data.py
python demo_inputs/make_demo_inputs.py
```

The script fits the scaler on the training engines exactly as `src/data.py`
does, writes `models/member5/preprocessing.joblib`, checks that the saved
scaler reproduces `artifacts/prepared_data.npz` when that file exists, and then
rewrites the four CSVs and `catalog.csv`. The four engines are fixed in
`DEMO_ENGINES` inside the script, so the same cases come back every time.
