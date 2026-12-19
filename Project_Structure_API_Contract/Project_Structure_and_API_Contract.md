# Project Structure and API Contract

## System layout

The runnable project is in `Hydro_Valve_AI/System/`.

```text
System/
├── dataset/
│   ├── raw/                         # Original UCI files; keep unchanged
│   ├── processed/
│   │   ├── splits/split_manifest.csv
│   │   ├── training/                # Training features, labels, extra training horizons
│   │   └── testing/                 # Held-out test features and labels
│   └── model_simulation/            # Four 20-row inference input CSVs
├── models/                          # Four saved joblib bundles
├── notebooks/                       # Data, modeling, evaluation, and simulation workflows
├── src/                             # Reusable code, feature logic, and FastAPI app
├── reports/results/                 # Result tables
├── README.md
└── requirements.txt
```

## Data flow

```text
dataset/raw + frozen split
  ├── notebooks 01-02: audit and training-only EDA
  ├── notebook 03: prefix features → processed/training and processed/testing
  ├── notebook 04: Logistic Regression bundles → models/logreg_classifiers.joblib
  ├── notebook 05: extra horizons and stopping-policy bundles
  ├── notebook 06: held-out policy evaluation
  └── model_simulation inputs → Simulation_Model notebook or FastAPI inference
```

The frozen manifest has 1,762 training cycles and 443 test cycles. Cycles sharing a condition group stay in the same partition and saved training CV fold.

## Saved model bundles and their inputs

| Bundle | Purpose | Expected input |
|---|---|---|
| `logreg_classifiers.joblib` | Main valve classifiers at 5, 10, 20, 40, and 60 seconds | Prefix features for each matching horizon |
| `logreg_extra_posttest.joblib` | Exploratory classifiers at 9.0, 9.2, 9.4, 9.6, 9.8, and 10.0 seconds | Prefix features for the matching short horizon |
| `stopping_policies_main.joblib` | Main stopping rules | Main-classifier class probabilities and evidence summaries at each horizon |
| `stopping_policies_extra_posttest.joblib` | Exploratory short-horizon stopping rules | Matching extra-classifier probabilities and evidence summaries |

Main and extra Logistic Regression bundles each contain one classifier per horizon. All classifiers output encoded classes 0-3, mapped to valve labels 100, 90, 80, and 73. The policy bundles choose a stop point and diagnosis from those probabilities.

## FastAPI contract

Run from `System/` after installing `requirements.txt`:

```powershell
python src/api.py
```

Alternatively run `python -m uvicorn src.api:app --reload`. The server binds to `127.0.0.1:8000`.

| Route | Input | Output |
|---|---|---|
| `GET /health` | None | Ready status and loaded bundle names |
| `POST /predict` | JSON `{"model":"all"}` or one bundle name | Per-horizon valve predictions/confidence, or policy stopping decisions |

Valid `model` values: `all`, `logreg_classifiers`, `logreg_extra_posttest`, `stopping_policies_main`, `stopping_policies_extra_posttest`. API docs are served at `http://127.0.0.1:8000/docs`.

The API loads joblib bundles from `models/` at startup and reads the matching `simulation.csv` files from `dataset/model_simulation/` for each prediction request. The simulation rows have no labels, so the API returns predictions but does not calculate accuracy. This implementation reads prepared simulation inputs; it does not yet accept raw live sensor readings.

## Reusable contracts

| Function | Module | Contract |
|---|---|---|
| `load_profile()` | `src.data_loading` | Validated 2,205 × 5 condition-label table |
| `load_sensor(name)` | `src.data_loading` | Validated cycle-by-sample array for one configured sensor |
| `load_split()` | `src.data_loading` | Encoded labels, global train/test indices, train/test labels, grouped CV folds |
| `extract_features_at_times(times, cycle_indices)` | `src.features` | Prefix-only feature frames for selected cycles and horizons |
| `stop_indices(probabilities, times, policy, params, auxiliary)` | `src.policies` | First stop index per cycle; final horizon is forced |
| `metrics(y_true, y_pred)` | `src.utils` | Macro-F1, class recalls, and degraded-called-normal rate |

## Data handling rules

- Keep `dataset/raw/` unchanged.
- Keep cycle order aligned across the raw profile, split manifest, and feature rows.
- Exclude valve labels, condition labels, cycle IDs, and the stability flag from classifier features.
- Train and select settings using training data only. Use the held-out test split for final reporting.
- The 9.0–10.0 second experiment is post-test exploratory, not a confirmatory result.
