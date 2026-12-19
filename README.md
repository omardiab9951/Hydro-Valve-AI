# Hydro Valve AI

**Early valve-condition diagnosis for a hydraulic test rig, using machine learning on sensor data.**

Hydro Valve AI classifies the condition of a hydraulic valve from the sensor readings of a 60-second operating cycle. It also studies how early in a cycle a confident decision can be made.

> **Note:** This is a research and simulation project. It is not a live sensor service and has not been validated for industrial or safety-critical use.

---

## Highlights

- **4 valve classes:** 100, 90, 80, or 73 (valve condition label)
- **Early prediction:** classifiers at 5, 10, 20, 40, and 60 seconds into a cycle
- **Early stopping:** policies that decide when enough evidence has been seen to stop observing
- **Simple models:** feature engineering plus Logistic Regression, easy to inspect and reproduce
- **Local API:** FastAPI service that runs saved models on demo data

## How it works

1. **Features:** For each sensor, use only the first *N* seconds of a cycle and compute statistics (mean, std, min, max, RMS, slope, largest step, and more).
2. **Classifier:** A scaled, class-weighted Logistic Regression predicts the valve label. Regularization is tuned with grouped 5-fold cross-validation on the training set only.
3. **Stopping policy:** Classifier confidence and sensor-change evidence (from PS1, PS2, PS3, FS1) are combined to pick a stop time within a time budget.

```mermaid
flowchart LR
    RAW[Raw sensor data] --> FEAT[Prefix features]
    FEAT --> CLF[Valve classifiers]
    CLF --> POL[Stopping policies]
    CLF --> MODELS[(Saved models)]
    POL --> MODELS
    MODELS --> API[FastAPI service]
    SIM[Demo input CSVs] --> API
    API --> OUT[Predictions and stop times]
```

## Dataset

[UCI Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems): 2,205 cycles of 60 seconds, 17 channels.

| Sensors | Measurement | Rate |
|---|---|---:|
| PS1–PS6, EPS1 | Pressure, motor power | 100 Hz |
| FS1–FS2 | Volume flow | 10 Hz |
| TS1–TS4, VS1 | Temperature, vibration | 1 Hz |
| CE, CP, SE | Virtual cooling/efficiency (**not used**) | 1 Hz |

- **Split:** 1,762 training cycles and 443 held-out test cycles, frozen in `dataset/processed/splits/split_manifest.csv`. Do not recreate it.
- Cycles from the same condition group stay in the same partition and CV fold.
- Only the valve label is predicted. Other component labels are used for analysis and splitting, not as inputs.
- Remaining useful life (RUL) is **not** estimated.

## Saved models

| File in `models/` | Purpose |
|---|---|
| `logreg_classifiers.joblib` | Main classifiers (5, 10, 20, 40, 60 s) |
| `logreg_extra_posttest.joblib` | Exploratory classifiers (9.0 to 10.0 s) |
| `stopping_policies_main.joblib` | Main stopping policies |
| `stopping_policies_extra_posttest.joblib` | Exploratory stopping policies |

The 9.0–10.0 second experiment was added **after** the main test results were seen, so it is exploratory and not an independent confirmation.

## Project structure

```
src/
  config.py                         paths, channels, labels
  data_loading.py                   data checks, frozen split, grouped folds
  features.py                       prefix feature extraction
  policies.py                       stopping-policy fitting and decisions
  api.py                            FastAPI app
  make_model_simulation_datasets.py regenerates demo CSVs
notebooks/                          01 to 06, plus Simulation_Model
dataset/
  raw/                              UCI text files go here
  processed/                        training, testing, splits
  model_simulation/                 4 unlabeled demo CSVs (20 rows each)
models/                             saved .joblib bundles
reports/results/                    result tables
```

## Getting started

```bash
pip install -r requirements.txt
python -m ipykernel install --user --name hydro-valve-ai --display-name "Python (hydro-valve-ai)"
jupyter lab
```

Place the raw UCI files in `dataset/raw/`, then run the notebooks in order:

| # | Notebook | What it does |
|---|---|---|
| 01 | Data Understanding | Checks raw data and the frozen split |
| 02 | EDA | Exploratory analysis |
| 03 | Preprocessing and Feature Engineering | Builds feature tables |
| 04 | Modeling | Trains and saves the main classifiers |
| 05 | Stopping Policies | Fits policies and exploratory classifiers |
| 06 | Evaluation | Evaluates saved models on the test set |

`Simulation_Model.ipynb` shows inference with the saved bundles.

## API

Start the service after the four `.joblib` files exist:

```bash
python -m uvicorn src.api:app --reload
```

Interactive docs: <http://127.0.0.1:8000/docs>

**`GET /health`** returns the service status and the loaded models.

```json
{ "status": "ready", "models_loaded": ["logreg_classifiers", "logreg_extra_posttest", "stopping_policies_main", "stopping_policies_extra_posttest"] }
```

**`POST /predict`** runs a model on the demo CSV in `dataset/model_simulation/<model>/simulation.csv`.

```json
{ "model": "all" }
```

`model` is optional (default `all`). Other values: `logreg_classifiers`, `logreg_extra_posttest`, `stopping_policies_main`, `stopping_policies_extra_posttest`.

- Classifier results: `sample_id`, `predicted_valve`, `confidence` for each horizon.
- Policy results: budget, settings, mean stop time, and per-sample stop time, label, and confidence.
- The demo data has no true labels, so results show inference only, not accuracy.
- Errors: **503** if a simulation file is missing, **422** for invalid input features. All four models must load at startup.

The API does not accept raw sensor readings or uploads. A live stream would need a separate input path and real-time feature extraction.

## Limitations

- Offline experiment on one public test-rig dataset.
- Not validated for factory equipment or safety-critical decisions.
- The 9.0–10.0 s experiment is exploratory only.

## License and attribution

Dataset: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems), licensed CC BY 4.0.
Credit: Nikolai Helwig, Eliseo Pignanelli, Andreas Schütze, and ZeMA gGmbH.
