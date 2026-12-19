<<<<<<< HEAD
﻿# HydroSense AI

## Hydraulic system condition monitoring and valve diagnosis

HydroSense AI is a research and simulation project for classifying valve condition in a hydraulic test rig. It turns cycle-based sensor time series into prefix features, trains Logistic Regression models at selected checkpoints, and evaluates policies that choose when enough evidence is available to stop observing a cycle.

The current API runs saved model bundles against fixed simulation CSV files. It is not a live sensor-streaming service, and the project has not been validated for industrial deployment or safety-critical decisions.

## Problem and solution

Hydraulic equipment can develop faults in several components while their sensor signals interact. The project studies whether the valve's operating condition can be classified from measurements collected during a 60-second operating cycle, including at earlier checkpoints.

The solution has two parts:

1. **Valve classification:** Logistic Regression pipelines predict one of four valve labels (100, 90, 80, or 73) from engineered sensor features. The main experiment evaluates prefixes at 5, 10, 20, 40, and 60 seconds.
2. **Early-stopping research:** Saved policies combine classifier probabilities with sensor-change evidence to select a checkpoint under a time budget. An additional 9.0–10.0 second experiment is exploratory; it was added after the main test results were seen and is not a fresh confirmatory evaluation.

The project does not estimate remaining useful life (RUL). The other component labels in the dataset are used for analysis and group-aware splitting, not as model input features.

## Dataset

The project uses the [UCI Condition Monitoring of Hydraulic Systems dataset](https://archive.ics.uci.edu/dataset/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems), collected on a hydraulic test rig. It contains 2,205 cycles, each 60 seconds long, with multirate measurements from 17 channels:

| Channels | Measurement | Sampling rate |
|---|---|---:|
| PS1–PS6 | Pressure | 100 Hz |
| EPS1 | Motor power | 100 Hz |
| FS1–FS2 | Volume flow | 10 Hz |
| TS1–TS4 | Temperature | 1 Hz |
| VS1 | Vibration | 1 Hz |
| CE, CP, SE | Virtual cooling and efficiency signals | 1 Hz |

The cycle-level `profile.txt` provides five labels: cooler condition, valve condition, internal pump leakage, accumulator pressure, and a stability flag. Feature engineering uses the 14 physical channels; CE, CP, and SE are excluded from model features.

The frozen `dataset/processed/splits/split_manifest.csv` keeps cycles in original order and records the train/test partition and grouped cross-validation fold. The current split has 1,762 training cycles and 443 held-out test cycles. The same condition group is kept within one partition and one cross-validation fold. Do not recreate the split when training or evaluating.

Raw sensor files belong in `dataset/raw/`. Processed features are separated by partition:

- `dataset/processed/training/`: training feature tables, including the exploratory short-horizon tables.
- `dataset/processed/testing/`: held-out test feature tables. Notebook 06 generates the exploratory 9.0–10.0 second test tables when final evaluation runs.
- `dataset/processed/splits/`: the frozen split manifest.
- `dataset/model_simulation/`: four unlabeled, 20-row CSV inputs for inference demonstrations; these are not training or evaluation data.

The dataset is available under CC BY 4.0. Attribute Nikolai Helwig, Eliseo Pignanelli, Andreas Schütze, and ZeMA gGmbH when redistributing it.

## Feature engineering and model design

Feature extraction uses only the first requested number of seconds from each cycle. For each physical sensor, the pipeline computes mean, standard deviation, minimum, maximum, and RMS. For higher-rate channels it also computes a linear slope, largest absolute step, and the time of that step. PS1, PS2, PS3, and FS1 additionally receive means over complete five-second windows. Labels and row identifiers are kept out of the feature tables.

The main Logistic Regression pipelines use a `StandardScaler` followed by class-weighted `LogisticRegression`. The regularization value is selected with grouped five-fold cross-validation inside the training partition. The held-out test set is reserved for final reporting.

The four saved bundles are:

| Bundle | Purpose |
|---|---|
| `logreg_classifiers.joblib` | Main valve classifiers at 5, 10, 20, 40, and 60 seconds. |
| `logreg_extra_posttest.joblib` | Exploratory valve classifiers at 9.0, 9.2, 9.4, 9.6, 9.8, and 10.0 seconds. |
| `stopping_policies_main.joblib` | Main-experiment stopping policies and their training-fitted supporting models. |
| `stopping_policies_extra_posttest.joblib` | Exploratory short-horizon stopping policies and supporting models. |

The stopping-policy bundle uses classifier confidence and probability changes, plus change-count and time-since-change evidence from PS1, PS2, PS3, and FS1. Policy settings are selected from training out-of-fold results. Notebook 06 evaluates those saved settings on the held-out test cycles.

## System architecture

```mermaid
flowchart LR
    RAW[Raw sensor files and profile labels] --> CHECK[Notebooks 01-02\nData checks and training-only EDA]
    RAW --> FEAT[Notebook 03\nPrefix feature extraction]
    MAN[Saved split manifest] --> FEAT
    FEAT --> TRAIN[Notebook 04\nGrouped CV and valve classifiers]
    TRAIN --> POL[Notebook 05\nStopping-policy fitting]
    POL --> EVAL[Notebook 06\nHeld-out evaluation]
    TRAIN --> ART[models/\nFour saved bundles]
    POL --> ART
    ART --> API[FastAPI service]
    SIM[dataset/model_simulation/\nFour fixed input CSVs] --> API
    API --> OUT[Predictions and stopping decisions]
```

### Main components

- `src/config.py`: project paths, channel metadata, target labels, and split settings.
- `src/data_loading.py`: raw-file validation, frozen split loading, and grouped folds.
- `src/features.py`: physical-sensor prefix feature extraction, including fractional-second checkpoints.
- `src/policies.py`: cross-fitted evidence features, policy fitting, and stop-time decisions.
- `src/api.py`: local FastAPI app that loads saved model bundles and reads simulation inputs.
- `src/make_model_simulation_datasets.py`: regenerates the four inference demonstration CSVs from the saved model bundles and held-out features.
- `notebooks/01_Data_Understanding.ipynb` through `06_Evaluation.ipynb`: data checks, exploratory analysis, feature generation, training, policy fitting, and evaluation.
- `notebooks/Simulation_Model.ipynb`: notebook-based inference demonstrations for the same four bundles.

## Run the notebooks

Use the project's Anaconda Python environment. From the project root in PowerShell:

```powershell
C:\Users\o3995\anaconda3\python.exe -m pip install -r requirements.txt
C:\Users\o3995\anaconda3\python.exe -m ipykernel install --user --name hydrosense --display-name "Python (hydrosense)"
C:\Users\o3995\anaconda3\python.exe -m jupyter lab
```

In VS Code, select **Python (hydrosense)**. Place the raw UCI text files in `dataset/raw/`, or in one extracted child folder; `src.config` searches for `profile.txt`.

Run the notebooks in order:

1. **01 Data Understanding** — checks the raw data and frozen split.
2. **02 EDA** — performs the documented exploratory analysis.
3. **03 Preprocessing and Feature Engineering** — creates the main training and testing feature tables.
4. **04 Modeling** — trains and saves the main valve classifiers.
5. **05 Stopping Policies** — fits and saves the policy bundles and exploratory short-horizon classifiers.
6. **06 Evaluation** — creates the exploratory short-horizon testing feature tables and evaluates the saved bundles.

The model and policy artifact files are written to `models/`; result tables are written to `reports/results/`. The simulation notebook requires the saved bundles and matching CSV inputs.

## FastAPI contract

Start the API from the project root after the four `.joblib` bundles exist:

```powershell
python -m uvicorn src.api:app --reload
```

The interactive OpenAPI page is at `http://127.0.0.1:8000/docs`.

### `GET /health`

Reports that the service is ready and lists the four model bundles loaded at startup.

```json
{
  "status": "ready",
  "models_loaded": ["logreg_classifiers", "logreg_extra_posttest", "stopping_policies_main", "stopping_policies_extra_posttest"]
}
```

### `POST /predict`

Request body:

```json
{"model": "all"}
```

`model` is optional and defaults to `all`. Supported values are `all`, `logreg_classifiers`, `logreg_extra_posttest`, `stopping_policies_main`, and `stopping_policies_extra_posttest`.

The endpoint does not accept raw sensor readings or a CSV upload. It loads `simulation.csv` from the matching `dataset/model_simulation/<bundle>/` folder. Each CSV must contain unique, non-null `sample_id` values and the feature columns expected by that bundle. Classifier inputs use horizon-prefixed feature columns such as `5s__PS1_mean`. Policy inputs use class-probability columns such as `p_5s_valve_100` and evidence columns such as `PS1_big_change_count_5s`.

A classifier result contains predictions for each model horizon, with `sample_id`, `predicted_valve`, and `confidence`. A stopping-policy result contains policy choices with budget, settings, mean stop time, and per-sample stop time, predicted valve label, and confidence. The response is JSON under a top-level `models` object. The CSVs contain no true labels, so these results demonstrate inference and do not report accuracy.

Missing simulation files return HTTP 503. Invalid or incomplete input features return HTTP 422. All four artifacts are loaded when the service starts; a missing or unreadable artifact prevents startup.

This is a local simulation contract. Connecting a live sensor stream would require a separate input interface and a real-time feature extraction path.

## Scope and attribution

This project is an offline experiment on the UCI hydraulic test-rig dataset. It is not validated for factory equipment or safety-critical use, and its exploratory post-test experiment must not be presented as independent confirmation.

Dataset source: [UCI Machine Learning Repository — Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems). License: CC BY 4.0. Attribution: Nikolai Helwig, Eliseo Pignanelli, Andreas Schütze, and ZeMA gGmbH.
=======
﻿# Hydro Valve AI

## Hydraulic system condition monitoring and valve diagnosis

HydroSense AI is a research and simulation project for classifying valve condition in a hydraulic test rig. It turns cycle-based sensor time series into prefix features, trains Logistic Regression models at selected checkpoints, and evaluates policies that choose when enough evidence is available to stop observing a cycle.

The current API runs saved model bundles against fixed simulation CSV files. It is not a live sensor-streaming service, and the project has not been validated for industrial deployment or safety-critical decisions.

## Problem and solution

Hydraulic equipment can develop faults in several components while their sensor signals interact. The project studies whether the valve's operating condition can be classified from measurements collected during a 60-second operating cycle, including at earlier checkpoints.

The solution has two parts:

1. **Valve classification:** Logistic Regression pipelines predict one of four valve labels (100, 90, 80, or 73) from engineered sensor features. The main experiment evaluates prefixes at 5, 10, 20, 40, and 60 seconds.
2. **Early-stopping research:** Saved policies combine classifier probabilities with sensor-change evidence to select a checkpoint under a time budget. An additional 9.0–10.0 second experiment is exploratory; it was added after the main test results were seen and is not a fresh confirmatory evaluation.

The project does not estimate remaining useful life (RUL). The other component labels in the dataset are used for analysis and group-aware splitting, not as model input features.

## Dataset

The project uses the [UCI Condition Monitoring of Hydraulic Systems dataset](https://archive.ics.uci.edu/dataset/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems), collected on a hydraulic test rig. It contains 2,205 cycles, each 60 seconds long, with multirate measurements from 17 channels:

| Channels | Measurement | Sampling rate |
|---|---|---:|
| PS1–PS6 | Pressure | 100 Hz |
| EPS1 | Motor power | 100 Hz |
| FS1–FS2 | Volume flow | 10 Hz |
| TS1–TS4 | Temperature | 1 Hz |
| VS1 | Vibration | 1 Hz |
| CE, CP, SE | Virtual cooling and efficiency signals | 1 Hz |

The cycle-level `profile.txt` provides five labels: cooler condition, valve condition, internal pump leakage, accumulator pressure, and a stability flag. Feature engineering uses the 14 physical channels; CE, CP, and SE are excluded from model features.

The frozen `dataset/processed/splits/split_manifest.csv` keeps cycles in original order and records the train/test partition and grouped cross-validation fold. The current split has 1,762 training cycles and 443 held-out test cycles. The same condition group is kept within one partition and one cross-validation fold. Do not recreate the split when training or evaluating.

Raw sensor files belong in `dataset/raw/`. Processed features are separated by partition:

- `dataset/processed/training/`: training feature tables, including the exploratory short-horizon tables.
- `dataset/processed/testing/`: held-out test feature tables. Notebook 06 generates the exploratory 9.0–10.0 second test tables when final evaluation runs.
- `dataset/processed/splits/`: the frozen split manifest.
- `dataset/model_simulation/`: four unlabeled, 20-row CSV inputs for inference demonstrations; these are not training or evaluation data.

The dataset is available under CC BY 4.0. Attribute Nikolai Helwig, Eliseo Pignanelli, Andreas Schütze, and ZeMA gGmbH when redistributing it.

## Feature engineering and model design

Feature extraction uses only the first requested number of seconds from each cycle. For each physical sensor, the pipeline computes mean, standard deviation, minimum, maximum, and RMS. For higher-rate channels it also computes a linear slope, largest absolute step, and the time of that step. PS1, PS2, PS3, and FS1 additionally receive means over complete five-second windows. Labels and row identifiers are kept out of the feature tables.

The main Logistic Regression pipelines use a `StandardScaler` followed by class-weighted `LogisticRegression`. The regularization value is selected with grouped five-fold cross-validation inside the training partition. The held-out test set is reserved for final reporting.

The four saved bundles are:

| Bundle | Purpose |
|---|---|
| `logreg_classifiers.joblib` | Main valve classifiers at 5, 10, 20, 40, and 60 seconds. |
| `logreg_extra_posttest.joblib` | Exploratory valve classifiers at 9.0, 9.2, 9.4, 9.6, 9.8, and 10.0 seconds. |
| `stopping_policies_main.joblib` | Main-experiment stopping policies and their training-fitted supporting models. |
| `stopping_policies_extra_posttest.joblib` | Exploratory short-horizon stopping policies and supporting models. |

The stopping-policy bundle uses classifier confidence and probability changes, plus change-count and time-since-change evidence from PS1, PS2, PS3, and FS1. Policy settings are selected from training out-of-fold results. Notebook 06 evaluates those saved settings on the held-out test cycles.

## System architecture

```mermaid
flowchart LR
    RAW[Raw sensor files and profile labels] --> CHECK[Notebooks 01-02\nData checks and training-only EDA]
    RAW --> FEAT[Notebook 03\nPrefix feature extraction]
    MAN[Saved split manifest] --> FEAT
    FEAT --> TRAIN[Notebook 04\nGrouped CV and valve classifiers]
    TRAIN --> POL[Notebook 05\nStopping-policy fitting]
    POL --> EVAL[Notebook 06\nHeld-out evaluation]
    TRAIN --> ART[models/\nFour saved bundles]
    POL --> ART
    ART --> API[FastAPI service]
    SIM[dataset/model_simulation/\nFour fixed input CSVs] --> API
    API --> OUT[Predictions and stopping decisions]
```

### Main components

- `src/config.py`: project paths, channel metadata, target labels, and split settings.
- `src/data_loading.py`: raw-file validation, frozen split loading, and grouped folds.
- `src/features.py`: physical-sensor prefix feature extraction, including fractional-second checkpoints.
- `src/policies.py`: cross-fitted evidence features, policy fitting, and stop-time decisions.
- `src/api.py`: local FastAPI app that loads saved model bundles and reads simulation inputs.
- `src/make_model_simulation_datasets.py`: regenerates the four inference demonstration CSVs from the saved model bundles and held-out features.
- `notebooks/01_Data_Understanding.ipynb` through `06_Evaluation.ipynb`: data checks, exploratory analysis, feature generation, training, policy fitting, and evaluation.
- `notebooks/Simulation_Model.ipynb`: notebook-based inference demonstrations for the same four bundles.

## Run the notebooks

Use the project's Anaconda Python environment. From the project root in PowerShell:

```powershell
C:\Users\o3995\anaconda3\python.exe -m pip install -r requirements.txt
C:\Users\o3995\anaconda3\python.exe -m ipykernel install --user --name hydrosense --display-name "Python (hydrosense)"
C:\Users\o3995\anaconda3\python.exe -m jupyter lab
```

In VS Code, select **Python (hydrosense)**. Place the raw UCI text files in `dataset/raw/`, or in one extracted child folder; `src.config` searches for `profile.txt`.

Run the notebooks in order:

1. **01 Data Understanding** — checks the raw data and frozen split.
2. **02 EDA** — performs the documented exploratory analysis.
3. **03 Preprocessing and Feature Engineering** — creates the main training and testing feature tables.
4. **04 Modeling** — trains and saves the main valve classifiers.
5. **05 Stopping Policies** — fits and saves the policy bundles and exploratory short-horizon classifiers.
6. **06 Evaluation** — creates the exploratory short-horizon testing feature tables and evaluates the saved bundles.

The model and policy artifact files are written to `models/`; result tables are written to `reports/results/`. The simulation notebook requires the saved bundles and matching CSV inputs.

## FastAPI contract

Start the API from the project root after the four `.joblib` bundles exist:

```powershell
python -m uvicorn src.api:app --reload
```

The interactive OpenAPI page is at `http://127.0.0.1:8000/docs`.

### `GET /health`

Reports that the service is ready and lists the four model bundles loaded at startup.

```json
{
  "status": "ready",
  "models_loaded": ["logreg_classifiers", "logreg_extra_posttest", "stopping_policies_main", "stopping_policies_extra_posttest"]
}
```

### `POST /predict`

Request body:

```json
{"model": "all"}
```

`model` is optional and defaults to `all`. Supported values are `all`, `logreg_classifiers`, `logreg_extra_posttest`, `stopping_policies_main`, and `stopping_policies_extra_posttest`.

The endpoint does not accept raw sensor readings or a CSV upload. It loads `simulation.csv` from the matching `dataset/model_simulation/<bundle>/` folder. Each CSV must contain unique, non-null `sample_id` values and the feature columns expected by that bundle. Classifier inputs use horizon-prefixed feature columns such as `5s__PS1_mean`. Policy inputs use class-probability columns such as `p_5s_valve_100` and evidence columns such as `PS1_big_change_count_5s`.

A classifier result contains predictions for each model horizon, with `sample_id`, `predicted_valve`, and `confidence`. A stopping-policy result contains policy choices with budget, settings, mean stop time, and per-sample stop time, predicted valve label, and confidence. The response is JSON under a top-level `models` object. The CSVs contain no true labels, so these results demonstrate inference and do not report accuracy.

Missing simulation files return HTTP 503. Invalid or incomplete input features return HTTP 422. All four artifacts are loaded when the service starts; a missing or unreadable artifact prevents startup.

This is a local simulation contract. Connecting a live sensor stream would require a separate input interface and a real-time feature extraction path.

## Scope and attribution

This project is an offline experiment on the UCI hydraulic test-rig dataset. It is not validated for factory equipment or safety-critical use, and its exploratory post-test experiment must not be presented as independent confirmation.

Dataset source: [UCI Machine Learning Repository — Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems). License: CC BY 4.0. Attribution: Nikolai Helwig, Eliseo Pignanelli, Andreas Schütze, and ZeMA gGmbH.
>>>>>>> origin/main
