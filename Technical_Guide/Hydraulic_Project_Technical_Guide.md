# HydroSense AI Technical Guide

This guide describes the implemented system under `Hydro_Valve_AI/System/` and the order for reproducing its offline workflow.

## 1. Environment and entry points

Select the Anaconda `base` environment in VS Code, install dependencies from the project root, and start Jupyter:

```powershell
python -m pip install -r requirements.txt
python -m jupyter lab
```

Run the research notebooks in order: `01_Data_Understanding`, `02_EDA`, `03_Preprocessing_Feature_Engineering`, `04_Modeling`, `05_Stopping_Policies`, and `06_Evaluation`. `Simulation_Model.ipynb` is an inference demonstration and can be run separately after the model and simulation files exist.

To run the local API from `System/`:

```powershell
python src/api.py
```

Open `http://127.0.0.1:8000/docs` to invoke its routes.

## 2. Data and split

The source is the UCI Condition Monitoring of Hydraulic Systems dataset: 2,205 cycles, each 60 seconds long, with cycle-aligned condition labels. Raw source files are in `dataset/raw/` and must remain unchanged.

The target is valve condition: 100 (optimal), 90 (small lag), 80 (severe lag), or 73 (near failure). The `stable` indicator and cooler, pump, and accumulator settings are not classifier inputs. They are retained for audit and grouping.

`dataset/processed/splits/split_manifest.csv` is the authoritative split. It preserves original row order and stores train/test membership and five grouped CV folds. It contains 1,762 training cycles and 443 held-out test cycles. Cycles with the same condition ID do not cross partitions or CV fit/validation folds.

## 3. EDA and feature extraction

Notebook 02 limits label-based EDA to training cycles. Notebook 03 checks raw/profile/manifest alignment and confirms that future samples do not affect earlier prefix features.

Fourteen physical sensors are used; virtual channels CE, CP, and SE are excluded. For each cycle, prefix features are generated at 5, 10, 20, 40, and 60 seconds. Features include mean, standard deviation, minimum, maximum, and RMS. Higher-rate sensors also include slope and largest-step summaries. PS1, PS2, PS3, and FS1 include complete five-second window means.

Notebook 03 writes the canonical main tables to `dataset/processed/training/` and `dataset/processed/testing/`, with names such as `features_5s.csv` and `features_60s.csv`. Whole-second horizons use integer filenames so each horizon has one canonical file. Labels are in each partition's `labels.csv`.

## 4. Classifiers

Notebook 04 trains a separate class-balanced Logistic Regression pipeline for each main horizon. Each pipeline standardizes features and uses grouped CV on training rows to choose regularization by macro-F1. The selected pipeline is refit on all training rows, then predicts the held-out test rows once. Training out-of-fold probabilities are saved for policy learning.

`models/logreg_classifiers.joblib` stores the five estimators, training OOF probabilities, test probabilities, indices, and horizons.

Notebook 05 also contains the explicitly exploratory short-horizon classifiers at 9.0–10.0 seconds. Their training and testing feature inputs use matching horizon files in their respective partition folders. These experiments were added after the original test results were seen; their scores are exploratory.

## 5. Stopping policies

The stopping policies use classifier probabilities over successive checkpoints. Evidence summaries are based on changes in PS1, PS2, PS3, and FS1. Policy components are cross-fitted inside training folds; settings are selected from training OOF results under average-time budgets. The final checkpoint always forces a diagnosis.

The four saved bundles are:

- `logreg_classifiers.joblib`
- `logreg_extra_posttest.joblib`
- `stopping_policies_main.joblib`
- `stopping_policies_extra_posttest.joblib`

Notebook 06 applies saved settings to the held-out test cycles. It reports class metrics and decision time. The post-test experiment is not a new independent confirmation.

## 6. Simulation datasets and notebook

`dataset/model_simulation/` contains four folders, one per saved bundle. Each has one unlabeled 20-row `simulation.csv`, selected from held-out test inputs to provide realistic inference examples without exposing targets. Classifier CSVs contain horizon-prefixed feature blocks. Policy CSVs contain classifier probabilities and sensor-evidence summaries.

`notebooks/Simulation_Model.ipynb` loads each bundle and its matching CSV, displays predictions or policy decisions, and draws inline charts. Since the rows are unlabeled, this demonstrates inference behavior and does not measure accuracy.

Regenerate the inputs from the project root with:

```powershell
python src/make_model_simulation_datasets.py
```

## 7. FastAPI simulation service

`src/api.py` loads all four model bundles at service startup. `POST /predict` reads the matching CSVs under `dataset/model_simulation/` and returns classifier predictions/confidence or policy stop times/diagnoses. `GET /health` reports readiness. The interactive API page is `/docs`.

Request all bundles with:

```json
{"model":"all"}
```

Or choose one bundle by its folder/bundle name. The current API reads the prepared simulation CSVs; it does not yet ingest live raw sensor streams. The API predictions have no true labels attached and therefore do not report accuracy.

## 8. Scope and limits

This is an offline research system for one experimental hydraulic test rig. It diagnoses the current valve class; it does not predict remaining useful life, forecast future failure, control machinery, or establish factory deployment readiness. The post-test short-horizon experiment is exploratory.
