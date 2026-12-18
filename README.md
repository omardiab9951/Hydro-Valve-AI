# HydroSense AI

## AI-Based Condition Monitoring and Fault Diagnosis of Industrial Hydraulic Systems

HydroSense AI uses the UCI Condition Monitoring of Hydraulic Systems dataset for offline condition monitoring experiments on one hydraulic test rig. The dataset is licensed under CC BY 4.0; attribute Nikolai Helwig, Eliseo Pignanelli, Andreas Schutze, and ZeMA gGmbH when using it.

Data understanding, training-only EDA, and prefix feature extraction are complete. Notebook 04 compares Logistic Regression across the saved horizons; notebooks 05-06 select and evaluate stopping policies. Their short-horizon experiment is explicitly exploratory and was added after test results were seen.

## Project layout

- `dataset/raw/`: source data; leave unchanged.
- `dataset/processed/training/`: training features, labels, and extra training horizons.
- `dataset/processed/testing/`: held-out test features and labels.
- `dataset/processed/splits/`: the frozen full `split_manifest.csv`.
- `dataset/model_simulation/`: four 20-row unlabeled simulation inputs, one per saved model bundle.
- `dataset/processed/`: EDA and intermediate processing outputs.
- `notebooks/`: data understanding, training-only EDA, preprocessing/feature engineering, Logistic Regression, stopping policies, evaluation, and `Simulation_Model.ipynb` for inference demos.
- `src/`: configuration, validated data loading, EDA, feature extraction, and modeling metric helpers.
- `reports/figures/`: reserved for manually added images; project charts appear only in notebook outputs.
- `reports/results/`: saved tabular results, such as CSV files.
- `docs/`: project plan, progress, and Sprint 1 report.

## Modeling data rule

Anything learned from data, including label-based EDA, cleaning rules, feature selection, scaling, policy thresholds, and training, uses training data only. The main split's test metrics are final; the explicitly labeled post-test experiment is exploratory and is not a fresh confirmatory evaluation. Structural checks may cover the full raw dataset.

## Project plan

| Sprint | Work | Original window | Compressed schedule agreed 2026-12-06 |
|---|---|---|---|
| 1 | Data understanding, frozen grouped split, and EDA on training cycles only. | 22-28 Nov | Complete |
| 2 | Keep all cycles and sensors; extract prefix summary, temporal, and five-second window features. No scaling, selection, or resampling here. | 29 Nov-5 Dec | In progress |
| 3 | Fit preprocessing on training data only; select features on training data only; establish a baseline and evaluate Logistic Regression, Decision Tree, Random Forest, SVM, and XGBoost with cross-validation inside training data. No separate validation set. | 6-12 Dec | 12-16 Dec |
| 4 | Evaluate once on the held-out test set, interpret results, and finalize documentation. | 13-20 Dec | 17-20 Dec |

The frozen split manifest is stored under `dataset/processed/splits/`. Feature tables are separated by partition so training and evaluation load their own datasets.

## Current status

**Sprints 1-2 complete; Logistic Regression and stopping policies evaluated.** The existing manifest and grouped CV folds are reused. Policy settings are chosen from training OOF results; test results are for final reporting only. The cost-based policy compares stopping now against every later checkpoint, with confidence-bin transitions learned inside training folds and time cost included in the same seconds scale at every checkpoint. Experiment B, at 9.0-10.0 seconds, is labeled post-test exploratory throughout its outputs. The cost fix was made after initial results and is also not a post-test tuning change.

Notebook charts appear inline and are not saved as image files. Modeling and policy tables are saved in `reports/results/`, and fitted models and policies in `models/`.

## Windows setup

The notebooks use the Anaconda interpreter and Jupyter kernel `hydrosense`, registered to `C:\Users\o3995\anaconda3\python.exe`.

```powershell
C:\Users\o3995\anaconda3\python.exe -m pip install -r requirements.txt
C:\Users\o3995\anaconda3\python.exe -m ipykernel install --user --name hydrosense --display-name "Python (hydrosense)"
C:\Users\o3995\anaconda3\python.exe -m jupyter lab
```

In VS Code, select **Python (hydrosense)**. The raw UCI files belong directly in `dataset/raw/` or in its single extracted child directory; `src.config` locates the folder containing `profile.txt`.

## Local FastAPI simulation

Install project dependencies in the selected environment, then from the project root run:

```powershell
python -m uvicorn src.api:app --reload
```

You can also run `python src/api.py`; it starts the same local server without reload.

Open `http://127.0.0.1:8000/docs` to call the API. `GET /health` reports readiness. `POST /predict` runs all four saved bundles against their matching 20-row CSVs in `dataset/model_simulation/`; send `{"model":"all"}` or select one bundle by name. The API loads the saved artifacts from `models/` when it starts. This version uses the simulation CSVs as inputs; live sensor input can be connected later.

## Project scope

This project supports offline experiments on a hydraulic test rig. It is not validated for factory equipment and does not make deployment or safety claims. It classifies component conditions and does not predict remaining useful life (RUL).


### Chart display rule

All notebooks must display charts inline with `plt.show()` and must not save image files. Keep `reports/figures/` for figures added manually from other sources.
