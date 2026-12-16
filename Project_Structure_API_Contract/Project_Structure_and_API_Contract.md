# Project Structure and API Contract

## 1. What each part is and why you need it

```
System/
├── dataset/
│   ├── raw/          Original UCI files. Never edit them, so you can always start over.
│   └── processed/    Data your code creates (split, features).
├── docs/             Reports and progress notes, for you and your TA.
├── models/           Trained models and predictions, so you don't retrain every time.
├── notebooks/        Where you run each step and see the output.
├── reports/
│   ├── figures/      Plots (.png) for your paper.
│   └── results/      Result tables (.csv) for your paper.
├── src/              Reusable code. Write it once, import it in any notebook.
│   ├── __init__.py       Tells Python that src is a package.
│   ├── config.py         Paths and settings (seed, times, sensors).
│   ├── data_loading.py   Functions that read the data and the split.
│   ├── eda.py            Reusable plotting and analysis functions, as you add them.
│   └── utils.py          Shared helpers, like the evaluation metrics.
├── README.md         What the project is and how to run it.
└── requirements.txt  Libraries to install.
```

## 2. What is an API contract here?

Your project has no web server, so the "API" is **how your files talk to each other**. A contract is an agreement: *"You give me this, I give you back that."*

They talk in two ways:
1. **Imports:** a notebook calls a function from `src/`
2. **Saved files:** one notebook saves a file, a later notebook reads it

## 3. How the system connects

```
dataset/raw/
     │
     ▼
01 Data Understanding ──► split_manifest.csv
     │
     ▼
02 EDA ─────────────────► figures
     │
     ▼
03 Feature Engineering ─► features_5s.csv ... features_60s.csv
     │
     ▼
04 Modeling ────────────► classifiers.joblib + baseline results
     │
     ▼
05 Stopping Policies ───► policies.joblib
     │
     ▼
06 Evaluation ──────────► final tables + figures
```

## 4. Contract for the functions in `src/`

| Function | File | You give it | It gives you back |
|---|---|---|---|
| `load_raw()` | `data_loading.py` | Nothing | Dictionary: sensor name → array (cycles x time steps) |
| `load_profile()` | `data_loading.py` | Nothing | Table of the 5 label columns |
| `load_split()` | `data_loading.py` | Nothing | `y, train_idx, test_idx, y_tr, y_te, cv` |
| `metrics(y_true, y_pred)` | `utils.py` | True and predicted classes | Macro-F1, recall per class, degraded-called-normal rate |
| `predictions_at(P, stops)` | `utils.py` | Probabilities + stopping point of each cycle | Predicted class of each cycle |

## 5. Contract between the notebooks

| Notebook | Reads | Produces |
|---|---|---|
| `01_Data_Understanding` | `dataset/raw/` | `dataset/processed/split_manifest.csv` |
| `02_EDA` | Raw data + split | `reports/figures/eda_*.png` |
| `03_Preprocessing_Feature_Engineering` | Raw data | `dataset/processed/features_*s.csv` |
| `04_Modeling` | Features + split | `models/classifiers.joblib`, `reports/results/baseline_results.csv`, figures |
| `05_Stopping_Policies` | Raw data + split + classifiers | `models/policies.joblib` |
| `06_Evaluation` | Split + features + classifiers + policies | `reports/results/policy_results.csv`, figures |

## 6. Rules that keep it working

1. **Run the notebooks in order.** Each one needs files from the ones before it.
2. **The split is created once**, in `01`. Every other notebook reads it.
3. **Never edit `dataset/raw/`.**
4. **Paths and settings live in `config.py`.** Don't retype them in notebooks.
5. **If you change an early step, re-run everything after it.**
