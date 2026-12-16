# Technical Guide: Evidence-Aware Early Diagnosis of Hydraulic Valve Degradation

This guide takes you from an empty folder to final results. Follow it **in order**. Each step tells you *what* to do, *why*, gives you the *code*, and tells you *what to check* before moving on.

---

## 0. The big picture

```
 1. Setup
 2. Load data + audit
 3. Split train/test          <-- BEFORE EDA
 4. EDA (training data only)
 5. Cleaning + preprocessing
 6. Feature engineering       (5, 10, 20, 40, 60 sec)
 7. Modeling                  (Logistic Regression vs Random Forest)
 ------- everything above = your next submission to the TA -------
 8. Evidence summaries
 9. Stopping policies + ablations
10. Final evaluation
11. Interpretation + write-up
```

### Short answers to your questions

| Question | Answer |
|---|---|
| Do I need EDA? | **Yes**, but only on the training data. |
| Do I need preprocessing? | **Yes**, but little: no missing values are reported. Mainly splitting, scaling and class weights. |
| Do I need feature engineering? | **Yes, it's essential.** One cycle is 43,680 raw numbers and you have only 2,205 cycles. You must summarize the signals into features. |
| Do I need SMOTE? | **No.** Start with `class_weight="balanced"`. |
| Do I need PCA? | **No.** It makes features hard to interpret and isn't part of your question. |
| Do I need deep learning? | **No.** It's outside your scope. |

### Words you must know

- **Cycle:** one 60-second run of the machine. One cycle = one row = one sample.
- **Prefix:** the first *t* seconds of a cycle.
- **Data leakage:** the model gets information it wouldn't have in real life. Results look great and are false.
- **Run (group):** consecutive cycles recorded under the same component conditions. They are very similar to each other.
- **Out-of-fold (OOF) prediction:** a prediction for a cycle made by a model that did not train on that cycle.
- **Macro-F1:** the F1 score of each class, averaged so that every class counts equally.
- **Ablation:** remove one part of your method to see whether that part mattered.

---

## 1. Setup

### Your project structure

```
System/
├── dataset
│   ├── processed
│   │   └── .gitkeep
│   └── raw
├── docs
│   ├── HydroSense_AI_Master_Progress_Report.md
│   ├── Sprint1_Dataset_Understanding_Report.md
│   └── SPRINT1_STATUS.md
├── models
├── notebooks
│   ├── 01_Data_Understanding.ipynb
│   └── 02_EDA.ipynb
├── reports
│   ├── figures
│   └── results
├── src
│   ├── __init__.py
│   ├── config.py
│   ├── data_loading.py
│   ├── eda.py
│   └── utils.py
├── README.md
└── requirements.txt
```

This will grow as you finish each part. Here is where everything goes:

| Guide steps | Notebook | Saves to |
|---|---|---|
| 2-3 Load, audit, split | `01_Data_Understanding.ipynb` | `dataset/processed/split_manifest.csv` |
| 4 EDA | `02_EDA.ipynb` | `reports/figures/` |
| 5-6 Preprocessing, features | `03_Preprocessing_Feature_Engineering.ipynb` *(create later)* | `dataset/processed/` |
| 7 Modeling | `04_Modeling.ipynb` *(create later)* | `models/`, `reports/figures/`, `reports/results/` |
| 8-9 Evidence + policies | `05_Stopping_Policies.ipynb` *(create later)* | `models/` |
| 10-11 Evaluation, interpretation | `06_Evaluation.ipynb` *(create later)* | `reports/figures/`, `reports/results/` |

Put the UCI `.txt` files (sensor files + `profile.txt`) directly inside `dataset/raw/`.

Download from: https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems

`requirements.txt`:

```
# Tested with Anaconda Python 3.13.9
numpy==2.3.5
pandas==2.3.3
scipy==1.16.3
scikit-learn==1.7.2
matplotlib==3.10.6
seaborn==0.13.2
xgboost==3.4.1
joblib==1.5.2
jupyter==1.1.1
ipykernel==6.29.5
nbconvert==7.16.6
nbformat==5.10.4
pyarrow==21.0.0
```

The project environment is pinned in `requirements.txt` and was verified with Anaconda Python 3.13.9, including scikit-learn 1.7.2 and SciPy 1.16.3. Other installed versions may produce different splits if a group splitter is rerun.

### The three shared files in `src/`

Every notebook imports from these, so you write paths and loading code once. **If these files already contain code of yours, add this to them instead of overwriting them.**

```python
# file: src/config.py
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "dataset" / "raw"
PROCESSED_DIR = ROOT / "dataset" / "processed"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
RESULTS_DIR = ROOT / "reports" / "results"
for _d in [PROCESSED_DIR, MODELS_DIR, FIG_DIR, RESULTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
TIMES = [5, 10, 20, 40, 60]                  # observation lengths in seconds
CLASSES = [100, 90, 80, 73]                  # valve conditions, best to worst
NAMES = ["Optimal", "Small delay", "Severe delay", "Near failure"]
MODELS = ["LogReg", "RandomForest"]

# physical sensors and their sampling rate (samples per second).
# CE, CP, SE are virtual sensors and are left out on purpose.
RATES = {
    **{f"PS{i}": 100 for i in range(1, 7)}, "EPS1": 100,
    "FS1": 10, "FS2": 10,
    **{f"TS{i}": 1 for i in range(1, 5)}, "VS1": 1,
}
```

```python
# file: src/data_loading.py
import numpy as np
import pandas as pd
from src.config import RAW_DIR, PROCESSED_DIR, RATES, CLASSES, SEED


def load_raw():
    return {s: np.loadtxt(RAW_DIR / f"{s}.txt", dtype=np.float32) for s in RATES}


def load_profile():
    return pd.read_csv(RAW_DIR / "profile.txt", sep="\t", header=None,
                       names=["cooler", "valve", "pump", "accumulator", "stable"])


def load_split():
    """Read and validate the frozen condition-level split and CV folds."""
    m = pd.read_csv(PROCESSED_DIR / "split_manifest.csv")
    y = m["valve"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    train_idx = np.flatnonzero(m["partition"] == "train")
    test_idx = np.flatnonzero(m["partition"] == "test")
    groups = m["condition_id"].to_numpy()
    assert not set(groups[train_idx]) & set(groups[test_idx])
    y_tr, y_te = y[train_idx], y[test_idx]
    fold_id = m.loc[train_idx, "cv_fold"].astype(int).to_numpy()
    assert m.loc[test_idx, "cv_fold"].isna().all()
    assert set(fold_id) == set(range(5))
    assert m.iloc[train_idx].groupby("condition_id")["cv_fold"].nunique().max() == 1
    cv = []
    for fold in range(5):
        val_idx = np.flatnonzero(fold_id == fold)
        fit_idx = np.flatnonzero(fold_id != fold)
        assert not set(groups[train_idx][fit_idx]) & set(groups[train_idx][val_idx])
        assert set(y_tr[fit_idx]) == set(range(4))
        assert set(y_tr[val_idx]) == set(range(4))
        cv.append((fit_idx, val_idx))
    assert set(y_tr) == set(range(4)) and set(y_te) == set(range(4))
    return y, train_idx, test_idx, y_tr, y_te, cv
```

```python
# file: src/utils.py
import numpy as np
from sklearn.metrics import f1_score, recall_score
from src.config import NAMES


def metrics(y_true, y_pred):
    rec = recall_score(y_true, y_pred, labels=range(4), average=None, zero_division=0)
    degraded = y_true != 0
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        **{f"recall_{n}": r for n, r in zip(NAMES, rec)},
        "degraded_called_normal": float((y_pred[degraded] == 0).mean()),
    }


def predictions_at(P, stops):
    return P[np.arange(len(P)), stops].argmax(1)
```

**The first cell of every notebook** lets it find `src/`:

```python
import sys
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from src.config import *
from src.data_loading import build_split_manifest, load_raw, load_profile, load_split
from src.utils import metrics, predictions_at
```

In each step below, run that first cell and then the step's code.

---

## 2. Load the data and audit it

> 📓 **Notebook: `notebooks/01_Data_Understanding.ipynb`**

**What the files look like**
- One `.txt` file per sensor, tab-separated, no header. **Row = cycle, column = time step.**
- `PS1.txt` is 2205 x 6000 (100 samples/sec x 60 sec). `FS1.txt` is 2205 x 600. `TS1.txt` is 2205 x 60.
- `profile.txt` is 2205 x 5: the labels. Row 10 of `profile.txt` belongs to row 10 of every sensor file.

**The labels**

| Column | Values | Your use |
|---|---|---|
| cooler | 3, 20, 100 | Never a feature. Used with the other condition labels to identify condition groups and runs. |
| **valve** | **100, 90, 80, 73** | **Your target (y)** |
| pump | 0, 1, 2 | Never a feature. Used with the other condition labels to identify condition groups and runs. |
| accumulator | 130, 115, 100, 90 | Never a feature. Used with the other condition labels to identify condition groups and runs. |
| stable | 0 = stable, 1 = might not be stable | Never a feature. Audit only. |

In this dataset, all 756 `stable=1` cycles have `valve=100`. Treat this as a potential confounder: keep the cycles in the main experiment, never include `stable` as a feature, and plan a stable-cycles-only sensitivity analysis later.

```python
raw = load_raw()
profile = load_profile()

for s, x in raw.items():
    assert x.shape == (len(profile), RATES[s] * 60), (s, x.shape)
    print(s, x.shape, "missing:", int(np.isnan(x).sum()),
          "constant rows:", int((x.std(axis=1) == 0).sum()))

y = profile["valve"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
assert len(y) == 2205

print("\nValve class counts:\n", profile["valve"].value_counts())
print("\nStability counts:\n", profile["stable"].value_counts())
print("\nStability by valve class:\n", pd.crosstab(profile["valve"], profile["stable"]))

# condition_id is shared by every cycle with the same four settings,
# including when that setting combination appears in separate row blocks.
cond = profile[["cooler", "valve", "pump", "accumulator"]]
condition_id = pd.MultiIndex.from_frame(cond).factorize(sort=True)[0]
# run_id distinguishes consecutive row blocks and is retained for reference.
run_id = (cond != cond.shift()).any(axis=1).cumsum().to_numpy()
assert len(np.unique(condition_id)) == 144
print("\nUnique condition combinations:", len(np.unique(condition_id)))
print("Number of contiguous runs:", len(np.unique(run_id)))
print(pd.Series(run_id).value_counts().describe())
```

**Check before moving on**
- [ ] All shapes are correct
- [ ] Valve counts are 1125 / 360 / 360 / 360
- [ ] Stability counts are 1449 stable and 756 not necessarily stable
- [ ] There are 144 unique condition combinations. In the verified data, 194 contiguous runs occur because some combinations recur in separate row blocks (median run size 10; range 1-210).

---

## 3. Split the data (before EDA)

> 📓 **Notebook: `notebooks/01_Data_Understanding.ipynb` (continue in the same one)`**

**Why this is the most important step:** the experiment was run in a nested order, so neighboring cycles have the same conditions and look almost identical. With a normal random split, cycle 500 goes to train and its near-twin, cycle 501, goes to test. The model memorizes and you get a fake 99%.

**Rule:** a whole `condition_id` goes either to train or to test. Never both. Grouping by run alone is insufficient when the same condition combination recurs in separate row blocks: the run-level manifest found on disk before this correction put 16 combinations in both partitions.

The original `StratifiedGroupKFold` split was environment-sensitive: with the same condition groups, seed and code, scikit-learn 1.7.2 produced 1,970 train / 235 test cycles, while 1.8.0 produced 1,764 / 441. The first-time split builder now uses an integer optimizer on condition-level cycle, valve, and stability counts. It does not use model performance.

The frozen count-balanced result is 1,762 train cycles (79.9%) and 443 test cycles (20.1%). Valve percentages are close to the full-data percentages:

| Valve | Full data | Train | Test |
|---:|---:|---:|---:|
| 100 | 51.02% | 50.62% | 52.60% |
| 90 | 16.33% | 16.46% | 15.80% |
| 80 | 16.33% | 16.46% | 15.80% |
| 73 | 16.33% | 16.46% | 15.80% |

The stable flag is not used as a feature. Its counts are 1,109 stable / 653 possibly unstable in train and 340 / 103 in test. All 756 `stable=1` cycles have `valve=100`, so this is a potential confounder. Keep all cycles in the main analysis; a stable-only sensitivity analysis can be done later. Condition groups limit the stable=1 test count to 103 (the 20% target would be about 151), while the chosen split keeps test size and valve proportions close to target.

`build_split_manifest(profile)` performs the one-time count optimization with complete condition groups. The resulting saved folds are count-balanced as far as those groups allow; the observed validation fold sizes are 235, 390, 345, 391, and 401 cycles. `load_split()` validates the saved fold IDs and returns them in the existing CV tuple format.

```python
manifest_path = PROCESSED_DIR / "split_manifest.csv"
if manifest_path.exists():
    manifest = pd.read_csv(manifest_path)       # frozen: load and validate, never overwrite
else:
    manifest = build_split_manifest(profile)    # count-based first-time creation
    manifest.to_csv(manifest_path, index=False)

# The builder saves cv_fold once. load_split() reads those saved fold IDs;
# it does not call a splitter or recalculate CV partitions.
```

**Check before moving on**
- [ ] All 4 valve classes appear in both train and test
- [ ] No `condition_id` appears in both train and test or on both sides of a CV fold
- [ ] All 4 valve classes appear in every CV fit and validation fold
- [ ] `split_manifest.csv` is saved
- [ ] `cv_fold` is assigned to every train row and blank for test rows; a rerun with an existing manifest leaves its hash unchanged
- [ ] **From now on you don't look at test results until Step 7 is fully decided.** Don't change the seed to get a nicer score.

---

## 4. EDA (training data only)

> 📓 **Notebook: `notebooks/02_EDA.ipynb`**

You are trying to answer 4 questions. Write 2-3 sentences under each plot saying what you see.

1. How imbalanced are the classes?
2. What does a cycle look like?
3. How do the 4 valve classes differ over time?
4. **At what second do they start to differ?** (This is the heart of your project.)

```python
raw = load_raw()
y, train_idx, test_idx, y_tr, y_te, cv = load_split()

# Q1: class balance
counts = np.bincount(y_tr, minlength=4)
plt.figure(figsize=(7, 3))
plt.bar(NAMES, counts)
plt.ylabel("Training cycles"); plt.title("Valve classes"); plt.tight_layout()
plt.savefig(f"{FIG_DIR}/eda_classes.png"); plt.show()

# Q2 + Q3: median signal of each class over the 60 seconds
for s in ["PS1", "PS2", "PS3", "EPS1", "FS1", "FS2"]:
    t_axis = np.arange(RATES[s] * 60) / RATES[s]
    plt.figure(figsize=(12, 3.5))
    for k in range(4):
        rows = train_idx[y_tr == k]
        plt.plot(t_axis, np.median(raw[s][rows], axis=0), label=NAMES[k], linewidth=1)
    for t in TIMES[:-1]:
        plt.axvline(t, color="gray", linestyle=":", linewidth=0.8)
    plt.legend(); plt.xlabel("Seconds"); plt.title(f"{s}: median cycle per valve class")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/eda_{s}.png"); plt.show()

# Q4: how well each second separates Optimal from Small delay
from sklearn.feature_selection import f_classif
mask = np.isin(y_tr, [0, 1])
plt.figure(figsize=(12, 3.5))
for s in ["PS1", "PS2", "PS3", "FS1"]:
    per_sec = raw[s][train_idx[mask]].reshape(mask.sum(), 60, RATES[s]).mean(axis=2)
    F = np.nan_to_num(f_classif(per_sec, y_tr[mask])[0])
    plt.plot(np.arange(60), F / (F.max() + 1e-12), label=s)
plt.legend(); plt.xlabel("Second"); plt.ylabel("Separation (scaled 0-1)")
plt.title("Where does Small delay become different from Optimal?")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/eda_separation.png"); plt.show()
```

**How to read the last plot:** a high value means that second helps tell the two classes apart. Each line is scaled to its own maximum, so compare *where* a line is high, not one sensor against another.

**Careful with wording:** write "PS2 differs between classes around second X". Don't write "the valve switches at second X". You haven't verified that, and your TA specifically warned about it.

---

## 5. Cleaning and preprocessing

| Task | What to do |
|---|---|
| Missing values | Checked in Step 2. If there are none, say so and move on. |
| Outliers | **Don't delete them.** In fault diagnosis an unusual reading may *be* the fault. Only remove a value if it's physically impossible, and document it. |
| Unstable cycles (`stable = 1`) | **Keep them** in the main experiment and report how many there are. You can repeat the analysis on stable cycles only as an extra check. |
| Different sampling rates | **No resampling needed.** You compute features from each sensor at its own rate. |
| Encoding the target | Done in Step 2: 100→0, 90→1, 80→2, 73→3. |
| Scaling | Only for Logistic Regression, **inside a Pipeline**, so it's fitted on training folds only. |
| Class imbalance | `class_weight="balanced"` in both models. |

There is no separate code here: all of it happens in Steps 2, 3 and 7.

---

## 6. Feature engineering

> 📓 **Notebook: `notebooks/03_Preprocessing_Feature_Engineering.ipynb`**

For each sensor, using **only the first t seconds**:

| Feature | What it tells you | Sensors |
|---|---|---|
| mean | Typical level | All |
| std | How much it varies | All |
| min, max | Extremes | All |
| RMS | Signal energy | All |
| slope | Is it going up or down overall? | Pressure, flow, power |
| max change | Size of the sharpest jump | Pressure, flow, power |
| time of max change | *When* the sharpest jump happened (in seconds) | Pressure, flow, power |
| 5-second window means | Keeps the shape over time | PS1, PS2, PS3, FS1 |

The last four are the **temporal features** your TA asked for.

**The golden rule:** features for t = 10 are computed from seconds 0-10 and nothing else. The code guarantees this by cutting the signal *first*.

```python
raw = load_raw()

def extract_features(t):
    cols = {}
    for s, rate in RATES.items():
        x = raw[s][:, : t * rate].astype(np.float64)     # cut FIRST
        cols[f"{s}_mean"] = x.mean(1)
        cols[f"{s}_std"] = x.std(1)
        cols[f"{s}_min"] = x.min(1)
        cols[f"{s}_max"] = x.max(1)
        cols[f"{s}_rms"] = np.sqrt((x ** 2).mean(1))
        if rate > 1:
            tt = np.arange(x.shape[1]) / rate
            tc = tt - tt.mean()
            cols[f"{s}_slope"] = (x @ tc) / (tc ** 2).sum()
            d = np.abs(np.diff(x, axis=1))
            cols[f"{s}_max_change"] = d.max(1)
            cols[f"{s}_time_max_change"] = d.argmax(1) / rate
        if s in ["PS1", "PS2", "PS3", "FS1"]:
            w = x.reshape(len(x), t // 5, 5 * rate).mean(2)
            for j in range(w.shape[1]):
                cols[f"{s}_mean_{5*j}to{5*j+5}s"] = w[:, j]
    return pd.DataFrame(cols)

X = {t: extract_features(t) for t in TIMES}
for t in TIMES:
    X[t].to_csv(PROCESSED_DIR / f"features_{t}s.csv", index=False)
    print(t, "sec ->", X[t].shape)
```

**Check before moving on**
- [ ] No column contains `cooler`, `valve`, `pump`, `accumulator` or `stable`
- [ ] Longer prefixes have more columns (more 5-second windows). That's expected.

---

## 7. Modeling: Logistic Regression vs Random Forest

> 📓 **Notebook: `notebooks/04_Modeling.ipynb`**

You train **10 models**: 2 algorithms x 5 observation lengths.

For each one:
1. Tune a few hyperparameters with grouped cross-validation on **train**
2. Get **OOF probabilities** on train (needed for the stopping policy)
3. Refit on all of train and predict **test**

```python
y, train_idx, test_idx, y_tr, y_te, cv = load_split()
X = {t: pd.read_csv(PROCESSED_DIR / f"features_{t}s.csv") for t in TIMES}

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.metrics import f1_score, recall_score

def model_and_grid(name):
    if name == "LogReg":
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=3000, class_weight="balanced"))
        return m, {"logisticregression__C": [0.1, 1, 10]}
    m = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                               random_state=SEED, n_jobs=-1)
    return m, {"min_samples_leaf": [1, 5]}

oof, test_proba, fitted, rows = {}, {}, {}, []

for name in MODELS:
    oof[name], test_proba[name] = [], []
    for t in TIMES:
        Xtr, Xte = X[t].iloc[train_idx], X[t].iloc[test_idx]
        m, grid = model_and_grid(name)
        search = GridSearchCV(m, grid, cv=cv, scoring="f1_macro").fit(Xtr, y_tr)
        best = search.best_estimator_
        oof[name].append(cross_val_predict(best, Xtr, y_tr, cv=cv, method="predict_proba"))
        p = best.predict_proba(Xte)
        test_proba[name].append(p)
        fitted[name, t] = best
        rows.append({"model": name, "seconds": t, "cv_macro_f1": search.best_score_,
                     **metrics(y_te, p.argmax(1))})
        print(name, t, "done")
    oof[name] = np.stack(oof[name], axis=1)                # cycles x times x classes
    test_proba[name] = np.stack(test_proba[name], axis=1)

joblib.dump({"oof": oof, "test_proba": test_proba, "fitted": fitted},
            MODELS_DIR / "classifiers.joblib")
baselines = pd.DataFrame(rows)
baselines.to_csv(f"{RESULTS_DIR}/baseline_results.csv", index=False)
print(baselines.round(3).to_string(index=False))
```

```python
# The main figure: performance vs observation time
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, col, title in zip(axes, ["macro_f1", "recall_Small delay"],
                          ["Macro-F1", "Small-delay recall"]):
    for name in MODELS:
        d = baselines[baselines.model == name]
        ax.plot(d.seconds, d[col], marker="o", label=name)
    ax.set(xlabel="Seconds observed", title=title, ylim=(0, 1.02)); ax.legend()
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/baselines.png"); plt.show()
```

```python
# Confusion matrices for the full cycle
from sklearn.metrics import ConfusionMatrixDisplay
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, name in zip(axes, MODELS):
    ConfusionMatrixDisplay.from_predictions(y_te, test_proba[name][:, -1].argmax(1),
        display_labels=NAMES, ax=ax, colorbar=False, xticks_rotation=30)
    ax.set_title(f"{name}, 60 seconds")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/confusion_60s.png"); plt.show()
```

**How to read your results**

| If you see | It probably means |
|---|---|
| Both models are good | The features already separate the classes well |
| RF much better than LogReg | The patterns are non-linear |
| Score jumps between 10 and 20 sec | Important evidence appears in that window |
| High macro-F1, low small-delay recall | The average is hiding your hardest class |
| Almost 100% everywhere | **Be suspicious.** Check for leakage before you celebrate |

### STOP HERE for your next TA submission

- [ ] Executed notebook (Steps 1-7, with outputs visible)
- [ ] Class counts and stability counts
- [ ] `split_manifest.csv`
- [ ] Full-cycle baselines (the 60-second rows of `baseline_results.csv`)
- [ ] Results at 5, 10, 20, 40, 60 seconds (the whole table + figure)

---

## 8. Evidence summaries

> 📓 **Notebook: `notebooks/05_Stopping_Policies.ipynb`**

Confidence tells you **how sure the model is**. Evidence summaries tell you **what has actually happened in the signal so far**.

For PS1, PS2, PS3 and FS1, at time t, we compute:
1. **How many seconds contained a big change** so far
2. **How long it has been since the last big change**

"Big" means larger than the 90th percentile of per-second changes, **learned from training cycles only** (and, during cross-validation, from the training folds only).

```python
raw = load_raw()
y, train_idx, test_idx, y_tr, y_te, cv = load_split()
saved = joblib.load(MODELS_DIR / "classifiers.joblib")
oof, test_proba = saved["oof"], saved["test_proba"]

EV_SENSORS = ["PS1", "PS2", "PS3", "FS1"]
# largest minus smallest value inside each second, for each cycle
per_second = {s: np.ptp(raw[s].reshape(len(y), 60, RATES[s]), axis=2) for s in EV_SENSORS}

def evidence(fit_rows, apply_rows):
    """Learn thresholds on fit_rows, compute summaries for apply_rows.
    Returns an array: cycles x times x summaries."""
    out = []
    for t in TIMES:
        feats = []
        for s in EV_SENSORS:
            thr = np.quantile(per_second[s][fit_rows], 0.90)
            big = per_second[s][apply_rows][:, :t] > thr
            since = np.where(big.any(1), big[:, ::-1].argmax(1), t)
            feats += [big.sum(1), since]
        out.append(np.column_stack(feats))
    return np.stack(out, axis=1)
```

This is a **first version**. After your EDA you may design better summaries. Just keep two rules: use only seconds up to t, and learn everything from training data.

---

## 9. Stopping policies

> 📓 **Notebook: `notebooks/05_Stopping_Policies.ipynb` (continue in the same one)`**

At 5, 10, 20 and 40 seconds a policy says **stop** or **wait**. At 60 it must stop.

| # | Policy | Logic |
|---|---|---|
| 1 | Fixed | Always stop at time T |
| 2 | Confidence | Stop when the highest class probability ≥ threshold |
| 3 | Cost-based | Stop when "expected error now + cost of time" is lower than it's expected to be at any later time |
| 4 | **Evidence-aware (yours)** | A small model predicts the benefit of waiting from time + confidence + evidence. Stop when the predicted benefit is small |
| 5 | Ablation A | Same as 4, **without** the evidence summaries |
| 6 | Ablation B | **No learned benefit.** Simple rule: confident enough AND no big change in the last few seconds |
| - | Full cycle | Always 60 sec (this is Fixed with T = 60) |

**What is "benefit"?** For a training cycle at time t:

```
benefit = (is the OOF prediction wrong now?) - (is the OOF prediction wrong at 60 sec?)
```

- `+1`: waiting fixes a mistake
- ` 0`: waiting changes nothing
- `-1`: waiting breaks a correct answer

Policy 3 is a **simplified** method in the family of cost-based early classification from the paper your TA sent (Dachraoui et al., ECML 2015). Read the paper, describe it in your report as a simplified version, and confirm with your TA that it is acceptable as the "representative" method.

```python
from sklearn.ensemble import RandomForestRegressor
T = np.array(TIMES)
LAST = len(TIMES) - 1

def first_stop(stop):
    stop = stop.copy()
    stop[:, LAST] = True                 # must answer at 60 sec
    return stop.argmax(1)

def base_features(P):
    s = np.sort(P, axis=2)
    time = np.broadcast_to(T / 60, P.shape[:2])
    return np.dstack([time, s[..., -1], s[..., -1] - s[..., -2], P])

def predict_benefit(P_fit, y_fit, P_apply, ev_fit=None, ev_apply=None):
    F, A = base_features(P_fit), base_features(P_apply)
    if ev_fit is not None:
        F, A = np.dstack([F, ev_fit]), np.dstack([A, ev_apply])
    wrong = P_fit.argmax(2) != y_fit[:, None]
    benefit = wrong.astype(float) - wrong[:, [LAST]]
    reg = RandomForestRegressor(n_estimators=200, min_samples_leaf=20,
                                random_state=SEED, n_jobs=-1)
    reg.fit(F[:, :LAST].reshape(-1, F.shape[2]), benefit[:, :LAST].ravel())
    pred = reg.predict(A.reshape(-1, A.shape[2])).reshape(A.shape[:2])
    return pred

def cost_tables(P_fit, y_fit, n_bins=4):
    conf = P_fit.max(2)
    edges = [np.quantile(conf[:, i], np.linspace(0, 1, n_bins + 1)[1:-1]) for i in range(len(T))]
    b = np.column_stack([np.digitize(conf[:, i], edges[i]) for i in range(len(T))])
    wrong = P_fit.argmax(2) != y_fit[:, None]
    err = np.full((len(T), n_bins), wrong.mean())
    trans = np.full((len(T), len(T), n_bins, n_bins), 1e-3)
    for i in range(len(T)):
        for k in range(n_bins):
            if (b[:, i] == k).any():
                err[i, k] = wrong[b[:, i] == k, i].mean()
        for j in range(i, len(T)):
            np.add.at(trans[i, j], (b[:, i], b[:, j]), 1)
    trans /= trans.sum(3, keepdims=True)
    return edges, err, trans

def cost_stops(tables, P_apply, alpha):
    edges, err, trans = tables
    conf = P_apply.max(2)
    stop = np.zeros(conf.shape, bool)
    for i in range(LAST):
        k = np.digitize(conf[:, i], edges[i])
        future = np.column_stack([trans[i, j][k] @ err[j] + alpha * T[j] / 60
                                  for j in range(i + 1, len(T))])
        now = err[i, k] + alpha * T[i] / 60
        stop[:, i] = now <= future.min(1)
    return first_stop(stop)
```

Now we build, for every policy, its stopping times on **train** (to choose settings) and on **test** (to report). On the train side, anything that is learned is **cross-fitted**: fitted on 4 folds, applied to the 5th.

```python
def all_policies(name):
    Ptr, Pte = oof[name], test_proba[name]
    ev_te = evidence(train_idx, test_idx)

    ben = {"Evidence-aware": [np.zeros(Ptr.shape[:2]), None],
           "No evidence": [np.zeros(Ptr.shape[:2]), None]}
    ev_tr = np.zeros((len(y_tr), len(T), ev_te.shape[2]))
    fold_tables = []
    for fit, val in cv:
        ev_fit = evidence(train_idx[fit], train_idx[fit])
        ev_tr[val] = evidence(train_idx[fit], train_idx[val])
        ben["Evidence-aware"][0][val] = predict_benefit(Ptr[fit], y_tr[fit], Ptr[val], ev_fit, ev_tr[val])
        ben["No evidence"][0][val] = predict_benefit(Ptr[fit], y_tr[fit], Ptr[val])
        fold_tables.append((val, cost_tables(Ptr[fit], y_tr[fit])))
    ben["Evidence-aware"][1] = predict_benefit(Ptr, y_tr, Pte,
                                               evidence(train_idx, train_idx), ev_te)
    ben["No evidence"][1] = predict_benefit(Ptr, y_tr, Pte)
    full_tables = cost_tables(Ptr, y_tr)

    out = []   # (policy, setting, stops_on_train, stops_on_test)
    for i, t in enumerate(TIMES):
        out.append(("Fixed", f"T={t}", np.full(len(y_tr), i), np.full(len(y_te), i)))
    for c in np.linspace(0.30, 0.995, 25):
        out.append(("Confidence", f"c={c:.3f}",
                    first_stop(Ptr.max(2) >= c), first_stop(Pte.max(2) >= c)))
    for a in np.geomspace(0.005, 2, 25):
        tr = np.zeros(len(y_tr), int)
        for val, tab in fold_tables:
            tr[val] = cost_stops(tab, Ptr[val], a)
        out.append(("Cost-based", f"alpha={a:.3f}", tr, cost_stops(full_tables, Pte, a)))
    for label, (b_tr, b_te) in ben.items():
        for thr in np.linspace(-0.2, 0.6, 33):
            out.append((label, f"thr={thr:.3f}", first_stop(b_tr <= thr), first_stop(b_te <= thr)))
    since_tr, since_te = ev_tr[..., 1::2].min(2), ev_te[..., 1::2].min(2)
    for c in np.linspace(0.30, 0.995, 15):
        for q in [0, 1, 2, 4]:
            out.append(("Simple rule", f"c={c:.3f}, quiet={q}",
                        first_stop((Ptr.max(2) >= c) & (since_tr >= q)),
                        first_stop((Pte.max(2) >= c) & (since_te >= q))))
    return out

policies = {}
for name in MODELS:
    policies[name] = all_policies(name)
    print(name, "policies ready")

joblib.dump(policies, MODELS_DIR / "policies.joblib")
```

---

## 10. Final evaluation

> 📓 **Notebook: `notebooks/06_Evaluation.ipynb`**

**The fairness problem:** a policy that waits 50 seconds will naturally beat one that waits 15. So you must compare policies **at the same time budget**.

**The procedure:**
1. Pick budgets: average observation time ≤ 10, 20, 30, 40, 60 seconds
2. For each policy and budget, choose the setting with the best macro-F1 **on train (OOF)** among settings that respect the budget
3. Apply that setting to test and report it

```python
from sklearn.metrics import f1_score
y, train_idx, test_idx, y_tr, y_te, cv = load_split()
saved = joblib.load(MODELS_DIR / "classifiers.joblib")
oof, test_proba, fitted = saved["oof"], saved["test_proba"], saved["fitted"]
policies = joblib.load(MODELS_DIR / "policies.joblib")
T = np.array(TIMES)

BUDGETS = [10, 20, 30, 40, 60]
rows = []
for name in MODELS:
    for policy in dict.fromkeys(p[0] for p in policies[name]):
        cands = [p for p in policies[name] if p[0] == policy]
        for B in BUDGETS:
            ok = [p for p in cands if T[p[2]].mean() <= B]
            if not ok:
                continue
            best = max(ok, key=lambda p: f1_score(y_tr, predictions_at(oof[name], p[2]),
                                                  average="macro"))
            rows.append({"model": name, "policy": policy, "budget": B, "setting": best[1],
                         "train_avg_time": T[best[2]].mean(), "test_avg_time": T[best[3]].mean(),
                         **metrics(y_te, predictions_at(test_proba[name], best[3]))})

results = pd.DataFrame(rows)
results.to_csv(f"{RESULTS_DIR}/policy_results.csv", index=False)
print(results.round(3).to_string(index=False))
```

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, name in zip(axes, MODELS):
    for policy, d in results[results.model == name].groupby("policy", sort=False):
        d = d.sort_values("test_avg_time")
        ax.plot(d.test_avg_time, d.macro_f1, marker="o", label=policy, alpha=0.8)
    ax.set(xlabel="Average seconds observed (test)", title=name); ax.legend(fontsize=8)
axes[0].set_ylabel("Macro-F1 (test)")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/tradeoff.png"); plt.show()
```

**How to read it:** up and to the left is better (more accurate, less waiting). Always look at `test_avg_time` too: a setting that respected the budget on train can use a bit more or less time on test. Only call one policy better than another if it has higher macro-F1 **without using more time**.

**The claims you're allowed to make**

| Result | What you write |
|---|---|
| Evidence-aware beats Confidence **and** No evidence at similar times | Evidence summaries improved the stopping decision on this split |
| Evidence-aware ≈ No evidence | We found no clear added value from these evidence summaries |
| Evidence-aware loses | Simpler stopping rules were sufficient on this dataset |

**All three are valid projects.** Don't keep changing the method until yours wins on the test set. That is leakage too.

The test set has a limited number of independent runs, so a difference of 1-2 points can be luck. As a robustness check, you can repeat the whole pipeline with 5 different outer folds and report mean ± std.

**Defining "reliable":** agree the numbers with your TA *before* reading the test results. For example: *the earliest result whose macro-F1 is within 0.03 and whose small-delay recall is within 0.05 of the full-cycle model.*

---

## 11. Interpretation and write-up

> 📓 **Notebook: `notebooks/06_Evaluation.ipynb` (continue in the same one)`**

Find out which features the model relies on:

```python
from sklearn.inspection import permutation_importance
X = {60: pd.read_csv(PROCESSED_DIR / "features_60s.csv")}
fold_fit, fold_val = cv[0]           # a validation fold from TRAIN, not the test set
from sklearn.base import clone
m = clone(fitted["RandomForest", 60]).fit(X[60].iloc[train_idx[fold_fit]], y_tr[fold_fit])
imp = permutation_importance(m, X[60].iloc[train_idx[fold_val]], y_tr[fold_val],
                             scoring="f1_macro", n_repeats=5, random_state=SEED)
top = pd.Series(imp.importances_mean, index=X[60].columns).sort_values().tail(15)
top.plot.barh(figsize=(8, 5), title="Top features (Random Forest, 60 s)")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/importance.png"); plt.show()
```

Note: when features are strongly correlated (many of yours are), each one can look unimportant on its own. Interpret by sensor, and don't claim a feature is useless because its bar is small.

### Structure of your paper

1. **Abstract:** problem, method, main number
2. **Introduction:** why early diagnosis matters + your research question
3. **Related work:** hydraulic condition monitoring, early time-series classification
4. **Dataset:** Steps 2 and 4
5. **Method:** Steps 3, 6, 7, 8, 9
6. **Experiments:** split, models, policies, metrics
7. **Results:** baseline figure, trade-off figure, tables, ablations
8. **Discussion:** why it worked or didn't, which classes need more time
9. **Limitations:** one test rig, offline only, runs may still be dependent, simplified cost-based baseline
10. **Conclusion**

---

## 12. The 10 mistakes that would ruin the project

1. Splitting by cycle or contiguous run instead of grouping by the full condition combination
2. Doing EDA or choosing features using test cycles
3. Computing a 10-second feature from the full 60 seconds
4. Putting cooler, pump, accumulator, valve or stable into the features
5. Fitting the scaler on all the data
6. Training the stopping policy on in-sample predictions instead of OOF
7. Choosing thresholds by looking at test results
8. Judging the models by accuracy (about half the data is one class)
9. Comparing policies that use very different amounts of time
10. Claiming you detected the valve switching moment, or that you predict future failures

---

## 13. Suggested work plan

| Session | Work | Output |
|---|---|---|
| 1 | Steps 1-3 | Data loaded, split manifest |
| 2 | Step 4 | EDA plots with your observations |
| 3 | Steps 5-6 | Feature tables |
| 4 | Step 7 | Baselines: **submit to TA** |
| 5 | Step 8 | Evidence summaries |
| 6 | Steps 9-10 | Policy comparison and ablations |
| 7 | Step 11 | Figures and paper draft |
