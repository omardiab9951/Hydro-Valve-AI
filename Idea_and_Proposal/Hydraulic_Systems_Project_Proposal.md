# Project Proposal: Evidence-Aware Early Diagnosis of Hydraulic Valve Degradation

*Individual project by Omar. Updated after TA review (Ashraf Adel Mohamed). Dataset approved.*

## 1. Project Overview

This project uses Machine Learning to diagnose the condition of a hydraulic valve **before the full 60-second operating cycle has finished**, and studies when enough evidence has been observed to make that diagnosis reliably.

This is **earlier diagnosis of a condition that already exists**. It is not prediction of a future failure, and not Remaining Useful Life (RUL) prediction.

## 2. Problem Statement

A standard classifier waits for the whole cycle, then predicts. Stopping earlier saves time, but carries a risk: the model may become confident **before the part of the signal that separates a normal valve from a slightly delayed valve has even appeared**.

### Main research question

How much of an operating cycle must be observed before the valve condition can be diagnosed reliably?

### Sub-questions

1. How does diagnostic performance change with 5, 10, 20, 40 and 60 seconds of observation?
2. Can a lightweight stopping policy estimate whether observing more of the cycle is likely to reduce classification error?
3. Do summaries of the signal phases already observed improve the stopping decision beyond elapsed time and prediction confidence?

## 3. Proposed Solution

The system has two parts:

1. **Classifier:** predicts the valve condition from the portion of the cycle observed so far.
2. **Stopping policy:** decides whether to **stop and diagnose now** or **keep observing**.

Expected-benefit stopping already exists in the literature. The question tested here is whether **explicitly accounting for diagnostic evidence** improves on established approaches.

## 4. Dataset

- **Name:** Condition Monitoring of Hydraulic Systems
- **Source:** UCI Machine Learning Repository
- **Link:** https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems
- **License:** CC BY 4.0
- **Size:** 2,205 cycles of 60 seconds, 17 sensor channels, 43,680 raw measurements per cycle
- **Origin:** real measurements from an experimental hydraulic test rig

### Inputs (X)

| Sensors | Measures | Use |
|---|---|---|
| PS1-PS6 | Pressure | Initial predictors |
| FS1-FS2 | Fluid flow | Initial predictors |
| TS1-TS4 | Temperature | Initial predictors |
| EPS1 | Motor power | Initial predictors |
| VS1 | Vibration | Initial predictors |
| CE, CP, SE | Virtual (calculated) channels | **Only after verifying** how they are calculated and that they are available at each decision time |

### Target (Y): valve condition

| Label | Meaning |
|---|---|
| 100 | Optimal switching |
| 90 | Small switching delay (**class of particular interest**) |
| 80 | Severe switching delay |
| 73 | Close to total failure |

### Excluded from predictors

- All component-condition labels (cooler, valve, pump, accumulator)
- The stability flag (it is audited by valve class and by partition, but never used as an input)

## 5. Methodology

### Phase 1: Data loading and audit
- Load all sensor files and labels in an executed notebook
- Check missing values, duplicates, sampling rates and consistency across files
- Examine run structure and dependencies between neighbouring cycles (needed to design the split)
- Report valve class counts and stability counts
- Audit stability by valve class

### Phase 2: Data splitting
- Keep every prefix and every feature representation of a cycle in the **same partition**
- Recover run or condition-block information where the data supports it
- Do not treat a random cycle split as proof of generalization to independent runs
- Save a **split manifest** (which cycle went to which partition)
- Audit stability by partition
- Cross-validation folds inside the training set follow the same grouping rules
- Lock the test set: it is used only for the final evaluation, never for choosing features, settings or thresholds

### Phase 3: EDA (training data only)
- Compare pressure and flow signals over time across the four valve classes
- Look for where in the cycle the classes start to differ
- Never use test cycles here, because what we see in EDA shapes the features and the policy

### Phase 4: Feature engineering
- Build features separately for each observation length: **5, 10, 20, 40, 60 seconds**
- **Statistical features:** mean, standard deviation, min, max, RMS
- **Temporal features:** features that retain how pressure and flow change over time, since whole-cycle averages can hide switching behaviour
- **Rule:** a prediction at time *t* uses only data recorded up to time *t*
- Fit scaling, feature selection and any other learned step on training data only

### Phase 5: Modeling and model comparison

Two models are used and compared:

| | Logistic Regression | Random Forest |
|---|---|---|
| Role | Simple, interpretable baseline | Stronger ensemble model |
| How it works | Weighted sum of features, turned into class probabilities | Many decision trees whose predictions are combined |
| Patterns | Mostly linear | Non-linear |
| Feature scaling | Required (fit on training data only) | Not required |
| Interpretation | Coefficients | Feature importance |

**Why these two:** they learn in different ways, so comparing them shows whether valve diagnosis needs non-linear patterns. Both output class probabilities, which the stopping policy needs, and both are fast to train on 2,205 cycles.

**Training steps**
1. Train both models on complete 60-second cycles
2. Repeat at 5, 10, 20 and 40 seconds (a separate model per observation length)
3. Tune hyperparameters with cross-validation on the training set only
4. Handle class imbalance (for example with class weights), since the optimal class is much larger than each degraded class
5. Generate out-of-fold probabilities for the stopping policy

**Fair comparison rules**
- Same split and folds
- Same candidate features
- Same observation lengths
- Same metrics (macro-F1, per-class recall, degraded classified as normal)
- Comparable tuning effort

### Phase 6: Stopping policy
- Build a lightweight policy that estimates the benefit of observing more
- Decision points are 5, 10, 20, 40 and 60 seconds; at 60 seconds the policy must give a diagnosis
- Choose all thresholds and time-cost settings (including those of the baseline policies) on training data only
- Estimate that benefit using **out-of-fold predictions within the training data**
- Derive summaries of the observed signal phases from training data
- Do not describe inferred signal changes as verified valve-switching events without supporting documentation

### Phase 7: Comparison and ablations

All policies use the **same underlying classifiers**.

| Policy | Rule |
|---|---|
| Full-cycle | Always wait 60 seconds |
| Fixed-length | Always stop at a preset time |
| Confidence-threshold | Stop when the model is confident enough |
| Cost-based | A representative established early-classification method |
| **Evidence-aware (proposed)** | Stop based on estimated benefit plus summaries of observed evidence |

Ablations:
- Proposed policy **without the evidence summaries**
- Proposed policy **without the learned benefit estimate** (replaced by a simple predefined rule on the evidence summaries)

### Phase 8: Evaluation
- Define "reliable" before looking at test results: a maximum allowed drop in macro-F1 and in small-delay recall compared with the full-cycle model (exact values to be agreed with the TA)
- Macro-F1
- Recall for each class, with special attention to the small-delay class
- Decision time
- How often degraded valves are classified as normal
- Policies compared at **matched average observation times**
- Performance reported across several timing budgets

## 6. Expected Outcomes

- A reproducible pipeline for early valve diagnosis
- A timing-accuracy trade-off analysis
- Evidence for or against the value of evidence-aware stopping (a negative result is still a valid finding)
- An understanding of which valve classes need longer observation

## 7. Potential Contribution

Testing whether summaries of already-observed signal phases improve the decision of **when to stop and diagnose**, compared with using elapsed time and prediction confidence alone.

## 8. Scope and Limitations

- Offline experiments only; no physical machinery or live monitoring
- Diagnosis of existing conditions only; no failure-time or RUL prediction
- Data comes from one experimental test rig, so results do not establish performance on Egyptian factory equipment without further validation
- Generalization to independent runs cannot be claimed from a random cycle split
- One reproducible comparison is prioritized over additional algorithms or a dashboard

## 9. Next Submission Checklist

- [ ] Executed data loading notebook
- [ ] Valve class counts and stability counts
- [ ] Split manifest
- [ ] Full-cycle baselines (Logistic Regression, Random Forest)
- [ ] Performance at 5, 10, 20, 40 and 60 seconds

The stopping-policy pilot is then built on the same verified pipeline.

## 10. Key Reference

- Early classification of time series as a cost-based decision (ECML 2015), recommended by the TA: https://antoinecornuejols.github.io/publications/PUBLIES/ECML-15-early-classification.pdf

## 11. Project Structure

The structure grows as each part is finished (new notebooks, processed data, models, figures and results are added over time).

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
