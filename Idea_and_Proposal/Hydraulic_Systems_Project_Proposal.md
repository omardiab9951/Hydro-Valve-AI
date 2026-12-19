# Project Idea and Proposal: HydroSense AI

## Project summary

HydroSense AI studies early diagnosis of an existing valve condition in the UCI Condition Monitoring of Hydraulic Systems dataset. It asks how much of a 60-second cycle must be observed before the valve can be classified, and whether a stopping policy can save observation time while maintaining useful diagnostic performance.

This is diagnosis of the current condition, not prediction of future failure or remaining useful life.

## Research questions

1. How does valve-classification performance change with 5, 10, 20, 40, and 60 seconds of sensor data?
2. Can a policy decide when to stop observing using class probabilities and evidence from the signals seen so far?
3. How do evidence-aware stopping policies compare with fixed-time, confidence-threshold, and cost-based rules at similar average observation times?

## Dataset and target

- **Dataset:** UCI Condition Monitoring of Hydraulic Systems (CC BY 4.0)
- **Source:** https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems
- **Records:** 2,205 cycle-aligned records; each cycle is 60 seconds
- **Target:** valve label 100 (optimal), 90 (small lag), 80 (severe lag), 73 (near failure)
- **Split:** saved condition-grouped manifest with 1,762 training and 443 held-out test cycles

Fourteen physical channels are used for features. Virtual channels CE, CP, and SE are excluded. Other component-condition labels and the stability flag are not predictors.

## Implemented method

1. Audit raw data and freeze a group-safe split before training-only EDA.
2. Derive prefix summaries at 5, 10, 20, 40, and 60 seconds. Features include descriptive statistics, RMS, high-rate trend/step summaries, and five-second windows for selected pressure/flow sensors.
3. Train a class-balanced, standardized Logistic Regression model per horizon. Choose regularization by grouped training CV and save OOF probabilities for policy learning.
4. Fit and select stopping policies on training OOF information. Policies include fixed time, confidence threshold, a cost rule, an evidence-aware rule, and ablations.
5. Apply saved choices to the held-out test split for final reporting.

The saved model bundles are in `System/models/`. An additional 9.0–10.0 second classifier/policy experiment was added after the primary test results were seen, so it is exploratory and is not treated as a fresh confirmatory test.

## Simulation and API

`System/dataset/model_simulation/` contains four unlabeled 20-row inference input CSVs, one per saved model bundle. The rows are randomly selected from held-out test inputs; they are realistic replay inputs, not synthetic random sensor traces. The simulation notebook runs all four bundles and shows predictions and policy decisions without calculating accuracy.

The local FastAPI service in `System/src/api.py` loads the same saved bundles and reads these CSVs when `/predict` is called. This demonstrates file-based inference. It does not yet accept live sensor data or connect to physical equipment.

## Evaluation and limits

Macro-F1, per-class recall, degraded-called-normal rate, and decision time are reported. The test split is reserved for final evaluation; policy settings are selected using training OOF results. The 9.0–10.0 second post-test work is explicitly exploratory.

Results are limited to this offline dataset from one experimental rig. They do not establish performance on factory equipment, safety, real-time latency, future-failure prediction, or remaining useful life.

## Current implementation map

See `System/README.md` and `Docs/Project_Structure_API_Contract/Project_Structure_and_API_Contract.md` for the current tree, bundle inputs, API routes, and run commands. The detailed reproducibility steps are in `Docs/Technical_Guide/Hydraulic_Project_Technical_Guide.md`.
