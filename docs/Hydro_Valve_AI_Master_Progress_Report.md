# HydroSense AI - Master Progress Report

## Project at a glance

| Item | Details |
|---|---|
| Project | HydroSense AI |
| Goal | Condition monitoring and fault diagnosis of industrial hydraulic systems |
| Dataset | UCI Condition Monitoring of Hydraulic Systems; one experimental hydraulic test rig |
| Dataset license | CC BY 4.0 |
| Current status | Sprint 1 partially complete; Sprints 2-4 not started |

## Goal and data-use rule

Understand the UCI hydraulic-system sensor data and develop a careful, reproducible condition-monitoring workflow. The data describe conditions set on one test rig; they do not establish chronological deterioration or automatic generalization to other equipment.

Anything learned from data, including label-based EDA, cleaning rules, feature selection, scaling, and training; use training data only. The held-out test set is used once, for Sprint 4 final evaluation. Structural checks may use all raw data.

## Corrected plan and schedule

| Sprint | Scope | Original window | Compressed schedule agreed 2026-12-06 |
|---|---|---|---|
| Sprint 1 - Data understanding, structural checks, split, and training-only EDA | Check raw structure across all data; identify contiguous runs and unique condition IDs from the four component labels; make a stratified five-fold grouped split by condition ID with `random_state=42`; save the cycle-level manifest in `dataset/processed/`; run label-based EDA on training cycles only. | 22-28 Nov | Fixes 6-8 Dec |
| Sprint 2 - Train-guided cleaning and per-cycle feature extraction | Decide cleaning rules from training data and apply them to both sets; extract mean, standard deviation, minimum, maximum, and RMS per cycle. No feature selection. | 29 Nov-5 Dec | 9-11 Dec |
| Sprint 3 - Training-only preprocessing, feature selection, and model development | Fit scaler and select features using training data only; establish a baseline; evaluate Logistic Regression, Decision Tree, Random Forest, SVM, and XGBoost using cross-validation inside training data. Do not create a separate validation set. | 6-12 Dec | 12-16 Dec |
| Sprint 4 - Final test evaluation and delivery | Use the test set once for final evaluation, interpretation, and documentation. | 13-20 Dec | 17-20 Dec |

## Progress snapshot

| Sprint | Status | Completion |
|---|---|---:|
| Sprint 1 | Partially complete | In progress |
| Sprint 2 | Not started | 0% |
| Sprint 3 | Not started | 0% |
| Sprint 4 | Not started | 0% |

## Sprint 1 - Data understanding and structural checks (22-28 Nov; fixes 6-8 Dec)

**Status: Partially complete.** The all-data EDA remains a historical baseline and must not be treated as training-only evidence. The condition-grouped split is frozen, and training-only EDA is now complete. The sensor description rewrite and remaining documentation checks are still pending.

### Completed baseline work

- [x] Inventory and inspect the raw-data structure; raw files remain unchanged.
- [x] Describe the configured sensors and target labels.
- [x] Check expected file shapes, row alignment, and missing values across the dataset.
- [x] Report class counts and label combinations; inspect row ordering.
- [x] Run all-data descriptive, signal, correlation, target-relationship, stable-flag, and IQR EDA as a baseline.
- [x] Build the existing all-cycle EDA cache for 17 sensors (2,205 rows and 68 mean/std/min/max columns).
- [x] Execute both notebooks; their current outputs contain charts and tables inline, with zero error cells.
- [x] Document the verified findings from the baseline.

### Remaining Sprint 1 tasks

- [x] Identify contiguous runs from changes in cooler, valve, pump, and accumulator conditions.
- [x] Create a reproducible stratified train/test split by condition ID and save `dataset/processed/split_manifest.csv`; retain `run_id` for reference.
- [x] Re-run label-based EDA using training cycles only; reserve test data for Sprint 4.
- [ ] Rewrite the sensor description table with actual sensor meanings.
- [ ] Check whether the five groups reported with 240 IQR outliers refer to the same cycles; this has not been established.
- [x] Update project documentation to the audited status and corrected plan (2026-12-06).

### Verified baseline findings

- The raw folder contains 20 files totaling 530.5 MiB: 17 sensor files, `profile.txt`, `description.txt`, and `documentation.txt`. Sensor and profile rows align by position across 2,205 cycles.
- The structural checks reported no NaN or infinite values and no row-count or shape mismatches.
- Class counts: cooler 732/732/741 (largest/smallest ratio 1.012); valve 360/360/360/1125 (3.125); pump 1221/492/492 (2.482); accumulator 808/399/399/599 (2.025); stable 1449/756 (1.917).
- The four component targets have 144 unique label combinations. Adjacent-row changes were cooler 2, valve 144, pump 36, and accumulator 11, far below random-shuffle expectations.
- PS4 has 1,237 duplicate complete cycles and 1,238 constant cycles. PS3 has 26 constant columns; SE has 8.
- PS5 and PS6 per-cycle means have Pearson r = 0.999993. TS1-TS4 means have pairwise correlations from 0.9983 to 0.9997.
- CE and CP have Spearman correlations of 0.942 and 0.942 with cooler labels. TS1-TS4 have correlations from -0.929 to -0.936 with cooler labels. Selected accumulator relationships are weaker: PS2 -0.302 and PS1 -0.283.
- Stable-flag counts are 1,449 for stable=0 and 756 for stable=1. Documented means for stable=0 versus stable=1 were CE 31.427 vs 31.054, PS2 110.124 vs 107.953, EPS1 2509.781 vs 2468.156, and TS1 45.592 vs 45.104; these are descriptive comparisons only.
- The notebook's displayed IQR table reports 240 each for PS1_mean, PS2_mean, PS3_mean, FS1_mean, and SE_mean; 532 for PS4_mean; 10 for EPS1_mean; 5 for VS1_mean; 46 for PS2_max; and 3 for PS3_max. Whether the five sets of 240 refer to the same cycle identities has not been checked.
- Findings apply to a single experimental test rig; labels do not imply chronological failure progression.

## Known issues / to fix in Sprint 1

These issues were confirmed by inspecting the current notebooks, embedded outputs, source files, and report folders:

1. Label-based EDA currently uses all 2,205 cycles. In the EDA notebook, raw examples, class averages, sensor-target correlations, and stable-flag comparisons are computed against the full profile. Re-run those analyses on training cycles after the split.
2. The distribution observation says PS1 cycle means range from 0 to 180.9 bar. Its adjacent descriptive table reports a minimum of 155.391547 and a maximum of 180.922709 for PS1 means; the observation is inconsistent with that table.
3. The IQR prose groups five counts of 240 together. The table confirms each count is 240, but shared cycle identities were not checked. It also reports PS3_max=3, which the prose omits.
4. The sensor-description table uses a generic template such as "Records pressure in each 60-second cycle" rather than a specific meaning for each sensor.
5. The low-rate distribution figure has visibly overlapping subplot titles. The `plot_raw` and `plot_class_average` notebook helpers also accept a `filename` argument that is unused.
6. `src/sprint1_runner.py` is absent from the working tree and no notebook or current `src/` file imports it.
7. The PS4 duplicate and constant-cycle counts are confirmed, but their cause is not established in the checked material.
8. The data-understanding notebook now groups partitions and CV folds by the full four-label condition ID. The separate EDA notebook still needs to be restricted to training cycles.

## 2026-12-16 - Initial data audit and run-level split (superseded)

At this stage the plan had moved from cycle splitting to contiguous-run splitting. The later audit found that recurring condition combinations still crossed partitions, so condition IDs now define the groups; see the subsequent corrections below.

- Updated `notebooks/01_Data_Understanding.ipynb` to load through the existing `src` modules, validate all 17 sensor files and `profile.txt`, report shape/missing-value checks, show valve and stability counts, audit duplicate and constant sensor cycles, identify contiguous condition runs, and save a stratified grouped split. Removed the accidental stop marker and exploratory plotting/EDA content so this notebook stays within Sections 1-3 of the guide.
- Kept the project path configuration and validated data loaders because they already support the audit. Raw files were read only.
- Executed the notebook top to bottom with Python 3.14.4. All six code cells completed without errors. All 18 expected data files passed shape and missing-value checks; all sensor arrays had zero NaN and infinity values.
- Verified valve counts: 100=1,125; 90=360; 80=360; 73=360. Stability counts: 0=1,449 and 1=756. The stability-by-valve table shows all 756 `stable=1` cycles are in valve class 100.
- Found 194 contiguous runs across 144 unique condition combinations (run sizes: median 10, minimum 1, maximum 210). Some condition combinations recur in separate row blocks; the split keeps each contiguous run intact.
- The initial run-only split on the notebook currently found on disk contained 1,969 train cycles and 236 test cycles and shared no contiguous run. It was superseded by the condition-level split documented below because 16 full condition combinations still crossed those partitions.
- Next: update `02_EDA.ipynb` to use training rows only, then continue with the guide's remaining Sprint 1 checks. Do not use the held-out test rows for EDA-driven decisions.

## 2026-12-16 - Condition-level grouping and environment check (superseded split)

- On inspection, the exact notebook path had reverted to a `run_id` split and the manifest had no `condition_id`; that run-only file had 1,969 train / 236 test and split **16 condition combinations** across partitions.
- Confirmed the environment explains the other reported `StratifiedGroupKFold` result: identical profile, condition IDs, seed 42 and code gave 1,970 train / 235 test under Anaconda Python 3.13.9 / scikit-learn 1.7.2, and 1,764 / 441 under Python 3.14.4 / scikit-learn 1.8.0. Thus those figures came from distinct sklearn versions as well as the stale run-only notebook/manifest seen on disk.
- Updated `notebooks/01_Data_Understanding.ipynb` to assign `condition_id` to the 144 unique `(cooler, valve, pump, accumulator)` combinations and use it for the outer split. Kept `run_id` in the manifest for reference. The notebook explicitly encodes valve labels as 100→0, 90→1, 80→2, 73→3.
- Added `VALVE_CLASSES = (100, 90, 80, 73)` in `src/config.py` and updated `src/data_loading.py::load_split()` to use this same encoding and group CV by `condition_id`. It raises an error if a condition ID crosses train/test or a CV fit/validation boundary, or if any train, test, CV fit, or CV validation partition lacks one of the four valve classes.
- Executed the notebook top to bottom, copied the executed output over the exact requested notebook, then reopened that file and verified the saved source, outputs, and manifest. All six code cells passed. All five CV fit and validation folds contained the four encoded classes. This initial sklearn-generated condition-level split was superseded by the frozen count-balanced split below. `run_id` remains in the manifest for reference.
- Verified data-quality results: zero missing and infinite sensor values; PS4 has 1,237 duplicate complete cycles and 1,238 constant cycles; PS3 has 26 constant time columns and SE has 8. Other sensors have zero duplicate complete cycles, constant cycles, and constant columns.
- Confounder note: all 756 `stable=1` cycles have `valve=100`. Keep all cycles in the main analysis and never use `stable` as a feature; plan a stable-cycles-only sensitivity analysis later.
- Updated `docs/Hydraulic_Project_Technical_Guide.md` to make condition ID the required grouping key for both splitting and CV, and to document the assertions and observed run/condition counts.
- Next: restrict `02_EDA.ipynb` to training rows before beginning EDA. Do not use test rows for EDA-driven decisions.

## 2026-12-16 - Freeze a count-balanced split and CV folds

- Pinned `requirements.txt` to the versions in Anaconda Python 3.13.9, including NumPy 2.3.5, pandas 2.3.3, SciPy 1.16.3, and scikit-learn 1.7.2. The notebook was executed with the Anaconda kernel.
- Changed `notebooks/01_Data_Understanding.ipynb` so an existing `split_manifest.csv` is loaded and validated without writing to it. First-time creation uses complete condition groups and a count-only optimizer for cycle total, valve classes, and stable flags; it does not use model scores. `src/data_loading.py::load_split()` reads the saved `partition` and `cv_fold` fields and validates them without recomputing the split or folds.
- The frozen manifest contains 1,762 train cycles and 443 test cycles (20.1%). Test valve proportions are 52.60% optimal and 15.80% in each degraded class; full-data proportions are 51.02% and 16.33% per degraded class. Train proportions are 50.62% optimal and 16.46% per degraded class.
- Stability counts are train: 1,109 stable / 653 `stable=1`; test: 340 stable / 103 `stable=1`. The 103 test unstable cycles are below the proportional target of about 151, but both partitions contain `stable=1` while cycle and valve proportions remain close to target.
- A trial that weighted stable-count matching much more heavily selected 663 test cycles and raised the test Optimal share to 68.3%. That trade-off was worse, so the frozen choice keeps test size and valve proportions close and accepts a lower stable=1 share.
- Saved five fixed CV validation folds in `cv_fold`, all grouped by condition ID and all containing all four valve classes. Fold sizes are 235, 390, 345, 391, and 401 cycles; whole-condition grouping limits equal fold sizing.
- Executed the exact notebook twice with Anaconda. Reopened the final notebook at `notebooks/01_Data_Understanding.ipynb`; all six code cells have outputs and no errors. The manifest SHA-256 was identical before and after both runs: `858C3B97EB9A404C1C32D0D80402CFB5E89572AB4078946C4BCD5695B79AE558`.
- No cycles were removed and `stable` was not used as a feature. Next: adapt the separate EDA notebook to training rows only; later run the stable-cycles-only sensitivity analysis.

Figures and tables are shown in notebook cell outputs. The checked `reports/figures/` and `reports/results/` folders contain only `.gitkeep` files; no PNG or result CSV files remain there. The current all-cycle Parquet summary is retained as an EDA cache and is not the Sprint 2 feature dataset.

## Working principles

- Keep `dataset/raw` unchanged.
- Do not use the test set for EDA-driven decisions, cleaning, feature selection, scaling, or training; evaluate on it once in Sprint 4.
- The existing per-cycle summary is an all-cycle EDA cache, not a training feature set.
- Condition labels describe test-rig settings/states, not a failure timeline.
- The `stable` flag is audit-only. Do not drop cycles or use it as a feature; assess stable cycles separately in a later sensitivity analysis because all `stable=1` rows have `valve=100`.
- Review fields are for the student to complete at sprint review.

## Sprint 2 - Train-guided cleaning and feature extraction (29 Nov-5 Dec; compressed 9-11 Dec)

**Status: Not started.** Decide cleaning rules using training data, apply them consistently to train and test, and extract per-cycle mean, standard deviation, minimum, maximum, and RMS. Do not perform feature selection in this sprint.

### Sprint review

- Sprint review:
- What went well:
- What was difficult:
- Student reflection:

## Sprint 3 - Preprocessing, feature selection, and model development (6-12 Dec; compressed 12-16 Dec)

**Status: Not started.** Fit preprocessing on training data only; select features using training data only; establish a baseline and evaluate Logistic Regression, Decision Tree, Random Forest, SVM, and XGBoost with cross-validation inside the training set. Do not create a separate validation set.

### Sprint review

- Sprint review:
- What went well:
- What was difficult:
- Student reflection:

## Sprint 4 - Final test evaluation, interpretation, and delivery (13-20 Dec; compressed 17-20 Dec)

**Status: Not started.** Use the held-out test set once for final evaluation, then interpret results and complete documentation.

### Sprint review

- Sprint review:
- What went well:
- What was difficult:
- Student reflection:

## Progress log

| Date | Work | Result |
|---|---|---|
| 2026-11-22 | Sprint 1 data understanding and EDA | All-data structural checks and exploratory findings recorded; reports produced. |
| 2026-12-06 | Audit current project state and update documentation | Confirmed both notebooks have inline chart/table outputs and zero error cells; report folders contain only `.gitkeep`; no split folder or split implementation exists; all-data EDA, PS1 observation mismatch, IQR counts, generic sensor descriptions, plot-title overlap, unused plot arguments, and Sprint 1 work still outstanding were documented. Updated these docs to the corrected plan and partially complete status. No code, notebooks, or data were changed. |
| 2026-12-16 | Complete data-understanding audit and initial split by run (superseded) | The on-disk notebook had a 1,969/236 run-level split and 16 condition combinations across partitions. Raw file shapes, labels, and sensor quality were audited; raw files were not modified. |
| 2026-12-16 | Initial condition-level split and confounder note (superseded) | Compared same-code grouped splits: Anaconda scikit-learn 1.7.2 yielded 1,970/235 and scikit-learn 1.8.0 yielded 1,764/441. The exact notebook/manifest later found on disk still had the run-only 1,969/236 split. |
| 2026-12-16 | Freeze balanced split and CV folds | Pinned dependencies, generated a label/count-balanced condition-group manifest, added fixed `cv_fold` assignments, executed the notebook twice in Anaconda, and verified the exact saved notebook and identical manifest SHA-256. Final split: 1,762/443; no condition overlap; all CV folds cover every class. |

## 2026-12-16 - Training-only EDA completed

- Replaced the stale all-data workflow in `notebooks/02_EDA.ipynb` with training-only analysis using `load_split()` and the frozen manifest. It uses the 1,762 training cycles only for every chart, statistic, and conclusion; the 443 test cycles are held out. Only the 14 configured physical sensors are used. The notebook does not create modeling features, train a model, remove cycles, or modify `dataset/raw/` or `split_manifest.csv`.
- Added reusable selected-row analysis helpers in `src/eda.py` for signal medians and quartile bands, per-second means, standardized differences, exact condition matching, selected-cycle summaries, and constant-cycle audit. Displayed 11 figures inline in notebook outputs and wrote the train-only PS4 constant-cycle listing to `reports/results/eda_train_ps4_constant_cycles.csv`.
- Executed all 10 code cells with `C:\Users\o3995\anaconda3\python.exe`, reopened the exact saved notebook, and verified 10 completed code cells, 11 inline figure outputs, and zero execution errors.
- Training class counts: valve 100=892 (stable=0:239, stable=1:653); 90=290; 80=290; 73=290. All `stable=1` training cycles are in valve 100, so stability is retained as an audit-only confounder. The stable=0 sensitivity subset contains 1,109 training cycles, including 239 valve-100 and 290 valve-90 cycles.
- In per-second O100-vs-90 comparisons, PS2 has its largest absolute standardized difference at second 10 (Cohen's d=5.412), followed by PS1 at second 10 (2.567) and PS3 at second 10 (1.225). Prefix averages are sensor-specific: PS1 has |d|=0.483 in the first 5 seconds; PS2 has |d|=3.968 and PS3 |d|=0.976 over the first 10 seconds; FS1 is strongest among the listed sensors over 20, 40, and 60 seconds (|d|=0.566, 0.497, and 0.513). These standardized effects are sensitive to small within-class variation and are not proof that individual cycles separate cleanly.
- Exact matching on cooler, pump, and accumulator included 20 strata (859 valve-100 and 200 valve-90 cycles). Average absolute per-second effects declined from pooled to matched comparisons for PS3 (0.440 to 0.195) and FS1 (0.459 to 0.118); they were very small for PS5/PS6 and temperature sensors. The adjustment therefore changes the pooled picture; valve associations should not be interpreted without the condition context. In the stable=0 check, 10-second prefix |d| remained large for PS2 (3.241) and moderate for PS3 (0.841), with the same small-variance caution.
- PS4 is exactly constant at zero in 1,132/1,762 training cycles. Constant rates vary more by cooler condition (0% for cooler=100; 79.4% for cooler=3; 89.8% for cooler=20) than by valve class (61.7%-69.3%). Keep PS4 for now; the finding warrants checking sensor/rig documentation, but does not alone establish a sensor fault.
- Training IQR flags were most frequent for PS3_mean (620/1,762; 35.2%) and PS4_mean (391/1,762; 22.2%); no points were removed. Cycle-mean correlations were highest for PS5/PS6 (r=1.000), TS1/TS3 (0.9996), and TS1/TS2 (0.9992), indicating strong redundancy.
- Next: review sensor meanings and PS4's zero traces against rig documentation, then proceed to train-guided cleaning and prefix-based feature extraction. Preserve all cycles and the held-out test set; retain stable=0 as a sensitivity analysis rather than a feature or exclusion rule.

## 2026-12-16 - EDA timing and shortcut-risk clarification

- Corrected the PS1 interpretation in `notebooks/02_EDA.ipynb`: its largest per-second Optimal-versus-Small-delay effect is at second 10 (|d|=2.57), but its first-10-second prefix effect is only |d|=0.08 because the signed per-second effects reverse (+0.47 at second 9; -2.57 at second 10) and partly cancel in the cumulative mean. Later temporal summaries should preserve window-specific information; no features were created in this step.
- Added native-rate median/IQR zoom figures for PS1, PS2, PS3, FS1, and EPS1 from seconds 8-13, with markers at 9, 10, and 11 seconds, for all training cycles and for all four classes within the 20 cooler/pump/accumulator settings shared by the classes. The matched subset has 859 valve-100 cycles and 200 cycles per other valve class. The figures show brief, differently timed pressure, flow, and power signal changes around 9-11 seconds; they do not verify a physical switching event.
- Added signed one-second effects for seconds 9-12. Pooled FS1 d is -0.225, 0.064, -0.902, and 0.544; matched FS1 d is -0.059, 0.252, -1.109, and -0.182. These are descriptive values immediately around the 10-second checkpoint; the predefined checkpoint schedule is unchanged.
- Added the shortcut-risk comparison: pooled-to-matched mean absolute per-second effects are PS5 0.318 to 0.014, PS6 0.318 to 0.011, FS2 0.382 to 0.004, TS1 0.325 to 0.014, TS2 0.306 to 0.027, TS3 0.327 to 0.011, and TS4 0.320 to 0.026. This large reduction is consistent with cooler/pump/accumulator confounding. Keep all sensors for now; plan an all-physical-sensors versus without-PS5/PS6/FS2/TS1-TS4 ablation during modeling.
- Clarified that the 620 PS3_mean IQR flags (35.2% of training cycles) may reflect distinct operating regimes and should not be treated as erroneous readings before checking conditions. No outliers or sensors were removed.
- Re-executed the notebook with the `anaconda-base` kernel, verified its output reports `C:\Users\o3995\anaconda3\python.exe`, reopened `notebooks/02_EDA.ipynb`, and confirmed 13 completed code cells, 13 inline figures, and zero cell errors. Raw data and `split_manifest.csv` were not modified.
- Next: keep the planned sensor ablation for model development, use time-local/windowed summaries to retain short opposing effects, and review PS4/PS3 behavior against operating-condition and sensor documentation before any cleaning decisions.


## 2026-12-16 - Restore EDA text encoding and clarify timing order

- Repaired corrupted minus signs, ranges, and apostrophes in notebook captions, findings, and figure titles; the notebook is saved as UTF-8. Checked signed numbers against the executed training-only outputs (for example, PS1 d is +0.465 at second 9 and -2.567 at second 10). The master report contained no encoding damage when scanned.
- Updated the matched-condition zoom interpretation: PS2 and PS3 medians rise in severity order (100, 90, 80, 73) between about 9.3 and 9.8 seconds. The same order is visible in PS1 as a fall and EPS1 as a decline; FS1 pulse onset follows the order, with the 100 and 90 traces close together. These are class-related timing shifts in recorded signals, not verified valve-switching events.
- Added the timing-order observation to the final notebook findings and noted that a time-of-sharpest-rise summary is a candidate for later feature engineering. No analysis code, raw data, or split manifest was changed.


## 2026-12-16 - Keep project charts inline

- Removed all 12 image-writing calls from `notebooks/02_EDA.ipynb`; the zoom plotting helper was called twice, accounting for 13 generated PNG files. Removed the unused figures-path import, directory creation, and zoom helper filename arguments. Every plot still calls `plt.show()` and is rendered inline.
- Confirmed all 13 existing `eda_*.png` images were generated by the notebook: each filename corresponded to a `savefig` call or one of the two zoom-helper calls. Those generated PNGs were deleted; `reports/figures/.gitkeep` remains. The PS4 CSV in `reports/results/` was left unchanged.
- Updated the README and technical guide so the inline-only chart rule applies to future notebooks. The configured `FIGURES_DIR` path remains in `src/config.py`; it does not create or write files.
- Re-ran `notebooks/02_EDA.ipynb` in place with the Anaconda kernel and verified 13 executed code cells, 13 inline image outputs, and zero errors. The figures folder contains only `.gitkeep`; the PS4 CSV SHA-256 is unchanged, and the split manifest remains at SHA-256 `858c3b97eb9a404c1c32d0d80402cfb5e89572ab4078946c4bcd5695b79ae558`.


## 2026-12-16 - Notebook cleanup and frozen split verification

- Simplified `notebooks/01_Data_Understanding.ipynb` to raw file/profile shape checks, sampling rates, missing/duplicate/constant audits, valve/stability counts, run identification, and read-only validation of the existing split manifest. It no longer imports or calls a split builder. In Anaconda, all 5 code cells ran with no errors; the manifest check confirmed 1,762 train / 443 test cycles, 194 runs, no run overlap, and all four valve classes in each partition. The manifest SHA-256 remains `858c3b97eb9a404c1c32d0d80402cfb5e89572ab4078946c4bcd5695b79ae558`.
- Simplified `notebooks/02_EDA.ipynb`: removed the duplicate shortcut table/note, all-cycle zoom, and both stable=0 plots; kept the stable=0 prefix table and note, matched-condition zoom, and primary findings. Limited the PS4 listing to 8 cycles and the outlier/correlation tables to 10 rows. Replaced the hard-coded match-count print with computed coverage. In Anaconda, all 12 code cells ran with no errors and 10 chart outputs remain inline. Key values are unchanged: PS2 |d|=5.412 at second 10; PS4 is constant at zero in 1,132 of 1,762 training cycles.
- Removed unreferenced helpers after searching project callers: `build_split_manifest` and `load_all_low_rate_sensors` from `src/data_loading.py`; `compute_cycle_summary`, `check_label_combinations`, and `row_order_check` plus their cache-only imports/constants from `src/eda.py`; and the unused `src/utils.py` module. Updated the README and technical-guide structure/workflow to match.
- The PS4 CSV SHA-256 is unchanged (`c9d7ace525a6f93a2fad7c4eca704926e7b3f67be38ce905336b390944adbae0`); raw data were not modified. No separate executed notebook copies were created.
- Next: continue to feature engineering using the frozen training split; keep the test partition held out.
