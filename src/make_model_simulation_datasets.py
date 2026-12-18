"""Create four 20-row, unlabeled input datasets for model simulation."""

from pathlib import Path
import shutil
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR, TESTING_DIR
from src.data_loading import load_split
from src.policies import EVIDENCE_SENSORS, evidence_features, load_change_bins

OUT = ROOT / "dataset" / "model_simulation"
SAMPLE_COUNT = 20
RNG = np.random.default_rng(42)

_, _, test_idx, _, _, _ = load_split()
selected = np.sort(RNG.choice(len(test_idx), size=SAMPLE_COUNT, replace=False))
sample_ids = pd.Series(np.arange(1, SAMPLE_COUNT + 1), name="sample_id")

def write_dataset(folder_name, table):
    folder = OUT / folder_name
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    table.to_csv(folder / "simulation.csv", index=False)

def classifier_inputs(horizons, filename_for_horizon):
    result = pd.DataFrame({"sample_id": sample_ids})
    for seconds in horizons:
        frame = pd.read_csv(TESTING_DIR / filename_for_horizon(seconds)).iloc[selected].reset_index(drop=True)
        result = pd.concat([result, frame.add_prefix(f"{seconds:g}s__")], axis=1)
    return result

main_times = [5, 10, 20, 40, 60]
extra_times = [9.0, 9.2, 9.4, 9.6, 9.8, 10.0]
write_dataset("logreg_classifiers", classifier_inputs(main_times, lambda t: f"features_{t:g}s.csv"))
write_dataset("logreg_extra_posttest", classifier_inputs(
    extra_times, lambda t: f"features_extra_posttest_{t:.1f}s_test.csv"))

bin_ranges = load_change_bins(test_idx[selected])

def policy_inputs(folder_name, policy_filename, classifier_filename, times, extra=False):
    policy = joblib.load(MODELS_DIR / policy_filename)
    classifier = joblib.load(MODELS_DIR / classifier_filename)
    if extra:
        probabilities = np.stack([
            classifier["models"][t].predict_proba(pd.read_csv(
                TESTING_DIR / f"features_extra_posttest_{t:.1f}s_test.csv").iloc[selected])
            for t in times
        ], axis=1)
    else:
        probabilities = classifier["test_probabilities"][selected]

    evidence = evidence_features(
        bin_ranges, np.arange(SAMPLE_COUNT), times,
        policy["final_policy_models"]["evidence_thresholds"],
    )
    table = pd.DataFrame({"sample_id": sample_ids})
    for ti, seconds in enumerate(times):
        for ci, valve in enumerate((100, 90, 80, 73)):
            table[f"p_{seconds:g}s_valve_{valve}"] = probabilities[:, ti, ci]
        for si, sensor in enumerate(EVIDENCE_SENSORS):
            table[f"{sensor}_big_change_count_{seconds:g}s"] = evidence[:, ti, si * 2]
            table[f"{sensor}_seconds_since_big_change_{seconds:g}s"] = evidence[:, ti, si * 2 + 1]
    write_dataset(folder_name, table)

policy_inputs("stopping_policies_main", "stopping_policies_main.joblib",
              "logreg_classifiers.joblib", main_times)
policy_inputs("stopping_policies_extra_posttest", "stopping_policies_extra_posttest.joblib",
              "logreg_extra_posttest.joblib", extra_times, extra=True)

readme = OUT / "README.md"
readme.write_text(
    "# Model simulation inputs\n\n"
    "Each model folder contains one unlabeled `simulation.csv` with 20 randomly selected held-out input rows. "
    "Classifier datasets contain horizon-prefixed feature columns; policy datasets contain per-horizon class "
    "probabilities and sensor-evidence inputs. These files are for inference simulation, not training or evaluation. "
    "The extra 9.0-10.0 second bundle is exploratory. Regenerate from the project root with `python src/make_model_simulation_datasets.py`.\n",
    encoding="utf-8",
)
print(f"Created four 20-row simulation datasets in {OUT}")
