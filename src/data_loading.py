"""Safe, small data-loading utilities for the raw hydraulic-system dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (N_CYCLES, PROCESSED_DIR, RAW_DIR, SENSORS,
                     TARGET_COLUMNS, VALVE_CLASSES)


def load_profile() -> pd.DataFrame:
    """Load cycle-aligned condition labels with descriptive column names.

    Returns:
        A DataFrame of shape (2205, 5).
    Raises:
        ValueError: If profile.txt does not match the expected shape or has NaNs.
    """
    profile_path = RAW_DIR / "profile.txt"
    profile = pd.read_csv(profile_path, sep="\t", header=None, names=TARGET_COLUMNS)
    expected_shape = (N_CYCLES, len(TARGET_COLUMNS))
    if profile.shape != expected_shape:
        raise ValueError(f"profile.txt has shape {profile.shape}; expected {expected_shape}.")
    if profile.isna().any().any():
        raise ValueError("profile.txt contains missing values.")
    return profile


def load_sensor(name: str, dtype: str = "float32") -> np.ndarray:
    """Load one sensor file and validate its expected two-dimensional shape.

    High-frequency sensors are intentionally loaded only when requested. Do not
    call this function for all sensors at once because seven files are large.

    Args:
        name: Sensor key from ``config.SENSORS``, such as ``"TS1"`` or ``"PS2"``.
        dtype: Numeric NumPy dtype used to reduce memory use; float32 by default.

    Returns:
        A numeric array with one row per operating cycle.
    Raises:
        KeyError: If ``name`` is not a configured sensor.
        FileNotFoundError: If the corresponding raw file is absent.
        ValueError: If the data shape is unexpected or contains missing values.
    """
    if name not in SENSORS:
        raise KeyError(f"Unknown sensor {name!r}. Choose from: {', '.join(SENSORS)}")
    sensor_path = RAW_DIR / f"{name}.txt"
    if not sensor_path.is_file():
        raise FileNotFoundError(f"Sensor file not found: {sensor_path}")
    frame = pd.read_csv(sensor_path, sep="\t", header=None, dtype=dtype)
    expected_shape = (N_CYCLES, SENSORS[name]["samples_per_cycle"])
    if frame.shape != expected_shape:
        raise ValueError(f"{sensor_path.name} has shape {frame.shape}; expected {expected_shape}.")
    if frame.isna().any().any():
        raise ValueError(f"{sensor_path.name} contains missing values.")
    return frame.to_numpy(dtype=dtype, copy=False)


def load_all_low_rate_sensors() -> dict[str, np.ndarray]:
    """Load only 1 Hz sensors (60 samples/cycle) into a name-to-array mapping.

    Returns:
        Arrays for TS1--TS4, VS1, CE, CP, and SE. This is small enough for EDA.
    """
    low_rate_names = [name for name, meta in SENSORS.items() if meta["samples_per_cycle"] == 60]
    return {name: load_sensor(name) for name in low_rate_names}


def _inspect_file(path: Path, expected_columns: int) -> dict[str, object]:
    """Validate one raw file in chunks to keep peak memory low."""
    try:
        rows = 0
        cols: int | None = None
        nan_count = 0
        # Chunks prevent the ~100 Hz files from creating large temporary frames.
        for chunk in pd.read_csv(path, sep="\t", header=None, dtype="float32", chunksize=256):
            rows += len(chunk)
            cols = chunk.shape[1] if cols is None else cols
            if chunk.shape[1] != cols:
                raise ValueError("inconsistent column count between rows")
            nan_count += int(chunk.isna().sum().sum())
        cols = 0 if cols is None else cols
        ok = rows == N_CYCLES and cols == expected_columns and nan_count == 0
        return {"file": path.name, "rows": rows, "cols": cols,
                "size MiB": round(path.stat().st_size / 1024**2, 2),
                "NaN count": nan_count, "status": "OK" if ok else "FAIL"}
    except Exception as error:  # Keep validation summary useful when a file is corrupt.
        return {"file": path.name, "rows": np.nan, "cols": np.nan,
                "size MiB": round(path.stat().st_size / 1024**2, 2) if path.exists() else np.nan,
                "NaN count": np.nan, "status": f"FAIL: {error}"}


def validate_dataset() -> pd.DataFrame:
    """Validate all sensor and profile files and return a compact summary.

    The function reads one file at a time. It checks expected file presence,
    rows, columns, and missing values without retaining all sensor arrays.

    Returns:
        A DataFrame with file, rows, cols, size MiB, NaN count, and status.
    """
    expected = {"profile.txt": len(TARGET_COLUMNS)}
    expected.update({f"{name}.txt": meta["samples_per_cycle"] for name, meta in SENSORS.items()})
    records = []
    for filename, expected_columns in expected.items():
        path = RAW_DIR / filename
        if path.is_file():
            records.append(_inspect_file(path, expected_columns))
        else:
            records.append({"file": filename, "rows": np.nan, "cols": np.nan,
                            "size MiB": np.nan, "NaN count": np.nan,
                            "status": "FAIL: file not found"})
    return pd.DataFrame(records)


def build_split_manifest(profile: pd.DataFrame) -> pd.DataFrame:
    """Build one label-count-balanced split and fixed condition-grouped CV folds.

    This is for first-time manifest creation only. The notebook calls it only
    when the manifest does not exist; ``load_split`` always reads saved folds.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    condition_columns = ["cooler", "valve", "pump", "accumulator"]
    if len(profile) != N_CYCLES or profile[condition_columns + ["stable"]].isna().any().any():
        raise ValueError("Profile has an unexpected row count or missing label values.")

    condition_id = pd.MultiIndex.from_frame(profile[condition_columns]).factorize(sort=True)[0]
    if len(np.unique(condition_id)) != 144:
        raise ValueError(f"Expected 144 condition combinations; found {len(np.unique(condition_id))}.")
    y = profile["valve"].map({label: i for i, label in enumerate(VALVE_CLASSES)}).to_numpy()
    if pd.isna(y).any() or set(np.unique(y)) != set(range(4)):
        raise ValueError("Profile must contain all four configured valve classes.")

    rows = profile.assign(condition_id=condition_id, label=y)
    by_condition = rows.groupby("condition_id", sort=True).agg(
        cycles=("valve", "size"), label=("label", "first"), stable1=("stable", "sum"))
    n_groups = len(by_condition)
    target = np.r_[len(profile) * 0.2,
                   np.bincount(y, minlength=4) * 0.2,
                   (profile["stable"] == 1).sum() * 0.2]
    group_sizes = by_condition["cycles"].to_numpy()
    group_labels = by_condition["label"].to_numpy()
    counts = np.vstack([group_sizes,
                        *[(group_labels == label) * group_sizes for label in range(4)],
                        by_condition["stable1"].to_numpy()])
    n_metrics = len(target)
    matrix = np.block([[counts, -np.eye(n_metrics)], [-counts, -np.eye(n_metrics)]])
    objective = np.r_[np.zeros(n_groups), 1 / target]
    result = milp(
        objective,
        integrality=np.r_[np.ones(n_groups), np.zeros(n_metrics)],
        bounds=Bounds(np.zeros(n_groups + n_metrics),
                      np.r_[np.ones(n_groups), np.full(n_metrics, np.inf)]),
        constraints=LinearConstraint(matrix, -np.inf, np.r_[target, -target]),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success:
        raise RuntimeError(f"Could not balance condition groups: {result.message}")
    test_condition = result.x[:n_groups].round().astype(bool)
    test_ids = by_condition.index.to_numpy()[test_condition]
    test_idx = np.flatnonzero(np.isin(condition_id, test_ids))
    train_idx = np.flatnonzero(~np.isin(condition_id, test_ids))

    if not (profile.iloc[test_idx]["stable"] == 1).any() or not (profile.iloc[train_idx]["stable"] == 1).any():
        raise ValueError("stable=1 must be represented in both train and test.")
    if set(np.unique(y[test_idx])) != set(range(4)):
        raise ValueError("The condition-grouped test split is missing a valve class.")

    n_folds, n_classes = 5, len(VALVE_CLASSES)
    train_condition_ids = by_condition.index[~by_condition.index.isin(test_ids)].to_numpy()
    fold_groups = by_condition.loc[train_condition_ids]
    group_sizes = fold_groups["cycles"].to_numpy()
    group_labels = fold_groups["label"].to_numpy()
    fold_counts = np.vstack([group_sizes,
                             *[(group_labels == label) * group_sizes for label in range(n_classes)]])
    fold_targets = np.r_[len(train_idx) / n_folds,
                         np.bincount(y[train_idx], minlength=n_classes) / n_folds]
    n_groups, n_metrics = len(train_condition_ids), len(fold_targets)
    n_binary, n_variables = n_groups * n_folds, n_groups * n_folds + n_folds * n_metrics

    # Assign each whole condition to one validation fold, balancing only cycle and class counts.
    constraint_rows, constraint_limits = [], []
    assignment = np.zeros((n_groups, n_variables))
    for group in range(n_groups):
        assignment[group, np.arange(n_folds) * n_groups + group] = 1
    for fold in range(n_folds):
        for metric in range(n_metrics):
            row = np.zeros(n_variables)
            row[fold * n_groups:(fold + 1) * n_groups] = fold_counts[metric]
            row[n_binary + fold * n_metrics + metric] = -1
            constraint_rows.append(row); constraint_limits.append(fold_targets[metric])
            row = np.zeros(n_variables)
            row[fold * n_groups:(fold + 1) * n_groups] = -fold_counts[metric]
            row[n_binary + fold * n_metrics + metric] = -1
            constraint_rows.append(row); constraint_limits.append(-fold_targets[metric])
        for label in range(n_classes):
            row = np.zeros(n_variables)
            row[fold * n_groups:(fold + 1) * n_groups] = -(group_labels == label).astype(float)
            constraint_rows.append(row); constraint_limits.append(-1)

    fold_result = milp(
        np.r_[np.zeros(n_binary), np.tile(1 / fold_targets, n_folds)],
        integrality=np.r_[np.ones(n_binary), np.zeros(n_folds * n_metrics)],
        bounds=Bounds(np.zeros(n_variables),
                      np.r_[np.ones(n_binary), np.full(n_folds * n_metrics, np.inf)]),
        constraints=[
            LinearConstraint(assignment, np.ones(n_groups), np.ones(n_groups)),
            LinearConstraint(np.asarray(constraint_rows), -np.inf, np.asarray(constraint_limits)),
        ],
        options={"mip_rel_gap": 0.0},
    )
    if not fold_result.success:
        raise RuntimeError(f"Could not assign condition groups to CV folds: {fold_result.message}")
    assigned_fold = fold_result.x[:n_binary].reshape(n_folds, n_groups).argmax(axis=0)
    folds = np.full(len(profile), -1, dtype=np.int8)
    for group, condition in enumerate(train_condition_ids):
        folds[condition_id == condition] = assigned_fold[group]

    conditions = profile[condition_columns]
    run_id = conditions.ne(conditions.shift()).any(axis=1).cumsum().to_numpy()
    manifest = profile.copy()
    manifest.insert(0, "cycle", np.arange(len(profile)))
    manifest["run_id"] = run_id
    manifest["condition_id"] = condition_id
    manifest["partition"] = "train"
    manifest.loc[test_idx, "partition"] = "test"
    manifest["cv_fold"] = pd.array(np.where(folds < 0, pd.NA, folds), dtype="Int64")
    return manifest


def load_split():
    """Load the saved condition-grouped split and CV folds without recomputing.

    Every condition_id stays in one partition and one saved validation fold.
    The returned train/test indices refer to rows in the full manifest; CV
    indices refer to rows within the training partition.
    """
    manifest = pd.read_csv(PROCESSED_DIR / "split_manifest.csv")
    condition_columns = ["cooler", "valve", "pump", "accumulator"]
    required = {"cycle", "condition_id", "partition", "cv_fold", *condition_columns}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Split manifest is missing columns: {sorted(missing)}")
    required_values = ["cycle", *condition_columns, "condition_id", "partition"]
    if len(manifest) != N_CYCLES or manifest[required_values].isna().any().any():
        raise ValueError("Split manifest has an unexpected row count or missing required values.")
    if not np.array_equal(manifest["cycle"].to_numpy(), np.arange(N_CYCLES)):
        raise ValueError("Manifest cycle values must preserve original row order.")

    y = manifest["valve"].map({label: i for i, label in enumerate(VALVE_CLASSES)}).to_numpy()
    if pd.isna(y).any():
        raise ValueError("Split manifest contains an unknown valve label.")
    groups = manifest["condition_id"].to_numpy()
    if (manifest.groupby("condition_id")[condition_columns].nunique().to_numpy().max() != 1
            or manifest.groupby(condition_columns, dropna=False)["condition_id"].nunique().max() != 1):
        raise ValueError("condition_id must map one-to-one with the four condition labels.")
    train_idx = np.flatnonzero(manifest["partition"].eq("train"))
    test_idx = np.flatnonzero(manifest["partition"].eq("test"))
    if len(train_idx) + len(test_idx) != N_CYCLES:
        raise ValueError("Every manifest row must belong to train or test.")

    expected_classes = set(range(len(VALVE_CLASSES)))
    if set(manifest["partition"].unique()) != {"train", "test"}:
        raise ValueError("Manifest partition values must be exactly train and test.")
    train_folds = manifest.loc[train_idx, "cv_fold"]
    test_folds = manifest.loc[test_idx, "cv_fold"]
    if train_folds.isna().any() or not test_folds.isna().all():
        raise ValueError("cv_fold must be set for train rows and blank for test rows.")
    if set(train_folds.astype(int).unique()) != set(range(5)):
        raise ValueError("Training cv_fold values must be exactly 0 through 4.")
    if set(np.unique(y[train_idx])) != expected_classes or set(np.unique(y[test_idx])) != expected_classes:
        raise ValueError("All valve classes must appear in both train and test.")
    if np.intersect1d(groups[train_idx], groups[test_idx]).size:
        raise ValueError("A condition_id appears in both train and test.")

    fold_values = train_folds.astype(int).to_numpy()
    if manifest.iloc[train_idx].groupby("condition_id")["cv_fold"].nunique().max() != 1:
        raise ValueError("A condition_id appears in more than one CV validation fold.")
    cv = []
    for fold in range(5):
        val_idx = np.flatnonzero(fold_values == fold)
        fit_idx = np.flatnonzero(fold_values != fold)
        if np.intersect1d(groups[train_idx][fit_idx], groups[train_idx][val_idx]).size:
            raise ValueError("A condition_id appears in both fit and validation for a CV fold.")
        if set(np.unique(y[train_idx][fit_idx])) != expected_classes:
            raise ValueError("A CV fit fold is missing a valve class.")
        if set(np.unique(y[train_idx][val_idx])) != expected_classes:
            raise ValueError("A CV validation fold is missing a valve class.")
        cv.append((fit_idx, val_idx))

    y_tr, y_te = y[train_idx], y[test_idx]
    return y, train_idx, test_idx, y_tr, y_te, cv
