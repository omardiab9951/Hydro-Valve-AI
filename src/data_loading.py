"""Safe, small data-loading utilities for the raw hydraulic-system dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (N_CYCLES, SPLITS_DIR, RAW_DIR, SENSORS,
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




def load_split():
    """Load the saved condition-grouped split and CV folds without recomputing.

    Every condition_id stays in one partition and one saved validation fold.
    The returned train/test indices refer to rows in the full manifest; CV
    indices refer to rows within the training partition.
    """
    manifest = pd.read_csv(SPLITS_DIR / "split_manifest.csv")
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
