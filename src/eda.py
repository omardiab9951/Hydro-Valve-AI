"""Memory-conscious, reusable helpers for Sprint 1 exploratory data analysis."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import N_CYCLES, PROCESSED_DIR, SENSORS, TARGET_COLUMNS, VALVE_CLASSES
from .data_loading import load_sensor


EDA_CACHE_PARQUET = PROCESSED_DIR / "eda_cycle_summary.parquet"
EDA_CACHE_CSV = PROCESSED_DIR / "eda_cycle_summary.csv"
PHYSICAL_SENSORS = tuple(name for name, meta in SENSORS.items()
                         if meta["group"] in {"pressure", "flow", "motor power", "temperature", "vibration"})


def _physical_sensor_names(sensor_names: Iterable[str] | None) -> list[str]:
    names = list(PHYSICAL_SENSORS if sensor_names is None else sensor_names)
    invalid = set(names) - set(PHYSICAL_SENSORS)
    if invalid:
        raise ValueError(f"EDA is restricted to physical sensors; invalid sensors: {sorted(invalid)}")
    return names


def signal_profiles(profile: pd.DataFrame, cycle_indices: Iterable[int],
                    sensor_names: Iterable[str] | None = None) -> dict[str, dict[int, dict[str, np.ndarray]]]:
    """Return per-class median and 25th/75th percentile signal traces for selected cycles.

    Pass training cycle indices to keep every profile statistic training-only.
    One sensor is loaded at a time. The returned arrays retain that sensor's
    original sampling rate.
    """
    rows = np.asarray(list(cycle_indices), dtype=int)
    if rows.size == 0 or rows.min() < 0 or rows.max() >= len(profile):
        raise ValueError("cycle_indices must select at least one valid profile row.")
    names = _physical_sensor_names(sensor_names)
    labels = profile.iloc[rows]["valve"].to_numpy()
    results: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    for name in names:
        values = load_sensor(name)[rows]
        by_class = {}
        for label in VALVE_CLASSES:
            class_values = values[labels == label]
            if len(class_values) == 0:
                raise ValueError(f"No selected cycles for valve class {label}.")
            q25, median, q75 = np.quantile(class_values, [0.25, 0.5, 0.75], axis=0)
            by_class[label] = {"q25": q25, "median": median, "q75": q75}
        results[name] = by_class
        del values
        gc.collect()
    return results


def per_second_means(cycle_indices: Iterable[int],
                     sensor_names: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    """Average each selected physical-sensor cycle within each of its 60 seconds."""
    rows = np.asarray(list(cycle_indices), dtype=int)
    if rows.size == 0:
        raise ValueError("cycle_indices must select at least one row.")
    result = {}
    for name in _physical_sensor_names(sensor_names):
        rate = SENSORS[name]["sampling_hz"]
        values = load_sensor(name)[rows]
        if values.shape[1] != 60 * rate:
            raise ValueError(f"{name} does not contain 60 seconds at {rate} Hz.")
        result[name] = values.reshape(len(rows), 60, rate).mean(axis=2, dtype=np.float64)
        del values
        gc.collect()
    return result


def standardized_mean_difference(values_a: np.ndarray, values_b: np.ndarray) -> np.ndarray:
    """Cohen's d per column for two sample-by-measurement arrays."""
    a, b = np.asarray(values_a, dtype=float), np.asarray(values_b, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or min(len(a), len(b)) < 2:
        raise ValueError("Both classes need at least two rows and the same measure columns.")
    pooled_var = ((len(a) - 1) * a.var(axis=0, ddof=1) +
                  (len(b) - 1) * b.var(axis=0, ddof=1)) / (len(a) + len(b) - 2)
    pooled_sd = np.sqrt(pooled_var)
    return np.divide(a.mean(axis=0) - b.mean(axis=0), pooled_sd,
                     out=np.full(a.shape[1], np.nan), where=pooled_sd > 0)


def condition_matched_effect(values: np.ndarray, labels: Iterable[int], metadata: pd.DataFrame,
                             group_columns: Iterable[str], class_a: int = 100,
                             class_b: int = 90) -> dict[str, object]:
    """Compute equal-stratum mean difference and within-stratum standardized effect.

    Only condition strata with at least two selected cycles from both classes
    contribute. Values may be a per-second matrix or prefix-summary matrix.
    """
    values = np.asarray(values, dtype=float)
    labels = np.asarray(list(labels))
    columns = list(group_columns)
    if values.ndim != 2 or len(values) != len(labels) or len(labels) != len(metadata):
        raise ValueError("values, labels, and metadata must align row by row.")
    missing = set(columns + ["valve"]) - set(metadata.columns)
    if missing:
        raise KeyError(f"Missing condition columns: {sorted(missing)}")

    differences, pooled_ss, pooled_df = [], np.zeros(values.shape[1]), 0
    cycles_a = cycles_b = 0
    for positions in metadata.groupby(columns, sort=True, dropna=False).indices.values():
        positions = np.asarray(positions, dtype=int)
        a = values[positions[labels[positions] == class_a]]
        b = values[positions[labels[positions] == class_b]]
        if len(a) < 2 or len(b) < 2:
            continue
        differences.append(a.mean(axis=0) - b.mean(axis=0))
        pooled_ss += (len(a) - 1) * a.var(axis=0, ddof=1) + (len(b) - 1) * b.var(axis=0, ddof=1)
        pooled_df += len(a) + len(b) - 2
        cycles_a += len(a); cycles_b += len(b)
    if not differences:
        raise ValueError("No condition strata contain both classes with at least two cycles each.")
    mean_difference = np.mean(differences, axis=0)
    pooled_sd = np.sqrt(pooled_ss / pooled_df)
    effect = np.divide(mean_difference, pooled_sd,
                       out=np.full(values.shape[1], np.nan), where=pooled_sd > 0)
    return {"effect": effect, "mean_difference": mean_difference,
            "matched_strata": len(differences), "cycles_a": cycles_a, "cycles_b": cycles_b}


def constant_cycle_audit(sensor: str, cycle_indices: Iterable[int], profile: pd.DataFrame,
                         grouping_columns: Iterable[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """List constant selected cycles and report their rates by label/condition.

    Values are calculated only for cycle_indices; no cycle is changed or removed.
    """
    if sensor not in PHYSICAL_SENSORS:
        raise ValueError(f"{sensor} is not a configured physical sensor.")
    rows = np.asarray(list(cycle_indices), dtype=int)
    if rows.size == 0:
        raise ValueError("cycle_indices must select at least one row.")
    values = load_sensor(sensor)[rows]
    constant = np.ptp(values, axis=1) == 0
    selected = profile.iloc[rows].reset_index(drop=True)
    cycle_table = selected.loc[constant].copy()
    cycle_table.insert(0, "cycle", rows[constant])
    cycle_table["constant_value"] = values[constant, 0]

    columns = list(grouping_columns or TARGET_COLUMNS)
    records = []
    for column in columns:
        summary = (selected.assign(constant=constant).groupby(column, dropna=False)["constant"]
                   .agg(cycles="size", constant_cycles="sum").reset_index())
        summary["constant_percent"] = 100 * summary["constant_cycles"] / summary["cycles"]
        summary.insert(0, "label", column)
        summary = summary.rename(columns={column: "value"})
        records.extend(summary.to_dict("records"))
    del values
    gc.collect()
    return cycle_table, pd.DataFrame(records)


def training_cycle_summary(cycle_indices: Iterable[int], sensor_names: Iterable[str] | None = None,
                           stats: Iterable[str] = ("mean", "std", "min", "max")) -> pd.DataFrame:
    """Compute per-cycle sensor summaries after selecting the requested rows.

    This deliberately does not read the all-cycle EDA cache. Call it with the
    frozen training indices for training-only outlier and correlation checks.
    """
    rows = np.asarray(list(cycle_indices), dtype=int)
    if rows.size == 0:
        raise ValueError("cycle_indices must select at least one row.")
    requested_stats = tuple(stats)
    allowed = {"mean", "std", "min", "max"}
    if not set(requested_stats) <= allowed:
        raise ValueError(f"stats must be selected from {sorted(allowed)}")
    columns: dict[str, np.ndarray] = {"cycle": rows}
    for name in _physical_sensor_names(sensor_names):
        values = load_sensor(name)[rows]
        if "mean" in requested_stats:
            columns[f"{name}_mean"] = values.mean(axis=1, dtype=np.float64)
        if "std" in requested_stats:
            columns[f"{name}_std"] = values.std(axis=1, dtype=np.float64)
        if "min" in requested_stats:
            columns[f"{name}_min"] = values.min(axis=1)
        if "max" in requested_stats:
            columns[f"{name}_max"] = values.max(axis=1)
        del values
        gc.collect()
    return pd.DataFrame(columns)


def compute_cycle_summary(sensor_names: Iterable[str] | None = None) -> pd.DataFrame:
    """Compute per-cycle mean, std, min, and max for requested sensors.

    This is an **EDA-only cache**, not a Sprint 2 feature dataset. Each sensor is
    loaded as float32, summarized, and released before the next sensor is read.

    Args:
        sensor_names: Configured sensor names. ``None`` uses all 17 sensors.

    Returns:
        DataFrame with 2,205 rows and four summary columns per sensor.
    """
    names = list(SENSORS if sensor_names is None else sensor_names)
    unknown = set(names) - set(SENSORS)
    if unknown:
        raise KeyError(f"Unknown sensor names: {sorted(unknown)}")

    # Reuse only the complete all-sensor cache. Partial requests are computed fresh.
    if set(names) == set(SENSORS):
        for cache_path in (EDA_CACHE_PARQUET, EDA_CACHE_CSV):
            if cache_path.exists():
                cached = (pd.read_parquet(cache_path) if cache_path.suffix == ".parquet"
                          else pd.read_csv(cache_path))
                expected_columns = {f"{sensor}_{stat}" for sensor in SENSORS
                                    for stat in ("mean", "std", "min", "max")}
                if cached.shape[0] == N_CYCLES and expected_columns.issubset(cached.columns):
                    return cached

    summary: dict[str, np.ndarray] = {}
    for name in names:
        values = load_sensor(name, dtype="float32")
        summary[f"{name}_mean"] = values.mean(axis=1, dtype=np.float64)
        summary[f"{name}_std"] = values.std(axis=1, dtype=np.float64)
        summary[f"{name}_min"] = values.min(axis=1)
        summary[f"{name}_max"] = values.max(axis=1)
        del values
        gc.collect()

    result = pd.DataFrame(summary)
    if set(names) == set(SENSORS):
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        try:
            result.to_parquet(EDA_CACHE_PARQUET, index=False)
            if EDA_CACHE_CSV.exists():
                EDA_CACHE_CSV.unlink()
        except Exception:
            result.to_csv(EDA_CACHE_CSV, index=False)
    return result


def check_label_combinations(profile: pd.DataFrame) -> pd.DataFrame:
    """Count unique four-component condition combinations in profile labels.

    Args:
        profile: Loaded profile DataFrame with the configured target columns.

    Returns:
        Combination counts sorted from most to least frequent.
    """
    condition_columns = TARGET_COLUMNS[:4]
    return (profile.groupby(condition_columns, dropna=False).size().rename("count")
            .reset_index().sort_values("count", ascending=False, kind="stable")
            .reset_index(drop=True))


def row_order_check(profile: pd.DataFrame) -> pd.DataFrame:
    """Compare observed label changes to the expectation under random row order.

    For a randomly shuffled categorical variable, the expected probability that
    adjacent labels differ is ``1 - sum(p_i^2)``. Much fewer changes indicates
    condition-grouped row ordering rather than random ordering.

    Args:
        profile: Loaded profile DataFrame.

    Returns:
        One row per target with observed and random-order expected changes.
    """
    records = []
    transitions = len(profile) - 1
    for target in TARGET_COLUMNS[:4]:
        probabilities = profile[target].value_counts(normalize=True)
        expected_rate = 1 - float((probabilities ** 2).sum())
        observed_changes = int(profile[target].ne(profile[target].shift()).iloc[1:].sum())
        records.append({
            "target": target,
            "transitions": transitions,
            "observed_changes": observed_changes,
            "observed_change_rate": observed_changes / transitions,
            "expected_random_changes": transitions * expected_rate,
            "expected_random_change_rate": expected_rate,
            "ordering": "grouped" if observed_changes < transitions * expected_rate * 0.5 else "mixed",
        })
    return pd.DataFrame(records)


def count_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    """Count observations outside the 1.5 IQR fence for every numeric column.

    This reports potential outliers only. It neither removes nor alters values.

    Args:
        df: Numeric DataFrame to inspect.

    Returns:
        DataFrame with quartiles, fences, and outlier counts by column.
    """
    numeric = df.select_dtypes(include=np.number)
    records = []
    for column in numeric.columns:
        series = numeric[column].dropna()
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        records.append({"column": column, "q1": q1, "q3": q3, "iqr": iqr,
                        "lower_fence": lower, "upper_fence": upper,
                        "outlier_count": int(((series < lower) | (series > upper)).sum())})
    return pd.DataFrame(records)


def sensor_quality_checks(sensor_names: Iterable[str] | None = None) -> pd.DataFrame:
    """Inspect raw sensor quality one sensor at a time without modifying data.

    Reports NaN/inf counts, duplicated complete cycles, constant cycles/columns,
    and observed value bounds. Duplicate cycles use row-byte hashing for a compact
    exact comparison after loading one sensor.

    Args:
        sensor_names: Configured sensors to check; ``None`` checks all sensors.

    Returns:
        One quality-summary row per sensor.
    """
    names = list(SENSORS if sensor_names is None else sensor_names)
    records = []
    for name in names:
        values = load_sensor(name, dtype="float32")
        row_hashes = pd.util.hash_pandas_object(pd.DataFrame(values), index=False).to_numpy()
        records.append({
            "sensor": name,
            "NaN_count": int(np.isnan(values).sum()),
            "inf_count": int(np.isinf(values).sum()),
            "duplicate_full_cycles": int(len(row_hashes) - len(np.unique(row_hashes))),
            "constant_cycles": int(np.count_nonzero(np.ptp(values, axis=1) == 0)),
            "constant_columns": int(np.count_nonzero(np.ptp(values, axis=0) == 0)),
            "observed_min": float(values.min()),
            "observed_max": float(values.max()),
        })
        del values, row_hashes
        gc.collect()
    return pd.DataFrame(records)
