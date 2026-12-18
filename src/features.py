"""Prefix-only physical-sensor feature extraction for HydroSense AI."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import N_CYCLES, SENSORS
from .data_loading import load_sensor


FEATURE_SECONDS = (5, 10, 20, 40, 60)
WINDOW_SENSORS = ("PS1", "PS2", "PS3", "FS1")
PHYSICAL_SENSORS = tuple(
    name for name, meta in SENSORS.items()
    if meta["group"] in {"pressure", "flow", "motor power", "temperature", "vibration"}
)


def _features_from_prefix(name: str, values: np.ndarray, n_samples: int) -> dict[str, np.ndarray]:
    hz = SENSORS[name]["sampling_hz"]
    if values.ndim != 2 or values.shape[1] < n_samples:
        raise ValueError(f"{name} does not contain {n_samples} requested samples.")
    prefix = values[:, :n_samples]
    if not np.isfinite(prefix).all():
        raise ValueError(f"{name} contains a missing or infinite value in its {seconds}s prefix.")

    prefix64 = prefix.astype(np.float64, copy=False)
    mean = prefix64.mean(axis=1)
    features = {
        f"{name}_mean": mean,
        f"{name}_std": prefix64.std(axis=1),
        f"{name}_min": prefix.min(axis=1),
        f"{name}_max": prefix.max(axis=1),
        f"{name}_rms": np.sqrt(np.mean(np.square(prefix64), axis=1)),
    }

    if hz > 1:
        centered_time = (np.arange(n_samples, dtype=np.float64) / hz)
        centered_time -= centered_time.mean()
        slope = np.einsum("t,ct->c", centered_time, prefix64 - mean[:, None]) / np.dot(centered_time, centered_time)
        steps = np.diff(prefix, axis=1)
        step_index = np.abs(steps).argmax(axis=1)
        features.update({
            f"{name}_slope_per_s": slope,
            f"{name}_largest_abs_step": np.abs(steps).max(axis=1),
            f"{name}_largest_step_time_s": (step_index + 0.5) / hz,
        })

    if name in WINDOW_SENSORS:
        window_samples = 5 * hz
        complete_windows = n_samples // window_samples
        windows = prefix[:, :complete_windows * window_samples].reshape(len(prefix), complete_windows, window_samples)
        window_means = windows.mean(axis=2, dtype=np.float64) if complete_windows else np.empty((len(prefix), 0))
        for index, values_by_window in enumerate(window_means.T):
            start = index * 5
            features[f"{name}_window_{start}_{start + 5}s_mean"] = values_by_window
    return features


def sensor_prefix_features(name: str, values: np.ndarray, seconds: int) -> dict[str, np.ndarray]:
    """Summarize a single sensor after slicing it to the requested prefix."""
    if seconds not in FEATURE_SECONDS:
        raise ValueError(f"seconds must be selected from {FEATURE_SECONDS}.")
    return _features_from_prefix(name, values, seconds * SENSORS[name]["sampling_hz"])


def sensor_prefix_features_at_time(name: str, values: np.ndarray, seconds: float) -> dict[str, np.ndarray]:
    """Extract prefix features at a fractional second, using rounded sample counts."""
    if seconds <= 0:
        raise ValueError("seconds must be positive.")
    n_samples = round(seconds * SENSORS[name]["sampling_hz"])
    return _features_from_prefix(name, values, n_samples)


def extract_features(seconds_values=FEATURE_SECONDS) -> dict[int, pd.DataFrame]:
    """Extract prefix features for all 14 physical sensors, preserving cycle order.

    The output contains no labels or row identifiers. Only one raw sensor is
    loaded at a time; all requested horizons are calculated from its prefixes.
    """
    seconds_values = tuple(seconds_values)
    if not seconds_values or any(s not in FEATURE_SECONDS for s in seconds_values):
        raise ValueError(f"seconds_values must be selected from {FEATURE_SECONDS}.")
    columns = {seconds: {} for seconds in seconds_values}
    for name in PHYSICAL_SENSORS:
        values = load_sensor(name)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains a missing or infinite value.")
        expected = (N_CYCLES, SENSORS[name]["samples_per_cycle"])
        if values.shape != expected:
            raise ValueError(f"{name} has shape {values.shape}; expected {expected}.")
        for seconds in seconds_values:
            columns[seconds].update(sensor_prefix_features(name, values, seconds))

    return {seconds: pd.DataFrame(columns[seconds]) for seconds in seconds_values}


def extract_features_at_times(times, cycle_indices=None) -> dict[float, pd.DataFrame]:
    """Extract fractional-time prefixes for the requested cycles in given order."""
    times = tuple(float(time) for time in times)
    if not times or any(time <= 0 or time > 60 for time in times):
        raise ValueError("times must contain positive values no greater than 60 seconds.")
    cycle_indices = (np.arange(N_CYCLES) if cycle_indices is None
                     else np.asarray(cycle_indices, dtype=int))
    if cycle_indices.ndim != 1 or not len(cycle_indices) or cycle_indices.min() < 0 or cycle_indices.max() >= N_CYCLES:
        raise ValueError("cycle_indices must select at least one valid cycle.")
    columns = {time: {} for time in times}
    for name in PHYSICAL_SENSORS:
        values = load_sensor(name)[cycle_indices]
        if values.shape != (len(cycle_indices), SENSORS[name]["samples_per_cycle"]) or not np.isfinite(values).all():
            raise ValueError(f"{name} has an invalid shape or contains missing/infinite values.")
        for time in times:
            columns[time].update(sensor_prefix_features_at_time(name, values, time))
    return {time: pd.DataFrame(columns[time]) for time in times}
