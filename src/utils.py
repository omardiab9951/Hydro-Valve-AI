"""Small evaluation utilities used by later modeling notebooks."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, recall_score


_CLASS_NAMES = ("100", "90", "80", "73")


def metrics(y_true, y_pred) -> dict[str, float]:
    """Return macro-F1, per-valve-class recall, and degraded-to-optimal rate.

    Labels use 0=100, 1=90, 2=80, and 3=73. The degraded rate is the share
    of true nonzero labels predicted as class 0.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 1 or y_pred.shape != y_true.shape:
        raise ValueError("y_true and y_pred must be one-dimensional arrays of equal length.")
    if not np.isin(y_true, range(4)).all() or not np.isin(y_pred, range(4)).all():
        raise ValueError("Labels must be encoded as integers 0 through 3.")
    recalls = recall_score(y_true, y_pred, labels=range(4), average=None, zero_division=0)
    degraded = y_true != 0
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=range(4), average="macro", zero_division=0)),
        **{f"recall_{name}": float(value) for name, value in zip(_CLASS_NAMES, recalls)},
        "degraded_called_normal": float(np.mean(y_pred[degraded] == 0)) if degraded.any() else 0.0,
    }


def predictions_at(P, stops) -> np.ndarray:
    """Return each cycle's argmax class at the requested time indices.

    A scalar stop returns shape ``(cycles,)``; multiple stops return
    ``(cycles, stops)``. Stops are zero-based array indices.
    """
    P = np.asarray(P)
    if P.ndim != 3 or P.shape[0] == 0 or P.shape[1] == 0 or P.shape[2] != 4:
        raise ValueError("P must have shape (cycles, times, 4 classes).")
    scalar = np.isscalar(stops)
    indices = np.atleast_1d(stops)
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("stops must contain integer time indices.")
    indices = indices.astype(int, copy=False)
    if ((indices < 0) | (indices >= P.shape[1])).any():
        raise IndexError("A stop index is outside the time dimension of P.")
    predictions = P.argmax(axis=2)[:, indices]
    return predictions[:, 0] if scalar else predictions
