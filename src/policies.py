"""Cross-fitted early-stopping policy helpers for Logistic Regression outputs."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .config import RANDOM_STATE, SENSORS
from .data_loading import load_sensor
from .utils import metrics


EVIDENCE_SENSORS = ("PS1", "PS2", "PS3", "FS1")
BIN_SECONDS = 0.2
POLICY_NAMES = (
    "Full observation", "Fixed time", "Confidence threshold", "Cost-based",
    "Evidence-aware (proposed)", "Evidence ablation (no evidence)",
    "Confidence + quiet evidence (no learned benefit)",
)


def load_change_bins(cycle_indices, bin_seconds: float = BIN_SECONDS) -> dict[str, np.ndarray]:
    """Load only requested cycles and return per-bin max-minus-min evidence."""
    cycle_indices = np.asarray(cycle_indices, dtype=int)
    ranges = {}
    for sensor in EVIDENCE_SENSORS:
        hz = SENSORS[sensor]["sampling_hz"]
        samples_per_bin = round(bin_seconds * hz)
        values = load_sensor(sensor)[cycle_indices]
        n_bins = values.shape[1] // samples_per_bin
        binned = values[:, :n_bins * samples_per_bin].reshape(len(values), n_bins, samples_per_bin)
        ranges[sensor] = binned.max(axis=2) - binned.min(axis=2)
    return ranges


def fit_evidence_thresholds(bin_ranges, fit_rows, quantile: float = 0.90) -> dict[str, float]:
    """Learn sensor-specific big-change cutoffs from training rows only."""
    return {sensor: float(np.quantile(values[fit_rows], quantile))
            for sensor, values in bin_ranges.items()}


def evidence_features(bin_ranges, rows, times, thresholds,
                      bin_seconds: float = BIN_SECONDS) -> np.ndarray:
    """Return per-time big-bin counts and seconds since the latest big bin."""
    rows = np.asarray(rows, dtype=int)
    result = np.zeros((len(rows), len(times), len(EVIDENCE_SENSORS) * 2), dtype=np.float32)
    for sensor_index, sensor in enumerate(EVIDENCE_SENSORS):
        ranges = bin_ranges[sensor][rows]
        flags = ranges > thresholds[sensor]
        for time_index, seconds in enumerate(times):
            n_bins = min(round(seconds / bin_seconds), flags.shape[1])
            seen = flags[:, :n_bins]
            counts = seen.sum(axis=1)
            bin_ends = (np.arange(n_bins) + 1) * bin_seconds
            last_end = np.where(seen, bin_ends, -np.inf).max(axis=1) if n_bins else np.full(len(rows), -np.inf)
            age = np.where(counts > 0, np.maximum(0, seconds - last_end), seconds)
            result[:, time_index, 2 * sensor_index] = counts
            result[:, time_index, 2 * sensor_index + 1] = age
    return result


def _confidence_bins(confidence: np.ndarray) -> tuple[np.ndarray, int]:
    edges = np.unique(np.quantile(confidence.ravel(), [0.2, 0.4, 0.6, 0.8]))
    return edges, len(edges) + 1


def fit_cost_model(probabilities: np.ndarray) -> dict[str, object]:
    """Fit confidence-bin transitions to every later time and later-bin error risks."""
    confidence = probabilities.max(axis=2)
    edges, n_bins = _confidence_bins(confidence)
    states = np.searchsorted(edges, confidence, side="right")
    n_times = probabilities.shape[1]
    transitions = np.empty((n_times, n_times, n_bins, n_bins), dtype=float)
    later_risk = np.empty((n_times, n_bins), dtype=float)
    later_risk[:] = np.nan

    for later in range(n_times):
        later_risk[later] = np.mean(1 - confidence[:, later])
        for state in range(n_bins):
            selected = states[:, later] == state
            if selected.any():
                later_risk[later, state] = np.mean(1 - confidence[selected, later])

    for now in range(n_times):
        for later in range(n_times):
            if later <= now:
                continue
            counts = np.ones((n_bins, n_bins), dtype=float)
            for before, after in zip(states[:, now], states[:, later]):
                counts[before, after] += 1
            transitions[now, later] = counts / counts.sum(axis=1, keepdims=True)
    return {"edges": edges, "transitions": transitions, "later_risk": later_risk}


def cost_expected_future_errors(probabilities: np.ndarray, model: dict[str, object],
                                times: list[float]) -> np.ndarray:
    """Return expected error at every later checkpoint for each row and stop time."""
    confidence = probabilities.max(axis=2)
    states = np.searchsorted(model["edges"], confidence, side="right")
    n_rows, n_times, _ = probabilities.shape
    future = np.full((n_rows, n_times, n_times), np.nan, dtype=float)
    for now in range(n_times - 1):
        for later in range(now + 1, n_times):
            transition = model["transitions"][now, later]
            risk = model["later_risk"][later]
            future[:, now, later] = transition[states[:, now]] @ risk
    return future


def _policy_features(probabilities, times, evidence=None) -> np.ndarray:
    p = probabilities[:, :-1, :]
    sorted_p = np.sort(p, axis=2)
    confidence = sorted_p[:, :, -1]
    margin = confidence - sorted_p[:, :, -2]
    time_feature = np.broadcast_to(np.asarray(times[:-1], dtype=float), confidence.shape)[..., None]
    parts = [time_feature, p, confidence[..., None], margin[..., None]]
    if evidence is not None:
        parts.append(evidence[:, :-1, :])
    return np.concatenate(parts, axis=2)


def _benefit_targets(probabilities, labels) -> np.ndarray:
    errors = probabilities.argmax(axis=2) != np.asarray(labels)[:, None]
    return errors[:, :-1].astype(float) - errors[:, -1, None].astype(float)


def _new_benefit_regressor() -> RandomForestRegressor:
    # Fixed settings: this auxiliary regressor is not tuned on validation or test results.
    return RandomForestRegressor(n_estimators=120, min_samples_leaf=10,
                                 random_state=RANDOM_STATE, n_jobs=-1)


def crossfit_policy_models(probabilities, labels, bin_ranges, times, folds):
    """Cross-fit evidence cutoffs, cost transitions, and both benefit regressors."""
    n_rows, n_times, _ = probabilities.shape
    evidence_oof = np.empty((n_rows, n_times, len(EVIDENCE_SENSORS) * 2), dtype=np.float32)
    cost_oof = np.empty((n_rows, n_times, n_times), dtype=float)
    cost_oof[:] = np.nan
    benefit_oof = np.empty((n_rows, n_times - 1), dtype=float)
    no_evidence_oof = np.empty((n_rows, n_times - 1), dtype=float)
    targets = _benefit_targets(probabilities, labels)

    for fit_rows, val_rows in folds:
        cutoffs = fit_evidence_thresholds(bin_ranges, fit_rows)
        evidence_fit = evidence_features(bin_ranges, fit_rows, times, cutoffs)
        evidence_val = evidence_features(bin_ranges, val_rows, times, cutoffs)
        evidence_oof[val_rows] = evidence_val

        cost_model = fit_cost_model(probabilities[fit_rows])
        cost_oof[val_rows] = cost_expected_future_errors(
            probabilities[val_rows], cost_model, times)

        fit_with = _policy_features(probabilities[fit_rows], times, evidence_fit)
        val_with = _policy_features(probabilities[val_rows], times, evidence_val)
        fit_without = _policy_features(probabilities[fit_rows], times)
        val_without = _policy_features(probabilities[val_rows], times)
        model = _new_benefit_regressor().fit(fit_with.reshape(-1, fit_with.shape[2]), targets[fit_rows].ravel())
        model_no_evidence = _new_benefit_regressor().fit(
            fit_without.reshape(-1, fit_without.shape[2]), targets[fit_rows].ravel())
        benefit_oof[val_rows] = model.predict(val_with.reshape(-1, val_with.shape[2])).reshape(len(val_rows), -1)
        no_evidence_oof[val_rows] = model_no_evidence.predict(
            val_without.reshape(-1, val_without.shape[2])).reshape(len(val_rows), -1)

    all_rows = np.arange(n_rows)
    cutoffs = fit_evidence_thresholds(bin_ranges, all_rows)
    evidence_all = evidence_features(bin_ranges, all_rows, times, cutoffs)
    cost_model = fit_cost_model(probabilities)
    with_evidence = _policy_features(probabilities, times, evidence_all)
    without_evidence = _policy_features(probabilities, times)
    features_with = with_evidence.reshape(-1, with_evidence.shape[2])
    features_without = without_evidence.reshape(-1, without_evidence.shape[2])
    targets_flat = targets.ravel()
    final_models = {
        "evidence_thresholds": cutoffs,
        "cost_model": cost_model,
        "benefit_model": _new_benefit_regressor().fit(features_with, targets_flat),
        "no_evidence_model": _new_benefit_regressor().fit(features_without, targets_flat),
    }
    return {
        "evidence": evidence_oof,
        "cost_future": cost_oof,
        "benefit": benefit_oof,
        "no_evidence_benefit": no_evidence_oof,
        "evidence_oof": evidence_oof,
        "cost_future_oof": cost_oof,
        "benefit_oof": benefit_oof,
        "no_evidence_benefit_oof": no_evidence_oof,
        "final_models": final_models,
    }


def apply_policy_models(probabilities, bin_ranges, times, final_models):
    """Apply training-fitted policy components to final-evaluation cycles."""
    rows = np.arange(len(probabilities))
    evidence = evidence_features(bin_ranges, rows, times, final_models["evidence_thresholds"])
    with_evidence = _policy_features(probabilities, times, evidence)
    without_evidence = _policy_features(probabilities, times)
    model = final_models["benefit_model"]
    model_no_evidence = final_models["no_evidence_model"]
    return {
        "evidence": evidence,
        "cost_future": cost_expected_future_errors(
            probabilities, final_models["cost_model"], times),
        "benefit": model.predict(with_evidence.reshape(-1, with_evidence.shape[2])).reshape(len(rows), -1),
        "no_evidence_benefit": model_no_evidence.predict(
            without_evidence.reshape(-1, without_evidence.shape[2])).reshape(len(rows), -1),
    }


def stop_indices(probabilities, times, policy, params, auxiliary=None) -> np.ndarray:
    """Return each cycle's first stop index; the final time is always forced."""
    n_rows, n_times, _ = probabilities.shape
    last = n_times - 1
    stops = np.full(n_rows, last, dtype=int)
    if policy == "Full observation":
        return stops
    if policy == "Fixed time":
        return np.full(n_rows, times.index(params["time"]), dtype=int)

    confidence = probabilities.max(axis=2)
    for step in range(n_times - 1):
        pending = stops == last
        if policy == "Confidence threshold":
            stop_now = confidence[:, step] >= params["confidence_threshold"]
        elif policy == "Cost-based":
            stop_cost = (1 - confidence[:, step]) + params["time_cost"] * times[step]
            later_cost = []
            for later in range(step + 1, n_times):
                later_cost.append(
                    auxiliary["cost_future"][:, step, later]
                    + params["time_cost"] * times[later]
                )
            stop_now = stop_cost <= np.nanmin(np.vstack(later_cost), axis=0)
        elif policy == "Evidence-aware (proposed)":
            stop_now = auxiliary["benefit"][:, step] <= params["benefit_threshold"]
        elif policy == "Evidence ablation (no evidence)":
            stop_now = auxiliary["no_evidence_benefit"][:, step] <= params["benefit_threshold"]
        elif policy == "Confidence + quiet evidence (no learned benefit)":
            since = auxiliary["evidence"][:, step, 1::2].min(axis=1)
            stop_now = ((confidence[:, step] >= params["confidence_threshold"])
                        & (since >= params["quiet_seconds"]))
        else:
            raise ValueError(f"Unknown stopping policy: {policy}")
        stops[pending & stop_now] = step
    return stops


def _score_choice(probabilities, labels, times, policy, params, auxiliary):
    stops = stop_indices(probabilities, times, policy, params, auxiliary)
    predictions = probabilities[np.arange(len(stops)), stops].argmax(axis=1)
    return stops, metrics(labels, predictions)


def select_budget_settings(probabilities, labels, times, auxiliary, budgets):
    """Choose each policy setting by training macro-F1, then lower mean time."""
    confidence_grid = [0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01]
    benefit_values = auxiliary["benefit_oof"].ravel()
    benefit_grid = np.unique(np.r_[[-1.01, 1.01], np.quantile(benefit_values, [0, .1, .25, .5, .75, .9, 1])])
    candidates = {
        "Confidence threshold": [{"confidence_threshold": x} for x in confidence_grid],
        "Cost-based": [{"time_cost": x} for x in [
            0, 1e-6, 1e-5, 1e-4, 0.001, 0.0025, 0.005, 0.01, 0.02,
            0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]],
        "Evidence-aware (proposed)": [{"benefit_threshold": float(x)} for x in benefit_grid],
        "Evidence ablation (no evidence)": [{"benefit_threshold": float(x)} for x in np.unique(np.r_[[-1.01, 1.01], np.quantile(auxiliary["no_evidence_benefit_oof"].ravel(), [0, .1, .25, .5, .75, .9, 1])])],
        "Confidence + quiet evidence (no learned benefit)": [
            {"confidence_threshold": c, "quiet_seconds": q}
            for c in confidence_grid for q in [0, .2, .4, .6, 1, 2, 4]],
    }
    selected, rows = [], []
    for budget in budgets:
        for policy in POLICY_NAMES:
            if policy == "Full observation":
                options = [(policy, {}, np.full(len(labels), len(times) - 1, dtype=int))]
            else:
                settings = ([{"time": t} for t in times if t <= budget]
                            if policy == "Fixed time" else candidates[policy])
                options = []
                for params in settings:
                    stops, _ = _score_choice(probabilities, labels, times, policy, params, auxiliary)
                    if np.mean(np.asarray(times)[stops]) <= budget + 1e-9:
                        options.append((policy, params, stops))
            if not options:
                raise ValueError(f"No {policy} setting meets the {budget}s training-time budget.")

            scored = []
            for _, params, stops in options:
                _, scores = _score_choice(probabilities, labels, times, policy, params, auxiliary)
                scored.append((params, stops, scores, float(np.mean(np.asarray(times)[stops]))))
            best_f1 = max(item[2]["macro_f1"] for item in scored)
            f1_ties = [item for item in scored if np.isclose(item[2]["macro_f1"], best_f1, atol=1e-12)]
            best_time = min(item[3] for item in f1_ties)
            time_ties = [item for item in f1_ties if np.isclose(item[3], best_time, atol=1e-12)]
            params, stops, scores, avg_time = time_ties[0]
            choice = {"budget": budget, "policy": policy, "params": params,
                      "train_stops": stops, "train_avg_time": avg_time,
                      "train_scores": scores, "setting_ties": len(f1_ties),
                      "tie_after_time_break": len(time_ties)}
            selected.append(choice)
            rows.append({"budget": budget, "policy": policy, "setting": str(params),
                         "train_avg_time": avg_time, "train_macro_f1": scores["macro_f1"],
                         "setting_ties": len(f1_ties), "tie_after_time_break": len(time_ties),
                         **{f"train_{key}": value for key, value in scores.items() if key != "macro_f1"},
                         "budget_met_train": avg_time <= budget + 1e-9})
    return selected, rows
