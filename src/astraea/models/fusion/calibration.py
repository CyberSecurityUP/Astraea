from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


@dataclass
class CalibrationParams:
    method: str  # "platt", "isotonic", "temperature"
    params: dict


def platt_scaling_fit(logits: np.ndarray, labels: np.ndarray) -> CalibrationParams:
    """Fit Platt scaling (logistic regression on logits)."""
    lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
    lr.fit(logits.reshape(-1, 1), labels)
    return CalibrationParams(
        method="platt",
        params={"coef": float(lr.coef_[0][0]), "intercept": float(lr.intercept_[0])},
    )


def platt_scaling_transform(logits: np.ndarray, params: CalibrationParams) -> np.ndarray:
    """Apply Platt scaling to logits."""
    a = params.params["coef"]
    b = params.params["intercept"]
    return 1.0 / (1.0 + np.exp(-(a * logits + b)))


def isotonic_fit(scores: np.ndarray, labels: np.ndarray) -> CalibrationParams:
    """Fit isotonic regression calibration."""
    ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    ir.fit(scores, labels)
    return CalibrationParams(
        method="isotonic",
        params={"model_bytes": pickle.dumps(ir).hex()},
    )


def isotonic_transform(scores: np.ndarray, params: CalibrationParams) -> np.ndarray:
    """Apply isotonic regression calibration."""
    ir = pickle.loads(bytes.fromhex(params.params["model_bytes"]))
    return ir.predict(scores)


def temperature_scaling_fit(logits: np.ndarray, labels: np.ndarray) -> CalibrationParams:
    """Fit temperature scaling (single scalar parameter)."""
    best_t = 1.0
    best_nll = float("inf")
    for t in np.linspace(0.1, 5.0, 100):
        probs = 1.0 / (1.0 + np.exp(-logits / t))
        probs = np.clip(probs, 1e-7, 1 - 1e-7)
        nll = -np.mean(labels * np.log(probs) + (1 - labels) * np.log(1 - probs))
        if nll < best_nll:
            best_nll = nll
            best_t = t
    return CalibrationParams(method="temperature", params={"temperature": float(best_t)})


def temperature_scaling_transform(logits: np.ndarray, params: CalibrationParams) -> np.ndarray:
    """Apply temperature scaling."""
    t = params.params["temperature"]
    return 1.0 / (1.0 + np.exp(-logits / t))


def calibrate(
    scores: np.ndarray, params: CalibrationParams
) -> np.ndarray:
    """Apply calibration based on method."""
    if params.method == "platt":
        return platt_scaling_transform(scores, params)
    elif params.method == "isotonic":
        return isotonic_transform(scores, params)
    elif params.method == "temperature":
        return temperature_scaling_transform(scores, params)
    else:
        raise ValueError(f"Unknown calibration method: {params.method}")


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """Compute Expected Calibration Error (ECE)."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= bin_boundaries[i]) & (probs < bin_boundaries[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = labels[mask].mean()
        bin_conf = probs[mask].mean()
        ece += mask.sum() / len(probs) * abs(bin_acc - bin_conf)
    return float(ece)


def save_calibration(params: CalibrationParams, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(params, f)


def load_calibration(path: Path) -> CalibrationParams:
    with open(path, "rb") as f:
        return pickle.load(f)
