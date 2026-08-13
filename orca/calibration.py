"""Probability calibration, selected empirically rather than by convention.

Two methods are fit on a held-out calibration split and compared:

*Platt scaling* fits a one-dimensional logistic regression to the decision
scores. It is parametric, needs little data, and cannot express a non-monotonic
or oddly shaped reliability curve.

*Isotonic regression* fits a free monotonic step function. It can express
almost any reliability curve, and with a few hundred calibration points it will
happily fit the noise in one.

Which is better is a property of the dataset, not a fact about the methods, so
the choice is made by measurement. Selection is on log loss rather than
accuracy, because accuracy is invariant to any monotone transform of the
probabilities and would therefore rate every calibration method identically.
Expected calibration error is reported alongside but not used to select, since
it depends on an arbitrary binning choice.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


@dataclass
class CalibrationReport:
    """Measured performance of one calibration method."""

    method: str
    log_loss: float
    brier: float
    ece: float

    def summary(self) -> str:
        return (
            f"{self.method:<10} log loss {self.log_loss:.4f}  "
            f"Brier {self.brier:.4f}  ECE {self.ece:.4f}"
        )


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> float:
    """Binned gap between confidence and observed frequency.

    Reported for interpretability only. It is not used for model selection
    because its value depends on the number of bins, which is arbitrary.
    """
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs > lo) & (probs <= hi)
        if mask.sum() == 0:
            continue
        total += (mask.sum() / len(probs)) * abs(probs[mask].mean() - labels[mask].mean())
    return float(total)


class PlattCalibrator:
    method = "platt"

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> "PlattCalibrator":
        self._model = LogisticRegression(solver="lbfgs")
        self._model.fit(np.asarray(scores).reshape(-1, 1), labels)
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(np.asarray(scores).reshape(-1, 1))[:, 1]


class IsotonicCalibrator:
    method = "isotonic"

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> "IsotonicCalibrator":
        self._model = IsotonicRegression(out_of_bounds="clip")
        self._model.fit(np.asarray(scores, dtype=float), np.asarray(labels, dtype=float))
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        # Clipped away from the open endpoints: isotonic regression will emit
        # exactly 0.0 or 1.0 for scores outside the calibration range, and a
        # probability of exactly zero asserts impossibility, which no finite
        # sample supports and which makes log loss infinite.
        return np.clip(self._model.predict(np.asarray(scores, dtype=float)), 1e-6, 1 - 1e-6)


class IdentityCalibrator:
    """The uncalibrated sigmoid, kept as a baseline to beat."""

    method = "none"

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> "IdentityCalibrator":
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.asarray(scores, dtype=float)))


def _score(probs: np.ndarray, labels: np.ndarray, method: str) -> CalibrationReport:
    return CalibrationReport(
        method=method,
        log_loss=float(log_loss(labels, probs, labels=[0, 1])),
        brier=float(brier_score_loss(labels, probs)),
        ece=expected_calibration_error(probs, labels),
    )


def select_calibrator(
    scores: np.ndarray, labels: np.ndarray, eval_scores: np.ndarray, eval_labels: np.ndarray
):
    """Fit all candidates and return the one with the lowest held-out log loss.

    Returns:
        (chosen calibrator, list of reports for every candidate)

    Every candidate's numbers are returned, not just the winner's. The Reliance
    Card reports the runners-up so a reader can see how close the decision was.
    A selection presented without its alternatives is indistinguishable from a
    default.
    """
    candidates = [IdentityCalibrator(), PlattCalibrator(), IsotonicCalibrator()]
    reports, fitted = [], []

    for candidate in candidates:
        candidate.fit(scores, labels)
        probs = candidate.transform(eval_scores)
        reports.append(_score(probs, eval_labels, candidate.method))
        fitted.append(candidate)

    best = int(np.argmin([r.log_loss for r in reports]))
    return fitted[best], reports
