"""Selective prediction: the model is allowed to decline.

A contract review tool that answers every clause with equal confidence forces
the reviewing attorney to treat all output identically, which means either
verifying everything (no time saved) or verifying nothing (no verification).
Abstention makes the model's own uncertainty actionable: the retained
predictions are the ones worth a spot check, and the abstentions are routed to
full human review by design rather than by accident.

The threshold is tuned on the calibration split against a target accuracy on
retained predictions, not on the test split. Tuning on test would report a
coverage-accuracy tradeoff the deployed system will not reproduce.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SelectivePolicy:
    """A confidence band inside which the model declines to answer."""

    threshold: float
    target_accuracy: float
    achieved_accuracy: float
    coverage: float
    met_target: bool

    def summary(self) -> str:
        status = "met" if self.met_target else "NOT MET"
        return (
            f"Abstains when |p - 0.5| < {self.threshold:.3f}. "
            f"Coverage {self.coverage:.1%}, accuracy on retained "
            f"{self.achieved_accuracy:.1%} (target {self.target_accuracy:.1%}, {status})."
        )

    def retained_mask(self, probs: np.ndarray) -> np.ndarray:
        return np.abs(np.asarray(probs, dtype=float) - 0.5) >= self.threshold


def tune_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    target_accuracy: float = 0.95,
    min_coverage: float = 0.50,
    grid: int = 200,
) -> SelectivePolicy:
    """Find the smallest abstention band that reaches the target accuracy.

    Smallest, not best: a larger band would push accuracy higher, but every
    increment costs coverage, and coverage is the entire value of the tool. If
    no threshold reaches the target while keeping `min_coverage`, the policy is
    returned with met_target = False rather than silently accepting a lower
    accuracy. The Reliance Card then discloses that the target was missed,
    which is the disclosure a user needs in order to decide whether to rely on
    the output at all.
    """
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=int)
    predictions = (probs >= 0.5).astype(int)
    confidence = np.abs(probs - 0.5)

    best_fallback: SelectivePolicy | None = None

    for threshold in np.linspace(0.0, 0.5, grid):
        mask = confidence >= threshold
        coverage = float(mask.mean())
        if coverage < min_coverage or mask.sum() == 0:
            break
        accuracy = float((predictions[mask] == labels[mask]).mean())
        policy = SelectivePolicy(
            threshold=float(threshold),
            target_accuracy=target_accuracy,
            achieved_accuracy=accuracy,
            coverage=coverage,
            met_target=accuracy >= target_accuracy,
        )
        if policy.met_target:
            return policy
        if best_fallback is None or accuracy > best_fallback.achieved_accuracy:
            best_fallback = policy

    if best_fallback is not None:
        return best_fallback

    accuracy = float((predictions == labels).mean())
    return SelectivePolicy(0.0, target_accuracy, accuracy, 1.0, accuracy >= target_accuracy)


def apply_policy(policy: SelectivePolicy, probs: np.ndarray) -> np.ndarray:
    """Return predictions with -1 marking abstention."""
    probs = np.asarray(probs, dtype=float)
    out = (probs >= 0.5).astype(int)
    out[~policy.retained_mask(probs)] = -1
    return out
