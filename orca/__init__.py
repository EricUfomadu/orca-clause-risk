"""ORCA: contract clause risk classification with disclosable reliance.

A clause risk classifier built so that an attorney can discharge the duty to
verify its output: exact linear attribution, evidence spans checked against the
source text, empirically selected calibration, selective prediction with
abstention, and a Reliance Card that discloses error composition, detectability
separation, temporal coverage, and silent behaviours.
"""

from .calibration import (
    CalibrationReport,
    IdentityCalibrator,
    IsotonicCalibrator,
    PlattCalibrator,
    expected_calibration_error,
    select_calibrator,
)
from .evidence import EvidenceSpan, evidence_spans, highlight
from .model import ClauseRiskModel, Contribution
from .reliance_card import RelianceCard, build_card
from .selective import SelectivePolicy, apply_policy, tune_threshold

__version__ = "0.1.0"

__all__ = [
    "ClauseRiskModel",
    "Contribution",
    "CalibrationReport",
    "select_calibrator",
    "PlattCalibrator",
    "IsotonicCalibrator",
    "IdentityCalibrator",
    "expected_calibration_error",
    "EvidenceSpan",
    "evidence_spans",
    "highlight",
    "SelectivePolicy",
    "tune_threshold",
    "apply_policy",
    "RelianceCard",
    "build_card",
]
