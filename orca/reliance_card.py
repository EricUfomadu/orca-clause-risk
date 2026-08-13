"""The Reliance Card.

Professional responsibility rules tell attorneys to verify AI output. That
instruction is only dischargeable if the tool discloses what verification would
have to cover. A model card written for machine learning readers reports
aggregate accuracy; it does not tell a lawyer which of their errors are the
kind a spot check would catch, or which inputs fall outside the window the
model was trained on, or what the system does when it is unsure.

The Reliance Card reports four things a general accuracy figure hides:

1. **Error composition.** False positives and false negatives are not
   interchangeable. A flagged clause that turns out to be standard costs
   reading time. A risky clause the model called standard passes into a signed
   contract.
2. **Detectability separation.** Whether the model's errors sit near the
   decision boundary or deep inside its confident region. Confident errors are
   the ones a spot check will not catch, and they are the reason aggregate
   accuracy overstates how much verification effort a tool actually saves.
3. **Temporal coverage.** The vintage range of the training data, so a user
   can see when they are asking about drafting conventions the model never saw.
4. **Silent behaviours.** Everything the system does without saying so:
   abstention, clipping, dropped evidence spans, calibration choice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np


@dataclass
class ErrorComposition:
    false_positives: int
    false_negatives: int
    true_positives: int
    true_negatives: int

    @property
    def total(self) -> int:
        return (
            self.false_positives
            + self.false_negatives
            + self.true_positives
            + self.true_negatives
        )

    @property
    def accuracy(self) -> float:
        return (self.true_positives + self.true_negatives) / max(self.total, 1)

    @property
    def false_negative_rate(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.false_negatives / denom if denom else 0.0


@dataclass
class DetectabilitySeparation:
    """Mean confidence on correct versus incorrect retained predictions."""

    mean_confidence_correct: float
    mean_confidence_incorrect: float
    confident_error_count: int
    confident_error_share: float

    @property
    def separation(self) -> float:
        return self.mean_confidence_correct - self.mean_confidence_incorrect


@dataclass
class RelianceCard:
    model_name: str
    generated: str
    n_train: int
    n_test: int
    training_years: tuple[int, int]
    calibration_method: str
    calibration_alternatives: list[str]
    errors: ErrorComposition
    detectability: DetectabilitySeparation
    coverage: float
    abstention_rate: float
    silent_behaviours: list[str] = field(default_factory=list)
    limits: list[str] = field(default_factory=list)

    def render(self) -> str:
        e, d = self.errors, self.detectability
        lines = [
            "=" * 72,
            f"RELIANCE CARD: {self.model_name}",
            f"Generated {self.generated}",
            "=" * 72,
            "",
            "1. WHAT THIS MODEL WAS FIT ON",
            f"   Training clauses:      {self.n_train}",
            f"   Evaluation clauses:    {self.n_test}",
            f"   Drafting years seen:   {self.training_years[0]} to {self.training_years[1]}",
            f"   Calibration method:    {self.calibration_method} "
            f"(selected over {', '.join(self.calibration_alternatives)} on held-out log loss)",
            "",
            "2. ERROR COMPOSITION (retained predictions only)",
            f"   Accuracy:              {e.accuracy:.1%}",
            f"   False negatives:       {e.false_negatives}  "
            f"(risky clause called standard; rate {e.false_negative_rate:.1%})",
            f"   False positives:       {e.false_positives}  "
            f"(standard clause called risky)",
            "   These are not interchangeable. A false positive costs reading time.",
            "   A false negative puts unreviewed risk into a signed agreement.",
            "",
            "3. DETECTABILITY SEPARATION",
            f"   Mean confidence when correct:    {d.mean_confidence_correct:.3f}",
            f"   Mean confidence when incorrect:  {d.mean_confidence_incorrect:.3f}",
            f"   Separation:                      {d.separation:+.3f}",
            f"   Confident errors:                {d.confident_error_count} "
            f"({d.confident_error_share:.1%} of errors)",
            "   Confident errors are the ones a spot check will not catch. Aggregate",
            "   accuracy is a poor guide to how much verification effort is saved;",
            "   this number is the better guide.",
            "",
            "4. COVERAGE AND ABSTENTION",
            f"   Coverage:              {self.coverage:.1%} of clauses answered",
            f"   Abstention rate:       {self.abstention_rate:.1%} routed to full review",
            "",
            "5. SILENT BEHAVIOURS",
        ]
        lines += [f"   - {b}" for b in self.silent_behaviours]
        lines += ["", "6. LIMITS OF RELIANCE"]
        lines += [f"   - {l}" for l in self.limits]
        lines += ["", "=" * 72]
        return "\n".join(lines)


def build_card(
    model_name: str,
    probs: np.ndarray,
    labels: np.ndarray,
    retained_mask: np.ndarray,
    n_train: int,
    training_years: tuple[int, int],
    calibration_method: str,
    calibration_alternatives: list[str],
    confident_threshold: float = 0.85,
    extra_silent: list[str] | None = None,
) -> RelianceCard:
    """Assemble a card from evaluation output.

    Error composition and detectability are computed on *retained* predictions
    only, because those are the ones a user would rely on. Including abstained
    cases would flatter the error profile with clauses the system declined to
    answer.
    """
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=int)
    retained = np.asarray(retained_mask, dtype=bool)

    p, y = probs[retained], labels[retained]
    pred = (p >= 0.5).astype(int)
    confidence = np.maximum(p, 1 - p)
    correct = pred == y

    errors = ErrorComposition(
        false_positives=int(((pred == 1) & (y == 0)).sum()),
        false_negatives=int(((pred == 0) & (y == 1)).sum()),
        true_positives=int(((pred == 1) & (y == 1)).sum()),
        true_negatives=int(((pred == 0) & (y == 0)).sum()),
    )

    n_incorrect = int((~correct).sum())
    confident_errors = int(((~correct) & (confidence >= confident_threshold)).sum())

    detectability = DetectabilitySeparation(
        mean_confidence_correct=float(confidence[correct].mean()) if correct.any() else 0.0,
        mean_confidence_incorrect=float(confidence[~correct].mean()) if n_incorrect else 0.0,
        confident_error_count=confident_errors,
        confident_error_share=confident_errors / n_incorrect if n_incorrect else 0.0,
    )

    silent = [
        "Declines to answer when confidence falls inside the tuned abstention band; "
        "abstentions are returned as no-prediction, not as a low-risk verdict.",
        "Isotonic probabilities are clipped to [1e-6, 1-1e-6]; a displayed 0.000 or "
        "1.000 is a rounded clip value, never an assertion of certainty.",
        "Evidence spans whose character offsets do not reproduce the source text are "
        "dropped, so a clause may return fewer spans than requested.",
        f"Calibration method '{calibration_method}' was selected empirically on a "
        "held-out split; a different corpus may select differently.",
    ]
    if extra_silent:
        silent += extra_silent

    limits = [
        "Trained on clause text alone. It does not read the surrounding agreement, "
        "defined terms, or side letters that may reverse a clause's effect.",
        f"Drafting conventions outside {training_years[0]}-{training_years[1]} are "
        "outside the observed window; behaviour there is unmeasured, not safe.",
        "A risk flag is a prompt to read the clause, not a legal conclusion. The "
        "attorney's duty of competence is not discharged by this output.",
    ]

    return RelianceCard(
        model_name=model_name,
        generated=date.today().isoformat(),
        n_train=n_train,
        n_test=int(retained.size),
        training_years=training_years,
        calibration_method=calibration_method,
        calibration_alternatives=calibration_alternatives,
        errors=errors,
        detectability=detectability,
        coverage=float(retained.mean()),
        abstention_rate=float(1 - retained.mean()),
        silent_behaviours=silent,
        limits=limits,
    )
