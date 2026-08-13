"""End-to-end ORCA clause review with a generated Reliance Card.

Run:  python examples/run_review.py
"""

import numpy as np

from orca import (
    ClauseRiskModel,
    build_card,
    evidence_spans,
    highlight,
    select_calibrator,
    tune_threshold,
)
from orca.data import generate, split


def main() -> None:
    corpus = generate(n=1200, seed=5)
    train, cal, test = split(corpus, seed=5)

    print("=" * 72)
    print("ORCA contract clause review")
    print("=" * 72)
    print(f"Train {len(train)}   Calibrate {len(cal)}   Test {len(test)}\n")

    model = ClauseRiskModel().fit([c.text for c in train], [c.label for c in train])

    # --- calibration selection ------------------------------------------
    cal_scores = model.decision_scores([c.text for c in cal])
    cal_labels = [c.label for c in cal]
    test_scores = model.decision_scores([c.text for c in test])
    test_labels = np.array([c.label for c in test])

    chosen, reports = select_calibrator(cal_scores, cal_labels, test_scores, test_labels)
    print("-- Calibration selection " + "-" * 47)
    for report in reports:
        marker = "  <- selected" if report.method == chosen.method else ""
        print("   " + report.summary() + marker)
    print()

    # --- selective prediction -------------------------------------------
    policy = tune_threshold(chosen.transform(cal_scores), cal_labels, target_accuracy=0.95)
    print("-- Selective prediction " + "-" * 48)
    print("   " + policy.summary())
    print()

    # --- one clause, fully explained ------------------------------------
    probs = chosen.transform(test_scores)
    order = np.argsort(-probs)
    clause = test[int(order[0])]
    print("-- Highest-risk clause in the test set " + "-" * 32)
    print(f"   Category: {clause.category}   Vintage: {clause.year}")
    print(f"   Risk probability: {probs[int(order[0])]:.3f}   True label: {clause.label}")
    spans = evidence_spans(model, clause.text, top_k=4, risk_only=True)
    print("\n   " + highlight(clause.text, spans))
    print("\n   Evidence spans, verified against the source string:")
    for span in spans:
        print(f"     {span}")
    print()

    # --- reliance card ---------------------------------------------------
    card = build_card(
        model_name="ORCA clause risk v0.1.0",
        probs=probs,
        labels=test_labels,
        retained_mask=policy.retained_mask(probs),
        n_train=len(train),
        training_years=(min(c.year for c in train), max(c.year for c in train)),
        calibration_method=chosen.method,
        calibration_alternatives=[r.method for r in reports if r.method != chosen.method],
    )
    print(card.render())


if __name__ == "__main__":
    main()
