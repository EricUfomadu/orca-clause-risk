"""Tests for ORCA.

The load-bearing tests are the two that check claims the README makes about
verifiability: that attribution reconstructs the decision score exactly, and
that every emitted evidence span's offsets reproduce the source text. Both are
properties an attorney relying on the output would have to take on faith
otherwise.
"""

import numpy as np
import pytest

from orca import (
    ClauseRiskModel,
    apply_policy,
    build_card,
    evidence_spans,
    expected_calibration_error,
    highlight,
    select_calibrator,
    tune_threshold,
)
from orca.calibration import IsotonicCalibrator, PlattCalibrator
from orca.data import generate, split


@pytest.fixture(scope="module")
def corpus():
    return generate(n=1200, seed=5)


@pytest.fixture(scope="module")
def fitted(corpus):
    train, cal, test = split(corpus, seed=5)
    model = ClauseRiskModel().fit([c.text for c in train], [c.label for c in train])
    return model, train, cal, test


# --- attribution ------------------------------------------------------------


def test_attribution_reconstructs_decision_score_exactly(fitted):
    model, _, _, test = fitted
    for clause in test[:25]:
        total = sum(c.contribution for c in model.attribute(clause.text))
        assert total + model.intercept == pytest.approx(
            float(model.decision_scores([clause.text])[0]), abs=1e-9
        )


def test_attribution_is_sorted_by_magnitude(fitted):
    model, _, _, test = fitted
    contributions = model.attribute(test[0].text)
    magnitudes = [abs(c.contribution) for c in contributions]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_unfitted_model_refuses_to_predict():
    with pytest.raises(RuntimeError):
        ClauseRiskModel().decision_scores(["anything"])


# --- evidence spans ---------------------------------------------------------


def test_every_span_verifies_against_source(fitted):
    model, _, _, test = fitted
    checked = 0
    for clause in test[:60]:
        for span in evidence_spans(model, clause.text, top_k=5):
            assert span.verifies_against(clause.text)
            assert clause.text[span.start : span.end] == span.surface
            checked += 1
    assert checked > 0


def test_spans_survive_irregular_whitespace(fitted):
    model, _, _, _ = fitted
    text = "Vendor's liability shall be\n   unlimited   for any breach of this Agreement."
    for span in evidence_spans(model, text, top_k=5):
        assert span.verifies_against(text)


def test_risk_only_returns_positive_contributions(fitted):
    model, _, _, test = fitted
    risky = next(c for c in test if c.label == 1)
    spans = evidence_spans(model, risky.text, top_k=5, risk_only=True)
    assert all(s.contribution > 0 for s in spans)


def test_highlight_preserves_text_content(fitted):
    model, _, _, test = fitted
    text = test[0].text
    marked = highlight(text, evidence_spans(model, text, top_k=3), marker="**")
    assert marked.replace("**", "") == text


def test_no_spans_on_empty_text(fitted):
    model, _, _, _ = fitted
    assert evidence_spans(model, "") == []


# --- calibration ------------------------------------------------------------


def test_selection_picks_lowest_log_loss(fitted):
    model, _, cal, test = fitted
    cal_scores = model.decision_scores([c.text for c in cal])
    cal_labels = [c.label for c in cal]
    test_scores = model.decision_scores([c.text for c in test])
    test_labels = [c.label for c in test]

    chosen, reports = select_calibrator(cal_scores, cal_labels, test_scores, test_labels)
    best = min(reports, key=lambda r: r.log_loss)
    assert chosen.method == best.method


def test_all_candidates_are_reported(fitted):
    model, _, cal, test = fitted
    cal_scores = model.decision_scores([c.text for c in cal])
    test_scores = model.decision_scores([c.text for c in test])
    _, reports = select_calibrator(
        cal_scores, [c.label for c in cal], test_scores, [c.label for c in test]
    )
    assert {r.method for r in reports} == {"none", "platt", "isotonic"}


def test_isotonic_never_emits_exact_zero_or_one():
    rng = np.random.default_rng(1)
    scores = rng.normal(0, 2, 400)
    labels = (scores + rng.normal(0, 1, 400) > 0).astype(int)
    probs = IsotonicCalibrator().fit(scores, labels).transform(np.array([-99.0, 99.0]))
    assert (probs > 0).all() and (probs < 1).all()


def test_platt_output_is_monotonic_in_score():
    rng = np.random.default_rng(2)
    scores = rng.normal(0, 2, 400)
    labels = (scores > 0).astype(int)
    cal = PlattCalibrator().fit(scores, labels)
    probs = cal.transform(np.array([-3.0, -1.0, 0.0, 1.0, 3.0]))
    assert np.all(np.diff(probs) > 0)


def test_ece_is_zero_for_perfect_calibration():
    probs = np.repeat([0.0, 1.0], 100)
    labels = np.repeat([0, 1], 100)
    assert expected_calibration_error(probs, labels) == pytest.approx(0.0, abs=1e-9)


# --- selective prediction ---------------------------------------------------


def test_abstention_improves_accuracy_on_retained(fitted):
    model, _, cal, test = fitted
    cal_scores = model.decision_scores([c.text for c in cal])
    test_scores = model.decision_scores([c.text for c in test])
    test_labels = np.array([c.label for c in test])

    chosen, _ = select_calibrator(
        cal_scores, [c.label for c in cal], test_scores, test_labels
    )
    cal_probs = chosen.transform(cal_scores)
    policy = tune_threshold(cal_probs, [c.label for c in cal], target_accuracy=0.95)

    test_probs = chosen.transform(test_scores)
    mask = policy.retained_mask(test_probs)
    full = ((test_probs >= 0.5).astype(int) == test_labels).mean()
    retained = ((test_probs[mask] >= 0.5).astype(int) == test_labels[mask]).mean()
    assert retained >= full


def test_coverage_never_falls_below_minimum():
    rng = np.random.default_rng(3)
    probs = rng.uniform(0, 1, 500)
    labels = rng.integers(0, 2, 500)
    policy = tune_threshold(probs, labels, target_accuracy=0.999, min_coverage=0.6)
    assert policy.coverage >= 0.6
    assert not policy.met_target  # unreachable target must be reported, not faked


def test_apply_policy_marks_abstentions_as_minus_one():
    policy = tune_threshold(np.array([0.5, 0.99, 0.01]), np.array([1, 1, 0]))
    out = apply_policy(policy, np.array([0.5, 0.99, 0.01]))
    assert set(np.unique(out)).issubset({-1, 0, 1})


# --- reliance card ----------------------------------------------------------


@pytest.fixture(scope="module")
def card(fitted):
    model, train, cal, test = fitted
    cal_scores = model.decision_scores([c.text for c in cal])
    test_scores = model.decision_scores([c.text for c in test])
    test_labels = np.array([c.label for c in test])

    chosen, reports = select_calibrator(
        cal_scores, [c.label for c in cal], test_scores, test_labels
    )
    policy = tune_threshold(chosen.transform(cal_scores), [c.label for c in cal])
    probs = chosen.transform(test_scores)

    return build_card(
        model_name="ORCA clause risk v0.1.0",
        probs=probs,
        labels=test_labels,
        retained_mask=policy.retained_mask(probs),
        n_train=len(train),
        training_years=(min(c.year for c in train), max(c.year for c in train)),
        calibration_method=chosen.method,
        calibration_alternatives=[r.method for r in reports if r.method != chosen.method],
    )


def test_card_separates_false_positives_from_false_negatives(card):
    e = card.errors
    assert e.total > 0
    assert e.false_positives >= 0 and e.false_negatives >= 0
    assert 0.0 <= e.false_negative_rate <= 1.0


def test_card_reports_detectability_separation(card):
    d = card.detectability
    assert d.mean_confidence_correct > 0
    assert 0.0 <= d.confident_error_share <= 1.0


def test_card_discloses_silent_behaviours(card):
    text = " ".join(card.silent_behaviours).lower()
    for required in ["abstention", "clipped", "dropped", "calibration"]:
        assert required in text


def test_card_states_temporal_coverage(card):
    lo, hi = card.training_years
    assert lo <= hi
    assert str(lo) in card.render() and str(hi) in card.render()


def test_card_renders_all_sections(card):
    rendered = card.render()
    for heading in [
        "WHAT THIS MODEL WAS FIT ON",
        "ERROR COMPOSITION",
        "DETECTABILITY SEPARATION",
        "COVERAGE AND ABSTENTION",
        "SILENT BEHAVIOURS",
        "LIMITS OF RELIANCE",
    ]:
        assert heading in rendered


def test_card_metrics_use_retained_predictions_only(card):
    assert card.errors.total == int(round(card.coverage * card.n_test))
