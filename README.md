# ORCA: contract clause risk classification with disclosable reliance

A clause-level contract risk classifier built around one constraint: an
attorney who relies on its output has a professional obligation to verify that
output, and that obligation is only dischargeable if the system discloses what
verification would have to cover.

**The design decision that shapes everything else:** the model is TF-IDF plus
logistic regression, chosen so the explanation *is* the computation. A linear
model over sparse lexical features decomposes exactly:

```
score = intercept + sum_j (x_j * w_j)
```

Post-hoc explainers such as LIME or SHAP fit a local surrogate whose fidelity
to the underlying model is itself an estimate with error. Where the output is
handed to a professional under a duty to verify, an explanation that can
silently diverge from the model is worse than a less accurate model whose
reasoning is exact. The accuracy cost is real; it is reported on the Reliance
Card rather than hidden.

```bash
pip install -r requirements.txt
python examples/run_review.py
pytest -q          # 22 tests
```

## What it does

### 1. Exact attribution

`model.attribute(text)` returns every feature's contribution to the decision
score. The test suite asserts that these plus the intercept reconstruct the
score to within 1e-9, so the claim above is checked rather than asserted.

### 2. Evidence spans verified against the source

Influential n-grams are located in the original clause with character offsets,
and **every span is checked against the source string before it is emitted**.
Spans whose offsets do not reproduce the surface form are dropped, not returned
unverified: pointing a verifying attorney at the wrong language is worse than
returning nothing.

```
Supplier may not assign or delegate **any** rights hereunder under **any
circumstances**, **including** by operation of law.

  [36:39] 'any' (risk +0.5735)
  [63:80] 'any circumstances' (risk +0.1000)
```

Matching is whitespace-flexible, so a feature still resolves when the source
text breaks across lines. That case is in the tests.

### 3. Calibration selected by measurement, not convention

Platt scaling and isotonic regression are fit on a held-out calibration split
and compared against the uncalibrated sigmoid. Which wins is a property of the
dataset, not a fact about the methods.

```
none       log loss 0.3416  Brier 0.1049  ECE 0.0448
platt      log loss 0.3528  Brier 0.1081  ECE 0.0768
isotonic   log loss 0.3321  Brier 0.1030  ECE 0.0591  <- selected
```

Selection is on **log loss**, not accuracy: accuracy is invariant to any
monotone transform of the probabilities and would therefore rate every
calibration method identically. Expected calibration error is reported but not
used to select, because its value depends on an arbitrary binning choice. Note
that isotonic wins on log loss while losing on ECE, which is exactly why the
selection criterion has to be stated rather than assumed.

Every candidate's numbers are reported, not just the winner's. A selection
presented without its alternatives is indistinguishable from a default.

### 4. Selective prediction

The threshold is tuned on the calibration split against a target accuracy for
retained predictions. When the target is unreachable at acceptable coverage,
the policy says so instead of quietly lowering the bar:

```
Abstains when |p - 0.5| < 0.319. Coverage 61.7%, accuracy on retained 91.2%
(target 95.0%, NOT MET).
```

Abstention is what makes the model's uncertainty actionable. A tool that
answers every clause with equal confidence forces the reviewer to either verify
everything, saving no time, or verify nothing, performing no verification.

### 5. The Reliance Card

Generated automatically from evaluation output. It reports four things an
aggregate accuracy figure hides:

- **Error composition.** False positives and false negatives are not
  interchangeable. A false positive costs reading time; a false negative puts
  unreviewed risk into a signed agreement.
- **Detectability separation.** Mean confidence on correct versus incorrect
  predictions. In the run above the separation is **negative**: the model is
  slightly *more* confident when it is wrong, and 100% of its errors sit above
  the confident threshold. That is the number a reviewer needs, and it is
  invisible in a 96.8% accuracy headline.
- **Temporal coverage.** The vintage range of training clauses, so a user can
  see when they are asking about drafting conventions the model never saw.
- **Silent behaviours.** Abstention semantics, probability clipping, dropped
  evidence spans, and the calibration choice.

Metrics are computed on retained predictions only. Including abstained cases
would flatter the error profile with clauses the system declined to answer.

## Structure

```
orca/
  model.py           TF-IDF + logistic regression, exact attribution
  calibration.py     Platt, isotonic, identity; selection on held-out log loss
  evidence.py        offset-verified evidence spans
  selective.py       abstention threshold tuning
  reliance_card.py   disclosure artifact
  data.py            synthetic clause corpus with contested cases
examples/run_review.py
tests/test_orca.py
```

The synthetic corpus includes a share of deliberately **contested** clauses
combining risk-bearing and mitigating language, labelled by coin flip. That
puts an irreducible error floor into the feature space, which is what gives
calibration and abstention something real to do. A benchmark on cleanly
separable templates would report 98% accuracy and a zero abstention band, and
would demonstrate nothing.

## Scope and limits

- Clause text only. The model does not read the surrounding agreement, defined
  terms, or side letters that may reverse a clause's effect.
- A risk flag is a prompt to read the clause, not a legal conclusion. Nothing
  here discharges an attorney's duty of competence.
- The corpus is synthetic. Numbers in this README characterise the method, not
  performance on real contracts.

## Background

The Reliance Card implements the disclosure standard argued for in *The
Undischargeable Duty: Attorney Verification of Legal AI and the Case for
Reliance Disclosures*, SSRN 7169098.

## Requirements

Python 3.10+, numpy, scikit-learn. Tests use pytest.

## License

MIT
