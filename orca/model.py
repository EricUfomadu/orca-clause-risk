"""Clause risk classifier.

The model is TF-IDF plus logistic regression. That is a deliberate choice, not
a starting point that never got upgraded.

A linear model over sparse lexical features has the property that the decision
score decomposes *exactly* into per-feature contributions:

    score = intercept + sum_j (x_j * w_j)

so the explanation is the computation, not an approximation of it. Post-hoc
explainers such as LIME or SHAP produce a local surrogate whose fidelity to the
underlying model is itself an estimate with error. In a setting where the
output is offered to an attorney who has a professional obligation to verify
it, an explanation that can silently diverge from the model is worse than a
less accurate model whose reasoning is exact. The accuracy cost is real and is
reported on the Reliance Card rather than hidden.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


@dataclass
class Contribution:
    """One feature's exact contribution to the decision score."""

    term: str
    weight: float
    value: float

    @property
    def contribution(self) -> float:
        return self.weight * self.value


class ClauseRiskModel:
    """TF-IDF plus logistic regression with exact per-term attribution."""

    def __init__(self, ngram_range: tuple[int, int] = (1, 2), C: float = 4.0, seed: int = 5):
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            lowercase=True,
            sublinear_tf=True,
            min_df=2,
        )
        self.classifier = LogisticRegression(
            C=C, max_iter=2000, solver="liblinear", random_state=seed
        )
        self._fitted = False

    # --- training ---------------------------------------------------------

    def fit(self, texts: list[str], labels: list[int]) -> "ClauseRiskModel":
        X = self.vectorizer.fit_transform(texts)
        self.classifier.fit(X, labels)
        self._fitted = True
        return self

    def _check(self) -> None:
        if not self._fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")

    # --- inference --------------------------------------------------------

    def decision_scores(self, texts: list[str]) -> np.ndarray:
        self._check()
        return self.classifier.decision_function(self.vectorizer.transform(texts))

    def raw_probabilities(self, texts: list[str]) -> np.ndarray:
        """Uncalibrated probabilities straight from the sigmoid.

        Named 'raw' because logistic regression outputs are routinely mistaken
        for calibrated ones. They are not, and the calibration module measures
        by how much.
        """
        self._check()
        return self.classifier.predict_proba(self.vectorizer.transform(texts))[:, 1]

    # --- attribution ------------------------------------------------------

    def attribute(self, text: str, top_k: int | None = None) -> list[Contribution]:
        """Exact per-term contributions to the decision score for one clause.

        The returned contributions plus the intercept reconstruct the decision
        score exactly, which the test suite asserts to machine precision.
        """
        self._check()
        x = self.vectorizer.transform([text])
        weights = self.classifier.coef_[0]
        names = self.vectorizer.get_feature_names_out()

        _, cols = x.nonzero()
        contributions = [
            Contribution(term=names[j], weight=float(weights[j]), value=float(x[0, j]))
            for j in cols
        ]
        contributions.sort(key=lambda c: abs(c.contribution), reverse=True)
        return contributions[:top_k] if top_k else contributions

    @property
    def intercept(self) -> float:
        self._check()
        return float(self.classifier.intercept_[0])
