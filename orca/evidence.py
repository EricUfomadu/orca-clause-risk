"""Evidence spans located in the original clause text.

An attorney verifying a risk flag needs to know *which words* drove it, at
which character positions, so the passage can be read in context. A list of
influential n-grams without offsets is not verifiable: the reader has to search
the clause themselves and hope the match is the one the model meant.

Every span returned here is checked against the source string before it is
emitted. If the offsets do not reproduce the term, the span is dropped rather
than returned unverified. Silently returning a span whose offsets are wrong
would point a verifying attorney at the wrong language, which is worse than
returning nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .model import ClauseRiskModel


@dataclass
class EvidenceSpan:
    """A term located in the source text, with its exact contribution."""

    term: str
    start: int
    end: int
    contribution: float
    surface: str

    def verifies_against(self, text: str) -> bool:
        """True if the offsets actually reproduce the surface form."""
        return text[self.start : self.end] == self.surface

    def __str__(self) -> str:
        direction = "risk" if self.contribution > 0 else "mitigating"
        return f"[{self.start}:{self.end}] {self.surface!r} ({direction} {self.contribution:+.4f})"


def _locate(text: str, term: str) -> tuple[int, int] | None:
    """Find a TF-IDF term in the source text, tolerating case and whitespace.

    The vectorizer lowercases and splits on token boundaries, so the feature
    'unlimited indemnity' must be matched against source text that may read
    'Unlimited  Indemnity' across a line break. A plain str.find on the
    lowercased text would return an offset valid for a string the caller does
    not have, so we search with a whitespace-flexible pattern on the original.
    """
    tokens = term.split()
    pattern = r"\b" + r"\s+".join(re.escape(t) for t in tokens) + r"\b"
    match = re.search(pattern, text, flags=re.IGNORECASE)
    return (match.start(), match.end()) if match else None


def evidence_spans(
    model: ClauseRiskModel,
    text: str,
    top_k: int = 5,
    risk_only: bool = False,
) -> list[EvidenceSpan]:
    """Return the highest-contribution terms, located and verified in `text`."""
    spans: list[EvidenceSpan] = []

    for contribution in model.attribute(text):
        if len(spans) >= top_k:
            break
        if risk_only and contribution.contribution <= 0:
            continue

        located = _locate(text, contribution.term)
        if located is None:
            # The term is in the feature space but not findable in this
            # surface string. Dropped rather than reported at offset zero.
            continue

        start, end = located
        span = EvidenceSpan(
            term=contribution.term,
            start=start,
            end=end,
            contribution=contribution.contribution,
            surface=text[start:end],
        )
        if span.verifies_against(text):
            spans.append(span)

    return spans


def highlight(text: str, spans: list[EvidenceSpan], marker: str = "**") -> str:
    """Render the clause with evidence spans marked, for terminal display."""
    ordered = sorted(spans, key=lambda s: s.start, reverse=True)
    out = text
    used: list[tuple[int, int]] = []
    for span in ordered:
        if any(span.start < e and s < span.end for s, e in used):
            continue  # skip overlapping spans rather than nesting markers
        out = out[: span.start] + marker + out[span.start : span.end] + marker + out[span.end :]
        used.append((span.start, span.end))
    return out
