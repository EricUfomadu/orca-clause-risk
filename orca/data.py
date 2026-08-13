"""Synthetic contract clauses with known risk labels.

Real contract corpora are confidential, so the package ships a generator
instead. Clauses are assembled from templates whose risk-bearing language is
known in advance, which makes two things testable that are otherwise matters of
opinion: whether the model's evidence spans actually point at the operative
language, and whether the reported error composition is accurate.

Each clause also carries a vintage year, used by the Reliance Card to report
temporal coverage. A model trained only on older drafting conventions may
degrade on newer ones, and a user cannot know that unless the training window
is disclosed.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

CATEGORIES = [
    "indemnification",
    "limitation_of_liability",
    "termination",
    "confidentiality",
    "assignment",
]

# Risk-bearing language. The model should learn these; the evidence spans
# should point at them.
RISKY_TEMPLATES = {
    "indemnification": [
        "Supplier shall indemnify, defend and hold harmless Customer against any and all claims without limitation, including claims arising from Customer's own negligence.",
        "The indemnifying party's obligations hereunder shall be uncapped and shall survive termination in perpetuity.",
        "Contractor agrees to unlimited indemnity for any third party claim regardless of fault or causation.",
    ],
    "limitation_of_liability": [
        "Notwithstanding anything to the contrary, Vendor's liability shall be unlimited for any breach of this Agreement.",
        "No cap on damages shall apply, and consequential damages are expressly recoverable by Customer.",
        "The parties agree that the limitation of liability set forth herein shall not apply to any claim whatsoever.",
    ],
    "termination": [
        "Customer may terminate this Agreement at any time for convenience without notice and without liability.",
        "Either party may terminate immediately upon any breach, however immaterial, with no cure period.",
        "This Agreement terminates automatically upon a change of control of Supplier without notice.",
    ],
    "confidentiality": [
        "Recipient's confidentiality obligations shall continue in perpetuity with no exclusions for publicly available information.",
        "All information disclosed shall be deemed confidential irrespective of marking or designation.",
        "Recipient waives any right to challenge the designation of information as confidential.",
    ],
    "assignment": [
        "Customer may assign this Agreement to any third party, including a competitor of Supplier, without consent.",
        "Supplier may not assign or delegate any rights hereunder under any circumstances, including by operation of law.",
        "Any purported assignment without prior written consent shall void this Agreement in its entirety.",
    ],
}

STANDARD_TEMPLATES = {
    "indemnification": [
        "Each party shall indemnify the other for third party claims arising from its own gross negligence or wilful misconduct, subject to the limitations set forth in Section 9.",
        "Indemnification obligations are conditioned on prompt written notice and the indemnified party's reasonable cooperation.",
        "The indemnifying party shall control the defence, provided that no settlement shall be entered without consent, such consent not to be unreasonably withheld.",
    ],
    "limitation_of_liability": [
        "Except for the excluded claims set forth below, each party's aggregate liability shall not exceed the fees paid in the twelve months preceding the claim.",
        "Neither party shall be liable for indirect, incidental or consequential damages, subject to the exceptions in Section 10.3.",
        "The liability cap shall be the greater of the fees paid or fifty thousand dollars, as agreed by the parties.",
    ],
    "termination": [
        "Either party may terminate for material breach upon thirty days written notice, provided the breaching party has failed to cure within that period.",
        "This Agreement may be terminated for convenience upon ninety days prior written notice to the other party.",
        "Upon termination, each party shall return or destroy the other party's confidential information within thirty days.",
    ],
    "confidentiality": [
        "Confidentiality obligations shall survive for three years following termination, excluding information that becomes publicly available through no fault of Recipient.",
        "Recipient shall protect Discloser's confidential information using the same degree of care it applies to its own, and in no event less than reasonable care.",
        "The obligations herein shall not apply to information independently developed without reference to the disclosed materials.",
    ],
    "assignment": [
        "Neither party may assign this Agreement without prior written consent, such consent not to be unreasonably withheld, except to a successor in interest.",
        "This Agreement shall bind and inure to the benefit of the parties and their permitted successors and assigns.",
        "Assignment to an affiliate is permitted upon written notice, provided the assignee assumes all obligations hereunder.",
    ],
}

# Genuinely contested language. These clauses combine risk-bearing and
# mitigating terms, and reasonable reviewers disagree about them. They are
# labelled by coin flip, which puts irreducible uncertainty into the lexical
# feature space rather than pretending every clause has a clean answer. This is
# what makes calibration and abstention do real work here: a model that is
# confident about these is wrong about its own reliability, not just about the
# label.
AMBIGUOUS_TEMPLATES = {
    "indemnification": [
        "Supplier shall indemnify Customer without limitation for third party intellectual property claims, provided that all other indemnity obligations remain subject to the cap in Section 9.",
        "The indemnity survives termination in perpetuity as to claims accrued before termination, and expires twelve months thereafter as to all others.",
    ],
    "limitation_of_liability": [
        "Liability shall be unlimited solely with respect to breaches of confidentiality; all other claims remain subject to the aggregate cap set forth herein.",
        "The cap shall not apply to claims arising from gross negligence, provided that consequential damages remain excluded in all cases.",
    ],
    "termination": [
        "Customer may terminate for convenience without notice during the first ninety days, after which thirty days written notice shall be required.",
        "Either party may terminate immediately upon material breach, provided that a cure period of ten days applies to payment defaults only.",
    ],
    "confidentiality": [
        "Confidentiality obligations continue in perpetuity as to trade secrets and for three years as to all other confidential information.",
        "All disclosed information shall be deemed confidential irrespective of marking, except for information Recipient can document as independently developed.",
    ],
    "assignment": [
        "Customer may assign to a successor in interest without consent, including a competitor of Supplier, provided the assignee assumes all obligations hereunder.",
        "Assignment requires prior written consent, except that either party may assign to an affiliate upon notice, and any other purported assignment is void.",
    ],
}

# Language whose presence should not move the prediction. Used to test that the
# classifier is not keying on boilerplate that happens to co-occur with risk.
NOISE = [
    " This Section shall be governed by the laws of the State of Delaware.",
    " Capitalised terms not defined herein have the meanings given in the Master Agreement.",
    " The parties acknowledge that they have had the opportunity to consult counsel.",
    " Headings are for convenience only and shall not affect interpretation.",
    "",
]


@dataclass
class Clause:
    text: str
    label: int  # 1 = risky, 0 = standard
    category: str
    year: int

    def as_row(self) -> dict:
        return {
            "text": self.text,
            "label": self.label,
            "category": self.category,
            "year": self.year,
        }


def generate(
    n: int = 900,
    risky_share: float = 0.4,
    ambiguous_share: float = 0.30,
    years: tuple[int, int] = (2014, 2022),
    label_noise: float = 0.05,
    seed: int = 5,
) -> list[Clause]:
    """Generate a labelled clause corpus.

    Args:
        n: number of clauses.
        risky_share: proportion labelled risky among unambiguous clauses.
        ambiguous_share: proportion drawn from the contested templates, whose
            labels are assigned by coin flip. This sets the irreducible error
            floor and is what gives abstention something to abstain from.
        years: inclusive vintage range for the drafting year.
        label_noise: proportion of labels flipped, so the task is not
            separable and calibration has something to do.
        seed: RNG seed.
    """
    rng = random.Random(seed)
    out: list[Clause] = []

    for _ in range(n):
        category = rng.choice(CATEGORIES)

        if rng.random() < ambiguous_share:
            text = rng.choice(AMBIGUOUS_TEMPLATES[category]) + rng.choice(NOISE)
            label = rng.randint(0, 1)
        else:
            risky = rng.random() < risky_share
            bank = RISKY_TEMPLATES if risky else STANDARD_TEMPLATES
            text = rng.choice(bank[category]) + rng.choice(NOISE)
            label = int(risky)

        if rng.random() < label_noise:
            label = 1 - label
        out.append(
            Clause(text=text, label=label, category=category, year=rng.randint(*years))
        )
    return out


def split(
    clauses: list[Clause], fractions: tuple[float, float, float] = (0.6, 0.2, 0.2), seed: int = 5
) -> tuple[list[Clause], list[Clause], list[Clause]]:
    """Split into train, calibration, and test sets.

    Three splits, not two. The calibration method is selected on the middle
    split; selecting it on the test split would report an optimistic error
    profile on the Reliance Card, which is exactly the failure the card exists
    to prevent.
    """
    rng = random.Random(seed)
    items = list(clauses)
    rng.shuffle(items)
    n = len(items)
    a = int(n * fractions[0])
    b = a + int(n * fractions[1])
    return items[:a], items[a:b], items[b:]
