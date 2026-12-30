import numpy as np
import pytest

from app.core.generation import Claim, _clean_citations
from app.core.verification import NLIVerifier, VerificationStatus

# Fake NLI logits per source text, in the model's label order:
# contradiction, entailment, neutral
LOGITS = {"supports": [0, 9, 0], "contradicts": [9, 0, 0], "unrelated": [0, 0, 9]}


class FakeNLI:
    def predict(self, pairs):
        return [LOGITS[source] for source, _claim in pairs]


def _verify(citations: list[str]):
    verifier = NLIVerifier.__new__(NLIVerifier)
    verifier.model = FakeNLI()
    lookup = {name: name for name in LOGITS}
    [result] = verifier.verify_claims([Claim("a claim", citations)], lookup, 0.55, 0.40)
    return result


@pytest.mark.parametrize(
    ("citations", "expected"),
    [
        (["supports"], VerificationStatus.SUPPORTED),
        (["unrelated"], VerificationStatus.UNSUPPORTED),
        (["supports", "unrelated"], VerificationStatus.SUPPORTED),
        (["supports", "contradicts"], VerificationStatus.CONTRADICTED),
        ([], VerificationStatus.NO_CITATION),
        (["invented"], VerificationStatus.CITATION_NOT_FOUND),
        # used to be SUPPORTED, silently ignoring the invented id
        (["supports", "invented"], VerificationStatus.CITATION_NOT_FOUND),
        (["contradicts", "invented"], VerificationStatus.CONTRADICTED),
    ],
)
def test_status(citations, expected):
    assert _verify(citations).status == expected


def test_missing_citations_are_reported_next_to_the_real_check():
    result = _verify(["supports", "invented"])
    assert result.missing_citations == ["invented"]
    assert [c.chunk_id for c in result.citation_checks] == ["supports"]


def test_probabilities_follow_the_model_label_order():
    [check] = _verify(["supports"]).citation_checks
    assert check.entailment_prob == pytest.approx(np.exp(9) / (np.exp(9) + 2))


@pytest.mark.parametrize(
    ("raw", "cleaned"),
    [
        (None, []),
        ("doc-1", ["doc-1"]),
        (["[doc-1]", "doc-1", " doc-2 ", ""], ["doc-1", "doc-2"]),
    ],
)
def test_clean_citations(raw, cleaned):
    assert _clean_citations(raw) == cleaned
