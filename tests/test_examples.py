"""Keeps the worked use cases in docs/USE_CASES.md and examples/ in step with the code."""
from pathlib import Path

import pytest

from examples import run_offline

USE_CASES = Path(__file__).parent.parent / "docs" / "USE_CASES.md"
NAMES = [case["name"] for case in run_offline.load_cases()]

EXPECTED_STATUSES = {
    "papers": ["SUPPORTED", "SUPPORTED", "UNSUPPORTED"],
    "citation": ["CONTRADICTED", "UNSUPPORTED", "NO_CITATION"],
    "contract": ["SUPPORTED", "UNSUPPORTED", "CITATION_NOT_FOUND"],
}


@pytest.fixture(scope="module")
def reports():
    return run_offline.run()


def test_every_case_has_expected_statuses():
    assert set(NAMES) == set(EXPECTED_STATUSES)


@pytest.mark.parametrize("name", NAMES)
def test_claims_get_the_expected_status(reports, name):
    claim_lines = reports[name].split("Claims:\n")[1].splitlines()[::2]
    assert [line.split(":")[0].strip() for line in claim_lines] == EXPECTED_STATUSES[name]


@pytest.mark.parametrize("name", NAMES)
def test_documented_command_and_output_are_current(monkeypatch, capsys, name):
    monkeypatch.setattr("sys.argv", ["run_offline", name])
    run_offline.main()
    page = USE_CASES.read_text(encoding="utf-8")
    assert f"```bash\npython -m examples.run_offline {name}\n```" in page
    assert f"```text\n{capsys.readouterr().out}```" in page


# The NLI stand-in does not read the documents, so the statuses would stay the
# same if a document stopped matching its hand-written verdicts. These are the
# sentences that the verdicts and the explanations in USE_CASES.md rely on.
RELIED_ON = {
    "greenhouse_study.md": ["Stem height did not differ between the two groups.", "Flavour was not measured."],
    "field_study.md": ["Basil under shade cloth grew taller than uncovered basil."],
    "services_agreement.md": [
        "Either party may end this agreement by giving sixty days written notice.",
        "Interest does not accrue on late payments.",
    ],
}


@pytest.mark.parametrize("filename", RELIED_ON)
def test_documents_still_say_what_the_scripted_verdicts_assume(filename):
    text = (run_offline.EXAMPLES / filename).read_text(encoding="utf-8")
    for sentence in RELIED_ON[filename]:
        assert sentence in text


def test_example_documents_are_labelled_synthetic():
    documents = list(run_offline.EXAMPLES.glob("*.md"))
    assert documents
    for path in documents:
        assert "(synthetic example)" in path.read_text(encoding="utf-8").splitlines()[0]
