"""Check the fully enumerated study and its transitive Lean dependencies."""

import subprocess
from pathlib import Path

import pytest

from scripts.audit_axioms import check_axiom_set, parse_axiom_blocks
from scripts.digit_study import prelude, study
from scripts.digits_replay import ROOT

pytestmark = pytest.mark.integration


def test_study_layout() -> None:
    source = study()
    assert source.count("theorem train_") == 50
    assert source.count("theorem cert_job_") == 225
    assert source.count("theorem population") == 1


@pytest.mark.lean
@pytest.mark.positive
def test_population(tmp_path: Path) -> None:
    source = study()
    # Fail early on generic proof errors before evaluating the whole corpus.
    sample = source.split("def job_0_0_2 :", 1)[0] + "end Population\n"
    for name, text, timeout in [
        ("Theory", prelude(), 180),
        ("Sample", sample, 600),
        ("Study", source, 5400),
    ]:
        path = tmp_path / f"{name}.lean"
        path.write_text(text, encoding="utf-8")
        result = subprocess.run(
            ["lake", "env", "lean", "-j2", str(path)],
            cwd=ROOT.parents[1],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        log = result.stdout + result.stderr
        if result.returncode:
            pytest.fail(f"{name}\n{log[:7000]}", pytrace=False)
        blocks = parse_axiom_blocks(log)
        expected = {"DigitCertificate.sound", "DigitStudy.nearest", "DigitStudy.accurate"}
        if name == "Study":
            expected.add("Population.population")
        assert set(blocks) == expected, log[:1500]
        errors: list[str] = []
        for decl, axioms in blocks.items():
            check_axiom_set(decl, axioms, errors)
        assert not errors, errors
