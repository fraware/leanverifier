"""Audit every distinct radius-two reversal, including incorrectly labeled points."""

import subprocess
from pathlib import Path

import pytest

from scripts.audit_axioms import check_axiom_set, parse_axiom_blocks
from scripts.digit_certificates import cases, digest, render
from scripts.digits_replay import ROOT

pytestmark = pytest.mark.integration


def test_reversal_population() -> None:
    selected = cases()
    assert len({c.row for c in selected}) == 516
    assert sum(c.correct for c in selected) == 677
    assert digest(selected) == "8708da4ad5725ec760afbe5400693877dae0b751fdea0f1768f0a7e5c11371d7"


@pytest.mark.lean
@pytest.mark.positive
def test_reversal_certificates(tmp_path: Path) -> None:
    selected = cases()
    audited: set[str] = set()
    for start in range(0, len(selected), 30):
        batch = selected[start : start + 30]
        file = tmp_path / f"Batch{start:03d}.lean"
        file.write_text(render(batch), encoding="utf-8")
        result = subprocess.run(
            ["lake", "env", "lean", str(file)],
            cwd=ROOT.parents[1],
            capture_output=True,
            text=True,
            timeout=600,
        )
        log = result.stdout + result.stderr
        if result.returncode:
            pytest.fail(f"{file.name}\n{log[:6000]}", pytrace=False)
        blocks = parse_axiom_blocks(log)
        expected = {"DigitBatch." + c.name for c in batch}
        assert set(blocks) == expected | {"DigitCertificate.sound"}, log[:1500]
        errors: list[str] = []
        for name, axioms in blocks.items():
            check_axiom_set(name, axioms, errors)
        assert not errors, errors
        assert audited.isdisjoint(expected)
        audited.update(expected)
    assert len(audited) == 690
