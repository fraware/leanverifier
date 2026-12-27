"""Audit failures for incomplete, ambiguous or mismatched declaration reports."""

from pathlib import Path
from unittest.mock import patch

from scripts import audit_axioms as audit


def test_auditor_distribution_parity() -> None:
    root = Path(__file__).resolve().parents[2]
    packaged = root / "src/leanverifier/resources/scripts/generated_axiom_audit.py"
    assert packaged.read_text(encoding="utf-8") == (root / "scripts/audit_axioms.py").read_text(
        encoding="utf-8"
    )


def test_public_inventory_requires_qualified_name(tmp_path: Path) -> None:
    name = audit.LIBRARY_THEOREM_NAMES[0]
    for prefix in ("", "Other."):
        other = prefix + name.rsplit(".", 1)[1]
        log = f"'{other}' does not depend on any axioms"
        errors: list[str] = []
        with patch.object(audit, "run_library_axiom_prints", return_value=log):
            audit.audit_library_theorems(tmp_path, errors)
        assert len(errors) == len(audit.LIBRARY_THEOREM_NAMES)
        assert name in errors[0]


def test_generated_requires_expected_namespace(tmp_path: Path) -> None:
    example = tmp_path / "Demo.lean"
    example.write_text("namespace Demo\nend Demo\n", encoding="utf-8")
    log = "\n".join(
        f"'Other.{n}' depends on axioms: [propext]" for n in audit.GENERATED_LOCAL_NAMES
    )
    errors: list[str] = []
    with patch.object(audit, "run_generated_axiom_prints", return_value=log):
        audit.audit_generated_file(tmp_path, example, errors)
    assert len(errors) == len(audit.GENERATED_LOCAL_NAMES)


def test_later_line_cannot_hide_disallowed_dependency() -> None:
    log = "'Demo.certified' depends on axioms: [unexpected]\n"
    log += "'Demo.certified' does not depend on any axioms"
    assert audit.parse_axiom_blocks(log) == {"Demo.certified": {"unexpected"}}
