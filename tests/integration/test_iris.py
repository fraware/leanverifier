"""Reconstruct every Iris row and replay a single file of 200 closed Lean goals."""

import json
import subprocess
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

from leanverifier.canonicalize import classify, margin_ok, score
from leanverifier.generator import _lean_rat, _lean_vec
from leanverifier.manifest import load_model_path, load_request_path
from scripts.audit_axioms import check_axiom_set, parse_axiom_blocks
from scripts.iris_replay import EPS, ROOT, case_name, encode, replay

pytestmark = pytest.mark.integration


def iris_goals() -> tuple[str, list[str]]:
    """Only numeric terms from validated manifests or Fractions enter Lean source."""
    lines = ["import LeanVerifier", "open LeanVerifier AffineBinaryClassifier"]
    names = []
    for fold, label in product(range(5), (0, 1)):
        output = replay(label, fold)
        prefix = case_name(label, fold)
        for key, value in output.items():
            assert (ROOT / f"{prefix}-{key}.json").read_bytes() == encode(value) + b"\n"
        model = load_model_path(ROOT / f"{prefix}-model.json")
        request = load_request_path(ROOT / f"{prefix}-request.json")
        assert model.digest == request.model_digest and request.epsilon == EPS
        namespace = f"IrisPair{label}Fold{fold}"
        lines += [
            f"namespace {namespace}",
            "def M : AffineBinaryClassifier 2 := "
            f"⟨{_lean_vec(model.weights)}, {_lean_rat(model.bias)}⟩",
        ]
        records = output["heldout"]
        assert len(records) == 20
        selected = next((r for r in records if r["row"] == 106), records[0])
        assert request.reference_input == list(map(Fraction, selected["input"]))
        for i, record in enumerate(records):
            point = list(map(Fraction, record["input"]))
            center = score(model.weights, model.bias, point)
            assert str(center) == record["score"]
            assert margin_ok(model.weights, model.bias, point, EPS) == record["strict"]
            predicted = classify(model.weights, model.bias, point)
            assert (predicted == (record["label"] == label + 1)) == record["correct"]
            name = f"result{i}"
            names.append(f"{namespace}.{name}")
            neg = "" if record["stable"] else "¬ "
            lines += [
                f"def x{i} : Vec 2 := {_lean_vec(point)}",
                f"theorem {name} : score M x{i} = {_lean_rat(center)} ∧ "
                f"({neg}LocallyRobustAt M x{i} (1/10)) := by",
                f"  rw [robust_iff_endpoints M x{i} (1/10) (by norm_num)]",
                f"  norm_num [score, weightL1, Vec.l1Norm, M, x{i}, Fin.sum_univ_two]",
                f"#print axioms {name}",
            ]
        lines.append(f"end {namespace}")
    return "\n".join(lines) + "\n", names


def test_iris_reconstruction() -> None:
    source, names = iris_goals()
    assert len(set(names)) == 200
    assert source.count("¬ LocallyRobustAt") == 12
    assert [
        r["row"] for r in json.loads((ROOT / "1-2-heldout.json").read_text()) if not r["stable"]
    ] == [70]
    errors = [
        r["row"]
        for fold in range(5)
        for r in replay(1, fold)["heldout"]
        if r["stable"] and not r["correct"]
    ]
    assert errors == [106]


@pytest.mark.lean
@pytest.mark.positive
def test_iris_certificates(tmp_path: Path) -> None:
    source, names = iris_goals()
    file = tmp_path / "Iris.lean"
    file.write_text(source, encoding="utf-8")
    result = subprocess.run(
        ["lake", "env", "lean", str(file)],
        cwd=ROOT.parents[1],
        capture_output=True,
        text=True,
        timeout=600,
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    blocks = parse_axiom_blocks(log)
    errors: list[str] = []
    for name in names:
        assert name in blocks, log
        check_axiom_set(name, blocks[name], errors)
    assert not errors, errors
