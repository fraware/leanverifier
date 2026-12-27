"""Contract tests for the exact closed-box decision and the legacy strict path."""

import json
from fractions import Fraction
from itertools import product
from pathlib import Path
from unittest.mock import patch

import pytest

from leanverifier.canonicalize import score
from leanverifier.cli import main
from leanverifier.errors import InvalidInputError
from leanverifier.evidence import checksum_lines, inspect_bundle
from leanverifier.generator import counterexample
from leanverifier.manifest import parse_model, parse_request
from tests.fixtures.builders import make_model, make_request

pytestmark = pytest.mark.integration


def diagnostics(out: Path) -> str:
    """Surface elaboration errors even on disposable CI runners."""
    return "\n".join(
        (out / name).read_text(encoding="utf-8")[-4000:]
        for name in ("generated-module.log", "lean-build.log", "axiom-report.txt")
        if (out / name).is_file()
    )


def inputs(root: Path, center: int) -> list[str]:
    model = make_model([1, -1])
    request = make_request(model, [center, 0], "1/2")
    m, r = root / "model.json", root / "request.json"
    m.write_text(json.dumps(model))
    r.write_text(json.dumps(request))
    return ["--model", str(m), "--request", str(r)]


def test_endpoint_against_vertices() -> None:
    for weights in product((-1, 0, 1), repeat=2):
        for bias, x, eps in product((-1, 0, 1), product((-1, 0, 1), repeat=2), ("0", "1/2", "1")):
            raw = make_model(list(weights), bias)
            model = parse_model(raw)
            req = parse_request(make_request(raw, list(x), eps))
            corner = counterexample(model, req)

            def label(z: list[Fraction], model=model) -> bool:
                return score(model.weights, model.bias, z) > 0

            values = {
                label(list(z))
                for z in product(*[(v - req.epsilon, v + req.epsilon) for v in req.reference_input])
            }
            assert (corner is None) == (values == {label(req.reference_input)})
            if corner:
                point = list(map(Fraction, corner))
                assert label(point) != label(req.reference_input)
                assert all(
                    abs(a - b) <= req.epsilon
                    for a, b in zip(point, req.reference_input, strict=True)
                )


@pytest.mark.parametrize(("stage", "expected"), [(0, 4), (1, 4), (2, 5)])
def test_no_verdict_on_failure(tmp_path: Path, stage: int, expected: int) -> None:
    out = tmp_path / "bundle"
    with (
        patch("leanverifier.cli.materialize_lean_project", return_value=tmp_path),
        patch("leanverifier.cli._run_captured", side_effect=[(0, "ok")] * stage + [(1, "failed")]),
    ):
        assert main(["verify", "--exact", *inputs(tmp_path, 1), "--output", str(out)]) == expected
    result = inspect_bundle(out)
    assert result["schema_version"] == "leanverifier.result.v2"
    assert result["status"] in ("build-failure", "axiom-failure")
    assert "counterexample" not in result


def test_inspect_recomputes_witness(tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    with (
        patch("leanverifier.cli.materialize_lean_project", return_value=tmp_path),
        patch("leanverifier.cli._run_captured", return_value=(0, "test double")),
    ):
        assert main(["verify", "--exact", *inputs(tmp_path, 1), "--output", str(out)]) == 9
    result = inspect_bundle(out)
    result["counterexample"] = ["1", "0"]
    (out / "verification-result.json").write_text(json.dumps(result))
    files = {p.name: p.read_bytes() for p in out.iterdir() if p.name != "checksums.sha256"}
    (out / "checksums.sha256").write_text(checksum_lines(files))
    with pytest.raises(InvalidInputError, match="counterexample mismatch"):
        inspect_bundle(out)


@pytest.mark.positive
@pytest.mark.lean
@pytest.mark.parametrize(("center", "code"), [(-1, 0), (1, 9), (0, 9)])
def test_exact_ties_and_replay(tmp_path: Path, center: int, code: int) -> None:
    args = inputs(tmp_path, center)
    out = tmp_path / "evidence"
    assert main(["verify", *args, "--output", str(tmp_path / "strict")]) == 2
    actual = main(["verify", "--exact", *args, "--output", str(out)])
    assert actual == code, diagnostics(out)
    result = inspect_bundle(out)
    assert result["status"] == ("verified" if code == 0 else "refuted")
    expected = {-1: None, 1: ["1/2", "1/2"], 0: ["1/2", "-1/2"]}
    assert result.get("counterexample") == expected[center]
    report = (out / "axiom-report.txt").read_text(encoding="utf-8")
    assert result["generated_module"] + ".certified" in report
    assert "robust_iff_endpoints" in report
    assert result["axiom_audit"] == "passed"
    assert main(["inspect", str(out), "--rerun"]) == 0


@pytest.mark.positive
@pytest.mark.lean
@pytest.mark.parametrize(("fold", "row", "code"), [(0, 70, 9), (1, 106, 0)])
def test_exact_iris_decisions(tmp_path: Path, fold: int, row: int, code: int) -> None:
    root = Path(__file__).resolve().parents[2] / "examples" / "iris"
    prefix = "1-2-fold1" if fold else "1-2"
    model = root / f"{prefix}-model.json"
    records = json.loads((root / f"{prefix}-heldout.json").read_bytes())
    point = next(record["input"] for record in records if record["row"] == row)
    request = tmp_path / "request.json"
    request.write_text(json.dumps(make_request(json.loads(model.read_bytes()), point, "1/10")))
    out = tmp_path / "bundle"
    args = ["verify", "--exact", "--model", str(model), "--request", str(request)]
    actual = main([*args, "--output", str(out)])
    assert actual == code, diagnostics(out)
    result = inspect_bundle(out)
    assert result.get("counterexample") == (["47/10", "17/10"] if row == 70 else None)
