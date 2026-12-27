"""Reconstruct the digit study and check concrete high-dimensional CLI decisions."""

import json
from fractions import Fraction
from pathlib import Path

import pytest

from leanverifier.canonicalize import score
from leanverifier.cli import main
from leanverifier.evidence import inspect_bundle
from leanverifier.manifest import load_model_path, load_request_path
from scripts.digits_replay import ROOT, encode, features, replay, rows
from tests.fixtures.builders import make_model, make_request

pytestmark = pytest.mark.integration


def test_retrain_digits() -> None:
    data = rows()
    assert len(data) == 1797
    assert len({x for _, _, _, x in data}) == len(data)
    for name, obj in replay().items():
        assert (ROOT / f"{name}.json").read_bytes() == encode(obj) + b"\n"
    summary = json.loads((ROOT / "summary.json").read_bytes())
    assert len(summary) == 6
    for r in summary:
        assert r["n"] == 9 * len(data)
        assert r["both"] <= r["bounded_both"] <= r["correct"]
        assert r["stable"] <= r["bounded"] <= r["n"]
    for dim in (16, 64):
        for kind in ("flip", "stable"):
            key = f"{dim}-{kind}"
            case = json.loads((ROOT / f"{key}-case.json").read_bytes())
            model = load_model_path(ROOT / f"{key}-model.json")
            request = load_request_path(ROOT / f"{key}-request.json")
            _, label, fold, x = data[case["row"]]
            assert label == case["label"] and fold == 0
            assert list(features(x, dim)) == request.reference_input
            assert str(score(model.weights, model.bias, request.reference_input)) == case["score"]


def bounded_case(tmp_path: Path) -> tuple[Path, Path]:
    """Map row 123's clipped box onto [-1,1]^64 by a diagonal affine substitution."""
    model = load_model_path(ROOT / "64-flip-model.json")
    request = load_request_path(ROOT / "64-flip-request.json")
    x = request.reference_input
    e = request.epsilon
    assert x == list(rows()[123][3]) and e == 2
    lo = [max(Fraction(), v - e) for v in x]
    hi = [min(Fraction(16), v + e) for v in x]
    mid = [(u + v) / 2 for u, v in zip(lo, hi, strict=True)]
    half = [(v - u) / 2 for u, v in zip(lo, hi, strict=True)]
    assert all(
        c - h == left and c + h == right
        for c, h, left, right in zip(mid, half, lo, hi, strict=True)
    )
    bias = score(model.weights, model.bias, mid)
    assert (bias > 0) == (score(model.weights, model.bias, x) > 0)
    transformed = make_model([w * h for w, h in zip(model.weights, half, strict=True)], bias)
    m, r = tmp_path / "model.json", tmp_path / "request.json"
    m.write_bytes(encode(transformed))
    r.write_bytes(encode(make_request(transformed, [0] * 64, 1)))
    return m, r


@pytest.mark.lean
@pytest.mark.positive
@pytest.mark.parametrize("key", ["16-stable", "16-flip", "64-stable", "64-flip", "64-bounded"])
def test_digit_proof(tmp_path: Path, key: str) -> None:
    if key == "64-bounded":
        m, r = bounded_case(tmp_path)
    else:
        m, r = ROOT / f"{key}-model.json", ROOT / f"{key}-request.json"
    out = tmp_path / "result"
    code = main(["verify", "--exact", "--model", str(m), "--request", str(r), "--output", str(out)])
    assert code == (9 if key.endswith("flip") else 0), (out / "generated-module.log").read_text(
        encoding="utf-8"
    )[:3000]
    result = inspect_bundle(out)
    assert result["axiom_audit"] == "passed"
    assert result["generated_module"] + ".certified" in (out / "axiom-report.txt").read_text(
        encoding="utf-8"
    )
    if key == "64-flip":
        assert any(not 0 <= Fraction(v) <= 16 for v in result["counterexample"])
