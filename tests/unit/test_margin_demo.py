"""Cross-check the dependency-free example against the classifier and every corner."""

import json
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

from leanverifier.canonicalize import classify, linf_ball, margin_ok, score
from scripts.margin_demo import interval, main

pytestmark = pytest.mark.unit


def test_example_matches_checkout(capsys: pytest.CaptureFixture[str]) -> None:
    root = Path(__file__).resolve().parents[2] / "examples" / "affine_binary"
    model = json.loads((root / "model.json").read_text())
    request = json.loads((root / "request.json").read_text())
    assert model["weights"] == ["1", "1", "-2"] and model["bias"] == "0"
    assert request["reference_input"] == ["2", "0", "0"] and request["epsilon"] == "1/10"
    main()
    lines = capsys.readouterr().out.splitlines()
    assert any(
        "range [0, 4]  strict premise unmet  label flips at (3/2, -1/2, 1/2)" in line
        for line in lines
    )
    assert any("range [-4, 0]  strict premise unmet  stable" in line for line in lines)


def test_corner_extrema_and_threshold() -> None:
    values = tuple(map(Fraction, (-1, 0, 1)))
    for weights in product(values, repeat=2):
        for point in product(values, repeat=2):
            for bias, radius in product(values, [Fraction(), Fraction(1, 2), Fraction(1)]):
                center, low, high, corner = interval(weights, bias, point, radius)
                w, x = list(weights), list(point)
                scores = [
                    score(w, bias, [x[0] + a, x[1] + b])
                    for a, b in product((-radius, radius), repeat=2)
                ]
                assert (low, high) == (min(scores), max(scores))
                assert center == score(w, bias, x)
                assert margin_ok(w, bias, x, radius) == (abs(center) > high - center)
                assert linf_ball(x, radius, list(corner))
                flip = classify(w, bias, list(corner)) != classify(w, bias, x)
                assert flip == (low <= 0 < high)


def test_invalid_box() -> None:
    with pytest.raises(ValueError):
        interval((), Fraction(), (), Fraction(-1))
    with pytest.raises(ValueError):
        interval((Fraction(1),), Fraction(), (), Fraction())
