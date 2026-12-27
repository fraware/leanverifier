"""Reproduce the paired rational nearest-centroid examples using Python 3.11+."""

import argparse
import csv
import hashlib
import json
from fractions import Fraction
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "examples" / "iris"
DIGEST = "f13ffa8fdd56fd8e6c8d16d4081a3fbd3114bcd0aae4256c43205169cd9d1449"
EPS = Fraction(1, 10)
Point = tuple[Fraction, Fraction]


def encode(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def rows() -> list[tuple[int, Point, int]]:
    data = (ROOT / "iris.csv").read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Iris source digest mismatch")
    reader = csv.reader(data.decode("ascii").splitlines())
    next(reader)
    return [(i, (Fraction(r[2]), Fraction(r[3])), int(r[4])) for i, r in enumerate(reader)]


def replay(negative: int, fold: int = 0) -> dict[str, object]:
    """Score the held-out rows. The higher species index is the positive class."""
    pair = (negative, negative + 1)
    sample = [(i, x, y) for i, x, y in rows() if y in pair]
    train = [(x, y) for i, x, y in sample if i % 5 != fold]
    test = [(i, x, y) for i, x, y in sample if i % 5 == fold]
    means = []
    for label in pair:
        group = [x for x, y in train if y == label]
        if len(group) != 40:
            raise ValueError("Unexpected class size")
        means.append(tuple(sum(axis, Fraction()) / len(group) for axis in zip(*group, strict=True)))
    a, b = means
    weights = [2 * (v - u) for u, v in zip(a, b, strict=True)]
    bias = sum(u * u - v * v for u, v in zip(a, b, strict=True))
    model = dict(
        schema_version="leanverifier.model.v1",
        model_kind="affine_binary",
        dimension=2,
        weights=list(map(str, weights)),
        bias=str(bias),
    )
    digest = "sha256:" + hashlib.sha256(encode(model)).hexdigest()
    results = []
    for index, point, label in test:
        center = bias + sum(w * x for w, x in zip(weights, point, strict=True))
        spread = EPS * sum(map(abs, weights))

        # Cross-check using squared distances, independently of affine expansion.
        def difference(z: tuple[Fraction, ...]) -> Fraction:
            return sum((x - u) ** 2 - (x - v) ** 2 for x, u, v in zip(z, a, b, strict=True))

        values = [
            difference((point[0] + i, point[1] + j)) for i, j in product((-EPS, EPS), repeat=2)
        ]
        if (min(values), difference(point), max(values)) != (
            center - spread,
            center,
            center + spread,
        ):
            raise ArithmeticError("Disagreement with squared-distance extrema")
        results.append(
            dict(
                row=index,
                input=list(map(str, point)),
                label=label,
                score=str(center),
                correct=(center > 0) == (label == pair[1]),
                strict=abs(center) > spread,
                stable=center - spread > 0 or center + spread <= 0,
            )
        )
    # Select the stable error for a directly replayable CLI example.
    first = next((x for i, x, _ in test if i == 106), test[0][1])
    request = dict(
        schema_version="leanverifier.request.v1",
        dimension=2,
        model_digest=digest,
        epsilon=str(EPS),
        reference_input=list(map(str, first)),
    )
    return {"model": model, "request": request, "heldout": results}


def case_name(label: int, fold: int) -> str:
    """Preserve the original paths for the first split."""
    suffix = f"-fold{fold}" if fold else ""
    return f"{label}-{label + 1}{suffix}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="Write new fixtures to a fresh directory")
    args = parser.parse_args()
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
    for fold, label in product(range(5), (0, 1)):
        output = replay(label, fold)
        prefix = case_name(label, fold)
        for key, value in output.items():
            name = f"{prefix}-{key}.json"
            if args.write:
                (args.write / name).write_bytes(encode(value) + b"\n")
            elif (ROOT / name).read_bytes() != encode(value) + b"\n":
                raise ValueError(f"Fixture mismatch: {name}")
        records = output["heldout"]
        counts = {key: sum(r[key] for r in records) for key in ("correct", "strict", "stable")}
        counts["correct_and_stable"] = sum(r["correct"] and r["stable"] for r in records)
        print(f"Fold {fold}, classes {label}/{label + 1}, n={len(records)}: {counts}")


if __name__ == "__main__":
    main()
