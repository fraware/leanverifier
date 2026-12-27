"""Reproduce the paired digit study from a fixed CSV with integer arithmetic."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from itertools import combinations
from math import gcd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "examples" / "digits"
DIGEST = "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"
Point = tuple[int, ...]
Row = tuple[int, int, int, Point]


def encode(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def rows() -> list[Row]:
    """Assign folds by within-label occurrence before any pair selection."""
    raw = (ROOT / "digits.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected digits CSV")
    counts: Counter[int] = Counter()
    result = []
    for i, record in enumerate(csv.reader(raw.decode("ascii").splitlines())):
        *pixels, label = map(int, record)
        if len(pixels) != 64 or not 0 <= label <= 9 or not all(0 <= p <= 16 for p in pixels):
            raise ValueError(f"Bad record {i}")
        result.append((i, label, counts[label] % 5, tuple(pixels)))
        counts[label] += 1
    return result


def features(x: Point, dimension: int) -> Point:
    if dimension == 64:
        return x
    if dimension != 16:
        raise ValueError("Expected 16 or 64 features")
    return tuple(
        sum(x[j + d] for d in (0, 1, 8, 9)) for j in range(64) if j % 2 == 0 and j // 8 % 2 == 0
    )


def fit(training: list[Point]) -> tuple[int, Point]:
    return len(training), tuple(map(sum, zip(*training, strict=True)))


def dot(a: Point, b: Point) -> int:
    return sum(u * v for u, v in zip(a, b, strict=True))


def stable(lo: int, hi: int) -> bool:
    return lo > 0 or hi <= 0


def replay() -> dict[str, object]:
    data = rows()
    totals: Counter[tuple[int, int, str]] = Counter()
    files: dict[str, object] = {}
    pairs = []
    for dim in (16, 64):
        block = 64 // dim
        db = [(i, k, f, features(x, dim)) for i, k, f, x in data]
        for fold in range(5):
            train = [
                fit([x for _, k, f, x in db if k == label and f != fold]) for label in range(10)
            ]
            for low, high in combinations(range(10), 2):
                count_a, sum_a = train[low]
                count_b, sum_b = train[high]
                # Centroids a / scale and b / scale share the same denominator.
                scale = count_a * count_b
                a = tuple(v * count_b for v in sum_a)
                b = tuple(v * count_a for v in sum_b)
                w = tuple(2 * scale * (v - u) for u, v in zip(a, b, strict=True))
                bias = dot(a, a) - dot(b, b)
                divisor = gcd(*w, bias) or 1
                norm = sum(map(abs, w))
                stats: Counter[tuple[int, str]] = Counter()
                for row, label, f, x in db:
                    if f != fold or label not in (low, high):
                        continue
                    s = dot(w, x) + bias
                    correct = (s > 0) == (label == high)

                    def distance(z: Point, a: Point = a, b: Point = b, scale: int = scale) -> int:
                        return sum(
                            (scale * t - u) ** 2 - (scale * t - v) ** 2
                            for t, u, v in zip(z, a, b, strict=True)
                        )

                    if s != distance(x):
                        raise ArithmeticError("Centroid mismatch")
                    for radius in (1, 2, 3):
                        e = block * radius
                        # Cross-check both affine extrema using squared distances.
                        bounds = []
                        for direction in (-1, 1):
                            corner = tuple(
                                t + (direction * e if v >= u else -direction * e)
                                for t, u, v in zip(x, a, b, strict=True)
                            )
                            if distance(corner) != s + direction * e * norm:
                                raise ArithmeticError("Endpoint mismatch")
                            bounds.append(
                                distance(tuple(min(16 * block, max(0, t)) for t in corner))
                            )
                        robust = stable(s - e * norm, s + e * norm)
                        bounded = stable(*bounds)
                        if robust and not bounded:
                            raise ArithmeticError("Box inclusion violated")
                        for metric, flag in (
                            ("n", True),
                            ("correct", correct),
                            ("stable", robust),
                            ("both", correct and robust),
                            ("bounded", bounded),
                            ("bounded_both", correct and bounded),
                        ):
                            totals[dim, radius, metric] += int(flag)
                            stats[radius, metric] += int(flag)
                        if (low, high, fold, radius) == (3, 8, 0, 2):
                            prefix = f"{dim}-{'stable' if robust else 'flip'}"
                            if prefix + "-request" not in files:
                                model = dict(
                                    schema_version="leanverifier.model.v1",
                                    model_kind="affine_binary",
                                    dimension=dim,
                                    weights=[str(v // divisor) for v in w],
                                    bias=str(bias // divisor),
                                )
                                files[prefix + "-model"] = model
                                files[prefix + "-request"] = dict(
                                    schema_version="leanverifier.request.v1",
                                    model_digest="sha256:"
                                    + hashlib.sha256(encode(model)).hexdigest(),
                                    dimension=dim,
                                    reference_input=list(map(str, x)),
                                    epsilon=str(e),
                                )
                                files[prefix + "-case"] = dict(
                                    row=row,
                                    label=label,
                                    score=str(s // divisor),
                                    stable=robust,
                                    bounded=bounded,
                                    correct=correct,
                                )
                for radius in (1, 2, 3):
                    pairs.append(
                        dict(
                            dim=dim,
                            fold=fold,
                            low=low,
                            high=high,
                            radius=radius,
                            **{k: v for (r, k), v in stats.items() if r == radius},
                        )
                    )
    files["summary"] = [
        dict(dim=d, radius=r, **{k: v for (dd, rr, k), v in totals.items() if (dd, rr) == (d, r)})
        for d in (16, 64)
        for r in (1, 2, 3)
    ]
    files["pair_folds"] = pairs
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="Create fixtures in a new directory")
    args = parser.parse_args()
    outputs = replay()
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
    for name, obj in outputs.items():
        content = encode(obj) + b"\n"
        filename = name + ".json"
        if args.write:
            (args.write / filename).write_bytes(content)
        elif (ROOT / filename).read_bytes() != content:
            raise ValueError(f"Fixture mismatch: {filename}")
    print(json.dumps(outputs["summary"], indent=2))


if __name__ == "__main__":
    main()
