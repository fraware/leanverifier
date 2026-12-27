"""Reconstruct radius-two verdict reversals and emit kernel-checkable Lean terms."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from math import gcd
from pathlib import Path

from scripts.digits_replay import ROOT, Point, encode, rows

PRELUDE = Path(__file__).with_name("DigitCertificate.lean")


@dataclass(frozen=True)
class Case:
    fold: int
    low: int
    high: int
    row: int
    weights: Point
    bias: int
    pixels: Point
    correct: bool

    @property
    def name(self) -> str:
        return f"case_{self.fold}_{self.low}_{self.high}_{self.row}"


def cases() -> list[Case]:
    """Independently fit the 225 models and check every pair-fold against replay."""
    data = rows()
    records = json.loads((ROOT / "pair_folds.json").read_bytes())
    expected = {
        (r["fold"], r["low"], r["high"]): (r["n"], r["stable"], r["bounded"])
        for r in records
        if r["dim"] == 64 and r["radius"] == 2
    }
    selected = []
    observed = {}
    for fold in range(5):
        groups = [[x for _, k, f, x in data if f != fold and k == d] for d in range(10)]
        for low, high in combinations(range(10), 2):
            # Use a common denominator for both means, then clear the squared norm.
            a, b = groups[low], groups[high]
            scale = len(a) * len(b)
            pairs = [
                (sum(u) * len(b), sum(v) * len(a))
                for u, v in zip(zip(*a, strict=True), zip(*b, strict=True), strict=True)
            ]
            raw = [2 * scale * (v - u) for u, v in pairs]
            intercept = sum((u - v) * (u + v) for u, v in pairs)
            divisor = gcd(*raw, intercept) or 1
            w = tuple(t // divisor for t in raw)
            bias = intercept // divisor
            n = full = clipped = 0
            for row, label, f, x in data:
                if f != fold or label not in (low, high):
                    continue
                n += 1
                center = bias + sum(t * p for t, p in zip(w, x, strict=True))
                radius = 2 * sum(map(abs, w))
                if center > radius or center <= -radius:
                    full += 1
                left = right = bias
                for t, p in zip(w, x, strict=True):
                    u, v = t * max(0, p - 2), t * min(16, p + 2)
                    left += min(u, v)
                    right += max(u, v)
                if left > 0 or right <= 0:
                    clipped += 1
                    if -radius < center <= radius:
                        correct = (center > 0) == (label == high)
                        selected.append(Case(fold, low, high, row, w, bias, x, correct))
                elif center > radius or center <= -radius:
                    raise ArithmeticError("Clipping lost a stable decision")
            observed[fold, low, high] = n, full, clipped
    if observed != expected or len(selected) != 690 or len({c.name for c in selected}) != 690:
        raise ValueError("Unexpected pair-fold totals or repeated decision")
    return selected


def render(batch: list[Case]) -> str:
    """Bind each proof to its original integer weights, intercept and 64 pixels."""
    parts = [PRELUDE.read_text(encoding="utf-8"), "namespace DigitBatch", "open DigitCertificate"]
    for c in batch:
        coords = ", ".join(f"({w}, {x})" for w, x in zip(c.weights, c.pixels, strict=True))
        parts.append(f"""def {c.name}_data : List (Int × Int) := [{coords}]
theorem {c.name} : Reversal {c.name}_data ({c.bias}) :=
  sound _ _ (by decide +kernel)
#print axioms {c.name}
""")
    return "\n".join([*parts, "end DigitBatch", ""])


def digest(selected: list[Case]) -> str:
    return hashlib.sha256(encode([vars(c) for c in selected])).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write Lean modules to a new directory")
    args = parser.parse_args()
    selected = cases()
    print(len(selected), "decisions,", len({c.row for c in selected}), "rows")
    print(Counter(c.correct for c in selected), digest(selected))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for start in range(0, len(selected), 30):
            path = args.out / f"Batch{start:03d}.lean"
            path.write_text(render(selected[start : start + 30]), encoding="utf-8")


if __name__ == "__main__":
    main()
