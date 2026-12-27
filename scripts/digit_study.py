"""Generate one closed Lean study from digit literals and candidate exports."""

import argparse
import json
from itertools import combinations
from math import gcd
from pathlib import Path

from scripts.digit_certificates import PRELUDE
from scripts.digits_replay import ROOT, Point, fit, rows

FIELDS = ("n", "correct", "stable", "both", "bounded", "bounded_both")


def counts(record: dict[str, int]) -> str:
    return "⟨" + ", ".join(str(record.get(key, 0)) for key in FIELDS) + "⟩"


def coefficients(a: tuple[int, Point], b: tuple[int, Point]) -> tuple[list[int], int, int]:
    na, sa = a
    nb, sb = b
    pairs = [(x * nb, y * na) for x, y in zip(sa, sb, strict=True)]
    w = [2 * na * nb * (y - x) for x, y in pairs]
    bias = sum(x**2 - y**2 for x, y in pairs)
    divisor = gcd(*w, bias) or 1
    return [t // divisor for t in w], bias // divisor, divisor


def prelude() -> str:
    return (
        "import Mathlib.Tactic.FieldSimp\n"
        + PRELUDE.read_text(encoding="utf-8")
        + PRELUDE.with_name("DigitStudy.lean").read_text(encoding="utf-8")
    )


def study() -> str:
    data = rows()
    records = json.loads((ROOT / "pair_folds.json").read_bytes())
    reports = {
        (r["fold"], r["low"], r["high"]): counts(r)
        for r in records
        if r["dim"] == 64 and r["radius"] == 2
    }
    parts = [prelude(), "namespace Population\nopen DigitStudy\nset_option maxHeartbeats 60000000"]
    branches = ["def db : Data"]
    for digit in range(10):
        group = [list(x) for _, k, _, x in data if k == digit]
        # Small declarations keep the Lean compiler stack bounded. Flatten
        # contiguous blocks in CSV order before assigning within-class folds.
        blocks = []
        for start in range(0, len(group), 8):
            block = f"pixels_{digit}_{start}"
            parts.append(f"def {block} : List Pixels := {group[start : start + 8]}")
            blocks.append(block)
        branches.append(f"  | {digit} => List.flatten [{', '.join(blocks)}]")
    parts.extend([*branches, "  | _ => []"])
    names = []
    for fold in range(5):
        stats = [fit([x for _, k, f, x in data if k == d and f != fold]) for d in range(10)]
        for digit, (n, sums) in enumerate(stats):
            parts.append(f"""theorem train_{fold}_{digit} :
    train (db {digit}) {fold} = (⟨{n}, {list(sums)}⟩ : Stats) := by decide +kernel""")
        for low, high in combinations(range(10), 2):
            key = fold, low, high
            name = f"job_{fold}_{low}_{high}"
            names.append(name)
            na, sa = stats[low]
            nb, sb = stats[high]
            ab = list(zip(sa, sb, strict=True))
            w, bias, divisor = coefficients(stats[low], stats[high])
            if key == (0, 3, 8):
                for kind in ("flip", "stable"):
                    fixture = json.loads((ROOT / f"64-{kind}-model.json").read_bytes())
                    if w != list(map(int, fixture["weights"])) or bias != int(fixture["bias"]):
                        raise ValueError("Published model differs from training export")
            parts.append(f"""def {name} : Job :=
  ⟨{fold}, {low}, {high}, ⟨{na}, {nb}, {ab}, {w}, {bias}, {divisor}⟩, {reports[key]}⟩
theorem cert_{name} : Certified db {name} := by
  apply certify
  · exact (train_{fold}_{low}).trans (by decide +kernel)
  · exact (train_{fold}_{high}).trans (by decide +kernel)
  · decide +kernel
  · decide +kernel
  · decide +kernel
""")
    parts.append(f"""def rest{len(names)} : List Job := []
theorem done{len(names)} : ∀ j ∈ rest{len(names)}, Certified db j := by simp [rest{len(names)}]""")
    for i, name in reversed(list(enumerate(names))):
        parts.append(f"""def rest{i} := {name} :: rest{i + 1}
theorem done{i} : ∀ j ∈ rest{i}, Certified db j :=
  extend db {name} rest{i + 1} cert_{name} done{i + 1}""")
    parts.append("""theorem population :
    Study db rest0 ⟨16173, 15864, 13358, 13336, 14048, 14013⟩ :=
  ⟨by decide +kernel, done0, by decide +kernel⟩

#print axioms population
end Population
""")
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as file:
        file.write(study())


if __name__ == "__main__":
    main()
