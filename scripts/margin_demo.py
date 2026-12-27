"""Explore the bundled affine example with Python 3.11+ and no dependencies.

This fixed educational example does not validate external models, invoke Lean,
or issue verification evidence. All computations use exact rational numbers.
"""

from fractions import Fraction


def interval(
    weights: tuple[Fraction, ...],
    bias: Fraction,
    point: tuple[Fraction, ...],
    radius: Fraction,
) -> tuple[Fraction, Fraction, Fraction, tuple[Fraction, ...]]:
    """Return center score, extrema and the corner nearest a possible label flip."""
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    center = bias + sum((w * x for w, x in zip(weights, point, strict=True)), Fraction())
    spread = radius * sum(map(abs, weights), Fraction())
    # Each term is extremized independently on its own closed interval.
    # A positive center needs the minimum. A nonpositive center needs the maximum.
    direction = -1 if center > 0 else 1
    corner = tuple(
        x + direction * radius * ((w > 0) - (w < 0)) for w, x in zip(weights, point, strict=True)
    )
    return center, center - spread, center + spread, corner


def main() -> None:
    """Compare the shipped input and its reflection across the decision boundary."""
    weights = tuple(map(Fraction, (1, 1, -2)))
    print("Score = x1 + x2 - 2*x3. Only a strictly positive score is true.")
    print("Exact arithmetic demonstration only. No Lean certificate is issued.")
    for radius in (Fraction(1, 10), Fraction(1, 2), Fraction(3, 5)):
        print(f"\nClosed box radius {radius}")
        for first in (2, -2):
            point = tuple(map(Fraction, (first, 0, 0)))
            center, low, high, corner = interval(weights, Fraction(), point, radius)
            strict = abs(center) > high - center
            flip = low <= 0 if center > 0 else high > 0
            premise = "met" if strict else "unmet"
            outcome = "stable throughout the box"
            if flip:
                coordinates = ", ".join(map(str, corner))
                outcome = f"label flips at ({coordinates})"
            print(
                f"  score {center!s:>2}  range [{low}, {high}]  strict premise {premise}  {outcome}"
            )


if __name__ == "__main__":
    main()
