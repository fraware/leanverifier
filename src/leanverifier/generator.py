"""Deterministic safe Lean module generator."""

from __future__ import annotations

import os
import re
import stat
import tempfile
from fractions import Fraction
from pathlib import Path

from leanverifier.canonicalize import canonicalize_rational, l1_norm, module_token, score
from leanverifier.errors import InvalidInputError
from leanverifier.limits import (
    CODE_RESOURCE_DIMENSION,
    CODE_RESOURCE_GENERATED_LEAN,
    CODE_SYMLINK_REJECTED,
    MAX_GENERATED_LEAN_BYTES,
)
from leanverifier.manifest import ModelManifest, RequestManifest

_MODULE_RE = re.compile(r"^GeneratedModel_[0-9a-f]{16}$")

# Mathlib `Fin.sum_univ_N` lemmas available via Algebra.BigOperators.Fin (to_additive).
_FIN_SUM_UNIV: dict[int, str] = {
    0: "Fin.sum_univ_zero",
    1: "Fin.sum_univ_one",
    2: "Fin.sum_univ_two",
    3: "Fin.sum_univ_three",
    4: "Fin.sum_univ_four",
    5: "Fin.sum_univ_five",
    6: "Fin.sum_univ_six",
    7: "Fin.sum_univ_seven",
    8: "Fin.sum_univ_eight",
}


def _fin_sum_lemma(n: int) -> str:
    """Return a Mathlib Fin sum-expansion lemma name for concrete dimension ``n``."""
    if n in _FIN_SUM_UNIV:
        return _FIN_SUM_UNIV[n]
    # Fallback: unfold via succ/zero (works for larger n with enough simp).
    return "Fin.sum_univ_succ, Fin.sum_univ_zero"


def _lean_rat(value: Fraction) -> str:
    s = canonicalize_rational(value)
    if "/" in s:
        num, den = s.split("/", 1)
        return f"({num} : Rat) / ({den} : Rat)"
    return f"({s} : Rat)"


def _lean_vec(values: list[Fraction]) -> str:
    """Emit an exact ``Fin n → Rat`` without ``![]`` / bang indexing.

    Matrix ``![…]`` notation requires extra Mathlib imports and is easy to
    misparse as boolean ``!``; Fin-pattern matches match the supported kernel.
    Dimension must be ≥ 1 (F-010); ``Fin 0`` is not a supported generator path.
    """
    if not values:
        raise InvalidInputError(
            "empty vectors are not supported (dimension must be >= 1)",
            code=CODE_RESOURCE_DIMENSION,
        )
    n = len(values)
    arms = "\n".join(f"    | ⟨{i}, _⟩ => {_lean_rat(v)}" for i, v in enumerate(values))
    return f"(fun (i : Fin {n}) =>\n  match i with\n{arms})"


def _cons_vec(values: list[Fraction]) -> str:
    """Build a total vector by length-indexed constructors, with no catch-all case."""
    parts = [
        f"(Fin.cons (α := fun _ => Rat) (n := {len(values) - i - 1}) ({_lean_rat(value)})"
        for i, value in enumerate(values)
    ]
    return "\n  ".join(parts) + " (fun _ : Fin 0 => (0 : Rat))" + ")" * len(parts)


def _large_exact_proof(dimension: int, corner: list[str] | None, center_positive: bool) -> str:
    """Unroll the finite sums before arithmetic so indices remain syntactic successors."""
    expand = "Fin.sum_univ_succ, Fin.sum_univ_zero, Fin.cons_zero, Fin.cons_succ"
    reduce = f"simp only [score, weightL1, Vec.l1Norm, M, x, eps, {expand}]"
    if corner is None:
        return f"""theorem certified : LocallyRobustAt M x eps := by
  rw [robust_iff_endpoints M x eps eps_nonneg]
  {reduce}
  norm_num"""
    witness = _cons_vec([Fraction(v) for v in corner])
    pos, nonpos = ("x", "candidatePoint") if center_positive else ("candidatePoint", "x")
    return f"""def candidatePoint : Vec {dimension} := {witness}

theorem certified : (¬ LocallyRobustAt M x eps) ∧ InLinfBall x eps candidatePoint ∧
    classify M candidatePoint ≠ classify M x := by
  refine ⟨?_, ?_, ?_⟩
  · rw [robust_iff_endpoints M x eps eps_nonneg]
    {reduce}
    norm_num
  · simp only [InLinfBall, Fin.forall_fin_succ, Fin.forall_fin_zero,
      x, candidatePoint, eps, Fin.cons_zero, Fin.cons_succ, abs_le]
    norm_num
  · have hp : 0 < score M {pos} := by
      simp only [score, M, {pos}, {expand}]
      norm_num
    have hn : ¬ 0 < score M {nonpos} := by
      simp only [score, M, {nonpos}, {expand}]
      norm_num
    simp only [classify, decide_eq_true hp, decide_eq_false hn] <;> decide"""


def counterexample(model: ModelManifest, request: RequestManifest) -> list[str] | None:
    """Return a label-changing corner, or None iff the whole box is stable."""
    x, eps = request.reference_input, request.epsilon
    center = score(model.weights, model.bias, x)
    radius = eps * l1_norm(model.weights)
    if center - radius > 0 or center + radius <= 0:
        return None
    corner = [
        v - eps if (w >= 0) == (center > 0) else v + eps
        for w, v in zip(model.weights, x, strict=True)
    ]
    if (score(model.weights, model.bias, corner) > 0) == (center > 0):
        raise InvalidInputError("computed corner does not change the label")
    return [str(v) for v in corner]


def render_module(
    model: ModelManifest,
    request: RequestManifest,
    *,
    module_name: str | None = None,
    exact: bool = False,
) -> tuple[str, str]:
    if model.dimension < 1 or request.dimension < 1:
        raise InvalidInputError(
            "dimension must be >= 1",
            code=CODE_RESOURCE_DIMENSION,
        )
    if model.dimension != request.dimension:
        raise InvalidInputError("model/request dimension mismatch")
    if request.model_digest != model.digest:
        raise InvalidInputError("request.model_digest does not match model")

    name = module_name or f"GeneratedModel_{module_token(model.digest)}"
    if not _MODULE_RE.fullmatch(name):
        raise InvalidInputError(f"illegal module name: {name}")

    large = exact and model.dimension > 8
    vector = _cons_vec if large else _lean_vec
    weights = vector(model.weights)
    bias = _lean_rat(model.bias)
    xref = vector(request.reference_input)
    eps = _lean_rat(request.epsilon)
    fin_sum = _fin_sum_lemma(model.dimension)

    corner = counterexample(model, request) if exact else None
    extra = ""
    if large:
        extra = (
            "\nimport Mathlib.Data.Fin.Tuple.Basic\n"
            "\nset_option maxHeartbeats 4000000\nset_option maxRecDepth 4096"
        )
        proof = _large_exact_proof(
            model.dimension, corner, score(model.weights, model.bias, request.reference_input) > 0
        )
    elif corner is not None:
        witness = _lean_vec([Fraction(v) for v in corner])
        # Split the absolute value before computing concrete rational inequalities.
        # Matching Fin coordinates mirrors the literal vectors' defining equations.
        bounds = "\n".join(
            f"    | ⟨{i}, _⟩ => norm_num [candidatePoint, x, eps]" for i in range(model.dimension)
        )
        pos, nonpos = (
            ("x", "candidatePoint")
            if score(model.weights, model.bias, request.reference_input) > 0
            else ("candidatePoint", "x")
        )
        proof = f"""def candidatePoint : Vec {model.dimension} := {witness}

theorem certified : (¬ LocallyRobustAt M x eps) ∧ InLinfBall x eps candidatePoint ∧
    classify M candidatePoint ≠ classify M x := by
  refine ⟨?_, ?_, ?_⟩
  · rw [robust_iff_endpoints M x eps eps_nonneg]
    norm_num [M, x, eps, weightL1, Vec.l1Norm, score, {fin_sum}]
  · intro i
    rw [abs_le]
    match i with
{bounds}
  · have hp : 0 < score M {pos} := by
      norm_num [score, M, {pos}, {fin_sum}]
    have hn : ¬ 0 < score M {nonpos} := by
      norm_num [score, M, {nonpos}, {fin_sum}]
    simp only [classify, decide_eq_true hp, decide_eq_false hn] <;> decide"""
    elif exact:
        proof = f"""theorem certified : LocallyRobustAt M x eps := by
  rw [robust_iff_endpoints M x eps eps_nonneg]
  norm_num [M, x, eps, weightL1, Vec.l1Norm, score, {fin_sum}]"""
    else:
        proof = f"""theorem margin_strict : eps * weightL1 M < |score M x| := by
  simp [M, x, eps, weightL1, Vec.l1Norm, score, {fin_sum}]
  try norm_num

theorem certified : LocallyRobustAt M x eps :=
  affine_margin_robustness M x eps eps_nonneg margin_strict"""
    theorem_module = "ExactBox" if exact else "AffineMarginRobustness"
    source = f"""/-
  Auto-generated by LeanVerifier. Do not edit.
  model_digest: {model.digest}
  request_digest: {request.digest}
-/
import LeanVerifier.Theorem.{theorem_module}
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.NormNum{extra}

namespace {name}

open LeanVerifier AffineBinaryClassifier

def M : AffineBinaryClassifier {model.dimension} :=
  ⟨{weights}, {bias}⟩

def x : Vec {model.dimension} := {xref}

def eps : Rat := {eps}

theorem eps_nonneg : 0 ≤ eps := by
  simp [eps]
  try norm_num

{proof}

end {name}
"""
    return name, source


def _is_symlink_lstat(path: Path) -> bool:
    """True if *path* itself is a symlink (lstat; does not follow)."""
    try:
        return stat.S_ISLNK(path.lstat().st_mode)
    except FileNotFoundError:
        return False
    except OSError:
        return False


def _reject_symlink_components(path: Path) -> None:
    """Reject any existing symlink component in *path* before resolve (F-012)."""
    path = path.expanduser()
    if not path.is_absolute():
        raise InvalidInputError("output_root must be absolute")

    current = Path(path.anchor)
    # Drive/volume roots are not expected to be symlinks; still check if present.
    if current.exists() and _is_symlink_lstat(current):
        raise InvalidInputError(
            f"output path must not contain symlink components: {current}",
            code=CODE_SYMLINK_REJECTED,
        )

    for part in path.parts[len(Path(path.anchor).parts) :]:
        current = current / part
        try:
            st = current.lstat()
        except FileNotFoundError:
            # Remainder does not exist yet (mkdir parents); no further components.
            return
        except OSError as exc:
            raise InvalidInputError(
                f"cannot inspect output path component: {current}",
                code=CODE_SYMLINK_REJECTED,
            ) from exc
        if stat.S_ISLNK(st.st_mode):
            raise InvalidInputError(
                f"output path must not contain symlink components: {current}",
                code=CODE_SYMLINK_REJECTED,
            )


def _assert_safe_output_root(output_root: Path) -> Path:
    """Validate output root without resolving away the user-supplied path first.

    Uses ``lstat`` on each component before ``resolve`` so symlink roots and
    intermediate symlink directories are rejected (F-012).
    """
    root = output_root.expanduser()
    if not root.is_absolute():
        raise InvalidInputError("output_root must be absolute")
    _reject_symlink_components(root)
    resolved = root.resolve(strict=False)
    if resolved.exists() and not resolved.is_dir():
        raise InvalidInputError("output_root must be a directory")
    return resolved


def write_module_atomic(
    model: ModelManifest,
    request: RequestManifest,
    output_root: Path,
    *,
    module_name: str | None = None,
    exact: bool = False,
) -> Path:
    # Do not resolve the caller path before the symlink check — callers (CLI)
    # must pass the user-supplied path so lstat can see symlink components.
    root = _assert_safe_output_root(output_root)
    root.mkdir(parents=True, exist_ok=True)
    # Re-check after mkdir in case a race replaced a component with a symlink.
    _reject_symlink_components(Path(output_root).expanduser())
    name, source = render_module(model, request, module_name=module_name, exact=exact)
    data = source.encode("utf-8")
    if len(data) > MAX_GENERATED_LEAN_BYTES:
        raise InvalidInputError(
            f"generated Lean source exceeds {MAX_GENERATED_LEAN_BYTES} bytes",
            code=CODE_RESOURCE_GENERATED_LEAN,
        )
    target = root / f"{name}.lean"
    if _is_symlink_lstat(target):
        raise InvalidInputError(
            f"destination must not be a symlink: {target}",
            code=CODE_SYMLINK_REJECTED,
        )
    resolved_target = target.resolve(strict=False)
    if resolved_target.parent != root:
        raise InvalidInputError("path escape detected")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=root)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return target
