"""Prove the clipped result from the original row, independently of bounded_case."""

import subprocess
from pathlib import Path

import pytest

from leanverifier.generator import _cons_vec, _lean_rat
from leanverifier.manifest import load_model_path, load_request_path
from scripts.audit_axioms import check_axiom_set, parse_axiom_blocks
from scripts.digits_replay import ROOT, rows


@pytest.mark.integration
@pytest.mark.lean
@pytest.mark.positive
def test_original_clipped_row(tmp_path: Path) -> None:
    model = load_model_path(ROOT / "64-flip-model.json")
    request = load_request_path(ROOT / "64-flip-request.json")
    assert request.reference_input == list(rows()[123][3]) and request.epsilon == 2
    source = f"""import LeanVerifier.Theorem.RangeBox
import Mathlib.Data.Fin.Tuple.Basic

namespace Digit123
open LeanVerifier AffineBinaryClassifier
set_option maxHeartbeats 12000000
set_option maxRecDepth 4096

def M : AffineBinaryClassifier 64 := ⟨{_cons_vec(model.weights)}, {_lean_rat(model.bias)}⟩
def x : Vec 64 := {_cons_vec(request.reference_input)}
def low : Vec 64 := fun _ => 0
def high : Vec 64 := fun _ => 16
def N := normalizeBox M (clipLo x 2 low) (clipHi x 2 high)

theorem minimum_score : score N (fun _ => 0) - 1 * weightL1 N = 25686498365 := by
  simp only [N, normalizeBox, score, weightL1, Vec.l1Norm, M, boxMid, halfWidth,
    clipLo, clipHi, low, high, x, mul_zero, Fin.sum_univ_succ, Fin.sum_univ_zero,
    Fin.cons_zero, Fin.cons_succ]
  norm_num [max_def, min_def]

theorem clipped : ∀ y, InLinfBall x 2 y → InBox low high y → classify M y = classify M x := by
  have hx : InBox low high x := by
    simp only [InBox, low, high, x, Fin.forall_fin_succ, Fin.forall_fin_zero,
      Fin.cons_zero, Fin.cons_succ]
    norm_num
  rw [range_robust_iff M x low high 2 hx (by norm_num)]
  apply (robust_iff_endpoints N _ 1 (by norm_num)).2
  left
  rw [minimum_score]
  norm_num

#print axioms minimum_score
#print axioms clipped
end Digit123
"""
    file = tmp_path / "Digit123.lean"
    file.write_text(source, encoding="utf-8")
    result = subprocess.run(
        ["lake", "env", "lean", str(file)],
        cwd=ROOT.parents[1],
        capture_output=True,
        text=True,
        timeout=600,
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log[:3000]
    blocks = parse_axiom_blocks(log)
    errors: list[str] = []
    for name in ("Digit123.minimum_score", "Digit123.clipped"):
        assert name in blocks, log
        check_axiom_set(name, blocks[name], errors)
    assert not errors, errors
