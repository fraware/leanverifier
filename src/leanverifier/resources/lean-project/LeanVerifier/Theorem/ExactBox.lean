import LeanVerifier.Theorem.AffineMarginRobustness

/-! Sharp endpoint tests for the strict positive affine classifier. -/

namespace LeanVerifier.AffineBinaryClassifier

variable {n : Nat}

/-- For a signed step t, move each coordinate according to its weight sign.
Zero-weight coordinates use the positive direction, which leaves the score unchanged. -/
def boxCorner (M : AffineBinaryClassifier n) (x : Vec n) (t : Rat) : Vec n :=
  fun i => x i + if 0 ≤ M.weights i then t else -t

theorem boxCorner_mem (M : AffineBinaryClassifier n) (x : Vec n) (t : Rat) :
    InLinfBall x |t| (boxCorner M x t) := by
  intro i
  simp only [boxCorner, add_sub_cancel_left]
  split <;> simp

theorem boxCorner_score (M : AffineBinaryClassifier n) (x : Vec n) (t : Rat) :
    score M (boxCorner M x t) = score M x + t * weightL1 M := by
  have h : score M (boxCorner M x t) - score M x = t * weightL1 M := by
    rw [score_sub_score]
    have distribute (s : Finset (Fin n)) :
        t * (∑ i ∈ s, |M.weights i|) = ∑ i ∈ s, t * |M.weights i| := by
      induction s using Finset.induction_on with
      | empty => simp
      | @insert a s ha ih => simp [Finset.sum_insert ha, mul_add, ih]
    unfold weightL1 Vec.l1Norm
    rw [distribute]
    refine Finset.sum_congr rfl ?_
    intro i _
    simp only [boxCorner, add_sub_cancel_left]
    by_cases hw : 0 ≤ M.weights i
    · rw [if_pos hw, abs_of_nonneg hw, mul_comm]
    · rw [if_neg hw, abs_of_neg (lt_of_not_ge hw)]
      ring
  linarith

/-- On a closed box, robustness is equivalent to both endpoints having the
same label. The upper endpoint may equal zero, but the lower must be strictly
positive for a true label. This includes constant classifiers and zero radius. -/
theorem robust_iff_endpoints (M : AffineBinaryClassifier n) (x : Vec n) (ε : Rat)
    (hε : 0 ≤ ε) :
    LocallyRobustAt M x ε ↔
      0 < score M x - ε * weightL1 M ∨ score M x + ε * weightL1 M ≤ 0 := by
  constructor
  · intro h
    by_cases hx : 0 < score M x
    · left
      have hm := boxCorner_mem M x (-ε)
      rw [abs_neg, abs_of_nonneg hε] at hm
      have hc := h _ hm
      unfold classify at hc
      rw [decide_eq_true hx, decide_eq_true_eq] at hc
      rw [boxCorner_score] at hc
      linarith
    · right
      have hm := boxCorner_mem M x ε
      rw [abs_of_nonneg hε] at hm
      have hc := h _ hm
      unfold classify at hc
      rw [decide_eq_false hx, decide_eq_false_iff_not] at hc
      rw [boxCorner_score] at hc
      exact le_of_not_gt hc
  · intro h y hy
    have bounds := abs_le.mp (abs_score_sub_score_le M x y ε hε hy)
    have nonneg : 0 ≤ ε * weightL1 M :=
      (abs_nonneg _).trans (abs_score_sub_score_le M x y ε hε hy)
    unfold classify
    rcases h with hp | hn
    · rw [decide_eq_true (show 0 < score M y by linarith),
          decide_eq_true (show 0 < score M x by linarith)]
    · rw [decide_eq_false (show ¬ 0 < score M y by linarith),
          decide_eq_false (show ¬ 0 < score M x by linarith)]

end LeanVerifier.AffineBinaryClassifier
