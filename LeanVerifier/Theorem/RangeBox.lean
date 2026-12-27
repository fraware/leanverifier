import LeanVerifier.Theorem.ExactBox
import Mathlib.Algebra.Order.Field.Basic

/-! Exact normalization of closed rational boxes, including fixed coordinates. -/

namespace LeanVerifier.AffineBinaryClassifier

variable {n : Nat}

/-- Coordinatewise closed interval membership. Reversed bounds give an empty box. -/
def InBox (lo hi y : Vec n) : Prop := ∀ i, lo i ≤ y i ∧ y i ≤ hi i

/-- Vector of rational midpoints of the coordinate intervals. -/
def boxMid (lo hi : Vec n) : Vec n := fun i => (lo i + hi i) / 2

/-- Half of each signed interval length, nonnegative for ordered bounds. -/
def halfWidth (lo hi : Vec n) : Vec n := fun i => (hi i - lo i) / 2

/-- Map a unit-cube parameter to the corresponding point in the box. -/
def fromUnit (lo hi t : Vec n) : Vec n :=
  fun i => boxMid lo hi i + halfWidth lo hi i * t i

/-- Select zero in each collapsed coordinate. The parametrization need not be injective. -/
def toUnit (lo hi y : Vec n) : Vec n :=
  fun i => if halfWidth lo hi i = 0 then 0 else (y i - boxMid lo hi i) / halfWidth lo hi i

/-- The canonical parameter of every box member belongs to the closed unit cube. -/
theorem toUnit_mem {lo hi y : Vec n} (hy : InBox lo hi y) :
    InLinfBall (fun _ => 0) 1 (toUnit lo hi y) := by
  intro i
  rw [sub_zero, abs_le]
  obtain ⟨hl, hu⟩ := hy i
  unfold toUnit
  by_cases h : halfWidth lo hi i = 0
  · rw [if_pos h]
    norm_num
  · have hp : 0 < halfWidth lo hi i := by
      apply lt_of_le_of_ne _ (Ne.symm h)
      unfold halfWidth
      linarith
    rw [if_neg h, le_div_iff₀ hp, div_le_iff₀ hp]
    unfold boxMid halfWidth
    constructor <;> linarith

/-- The chosen parameter represents the original point even on singleton intervals. -/
theorem fromUnit_toUnit {lo hi y : Vec n} (hy : InBox lo hi y) :
    fromUnit lo hi (toUnit lo hi y) = y := by
  funext i
  simp only [fromUnit, toUnit]
  by_cases h : halfWidth lo hi i = 0
  · rw [if_pos h, mul_zero, add_zero]
    obtain ⟨hl, hu⟩ := hy i
    unfold halfWidth at h
    unfold boxMid
    linarith
  · rw [if_neg h, mul_comm (halfWidth lo hi i), div_mul_cancel₀ _ h]
    ring

/-- Ordered endpoints ensure every unit parameter maps inside the box. -/
theorem fromUnit_mem {lo hi t : Vec n} (ordered : ∀ i, lo i ≤ hi i)
    (ht : InLinfBall (fun _ => 0) 1 t) : InBox lo hi (fromUnit lo hi t) := by
  intro i
  have hh : 0 ≤ halfWidth lo hi i := by
    unfold halfWidth
    linarith [ordered i]
  have hb := ht i
  rw [sub_zero, abs_le] at hb
  have hl := mul_le_mul_of_nonneg_left hb.1 hh
  have hu := mul_le_mul_of_nonneg_left hb.2 hh
  simp only [fromUnit, boxMid, halfWidth] at hl hu ⊢
  constructor <;> linarith

/-- The box equals the image of the whole closed unit cube under the diagonal map. -/
theorem inBox_iff_unit_image {lo hi y : Vec n} (ordered : ∀ i, lo i ≤ hi i) :
    InBox lo hi y ↔ ∃ t, InLinfBall (fun _ => 0) 1 t ∧ fromUnit lo hi t = y := by
  constructor
  · intro hy
    exact ⟨_, toUnit_mem hy, fromUnit_toUnit hy⟩
  · rintro ⟨t, ht, rfl⟩
    exact fromUnit_mem ordered ht

/-- Absorb the diagonal scaling into the weights and the translation into the bias. -/
def normalizeBox (M : AffineBinaryClassifier n) (lo hi : Vec n) : AffineBinaryClassifier n :=
  ⟨fun i => M.weights i * halfWidth lo hi i, score M (boxMid lo hi)⟩

/-- Substitution preserves the exact affine score for every parameter. -/
theorem score_normalizeBox (M : AffineBinaryClassifier n) (lo hi t : Vec n) :
    score (normalizeBox M lo hi) t = score M (fromUnit lo hi t) := by
  simp only [normalizeBox, score, fromUnit, mul_add, Finset.sum_add_distrib, mul_assoc]
  ring

/-- Score preservation includes the strict classifier’s tie at zero. -/
theorem classify_normalizeBox (M : AffineBinaryClassifier n) (lo hi t : Vec n) :
    classify (normalizeBox M lo hi) t = classify M (fromUnit lo hi t) := by
  simp only [classify, score_normalizeBox]

/-- The reference need not be the midpoint. Both are in the box. -/
theorem box_robust_iff (M : AffineBinaryClassifier n) {lo hi x : Vec n} (hx : InBox lo hi x) :
    (∀ y, InBox lo hi y → classify M y = classify M x) ↔
      LocallyRobustAt (normalizeBox M lo hi) (fun _ => 0) 1 := by
  have ordered : ∀ i, lo i ≤ hi i := fun i => (hx i).1.trans (hx i).2
  constructor
  · intro h t ht
    have hz : InLinfBall (fun _ : Fin n => 0) 1 (fun _ => 0) :=
      InLinfBall.refl _ (by norm_num)
    rw [classify_normalizeBox, classify_normalizeBox]
    exact (h _ (fromUnit_mem ordered ht)).trans (h _ (fromUnit_mem ordered hz)).symm
  · intro h y hy
    have he := (h _ (toUnit_mem hy)).trans (h _ (toUnit_mem hx)).symm
    rwa [classify_normalizeBox, classify_normalizeBox, fromUnit_toUnit hy,
      fromUnit_toUnit hx] at he

/-- Lower endpoints after intersecting a perturbation ball with the admissible range. -/
def clipLo (x : Vec n) (ε : Rat) (l : Vec n) : Vec n := fun i => max (l i) (x i - ε)

/-- Upper endpoints after intersecting a perturbation ball with the admissible range. -/
def clipHi (x : Vec n) (ε : Rat) (u : Vec n) : Vec n := fun i => min (u i) (x i + ε)

/-- Clipped membership is precisely the conjunction of the two closed constraints. -/
theorem mem_clip_iff (x y l u : Vec n) (ε : Rat) :
    InBox (clipLo x ε l) (clipHi x ε u) y ↔ InLinfBall x ε y ∧ InBox l u y := by
  simp only [InBox, clipLo, clipHi, max_le_iff, le_min_iff, InLinfBall, abs_le]
  constructor
  · intro h
    constructor
    · intro i
      obtain ⟨⟨_, hl⟩, _, hu⟩ := h i
      constructor <;> linarith
    · exact fun i => ⟨(h i).1.1, (h i).2.1⟩
  · rintro ⟨hb, hr⟩ i
    obtain ⟨hl, hu⟩ := hb i
    exact ⟨⟨(hr i).1, by linarith⟩, (hr i).2, by linarith⟩

/-- For an admissible reference and nonnegative radius, range-restricted robustness
is equivalent to ordinary unit-ball robustness of the normalized classifier. -/
theorem range_robust_iff (M : AffineBinaryClassifier n) (x l u : Vec n) (ε : Rat)
    (hx : InBox l u x) (hε : 0 ≤ ε) :
    (∀ y, InLinfBall x ε y → InBox l u y → classify M y = classify M x) ↔
      LocallyRobustAt (normalizeBox M (clipLo x ε l) (clipHi x ε u)) (fun _ => 0) 1 := by
  have hc := (mem_clip_iff x x l u ε).2 ⟨InLinfBall.refl x hε, hx⟩
  rw [← box_robust_iff M hc]
  simp only [mem_clip_iff, and_imp]

end LeanVerifier.AffineBinaryClassifier
