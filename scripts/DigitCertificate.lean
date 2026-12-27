import LeanVerifier.Theorem.RangeBox
import Mathlib.Algebra.BigOperators.Ring.Finset

/-! Integer reflection for radius-two digit decisions. No floating-point evaluation. -/
namespace DigitCertificate

open LeanVerifier AffineBinaryClassifier

abbrev Coord := Int × Int

def total (f : Coord → Int) : List Coord → Int
  | [] => 0
  | p :: ps => f p + total f ps

theorem cast_total (f : Coord → Int) (xs : List Coord) :
    (total f xs : Rat) = ∑ i : Fin xs.length, (f (xs.get i) : Rat) := by
  induction xs with
  | nil => simp [total]
  | cons p ps ih =>
    simp [total, Fin.sum_univ_succ, ih]

def model (xs : List Coord) (b : Int) : AffineBinaryClassifier xs.length :=
  ⟨fun i => (xs.get i).1, b⟩

def point (xs : List Coord) : Vec xs.length := fun i => (xs.get i).2

def lo (p : Coord) : Int := max 0 (p.2 - 2)
def hi (p : Coord) : Int := min 16 (p.2 + 2)

def center (xs : List Coord) (b : Int) := total (fun p => p.1 * p.2) xs + b
def radius (xs : List Coord) := 2 * total (fun p => |p.1|) xs

-- Double both clipped quantities to keep all certificate computation integral.
def mid2 (xs : List Coord) (b : Int) :=
  total (fun p => p.1 * (lo p + hi p)) xs + 2 * b

def rad2 (xs : List Coord) :=
  total (fun p => |p.1 * (hi p - lo p)|) xs

def bounded (xs : List Coord) (b : Int) :=
  normalizeBox (model xs b) (clipLo (point xs) 2 (fun _ => 0))
    (clipHi (point xs) 2 (fun _ => 16))

theorem center_eq (xs : List Coord) (b : Int) :
    (center xs b : Rat) = score (model xs b) (point xs) := by
  simp [center, cast_total, model, score, point]

theorem radius_eq (xs : List Coord) :
    (radius xs : Rat) = 2 * weightL1 (model xs 0) := by
  simp [radius, cast_total, weightL1, Vec.l1Norm, model, Int.cast_abs]

theorem mid_eq (xs : List Coord) (b : Int) :
    (mid2 xs b : Rat) = 2 * score (bounded xs b) (fun _ => 0) := by
  simp only [mid2, Int.cast_add, cast_total, Int.cast_mul, Int.cast_ofNat, bounded,
    normalizeBox, score, mul_zero, Finset.sum_const_zero, zero_add, model]
  rw [mul_add (2 : Rat) _ (b : Rat), Finset.mul_sum]
  apply congrArg (· + 2 * (b : Rat))
  apply Finset.sum_congr rfl
  intro i _
  simp [boxMid, clipLo, clipHi, point, lo, hi, Int.cast_max, Int.cast_min]
  ring

theorem rad_eq (xs : List Coord) (b : Int) :
    (rad2 xs : Rat) = 2 * weightL1 (bounded xs b) := by
  unfold rad2 weightL1 Vec.l1Norm
  rw [cast_total, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  have double (z : Rat) : 2 * |z| = |2 * z| := by
    rw [abs_mul, abs_of_nonneg (show (0 : Rat) ≤ 2 by norm_num)]
  rw [Int.cast_abs, double]
  congr 1
  simp [bounded, normalizeBox, model, halfWidth, clipLo, clipHi, point, lo, hi,
    Int.cast_max, Int.cast_min]
  ring

def check (xs : List Coord) (b : Int) : Bool :=
  xs.length == 64 && xs.all (fun p => decide (0 ≤ p.2 ∧ p.2 ≤ 16)) &&
    decide (center xs b ≤ radius xs ∧ 0 < center xs b + radius xs) &&
    decide (rad2 xs < mid2 xs b ∨ mid2 xs b + rad2 xs ≤ 0)

def Reversal (xs : List Coord) (b : Int) : Prop :=
  xs.length = 64 ∧ InBox (fun _ => 0) (fun _ => 16) (point xs) ∧
  ¬ LocallyRobustAt (model xs b) (point xs) 2 ∧
  ∀ y, InLinfBall (point xs) 2 y → InBox (fun _ => 0) (fun _ => 16) y →
    classify (model xs b) y = classify (model xs b) (point xs)

theorem sound (xs : List Coord) (b : Int) (h : check xs b = true) : Reversal xs b := by
  simp only [check, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨hlen, hv⟩, hfull⟩, hclip⟩ := h
  have hx : InBox (fun _ => 0) (fun _ => 16) (point xs) := by
    intro i
    change 0 ≤ ((xs.get i).2 : Rat) ∧ ((xs.get i).2 : Rat) ≤ 16
    exact_mod_cast hv _ (List.get_mem xs i)
  refine ⟨hlen, hx, ?_, ?_⟩
  · have hf : (center xs b : Rat) ≤ radius xs ∧
        0 < (center xs b : Rat) + radius xs := by exact_mod_cast hfull
    have hr : (radius xs : Rat) = 2 * weightL1 (model xs b) := radius_eq xs
    rw [center_eq, hr] at hf
    rw [robust_iff_endpoints _ _ _ (by norm_num)]
    rintro (hp | hn) <;> linarith [hf.1, hf.2]
  · have hc : (rad2 xs : Rat) < mid2 xs b ∨
        (mid2 xs b : Rat) + rad2 xs ≤ 0 := by exact_mod_cast hclip
    rw [rad_eq xs b, mid_eq] at hc
    rw [range_robust_iff _ _ _ _ _ hx (by norm_num)]
    apply (robust_iff_endpoints (bounded xs b) _ 1 (by norm_num)).2
    rcases hc with hp | hn
    · left
      linarith
    · right
      linarith

#print axioms sound
end DigitCertificate
set_option maxHeartbeats 8000000
set_option maxRecDepth 4096
