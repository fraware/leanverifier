
namespace DigitStudy
open LeanVerifier AffineBinaryClassifier DigitCertificate

abbrev Pixels := List Int
abbrev Data := Nat → List Pixels

-- Within each class use occurrence modulo five, starting at zero.
def splitRows (xs : List Pixels) (fold : Nat) (test : Bool) : List Pixels :=
  (xs.zipIdx.filter (fun p => (p.2 % 5 == fold) == test)).map Prod.fst

def sums (xs : List Pixels) : Pixels :=
  xs.foldr (fun x acc => List.zipWith (· + ·) x acc) (List.replicate 64 0)

structure Stats where
  n : Int
  s : Pixels
  deriving DecidableEq

def train (xs : List Pixels) (fold : Nat) : Stats :=
  let rows := splitRows xs fold false
  ⟨rows.length, sums rows⟩

structure Fit where
  na : Int
  nb : Int
  ab : List Coord
  w : Pixels
  b : Int
  d : Int

def raw (m : Fit) (p : Coord) :=
  2 * (m.na * m.nb) * (p.2 * m.na - p.1 * m.nb)

def offset (m : Fit) (p : Coord) :=
  (p.1 * m.nb) ^ 2 - (p.2 * m.na) ^ 2

def exportOK (m : Fit) : Bool :=
  decide (0 < m.na ∧ 0 < m.nb ∧ 0 < m.d) &&
  m.ab.length == 64 && m.w.length == 64 &&
  decide (m.w.map (m.d * ·) = m.ab.map (raw m)) &&
  decide (m.d * m.b = total (offset m) m.ab)

-- Get the class sums at an index shared with a decision vector.
def col (m : Fit) (i : Nat) := m.ab[i]?.getD (0, 0)

theorem offset_sum (m : Fit) {n : Nat} (h : m.ab.length = n) :
    (total (offset m) m.ab : Rat) =
      ∑ i : Fin n, (offset m (col m i.val) : Rat) := by
  subst n
  rw [cast_total]
  apply Finset.sum_congr rfl
  intro i _
  simp [col]

theorem component (m : Fit) (xs : List Coord) (hw : xs.map Prod.fst = m.w)
    (hlen : m.ab.length = xs.length) (he : m.w.map (m.d * ·) = m.ab.map (raw m))
    (i : Fin xs.length) :
    m.d * (xs.get i).1 = raw m (col m i.val) := by
  rw [← hw] at he
  have hi : i.val < m.ab.length := by rw [hlen]; exact i.isLt
  have heq := congrArg (fun l : List Int => l[i.val]?) he
  simpa [List.getElem?_map, List.getElem?_eq_getElem i.isLt,
    List.getElem?_eq_getElem hi, col] using heq

def distanceGap (m : Fit) {n : Nat} (z : Vec n) : Rat :=
  ∑ i : Fin n, ((z i - (col m i.val).1 / (m.na : Rat)) ^ 2 -
    (z i - (col m i.val).2 / (m.nb : Rat)) ^ 2)

-- A positive rescaling preserves strict comparison, including the tie rule.
theorem nearest (m : Fit) (xs : List Coord) (ok : exportOK m = true)
    (hw : xs.map Prod.fst = m.w) (z : Vec xs.length) :
    classify (model xs m.b) z = true ↔ 0 < distanceGap m z := by
  simp only [exportOK, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨⟨ha, hb, hd⟩, hab⟩, hwlen⟩, he⟩, hoff⟩ := ok
  have hn : m.ab.length = xs.length := by
    simpa [hab, hwlen] using (congrArg List.length hw).symm
  have a : (0 : Rat) < m.na := by exact_mod_cast ha
  have b : (0 : Rat) < m.nb := by exact_mod_cast hb
  have d : (0 : Rat) < m.d := by exact_mod_cast hd
  have eq : (m.d : Rat) * score (model xs m.b) z =
      ((m.na : Rat) * m.nb) ^ 2 * distanceGap m z := by
    have bias : (m.d : Rat) * m.b = (total (offset m) m.ab : Rat) := by exact_mod_cast hoff
    simp only [score, model, distanceGap, mul_add, bias, offset_sum m hn,
      Finset.mul_sum, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    have w : (m.d : Rat) * (xs.get i).1 = (raw m (col m i.val) : Rat) := by
      exact_mod_cast component m xs hw hn he i
    rw [← mul_assoc, w]
    simp only [raw, offset, Int.cast_mul, Int.cast_sub, Int.cast_pow, Int.cast_ofNat]
    have ha' := a.ne'
    have hb' := b.ne'
    field_simp
    ring
  have pos : (0 : Rat) < ((m.na : Rat) * m.nb) ^ 2 := pow_pos (mul_pos a b) 2
  rw [classify, decide_eq_true_eq]
  constructor
  · intro h
    have hp := mul_pos d h
    rw [eq] at hp
    exact lt_of_not_ge fun hn => (not_lt_of_ge (mul_nonpos_of_nonneg_of_nonpos pos.le hn)) hp
  · intro h
    have hp := mul_pos pos h
    rw [← eq] at hp
    exact lt_of_not_ge fun hn => (not_lt_of_ge (mul_nonpos_of_nonneg_of_nonpos d.le hn)) hp

structure Trial where
  xs : List Coord
  high : Bool

def trials (m : Fit) (rows : List Pixels) (high : Bool) : List Trial :=
  rows.map fun x => ⟨m.w.zip x, high⟩

def good (m : Fit) (t : Trial) : Bool :=
  t.xs.length == 64 && t.xs.all (fun p => decide (0 ≤ p.2 ∧ p.2 ≤ 16)) &&
    decide (t.xs.map Prod.fst = m.w)

def correct (m : Fit) (t : Trial) := decide (0 < center t.xs m.b) == t.high
def full (m : Fit) (t : Trial) := decide
  (radius t.xs < center t.xs m.b ∨ center t.xs m.b + radius t.xs ≤ 0)
def clipped (m : Fit) (t : Trial) := decide
  (rad2 t.xs < mid2 t.xs m.b ∨ mid2 t.xs m.b + rad2 t.xs ≤ 0)

def Accurate (m : Fit) (t : Trial) : Prop :=
  let M := model t.xs m.b
  let x := point t.xs
  t.xs.length = 64 ∧ InBox (fun _ => 0) (fun _ => 16) x ∧
  (∀ z, classify M z = true ↔ 0 < distanceGap m z) ∧
  (correct m t = true ↔ classify M x = t.high) ∧
  (full m t = true ↔ LocallyRobustAt M x 2) ∧
  (clipped m t = true ↔ ∀ y, InLinfBall x 2 y → InBox (fun _ => 0) (fun _ => 16) y →
    classify M y = classify M x)

theorem accurate (m : Fit) (t : Trial) (ok : exportOK m = true)
    (h : good m t = true) : Accurate m t := by
  simp only [good, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨hlen, hv⟩, hw⟩ := h
  have hx : InBox (fun _ => 0) (fun _ => 16) (point t.xs) := by
    intro i
    change 0 ≤ ((t.xs.get i).2 : Rat) ∧ ((t.xs.get i).2 : Rat) ≤ 16
    exact_mod_cast hv _ (List.get_mem t.xs i)
  refine ⟨hlen, hx, nearest m t.xs ok hw, ?_, ?_, ?_⟩
  · have hc : 0 < center t.xs m.b ↔ 0 < score (model t.xs m.b) (point t.xs) := by
      rw [← center_eq]
      norm_cast
    rw [correct, beq_iff_eq, classify]
    by_cases hpos : 0 < center t.xs m.b
    · rw [decide_eq_true hpos, decide_eq_true (hc.mp hpos)]
    · rw [decide_eq_false hpos, decide_eq_false (mt hc.mpr hpos)]
  · have hr : (radius t.xs : Rat) = 2 * weightL1 (model t.xs m.b) := radius_eq t.xs
    rw [full, decide_eq_true_eq, robust_iff_endpoints _ _ _ (by norm_num),
      ← hr, ← center_eq, sub_pos]
    norm_cast
  · rw [clipped, decide_eq_true_eq, range_robust_iff _ _ _ _ _ hx (by norm_num)]
    change _ ↔ LocallyRobustAt (bounded t.xs m.b) (fun _ => 0) 1
    rw [robust_iff_endpoints _ _ _ (by norm_num)]
    have hc : (rad2 t.xs < mid2 t.xs m.b ∨ mid2 t.xs m.b + rad2 t.xs ≤ 0) ↔
        ((rad2 t.xs : Rat) < mid2 t.xs m.b ∨
          (mid2 t.xs m.b : Rat) + rad2 t.xs ≤ 0) := by norm_cast
    rw [hc, rad_eq t.xs m.b, mid_eq]
    apply or_congr <;> constructor <;> intro h <;> linarith

structure Counts where
  n : Nat
  right : Nat
  stable : Nat
  both : Nat
  limited : Nat
  limitedRight : Nat
  deriving DecidableEq

def add (a b : Counts) : Counts :=
  ⟨a.n + b.n, a.right + b.right, a.stable + b.stable, a.both + b.both,
    a.limited + b.limited, a.limitedRight + b.limitedRight⟩

def tally (m : Fit) (ts : List Trial) : Counts :=
  ⟨ts.length, ts.countP (correct m), ts.countP (full m),
   ts.countP (fun t => correct m t && full m t), ts.countP (clipped m),
   ts.countP (fun t => correct m t && clipped m t)⟩

structure Job where
  fold : Nat
  low : Nat
  high : Nat
  fit : Fit
  counts : Counts

def held (db : Data) (j : Job) : List Trial :=
  trials j.fit (splitRows (db j.low) j.fold true) false ++
  trials j.fit (splitRows (db j.high) j.fold true) true

def fitA (m : Fit) : Stats := ⟨m.na, m.ab.map Prod.fst⟩
def fitB (m : Fit) : Stats := ⟨m.nb, m.ab.map Prod.snd⟩

def Certified (db : Data) (j : Job) : Prop :=
  train (db j.low) j.fold = fitA j.fit ∧ train (db j.high) j.fold = fitB j.fit ∧
  exportOK j.fit = true ∧ (∀ t ∈ held db j, Accurate j.fit t) ∧
  tally j.fit (held db j) = j.counts

theorem certify (db : Data) (j : Job)
    (a : train (db j.low) j.fold = fitA j.fit)
    (b : train (db j.high) j.fold = fitB j.fit)
    (e : exportOK j.fit = true)
    (h : (held db j).all (good j.fit) = true)
    (c : tally j.fit (held db j) = j.counts) : Certified db j :=
  ⟨a, b, e, fun t ht => accurate j.fit t e (List.all_eq_true.mp h t ht), c⟩

def schedule := (List.range 5).flatMap fun f =>
  (List.range 10).flatMap fun a =>
    ((List.range 10).filter (fun b => a < b)).map fun b => (f, a, b)

def combine (jobs : List Job) : Counts :=
  jobs.foldr (fun j acc => add j.counts acc) ⟨0, 0, 0, 0, 0, 0⟩

def Study (db : Data) (jobs : List Job) (result : Counts) : Prop :=
  jobs.map (fun j => (j.fold, j.low, j.high)) = schedule ∧
  (∀ j ∈ jobs, Certified db j) ∧ combine jobs = result

theorem extend (db : Data) (j : Job) (js : List Job) (hj : Certified db j)
    (hs : ∀ k ∈ js, Certified db k) : ∀ k ∈ j :: js, Certified db k := by
  intro k hk
  rcases List.mem_cons.mp hk with rfl | h
  · exact hj
  · exact hs k h

#print axioms nearest
#print axioms accurate
end DigitStudy
