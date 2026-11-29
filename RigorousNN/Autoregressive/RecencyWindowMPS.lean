/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.CacheTensorNetwork
import RigorousNN.Autoregressive.RecencyWindow

/-!
# Compressing a causal recency-biased autoregressive state to an open MPS

The target is a full-history softmax read with bounded tokenwise content and
values, converted to conditional amplitudes (cos θ, sin θ). A shift register
retains only the latest w bits. Its OpenMPS bond dimension is 2^w, and the
global squared error accounts for every amplitude and every site.
-/

namespace RigorousNN.Autoregressive.Streaming

open SparseRouting Finset

/-- A tokenwise feature may depend on the current site, the key age and the
past bit at that age. The growing prefix is newest-first. -/
abbrev AgeFeature := ℕ → ℕ → Fin 2 → ℝ

noncomputable def prefixScalar (slope : ℝ) (c v : AgeFeature) (p : List (Fin 2)) : ℝ :=
  recentRead slope (fun i : Fin p.length => c p.length i.val (p.getD i.val 0))
    (fun i => v p.length i.val (p.getD i.val 0))

/-- The suffix cache pads unavailable early ages by zero. Its read uses the
site to exclude all padding from the normalizer. -/
def suffixBits (w : ℕ) (p : List (Fin 2)) (i : Fin w) : Fin 2 := p.getD i.val 0

def suffixPush {w : ℕ} (s : Fin w → Fin 2) (b : Fin 2) (i : Fin w) : Fin 2 :=
  match i with
  | ⟨0,_⟩ => b
  | ⟨j+1,h⟩ => s ⟨j, by omega⟩

theorem suffixPush_correct (w : ℕ) (p : List (Fin 2)) (b : Fin 2) :
    suffixPush (suffixBits w p) b = suffixBits w (b::p) := by
  funext i
  rcases i with ⟨i,hi⟩
  cases i <;> rfl

noncomputable def suffixScalar {w : ℕ} (slope : ℝ) (c v : AgeFeature) (t : ℕ)
    (s : Fin w → Fin 2) : ℝ :=
  if ht : t < w then
    recentRead slope (fun i : Fin t => c t i.val (s ⟨i.val,by omega⟩))
      (fun i => v t i.val (s ⟨i.val,by omega⟩))
  else recentRead slope (fun i : Fin w => c t i.val (s i)) (fun i => v t i.val (s i))

private theorem soft_read_reindex {I J : Type*} [Fintype I] [Fintype J]
    (e : I ≃ J) (scores values : J → ℝ) :
    read (softRow scores) values =
      read (softRow fun i => scores (e i)) (fun i => values (e i)) := by
  simp only [SparseRouting.read,softRow,e.sum_comp (fun i => Real.exp (scores i))]
  exact (e.sum_comp (fun i => Real.exp (scores i) / (∑ j, Real.exp (scores j)) * values i)).symm

private theorem infTail_nonneg (w : ℕ) {slope : ℝ} (hs : 0 < slope) (a b : ℝ) :
    0 ≤ infiniteWindowTail w slope a b := by
  have hr := Real.exp_lt_one_iff.mpr (neg_neg_of_pos hs)
  have hr0 := (Real.exp_pos (-slope)).le
  have ht : 0 ≤ 1 - Real.exp (-slope)^w := sub_nonneg.mpr (pow_le_one₀ hr0 hr.le)
  unfold infiniteWindowTail
  positivity

theorem prefixScalar_suffix (w : ℕ) (hw : 0 < w) {slope : ℝ} (hs : 0 < slope)
    (a b : ℝ) (c v : AgeFeature) (hc : ∀ t j x, a ≤ c t j x ∧ c t j x ≤ b)
    (hv : ∀ t j x, |v t j x| ≤ 1) (p : List (Fin 2)) :
    |prefixScalar slope c v p - suffixScalar slope c v p.length (suffixBits w p)| ≤
      2 * infiniteWindowTail w slope a b := by
  by_cases hshort : p.length < w
  · simpa [prefixScalar,suffixScalar,hshort,suffixBits] using infTail_nonneg w hs a b
  · let m := p.length - w
    have he : w + m = p.length := by dsimp [m]; omega
    let e : Fin w ⊕ Fin m ≃ Fin p.length := finSumFinEquiv.trans (finCongr he)
    have hage (i : Fin w ⊕ Fin m) : (e i).val = age i := by cases i <;> rfl
    let C (i : Fin w ⊕ Fin m) := c p.length (age i) (p.getD (age i) 0)
    let V (i : Fin w ⊕ Fin m) := v p.length (age i) (p.getD (age i) 0)
    have hfull : prefixScalar slope c v p = read (softRow (recencyLogit slope C)) V := by
      unfold prefixScalar recentRead
      rw [soft_read_reindex e]
      simp only [hage,C,V]
      rfl
    rw [hfull,suffixScalar,dite_eq_right hshort]
    exact recency_window_read_error hw hs a b C V (fun i => (hc ..).1)
      (fun j => (hc ..).2) (fun i => hv ..)

private theorem recentRead_bound {n : ℕ} (slope : ℝ) (c v : Fin n → ℝ) (hv : ∀ i, |v i| ≤ 1) :
    |recentRead slope c v| ≤ 1 := by
  cases n with
  | zero => simp [recentRead,SparseRouting.read]
  | succ n =>
    let z (i : Fin (n+1)) := c i - slope*i.val
    have hp (i) : 0 ≤ softRow z i := by unfold softRow; positivity
    change |∑ i, softRow z i * v i| ≤ 1
    calc
      _ ≤ ∑ i, |softRow z i * v i| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ i, softRow z i := sum_le_sum fun i _ => by
        rw [abs_mul,abs_of_nonneg (hp i)]
        exact mul_le_of_le_one_right (hp i) (hv i)
      _ = 1 := softRow_sum z

private theorem suffixScalar_bound {w : ℕ} (slope : ℝ) (c v : AgeFeature)
    (hv : ∀ t j x, |v t j x| ≤ 1)
    (t : ℕ) (s : Fin w → Fin 2) : |suffixScalar slope c v t s| ≤ 1 := by
  unfold suffixScalar
  split <;> apply recentRead_bound <;> exact fun i => hv ..

/-- Map one bounded scalar head output to a first-quadrant amplitude angle. -/
noncomputable def readAngle (x : ℝ) : ℝ := (Real.pi / 4) * (1 + x)

private theorem angle_range {x : ℝ} (hx : |x| ≤ 1) :
    0 ≤ readAngle x ∧ readAngle x ≤ Real.pi / 2 := by
  obtain ⟨hlo,hhi⟩ := abs_le.mp hx
  unfold readAngle
  constructor <;> nlinarith [mul_nonneg Real.pi_pos.le (show 0 ≤ 1+x by linarith),
    mul_nonneg Real.pi_pos.le (show 0 ≤ 1-x by linarith)]

private theorem reached_suffix (w : ℕ) (p : Prefix) :
    reached (suffixBits w []) (fun _ s b => suffixPush s b) p = suffixBits w p := by
  induction p with
  | nil => rfl
  | cons b p ih => rw [reached,ih,suffixPush_correct]

/-- A full-history recency-biased autoregressive state has a bond-`2^w` MPS
approximant with squared ℓ² error at most `n (π τ / 2)^2`, where `τ` is the
uniform prefix tail bound. The MPS may have site-dependent cores. -/
theorem recency_window_mps (n w : ℕ) (hw : 0 < w) {slope : ℝ} (hs : 0 < slope)
    (a b : ℝ) (c v : AgeFeature) (hc : ∀ t j x, a ≤ c t j x ∧ c t j x ≤ b)
    (hv : ∀ t j x, |v t j x| ≤ 1) :
    ∃ M : OpenMPS n (2^w), ∑ x, ‖angleState (fun p => readAngle (prefixScalar slope c v p)) n x -
      M.eval x‖^2 ≤ n * ((Real.pi/2) * infiniteWindowTail w slope a b)^2 := by
  let init := suffixBits w []
  let step (_ : ℕ) (s : Fin w → Bit) (b : Bit) := suffixPush s b
  let localRead (t : ℕ) (s : Fin w → Bit) := readAngle (suffixScalar slope c v t s)
  let target (p : Prefix) := readAngle (prefixScalar slope c v p)
  let ε := (Real.pi/2) * infiniteWindowTail w slope a b
  have hA (p : Prefix) : 0 ≤ target p ∧ target p ≤ Real.pi/2 := by
    apply angle_range
    exact recentRead_bound _ _ _ (fun i => hv ..)
  have hB (t : ℕ) (s : Fin w → Bit) : 0 ≤ localRead t s ∧ localRead t s ≤ Real.pi/2 :=
    angle_range (suffixScalar_bound _ _ _ hv _ _)
  have he (p : Prefix) : |target p - localRead p.length (reached init step p)| ≤ ε := by
    change |readAngle _ - readAngle (suffixScalar slope c v p.length
      (reached (suffixBits w []) (fun _ s b => suffixPush s b) p))| ≤ _
    rw [reached_suffix]
    have e := prefixScalar_suffix w hw hs a b c v hc hv p
    have hd (u z : ℝ) : readAngle u - readAngle z = (Real.pi/4) * (u-z) := by
      unfold readAngle; ring
    rw [hd,abs_mul,abs_of_pos (by positivity : 0 < Real.pi/4)]
    exact (mul_le_mul_of_nonneg_left e (by positivity)).trans_eq (by dsimp [ε]; ring)
  have finished := finite_cache_angle_mps n init step localRead target ε
    (fun p _ => hA p) (fun p _ => hB _ _) (fun p _ => he p)
  have hcard : Fintype.card (Fin w → Bit) = 2 ^ w := by simp [Bit]
  rw [hcard] at finished
  exact finished

/-- Bounded content contrast leaves an exponential tail in window length. -/
theorem infiniteWindowTail_exp_bound (w : ℕ) (slope : ℝ) {a b : ℝ} (hab : a ≤ b) :
    infiniteWindowTail w slope a b ≤ Real.exp (b-a) / Real.exp (w*slope) := by
  have hden : Real.exp a ≤
      Real.exp a * (1 - Real.exp (-slope)^w) + Real.exp b * Real.exp (-slope)^w := by
    nlinarith [mul_nonneg (sub_nonneg.mpr (Real.exp_le_exp.mpr hab))
      (pow_nonneg (Real.exp_pos (-slope)).le w)]
  unfold infiniteWindowTail
  calc
    _ ≤ Real.exp b * Real.exp (-slope)^w / Real.exp a :=
      div_le_div_of_nonneg_left (by positivity) (Real.exp_pos a) hden
    _ = _ := by
      rw [← Real.exp_nat_mul, mul_neg, Real.exp_neg, Real.exp_sub]
      ring

/-- Scale controlling the required lookback for a prescribed whole-state accuracy. -/
noncomputable def windowScale (n : ℕ) (a b : ℝ) : ℝ :=
  Real.sqrt ((n : ℝ)+1) * (Real.pi/2) * Real.exp (b-a)

/-- One logarithmic window works for all prefixes of the given state. -/
noncomputable def sufficientWindow (n : ℕ) (slope a b η : ℝ) : ℕ :=
  max 1 ⌈Real.log (windowScale n a b / η) / slope⌉₊

theorem recency_mps_tolerance (n : ℕ) {slope η : ℝ} (hs : 0 < slope) (hη : 0 < η)
    (a b : ℝ) (c v : AgeFeature) (hc : ∀ t j x, a ≤ c t j x ∧ c t j x ≤ b)
    (hv : ∀ t j x, |v t j x| ≤ 1) :
    ∃ M : OpenMPS n (2 ^ sufficientWindow n slope a b η),
      ∑ x, ‖angleState (fun p => readAngle (prefixScalar slope c v p)) n x - M.eval x‖^2 ≤ η^2 := by
  let w := sufficientWindow n slope a b η
  have hw : 0 < w := Nat.lt_of_lt_of_le (by decide : 0 < 1) (le_max_left ..)
  have hC : 0 < windowScale n a b := by unfold windowScale; positivity
  have hw' : Real.log (windowScale n a b / η) / slope ≤ w :=
    (Nat.le_ceil _).trans (by exact_mod_cast le_max_right 1 _)
  have hex := Real.exp_le_exp.mpr ((div_le_iff₀ hs).mp hw')
  rw [Real.exp_log (div_pos hC hη)] at hex
  have hdecay : windowScale n a b / Real.exp (w*slope) ≤ η :=
    (div_le_iff₀ (Real.exp_pos _)).mpr (by simpa only [mul_comm] using (div_le_iff₀ hη).mp hex)
  have hτ := infiniteWindowTail_exp_bound w slope ((hc 0 0 0).1.trans (hc 0 0 0).2)
  let e := (Real.pi/2) * infiniteWindowTail w slope a b
  have he : 0 ≤ e := mul_nonneg (by positivity) (infTail_nonneg w hs a b)
  have hacc : Real.sqrt ((n:ℝ)+1) * e ≤ η := calc
    _ ≤ Real.sqrt ((n:ℝ)+1) * ((Real.pi/2) * (Real.exp (b-a) / Real.exp (w*slope))) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hτ (by positivity)) (Real.sqrt_nonneg _)
    _ = windowScale n a b / Real.exp (w*slope) := by unfold windowScale; ring
    _ ≤ η := hdecay
  obtain ⟨M,hM⟩ := recency_window_mps n w hw hs a b c v hc hv
  refine ⟨M,hM.trans ?_⟩
  have hb := pow_le_pow_left₀ (mul_nonneg (Real.sqrt_nonneg _) he) hacc 2
  rw [mul_pow,Real.sq_sqrt (by positivity)] at hb
  change (n:ℝ) * e^2 ≤ η^2
  nlinarith [sq_nonneg e]

/-- Explicit real-valued polynomial upper bound for the bond at accuracies
at most the scale. The exponent depends only on the recency slope. -/
theorem sufficientWindow_bond (n : ℕ) {slope a b η : ℝ} (hs : 0 < slope) (hη : 0 < η)
    (hsmall : η ≤ windowScale n a b) :
    (2:ℝ) ^ sufficientWindow n slope a b η ≤
      2 * (windowScale n a b / η) ^ (Real.log 2 / slope) := by
  let C := windowScale n a b / η
  have hC : 1 ≤ C := (one_le_div hη).mpr hsmall
  have hx : 0 ≤ Real.log C / slope := div_nonneg (Real.log_nonneg hC) hs.le
  have hw : (sufficientWindow n slope a b η : ℝ) ≤ Real.log C / slope + 1 := by
    unfold sufficientWindow
    rw [Nat.cast_max,Nat.cast_one]
    exact max_le (by linarith) (Nat.ceil_lt_add_one hx).le
  have h₂ := Real.log_nonneg (by norm_num : 1 ≤ (2:ℝ))
  calc
    _ = Real.exp ((sufficientWindow n slope a b η : ℝ) * Real.log 2) := by
      rw [Real.exp_nat_mul, Real.exp_log (by norm_num : (0:ℝ) < 2)]
    _ ≤ Real.exp ((Real.log C / slope + 1) * Real.log 2) :=
      Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_right hw h₂)
    _ = _ := by
      change _ = 2 * C ^ (Real.log 2 / slope)
      rw [Real.rpow_def_of_pos (lt_of_lt_of_le zero_lt_one hC)]
      rw [show (Real.log C / slope + 1) * Real.log 2 =
        Real.log 2 + Real.log C * (Real.log 2 / slope) by ring, Real.exp_add,
        Real.exp_log (by norm_num : (0:ℝ) < 2)]

end RigorousNN.Autoregressive.Streaming
