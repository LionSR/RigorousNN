/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.AttentionInfluence
public import Mathlib.NumberTheory.Harmonic.Bounds
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Sharp fixed-depth single-token sensitivity for causal softmax

At depth d+1, the rate in the length n is bounded above by a constant times
(1+Hₙ) ^ d/n. A stack of uniform attention heads realizes at least Hₙ^d/(d! n)
on an explicit one-bit input change.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Influence

variable {X : Type*} [PseudoMetricSpace X]

/-- Harmonic numbers as reals in finite length estimates. -/
abbrev H (n : ℕ) : ℝ := (harmonic n : ℝ)

private theorem H_sum (n : ℕ) : H n = ∑ j ∈ Finset.range n, (1 : ℝ) / (j + 1 : ℕ) := by
  simp [H, harmonic, one_div]

private theorem H_nonneg (n : ℕ) : 0 ≤ H n := by
  rw [H_sum]
  exact Finset.sum_nonneg fun _ _ => by positivity

private theorem H_mono : Monotone H := by
  apply monotone_nat_of_le_succ
  intro n
  simp only [H, Rat.cast_le, harmonic_succ, Nat.cast_add, Nat.cast_one,
    le_add_iff_nonneg_right, inv_nonneg]
  positivity

private theorem H_succ' (n : ℕ) : H (n + 1) = H n + (1 : ℝ) / (n + 1 : ℕ) := by
  simp [H, harmonic_succ, one_div]

private theorem spike_mean {s u : ℕ → X} (hsame : ∀ j, j ≠ 0 → s j = u j) (t : ℕ) :
    meanDistance s u t = dist (s 0) (u 0) / (t + 1 : ℕ) := by
  unfold meanDistance
  congr 1
  rw [Fin.sum_univ_succ]
  simp [hsame]

private theorem harmonic_mean {s u : ℕ → X} {C : ℝ} (hC : 0 ≤ C) (d t : ℕ)
    (hp : ∀ j, dist (s j) (u j) ≤ C * (1 + H (j + 1)) ^ d / (j + 1 : ℕ)) :
    meanDistance s u t ≤ C * (1 + H (t + 1)) ^ d * H (t + 1) / (t + 1 : ℕ) := by
  unfold meanDistance
  apply div_le_div_of_nonneg_right _ (by positivity)
  nth_rw 2 [H_sum (t + 1)]
  rw [Finset.mul_sum]
  rw [← Fin.sum_univ_eq_sum_range (fun j => _ * ((1 : ℝ) / (j + 1 : ℕ)))]
  apply Finset.sum_le_sum
  intro j _
  refine (hp j.val).trans ?_
  rw [mul_one_div]
  apply div_le_div_of_nonneg_right _ (by positivity)
  apply mul_le_mul_of_nonneg_left _ hC
  apply pow_le_pow_left₀ (by linarith [H_nonneg (j.val + 1)])
  exact add_le_add_right (H_mono (by omega : j.val + 1 ≤ t + 1)) _

/-- The maximal first-token influence at fixed depth d+1 is at most a constant
times (1+Hₙ) ^ d/n. It holds at every position n for the same stack. -/
theorem stack_harmonic_upper (layers : ℕ → Layer X) {K : ℝ} (hK : 0 ≤ K)
    (d : ℕ) (hg : ∀ l ≤ d, (layers l).gain ≤ K) (s u : ℕ → X)
    (hsame : ∀ j, j ≠ 0 → s j = u j) (t : ℕ) :
    dist (stack layers s (d + 1) t) (stack layers u (d + 1) t) ≤
      (2 * dist (s 0) (u 0) * K ^ (d + 1)) * (1 + H (t + 1)) ^ d / (t + 1 : ℕ) := by
  let e := dist (s 0) (u 0)
  induction d generalizing t with
  | zero =>
    have hi := (layers 0).influence s u t
    rw [spike_mean hsame] at hi
    have hx : dist (s t) (u t) ≤ e / (t + 1 : ℕ) := by
      by_cases ht : t = 0
      · simp [ht, e]
      · rw [hsame t ht, dist_self]
        exact div_nonneg dist_nonneg (by positivity)
    have hn := add_nonneg (dist_nonneg (x := s t) (y := u t))
      (div_nonneg (show 0 ≤ e from dist_nonneg) (by positivity : 0 ≤ ((t + 1 : ℕ) : ℝ)))
    refine hi.trans ((mul_le_mul (hg 0 (by omega))
      (add_le_add hx (le_refl (e / (t + 1 : ℕ)))) hn hK).trans_eq ?_)
    dsimp [e]
    ring
  | succ d ih =>
    let C := 2 * e * K ^ (d + 1)
    have hC : 0 ≤ C := mul_nonneg (mul_nonneg (by norm_num) dist_nonneg) (pow_nonneg hK _)
    have hp (j : ℕ) : dist (stack layers s (d + 1) j) (stack layers u (d + 1) j) ≤
        C * (1 + H (j + 1)) ^ d / (j + 1 : ℕ) := ih (fun l hl => hg l (by omega)) j
    have hm := harmonic_mean hC d t hp
    have hn := add_nonneg (dist_nonneg (x := stack layers s (d + 1) t)
      (y := stack layers u (d + 1) t))
      (meanDistance_nonneg (stack layers s (d + 1)) (stack layers u (d + 1)) t)
    refine ((layers (d + 1)).influence (stack layers s (d + 1)) _ t).trans
      ((mul_le_mul (hg (d + 1) (by omega)) (add_le_add (hp t) hm) hn hK).trans_eq ?_)
    dsimp [C, e]
    simp only [pow_succ]
    ring

/-- At each fixed depth, softmax influence has the explicit polylogarithmic
numerator and inverse-length denominator. -/
theorem stack_log_upper (layers : ℕ → Layer X) {K : ℝ} (hK : 0 ≤ K)
    (d : ℕ) (hg : ∀ l ≤ d, (layers l).gain ≤ K) (s u : ℕ → X)
    (hsame : ∀ j, j ≠ 0 → s j = u j) (t : ℕ) :
    dist (stack layers s (d + 1) t) (stack layers u (d + 1) t) ≤
      (2 * dist (s 0) (u 0) * K ^ (d + 1)) * (2 + Real.log (t + 1 : ℕ)) ^ d / (t + 1 : ℕ) := by
  refine (stack_harmonic_upper layers hK d hg s u hsame t).trans ?_
  apply div_le_div_of_nonneg_right _ (by positivity)
  apply mul_le_mul_of_nonneg_left _
    (mul_nonneg (mul_nonneg (by norm_num) dist_nonneg) (pow_nonneg hK _))
  apply pow_le_pow_left₀ (by linarith [H_nonneg (t + 1)])
  linarith [harmonic_le_one_add_log (t + 1)]



/-- A single altered input embedding at any location, represented in the
sensitivity bound by its zero-or-one indicator. -/
private def spike (p j : ℕ) : ℝ := if j = p then 1 else 0

private theorem spike_sum (p n : ℕ) : (∑ j ∈ Finset.range n, spike p j) ≤ 1 := by
  by_cases h : p < n <;> simp [spike, h]

private theorem harmonic_poly_sum {d t : ℕ} :
    (∑ j ∈ Finset.range (t + 1), (1 + H (j + 1)) ^ d / (j + 1 : ℕ)) ≤
      (1 + H (t + 1)) ^ d * H (t + 1) := by
  nth_rw 2 [H_sum (t + 1)]
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun j hj => ?_
  rw [mul_one_div]
  apply div_le_div_of_nonneg_right _ (by positivity)
  apply pow_le_pow_left₀ (by linarith [H_nonneg (j + 1)])
  have hj' : j < t + 1 := Finset.mem_range.mp hj
  exact add_le_add_right (H_mono (by omega : j + 1 ≤ t + 1)) _

private theorem sparse_mean {s u : ℕ → X} {E : ℝ} (hE : 0 ≤ E) (p d t : ℕ)
    (hp : ∀ j, dist (s j) (u j) ≤ E *
      (spike p j + (d : ℝ) * (1 + H (j + 1)) ^ (d - 1) / (j + 1 : ℕ))) :
    meanDistance s u t ≤ E * (1 + (d : ℝ) * (1 + H (t + 1)) ^ (d - 1) * H (t + 1)) /
      (t + 1 : ℕ) := by
  unfold meanDistance
  apply div_le_div_of_nonneg_right _ (by positivity)
  rw [Fin.sum_univ_eq_sum_range (fun j => dist (s j) (u j))]
  refine (Finset.sum_le_sum (fun j _ => hp j)).trans ?_
  rw [← Finset.mul_sum, Finset.sum_add_distrib]
  apply mul_le_mul_of_nonneg_left _ hE
  apply add_le_add (spike_sum p _)
  simp_rw [mul_div_assoc]
  rw [← Finset.mul_sum, mul_assoc]
  exact mul_le_mul_of_nonneg_left harmonic_poly_sum (by positivity)

/-- A finite quantitative bound for changing one embedding at an arbitrary
position. The local residual term appears only at the changed position itself. -/
theorem stack_single_site_bound (layers : ℕ → Layer X) {K : ℝ} (hK : 0 ≤ K)
    (depth : ℕ) (hg : ∀ l < depth, (layers l).gain ≤ K) (p : ℕ) (s u : ℕ → X)
    (hsame : ∀ j, j ≠ p → s j = u j) (t : ℕ) :
    dist (stack layers s depth t) (stack layers u depth t) ≤
      dist (s p) (u p) * K ^ depth * ((if t = p then 1 else 0) +
        (depth : ℝ) * (1 + H (t + 1)) ^ (depth - 1) / (t + 1 : ℕ)) := by
  let e := dist (s p) (u p)
  induction depth generalizing t with
  | zero =>
    by_cases ht : t = p
    · simp [ht, stack]
    · simp [ht, hsame t ht, stack]
  | succ d ih =>
    let E := e * K ^ d
    have hE : 0 ≤ E := mul_nonneg dist_nonneg (pow_nonneg hK _)
    have hp (j : ℕ) : dist (stack layers s d j) (stack layers u d j) ≤ E *
        (spike p j + (d : ℝ) * (1 + H (j + 1)) ^ (d - 1) / (j + 1 : ℕ)) :=
      ih (fun l hl => hg l (by omega)) j
    have hm := sparse_mean hE p d t hp
    have hn := add_nonneg (dist_nonneg (x := stack layers s d t) (y := stack layers u d t))
      (meanDistance_nonneg (stack layers s d) (stack layers u d) t)
    refine ((layers d).influence (stack layers s d) (stack layers u d) t).trans
      ((mul_le_mul (hg d (by omega)) (add_le_add (hp t) hm) hn hK).trans ?_)
    let h := H (t + 1)
    let n : ℝ := (t + 1 : ℕ)
    have h1 : 1 ≤ (1 + h) ^ d := one_le_pow₀ (le_add_of_nonneg_right (H_nonneg _))
    have hrec : (d : ℝ) * ((1 + h) ^ (d - 1) * (1 + h)) = (d : ℝ) * (1 + h) ^ d := by
      cases d <;> simp [pow_succ]
    have hn' : 0 < n := by dsimp [n]; positivity
    change K * (E * (spike p t + d * (1 + h) ^ (d - 1) / n) +
      E * (1 + d * (1 + h) ^ (d - 1) * h) / n) ≤ _
    rw [pow_succ, Nat.add_sub_cancel, Nat.cast_succ]
    rw [← mul_assoc (dist (s p) (u p))]
    change _ ≤ E * K * (spike p t + (d + 1) * (1 + h) ^ d / n)
    calc
      _ = E * K * (spike p t + (1 + (d : ℝ) * ((1 + h) ^ (d - 1) * (1 + h))) / n) := by ring
      _ ≤ _ := by
        rw [hrec]
        apply mul_le_mul_of_nonneg_left _ (mul_nonneg hE hK)
        apply add_le_add_right
        apply div_le_div_of_nonneg_right _ hn'.le
        linarith only [h1]

/-- At any other position, the first-token rate also holds for an arbitrary
single-token substitution, with an explicit depth-dependent multiplier. -/
theorem stack_remote_log_upper (layers : ℕ → Layer X) {K : ℝ} (hK : 0 ≤ K)
    (d : ℕ) (hg : ∀ l ≤ d, (layers l).gain ≤ K) (p : ℕ) (s u : ℕ → X)
    (hsame : ∀ j, j ≠ p → s j = u j) (t : ℕ) (ht : t ≠ p) :
    dist (stack layers s (d + 1) t) (stack layers u (d + 1) t) ≤
      dist (s p) (u p) * K ^ (d + 1) *
        (((d + 1 : ℕ) : ℝ) * (2 + Real.log (t + 1 : ℕ)) ^ d / (t + 1 : ℕ)) := by
  have hi := stack_single_site_bound layers hK (d + 1) (fun l hl => hg l (by omega)) p s u hsame t
  simp only [ite_eq_right ht, zero_add, Nat.add_sub_cancel] at hi
  apply hi.trans
  apply mul_le_mul_of_nonneg_left _ (mul_nonneg dist_nonneg (pow_nonneg hK _))
  apply div_le_div_of_nonneg_right _ (by positivity)
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  apply pow_le_pow_left₀ (by linarith [H_nonneg (t + 1)])
  linarith [harmonic_le_one_add_log (t + 1)]

/-- Scalar causal softmax with all logits zero and values clipped to [0,1]. -/
noncomputable def uniformCoordinate : Head ℝ where
  score := fun _ _ _ _ => 0
  value := fun _ x => min 1 (max x 0)
  scoreBound := 0
  valBound := 1
  scoreLip := 0
  valLip := 1
  valBound_nonneg := by norm_num
  scoreLip_nonneg := le_rfl
  valLip_nonneg := by norm_num
  score_bounded := by simp
  val_bounded := by
    intro j x
    rw [abs_of_nonneg (le_min (by norm_num) (le_max_right _ _))]
    exact min_le_left _ _
  score_lipschitz := by simp
  val_lipschitz := by
    intro j a b
    rw [one_mul, Real.dist_eq]
    refine (abs_min_sub_min_le_max (1 : ℝ) (max a 0) 1 (max b 0)).trans ?_
    simp [abs_max_sub_max_le_abs]

/-- A residual-free layer selecting its sole scalar head. -/
noncomputable def uniformLayer : Layer ℝ where
  channels := 1
  heads := fun _ => uniformCoordinate
  combine := fun _ _ v => v 0
  headBound := 1
  combineLip := 1
  headBound_nonneg := by norm_num
  combineLip_nonneg := by norm_num
  gain_le := by simp [Head.gain, uniformCoordinate]
  combine_lipschitz := by
    intro i a b v w δ _ h
    simpa only [Real.dist_eq, one_mul] using (h 0).trans
      (le_add_of_nonneg_left (abs_nonneg (a - b)))

/-- The input stream with a single nonzero value at position zero. -/
def impulse (j : ℕ) : ℝ := if j = 0 then 1 else 0

private theorem uniform_eq_average (s : ℕ → ℝ) (hs : ∀ j, s j ∈ Set.Icc 0 1) (t : ℕ) :
    uniformLayer.eval s t = (∑ j ∈ Finset.range (t + 1), s j) / (t + 1 : ℕ) := by
  have h (j : Fin (t + 1)) : min 1 (max (s j.val) 0) = s j.val :=
    (congrArg (min 1) (max_eq_left (hs j.val).1)).trans (min_eq_right (hs j.val).2)
  simp [Layer.eval, uniformLayer, Head.eval, uniformCoordinate, softmaxAverage, h,
    Fin.sum_univ_eq_sum_range]

private theorem uniform_bounded (s : ℕ → ℝ) (hs : ∀ j, s j ∈ Set.Icc 0 1) (d t : ℕ) :
    stack (fun _ => uniformLayer) s d t ∈ Set.Icc 0 1 := by
  induction d generalizing t with
  | zero => exact hs t
  | succ d ih =>
    rw [stack, uniform_eq_average _ ih]
    refine ⟨div_nonneg (Finset.sum_nonneg fun j _ => (ih j).1) (by positivity),
      (div_le_one (by positivity)).mpr ?_⟩
    calc
      _ ≤ ∑ _j ∈ Finset.range (t + 1), (1 : ℝ) := Finset.sum_le_sum fun j _ => (ih j).2
      _ = _ := by simp

private theorem impulse_bounded (j : ℕ) : impulse j ∈ Set.Icc 0 1 := by
  by_cases h : j = 0 <;> simp [impulse, h]

private theorem H_power_bound (d n : ℕ) :
    H n ^ (d + 1) ≤ (d + 1 : ℕ) *
      ∑ j ∈ Finset.range n, H (j + 1) ^ d / (j + 1 : ℕ) := by
  induction n with
  | zero => simp [H]
  | succ n ih =>
    have hstep := abs_pow_sub_pow_le (H (n + 1)) (H n) (d + 1)
    have hle := H_mono (Nat.le_succ n)
    rw [abs_of_nonneg (sub_nonneg.mpr (pow_le_pow_left₀ (H_nonneg n) hle _)),
      abs_of_nonneg (sub_nonneg.mpr hle), abs_of_nonneg (H_nonneg (n + 1)),
      abs_of_nonneg (H_nonneg n), max_eq_left hle, Nat.add_sub_cancel] at hstep
    have hdiff : H (n + 1) - H n = (1 : ℝ) / (n + 1 : ℕ) := by rw [H_succ']; ring
    rw [hdiff] at hstep
    rw [Finset.sum_range_succ, mul_add]
    change H (n + 1) ^ (d + 1) - H n ^ (d + 1) ≤
      1 / ((n + 1 : ℕ) : ℝ) * ((d + 1 : ℕ) : ℝ) * H (n + 1) ^ d at hstep
    simp only [div_eq_mul_inv, one_mul] at hstep ih ⊢
    linarith only [ih, hstep]

/-- A fixed bounded uniform-softmax layer attains the matching harmonic order
for every depth and every position on one changed bit. -/
theorem uniform_stack_harmonic_lower (d t : ℕ) :
    H (t + 1) ^ d / ((d.factorial : ℝ) * (t + 1 : ℕ)) ≤
      dist (stack (fun _ => uniformLayer) impulse (d + 1) t)
        (stack (fun _ => uniformLayer) (fun _ => 0) (d + 1) t) := by
  let layers := fun _ : ℕ => uniformLayer
  have hz (l j : ℕ) : stack layers (fun _ => 0) l j = 0 := by
    induction l generalizing j with
    | zero => rfl
    | succ l ih =>
      change uniformLayer.eval _ _ = _
      rw [uniform_eq_average _ (fun i => by rw [ih]; simp)]
      simp [ih]
  have hn := uniform_bounded impulse impulse_bounded
  rw [Real.dist_eq, hz, sub_zero, abs_of_nonneg (hn _ _).1]
  induction d generalizing t with
  | zero =>
    change _ ≤ uniformLayer.eval impulse t
    rw [uniform_eq_average impulse impulse_bounded]
    simp [impulse]
  | succ d ih =>
    rw [stack, uniform_eq_average _ (hn _)]
    have hf : (0 : ℝ) < d.factorial := by positivity
    have hd : (0 : ℝ) < (d + 1 : ℕ) := by positivity
    have hsum := Finset.sum_le_sum (s := Finset.range (t + 1)) (fun j _ => ih j)
    rw [Nat.factorial_succ, Nat.cast_mul, ← div_div]
    apply div_le_div_of_nonneg_right _ (by positivity)
    calc
      _ ≤ (∑ j ∈ Finset.range (t + 1), H (j + 1) ^ d / (j + 1 : ℕ)) / d.factorial := by
        rw [← div_div, div_le_div_iff_of_pos_right hf]
        exact (div_le_iff₀ hd).mpr (by simpa only [mul_comm] using H_power_bound d (t + 1))
      _ = ∑ j ∈ Finset.range (t + 1), H (j + 1) ^ d / ((d.factorial : ℝ) * (j + 1 : ℕ)) := by
        rw [Finset.sum_div]
        refine Finset.sum_congr rfl fun j _ => ?_
        ring
      _ ≤ _ := hsum


/-- In terms of context length n=t+1, the same bounded uniform-softmax stack
has first-token influence at least log(n+1)^d / (d! n) at depth d+1. -/
theorem uniform_stack_log_lower (d t : ℕ) :
    Real.log (t + 1 + 1 : ℕ) ^ d / ((d.factorial : ℝ) * (t + 1 : ℕ)) ≤
      dist (stack (fun _ => uniformLayer) impulse (d + 1) t)
        (stack (fun _ => uniformLayer) (fun _ => 0) (d + 1) t) := by
  refine le_trans ?_ (uniform_stack_harmonic_lower d t)
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact pow_le_pow_left₀ (Real.log_nonneg (by exact_mod_cast (by omega : 1 ≤ t + 1 + 1)))
    (log_add_one_le_harmonic (t + 1)) _

end RigorousNN.Autoregressive.Influence
