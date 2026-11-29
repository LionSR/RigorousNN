/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.AttentionDimension
public import Mathlib.InformationTheory.Hamming

/-!
# Exact two-head softmax retrieval

On a fully visible block with a common scalar value at each key, the identity
mixing matrix copies each input value to its matching output. Two softmax heads
with a fixed scalar output projection realize exact copying on `n + 1` positions
if their total query/key dimension is `n`. Every exact two-head realization needs
at least this many coordinates. Position-specific query and key parameters are allowed.
-/

@[expose] public section

open scoped BigOperators Matrix

namespace RigorousNN.Autoregressive.Attention

private lemma log_softmax {n : ℕ} (s : Matrix (Fin n) (Fin n) ℝ) (i j : Fin n) :
    Real.log (softmax s i j) = s i j - Real.log (∑ k, Real.exp (s i k)) := by
  have hd : 0 < ∑ k, Real.exp (s i k) := (Real.exp_pos (s i j)).trans_le
    (Finset.single_le_sum (fun _ _ => (Real.exp_pos _).le) (Finset.mem_univ j))
  simp [softmax, Real.log_div (Real.exp_pos _).ne' hd.ne']

private lemma softmax_pos {n : ℕ} (s : Matrix (Fin n) (Fin n) ℝ) (i j : Fin n) :
    0 < softmax s i j := by
  exact div_pos (Real.exp_pos _) ((Real.exp_pos (s i j)).trans_le
    (Finset.single_le_sum (fun _ _ => (Real.exp_pos _).le) (Finset.mem_univ j)))

/-- A nonzero diagonal difference of two proportionally scaled positive softmax
matrices forces a lower bound on their total feature dimension. Row-dependent
log normalizations use one additional rank-one term. -/
private theorem rank_of_diagonal_difference {n r s : ℕ}
    (Q K : Matrix (Fin n) (Fin r) ℝ) (U V : Matrix (Fin n) (Fin s) ℝ)
    {c : ℝ} (hc : 0 < c)
    (hoff : ∀ i j, i ≠ j → softmax (Q * K.transpose) i j = c * softmax (U * V.transpose) i j)
    (hon : ∀ i, softmax (Q * K.transpose) i i ≠ c * softmax (U * V.transpose) i i) :
    n ≤ r + s + 1 := by
  let S := Q * K.transpose
  let T := U * V.transpose
  let D : Matrix (Fin n) (Fin n) ℝ := Matrix.of fun i j =>
    Real.log (softmax S i j) - Real.log (softmax T i j) - Real.log c
  have hz (i j : Fin n) : D i j = 0 ↔ softmax S i j = c * softmax T i j := by
    change Real.log (softmax S i j) - Real.log (softmax T i j) - Real.log c = 0 ↔ _
    rw [← Real.log_injOn_pos.eq_iff (softmax_pos S i j) (mul_pos hc (softmax_pos T i j)),
      Real.log_mul hc.ne' (softmax_pos T i j).ne']
    constructor <;> intro h <;> linarith
  have hD : D = Matrix.diagonal D.diag := by
    ext i j
    by_cases h : i = j
    · subst j; simp
    · rw [Matrix.diagonal_apply_ne _ h]
      exact (hz i j).mpr (hoff i j h)
  have hRank : D.rank = n := by
    rw [hD]
    apply (Matrix.rank_of_det_ne_zero _).trans (Fintype.card_fin n)
    rw [Matrix.det_diagonal]
    exact Finset.prod_ne_zero_iff.mpr fun i _ he => hon i ((hz i i).mp he)
  let bias (i : Fin n) := Real.log (∑ j, Real.exp (T i j)) -
    Real.log (∑ j, Real.exp (S i j)) - Real.log c
  let X : Matrix (Fin n) ((Fin r ⊕ Fin s) ⊕ Unit) ℝ :=
    Matrix.of fun i => Sum.elim (Sum.elim (Q i) (fun k => -U i k)) (fun _ => bias i)
  let Y : Matrix (Fin n) ((Fin r ⊕ Fin s) ⊕ Unit) ℝ :=
    Matrix.of fun j => Sum.elim (Sum.elim (K j) (V j)) (fun _ => 1)
  have hXY : D = X * Y.transpose := by
    ext i j
    simp [D, log_softmax, X, Y, S, T, bias, Fintype.sum_sum_type, Matrix.mul_apply]
    ring
  have hb := (Matrix.rank_mul_le_left X Y.transpose).trans X.rank_le_card_width
  simpa [← hXY, hRank] using hb

/-- Exact identity mixing with two standard-softmax heads requires combined
query/key dimension at least `n` on `n+1` positions. The real projection weights
are unrestricted. -/
theorem two_softmax_identity_min_width {n r s : ℕ}
    (Q K : Matrix (Fin (n + 1)) (Fin r) ℝ) (U V : Matrix (Fin (n + 1)) (Fin s) ℝ)
    (a b : ℝ) (he : a • softmax (Q * K.transpose) + b • softmax (U * V.transpose) = 1) :
    n ≤ r + s := by
  cases n with
  | zero => exact Nat.zero_le _
  | succ n =>
    let S := Q * K.transpose
    let T := U * V.transpose
    have he' (i j : Fin (n + 2)) :
        a * softmax S i j + b * softmax T i j = if i = j then 1 else 0 := by
      simpa [S, T, Matrix.one_apply] using congrFun (congrFun he i) j
    let i₀ := (0 : Fin (n + 2))
    let j₀ := (1 : Fin (n + 2))
    have hij : i₀ ≠ j₀ := by simp [i₀, j₀]
    have h0 := he' i₀ j₀
    rw [ite_eq_right hij] at h0
    have h1 := he' i₀ i₀
    rw [ite_eq_left rfl] at h1
    have ha : a ≠ 0 := by
      intro haz
      rw [haz, zero_mul, zero_add] at h0 h1
      rcases mul_eq_zero.mp h0 with hb | hb
      · simp [hb] at h1
      · exact (softmax_pos T _ _).ne' hb
    let c := -b / a
    have hca : c * a = -b := div_mul_cancel₀ _ ha
    have hoff (i j : Fin (n + 2)) (h : i ≠ j) : softmax S i j = c * softmax T i j := by
      have hij' := he' i j
      rw [ite_eq_right h] at hij'
      apply mul_left_cancel₀ ha
      calc
        a * softmax S i j = -b * softmax T i j := by linarith
        _ = _ := by rw [← hca]; ring
    have hc : 0 < c := pos_of_mul_pos_left ((hoff _ _ hij) ▸ softmax_pos S i₀ j₀)
      (softmax_pos T i₀ j₀).le
    have hon (i : Fin (n + 2)) : softmax S i i ≠ c * softmax T i i := by
      intro hd
      have hii := he' i i
      rw [ite_eq_left rfl, hd, ← mul_assoc, mul_comm a c, hca] at hii
      linarith
    have := rank_of_diagonal_difference Q K U V hc hoff hon
    omega

/-- All positive probability rows on `n+1` keys have an exact softmax realization
with dimension `n`, using the first key as the zero reference vector. -/
theorem positive_stochastic_softmax_width_pred {m n : ℕ}
    (P : Matrix (Fin m) (Fin (n + 1)) ℝ) (hp : ∀ i j, 0 < P i j)
    (hs : ∀ i, ∑ j, P i j = 1) :
    ∃ (Q : Matrix (Fin m) (Fin n) ℝ) (K : Matrix (Fin (n + 1)) (Fin n) ℝ),
      softmax (Q * K.transpose) = P := by
  let Q := Matrix.of fun (i : Fin m) (k : Fin n) => logOdds P 0 i k.succ
  let K := Matrix.of fun (j : Fin (n + 1)) (k : Fin n) => if k.succ = j then (1 : ℝ) else 0
  refine ⟨Q, K, ?_⟩
  suffices h : Q * K.transpose = logOdds P 0 by rw [h, softmax_logOdds P 0 hp hs]
  ext i j
  refine Fin.cases ?_ (fun j => ?_) j
  · simp [Q, K, Matrix.mul_apply, logOdds]
  · simp [Q, K, Matrix.mul_apply]

/-- Exact retrieval attains the lower bound. A uniform width-zero head cancels the
uniform part of a width-`n` head whose probability matrix is proportional to the
all-ones matrix plus the identity. Width zero means a constant-zero score matrix. -/
theorem two_softmax_identity_attain_width (n : ℕ) :
    ∃ Q K : Matrix (Fin (n + 1)) (Fin n) ℝ,
      ((n : ℝ) + 2) • softmax (Q * K.transpose) -
        ((n : ℝ) + 1) • softmax
          ((0 : Matrix (Fin (n + 1)) (Fin 0) ℝ) * (0 : Matrix (Fin 0) (Fin (n + 1)) ℝ)) = 1 := by
  let P : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ :=
    Matrix.of fun i j => (1 + (if i = j then 1 else 0)) / ((n : ℝ) + 2)
  have hp (i j : Fin (n + 1)) : 0 < P i j := by
    simp only [P, Matrix.of_apply]
    split_ifs <;> positivity
  have hs (i : Fin (n + 1)) : ∑ j, P i j = 1 := by
    simp [P, div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_add_distrib]
    field_simp
    ring
  obtain ⟨Q, K, h⟩ := positive_stochastic_softmax_width_pred P hp hs
  refine ⟨Q, K, ?_⟩
  rw [h]
  ext i j
  simp [P, softmax, Matrix.one_apply]
  split_ifs <;> field_simp <;> ring

/-! ### Using additional heads on a product alphabet -/

/-- Positional query coordinates relative to symbol zero in each tuple slot. -/
def tupleQuery (d k : ℕ) :
    Matrix (Fin d → Fin (k + 1)) (Fin d × Fin k) ℝ :=
  Matrix.of fun x p => (if x p.1 = p.2.succ then 0 else 1) - (if x p.1 = 0 then 0 else 1)

/-- Positional keys selecting the coordinate of each nonzero symbol. -/
noncomputable def tupleKey (d k : ℕ) (t : ℝ) :
    Matrix (Fin d → Fin (k + 1)) (Fin d × Fin k) ℝ :=
  Matrix.of fun y p => if y p.1 = p.2.succ then Real.log t else 0

private noncomputable def distanceScore {d k : ℕ} (t : ℝ) :
    Matrix (Fin d → Fin (k + 1)) (Fin d → Fin (k + 1)) ℝ :=
  Matrix.of fun x y => (hammingDist x y : ℝ) * Real.log t

private lemma distanceScore_sum {d k : ℕ} (t : ℝ) (x y : Fin d → Fin (k + 1)) :
    distanceScore t x y = ∑ l, if x l = y l then 0 else Real.log t := by
  unfold distanceScore
  rw [Matrix.of_apply, hammingDist, ← nsmul_eq_mul, ← Finset.sum_const, Finset.sum_filter]
  simp

private theorem tuple_score {d k : ℕ} (t : ℝ) (x y : Fin d → Fin (k + 1)) :
    (tupleQuery d k * (tupleKey d k t).transpose) x y =
      distanceScore t x y - distanceScore t x 0 := by
  simp only [Matrix.mul_apply, Fintype.sum_prod_type, distanceScore_sum,
    ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun l _ => ?_
  simp only [tupleQuery, tupleKey, Matrix.transpose_apply, Matrix.of_apply, Pi.zero_apply]
  by_cases hy : y l = 0
  · simp [hy, Ne.symm (Fin.succ_ne_zero _)]
  · obtain ⟨b, hb⟩ := Fin.exists_succ_eq_of_ne_zero hy
    simp only [← hb]
    rw [Finset.sum_eq_single b]
    · by_cases he : x l = b.succ <;> by_cases hz : x l = 0 <;>
        simp [he, hz]
    · intro c _ hc
      simp [Ne.symm hc]
    · simp

private theorem softmax_shift_row {I J : Type*} [Fintype J] (s : Matrix I J ℝ) (b : I → ℝ) :
    softmax (Matrix.of fun i j => s i j - b i) = softmax s := by
  ext i j
  simp [softmax, Real.exp_sub, div_eq_mul_inv, ← Finset.sum_mul, (Real.exp_pos _).ne', mul_assoc]

private theorem tuple_denom {d k : ℕ} (t : ℝ) (x : Fin d → Fin (k + 1)) :
    (∑ y, t ^ hammingDist x y) = (1 + k * t)^d := by
  have hlocal (z : Fin (k + 1)) : (∑ u : Fin (k + 1), if z = u then (1 : ℝ) else t) =
      1 + k * t := by
    have h (u : Fin (k + 1)) : (if z = u then (1 : ℝ) else t) =
        t + (if z = u then 1 - t else 0) := by split_ifs <;> ring
    simp [h, Finset.sum_add_distrib]
    ring
  have hd (y : Fin d → Fin (k + 1)) :
      t ^ hammingDist x y = ∏ l, (if x l = y l then 1 else t) := by
    calc
      _ = ∏ _l ∈ Finset.univ.filter (fun l => x l ≠ y l), t := by simp [hammingDist]
      _ = _ := by rw [Finset.prod_filter]; simp
  simp_rw [hd]
  rw [← Fintype.prod_sum (fun l u => if x l = u then (1 : ℝ) else t)]
  simp [hlocal]

private theorem tuple_softmax {d k : ℕ} {t : ℝ} (ht : 0 < t) (x y : Fin d → Fin (k + 1)) :
    softmax (tupleQuery d k * (tupleKey d k t).transpose) x y =
      t ^ hammingDist x y / (1 + k * t)^d := by
  have heq : tupleQuery d k * (tupleKey d k t).transpose =
      Matrix.of fun x y => distanceScore t x y - distanceScore t x 0 := by
    ext u v
    exact tuple_score t u v
  rw [heq, softmax_shift_row]
  simp [softmax, distanceScore, Real.exp_nat_mul, Real.exp_log ht, tuple_denom]

/-- On `(k+1)^d` positions, every mixing pattern depending only on Hamming distance
is an exact fixed scalar projection of `d+1` softmax heads. Each head has
`d k` coordinates, with positional queries shared across heads. -/
theorem tuple_distance_kernel_exact (d k : ℕ) (f : Fin (d + 1) → ℝ) :
    ∃ w : Fin (d + 1) → ℝ, ∀ (x y : Fin d → Fin (k + 1)),
      (∑ h, w h * softmax (tupleQuery d k * (tupleKey d k ((h.val : ℝ) + 1)).transpose) x y) =
      f ⟨hammingDist x y, by
        simpa using Nat.lt_succ_of_le (hammingDist_le_card_fintype (x := x) (y := y))⟩ := by
  let a (h : Fin (d + 1)) : ℝ := h.val + 1
  have ha (h : Fin (d + 1)) : 0 < a h := by dsimp [a]; positivity
  have hinj : Function.Injective a := by
    intro h l e
    exact Fin.ext (Nat.cast_injective (R := ℝ) (add_right_cancel e))
  have hunit : IsUnit (Matrix.vandermonde a) := Matrix.isUnit_iff_isUnit_det _ |>.mpr
    (isUnit_iff_ne_zero.mpr (Matrix.det_vandermonde_ne_zero_iff.mpr hinj))
  obtain ⟨c, hc⟩ := Matrix.vecMul_surjective_iff_isUnit.mpr hunit f
  refine ⟨fun h => c h * (1 + k * a h)^d, ?_⟩
  intro x y
  let e : Fin (d + 1) := ⟨hammingDist x y, by
    simpa using Nat.lt_succ_of_le (hammingDist_le_card_fintype (x := x) (y := y))⟩
  have hw (h : Fin (d + 1)) :
      c h * (1 + k * a h)^d * softmax (tupleQuery d k * (tupleKey d k (a h)).transpose) x y =
      c h * a h ^ e.val := by
    rw [tuple_softmax (ha h)]
    have hpos : 0 < 1 + k * a h := by positivity
    change _ = c h * a h ^ hammingDist x y
    field_simp
  change (∑ h, c h * (1 + k * a h)^d * softmax
    (tupleQuery d k * (tupleKey d k (a h)).transpose) x y) = f e
  simpa [hw, Matrix.vecMul, dotProduct] using congrFun hc e

/-- Taking the delta function of Hamming distance gives exact simultaneous copying.
For two-coordinate tuples, three heads of width `2k` suffice on `(k+1)^2`
positions. For binary tuples, `d+1` heads of width `d` suffice on `2^d` positions. -/
theorem tuple_identity_exact (d k : ℕ) :
    ∃ w : Fin (d + 1) → ℝ, ∀ (x y : Fin d → Fin (k + 1)),
      (∑ h, w h * softmax (tupleQuery d k * (tupleKey d k ((h.val : ℝ) + 1)).transpose) x y) =
        (if x = y then 1 else 0) := by
  obtain ⟨w, hw⟩ := tuple_distance_kernel_exact d k (fun e => if e.val = 0 then 1 else 0)
  exact ⟨w, fun x y => by simpa only [hammingDist_eq_zero] using hw x y⟩



private theorem vanishing_moments (r : ℕ) (t c : Fin r → ℝ) (ht : ∀ j, t j ≠ 0)
    (hzero : ∀ l : ℕ, 0 < l → l ≤ r → ∑ j, c j * (t j) ^ l = 0) :
    ∑ j, c j = 0 := by
  induction r with
  | zero => simp
  | succ r ih =>
    let C (j : Fin r) := c j.succ * (t j.succ - t 0)
    have hd (l : ℕ) : ∑ j, C j * t j.succ ^ l =
        (∑ j, c j * t j ^ (l + 1)) - t 0 * ∑ j, c j * t j ^ l := by
      simp only [Fin.sum_univ_succ, pow_succ, mul_add, Finset.mul_sum]
      rw [show c 0 * (t 0 ^ l * t 0) + (∑ j : Fin r, c j.succ * (t j.succ ^ l * t j.succ)) -
        (t 0 * (c 0 * t 0 ^ l) + ∑ j : Fin r, t 0 * (c j.succ * t j.succ ^ l)) =
        (∑ j : Fin r, c j.succ * (t j.succ ^ l * t j.succ)) -
        ∑ j : Fin r, t 0 * (c j.succ * t j.succ ^ l) by ring, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      dsimp [C]; ring
    have hc := ih (fun j => t j.succ) C (fun j => ht j.succ) fun l hl hb => by
      rw [hd l, hzero (l + 1) (by omega) (by omega), hzero l hl (by omega)]
      ring
    have h := hd 0
    rw [show 0 + 1 = 1 by decide, hzero 1 (by decide) (by omega)] at h
    simp only [pow_zero, mul_one, hc, zero_sub, zero_eq_neg] at h
    exact (mul_eq_zero.mp h).resolve_left (ht 0)

private theorem distance_moment {d k r : ℕ} (t c : Fin r → ℝ)
    (ht : ∀ j, 0 < t j) (hid : ∀ (x y : Fin d → Fin (k + 2)),
      (∑ h, c h * softmax (tupleQuery d (k + 1) * (tupleKey d (k + 1) (t h)).transpose) x y) =
        if x = y then 1 else 0) (e : ℕ) (he : e ≤ d) :
    ∑ j, (c j / (1 + (k + 1 : ℕ) * t j) ^ d) * t j ^ e = if e = 0 then 1 else 0 := by
  let y (i : Fin d) : Fin (k + 2) := if i.val < e then (0 : Fin (k + 1)).succ else 0
  have hfilter : (Finset.univ.filter fun i : Fin d => (0 : Fin (k + 2)) ≠ y i) =
      (Finset.univ.filter fun i : Fin d => i.val < e) := by
    ext i
    by_cases h : i.val < e <;> simp [y, h]
  have hdist : hammingDist (0 : Fin d → Fin (k + 2)) y = e := by
    change (Finset.univ.filter fun i : Fin d => (0 : Fin (k + 2)) ≠ y i).card = e
    rw [hfilter]
    by_cases hlt : e < d
    · let m : Fin d := ⟨e, hlt⟩
      have hsets : (Finset.univ.filter fun i : Fin d => i.val < e) = Finset.Iio m := by
        ext i
        simp [m, Fin.lt_def]
      rw [hsets, Fin.card_Iio]
    · have h : e = d := by omega
      simp [h]
  have h := hid 0 y
  simp_rw [fun j => tuple_softmax (ht j) 0 y, hdist] at h
  have heq : (0 : Fin d → Fin (k + 2)) = y ↔ e = 0 := by rw [← hdist, hammingDist_eq_zero]
  simp only [heq] at h
  convert h using 1
  exact Finset.sum_congr rfl fun j _ => by ring

/-- On an alphabet of two or more symbols, exact copying requires at least
d+1 radial softmax heads when every score is a scalar multiple of Hamming distance.
Temperatures and signed output weights are arbitrary, and repeated temperatures
are allowed. Together with tuple_identity_exact this gives the exact head count
within that shared positional geometry. -/
theorem tuple_identity_min_radial_heads {d k r : ℕ} (t c : Fin r → ℝ)
    (ht : ∀ j, 0 < t j) (hid : ∀ (x y : Fin d → Fin (k + 2)),
      (∑ h, c h * softmax (tupleQuery d (k + 1) * (tupleKey d (k + 1) (t h)).transpose) x y) =
        if x = y then 1 else 0) : d + 1 ≤ r := by
  by_contra! hr
  let C (j : Fin r) := c j / (1 + (k + 1 : ℕ) * t j) ^ d
  have hzero := vanishing_moments r t C (fun j => (ht j).ne') fun l hl hb => by
    simpa [C, Nat.ne_of_gt hl] using distance_moment t c ht hid l (by omega)
  have hone := distance_moment t c ht hid 0 (by omega)
  simp only [pow_zero, mul_one, ↓reduceIte] at hone
  change (∑ j, C j) = 1 at hone
  linarith only [hzero, hone]

end RigorousNN.Autoregressive.Attention
