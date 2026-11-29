/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import RigorousNN.Autoregressive.LinearAttention
public import Mathlib.Data.Nat.Choose.Multinomial
public import Mathlib.Data.Sym.Card

/-!
# Approximate softmax by normalized polynomial features

An explicit symmetric Taylor feature map approximates dot-product attention in
every dimension. On logits in `[-1, 1]`, truncation at degree `r - 1` yields a
positive normalized kernel and worst-case error at most `12 / r!` on bounded
scalar values, independently of sequence length.
-/

@[expose] public section

open scoped BigOperators Matrix

namespace RigorousNN.Autoregressive.Attention

private noncomputable def weightedMean {n : ℕ} (w x : Fin n → ℝ) : ℝ :=
  (∑ j, w j * x j) / ∑ j, w j

private theorem sum_centered {n : ℕ} (w x : Fin n → ℝ) (hw : (∑ j, w j) ≠ 0) :
    ∑ j, w j * (x j - weightedMean w x) = 0 := by
  simp [weightedMean, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
  field_simp
  simp

/-- Normalizing a positive kernel costs at most twice its relative entrywise error
on values bounded by one. -/
private theorem weightedMean_stability {n : ℕ} [Nonempty (Fin n)] (a b x : Fin n → ℝ)
    (ha : ∀ j, 0 < a j) (hb : ∀ j, 0 < b j)
    (hx : ∀ j, |x j| ≤ 1) {η : ℝ} (herr : ∀ j, |a j - b j| ≤ η * a j) :
    |weightedMean a x - weightedMean b x| ≤ 2 * η := by
  have hA : 0 < ∑ j, a j := Finset.sum_pos (fun j _ => ha j) Finset.univ_nonempty
  have hB : 0 < ∑ j, b j := Finset.sum_pos (fun j _ => hb j) Finset.univ_nonempty
  have hy : |weightedMean b x| ≤ 1 := by
    rw [weightedMean, abs_div, abs_of_pos hB, div_le_one hB]
    calc
      _ ≤ ∑ j, |b j * x j| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ _ := Finset.sum_le_sum fun j _ => by
        rw [abs_mul, abs_of_pos (hb j)]
        exact mul_le_of_le_one_right (hb j).le (hx j)
  have hident : (∑ j, a j) * (weightedMean a x - weightedMean b x) =
      ∑ j, (a j - b j) * (x j - weightedMean b x) := by
    simp only [sub_mul, Finset.sum_sub_distrib, sum_centered b x hB.ne', sub_zero]
    simp [weightedMean, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
    field_simp
  have hbound : |∑ j, (a j - b j) * (x j - weightedMean b x)| ≤
      (∑ j, a j) * (2 * η) := by
    calc
      _ ≤ ∑ j, |(a j - b j) * (x j - weightedMean b x)| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ j, (η * a j) * 2 := by
        refine Finset.sum_le_sum fun j _ => ?_
        rw [abs_mul]
        apply mul_le_mul (herr j) _ (abs_nonneg _) ((abs_nonneg _).trans (herr j))
        exact (abs_sub _ _).trans (by linarith [hx j])
      _ = _ := by rw [← Finset.sum_mul, ← Finset.mul_sum]; ring
  rw [← hident, abs_mul, abs_of_pos hA] at hbound
  exact (mul_le_mul_iff_right₀ hA).mp hbound

/-- Query features and key features of a width-`r` Taylor approximation. -/
noncomputable def taylorQuery {m : ℕ} (r : ℕ) (q : Fin m → ℝ) :
    Matrix (Fin m) (Fin r) ℝ :=
  Matrix.of fun i k => (q i) ^ k.val / (k.val.factorial : ℝ)

noncomputable def taylorKey {n : ℕ} (r : ℕ) (k : Fin n → ℝ) : Matrix (Fin n) (Fin r) ℝ :=
  Matrix.of fun j l => (k j) ^ l.val

private theorem taylor_kernel {m n r : ℕ} (q : Fin m → ℝ) (k : Fin n → ℝ) (i : Fin m) (j : Fin n) :
    (taylorQuery r q * (taylorKey r k).transpose) i j =
      ∑ t ∈ Finset.range r, (q i * k j) ^ t / (t.factorial : ℝ) := by
  rw [← Fin.sum_univ_eq_sum_range]
  simp [taylorQuery, taylorKey, Matrix.mul_apply, mul_pow, div_mul_eq_mul_div]

private theorem taylor_error {r : ℕ} (hr : 0 < r) (z : ℝ) (hz : |z| ≤ 1) :
    |Real.exp z - ∑ t ∈ Finset.range r, z ^ t / (t.factorial : ℝ)| ≤ 2 / (r.factorial : ℝ) := by
  have hr' : (1 : ℝ) ≤ r := by exact_mod_cast hr
  calc
    _ ≤ _ := Real.exp_bound hz hr
    _ ≤ 1 * ((r.succ : ℝ) / ((r.factorial : ℝ) * r)) := by
      gcongr
      exact pow_le_one₀ (abs_nonneg z) hz
    _ ≤ _ := by
      rw [one_mul]
      push_cast
      have hf : 0 < (r.factorial : ℝ) := by exact_mod_cast r.factorial_pos
      apply (div_le_div_iff₀ (mul_pos hf (by positivity)) hf).mpr
      nlinarith [mul_nonneg hf.le (sub_nonneg.mpr hr')]

private theorem bounded_taylor_mixer_error {m n r w : ℕ} (hr : 3 ≤ r)
    (score : Matrix (Fin m) (Fin n) ℝ) (Q : Matrix (Fin m) (Fin w) ℝ)
    (K : Matrix (Fin n) (Fin w) ℝ)
    (hkernel : ∀ i j, (Q * K.transpose) i j =
      ∑ l ∈ Finset.range r, (score i j) ^ l / (l.factorial : ℝ))
    (hscore : ∀ i j, |score i j| ≤ 1) (x : Fin n → ℝ) (hx : ∀ j, |x j| ≤ 1) (i : Fin m) :
    |(softmax score *ᵥ x) i - (normalizedLinearMixer Q K *ᵥ x) i| ≤ 12 / (r.factorial : ℝ) := by
  classical
  rcases isEmpty_or_nonempty (Fin n) with hn | hn
  · simpa [Matrix.mulVec, dotProduct] using (by positivity : 0 ≤ 12 / (r.factorial : ℝ))
  let a (j : Fin n) := Real.exp (score i j)
  let b (j : Fin n) := (Q * K.transpose) i j
  have he (j : Fin n) : |a j - b j| ≤ 2 / (r.factorial : ℝ) := by
    simpa [a, b, hkernel] using taylor_error (by omega : 0 < r) _ (hscore i j)
  have ha (j : Fin n) : 1 / 3 < a j := by
    have hz : -1 ≤ score i j := (abs_le.mp (hscore i j)).1
    exact (lt_trans (by norm_num) Real.exp_neg_one_gt_d9).trans_le (Real.exp_le_exp.mpr hz)
  have hf : (6 : ℝ) ≤ r.factorial := by
    exact_mod_cast (Nat.factorial_le hr : (3 : ℕ).factorial ≤ r.factorial)
  have hb (j : Fin n) : 0 < b j := by
    have hz : (2 : ℝ) / r.factorial ≤ 1 / 3 := (div_le_iff₀ (by positivity)).mpr (by linarith)
    linarith [(abs_le.mp (he j)).2, ha j]
  have hrel (j : Fin n) : |a j - b j| ≤ (6 / r.factorial) * a j := by
    apply (he j).trans
    rw [div_mul_eq_mul_div]
    exact div_le_div_of_nonneg_right (by linarith [ha j]) (by positivity)
  have h := weightedMean_stability a b x (fun j => Real.exp_pos _) hb hx hrel
  convert h using 1
  · congr 1
    simp [softmax, normalizedLinearMixer_apply, weightedMean, a, b, Matrix.mulVec,
      dotProduct, div_eq_mul_inv, ← Finset.sum_mul, mul_right_comm]
  · ring

/-- A width-`r` row-normalized linear feature head approximates scalar softmax on
all query/key blocks with `|q_i k_j| ≤ 1`. Its absolute error on values bounded
by one is at most `12 / r!` at every query, independently of the number of keys. -/
theorem bounded_scalar_softmax_taylor_error {m n r : ℕ} (hr : 3 ≤ r)
    (q : Fin m → ℝ) (k : Fin n → ℝ) (hscore : ∀ i j, |q i * k j| ≤ 1)
    (x : Fin n → ℝ) (hx : ∀ j, |x j| ≤ 1) (i : Fin m) :
    |(softmax (Matrix.of fun i j => q i * k j) *ᵥ x) i -
      (normalizedLinearMixer (taylorQuery r q) (taylorKey r k) *ᵥ x) i| ≤
      12 / (r.factorial : ℝ) :=
  bounded_taylor_mixer_error hr _ _ _ (taylor_kernel q k) hscore x hx i

/-- The symmetric monomials of total degree below the Taylor cutoff. -/
abbrev TaylorMonomial (d r : ℕ) := (l : Fin r) × Sym (Fin d) l.val

/-- The multi-dimensional feature count includes each monomial once. -/
theorem card_taylorMonomial (d r : ℕ) :
    Fintype.card (TaylorMonomial d r) = ∑ l : Fin r, Nat.multichoose d l.val := by
  simp [TaylorMonomial, Fintype.card_sigma, Sym.card_sym_eq_multichoose]

/-- Multinomial coefficient times the query monomial for one feature. -/
noncomputable def queryMonomial {m d : ℕ} (r : ℕ) (q : Matrix (Fin m) (Fin d) ℝ)
    (i : Fin m) (u : TaylorMonomial d r) : ℝ :=
  ((u.2.val.countPerms : ℝ) / (u.1.val.factorial : ℝ)) * (u.2.val.map (q i)).prod

/-- Key monomial for one feature. -/
noncomputable def keyMonomial {n d : ℕ} (r : ℕ) (k : Matrix (Fin n) (Fin d) ℝ)
    (j : Fin n) (u : TaylorMonomial d r) : ℝ := (u.2.val.map (k j)).prod

/-- The explicit symmetric Taylor feature map on queries, indexed by degree and
unordered multisets of coordinate positions. -/
noncomputable def multiTaylorQuery {m d : ℕ} (r : ℕ) (q : Matrix (Fin m) (Fin d) ℝ) :
    Matrix (Fin m) (Fin (Fintype.card (TaylorMonomial d r))) ℝ :=
  Matrix.of fun i h => queryMonomial r q i ((Fintype.equivFin _).symm h)

/-- The matching key map uses the same monomials. -/
noncomputable def multiTaylorKey {n d : ℕ} (r : ℕ) (k : Matrix (Fin n) (Fin d) ℝ) :
    Matrix (Fin n) (Fin (Fintype.card (TaylorMonomial d r))) ℝ :=
  Matrix.of fun j h => keyMonomial r k j ((Fintype.equivFin _).symm h)

private lemma multiTaylor_kernel {m n d : ℕ} (r : ℕ)
    (q : Matrix (Fin m) (Fin d) ℝ) (k : Matrix (Fin n) (Fin d) ℝ) (i : Fin m) (j : Fin n) :
    (multiTaylorQuery r q * (multiTaylorKey r k).transpose) i j =
      ∑ l ∈ Finset.range r, ((q * k.transpose) i j) ^ l / (l.factorial : ℝ) := by
  change (∑ h, queryMonomial r q i ((Fintype.equivFin _).symm h) *
    keyMonomial r k j ((Fintype.equivFin _).symm h)) = _
  rw [(Fintype.equivFin (TaylorMonomial d r)).symm.sum_comp
    (fun u => queryMonomial r q i u * keyMonomial r k j u)]
  rw [Fintype.sum_sigma, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [Matrix.mul_apply, Finset.sum_pow, Finset.sym_univ]
  simp only [Matrix.transpose_apply, queryMonomial, keyMonomial, Multiset.prod_map_mul]
  simp only [div_eq_mul_inv, Finset.sum_mul]
  refine Finset.sum_congr rfl fun u _ => ?_
  ring

/-- A length-independent, explicit normalized linear-feature approximation for
bounded dot-product logits in arbitrary dimension. Width is the number of symmetric
monomials of degree below `r`, given by `card_taylorMonomial`. -/
theorem bounded_dotProduct_softmax_taylor_error {m n d r : ℕ} (hr : 3 ≤ r)
    (q : Matrix (Fin m) (Fin d) ℝ) (k : Matrix (Fin n) (Fin d) ℝ)
    (hscore : ∀ i j, |(q * k.transpose) i j| ≤ 1)
    (x : Fin n → ℝ) (hx : ∀ j, |x j| ≤ 1) (i : Fin m) :
    |(softmax (q * k.transpose) *ᵥ x) i -
      (normalizedLinearMixer (multiTaylorQuery r q) (multiTaylorKey r k) *ᵥ x) i| ≤
      12 / (r.factorial : ℝ) :=
  bounded_taylor_mixer_error hr _ _ _ (multiTaylor_kernel r q k) hscore x hx i

end RigorousNN.Autoregressive.Attention
