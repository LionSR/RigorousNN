/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.SchmidtApproximation
import RigorousNN.Autoregressive.MinimalBond

/-! # Accumulation of independent weak pair entanglement under width-one compression -/

namespace RigorousNN.Autoregressive.WeakPairs

open RBM

/-- Pair i occupies the adjacent physical sites 2i and 2i+1. -/
def site {m : ℕ} (i : Fin m) (b : Fin 2) : Fin (m * 2) := finProdFinEquiv (i, b)

def configurationEquiv (m : ℕ) : (Fin (m * 2) → Fin 2) ≃ (Fin m → Fin 2 → Fin 2) where
  toFun v i b := v (site i b)
  invFun z j := z (finProdFinEquiv.symm j).1 (finProdFinEquiv.symm j).2
  left_inv v := by
    funext j
    exact congrArg v (finProdFinEquiv.apply_symm_apply j)
  right_inv z := by funext i b; simp [site]

theorem sum_pair_product {m : ℕ} {K : Type*} [CommSemiring K]
    (f : Fin m → (Fin 2 → Fin 2) → K) :
    (∑ v : Fin (m * 2) → Fin 2, ∏ i, f i (fun b => v (site i b))) = ∏ i, ∑ s, f i s := by
  rw [Fintype.prod_sum]
  exact Fintype.sum_equiv (configurationEquiv m) _ _ (fun _ => rfl)

theorem sum_pair {K : Type*} [AddCommMonoid K] (f : (Fin 2 → Fin 2) → K) :
    (∑ s, f s) = ∑ x : Fin 2, ∑ y : Fin 2, f ![x,y] := by
  calc
    _ = ∑ p : Fin 2 × Fin 2, f ![p.1, p.2] := by
      apply Fintype.sum_equiv (finTwoArrowEquiv (Fin 2))
      intro s
      apply congrArg f
      funext k
      fin_cases k <;> rfl
    _ = _ := Fintype.sum_prod_type _

/-- Local state a|00⟩ + b|11⟩. -/
def localAmplitude (a b : ℝ) (s : Fin 2 → Fin 2) : ℂ :=
  if s 0 = s 1 then (if s 0 = 0 then (a : ℂ) else (b : ℂ)) else 0

/-- Tensor product of m identical weakly entangled pairs. -/
def state (m : ℕ) (a b : ℝ) (v : Fin (m * 2) → Fin 2) : ℂ :=
  ∏ i, localAmplitude a b (fun j => v (site i j))

theorem local_mass (a b : ℝ) :
    ∑ s, ‖localAmplitude a b s‖ ^ 2 = a ^ 2 + b ^ 2 := by
  rw [sum_pair]
  simp [Fin.sum_univ_two, localAmplitude, Real.norm_eq_abs, sq_abs]

theorem state_mass (m : ℕ) {a b : ℝ} (hn : a ^ 2 + b ^ 2 = 1) :
    ∑ v, ‖state m a b v‖ ^ 2 = 1 := by
  simp only [state, norm_prod, ← Finset.prod_pow]
  rw [sum_pair_product (fun _ s => ‖localAmplitude a b s‖ ^ 2)]
  simp [local_mass, hn]

private theorem local_overlap {a b : ℝ} (hb : 0 ≤ b) (hba : b ≤ a) (g h : Fin 2 → ℂ) :
    ‖∑ s, star (localAmplitude a b s) * (g (s 0) * h (s 1))‖ ^ 2 ≤
      a ^ 2 * (∑ s : Fin 2 → Fin 2, ‖g (s 0) * h (s 1)‖ ^ 2) := by
  have ha := hb.trans hba
  rw [sum_pair, sum_pair]
  simp only [Fin.sum_univ_two, localAmplitude, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val_fin_one, ite_true, ite_false, zero_ne_one, one_ne_zero, map_zero,
    Complex.star_def, Complex.conj_ofReal, zero_mul, add_zero, zero_add, norm_mul, mul_pow]
  have hh : ‖(a : ℂ) * (g 0 * h 0) + (b : ℂ) * (g 1 * h 1)‖ ≤
      a * (‖g 0‖ * ‖h 0‖ + ‖g 1‖ * ‖h 1‖) := by
    apply (norm_add_le _ _).trans
    simp only [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg ha, abs_of_nonneg hb]
    rw [mul_add]
    exact add_le_add_right (mul_le_mul_of_nonneg_right hba (by positivity)) _
  calc
    _ ≤ (a * (‖g 0‖ * ‖h 0‖ + ‖g 1‖ * ‖h 1‖)) ^ 2 := by
      exact pow_le_pow_left₀ (norm_nonneg _) hh 2
    _ ≤ _ := by
      rw [mul_pow]
      apply mul_le_mul_of_nonneg_left _ (sq_nonneg a)
      nlinarith [sq_nonneg (‖g 0‖ * ‖h 1‖ - ‖g 1‖ * ‖h 0‖)]

private theorem prod_sites {m : ℕ} {K : Type*} [CommMonoid K] (g : Fin (m * 2) → K) :
    (∏ j, g j) = ∏ i : Fin m, g (site i 0) * g (site i 1) := by
  rw [← Equiv.prod_comp finProdFinEquiv g, Fintype.prod_prod_type]
  simp [site, Fin.prod_univ_two]

/-- Homogeneous overlap bound against every product of individual site functions. -/
theorem product_overlap {m : ℕ} {a b : ℝ} (hb : 0 ≤ b) (hba : b ≤ a)
    (c : ℂ) (g : Fin (m * 2) → Fin 2 → ℂ) :
    ‖∑ v, star (state m a b v) * (c * ∏ i, g i (v i))‖ ^ 2 ≤
      (a ^ 2) ^ m * ∑ v : Fin (m * 2) → Fin 2, ‖c * ∏ i, g i (v i)‖ ^ 2 := by
  let F (i : Fin m) (s : Fin 2 → Fin 2) := g (site i 0) (s 0) * g (site i 1) (s 1)
  have hprod (v : Fin (m * 2) → Fin 2) :
      (∏ i, g i (v i)) = ∏ i, F i (fun j => v (site i j)) := prod_sites _
  have ho (v : Fin (m * 2) → Fin 2) :
      star (state m a b v) * (c * ∏ i, g i (v i)) =
        c * ∏ i, (star (localAmplitude a b (fun j => v (site i j))) *
          F i (fun j => v (site i j))) := by
    have hstar : star (state m a b v) = ∏ i, star (localAmplitude a b fun j => v (site i j)) :=
      map_prod (starRingEnd ℂ) _ _
    rw [hprod, hstar]
    conv_rhs => rw [Finset.prod_mul_distrib]
    ring
  have hmass : (∑ v : Fin (m * 2) → Fin 2, ‖c * ∏ i, g i (v i)‖ ^ 2) =
      ‖c‖ ^ 2 * ∏ i, ∑ s, ‖F i s‖ ^ 2 := by
    simp_rw [hprod, norm_mul, mul_pow, norm_prod, ← Finset.prod_pow]
    rw [← Finset.mul_sum, sum_pair_product (fun i s => ‖F i s‖ ^ 2)]
  simp_rw [ho]
  rw [← Finset.mul_sum, sum_pair_product (fun i s => star (localAmplitude a b s) * F i s),
    norm_mul, mul_pow, norm_prod, ← Finset.prod_pow, hmass]
  rw [mul_left_comm]
  apply mul_le_mul_of_nonneg_left _ (sq_nonneg ‖c‖)
  calc
    _ ≤ ∏ i : Fin m, (a ^ 2 * ∑ s, ‖F i s‖ ^ 2) := by
      apply Finset.prod_le_prod₀
      · exact fun _ _ => sq_nonneg _
      · exact fun i _ => local_overlap hb hba (g (site i 0)) (g (site i 1))
    _ = _ := by simp [Finset.prod_mul_distrib]

/-- In bond dimension one, every transfer matrix is a scalar. -/
theorem openMPS_one_eval {n : ℕ} (A : OpenMPS n 1) (v : Fin n → Fin 2) :
    A.eval v = (A.leftVec 0 * A.rightVec 0) * ∏ i, A.tensors i (v i) 0 0 := by
  have hp : ∀ (k : ℕ) (hk : k ≤ n), A.prefixVec v k hk 0 =
      A.leftVec 0 * ∏ i : Fin k, A.tensors (Fin.castLE hk i) (v (Fin.castLE hk i)) 0 0 := by
    intro k
    induction k with
    | zero => simp [OpenMPS.prefixVec]
    | succ k ih =>
      intro hk
      simp only [OpenMPS.prefixVec, Matrix.vecMul, dotProduct, Fin.sum_univ_one, ih,
        Fin.prod_univ_castSucc, ← mul_assoc]
      rfl
  unfold OpenMPS.eval dotProduct
  rw [Fin.sum_univ_one, hp]
  change (A.leftVec 0 * ∏ i, A.tensors i (v i) 0 0) * A.rightVec 0 = _
  ring

private theorem sum_reorder {n : ℕ} (π : Equiv.Perm (Fin n)) (ψ : (Fin n → Fin 2) → ℂ)
    (A : OpenMPS n 1) :
    (∑ v, ‖inSiteOrder π ψ v - A.eval v‖ ^ 2) =
      ∑ v, ‖ψ v - ((A.leftVec 0 * A.rightVec 0) *
        ∏ i, A.tensors (π.symm i) (v i) 0 0)‖ ^ 2 := by
  let e := π.arrowCongr (Equiv.refl (Fin 2))
  apply Fintype.sum_equiv e
  intro v
  rw [openMPS_one_eval]
  apply congrArg (fun z => ‖ψ (e v) - (A.leftVec 0 * A.rightVec 0) * z‖ ^ 2)
  calc
    _ = ∏ i, A.tensors (π.symm (π i)) (e v (π i)) 0 0 := by simp [e, Equiv.arrowCongr]
    _ = _ := Equiv.prod_comp π (fun i => A.tensors (π.symm i) (e v i) 0 0)

/-- Global squared error of every width-one MPS on every site ordering. -/
theorem all_orders_error_ge {m : ℕ} {a b : ℝ} (hb : 0 ≤ b) (hba : b ≤ a)
    (hn : a ^ 2 + b ^ 2 = 1) (π : Equiv.Perm (Fin (m * 2))) (A : OpenMPS (m * 2) 1) :
    1 - (a ^ 2) ^ m ≤ ∑ v, ‖inSiteOrder π (state m a b) v - A.eval v‖ ^ 2 := by
  rw [sum_reorder]
  let c := A.leftVec 0 * A.rightVec 0
  let g (i : Fin (m * 2)) (x : Fin 2) := A.tensors (π.symm i) x 0 0
  let φ (v : Fin (m * 2) → Fin 2) := c * ∏ i, g i (v i)
  exact squaredError_ge_of_overlap (state m a b) φ (state_mass m hn) ((a ^ 2) ^ m)
    (pow_nonneg (sq_nonneg a) _) (product_overlap hb hba c g)

private def bitZero (j : Fin 2) : ℂ := if j = 0 then 1 else 0

private theorem bitZero_prod {n : ℕ} (v : Fin n → Fin 2) :
    ∏ i, bitZero (v i) = if v = 0 then 1 else 0 := by
  classical
  by_cases h : v = 0
  · simp [h, bitZero]
  · obtain ⟨i, hi⟩ := Function.ne_iff.mp h
    simp only [Pi.zero_apply] at hi
    simp only [ite_eq_right h]
    exact Finset.prod_eq_zero (Finset.mem_univ i) (by simp [bitZero, hi])

private theorem state_at_zero (m : ℕ) (a b : ℝ) : state m a b 0 = (a : ℂ) ^ m := by
  simp [state, localAmplitude]

/-- The product-state truncation retaining the all-zero spin configuration attains
the lower bound in every ordering. -/
theorem exists_width_one_minimizer {m : ℕ} {a b : ℝ} (hb : 0 ≤ b) (hba : b ≤ a)
    (hn : a ^ 2 + b ^ 2 = 1) (π : Equiv.Perm (Fin (m * 2))) :
    IsLeast {x : ℝ | ∃ A : OpenMPS (m * 2) 1,
      x = ∑ v, ‖inSiteOrder π (state m a b) v - A.eval v‖ ^ 2}
      (1 - (a ^ 2) ^ m) := by
  classical
  refine ⟨?_, ?_⟩
  · let A := OpenMPS.ofProductSum (n := m * 2) (D := 1) (fun _ => (a : ℂ) ^ m) (fun _ _ => bitZero)
    refine ⟨A, ?_⟩
    rw [sum_reorder]
    change _ = ∑ v : Fin (m * 2) → Fin 2, ‖state m a b v -
      (((a : ℂ) ^ m * 1) * ∏ i, (Matrix.diagonal (fun _ : Fin 1 => bitZero (v i))) 0 0)‖ ^ 2
    simp only [Matrix.diagonal_apply_eq, bitZero_prod, mul_one, mul_ite, mul_zero]
    have he (v : Fin (m * 2) → Fin 2) :
        ‖state m a b v - (if v = 0 then (a : ℂ)^m else 0)‖ ^ 2 =
        ‖state m a b v‖ ^ 2 - (if v = 0 then (a ^ 2) ^ m else 0) := by
      by_cases hv : v = 0
      · subst v
        simp [state_at_zero, norm_pow, Real.norm_eq_abs, ← pow_mul, Nat.mul_comm m 2,
          abs_of_nonneg (hb.trans hba)]
      · simp [hv]
    simp_rw [he]
    simp [Finset.sum_sub_distrib, state_mass m hn]
  · rintro x ⟨A, rfl⟩
    exact all_orders_error_ge hb hba hn π A

end RigorousNN.Autoregressive.WeakPairs
