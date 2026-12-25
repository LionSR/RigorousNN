/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Algebra.MvPolynomial.CommRing
import Mathlib.Algebra.MvPolynomial.Funext
import Mathlib.Algebra.MvPolynomial.PDeriv
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.MeasureTheory.Function.Jacobian
import Mathlib.MeasureTheory.Measure.Haar.OfBasis
import Mathlib.RingTheory.MvPolynomial.Basic
import Mathlib.Topology.Algebra.MvPolynomial

/-!
# Sign Patterns of Real Polynomials

Polynomials `f j`, `j ∈ κ`, of degree at most `d` in `n` real variables have at most
`(|κ| d + 2) ^ n` patterns of the conditions `0 < f j` (`card_sign_patterns_le`). Bounds of this
kind go back to Warren (*Lower bounds for approximation by nonlinear manifolds*, 1968). The usual
proof bounds the number of connected components of the complement of a hypersurface. The proof here
does not use components.

1. **Bézout's bound for nondegenerate zeros** (`card_nondegenerate_zeros_le`): a system of `n`
   polynomials of degree at most `D` in `n` variables has at most `D ^ n` real zeros at which the
   Jacobian matrix is invertible. If `p` is the system and the polynomials `q z` are dual to the
   zeros `z`, the products `p ^ α * q z` are linearly independent, because their lowest order
   terms at the zeros are. Comparing the number of these products of degree at most `K D + r` with
   the number of monomials and letting `K → ∞` gives the bound.
2. **A critical point in each region** (`exists_critical`): with `F = ∏ j, f j` and
   `Q = 1 + |x|²`, the function `F² Q ^ (-k) exp (a · x)` for small `a` has a critical point in the
   region of each strict sign pattern. These points are zeros of a polynomial system of degree
   `deg F + 2` (`critSystem`).
3. **Nondegeneracy** (`ae_critSystem_nondegenerate`): by Sard's lemma this holds for almost
   every `a`.
-/

open scoped BigOperators Topology
open Filter MvPolynomial
namespace RigorousNN.FNN
variable {ι : Type*} [Fintype ι]

/-- The derivative of a polynomial function. -/
lemma hasFDerivAt_eval (p : MvPolynomial ι ℝ) (x : ι → ℝ) :
    HasFDerivAt (fun y => eval y p)
      (∑ i, eval x (pderiv i p) • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : ι => ℝ) i) x := by
  classical
  induction p using MvPolynomial.induction_on with
  | C a => simpa using hasFDerivAt_const a x
  | add p q hp hq =>
    refine ((hp.add hq).congr_fderiv ?_).congr_of_eventuallyEq
      (Eventually.of_forall fun y => by simp)
    simp [add_smul, Finset.sum_add_distrib]
  | mul_X p j hp =>
    have h := hp.mul
      ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : ι => ℝ) j).hasFDerivAt (x := x))
    refine (h.congr_fderiv ?_).congr_of_eventuallyEq (Eventually.of_forall fun y => by simp)
    ext v
    have h1 : ∀ i, eval x (pderiv i (p * X j)) * v i =
        x j * (eval x (pderiv i p) * v i) + if i = j then eval x p * v i else 0 := fun i => by
      by_cases h : i = j
      · subst h; simp; ring
      · simp [pderiv_X_of_ne (Ne.symm h), h]; ring
    simp only [add_apply, smul_apply, sum_apply, ContinuousLinearMap.proj_apply, smul_eq_mul, h1,
      Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    ring

lemma hasDerivAt_eval_line (p : MvPolynomial ι ℝ) (x v : ι → ℝ) :
    HasDerivAt (fun t : ℝ => eval (x + t • v) p) (∑ i, eval x (pderiv i p) * v i) 0 := by
  have h1 : HasDerivAt (fun t : ℝ => x + t • v) v 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const v).const_add x
  have h2 := hasFDerivAt_eval p (x + (0 : ℝ) • v)
  have := h2.comp_hasDerivAt (0 : ℝ) h1
  simp only [zero_smul, add_zero] at this
  refine this.congr_deriv ?_
  simp

omit [Fintype ι] in
/-- Interpolation at finitely many points. -/
lemma exists_delta_poly (Z : Finset (ι → ℝ)) (z : ι → ℝ) :
    ∃ q : MvPolynomial ι ℝ, eval z q = 1 ∧ ∀ y ∈ Z, y ≠ z → eval y q = 0 := by
  classical
  have h : ∀ y : ι → ℝ, ∃ q : MvPolynomial ι ℝ, y ≠ z → eval z q = 1 ∧ eval y q = 0 := fun y => by
    by_cases hy : y = z
    · exact ⟨0, fun h => absurd hy h⟩
    · obtain ⟨i, hi⟩ := Function.ne_iff.1 hy
      have := sub_ne_zero.2 (Ne.symm hi)
      exact ⟨C (z i - y i)⁻¹ * (X i - C (y i)), fun _ => by simp [this]⟩
  choose q hq using h
  refine ⟨∏ y ∈ Z.erase z, q y, ?_, fun y hy hyz => ?_⟩ <;> rw [eval_prod]
  · exact Finset.prod_eq_one fun y hy => (hq y (Finset.ne_of_mem_erase hy)).1
  · exact Finset.prod_eq_zero (Finset.mem_erase.2 ⟨hyz, hy⟩) (hq y hyz).2

/-- The exponents of degree at most `K`. -/
abbrev Expo (ι : Type*) (K : ℕ) : Type _ := {α : ι →₀ ℕ // α.degree ≤ K}

omit [Fintype ι] in
instance [Finite ι] (K : ℕ) : Finite (Expo ι K) := (Finsupp.finite_of_degree_le K).to_subtype

noncomputable instance (K : ℕ) : Fintype (Expo ι K) := Fintype.ofFinite _

/-- The products `p ^ α * q` are linearly independent if the functions `q` are dual to
nondegenerate common zeros of the system `p`. -/
lemma linearIndependent_pow_mul [DecidableEq ι] (p : ι → MvPolynomial ι ℝ) (Z : Finset (ι → ℝ))
    (hZ : ∀ z ∈ Z, ∀ i, eval z (p i) = 0)
    (hJ : ∀ z ∈ Z, (Matrix.of fun i j => eval z (pderiv j (p i))).det ≠ 0)
    (q : (ι → ℝ) → MvPolynomial ι ℝ) (hq : ∀ z ∈ Z, eval z (q z) = 1)
    (hq0 : ∀ z ∈ Z, ∀ y ∈ Z, y ≠ z → eval y (q z) = 0) (K : ℕ) :
    LinearIndependent ℝ fun a : Expo ι K × Z => (∏ i, p i ^ a.1.1 i) * q a.2 := by
  classical
  rw [Fintype.linearIndependent_iff]
  intro c hc
  by_contra hne
  push Not at hne
  have hex : ∃ k, ∃ a : Expo ι K × Z, a.1.1.degree = k ∧ c a ≠ 0 := by
    obtain ⟨a, ha⟩ := hne; exact ⟨_, a, rfl, ha⟩
  obtain ⟨⟨α₀, z⟩, hα₀, hcα⟩ := Nat.find_spec hex
  set k := Nat.find hex with hk
  have hmin : ∀ a : Expo ι K × Z, a.1.1.degree < k → c a = 0 := fun a ha => by
    by_contra h; exact Nat.find_min hex ha ⟨a, rfl, h⟩
  let J : Matrix ι ι ℝ := Matrix.of fun i j => eval z.1 (pderiv j (p i))
  -- The lowest order terms at `z` vanish.
  have key : ∀ v : ι → ℝ, ∑ α : Expo ι K,
      (if α.1.degree = k then c (α, z) else 0) * ∏ i, (J.mulVec v) i ^ α.1 i = 0 := by
    intro v
    have hlim : Tendsto (fun t : ℝ => ∑ a : Expo ι K × Z, c a * (t ^ (a.1.1.degree - k) *
        (∏ i, (t⁻¹ * eval (z.1 + t • v) (p i)) ^ a.1.1 i) * eval (z.1 + t • v) (q a.2)))
        (𝓝[≠] 0) (𝓝 (∑ a : Expo ι K × Z, c a * ((0 : ℝ) ^ (a.1.1.degree - k) *
        (∏ i, (J.mulVec v) i ^ a.1.1 i) * eval z.1 (q a.2)))) := by
      refine tendsto_finsetSum _ fun a _ => Tendsto.const_mul _ (Tendsto.mul (Tendsto.mul ?_ ?_) ?_)
      · exact ((continuous_pow _).tendsto _).mono_left nhdsWithin_le_nhds
      · refine tendsto_finsetProd _ fun i _ => Tendsto.pow ?_ _
        have h := (hasDerivAt_eval_line (p i) z.1 v).tendsto_slope_zero
        simpa [hZ z.1 z.2 i, J, Matrix.mulVec, dotProduct] using h
      · have h : Continuous fun t : ℝ => eval (z.1 + t • v) (q a.2) :=
          (MvPolynomial.continuous_eval _).comp (by fun_prop)
        have := h.tendsto 0
        simp only [zero_smul, add_zero] at this
        exact this.mono_left nhdsWithin_le_nhds
    have h0 : (fun t : ℝ => ∑ a : Expo ι K × Z, c a * (t ^ (a.1.1.degree - k) *
        (∏ i, (t⁻¹ * eval (z.1 + t • v) (p i)) ^ a.1.1 i) * eval (z.1 + t • v) (q a.2)))
        =ᶠ[𝓝[≠] 0] fun _ => 0 := by
      filter_upwards [self_mem_nhdsWithin] with t ht
      have ht : t ≠ 0 := ht
      have h1 := congrArg (eval (z.1 + t • v)) hc
      simp only [map_sum, smul_eval, map_mul, map_prod, map_pow, map_zero] at h1
      rw [← mul_zero (t⁻¹ ^ k), ← h1, Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => ?_
      by_cases ha : a.1.1.degree < k
      · simp [hmin a ha]
      · have h2 : a.1.1.degree = ∑ i, a.1.1 i := Finsupp.degree_eq_sum _
        have h3 : t ^ (a.1.1.degree - k) * t⁻¹ ^ a.1.1.degree = t⁻¹ ^ k := by
          rw [← Nat.sub_add_cancel (not_lt.1 ha)]
          simp only [Nat.add_sub_cancel, pow_add]
          rw [← mul_assoc, ← mul_pow, mul_inv_cancel₀ ht, one_pow, one_mul]
        simp only [mul_pow, Finset.prod_mul_distrib, Finset.prod_pow_eq_pow_sum, ← h2]
        rw [← h3]; ring
    have h1 := tendsto_nhds_unique (hlim.congr' h0) tendsto_const_nhds
    rw [Fintype.sum_prod_type] at h1
    refine Eq.trans (Finset.sum_congr rfl fun α _ => ?_) h1
    rw [Finset.sum_eq_single z]
    · rw [hq z.1 z.2, mul_one]
      by_cases h : α.1.degree = k
      · simp [h]
      · rw [ite_eq_right h, zero_mul]
        rcases lt_or_gt_of_ne h with h | h
        · rw [hmin (α, z) h, zero_mul]
        · rw [zero_pow (Nat.sub_pos_of_lt h).ne']; simp
    · intro y _ hy
      rw [hq0 y.1 y.2 z.1 z.2 fun h => hy (Subtype.ext h.symm)]; simp
    · simp
  -- `J` is invertible, so the leading form vanishes everywhere.
  have hform : (∑ α : Expo ι K, monomial α.1 (if α.1.degree = k then c (α, z) else 0)) =
      (0 : MvPolynomial ι ℝ) := by
    refine MvPolynomial.funext fun y => ?_
    have := key (J⁻¹.mulVec y)
    rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ (isUnit_iff_ne_zero.2 (hJ z.1 z.2)),
      Matrix.one_mulVec] at this
    simp only [map_sum, eval_monomial, map_zero]
    refine Eq.trans (Finset.sum_congr rfl fun α _ => ?_) this
    congr 1
    exact Finsupp.prod_fintype _ _ fun _ => pow_zero _
  have h2 := congrArg (fun P => P.coeff α₀.1) hform
  simp only [MvPolynomial.coeff_sum] at h2
  rw [Finset.sum_eq_single α₀] at h2
  · rw [coeff_monomial, ite_eq_left rfl, ite_eq_left hα₀] at h2
    exact hcα (by simpa using h2)
  · intro β _ hβ
    rw [coeff_monomial, ite_eq_right fun h => hβ (Subtype.ext h)]
  · simp

lemma card_expo_mul_le [DecidableEq ι] (p : ι → MvPolynomial ι ℝ) {D : ℕ}
    (hp : ∀ i, (p i).totalDegree ≤ D) (Z : Finset (ι → ℝ))
    (hZ : ∀ z ∈ Z, ∀ i, eval z (p i) = 0)
    (hJ : ∀ z ∈ Z, (Matrix.of fun i j => eval z (pderiv j (p i))).det ≠ 0) :
    ∃ r, ∀ K, Z.card * Fintype.card (Expo ι K) ≤ Fintype.card (Expo ι (K * D + r)) := by
  classical
  choose q hq hq0 using exists_delta_poly Z
  refine ⟨Z.sup fun z => (q z).totalDegree, fun K => ?_⟩
  set r := Z.sup fun z => (q z).totalDegree
  have hli := linearIndependent_pow_mul p Z hZ hJ q (fun z _ => hq z) (fun z _ => hq0 z) K
  have hdeg : ∀ a : Expo ι K × Z, (∏ i, p i ^ a.1.1 i) * q a.2 ∈
      restrictTotalDegree ι ℝ (K * D + r) := fun a => by
    rw [mem_restrictTotalDegree]
    refine (totalDegree_mul _ _).trans (add_le_add ?_
      (Finset.le_sup (f := fun z => (q z).totalDegree) a.2.2))
    calc _ ≤ ∑ i, (p i ^ a.1.1 i).totalDegree := totalDegree_finsetProd _ _
      _ ≤ ∑ i, a.1.1 i * D := Finset.sum_le_sum fun i _ =>
          (totalDegree_pow _ _).trans (Nat.mul_le_mul_left _ (hp i))
      _ = a.1.1.degree * D := by rw [← Finset.sum_mul, Finsupp.degree_eq_sum]
      _ ≤ K * D := Nat.mul_le_mul_right _ a.1.2
  have hli' : LinearIndependent ℝ fun a : Expo ι K × Z =>
      (⟨_, hdeg a⟩ : restrictTotalDegree ι ℝ (K * D + r)) :=
    LinearIndependent.of_comp (restrictTotalDegree ι ℝ (K * D + r)).subtype hli
  have h := hli'.fintype_card_le_finrank
  have hb : Module.finrank ℝ (restrictTotalDegree ι ℝ (K * D + r)) =
      Fintype.card (Expo ι (K * D + r)) :=
    Module.finrank_eq_card_basis (basisRestrictSupport ℝ {n : ι →₀ ℕ | n.degree ≤ K * D + r})
  rw [hb, Fintype.card_prod, Fintype.card_coe, mul_comm] at h
  exact h

lemma card_expo_mul_add_le {D : ℕ} (hD : 0 < D) (K r : ℕ) :
    Fintype.card (Expo ι (K * D + r)) ≤ D ^ Fintype.card ι * Fintype.card (Expo ι (K + r)) := by
  classical
  let F : Expo ι (K * D + r) → (ι → Fin D) × Expo ι (K + r) := fun α =>
    (fun i => ⟨α.1 i % D, Nat.mod_lt _ hD⟩,
      ⟨Finsupp.equivFunOnFinite.symm fun i => α.1 i / D, by
        have h := α.2
        rw [Finsupp.degree_eq_sum] at h ⊢
        have h2 : (∑ i, α.1 i / D) * D ≤ ∑ i, α.1 i := by
          rw [Finset.sum_mul]; exact Finset.sum_le_sum fun i _ => Nat.div_mul_le_self _ _
        simp only [Finsupp.equivFunOnFinite_symm_apply_apply]
        have h3 : r ≤ r * D := Nat.le_mul_of_pos_right _ hD
        refine Nat.le_of_mul_le_mul_right ?_ hD
        rw [add_mul]; omega⟩)
  have hF : Function.Injective F := fun α β h => by
    refine Subtype.ext (Finsupp.ext fun i => ?_)
    have h1 := congrArg Fin.val (congrFun (congrArg Prod.fst h) i)
    have h2 := DFunLike.congr_fun (congrArg Subtype.val (congrArg Prod.snd h)) i
    simp only [F, Finsupp.equivFunOnFinite_symm_apply_apply] at h1 h2
    rw [← Nat.div_add_mod (α.1 i) D, h1, h2, Nat.div_add_mod]
  simpa using Fintype.card_le_of_injective F hF

lemma card_expo_le (K : ℕ) : Fintype.card (Expo ι K) ≤ (K + 1) ^ Fintype.card ι := by
  classical
  let F : Expo ι K → (ι → Fin (K + 1)) := fun α i => ⟨α.1 i, Nat.lt_succ_of_le <| by
    refine le_trans ?_ α.2
    rw [Finsupp.degree_eq_sum]
    exact Finset.single_le_sum (f := fun i => α.1 i) (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)⟩
  have hF : Function.Injective F := fun α β h =>
    Subtype.ext (Finsupp.ext fun i => congrArg Fin.val (congrFun h i))
  simpa using Fintype.card_le_of_injective F hF

/-- **Bézout's bound for nondegenerate real zeros**. -/
theorem card_nondegenerate_zeros_le [DecidableEq ι] (p : ι → MvPolynomial ι ℝ) {D : ℕ}
    (hD : 0 < D) (hp : ∀ i, (p i).totalDegree ≤ D) (Z : Finset (ι → ℝ))
    (hZ : ∀ z ∈ Z, ∀ i, eval z (p i) = 0)
    (hJ : ∀ z ∈ Z, (Matrix.of fun i j => eval z (pderiv j (p i))).det ≠ 0) :
    Z.card ≤ D ^ Fintype.card ι := by
  obtain ⟨r, hr⟩ := card_expo_mul_le p hp Z hZ hJ
  by_contra! hlt
  set B : ℕ := D ^ Fintype.card ι with hB
  have hB0 : (0 : ℝ) < B := by rw [hB]; positivity
  let S : ℕ → ℝ := fun K => Fintype.card (Expo ι K)
  have hstep : ∀ K, (1 + 1 / (B : ℝ)) * S K ≤ S (K + r) := fun K => by
    have h1 := (Nat.mul_le_mul_right (Fintype.card (Expo ι K)) hlt).trans
      ((hr K).trans (card_expo_mul_add_le hD K r))
    have h2 : ((B : ℝ) + 1) * S K ≤ B * S (K + r) := by
      simp only [S]; exact_mod_cast h1
    have : (1 + 1 / (B : ℝ)) * S K = ((B + 1) * S K) / B := by field_simp
    rw [this, div_le_iff₀ hB0]; linarith
  have hpow : ∀ m : ℕ, (1 + 1 / (B : ℝ)) ^ m ≤ S (m * r) := fun m => by
    induction m with
    | zero =>
      have : 0 < Fintype.card (Expo ι (0 * r)) := Fintype.card_pos_iff.2 ⟨⟨0, by simp⟩⟩
      simp only [S, pow_zero]; exact_mod_cast this
    | succ m ih =>
      rw [pow_succ', show (m + 1) * r = m * r + r by ring]
      exact (mul_le_mul_of_nonneg_left ih (by positivity)).trans (hstep _)
  have hb : ∀ m : ℕ, 1 ≤ m → (1 + 1 / (B : ℝ)) ^ m ≤
      ((r + 1 : ℕ) : ℝ) ^ Fintype.card ι * (m : ℝ) ^ Fintype.card ι := fun m hm => by
    refine (hpow m).trans ?_
    rw [← mul_pow]
    have h1 : Fintype.card (Expo ι (m * r)) ≤ ((r + 1) * m) ^ Fintype.card ι :=
      (card_expo_le _).trans (Nat.pow_le_pow_left (by nlinarith) _)
    simp only [S]; exact_mod_cast h1
  have hR : (1 : ℝ) < 1 + 1 / B := by linarith [one_div_pos.2 hB0]
  have hlim := (tendsto_pow_const_div_const_pow_of_one_lt (Fintype.card ι) hR).const_mul
    (((r + 1 : ℕ) : ℝ) ^ Fintype.card ι)
  rw [mul_zero] at hlim
  obtain ⟨m, hm, hm1⟩ := ((hlim.eventually (gt_mem_nhds one_pos)).and
    (eventually_ge_atTop 1)).exists
  have h3 : (0 : ℝ) < (1 + 1 / (B : ℝ)) ^ m := by positivity
  rw [← mul_div_assoc, div_lt_one h3] at hm
  exact absurd (hb m hm1) (not_le.2 hm)
/-! ### Sign patterns -/

section Warren
variable [DecidableEq ι]

/-- The polynomial `1 + ∑ i, x i ^ 2`. -/
noncomputable def quadPoly (ι : Type*) [Fintype ι] : MvPolynomial ι ℝ := 1 + ∑ i, X i ^ 2

omit [DecidableEq ι] in
lemma eval_quadPoly (x : ι → ℝ) : eval x (quadPoly ι) = 1 + ∑ i, x i ^ 2 := by simp [quadPoly]

omit [DecidableEq ι] in
lemma eval_quadPoly_pos (x : ι → ℝ) : 0 < eval x (quadPoly ι) := by
  rw [eval_quadPoly]; have := Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => sq_nonneg (x i)
  linarith

omit [DecidableEq ι] in
lemma pderiv_quadPoly (i : ι) : pderiv i (quadPoly ι) = 2 * X i := by
  classical
  rw [quadPoly, map_add, pderiv_one, zero_add, map_sum, Finset.sum_eq_single i]
  · rw [pderiv_pow, pderiv_X_self]; norm_num
  · intro j _ hj; rw [pderiv_pow, pderiv_X_of_ne hj, mul_zero]
  · simp

omit [DecidableEq ι] in
lemma totalDegree_quadPoly : (quadPoly ι).totalDegree ≤ 2 := by
  refine (totalDegree_add _ _).trans (max_le (by simp) (totalDegree_finsetSum_le fun i _ => ?_))
  exact (totalDegree_pow _ _).trans (by simp)

omit [Fintype ι] [DecidableEq ι] in
lemma totalDegree_pderiv_le [Finite ι] (i : ι) (F : MvPolynomial ι ℝ) :
    (pderiv i F).totalDegree ≤ F.totalDegree := by
  have := Fintype.ofFinite ι
  rw [totalDegree, Finset.sup_le_iff]
  intro m hm
  rw [mem_support_iff, coeff_pderiv] at hm
  have h := le_totalDegree (mem_support_iff.2 (left_ne_zero_of_mul hm))
  rw [Finsupp.sum_fintype _ _ fun _ => rfl] at h ⊢
  refine le_trans (Finset.sum_le_sum fun j _ => ?_) h
  simp

/-- The numerator of the logarithmic gradient of `F ^ 2 * Q ^ (-k)`, `Q = 1 + |x|²`. -/
noncomputable def gradNum (F : MvPolynomial ι ℝ) (k : ℕ) (i : ι) : MvPolynomial ι ℝ :=
  2 * quadPoly ι * pderiv i F - C (2 * k : ℝ) * X i * F

/-- The critical points of `F ^ 2 * Q ^ (-k) * exp (a · x)` with `F ≠ 0` are the zeros of this
system. -/
noncomputable def critSystem (F : MvPolynomial ι ℝ) (k : ℕ) (a : ι → ℝ) (i : ι) :
    MvPolynomial ι ℝ := gradNum F k i + C (a i) * (F * quadPoly ι)

omit [DecidableEq ι] in
lemma totalDegree_critSystem (F : MvPolynomial ι ℝ) (k : ℕ) (a : ι → ℝ) (i : ι) :
    (critSystem F k a i).totalDegree ≤ F.totalDegree + 2 := by
  have hQ := totalDegree_quadPoly (ι := ι)
  have h2 : (2 : MvPolynomial ι ℝ).totalDegree = 0 := by
    exact totalDegree_C (2 : ℝ)
  have hd : (pderiv i F).totalDegree ≤ F.totalDegree := totalDegree_pderiv_le i F
  refine (totalDegree_add _ _).trans (max_le ((totalDegree_sub _ _).trans (max_le ?_ ?_)) ?_)
  · refine (totalDegree_mul _ _).trans ?_
    have := totalDegree_mul (2 : MvPolynomial ι ℝ) (quadPoly ι)
    omega
  · refine (totalDegree_mul _ _).trans ?_
    have := totalDegree_mul (C (2 * k : ℝ)) (X i : MvPolynomial ι ℝ)
    rw [totalDegree_C, totalDegree_X] at this
    omega
  · refine (totalDegree_mul _ _).trans ?_
    have := totalDegree_mul F (quadPoly ι)
    rw [totalDegree_C]; omega

/-- For almost every `a` all zeros of `critSystem F k a` with `F ≠ 0` are nondegenerate. -/
lemma ae_critSystem_nondegenerate (F : MvPolynomial ι ℝ) (k : ℕ) :
    ∀ᵐ a : ι → ℝ, ∀ x, eval x F ≠ 0 → (∀ i, eval x (critSystem F k a i) = 0) →
      (Matrix.of fun i j => eval x (pderiv j (critSystem F k a i))).det ≠ 0 := by
  let P : MvPolynomial ι ℝ := F * quadPoly ι
  let g : (ι → ℝ) → ι → ℝ := fun x i => -(eval x (gradNum F k i) / eval x P)
  let J : (ι → ℝ) → Matrix ι ι ℝ := fun x => Matrix.of fun i j =>
    -((eval x (pderiv j (gradNum F k i)) * eval x P -
      eval x (gradNum F k i) * eval x (pderiv j P)) /
      eval x P ^ 2)
  have hP : ∀ x, eval x F ≠ 0 → eval x P ≠ 0 := fun x hx => by
    simp only [P, map_mul]; exact mul_ne_zero hx (eval_quadPoly_pos x).ne'
  have hg : ∀ x, eval x F ≠ 0 →
      HasFDerivAt g (LinearMap.toContinuousLinearMap (J x).mulVecLin) x := by
    intro x hx
    rw [hasFDerivAt_pi']
    intro i
    have h := ((hasFDerivAt_eval (gradNum F k i) x).mul
      ((hasDerivAt_inv (hP x hx)).comp_hasFDerivAt x (hasFDerivAt_eval P x))).neg
    refine (h.congr_fderiv ?_).congr_of_eventuallyEq (Eventually.of_forall fun y => by
      simp [g, div_eq_mul_inv])
    ext v
    simp only [J, ContinuousLinearMap.coe_comp, Function.comp_apply, ContinuousLinearMap.proj_apply,
      LinearMap.coe_toContinuousLinearMap', Matrix.mulVecLin_apply, Matrix.mulVec, dotProduct,
      Matrix.of_apply, neg_apply, add_apply,
      smul_apply, sum_apply, smul_eq_mul, Finset.mul_sum]
    rw [← Finset.sum_add_distrib, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    have := hP x hx
    field_simp
    ring
  have hnull := MeasureTheory.addHaar_image_eq_zero_of_det_fderivWithin_eq_zero MeasureTheory.volume
    (s := {x | eval x F ≠ 0 ∧ (J x).det = 0}) (f := g)
    (f' := fun x => LinearMap.toContinuousLinearMap (J x).mulVecLin)
    (fun x hx => (hg x hx.1).hasFDerivWithinAt) (fun x hx => by
      have : (LinearMap.toContinuousLinearMap (J x).mulVecLin).det = (J x).det := by
        rw [ContinuousLinearMap.det, LinearMap.coe_toContinuousLinearMap, ← Matrix.toLin'_apply',
          LinearMap.det_toLin']
      rw [this]; exact hx.2)
  filter_upwards [MeasureTheory.measure_eq_zero_iff_ae_notMem.1 hnull] with a ha x hx h0 hdet
  refine ha ⟨x, ⟨hx, ?_⟩, ?_⟩
  · have h1 : (Matrix.of fun i j => eval x (pderiv j (critSystem F k a i))) =
        (-eval x P) • J x := by
      ext i j
      have hi := h0 i
      simp only [critSystem, map_add, map_mul (eval x), eval_C] at hi
      have hi' : eval x (gradNum F k i) = -(a i * eval x P) := by simp only [P, map_mul]; linarith
      have := hP x hx
      have hp : pderiv j (critSystem F k a i) =
          pderiv j (gradNum F k i) + C (a i) * pderiv j P := by
        rw [critSystem, map_add, pderiv_C_mul]
      simp only [Matrix.of_apply, Matrix.smul_apply, smul_eq_mul, J, hp, hi', map_add, map_mul,
        eval_C]
      field_simp
      ring
    rw [h1, Matrix.det_smul] at hdet
    exact (mul_eq_zero.1 hdet).resolve_left (pow_ne_zero _ (neg_ne_zero.2 (hP x hx)))
  · funext i
    have hi := h0 i
    simp only [critSystem, map_add, map_mul (eval x), eval_C] at hi
    have := hP x hx
    have hi' : eval x (gradNum F k i) = -(a i * eval x P) := by simp only [P, map_mul]; linarith
    simp only [g, hi']
    field_simp

omit [DecidableEq ι] in
/-- A polynomial grows at most like a power. -/
lemma exists_eval_bound (F : MvPolynomial ι ℝ) :
    ∃ C : ℝ, 0 < C ∧ ∀ x : ι → ℝ, |eval x F| ≤ C * max 1 ‖x‖ ^ F.totalDegree := by
  refine ⟨∑ α ∈ F.support, |F.coeff α| + 1, by positivity, fun x => ?_⟩
  rw [eval_eq']
  have hM : (1 : ℝ) ≤ max 1 ‖x‖ := le_max_left _ _
  calc _ ≤ ∑ α ∈ F.support, |F.coeff α * ∏ i, x i ^ α i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ α ∈ F.support, |F.coeff α| * max 1 ‖x‖ ^ F.totalDegree := by
      refine Finset.sum_le_sum fun α hα => ?_
      rw [abs_mul]
      refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
      rw [Finset.abs_prod]
      calc _ ≤ ∏ i, max 1 ‖x‖ ^ α i := by
            gcongr with i
            rw [abs_pow]
            exact pow_le_pow_left₀ (abs_nonneg _) ((norm_le_pi_norm x i).trans (le_max_right _ _)) _
        _ = max 1 ‖x‖ ^ (∑ i, α i) := Finset.prod_pow_eq_pow_sum _ _ _
        _ ≤ _ := pow_le_pow_right₀ hM (by
            have := le_totalDegree hα
            rwa [Finsupp.sum_fintype _ _ fun _ => rfl] at this)
    _ ≤ _ := by
      rw [← Finset.sum_mul]
      exact mul_le_mul_of_nonneg_right (by linarith) (by positivity)

omit [DecidableEq ι] in
/-- For small `a` the region of sign pattern of `x₀` contains a critical point. -/
lemma exists_critical {κ : Type*} [Fintype κ] (f : κ → MvPolynomial ι ℝ) (F : MvPolynomial ι ℝ)
    (hF : ∀ x, eval x F = ∏ j, eval x (f j)) (x₀ : ι → ℝ) (hx₀ : ∀ j, eval x₀ (f j) ≠ 0) :
    ∃ δ > 0, ∀ a : ι → ℝ, ‖a‖ < δ → ∃ y, eval y F ≠ 0 ∧
      (∀ j, 0 < eval y (f j) * eval x₀ (f j)) ∧
      ∀ i, eval y (critSystem F (F.totalDegree + 1) a i) = 0 := by
  classical
  set k := F.totalDegree + 1 with hk
  let H : (ι → ℝ) → ℝ := fun x => eval x F ^ 2 / eval x (quadPoly ι) ^ k
  have hQ := eval_quadPoly_pos (ι := ι)
  have hHc : Continuous H := ((MvPolynomial.continuous_eval F).pow 2).div
    ((MvPolynomial.continuous_eval _).pow k) fun x => (pow_pos (hQ x) k).ne'
  have hF0 : eval x₀ F ≠ 0 := by rw [hF]; exact Finset.prod_ne_zero_iff.2 fun j _ => hx₀ j
  have hH0 : 0 < H x₀ := div_pos (by positivity) (pow_pos (hQ _) _)
  let K : Set (ι → ℝ) := {x | H x₀ / 4 ≤ H x ∧ ∀ j, 0 ≤ eval x (f j) * eval x₀ (f j)}
  have hKc : IsClosed K := by
    have : K = {x | H x₀ / 4 ≤ H x} ∩ ⋂ j, {x | 0 ≤ eval x (f j) * eval x₀ (f j)} := by
      ext x; simp [K]
    rw [this]
    exact (isClosed_le continuous_const hHc).inter <| isClosed_iInter fun j =>
      isClosed_le continuous_const ((MvPolynomial.continuous_eval _).mul continuous_const)
  obtain ⟨R, hR0, hR⟩ : ∃ R > 0, ∀ x ∈ K, ‖x‖ ≤ R := by
    obtain ⟨C, hC, hb⟩ := exists_eval_bound F
    refine ⟨max 1 (4 * C ^ 2 / H x₀), by positivity, fun x hx => ?_⟩
    rcases le_total ‖x‖ 1 with h | h
    · exact h.trans (le_max_left _ _)
    refine le_trans ?_ (le_max_right _ _)
    have h1 : eval x F ^ 2 ≤ C ^ 2 * (‖x‖ ^ 2) ^ F.totalDegree := by
      have := hb x
      rw [max_eq_right h] at this
      rw [← sq_abs, ← pow_mul, mul_comm 2, pow_mul, ← mul_pow]
      exact pow_le_pow_left₀ (abs_nonneg _) this 2
    have h2 : ‖x‖ ^ 2 ≤ eval x (quadPoly ι) := by
      rw [eval_quadPoly]
      have : ‖x‖ ≤ √(1 + ∑ i, x i ^ 2) := by
        rw [pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)]
        intro i
        rw [Real.norm_eq_abs]
        refine Real.abs_le_sqrt ?_
        have := Finset.single_le_sum (f := fun i => x i ^ 2) (fun i _ => sq_nonneg _)
          (Finset.mem_univ i)
        linarith
      calc _ ≤ √(1 + ∑ i, x i ^ 2) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) this 2
        _ = _ := Real.sq_sqrt (by positivity)
    have h3 : H x ≤ C ^ 2 / ‖x‖ ^ 2 := by
      have hpos : 0 < ‖x‖ ^ 2 := by positivity
      calc H x ≤ C ^ 2 * (‖x‖ ^ 2) ^ F.totalDegree / (‖x‖ ^ 2) ^ k :=
            div_le_div₀ (by positivity) h1 (by positivity) (pow_le_pow_left₀ hpos.le h2 k)
        _ = C ^ 2 / ‖x‖ ^ 2 := by rw [hk, pow_succ]; field_simp; ring
    have h4 := hx.1.trans h3
    rw [le_div_iff₀ (by positivity)] at h4
    rw [le_div_iff₀ hH0]
    nlinarith [mul_le_mul_of_nonneg_left h hH0.le, mul_nonneg hH0.le (norm_nonneg x)]
  have hKcomp : IsCompact K :=
    Metric.isCompact_of_isClosed_isBounded hKc
      ((Metric.isBounded_closedBall (x := (0 : ι → ℝ)) (r := R)).subset fun x hx => by
        simpa using hR x hx)
  have hx₀K : x₀ ∈ K := ⟨by linarith, fun j => mul_self_nonneg _⟩
  refine ⟨1 / (2 * R * (Fintype.card ι + 1)), by positivity, fun a ha => ?_⟩
  let ℓ : (ι → ℝ) → ℝ := fun x => ∑ i, a i * x i
  have hℓ : ∀ x ∈ K, |ℓ x| ≤ 1 / 2 := fun x hx => by
    calc |ℓ x| ≤ ∑ i, |a i * x i| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i : ι, ‖a‖ * R := Finset.sum_le_sum fun i _ => by
          rw [abs_mul]
          exact mul_le_mul (norm_le_pi_norm a i) ((norm_le_pi_norm x i).trans (hR x hx))
            (abs_nonneg _) (norm_nonneg _)
      _ = Fintype.card ι * (‖a‖ * R) := by simp
      _ ≤ (Fintype.card ι + 1) * (1 / (2 * R * (Fintype.card ι + 1)) * R) := by
          gcongr; linarith
      _ = 1 / 2 := by field_simp
  let ψ : (ι → ℝ) → ℝ := fun x => H x * Real.exp (ℓ x)
  have hℓc : Continuous ℓ := by fun_prop
  obtain ⟨y, hyK, hy⟩ := hKcomp.exists_isMaxOn ⟨x₀, hx₀K⟩
    (hHc.mul (Real.continuous_exp.comp hℓc)).continuousOn
  have hyH : H x₀ / 4 < H y := by
    have h1 : H x₀ * Real.exp (ℓ x₀) ≤ H y * Real.exp (ℓ y) := hy hx₀K
    have h2 : H x₀ ≤ H y * Real.exp (ℓ y - ℓ x₀) := by
      rw [Real.exp_sub, ← mul_div_assoc, le_div_iff₀ (Real.exp_pos _)]; exact h1
    have h3 : Real.exp (ℓ y - ℓ x₀) ≤ Real.exp 1 := Real.exp_le_exp.2 (by
      have := abs_le.1 (hℓ y hyK); have := abs_le.1 (hℓ x₀ hx₀K); linarith)
    have h4 := Real.exp_one_lt_d9
    have h5 : 0 < H y := by have := hyK.1; linarith
    nlinarith
  have hFy : eval y F ≠ 0 := fun h => by
    have : H y = 0 := by simp [H, h]
    linarith
  have hfy : ∀ j, 0 < eval y (f j) * eval x₀ (f j) := fun j =>
    lt_of_le_of_ne (hyK.2 j) (mul_ne_zero
      (Finset.prod_ne_zero_iff.1 (hF y ▸ hFy) j (Finset.mem_univ j)) (hx₀ j)).symm
  refine ⟨y, hFy, hfy, fun i => ?_⟩
  have hnhds : ∀ᶠ x in 𝓝 y, x ∈ K := by
    have h1 : ∀ᶠ x in 𝓝 y, H x₀ / 4 < H x := hHc.continuousAt.eventually (lt_mem_nhds hyH)
    have h2 : ∀ j, ∀ᶠ x in 𝓝 y, 0 < eval x (f j) * eval x₀ (f j) := fun j =>
      ((MvPolynomial.continuous_eval (f j)).mul continuous_const).continuousAt.eventually
        (lt_mem_nhds (hfy j))
    filter_upwards [h1, eventually_all.2 h2] with x a1 a2 using ⟨a1.le, fun j => (a2 j).le⟩
  let v : ι → ℝ := Pi.single i 1
  have hline : Continuous fun t : ℝ => y + t • v := by fun_prop
  have hmax : IsLocalMax (fun t : ℝ => ψ (y + t • v)) 0 := by
    have : Tendsto (fun t : ℝ => y + t • v) (𝓝 0) (𝓝 y) := by simpa using hline.tendsto 0
    filter_upwards [this.eventually hnhds] with t ht
    simpa using hy ht
  have hsum : ∀ g : ι → ℝ, ∑ j, g j * v j = g i := fun g => by simp [v, Pi.single_apply]
  have d1 := hasDerivAt_eval_line F y v
  have d2 := hasDerivAt_eval_line (quadPoly ι) y v
  rw [hsum fun j => eval y (pderiv j F)] at d1
  rw [hsum fun j => eval y (pderiv j (quadPoly ι)), pderiv_quadPoly] at d2
  have d3 : HasDerivAt (fun t : ℝ => ℓ (y + t • v)) (a i) 0 := by
    have : (fun t : ℝ => ℓ (y + t • v)) = fun t => ℓ y + t * a i := by
      funext t
      simp only [ℓ, Pi.add_apply, Pi.smul_apply, smul_eq_mul, mul_add, Finset.sum_add_distrib]
      rw [← hsum a, Finset.mul_sum]
      congr 1
      exact Finset.sum_congr rfl fun _ _ => by ring
    rw [this]
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (a i)).const_add (ℓ y)
  have hq0 : eval (y + (0 : ℝ) • v) (quadPoly ι) ^ k ≠ 0 := (pow_pos (hQ _) k).ne'
  have d4 := ((d1.pow 2).div (d2.pow k) hq0).mul d3.exp
  have h0 := hmax.hasDerivAt_eq_zero d4
  simp only [zero_smul, add_zero, Pi.pow_apply, Pi.div_apply] at h0
  have hQy := (hQ y).ne'
  simp only [critSystem, gradNum, map_add, map_sub, map_mul, eval_C, eval_X, map_ofNat] at h0 ⊢
  have hkk : k - 1 = F.totalDegree := by omega
  rw [hkk, hk] at h0
  rw [hk]
  set A := eval y F
  set B := eval y (quadPoly ι)
  set E := Real.exp (ℓ y) with hE
  have hE0 : E ≠ 0 := (Real.exp_pos _).ne'
  field_simp at h0
  push_cast at h0 ⊢
  refine mul_left_cancel₀ (mul_ne_zero (mul_ne_zero hE0 hFy) (pow_ne_zero F.totalDegree hQy)) ?_
  linear_combination h0

omit [DecidableEq ι] in
/-- **Warren's bound for sign patterns**, with a constant from Bézout's bound. Polynomials
`f j`, `j ∈ κ`, of degree at most `d` in `n` variables have at most `(|κ| d + 2) ^ n` patterns of
strict signs. -/
theorem card_strict_sign_patterns_le {κ : Type*} [Fintype κ] (f : κ → MvPolynomial ι ℝ) {d : ℕ}
    (hd : ∀ j, (f j).totalDegree ≤ d) (Z : Finset (ι → ℝ))
    (h0 : ∀ x ∈ Z, ∀ j, eval x (f j) ≠ 0)
    (hZ : ∀ x ∈ Z, ∀ y ∈ Z, (∀ j, 0 < eval x (f j) ↔ 0 < eval y (f j)) → x = y) :
    Z.card ≤ (Fintype.card κ * d + 2) ^ Fintype.card ι := by
  classical
  let F : MvPolynomial ι ℝ := ∏ j, f j
  have hF : ∀ x, eval x F = ∏ j, eval x (f j) := fun x => eval_prod _ _ _
  have hFd : F.totalDegree ≤ Fintype.card κ * d := by
    refine (totalDegree_finsetProd _ _).trans ((Finset.sum_le_sum fun j _ => hd j).trans ?_)
    simp
  have hex : ∀ x : Z, ∃ δ > 0, ∀ a : ι → ℝ, ‖a‖ < δ → ∃ y, eval y F ≠ 0 ∧
      (∀ j, 0 < eval y (f j) * eval x.1 (f j)) ∧
      ∀ i, eval y (critSystem F (F.totalDegree + 1) a i) = 0 := fun x =>
    exists_critical f F hF x.1 (h0 x.1 x.2)
  choose δ hδ hcrit using hex
  obtain ⟨δ₀, hδ₀, hle⟩ : ∃ δ₀ > 0, ∀ x, δ₀ ≤ δ x := by
    rcases isEmpty_or_nonempty Z with h | h
    · exact ⟨1, one_pos, fun x => h.elim x⟩
    · obtain ⟨x, hx⟩ := Finite.exists_min δ
      exact ⟨δ x, hδ x, hx⟩
  obtain ⟨a, ha, hnd⟩ : ∃ a : ι → ℝ, ‖a‖ < δ₀ ∧ ∀ x, eval x F ≠ 0 →
      (∀ i, eval x (critSystem F (F.totalDegree + 1) a i) = 0) →
      (Matrix.of fun i j => eval x (pderiv j (critSystem F (F.totalDegree + 1) a i))).det ≠ 0 := by
    have hball : MeasureTheory.volume (Metric.ball (0 : ι → ℝ) δ₀) ≠ 0 :=
      (Metric.measure_ball_pos _ _ hδ₀).ne'
    by_contra! hcon
    refine hball (MeasureTheory.measure_mono_null (fun a ha => ?_)
      (ae_critSystem_nondegenerate F (F.totalDegree + 1)))
    intro h
    obtain ⟨x, h1, h2, h3⟩ := hcon a (by simpa using ha)
    exact h x h1 h2 h3
  choose y hy1 hy2 hy3 using fun x => hcrit x a (ha.trans_le (hle x))
  have hinj : Function.Injective y := fun x x' h => by
    refine Subtype.ext (hZ x.1 x.2 x'.1 x'.2 fun j => ?_)
    have h1 := hy2 x j
    have h2 := hy2 x' j
    rw [h] at h1
    rcases pos_and_pos_or_neg_and_neg_of_mul_pos h1 with h3 | h3 <;>
      rcases pos_and_pos_or_neg_and_neg_of_mul_pos h2 with h4 | h4
    · exact iff_of_true h3.2 h4.2
    · exact absurd h3.1 h4.1.not_gt
    · exact absurd h4.1 h3.1.not_gt
    · exact iff_of_false h3.2.not_gt h4.2.not_gt
  have hB := card_nondegenerate_zeros_le (critSystem F (F.totalDegree + 1) a)
    (Nat.succ_pos (F.totalDegree + 1)) (totalDegree_critSystem F _ a) (Finset.univ.image y)
    (fun z hz => by
      obtain ⟨x, -, rfl⟩ := Finset.mem_image.1 hz
      exact hy3 x) (fun z hz => by
      obtain ⟨x, -, rfl⟩ := Finset.mem_image.1 hz
      exact hnd _ (hy1 x) (hy3 x))
  rw [Finset.card_image_of_injective _ hinj, Finset.card_univ, Fintype.card_coe] at hB
  exact hB.trans (Nat.pow_le_pow_left (by omega) _)

omit [DecidableEq ι] in
/-- The number of patterns of the conditions `0 < f j` is at most `(|κ| d + 2) ^ n`. -/
theorem card_sign_patterns_le {κ : Type*} [Fintype κ] (f : κ → MvPolynomial ι ℝ) {d : ℕ}
    (hd : ∀ j, (f j).totalDegree ≤ d) (Z : Finset (ι → ℝ))
    (hZ : ∀ x ∈ Z, ∀ y ∈ Z, (∀ j, 0 < eval x (f j) ↔ 0 < eval y (f j)) → x = y) :
    Z.card ≤ (Fintype.card κ * d + 2) ^ Fintype.card ι := by
  obtain ⟨ε, hε, hεlt⟩ : ∃ ε > 0, ∀ a : Z × κ, 0 < eval a.1.1 (f a.2) → ε < eval a.1.1 (f a.2) := by
    have : ∀ᶠ ε : ℝ in 𝓝[>] 0, ∀ a : Z × κ, 0 < eval a.1.1 (f a.2) → ε < eval a.1.1 (f a.2) := by
      refine eventually_all.2 fun a => ?_
      by_cases h : 0 < eval a.1.1 (f a.2)
      · have : ∀ᶠ ε : ℝ in 𝓝[>] 0, ε < eval a.1.1 (f a.2) := nhdsWithin_le_nhds (gt_mem_nhds h)
        exact this.mono fun _ h _ => h
      · exact Eventually.of_forall fun _ h' => absurd h' h
    obtain ⟨ε, h1, h2⟩ := (this.and self_mem_nhdsWithin).exists
    exact ⟨ε, h2, h1⟩
  have hiff : ∀ x ∈ Z, ∀ j, 0 < eval x (f j - C ε) ↔ 0 < eval x (f j) := fun x hx j => by
    simp only [map_sub, eval_C, sub_pos]
    exact ⟨fun h => hε.trans h, hεlt (⟨x, hx⟩, j)⟩
  refine card_strict_sign_patterns_le (fun j => f j - C ε)
    (fun j => (totalDegree_sub _ _).trans (max_le (hd j) (by simp))) Z (fun x hx j h => ?_)
    fun x hx y hy h => hZ x hx y hy fun j => by
      have := h j
      rwa [hiff x hx, hiff y hy] at this
  have h1 : eval x (f j) = ε := by simpa [sub_eq_zero] using h
  exact (hεlt (⟨x, hx⟩, j) (by simpa [h1] using hε)).ne h1.symm

end Warren
end RigorousNN.FNN
