/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TensorRNNAnalytic

/-!
# Tensor-RNNs with normalized memories that are not 2D MPS-RNNs

Wu, Rossi, Vicentini, and Carleo (2023, `arXiv:2206.12363`, [Wu2023]) state that the 2D MPS-RNNs
with memories in `ℂ^χ` are a proper subset of the tensor-RNNs with memories in `ℂ^χ`. We prove this
for normalized memories and every `χ ≥ 2` (`TensorRNN.exists_tensorRNN_ne_twoDim_l2Scale`), on all
lattices with at least `16` rows of length `L ≥ L₀(χ)`. Already the probabilities `|ψ(v)|²` differ.
The source gives no proof. For `χ = 1` see `exists_tensorRNN_ne_twoDim`.

Both networks have memories of the same total dimension, and we count parameters. At the steps of
the bulk we let `4 χ (χ² + χ + 1)` real coefficients of the tensor-RNN vary. At a generic network,
the conditional probabilities have an injective derivative in all these directions
(`TensorRNN.exists_generic`, `TensorRNN.injective_fderiv_probs`): a variation does not change the
inputs of the first step where it is not zero, and the conditional probabilities of this step
determine the variation there. A 2D MPS-RNN has `8 χ² + 5 χ` real parameters at each step for the
probabilities: two complex matrices and a complex vector for each spin, and `χ` weights `η`. The
phases do not change the probabilities. This number is at most `3/4` of the number above, and the
bulk has at least `105/128` of the steps. The image of a differentiable map with fewer variables does not contain a neighborhood of the
generic network (`TensorRNN.finrank_le_of_all_twoDim`).
-/

open scoped BigOperators Matrix Topology ComplexConjugate

namespace RigorousNN.Autoregressive.TensorRNN

/-! ### Counting parameters -/

section Gram
variable {V K : Type*} [AddCommGroup V] [Module ℝ V] [Module.Finite ℝ V] [Fintype K]

/-- The Gram determinant of the values of linear functions on a basis. -/
noncomputable def gram (ℓ : K → V →ₗ[ℝ] ℝ) : ℝ :=
  ((Matrix.of fun k e => ℓ k (Module.finBasis ℝ V e))ᵀ *
    Matrix.of fun k e => ℓ k (Module.finBasis ℝ V e)).det

lemma gram_ne_zero_iff (ℓ : K → V →ₗ[ℝ] ℝ) : gram ℓ ≠ 0 ↔ ∀ u, (∀ k, ℓ k u = 0) → u = 0 := by
  set b := Module.finBasis ℝ V
  set M : Matrix K _ ℝ := Matrix.of fun k e => ℓ k (b e) with hM
  have hMc : ∀ c, M *ᵥ c = fun k => ℓ k (∑ e, c e • b e) := fun c => by
    funext k
    simp [hM, Matrix.mulVec, dotProduct, mul_comm]
  change (Mᵀ * M).det ≠ 0 ↔ _
  constructor
  · intro h u hu
    have h1 : M *ᵥ (b.repr u) = 0 := by
      rw [hMc, b.sum_repr]
      exact funext hu
    have h2 := Matrix.eq_zero_of_mulVec_eq_zero h (v := b.repr u) (by
      rw [← Matrix.mulVec_mulVec, h1, Matrix.mulVec_zero])
    rw [← b.sum_repr u, h2]
    simp
  · intro h h0
    obtain ⟨c, hc, hc'⟩ := Matrix.exists_mulVec_eq_zero_iff.2 h0
    have h1 : M *ᵥ c ⬝ᵥ M *ᵥ c = 0 := by
      rw [Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec, ← Matrix.dotProduct_mulVec, hc',
        dotProduct_zero]
    have h2 := h _ (congrFun ((hMc c).symm.trans (dotProduct_self_eq_zero.1 h1)))
    exact hc ((b.repr_sum_self c).symm.trans (by rw [h2, map_zero]; rfl))

lemma analyticAt_gram {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {ℓ : E → K → V →ₗ[ℝ] ℝ} {x : E} (h : ∀ k u, AnalyticAt ℝ (fun y => ℓ y k u) x) :
    AnalyticAt ℝ (fun y => gram (ℓ y)) x := by
  simp only [gram, Matrix.det_apply', Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply]
  exact Finset.analyticAt_fun_sum _ fun σ _ => analyticAt_const.mul
    (Finset.analyticAt_fun_prod _ fun i _ => Finset.analyticAt_fun_sum _ fun k _ =>
      (h k _).mul (h k _))

end Gram

section Site
variable {ι : Type*} [Fintype ι]

lemma siteWeight_add (c d : SiteCoeff ι) (x y : ι → ℂ) (σ : Fin 2) (r : ℝ) :
    siteWeight (c + r • d) x y σ =
      siteWeight c x y σ + 2 * siteDeriv c d x y σ * r + siteWeight d x y σ * r ^ 2 := by
  have h : ∀ s, evalCoeff (c + r • d) x y σ s = evalCoeff c x y σ s + r * evalCoeff d x y σ s := by
    intro s
    simp only [evalCoeff, Finset.mul_sum, ← Finset.sum_add_distrib, Pi.add_apply, Pi.smul_apply,
      Complex.real_smul]
    exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
  simp only [siteWeight, siteDeriv, h, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun s _ => ?_
  simp only [Complex.sq_norm, Complex.normSq_apply, Complex.add_re, Complex.add_im, Complex.mul_re,
    Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, Complex.conj_re, Complex.conj_im]
  ring

lemma hasDerivAt_siteProb (c d : SiteCoeff ι) (x y : ι → ℂ)
    (h : siteWeight c x y 0 + siteWeight c x y 1 ≠ 0) :
    HasDerivAt (fun r : ℝ => siteWeight (c + r • d) x y 1 /
        (siteWeight (c + r • d) x y 0 + siteWeight (c + r • d) x y 1))
      (2 * siteWronskian c x y d / (siteWeight c x y 0 + siteWeight c x y 1) ^ 2) 0 := by
  have h1 : ∀ σ, HasDerivAt (fun r : ℝ => siteWeight (c + r • d) x y σ)
      (2 * siteDeriv c d x y σ) 0 := fun σ => by
    simp only [siteWeight_add]
    have := (((hasDerivAt_id (0 : ℝ)).const_mul (2 * siteDeriv c d x y σ)).const_add
      (siteWeight c x y σ)).add (((hasDerivAt_id (0 : ℝ)).pow 2).const_mul (siteWeight d x y σ))
    simp only [mul_one, id_eq, Nat.cast_ofNat, Nat.add_one_sub_one, pow_one, mul_zero,
      add_zero] at this
    exact this
  have h0 : ∀ σ, siteWeight (c + (0 : ℝ) • d) x y σ = siteWeight c x y σ := fun σ => by simp
  have := (h1 1).div ((h1 0).add (h1 1)) (by simpa [h0] using h)
  simp only [Pi.add_apply, h0] at this
  convert this using 1
  rw [siteWronskian]
  ring

end Site

section Count
variable {L n : ℕ} {ι : Type*} [Fintype ι]

/-- The network with the coefficients `a` and all weights `1`. -/
noncomputable abbrev unitNet (L : ℕ) (a : Fin n → SiteCoeff ι) : TensorRNN L ι :=
  ofCoeff L (a, fun _ _ => 1)

lemma weight_unitNet (a : Fin n → SiteCoeff ι) (v : ℕ → Fin 2) {t : ℕ} (ht : t < n) (σ : Fin 2) :
    (unitNet L a).weight l2Scale v t σ = siteWeight (a ⟨t, ht⟩) ((unitNet L a).left l2Scale v t)
      ((unitNet L a).up l2Scale v t) σ := by
  rw [weight, siteWeight]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [raw_ofCoeff _ _ _ ht]
  simp [ofCoeff]

lemma inputs_congr (net : TensorRNN L ι) (N : (Fin 2 → ι → ℂ) → ℝ) {v v' : ℕ → Fin 2} {t : ℕ}
    (h : ∀ j < t, v j = v' j) :
    net.left N v t = net.left N v' t ∧ net.up N v t = net.up N v' t := by
  have hm : ∀ j < t, net.memory N v j = net.memory N v' j := fun j hj => by
    rw [memory_eq, memory_eq, raw_congr net N j fun i hi => h i (hi.trans hj), h j hj]
  constructor
  · rw [left, left]
    split_ifs with h1 h2
    · rfl
    · rfl
    · exact hm _ (Nat.sub_lt (Nat.pos_of_ne_zero fun h0 => h1 (by simp [h0])) one_pos)
  · rw [up, up]
    split_ifs with h1
    · exact hm _ (by omega)
    · rfl

lemma norm_memory_le_one (net : TensorRNN L ι) (v : ℕ → Fin 2) (t : ℕ) (s : ι) :
    ‖net.memory l2Scale v t s‖ ≤ 1 := by
  rw [memory_eq, norm_div, Complex.norm_real,
    Real.norm_of_nonneg (r := l2Scale _) (Real.sqrt_nonneg _)]
  refine div_le_one_of_le₀ (Real.le_sqrt_of_sq_le ?_) (Real.sqrt_nonneg _)
  exact (Finset.single_le_sum (f := fun s => ‖net.raw l2Scale v t (v t) s‖ ^ 2)
      (fun _ _ => by positivity) (Finset.mem_univ s)).trans
    (Finset.single_le_sum (f := fun σ => ∑ s, ‖net.raw l2Scale v t σ s‖ ^ 2)
      (fun _ _ => by positivity) (Finset.mem_univ _))

lemma norm_inputs_le_one (net : TensorRNN L ι) (v : ℕ → Fin 2) (t : ℕ) (a : Option ι) :
    ‖affineVec (net.left l2Scale v t) a‖ ≤ 1 ∧ ‖affineVec (net.up l2Scale v t) a‖ ≤ 1 := by
  cases a with
  | none => simp [affineVec]
  | some s =>
    constructor
    · simp only [affineVec, Option.elim_some, left]
      split_ifs
      · simp
      · simp
      · exact norm_memory_le_one _ _ _ _
    · simp only [affineVec, Option.elim_some, up]
      split_ifs
      · exact norm_memory_le_one _ _ _ _
      · simp

variable [DecidableEq ι]

/-- Networks for which the entry `s₀` of the update for the spin `1` is not `0`, because its
constant part is larger than the sum of the other coefficients. This set is convex. -/
def region (n : ℕ) (s₀ : ι) : Set (Fin n → SiteCoeff ι) :=
  {a | ∀ t, ∑ p ∈ Finset.univ.erase ((none, none) : Option ι × Option ι), ‖a t 1 s₀ p.1 p.2‖ <
    (a t 1 s₀ none none).re}

lemma isOpen_region (s₀ : ι) : IsOpen (region n s₀) := by
  simp only [region, Set.ofPred_forall]
  refine isOpen_iInter_of_finite fun t => isOpen_lt ?_ ?_
  · fun_prop
  · fun_prop

lemma convex_region (s₀ : ι) : Convex ℝ (region n s₀) := by
  intro a ha b hb α β hα hβ hαβ t
  have h1 : ∑ p ∈ Finset.univ.erase ((none, none) : Option ι × Option ι),
      ‖(α • a + β • b) t 1 s₀ p.1 p.2‖ ≤
      α * ∑ p ∈ Finset.univ.erase ((none, none) : Option ι × Option ι), ‖a t 1 s₀ p.1 p.2‖ +
      β * ∑ p ∈ Finset.univ.erase ((none, none) : Option ι × Option ι), ‖b t 1 s₀ p.1 p.2‖ := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun p _ => (norm_add_le _ _).trans_eq ?_
    simp [abs_of_nonneg hα, abs_of_nonneg hβ]
  have h2 : ((α • a + β • b) t 1 s₀ none none).re =
      α * (a t 1 s₀ none none).re + β * (b t 1 s₀ none none).re := by simp
  refine h1.trans_lt ?_
  rw [h2]
  rcases hα.eq_or_lt with rfl | hα
  · have : β = 1 := by linarith
    subst this
    simpa using hb t
  · exact add_lt_add_of_lt_of_le (mul_lt_mul_of_pos_left (ha t) hα)
      (mul_le_mul_of_nonneg_left (hb t).le hβ)

lemma raw_ne_zero_of_mem_region {s₀ : ι} {a : Fin n → SiteCoeff ι} (ha : a ∈ region n s₀)
    (v : ℕ → Fin 2) {t : ℕ} (ht : t < n) : (unitNet L a).raw l2Scale v t 1 s₀ ≠ 0 := by
  intro h0
  rw [raw_ofCoeff _ _ _ ht] at h0
  set x := (unitNet L a).left l2Scale v t with hx
  set y := (unitNet L a).up l2Scale v t with hy
  have h1 := norm_inputs_le_one (unitNet L a) v t
  have h2 : a ⟨t, ht⟩ 1 s₀ none none =
      -∑ p ∈ Finset.univ.erase ((none, none) : Option ι × Option ι),
      a ⟨t, ht⟩ 1 s₀ p.1 p.2 * affineVec x p.1 * affineVec y p.2 := by
    rw [eq_neg_iff_add_eq_zero, ← h0, evalCoeff, ← Fintype.sum_prod_type',
      ← Finset.add_sum_erase _ _ (Finset.mem_univ ((none, none) : Option ι × Option ι))]
    simp [affineVec]
  have h3 := ha ⟨t, ht⟩
  refine absurd h3 (not_lt.2 ((Complex.re_le_norm _).trans ?_))
  rw [h2, norm_neg]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun p _ => ?_)
  rw [norm_mul, norm_mul]
  exact (mul_le_of_le_one_right (by positivity) (h1 p.2).2).trans
    (mul_le_of_le_one_right (norm_nonneg _) (h1 p.1).1)

omit [DecidableEq ι] in
lemma siteWeight_pos {c : SiteCoeff ι} {x y : ι → ℂ} {σ : Fin 2} {s : ι}
    (h : evalCoeff c x y σ s ≠ 0) : 0 < siteWeight c x y σ :=
  Finset.sum_pos' (fun _ _ => by positivity)
    ⟨s, Finset.mem_univ _, pow_pos (norm_pos_iff.2 h) 2⟩

/-- The derivative of the conditional probability at step `t` for the spins `v`, as a function of
the variation of the coefficients at this step. -/
noncomputable def siteForm (L : ℕ) (a : Fin n → SiteCoeff ι) (t : Fin n) (v : Fin n → Fin 2) :
    Variation ι →ₗ[ℝ] ℝ :=
  siteWronskianₗ (a t) ((unitNet L a).left l2Scale (extend v) t)
    ((unitNet L a).up l2Scale (extend v) t) ∘ₗ Variation.coeff

lemma analyticAt_inputs {s₀ : ι} {a : Fin n → SiteCoeff ι} (ha : a ∈ region n s₀) (v : ℕ → Fin 2)
    (t : Fin n) : (∀ s, AnalyticAt ℝ (fun a' => (unitNet L a').left l2Scale v t s) a) ∧
      ∀ s, AnalyticAt ℝ (fun a' => (unitNet L a').up l2Scale v t s) a := by
  have h := analyticAt_left_up (L := L) (a := (a, fun _ _ => 1)) v
    (fun t ht h => raw_ne_zero_of_mem_region ha v ht (by rw [h]; rfl)) t t.2.le
  have h1 : AnalyticAt ℝ (fun a' : Fin n → SiteCoeff ι =>
      ((a', fun _ _ => 1) : (Fin n → SiteCoeff ι) × (Fin n → ι → ℝ))) a :=
    analyticAt_id.prod analyticAt_const
  exact ⟨fun s => (h.1 s).comp (f := fun a' => (a', fun _ _ => 1)) h1,
    fun s => (h.2 s).comp (f := fun a' => (a', fun _ _ => 1)) h1⟩

omit [DecidableEq ι] in
lemma analyticAt_coeff' (t : Fin n) (σ : Fin 2) (s : ι) (i j : Option ι) (a : Fin n → SiteCoeff ι) :
    AnalyticAt ℝ (fun a' : Fin n → SiteCoeff ι => a' t σ s i j) a :=
  analyticAt_pi_iff.1 (analyticAt_pi_iff.1 (analyticAt_pi_iff.1 (analyticAt_pi_iff.1
    (analyticAt_pi_iff.1 (analyticAt_id (𝕜 := ℝ) (z := a)) t) σ) s) i) j

lemma analyticAt_siteWeight {s₀ : ι} {a : Fin n → SiteCoeff ι} (ha : a ∈ region n s₀)
    (v : ℕ → Fin 2) (t : Fin n) (σ : Fin 2) :
    AnalyticAt ℝ (fun a' => siteWeight (a' t) ((unitNet L a').left l2Scale v t)
      ((unitNet L a').up l2Scale v t) σ) a :=
  Finset.analyticAt_fun_sum _ fun s _ => analyticAt_norm_sq
    (analyticAt_evalCoeff (fun σ s i j => analyticAt_coeff' t σ s i j a)
      (analyticAt_inputs ha v t).1 (analyticAt_inputs ha v t).2 σ s)

lemma analyticAt_siteForm {s₀ : ι} {a : Fin n → SiteCoeff ι} (ha : a ∈ region n s₀) (t : Fin n)
    (v : Fin n → Fin 2) (u : Variation ι) : AnalyticAt ℝ (fun a' => siteForm L a' t v u) a := by
  have h := fun σ s => analyticAt_evalCoeff (fun σ s i j => analyticAt_coeff' t σ s i j a)
      (analyticAt_inputs (L := L) ha (extend v) t).1
      (analyticAt_inputs (L := L) ha (extend v) t).2 σ s
  have h' := fun σ s => analyticAt_evalCoeff
      (c := fun _ => Variation.coeff u) (fun σ s i j => analyticAt_const)
      (analyticAt_inputs (L := L) ha (extend v) t).1
      (analyticAt_inputs (L := L) ha (extend v) t).2 σ s
  have h1 : ∀ σ, AnalyticAt ℝ (fun a' => siteDeriv (a' t) (Variation.coeff u)
      ((unitNet L a').left l2Scale (extend v) t) ((unitNet L a').up l2Scale (extend v) t) σ) a :=
    fun σ => Finset.analyticAt_fun_sum _ fun s _ => (Complex.reCLM.analyticAt _).comp
      (((Complex.conjCLE.toContinuousLinearMap.analyticAt _).comp (h σ s)).mul (h' σ s))
  exact ((analyticAt_siteWeight ha _ t 0).mul (h1 1)).sub
    ((analyticAt_siteWeight ha _ t 1).mul (h1 0))

/-- Steps in the second or a later row, with at least `k` steps before and after them in the row. -/
abbrev Bulk (L k n : ℕ) : Type := {t : Fin n // L ≤ t ∧ k ≤ (t : ℕ) % L ∧ (t : ℕ) % L + k < L}

omit [DecidableEq ι] in
lemma siteForm_apply (a : Fin n → SiteCoeff ι) (t : Fin n) (v : Fin n → Fin 2)
    (u : Variation ι) : siteForm L a t v u = siteWronskian (a t)
      ((unitNet L a).left l2Scale (extend v) t) ((unitNet L a).up l2Scale (extend v) t)
        (Variation.coeff u) := rfl

/-- **Generic networks.** There are `k` and, for every lattice, a network such that all conditional
probabilities are positive, and the derivatives of the conditional probabilities at a step of the
bulk determine the variation of the coefficients of this step. -/
theorem exists_generic (s₀ : ι) : ∃ k, 0 < k ∧ ∀ L n, ∃ a ∈ region n s₀,
    (∀ (v : Fin n → Fin 2) (t : Fin n), siteWeight (a t) ((unitNet L a).left l2Scale (extend v) t)
      ((unitNet L a).up l2Scale (extend v) t) 0 ≠ 0) ∧
    ∀ t : Bulk L k n, ∀ u, (∀ v, siteForm L a t.1 v u = 0) → u = 0 := by
  classical
  obtain ⟨w, k, hk, hw, hinj⟩ := exists_inputs s₀
  refine ⟨k, hk, fun L n => ?_⟩
  -- the network with constant updates
  let a₀ : Fin n → SiteCoeff ι := fun _ _ _ i j => if i = none ∧ j = none then 1 else 0
  have ha₀ : a₀ ∈ region n s₀ := fun t => by
    rw [Finset.sum_eq_zero]
    · simp [a₀]
    · rintro ⟨i, j⟩ hij
      have : ¬ (i = none ∧ j = none) := fun h => by simp [h.1, h.2] at hij
      simp [a₀, this]
  let g : (Fin n → Fin 2) × Fin n ⊕ Bulk L k n → (Fin n → SiteCoeff ι) → ℝ := fun i a =>
    i.elim (fun p => siteWeight (a p.2) ((unitNet L a).left l2Scale (extend p.1) p.2)
      ((unitNet L a).up l2Scale (extend p.1) p.2) 0) fun t => gram (siteForm L a t.1)
  obtain ⟨a, ha, h⟩ := exists_forall_ne_zero (convex_region (n := n) s₀).isPreconnected (g := g)
    (by
      rintro (p | t) a ha
      · exact analyticAt_siteWeight ha _ _ 0
      · exact analyticAt_gram fun v u => analyticAt_siteForm ha t.1 v u) (by
      rintro (p | ⟨t, h1, h2, h3⟩)
      · refine ⟨a₀, ha₀, (siteWeight_pos (s := s₀) ?_).ne'⟩
        simp [evalCoeff, a₀, Fintype.sum_option, affineVec]
      · refine ⟨probe n L k (t / L) (t % L) w s₀, ?_, (gram_ne_zero_iff _).2 fun u hu => ?_⟩
        · intro t'
          have hpass : ∀ (w' : ι → ℂ) (z : ℂ), 0 < (w' s₀).re →
              ∑ p ∈ Finset.univ.erase ((none, none) : Option ι × Option ι),
                ‖passCoeff w' z 1 s₀ p.1 p.2‖ < (passCoeff w' z 1 s₀ none none).re := by
            intro w' z hw'
            rw [Finset.sum_eq_zero]
            · simpa [passCoeff] using hw'
            · rintro ⟨i, j⟩ hij
              have : ¬ (i = none ∧ j = none) := fun h => by simp [h.1, h.2] at hij
              simp [passCoeff, this]
          rw [probe]
          split_ifs
          · rw [Finset.sum_eq_single (none, some s₀)]
            · simp [baseCoeff]
            · rintro ⟨i, j⟩ hij hij'
              cases i <;> cases j <;> simp_all [baseCoeff]
            · simp
          · exact hpass _ _ (hw _).2
          · exact hpass _ _ (hw _).2
          · exact hpass _ _ (by simp)
        · refine hinj u fun m m' hm hmk hm' hmk' => ?_
          have hL : 0 < L := by omega
          have ht := Nat.div_add_mod t L
          obtain ⟨v, hv1, hv2⟩ := probe_inputs (n := n) s₀ (fun m => (hw m).1) (fun _ _ => 1) hk
            (Nat.div_pos h1 hL) h2 h3 (by rw [ht]; exact t.2) hm hmk hm' hmk'
          rw [ht] at hv1 hv2
          have h4 := inputs_congr (unitNet L (probe n L k (t / L) (t % L) w s₀)) l2Scale
            (v := extend fun i : Fin n => v i) (v' := v) (t := t) fun j hj => by
              simp [extend, hj.trans t.2]
          have h5 := hu fun i => v i
          rw [siteForm_apply, h4.1, h4.2, hv1, hv2] at h5
          have h6 : probe n L k (t / L) (t % L) w s₀ t = baseCoeff s₀ := by
            rw [probe, ite_eq_left ht.symm]
          rwa [h6] at h5) Finset.univ (region n s₀) subset_rfl (isOpen_region s₀) ⟨a₀, ha₀⟩
  exact ⟨a, ha, fun v t => h (.inl (v, t)) (Finset.mem_univ _), fun t =>
    (gram_ne_zero_iff _).1 (h (.inr t) (Finset.mem_univ _))⟩

end Count

/-! ### Tensor-RNNs that are not 2D MPS-RNNs -/

section Main
variable {L n k : ℕ} {ι : Type*} [Fintype ι]

/-- The variations of the coefficients at the steps of the bulk. -/
def bulkCoeff (L k n : ℕ) : (Bulk L k n → Variation ι) →ₗ[ℝ] Fin n → SiteCoeff ι where
  toFun u t := if h : L ≤ t ∧ k ≤ (t : ℕ) % L ∧ (t : ℕ) % L + k < L then
    Variation.coeff (u ⟨t, h⟩) else 0
  map_add' u v := by
    funext t
    by_cases h : L ≤ t ∧ k ≤ (t : ℕ) % L ∧ (t : ℕ) % L + k < L
    · simp only [dite_eq_left h, Pi.add_apply, map_add]
    · simp only [dite_eq_right h, Pi.add_apply, add_zero]
  map_smul' r u := by
    funext t
    by_cases h : L ≤ t ∧ k ≤ (t : ℕ) % L ∧ (t : ℕ) % L + k < L
    · simp only [dite_eq_left h, Pi.smul_apply, map_smul, RingHom.id_apply]
    · simp only [dite_eq_right h, Pi.smul_apply, smul_zero]

/-- **The derivative of the conditional probabilities is injective** at a generic network, as a
function of the variations at the steps of the bulk. -/
theorem injective_fderiv_probs {a : Fin n → SiteCoeff ι}
    (hpos : ∀ (v : Fin n → Fin 2) (t : Fin n), siteWeight (a t)
      ((unitNet L a).left l2Scale (extend v) t) ((unitNet L a).up l2Scale (extend v) t) 0 ≠ 0)
    (hinj : ∀ t : Bulk L k n, ∀ u, (∀ v, siteForm L a t.1 v u = 0) → u = 0)
    {f' : (Bulk L k n → Variation ι) →L[ℝ] ((Fin n → Fin 2) × Fin n → ℝ)}
    (hf : HasFDerivAt (fun u => probs L (a + bulkCoeff L k n u, fun _ _ => 1)) f' 0) :
    Function.Injective f' := by
  rw [injective_iff_map_eq_zero]
  intro u hu
  have key : ∀ t (ht : t < n), bulkCoeff L k n u ⟨t, ht⟩ = 0 := by
    intro t
    induction t using Nat.strong_induction_on with
    | _ t ih =>
    intro ht
    by_cases hb : L ≤ t ∧ k ≤ t % L ∧ t % L + k < L
    · have h1 : u ⟨⟨t, ht⟩, hb⟩ = 0 := hinj ⟨⟨t, ht⟩, hb⟩ _ fun v => by
        set x := (unitNet L a).left l2Scale (extend v) t with hx
        set y := (unitNet L a).up l2Scale (extend v) t with hy
        set d := bulkCoeff L k n u ⟨t, ht⟩ with hd
        have hd' : d = Variation.coeff (u ⟨⟨t, ht⟩, hb⟩) := by simp [hd, bulkCoeff, hb]
        -- the inputs at step `t` do not change
        have h2 : ∀ r : ℝ, probs L (a + bulkCoeff L k n (r • u), fun _ _ => 1) (v, ⟨t, ht⟩) =
            siteWeight (a ⟨t, ht⟩ + r • d) x y 1 / (siteWeight (a ⟨t, ht⟩ + r • d) x y 0 +
              siteWeight (a ⟨t, ht⟩ + r • d) x y 1) := fun r => by
          have h3 := raw_congr_update (net := unitNet L (a + bulkCoeff L k n (r • u)))
            (net' := unitNet L a) l2Scale (extend v) t fun j hj => by
              funext σ x y
              rw [update_ofCoeff _ (hj.trans ht), update_ofCoeff _ (hj.trans ht), map_smul]
              simp [ih j hj (hj.trans ht)]
          simp only [probs, condProb, Fin.sum_univ_two]
          rw [weight_unitNet _ _ ht, weight_unitNet _ _ ht, h3.1, h3.2, map_smul]
          rfl
        have h4 : HasDerivAt (fun r : ℝ => probs L (a + bulkCoeff L k n (r • u), fun _ _ => 1)
            (v, ⟨t, ht⟩)) 0 0 := by
          have h5 : HasDerivAt (fun r : ℝ => r • u) u 0 := by
            simpa using (hasDerivAt_id (0 : ℝ)).smul_const u
          have h6 := HasFDerivAt.comp_hasDerivAt (0 : ℝ) (f := fun r : ℝ => r • u)
            (by rwa [zero_smul]) h5
          rw [hu] at h6
          exact (hasDerivAt_pi.1 h6) (v, ⟨t, ht⟩)
        have hp : siteWeight (a ⟨t, ht⟩) x y 0 + siteWeight (a ⟨t, ht⟩) x y 1 ≠ 0 :=
          (add_pos_of_pos_of_nonneg (lt_of_le_of_ne (Finset.sum_nonneg fun _ _ => by positivity)
            (hpos v ⟨t, ht⟩).symm) (Finset.sum_nonneg fun _ _ => by positivity)).ne'
        simp only [h2] at h4
        have h7 := (hasDerivAt_siteProb (a ⟨t, ht⟩) d x y hp).unique h4
        rw [siteForm_apply, ← hd']
        simpa [hp] using h7
      simp [bulkCoeff, hb, h1]
    · simp [bulkCoeff, hb]
  funext ⟨⟨t, ht⟩, hb⟩
  have h1 : Variation.coeff (u ⟨⟨t, ht⟩, hb⟩) = 0 := by simpa [bulkCoeff, hb] using key t ht
  funext σ s j
  have h2 := fun i i' => congrFun (congrFun (congrFun (congrFun h1 σ) s) i) i'
  fin_cases σ
  · rcases j with j | ⟨i, j⟩
    · exact h2 none j
    · exact h2 (some i) (some j)
  · rcases j with j | ⟨i, j⟩
    · exact h2 j none
    · exact h2 (some j) (some i)

/-- The parameters of a 2D MPS-RNN on `n` sites that determine the probabilities. -/
abbrev MPSParam (n : ℕ) (ι : Type*) := (Fin n → Fin 2 → ι → Option (ι ⊕ ι) → ℂ) × (Fin n → ι → ℝ)

/-- The coefficients of a 2D MPS-RNN. -/
def mpsCoeff : MPSParam n ι →ₗ[ℝ] (Fin n → SiteCoeff ι) × (Fin n → ι → ℝ) where
  toFun e := (fun t σ s i j => match i, j with
    | none, none => e.1 t σ s none
    | some i, none => e.1 t σ s (some (.inl i))
    | none, some j => e.1 t σ s (some (.inr j))
    | some _, some _ => 0, e.2)
  map_add' e e' := by
    refine Prod.ext ?_ rfl
    funext t σ s i j
    cases i <;> cases j <;> simp
  map_smul' r e := by
    refine Prod.ext ?_ rfl
    funext t σ s i j
    cases i <;> cases j <;> simp

/-- The parameters of a 2D MPS-RNN with the same conditional probabilities. -/
lemma exists_mpsParam (net : TensorRNN L ι) (hT : net.T = 0) : ∃ e : MPSParam n ι, ∀ v, ∀ t < n,
    (ofCoeff L (mpsCoeff e)).weight l2Scale v t = net.weight l2Scale v t := by
  let e : MPSParam n ι := (fun t σ s i => i.elim (net.bias t σ s)
    fun i => i.elim (net.Mx t σ s) (net.My t σ s), fun t => net.η t)
  have hup : ∀ t < n, (ofCoeff L (mpsCoeff e)).update t = net.update t := fun t ht => by
    funext σ x y s
    simp [update, ofCoeff, ht, mpsCoeff, e, hT, Matrix.mulVec, dotProduct]
  refine ⟨e, fun v t ht => ?_⟩
  obtain ⟨h1, h2⟩ := raw_congr_update l2Scale v t fun j hj => hup j (hj.trans ht)
  funext σ
  rw [weight, weight]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [raw, raw, h1, h2, hup t ht]
  simp [ofCoeff, ht, mpsCoeff, e]

variable [DecidableEq ι]

/-- **Counting parameters of tensor-RNNs and 2D MPS-RNNs.** If every tensor-RNN on `n` sites
with the weights `1` has the same probabilities as a 2D MPS-RNN with memories of the same dimension,
then the number of free parameters at the steps of the bulk is at most the number of parameters of
the 2D MPS-RNN. -/
theorem finrank_le_of_all_twoDim {s₀ : ι} {a : Fin n → SiteCoeff ι} (ha : a ∈ region n s₀)
    (hpos : ∀ (v : Fin n → Fin 2) (t : Fin n), siteWeight (a t)
      ((unitNet L a).left l2Scale (extend v) t) ((unitNet L a).up l2Scale (extend v) t) 0 ≠ 0)
    (hinj : ∀ t : Bulk L k n, ∀ u, (∀ v, siteForm L a t.1 v u = 0) → u = 0)
    (hall : ∀ a : Fin n → SiteCoeff ι, ∃ net' : TensorRNN L ι, net'.T = 0 ∧
      (∀ t s, 0 ≤ net'.η t s) ∧ ∀ v : Fin n → Fin 2, ‖net'.amplitude l2Scale n (extend v)‖ =
        ‖(unitNet L a).amplitude l2Scale n (extend v)‖) :
    Module.finrank ℝ (Bulk L k n → Variation ι) ≤ Module.finrank ℝ (MPSParam n ι) := by
  classical
  have hsum : ∀ a ∈ region n s₀, ∀ v, ∀ t < n,
      0 < (unitNet L a).weight l2Scale v t 1 ∧ ∑ σ, (unitNet L a).weight l2Scale v t σ ≠ 0 := by
    intro a ha v t ht
    have h1 : 0 < (unitNet L a).weight l2Scale v t 1 := by
      rw [weight_unitNet _ _ ht]
      refine siteWeight_pos (s := s₀) ?_
      rw [← raw_ofCoeff (a, fun _ _ => 1) _ _ ht]
      exact raw_ne_zero_of_mem_region ha v ht
    have h0 : 0 ≤ (unitNet L a).weight l2Scale v t 0 := by
      rw [weight_unitNet _ _ ht]
      exact Finset.sum_nonneg fun _ _ => by positivity
    exact ⟨h1, by rw [Fin.sum_univ_two]; positivity⟩
  let B : (Bulk L k n → Variation ι) →L[ℝ] Fin n → SiteCoeff ι :=
    LinearMap.toContinuousLinearMap (bulkCoeff L k n)
  have hlin : AnalyticAt ℝ (fun u : Bulk L k n → Variation ι => a + bulkCoeff L k n u) 0 :=
    analyticAt_const.add (ContinuousLinearMap.analyticAt (𝕜 := ℝ) B 0)
  have hlin' : AnalyticAt ℝ (fun u : Bulk L k n → Variation ι =>
      ((a + bulkCoeff L k n u, fun _ _ => 1) : (Fin n → SiteCoeff ι) × (Fin n → ι → ℝ))) 0 :=
    hlin.prod analyticAt_const
  have hf : AnalyticAt ℝ (fun u : Bulk L k n → Variation ι =>
      probs L (a + bulkCoeff L k n u, fun _ _ => 1)) 0 := by
    refine AnalyticAt.comp (g := probs L)
      (f := fun u => ((a + bulkCoeff L k n u, fun _ _ => 1) :
        (Fin n → SiteCoeff ι) × (Fin n → ι → ℝ))) ?_ hlin'
    rw [map_zero, add_zero]
    exact analyticAt_probs fun v t ht => (hsum a ha v t ht).2
  -- the networks near `a` have positive conditional probabilities
  let U : Set (Bulk L k n → Variation ι) := {u | a + bulkCoeff L k n u ∈ region n s₀ ∧
    ∀ p : (Fin n → Fin 2) × Fin n, siteWeight ((a + bulkCoeff L k n u) p.2)
      ((unitNet L (a + bulkCoeff L k n u)).left l2Scale (extend p.1) p.2)
      ((unitNet L (a + bulkCoeff L k n u)).up l2Scale (extend p.1) p.2) 0 ≠ 0}
  have hU : U ∈ 𝓝 0 := by
    have h0 : a + bulkCoeff L k n (0 : Bulk L k n → Variation ι) = a := by
      rw [map_zero, add_zero]
    refine Filter.Eventually.and (hlin.continuousAt.preimage_mem_nhds
      (by rw [h0]; exact (isOpen_region s₀).mem_nhds ha)) ?_
    refine Filter.eventually_all.2 fun p => ?_
    have h1 : ContinuousAt _ (a + bulkCoeff L k n (0 : Bulk L k n → Variation ι)) :=
      (analyticAt_siteWeight (L := L) (h0.symm ▸ ha) (extend p.1) p.2 0).continuousAt
    refine (h1.comp (f := fun u => a + bulkCoeff L k n u) hlin.continuousAt).eventually_ne ?_
    simp only [Function.comp_apply, h0]
    exact hpos p.1 p.2
  let G : Set (MPSParam n ι) := {e | ∀ v, ∀ t < n,
    ∑ σ, (ofCoeff L (mpsCoeff e)).weight l2Scale v t σ ≠ 0}
  refine finrank_le_of_forall_exists (g := fun e => probs L (mpsCoeff e)) (G := G)
    hf.hasStrictFDerivAt
    (injective_fderiv_probs hpos hinj hf.differentiableAt.hasFDerivAt) (fun e he => ?_) hU ?_
  · let B' : MPSParam n ι →L[ℝ] Fin n → SiteCoeff ι :=
      LinearMap.toContinuousLinearMap (LinearMap.fst ℝ _ _ ∘ₗ mpsCoeff)
    exact ((analyticAt_probs he).differentiableAt.comp (f := fun e => (B' e, e.2)) e
      (B'.differentiableAt.prodMk differentiableAt_snd)).differentiableWithinAt
  · rintro u ⟨hu, hu0⟩
    set b := a + bulkCoeff L k n u
    obtain ⟨net', hT, hη', hamp⟩ := hall b
    obtain ⟨e, he⟩ := exists_mpsParam (n := n) net' hT
    have hη : ∀ t s, 0 ≤ (unitNet L b).η t s := fun t s => by
      simp only [unitNet, ofCoeff]
      split_ifs <;> exact zero_le_one
    have hc : ∀ v, ∀ t < n, ∀ σ, 0 < (unitNet L b).condProb l2Scale v t σ := by
      intro v t ht σ
      have h1 := hsum b hu v t ht
      refine div_pos ?_ (lt_of_le_of_ne (Finset.sum_nonneg fun _ _ => weight_nonneg hη _ _ _)
        h1.2.symm)
      fin_cases σ
      · have h2 := inputs_congr (unitNet L b) l2Scale (v := extend fun i : Fin n => v i) (v' := v)
          (t := t) fun j hj => by simp [extend, hj.trans ht]
        have h3 := hu0 (fun i => v i, ⟨t, ht⟩)
        simp only [h2.1, h2.2] at h3
        refine lt_of_le_of_ne (weight_nonneg hη _ _ _) (Ne.symm ?_)
        rw [Fin.zero_eta, weight_unitNet _ _ ht]
        exact h3
      · exact h1.1
    have hprob : ∀ v, ∀ t < n, ∀ σ,
        net'.condProb l2Scale v t σ = (unitNet L b).condProb l2Scale v t σ := by
      intro v t ht σ
      refine condProb_eq hη hη' (fun v t ht => (hsum b hu v t ht).2) (fun v => ?_) ht
        (Finset.prod_pos fun j hj => hc v j ((Finset.mem_range.1 hj).trans ht) _).ne' σ
      have h1 : ∀ net : TensorRNN L ι, net.amplitude l2Scale n v =
          net.amplitude l2Scale n (extend fun i : Fin n => v i) := fun net => by
        refine Finset.prod_congr rfl fun t ht => ?_
        have h2 := raw_congr net l2Scale t (v := v) (v' := extend fun i : Fin n => v i)
          fun j hj => by
          simp [extend, hj.trans (Finset.mem_range.1 ht)]
        have h3 : extend (fun i : Fin n => v i) t = v t := by simp [extend, Finset.mem_range.1 ht]
        simp only [weight, phase, memory_eq, h2, h3]
      rw [h1, h1, hamp]
    have hcond : ∀ v, ∀ t < n, ∀ σ, (ofCoeff L (mpsCoeff e)).condProb l2Scale v t σ =
        (unitNet L b).condProb l2Scale v t σ := fun v t ht σ => by
      rw [← hprob v t ht, condProb, condProb, he v t ht]
    refine ⟨e, fun v t ht h0 => ?_, funext fun p => hcond _ _ p.2.2 1⟩
    have := hc v t ht 1
    rw [← hcond v t ht, condProb, h0, div_zero] at this
    exact this.false

/-- **Tensor-RNNs are more general than 2D MPS-RNNs, with normalized memories, for every `χ ≥ 2`.**
There is an `L₀`, which depends on `χ`, such that on every lattice with at least `16` rows of length
`L ≥ L₀` there is a tensor-RNN with memories in `ℂ^χ` whose probabilities `|ψ(v)|²` are not those of
a 2D MPS-RNN with memories in `ℂ^χ`. In particular its wave function is not that of a 2D MPS-RNN.
The proof gives no explicit value of `L₀`. The source states the inclusion without a proof. -/
theorem exists_tensorRNN_ne_twoDim_l2Scale {χ : ℕ} (hχ : 2 ≤ χ) :
    ∃ L₀, ∀ L R, L₀ ≤ L → 16 ≤ R → ∃ net : TensorRNN L (Fin χ), (∀ t s, 0 < net.η t s) ∧
      ∀ net' : TensorRNN L (Fin χ), net'.T = 0 → (∀ t s, 0 ≤ net'.η t s) →
        ∃ v : Fin (L * R) → Fin 2, ‖net'.amplitude l2Scale (L * R) (extend v)‖ ≠
          ‖net.amplitude l2Scale (L * R) (extend v)‖ := by
  obtain ⟨k, hk, h⟩ := exists_generic (⟨0, by omega⟩ : Fin χ)
  refine ⟨16 * k, fun L R hL hR => ?_⟩
  by_contra! hall
  obtain ⟨a, ha, hpos, hinj⟩ := h L (L * R)
  have h1 := finrank_le_of_all_twoDim ha hpos hinj fun a => hall (unitNet L a) fun t s => by
    simp only [unitNet, ofCoeff]
    split_ifs <;> exact zero_lt_one
  have hcard : (R - 1) * (L - 2 * k) ≤ Fintype.card (Bulk L k (L * R)) := by
    have hmod : ∀ (i : Fin (R - 1)) (j : Fin (L - 2 * k)),
        (L * (i + 1) + (k + j)) % L = k + j := fun i j => by
      rw [Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
    have hdiv : ∀ (i : Fin (R - 1)) (j : Fin (L - 2 * k)),
        (L * (i + 1) + (k + j)) / L = i + 1 := fun i j => by
      rw [Nat.mul_add_div (by omega), Nat.div_eq_of_lt (by omega), add_zero]
    let φ : Fin (R - 1) × Fin (L - 2 * k) → Bulk L k (L * R) := fun p =>
      ⟨⟨L * (p.1 + 1) + (k + p.2), by
        have h2 : L * (p.1 + 1 + 1) ≤ L * R := Nat.mul_le_mul_left _ (by omega)
        rw [mul_add L (p.1 + 1)] at h2
        omega⟩, by
        simp only [hmod]
        have : L * 1 ≤ L * (p.1 + 1) := Nat.mul_le_mul_left _ (by omega)
        omega⟩
    have hφ : Function.Injective φ := fun p p' hpp => by
      have h2 : L * (p.1 + 1) + (k + p.2) = L * (p'.1 + 1) + (k + p'.2) :=
        congrArg (fun t => (t.1 : ℕ)) hpp
      have h3 := congrArg (· % L) h2
      have h4 := congrArg (· / L) h2
      simp only [hmod, hdiv] at h3 h4
      exact Prod.ext (Fin.ext (by omega)) (Fin.ext (by omega))
    simpa using Fintype.card_le_of_injective φ hφ
  have h2 : Module.finrank ℝ (Bulk L k (L * R) → Variation (Fin χ)) =
      Fintype.card (Bulk L k (L * R)) * (2 * (χ * ((χ + 1 + χ * χ) * 2))) := by
    simp [Module.finrank_pi_fintype, Complex.finrank_real_complex]
  have h3 : Module.finrank ℝ (MPSParam (L * R) (Fin χ)) =
      L * R * (2 * (χ * ((χ + χ + 1) * 2)) + χ) := by
    simp [Module.finrank_pi_fintype, Complex.finrank_real_complex]
    ring
  rw [h2, h3] at h1
  have h4 := (Nat.mul_le_mul_right (2 * (χ * ((χ + 1 + χ * χ) * 2))) hcard).trans h1
  -- the bulk has at least `105 / 128` of the steps
  have h5 : 105 * (L * R) ≤ 128 * ((R - 1) * (L - 2 * k)) := by
    have := Nat.mul_le_mul (show 15 * R ≤ 16 * (R - 1) by omega)
      (show 7 * L ≤ 8 * (L - 2 * k) by omega)
    linarith
  have h6 : (L * R * χ) * (420 * (χ + 1 + χ * χ)) ≤ (L * R * χ) * (128 * (8 * χ + 5)) := by
    calc _ = 105 * (L * R) * (2 * (χ * ((χ + 1 + χ * χ) * 2))) := by ring
      _ ≤ 128 * ((R - 1) * (L - 2 * k)) * (2 * (χ * ((χ + 1 + χ * χ) * 2))) :=
        Nat.mul_le_mul_right _ h5
      _ = 128 * ((R - 1) * (L - 2 * k) * (2 * (χ * ((χ + 1 + χ * χ) * 2)))) := by ring
      _ ≤ 128 * (L * R * (2 * (χ * ((χ + χ + 1) * 2)) + χ)) := Nat.mul_le_mul_left _ h4
      _ = _ := by ring
  have h7 := Nat.le_of_mul_le_mul_left h6
    (Nat.mul_pos (Nat.mul_pos (by omega) (by omega)) (by omega))
  nlinarith

end Main

end RigorousNN.Autoregressive.TensorRNN
