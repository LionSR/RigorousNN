/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Analytic.Uniqueness
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.FDeriv
import Mathlib.Analysis.SpecialFunctions.Complex.Analytic
import Mathlib.Topology.MetricSpace.HausdorffDimension
import RigorousNN.Autoregressive.TensorRNNSite
import RigorousNN.Autoregressive.TensorRNNStrictNormalized

/-!
# Parameters, analyticity and inputs of tensor-RNNs

The networks of Wu, Rossi, Vicentini, and Carleo (2023, `arXiv:2206.12363`, [Wu2023]) on `n` sites
are points of a real vector space (`TensorRNN.ofCoeff`). This file contains the tools for
`TensorRNNStrictTensor`.

* `TensorRNN.analyticAt_probs`: the conditional probabilities are analytic functions of the
  parameters, also with normalized memories, if they are defined for all spins.
* `TensorRNN.exists_forall_ne_zero`: finitely many analytic functions that are not identically zero
  on a convex set have a common point where none vanishes.
* `TensorRNN.finrank_le_of_forall_exists`: if a map has an injective derivative at a point, its
  values near this point are not all values of a differentiable map with fewer variables.
* `TensorRNN.probe_inputs`: a network that prepares given vectors `w m / √m` and `w m' / √m'` as the
  two inputs of a step. Which vectors it prepares depends on the previous spins.
-/

open scoped BigOperators Matrix Topology ComplexConjugate

namespace RigorousNN.Autoregressive.TensorRNN

/-! ### Networks as points of a vector space -/

section Param
variable {L n : ℕ} {ι : Type*} [Fintype ι]

/-- The network with the coefficients `a.1` and the weights `a.2` at the first `n` sites. -/
def ofCoeff (L : ℕ) (a : (Fin n → SiteCoeff ι) × (Fin n → ι → ℝ)) : TensorRNN L ι where
  T t σ s i j := if h : t < n then a.1 ⟨t, h⟩ σ s (some i) (some j) else 0
  Mx t σ s i := if h : t < n then a.1 ⟨t, h⟩ σ s (some i) none else 0
  My t σ s j := if h : t < n then a.1 ⟨t, h⟩ σ s none (some j) else 0
  bias t σ s := if h : t < n then a.1 ⟨t, h⟩ σ s none none else 0
  η t s := if h : t < n then a.2 ⟨t, h⟩ s else 1
  w := 0
  c := 0

lemma update_ofCoeff (a : (Fin n → SiteCoeff ι) × (Fin n → ι → ℝ)) {t : ℕ} (ht : t < n)
    (x y : ι → ℂ) (σ : Fin 2) :
    (ofCoeff L a).update t σ x y = evalCoeff (a.1 ⟨t, ht⟩) x y σ := by
  funext s
  simp only [update, ofCoeff, ht, dite_true, evalCoeff, Fintype.sum_option, affineVec,
    Option.elim_none, Option.elim_some, mul_one, Matrix.mulVec, dotProduct, Finset.sum_add_distrib]
  ring

/-- The updates up to step `t` determine the memories. -/
lemma raw_congr_update {net net' : TensorRNN L ι} (N : (Fin 2 → ι → ℂ) → ℝ) (v : ℕ → Fin 2) (t : ℕ)
    (h : ∀ j < t, net.update j = net'.update j) :
    net.left N v t = net'.left N v t ∧ net.up N v t = net'.up N v t := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  have hm : ∀ j < t, net.memory N v j = net'.memory N v j := fun j hj => by
    have hr : net.raw N v j = net'.raw N v j := by
      obtain ⟨h1, h2⟩ := ih j hj fun i hi => h i (hi.trans hj)
      funext σ
      rw [raw, raw, h1, h2, h j hj]
    rw [memory_eq, memory_eq, hr]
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

lemma raw_ofCoeff (a : (Fin n → SiteCoeff ι) × (Fin n → ι → ℝ)) (N : (Fin 2 → ι → ℂ) → ℝ)
    (v : ℕ → Fin 2) {t : ℕ} (ht : t < n) (σ : Fin 2) (s : ι) :
    (ofCoeff L a).raw N v t σ s =
      evalCoeff (a.1 ⟨t, ht⟩) ((ofCoeff L a).left N v t) ((ofCoeff L a).up N v t) σ s := by
  rw [raw, update_ofCoeff a ht]

/-! ### Analyticity -/

lemma analyticAt_norm_sq {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {f : E → ℂ} {x : E}
    (h : AnalyticAt ℝ f x) : AnalyticAt ℝ (fun y => ‖f y‖ ^ 2) x := by
  have h1 : AnalyticAt ℝ (fun y => (f y).re) x := (Complex.reCLM.analyticAt _).comp h
  have h2 : AnalyticAt ℝ (fun y => (f y).im) x := (Complex.imCLM.analyticAt _).comp h
  simp only [Complex.sq_norm, Complex.normSq_apply]
  exact (h1.mul h1).add (h2.mul h2)

lemma analyticAt_sqrt {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {f : E → ℝ} {x : E}
    (h : AnalyticAt ℝ f x) (h0 : 0 < f x) : AnalyticAt ℝ (fun y => √(f y)) x := by
  refine AnalyticAt.congr (AnalyticAt.rexp' (((analyticAt_log h0).comp h).div_const (c := 2))) ?_
  filter_upwards [h.continuousAt.eventually_const_lt h0] with y hy
  rw [Real.exp_half, Function.comp_apply, Real.exp_log hy]

lemma analyticAt_coeff (t : Fin n) (σ : Fin 2) (s : ι) (i j : Option ι)
    (a : (Fin n → SiteCoeff ι) × (Fin n → ι → ℝ)) :
    AnalyticAt ℝ (fun a' : (Fin n → SiteCoeff ι) × (Fin n → ι → ℝ) => a'.1 t σ s i j) a :=
  analyticAt_pi_iff.1 (analyticAt_pi_iff.1 (analyticAt_pi_iff.1 (analyticAt_pi_iff.1
    (analyticAt_pi_iff.1 (analyticAt_fst (𝕜 := ℝ) (p := a)) t) σ) s) i) j

lemma analyticAt_scale (t : Fin n) (s : ι) (a : (Fin n → SiteCoeff ι) × (Fin n → ι → ℝ)) :
    AnalyticAt ℝ (fun a' : (Fin n → SiteCoeff ι) × (Fin n → ι → ℝ) => a'.2 t s) a :=
  analyticAt_pi_iff.1 (analyticAt_pi_iff.1 (analyticAt_snd (𝕜 := ℝ) (p := a)) t) s

lemma analyticAt_evalCoeff {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {e : E}
    {c : E → SiteCoeff ι} {x y : E → ι → ℂ} (hc : ∀ σ s a b, AnalyticAt ℝ (fun e => c e σ s a b) e)
    (hx : ∀ i, AnalyticAt ℝ (fun e => x e i) e) (hy : ∀ i, AnalyticAt ℝ (fun e => y e i) e)
    (σ : Fin 2) (s : ι) : AnalyticAt ℝ (fun e => evalCoeff (c e) (x e) (y e) σ s) e := by
  have h : ∀ {z : E → ι → ℂ}, (∀ i, AnalyticAt ℝ (fun e => z e i) e) → ∀ a,
      AnalyticAt ℝ (fun e => affineVec (z e) a) e := fun hz a => by
    cases a with
    | none => exact analyticAt_const
    | some i => exact hz i
  exact Finset.analyticAt_fun_sum _ fun a _ => Finset.analyticAt_fun_sum _ fun b _ =>
    ((hc σ s a b).mul (h hx a)).mul (h hy b)

/-- The memories are analytic functions of the parameters where no update vanishes. -/
theorem analyticAt_left_up {a : (Fin n → SiteCoeff ι) × (Fin n → ι → ℝ)} (v : ℕ → Fin 2)
    (h : ∀ t < n, (ofCoeff L a).raw l2Scale v t ≠ 0) (t : ℕ) (ht : t ≤ n) :
    (∀ s, AnalyticAt ℝ (fun a' => (ofCoeff L a').left l2Scale v t s) a) ∧
      ∀ s, AnalyticAt ℝ (fun a' => (ofCoeff L a').up l2Scale v t s) a := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  have hm : ∀ j < t, ∀ s, AnalyticAt ℝ (fun a' => (ofCoeff L a').memory l2Scale v j s) a := by
    intro j hj s
    have hjn : j < n := hj.trans_le ht
    have hr : ∀ σ s, AnalyticAt ℝ (fun a' => (ofCoeff L a').raw l2Scale v j σ s) a := by
      intro σ s
      simp only [raw_ofCoeff _ _ _ hjn]
      exact analyticAt_evalCoeff (fun σ s i k => analyticAt_coeff _ σ s i k a)
        (ih j hj hjn.le).1 (ih j hj hjn.le).2 σ s
    simp only [memory_eq]
    refine (hr _ s).div ((Complex.ofRealCLM.analyticAt _).comp (analyticAt_sqrt
      (Finset.analyticAt_fun_sum _ fun σ _ => Finset.analyticAt_fun_sum _ fun s _ =>
        analyticAt_norm_sq (hr σ s)) (Real.sqrt_pos.1 (l2Scale_pos (h j hjn))))) ?_
    exact Complex.ofReal_ne_zero.2 (l2Scale_pos (h j hjn)).ne'
  constructor <;> intro s
  · simp only [left]
    split_ifs with h1 h2
    · exact analyticAt_const
    · exact analyticAt_const
    · exact hm _ (Nat.sub_lt (Nat.pos_of_ne_zero fun h0 => h1 (by simp [h0])) one_pos) s
  · simp only [up]
    split_ifs with h1
    · exact hm _ (by omega) s
    · exact analyticAt_const

lemma analyticAt_raw {a : (Fin n → SiteCoeff ι) × (Fin n → ι → ℝ)} (v : ℕ → Fin 2)
    (h : ∀ t < n, (ofCoeff L a).raw l2Scale v t ≠ 0) {t : ℕ} (ht : t < n) (σ : Fin 2) (s : ι) :
    AnalyticAt ℝ (fun a' => (ofCoeff L a').raw l2Scale v t σ s) a := by
  obtain ⟨h1, h2⟩ := analyticAt_left_up v h t ht.le
  simp only [raw_ofCoeff _ _ _ ht]
  exact analyticAt_evalCoeff (fun σ s i k => analyticAt_coeff _ σ s i k a) h1 h2 σ s

lemma analyticAt_weight {a : (Fin n → SiteCoeff ι) × (Fin n → ι → ℝ)} (v : ℕ → Fin 2)
    (h : ∀ t < n, (ofCoeff L a).raw l2Scale v t ≠ 0) {t : ℕ} (ht : t < n) (σ : Fin 2) :
    AnalyticAt ℝ (fun a' => (ofCoeff L a').weight l2Scale v t σ) a := by
  refine Finset.analyticAt_fun_sum _ fun s _ => AnalyticAt.mul ?_
    (analyticAt_norm_sq (analyticAt_raw v h ht σ s))
  simp only [ofCoeff, ht, dite_true]
  exact analyticAt_scale _ s a

/-- The probabilities of the spin `1` for all configurations and all steps. -/
noncomputable def probs (L : ℕ) (a : (Fin n → SiteCoeff ι) × (Fin n → ι → ℝ)) :
    (Fin n → Fin 2) × Fin n → ℝ := fun p => (ofCoeff L a).condProb l2Scale (extend p.1) p.2 1

lemma analyticAt_probs {a : (Fin n → SiteCoeff ι) × (Fin n → ι → ℝ)}
    (h : ∀ v, ∀ t < n, ∑ σ, (ofCoeff L a).weight l2Scale v t σ ≠ 0) :
    AnalyticAt ℝ (probs L) a := by
  refine AnalyticAt.pi fun p => ?_
  have hr : ∀ t < n, (ofCoeff L a).raw l2Scale (extend p.1) t ≠ 0 := fun t ht =>
    sum_weight_ne_zero (h _ t ht)
  exact (analyticAt_weight _ hr p.2.2 1).div
    (Finset.analyticAt_fun_sum _ fun σ _ => analyticAt_weight _ hr p.2.2 σ) (h _ _ p.2.2)

end Param

/-! ### Generic points -/

lemma exists_forall_ne_zero {E I : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {C : Set E}
    (hC' : IsPreconnected C) {g : I → E → ℝ} (hg : ∀ i, AnalyticOnNhd ℝ (g i) C)
    (h : ∀ i, ∃ x ∈ C, g i x ≠ 0) (S : Finset I) :
    ∀ U ⊆ C, IsOpen U → U.Nonempty → ∃ x ∈ U, ∀ i ∈ S, g i x ≠ 0 := by
  classical
  induction S using Finset.induction_on with
  | empty => exact fun U _ _ ⟨x, hx⟩ => ⟨x, hx, by simp⟩
  | insert i S _ ih =>
    intro U hUC hU ⟨x, hx⟩
    obtain ⟨y, hy, hy0⟩ : ∃ y ∈ U, g i y ≠ 0 := by
      by_contra! h0
      obtain ⟨z, hz, hz0⟩ := h i
      exact hz0 ((hg i).eqOn_zero_of_preconnected_of_eventuallyEq_zero hC' (hUC hx)
        (Filter.eventually_of_mem (hU.mem_nhds hx) h0) hz)
    have hV : IsOpen (U ∩ {y | g i y ≠ 0}) :=
      ((hg i).continuousOn.mono hUC).isOpen_inter_preimage hU isOpen_ne
    obtain ⟨z, hz, h1⟩ := ih _ (Set.inter_subset_left.trans hUC) hV ⟨y, hy, hy0⟩
    exact ⟨z, hz.1, by simpa using ⟨hz.2, h1⟩⟩

/-- **Counting parameters.** If a map `f` is analytic with injective derivative at a point, then
its values near the point are not all values of a differentiable map with fewer parameters. -/
theorem finrank_le_of_forall_exists {V E O : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    [FiniteDimensional ℝ V] [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
    [NormedAddCommGroup O] [NormedSpace ℝ O] [FiniteDimensional ℝ O] {f : V → O} {f' : V →L[ℝ] O}
    {x : V} (hf : HasStrictFDerivAt f f' x) (hf' : Function.Injective f') {g : E → O} {G : Set E}
    (hg : DifferentiableOn ℝ g G) {U : Set V} (hU : U ∈ 𝓝 x) (h : ∀ y ∈ U, ∃ z ∈ G, g z = f y) :
    Module.finrank ℝ V ≤ Module.finrank ℝ E := by
  by_contra! hlt
  obtain ⟨P, hP⟩ := f'.toLinearMap.exists_leftInverse_of_injective
    (LinearMap.ker_eq_bot.2 hf')
  let P' : O →L[ℝ] V := LinearMap.toContinuousLinearMap P
  have h1 : HasStrictFDerivAt (P' ∘ f)
      ((ContinuousLinearEquiv.refl ℝ V : V ≃L[ℝ] V) : V →L[ℝ] V) x := by
    have := P'.hasStrictFDerivAt.comp x hf
    have he : ((ContinuousLinearEquiv.refl ℝ V : V ≃L[ℝ] V) : V →L[ℝ] V) = P'.comp f' := by
      ext y
      exact (LinearMap.congr_fun hP y).symm
    rwa [he]
  have h2 : (P' ∘ f) '' U ∈ 𝓝 (P' (f x)) := by
    rw [← Function.comp_apply (f := P') (g := f), ← h1.map_nhds_eq_of_equiv]
    exact Filter.image_mem_map hU
  have h3 : Dense ((P' ∘ g) '' G)ᶜ :=
    (P'.differentiable.comp_differentiableOn hg).dense_compl_image_of_dimH_lt_finrank
      (((dimH_mono (Set.subset_univ G)).trans_eq (Real.dimH_univ_eq_finrank E)).trans_lt
        (by exact_mod_cast hlt))
  obtain ⟨y, hy, hy'⟩ := h3.inter_nhds_nonempty h2
  obtain ⟨u, hu, rfl⟩ := hy'
  obtain ⟨z, hz, hzu⟩ := h u hu
  exact hy ⟨z, hz, congrArg P' hzu⟩

/-! ### Memories with prescribed values -/

section Window
variable {L : ℕ} {ι : Type*} [Fintype ι]

lemma left_eq_memory (net : TensorRNN L ι) (N : (Fin 2 → ι → ℂ) → ℝ) (v : ℕ → Fin 2) {t : ℕ}
    (h : t % L ≠ 0) : net.left N v t = net.memory N v (t - 1) := by rw [left, ite_eq_right h]

/-- The spin `0` keeps the previous memory at the steps `b, …, b + k - 1`, and the spin `1` writes
the unit vector `w (b + k - t)` at step `t`. If only the spin at step `b + k - m` is `1`, the last
memory is `w m / √m`. -/
lemma memory_window (net : TensorRNN L ι) (w : ℕ → ι → ℂ) (hw : ∀ m, ∑ s, ‖w m s‖ ^ 2 = 1)
    (v : ℕ → Fin 2) {b k m : ℕ} (hm : 0 < m) (hmk : m ≤ k)
    (h0 : ∀ i < k, ∀ x y, net.update (b + i) 0 x y = x)
    (h1 : ∀ i < k, ∀ x y, net.update (b + i) 1 x y = w (k - i))
    (hl0 : net.left l2Scale v b = 0) (hl : ∀ i, 0 < i → i < k → (b + i) % L ≠ 0)
    (hv : ∀ i < k, v (b + i) = if i = k - m then 1 else 0) :
    net.memory l2Scale v (b + k - 1) = ((√m)⁻¹ : ℂ) • w m := by
  have hstep : ∀ i < k, net.memory l2Scale v (b + i) =
      ((√(∑ s, ‖net.left l2Scale v (b + i) s‖ ^ 2 + 1))⁻¹ : ℂ) •
        (if i = k - m then w m else net.left l2Scale v (b + i)) := by
    intro i hi
    have hr0 : net.raw l2Scale v (b + i) 0 = net.left l2Scale v (b + i) := h0 i hi _ _
    have hr1 : net.raw l2Scale v (b + i) 1 = w (k - i) := h1 i hi _ _
    have hN : l2Scale (net.raw l2Scale v (b + i)) =
        √(∑ s, ‖net.left l2Scale v (b + i) s‖ ^ 2 + 1) := by
      rw [l2Scale, Fin.sum_univ_two, hr0, hr1, hw]
    rw [memory_eq, hN, hv i hi]
    funext s
    by_cases h : i = k - m
    · have : k - i = m := by omega
      simp [h, h ▸ hr1, div_eq_inv_mul, show k - (k - m) = m by omega]
    · simp [h, hr0, div_eq_inv_mul]
  have key : ∀ i < k, net.memory l2Scale v (b + i) =
      if i < k - m then 0 else ((√((i - (k - m) + 1 : ℕ) : ℝ))⁻¹ : ℂ) • w m := by
    intro i
    induction i with
    | zero =>
      intro hi
      rw [hstep 0 hi, add_zero, hl0]
      by_cases h : 0 = k - m
      · simp [← h]
      · simp [h, Nat.pos_of_ne_zero (Ne.symm h)]
    | succ i ih =>
      intro hi
      rw [hstep _ hi, left_eq_memory _ _ _ (hl _ (Nat.succ_pos i) hi),
        show b + (i + 1) - 1 = b + i from rfl, ih (by omega)]
      rcases lt_trichotomy (i + 1) (k - m) with h | h | h
      · simp [h, h.ne, (Nat.lt_succ_self i).trans h]
      · simp [h, show i < k - m by omega]
      · obtain ⟨j, rfl⟩ : ∃ j, i = k - m + j := ⟨i - (k - m), by omega⟩
        have e1 : k - m + j - (k - m) + 1 = j + 1 := by omega
        have e2 : k - m + j + 1 - (k - m) + 1 = j + 2 := by omega
        rw [ite_eq_right h.ne', ite_eq_right (by omega), ite_eq_right (by omega), e1, e2, smul_smul,
          ← Complex.ofReal_inv, ← Complex.ofReal_inv, ← Complex.ofReal_inv, ← Complex.ofReal_mul]
        congr 2
        have hj : (0 : ℝ) < j + 1 := by positivity
        have h3 : ∑ s, ‖(((√((j + 1 : ℕ) : ℝ))⁻¹ : ℝ) • w m) s‖ ^ 2 = ((j : ℝ) + 1)⁻¹ := by
          simp only [Pi.smul_apply, norm_smul, mul_pow, ← Finset.mul_sum, hw, mul_one, norm_inv,
            Real.norm_eq_abs, inv_pow, sq_abs]
          rw [Real.sq_sqrt (by positivity)]
          push_cast
          rfl
        have h4 : (((√((j + 1 : ℕ) : ℝ))⁻¹ : ℝ) : ℂ) • w m =
            ((√((j + 1 : ℕ) : ℝ))⁻¹ : ℝ) • w m := by
          funext s; simp
        rw [h4, h3, ← mul_inv, ← Real.sqrt_mul (by positivity)]
        congr 2
        push_cast
        field_simp
        ring
  have := key (k - 1) (by omega)
  rw [show b + (k - 1) = b + k - 1 by omega, ite_eq_right (by omega),
    show k - 1 - (k - m) + 1 = m by omega] at this
  exact this

variable [DecidableEq ι]

/-- The coefficients of the updates `z x` for the spin `0` and `w` for the spin `1`. -/
def passCoeff (w : ι → ℂ) (z : ℂ) : SiteCoeff ι := fun σ s a b =>
  if σ = 0 then if a = some s ∧ b = none then z else 0
  else if a = none ∧ b = none then w s else 0

lemma evalCoeff_pass_zero (w : ι → ℂ) (z : ℂ) (x y : ι → ℂ) :
    evalCoeff (passCoeff w z) x y 0 = z • x := by
  funext s
  simp [evalCoeff, passCoeff, Fintype.sum_option, affineVec]

lemma evalCoeff_pass_one (w : ι → ℂ) (z : ℂ) (x y : ι → ℂ) :
    evalCoeff (passCoeff w z) x y 1 = w := by
  funext s
  simp [evalCoeff, passCoeff, Fintype.sum_option, affineVec]

/-- The network for the site `t₀ = L q + r`. The `k` steps before `t₀` prepare the memory in the
row, and the `k` steps up to the site above prepare the memory of the previous row. -/
noncomputable def probe (n L k q r : ℕ) (w : ℕ → ι → ℂ) (s₀ : ι) : Fin n → SiteCoeff ι := fun t =>
  if (t : ℕ) = L * q + r then baseCoeff s₀
  else if L * q + r - k ≤ t ∧ (t : ℕ) < L * q + r then passCoeff (w (L * q + r - t)) 1
  else if L * q - r - k ≤ t ∧ (t : ℕ) < L * q - r then passCoeff (w (L * q - r - t)) 1
  else passCoeff (Pi.single s₀ 1) 0

/-- The network `probe` prepares the memories `w m / √m` and `w m' / √m'`. -/
lemma probe_inputs {n L k q r : ℕ} {w : ℕ → ι → ℂ} (s₀ : ι) (hw : ∀ m, ∑ s, ‖w m s‖ ^ 2 = 1)
    (η : Fin n → ι → ℝ) (hk : 0 < k) (hq : 0 < q) (hr : k ≤ r) (hr' : r + k < L)
    (hn : L * q + r < n) {m m' : ℕ} (hm : 0 < m) (hmk : m ≤ k) (hm' : 0 < m') (hmk' : m' ≤ k) :
    ∃ v : ℕ → Fin 2,
      (ofCoeff L (probe n L k q r w s₀, η)).left l2Scale v (L * q + r) = ((√m)⁻¹ : ℂ) • w m ∧
      (ofCoeff L (probe n L k q r w s₀, η)).up l2Scale v (L * q + r) = ((√m')⁻¹ : ℂ) • w m' := by
  obtain ⟨q, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hq.ne'
  set net := ofCoeff L (probe n L k q.succ r w s₀, η) with hnet
  have hLq : L * (q + 1) = L * q + L := by ring
  rw [Nat.succ_eq_add_one] at hnet
  rw [Nat.succ_eq_add_one, hLq] at hn ⊢
  let v : ℕ → Fin 2 := fun t => if t = L * q + L + r - m ∨ t = L * q + L - r - m' then 1 else 0
  have hup : ∀ t (ht : t < n) σ x y, net.update t σ x y =
      evalCoeff (probe n L k (q + 1) r w s₀ ⟨t, ht⟩) x y σ := fun t ht σ x y => by
    rw [hnet, update_ofCoeff _ ht]
  have hidle : ∀ t < n, t ≠ L * q + L + r → ¬ (L * q + L + r - k ≤ t ∧ t < L * q + L + r) →
      ¬ (L * q + L - r - k ≤ t ∧ t < L * q + L - r) → net.memory l2Scale v t = 0 := by
    intro t ht h1 h2 h3
    have hv : v t = 0 := ite_eq_right (by omega)
    funext s
    rw [memory_eq]
    simp only [raw]
    rw [hv, hup t ht, probe, hLq]
    simp only [ite_eq_right h1, ite_eq_right h2, ite_eq_right h3, evalCoeff_pass_zero]
    simp
  have hmod : ∀ i, 0 < i → i < L → (L * q + i) % L ≠ 0 := fun i h0 h1 => by
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt h1]; omega
  have hmod' : ∀ i, 0 < i → i < L → (L * q + L + i) % L ≠ 0 := fun i h0 h1 => by
    rw [← hLq, Nat.mul_add_mod, Nat.mod_eq_of_lt h1]; omega
  refine ⟨v, ?_, ?_⟩
  · rw [left_eq_memory _ _ _ (hmod' r (by omega) (by omega))]
    have h := memory_window net w hw v (b := L * q + L + r - k) hm hmk ?_ ?_ ?_ ?_ ?_
    · rwa [Nat.sub_add_cancel (by omega)] at h
    · intro i hi x y
      rw [hup _ (by omega), probe, hLq]
      simp only
      rw [ite_eq_right (by omega), ite_eq_left (by omega), evalCoeff_pass_zero, one_smul]
    · intro i hi x y
      rw [hup _ (by omega), probe, hLq]
      simp only
      rw [ite_eq_right (by omega), ite_eq_left (by omega), evalCoeff_pass_one]
      congr 1; omega
    · rw [left]
      split_ifs with h1 h2
      · omega
      · rfl
      · exact hidle _ (by omega) (by omega) (by omega) (by omega)
    · intro i h1 h2
      rw [show L * q + L + r - k + i = L * q + L + (r - k + i) by omega]
      exact hmod' _ (by omega) (by omega)
    · intro i hi
      simp only [v]
      congr 1
      exact propext ⟨fun h => by omega, fun h => by omega⟩
  · have hr1 : (L * q + L + r) % L = r := by
      rw [← hLq, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
    rw [up, ite_eq_left (by omega), hr1,
      show L * q + L + r - 1 - 2 * r = L * q + L - r - 1 by omega]
    have h := memory_window net w hw v (b := L * q + L - r - k) hm' hmk' ?_ ?_ ?_ ?_ ?_
    · rwa [Nat.sub_add_cancel (by omega)] at h
    · intro i hi x y
      rw [hup _ (by omega), probe, hLq]
      simp only
      rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
        evalCoeff_pass_zero, one_smul]
    · intro i hi x y
      rw [hup _ (by omega), probe, hLq]
      simp only
      rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
        evalCoeff_pass_one]
      congr 1; omega
    · rw [show L * q + L - r - k = L * q + (L - r - k) by omega,
        left_eq_memory _ _ _ (hmod _ (by omega) (by omega))]
      exact hidle _ (by omega) (by omega) (by omega) (by omega)
    · intro i h1 h2
      rw [show L * q + L - r - k + i = L * q + (L - r - k + i) by omega]
      exact hmod _ (by omega) (by omega)
    · intro i hi
      simp only [v]
      congr 1
      exact propext ⟨fun h => by omega, fun h => by omega⟩

end Window

end RigorousNN.Autoregressive.TensorRNN
