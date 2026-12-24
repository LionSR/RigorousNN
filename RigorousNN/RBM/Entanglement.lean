/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Complex.Log
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Trace
import RigorousNN.Basic
import RigorousNN.RBM.Defs
import TNLean.MPS.Tensor.Defs

/-!
# Exact Complex RBM Representation and Entanglement Capacity

This file formalizes:

1. **Tight exact nonvanishing RBM representation** (`exactNonvanishing_rbm_tight`):
   using Walsh--Hadamard inversion on `log (F v)` in the spin basis, absorbing
   the empty subset into `scale` and all `n` singleton subsets into `visBias`
   (`0` hidden units), every everywhere-nonzero `F : (Fin n → Fin 2) → ℂ` is
   realized identically by a `BinaryRBM n (2 * (2 ^ n - (n + 1)))`.
2. **Exact complex RBM universality for arbitrary `n`-qubit states**
   (`singlePointZeroRBM`, `complex_rbm_quantum_exact`): multiplying single-point
   zero-masking RBMs over the zero set `Z(ψ)` with the tight nonvanishing
   representation realizes *every* `ψ : (Fin n → Fin 2) → ℂ` (including states
   with arbitrary zeros) identically with `|Z(ψ)| + 2 * (2 ^ n - (n + 1))`
   hidden units (at most `3 * 2 ^ n`).
3. **Exact RBM entanglement area-law upper bound** (`bipartitionMatrix`,
   `boundaryHidden`, `rbm_schmidtRank_le`): across any bipartition `(S, Sᶜ)`,
   the Schmidt rank of `rbm.eval` is at most `2 ^ (boundaryHidden rbm S).card`.
4. **Exact volume-law RBM and unconditional separation from periodic MPS**
   (`volumeLawRBM`, `rbm_volumeLaw_schmidtRank`, `mps_schmidtRank_le`,
   `rbm_volumeLaw_exceeds_mps`): an explicit `L`-hidden-unit RBM on `2L` qubits
   achieves maximal Schmidt rank `2 ^ L` across the half-chain cut `leftHalf L`
   (saturating the RBM upper bound), whereas every periodic MPS `T : MPSTensor 2 D`
   has half-chain Schmidt rank at most `D ^ 2`. Hence whenever `D ^ 2 < 2 ^ L`,
   no periodic MPS of bond dimension `D` can represent `volumeLawRBM L` even up
   to an arbitrary global scalar.
-/

open scoped BigOperators Matrix

namespace RigorousNN
namespace RBM

/-! ### Section 1: Tight Exact Nonvanishing RBM Representation -/

/-- Spin-basis Walsh--Hadamard coefficient of `g : (Fin n → Fin 2) → ℂ` on `S ⊆ Fin n`. -/
noncomputable def spinWalshCoeff {n : ℕ} (g : (Fin n → Fin 2) → ℂ)
    (S : Finset (Fin n)) : ℂ :=
  (1 / ((2 : ℂ) ^ n)) * ∑ u : Fin n → Fin 2, g u * ∏ i ∈ S, spinVal (u i)

/-- Exact spin-basis Walsh--Hadamard inversion on `{0, 1}^n`. -/
theorem spinWalsh_inversion {n : ℕ} (g : (Fin n → Fin 2) → ℂ) (v : Fin n → Fin 2) :
    (∑ S : Finset (Fin n), spinWalshCoeff g S * ∏ i ∈ S, spinVal (v i)) = g v := by
  unfold spinWalshCoeff
  simp_rw [mul_assoc, ← Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  have hinner : ∀ u : Fin n → Fin 2,
      (∑ S : Finset (Fin n),
        g u * (∏ i ∈ S, spinVal (u i)) * (∏ i ∈ S, spinVal (v i))) =
        g u * if u = v then (2 : ℂ) ^ n else 0 := by
    intro u
    simp_rw [mul_assoc]
    rw [← Finset.mul_sum]
    congr 1
    have hprod_mul : ∀ S : Finset (Fin n),
        (∏ i ∈ S, spinVal (u i)) * (∏ i ∈ S, spinVal (v i)) =
          ∏ i ∈ S, (spinVal (u i) * spinVal (v i)) :=
      fun S => (Finset.prod_mul_distrib).symm
    simp_rw [hprod_mul]
    have hpow : (∑ S : Finset (Fin n), ∏ i ∈ S, (spinVal (u i) * spinVal (v i))) =
        ∏ i : Fin n, (1 + spinVal (u i) * spinVal (v i)) := by
      rw [Finset.prod_one_add]
      refine Finset.sum_congr ?_ fun _ _ => rfl
      ext S; simp
    rw [hpow]
    by_cases huv : u = v
    · subst huv
      rw [ite_eq_left rfl]
      have h2 : ∀ i : Fin n, (1 : ℂ) + spinVal (u i) * spinVal (u i) = 2 := by
        intro i; generalize h : u i = x; fin_cases x <;> norm_num
      simp_rw [h2]
      simp
    · rw [ite_eq_right huv]
      have hex : ∃ i : Fin n, u i ≠ v i := by
        by_contra h; push Not at h; exact huv (funext h)
      rcases hex with ⟨i, hi⟩
      refine Finset.prod_eq_zero (Finset.mem_univ i) ?_
      generalize hu : u i = ui; generalize hv : v i = vi
      rw [hu, hv] at hi
      fin_cases ui <;> fin_cases vi <;> simp_all
  simp_rw [hinner]
  rw [Finset.sum_eq_single v]
  · simp only [↓reduceIte]
    have h2 : (2 : ℂ) ^ n ≠ 0 := pow_ne_zero n (by norm_num)
    field_simp [h2]
  · intro u _ hne; simp [hne]
  · intro h; exact absurd (Finset.mem_univ v) h

/-- Cosine identity for a spin character:
`cos ((π / 2) * (∑_{i ∈ S} s_i - |S|)) = ∏_{i ∈ S} s_i`. -/
private lemma cos_spinSum_eq_prod {n : ℕ} (S : Finset (Fin n)) (v : Fin n → Fin 2) :
    Complex.cos ((Real.pi / 2 : ℂ) * ((∑ i ∈ S, spinVal (v i)) - (S.card : ℂ))) =
      ∏ i ∈ S, spinVal (v i) := by
  classical
  induction S using Finset.induction_on with
  | empty => simp
  | @insert a S ha ih =>
    rw [Finset.sum_insert ha, Finset.card_insert_of_notMem ha, Finset.prod_insert ha,
      Nat.cast_add, Nat.cast_one]
    generalize hva : v a = va
    fin_cases va
    · simp only [Fin.mk_zero, spinVal_zero, neg_one_mul]
      have harg : (Real.pi / 2 : ℂ) * (-1 + ∑ i ∈ S, spinVal (v i) - ((S.card : ℂ) + 1)) =
          (Real.pi / 2 : ℂ) * ((∑ i ∈ S, spinVal (v i)) - (S.card : ℂ)) - Real.pi := by
        ring
      rw [harg, Complex.cos_sub_pi, ih]
    · simp only [Fin.mk_one, spinVal_one, one_mul]
      have harg : (Real.pi / 2 : ℂ) * (1 + ∑ i ∈ S, spinVal (v i) - ((S.card : ℂ) + 1)) =
          (Real.pi / 2 : ℂ) * ((∑ i ∈ S, spinVal (v i)) - (S.card : ℂ)) := by ring
      rw [harg, ih]

/-- Auxiliary two-hidden-unit spin cosine RBM realizing
`A * (z + z⁻¹ + 2 * cos (θ₀ + ∑ i, β i * s_i))` for `A ≠ 0`, `z ≠ 0`. -/
private noncomputable def twoUnitCosSpinRBM {n : ℕ} (A z θ₀ : ℂ) (β : Fin n → ℂ) :
    SpinRBM n 2 where
  scale := Complex.log A
  visBias := 0
  hidBias := ![(Complex.log z + Complex.I * θ₀) / 2, (Complex.log z - Complex.I * θ₀) / 2]
  weights := ![fun i => Complex.I * β i / 2, fun i => -(Complex.I * β i / 2)]

private lemma twoUnitCosSpinRBM_eval {n : ℕ} {A z : ℂ} (hA : A ≠ 0) (hz : z ≠ 0)
    (θ₀ : ℂ) (β : Fin n → ℂ) (v : Fin n → Fin 2) :
    (twoUnitCosSpinRBM A z θ₀ β).eval v =
      A * (z + z⁻¹ + 2 * Complex.cos (θ₀ + ∑ i : Fin n, β i * spinVal (v i))) := by
  set θ : ℂ := θ₀ + ∑ i : Fin n, β i * spinVal (v i)
  have h0 : (twoUnitCosSpinRBM A z θ₀ β).theta v 0 = (Complex.log z + Complex.I * θ) / 2 := by
    simp only [SpinRBM.theta, twoUnitCosSpinRBM, Matrix.cons_val_zero, θ]
    have hsum : (∑ i : Fin n, Complex.I * β i / 2 * spinVal (v i)) =
        Complex.I * (∑ i : Fin n, β i * spinVal (v i)) / 2 := by
      rw [Finset.mul_sum, Finset.sum_div]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hsum]; ring
  have h1 : (twoUnitCosSpinRBM A z θ₀ β).theta v 1 = (Complex.log z - Complex.I * θ) / 2 := by
    simp only [SpinRBM.theta, twoUnitCosSpinRBM, Matrix.cons_val_one, Matrix.cons_val_zero, θ]
    have hsum : (∑ i : Fin n, -(Complex.I * β i / 2) * spinVal (v i)) =
        -(Complex.I * (∑ i : Fin n, β i * spinVal (v i)) / 2) := by
      rw [Finset.mul_sum, Finset.sum_div, ← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hsum]; ring
  rw [SpinRBM.eval_eq_prod, Fin.prod_univ_two, h0, h1]
  simp only [twoUnitCosSpinRBM, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero,
    Complex.exp_log hA]
  congr 1
  rw [Complex.cosh, Complex.cosh, Complex.cos]
  have he1 : Complex.exp ((Complex.log z + Complex.I * θ) / 2) *
      Complex.exp ((Complex.log z - Complex.I * θ) / 2) = z := by
    rw [← Complex.exp_add]
    have : (Complex.log z + Complex.I * θ) / 2 + (Complex.log z - Complex.I * θ) / 2 =
        Complex.log z := by ring
    rw [this, Complex.exp_log hz]
  have he2 : Complex.exp (-((Complex.log z + Complex.I * θ) / 2)) *
      Complex.exp (-((Complex.log z - Complex.I * θ) / 2)) = z⁻¹ := by
    rw [← Complex.exp_add]
    have : -((Complex.log z + Complex.I * θ) / 2) + -((Complex.log z - Complex.I * θ) / 2) =
        -Complex.log z := by ring
    rw [this, Complex.exp_neg, Complex.exp_log hz]
  have he3 : Complex.exp ((Complex.log z + Complex.I * θ) / 2) *
      Complex.exp (-((Complex.log z - Complex.I * θ) / 2)) = Complex.exp (θ * Complex.I) := by
    rw [← Complex.exp_add]; congr 1; ring
  have he4 : Complex.exp (-((Complex.log z + Complex.I * θ) / 2)) *
      Complex.exp ((Complex.log z - Complex.I * θ) / 2) = Complex.exp (-θ * Complex.I) := by
    rw [← Complex.exp_add]; congr 1; ring
  have hexpand :
      (2 * ((Complex.exp ((Complex.log z + Complex.I * θ) / 2) +
          Complex.exp (-((Complex.log z + Complex.I * θ) / 2))) / 2)) *
      (2 * ((Complex.exp ((Complex.log z - Complex.I * θ) / 2) +
          Complex.exp (-((Complex.log z - Complex.I * θ) / 2))) / 2)) =
      Complex.exp ((Complex.log z + Complex.I * θ) / 2) *
        Complex.exp ((Complex.log z - Complex.I * θ) / 2) +
      Complex.exp (-((Complex.log z + Complex.I * θ) / 2)) *
        Complex.exp (-((Complex.log z - Complex.I * θ) / 2)) +
      (Complex.exp ((Complex.log z + Complex.I * θ) / 2) *
        Complex.exp (-((Complex.log z - Complex.I * θ) / 2)) +
       Complex.exp (-((Complex.log z + Complex.I * θ) / 2)) *
        Complex.exp ((Complex.log z - Complex.I * θ) / 2)) := by ring
  rw [hexpand, he1, he2, he3, he4]
  ring

/-- Every complex `k`-body Ising interaction `exp (α * ∏_{i ∈ S} s_i)` is realized
identically by a `SpinRBM n 2`: expand the exponential into `cosh α + sinh α * ∏_{i ∈ S} s_i`
and write the product as a cosine. -/
theorem spinInteractionRBM {n : ℕ} (S : Finset (Fin n)) (α : ℂ) :
    ∃ rbm : SpinRBM n 2,
      ∀ v : Fin n → Fin 2, rbm.eval v = Complex.exp (α * ∏ i ∈ S, spinVal (v i)) := by
  have hexp_split : ∀ v : Fin n → Fin 2,
      Complex.exp (α * ∏ i ∈ S, spinVal (v i)) =
        Complex.cosh α + Complex.sinh α * ∏ i ∈ S, spinVal (v i) := by
    intro v
    have hpm : (∏ i ∈ S, spinVal (v i)) = 1 ∨ (∏ i ∈ S, spinVal (v i)) = -1 := by
      classical
      induction S using Finset.induction_on with
      | empty => exact Or.inl (by simp)
      | @insert a S ha ih =>
        rw [Finset.prod_insert ha]
        have hva : spinVal (v a) = -1 ∨ spinVal (v a) = 1 := by
          generalize h : v a = x; fin_cases x <;> simp
        rcases hva with ha' | ha' <;> rcases ih with hs | hs <;> simp [ha', hs]
    rcases hpm with h1 | h1 <;> rw [h1]
    · rw [mul_one, mul_one, Complex.cosh, Complex.sinh]; ring
    · rw [mul_neg_one, mul_neg_one, Complex.cosh, Complex.sinh]; ring
  by_cases hsh : Complex.sinh α = 0
  · have hch_ne : Complex.cosh α ≠ 0 := by
      intro h0
      have hid := Complex.cosh_sq_sub_sinh_sq α
      rw [h0, hsh] at hid
      norm_num at hid
    let rbm : SpinRBM n 2 :=
      { scale := Complex.log (Complex.cosh α / 4)
        visBias := 0
        hidBias := 0
        weights := 0 }
    refine ⟨rbm, fun v => ?_⟩
    rw [hexp_split v, hsh, zero_mul, add_zero, SpinRBM.eval_eq_prod]
    simp only [rbm, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero,
      Complex.exp_log (div_ne_zero hch_ne (by norm_num : (4 : ℂ) ≠ 0)),
      SpinRBM.theta, Complex.cosh_zero, mul_one, Fin.prod_univ_two]
    ring
  · let A : ℂ := Complex.sinh α / 2
    have hA : A ≠ 0 := div_ne_zero hsh (by norm_num)
    rcases exists_add_inv_eq (Complex.cosh α / A) with ⟨z, hz, hz_sum⟩
    let β : Fin n → ℂ := fun i => if i ∈ S then Real.pi / 2 else 0
    refine ⟨twoUnitCosSpinRBM A z (-(Real.pi / 2 : ℂ) * (S.card : ℂ)) β, fun v => ?_⟩
    rw [twoUnitCosSpinRBM_eval hA hz, hz_sum, hexp_split v, ← cos_spinSum_eq_prod S v]
    have hsumβ : -(Real.pi / 2 : ℂ) * (S.card : ℂ) + ∑ i : Fin n, β i * spinVal (v i) =
        (Real.pi / 2 : ℂ) * ((∑ i ∈ S, spinVal (v i)) - (S.card : ℂ)) := by
      have h1 : (∑ i : Fin n, β i * spinVal (v i)) =
          ∑ i ∈ S, (Real.pi / 2 : ℂ) * spinVal (v i) := by
        simp only [β, ite_mul, zero_mul, Finset.sum_ite_mem, Finset.univ_inter]
      rw [h1, ← Finset.mul_sum]; ring
    rw [hsumβ, mul_add, mul_div_cancel₀ _ hA]
    dsimp [A]; ring

/-- Products of interactions over a list of subsets, with two hidden units for each. -/
lemma spinInteraction_list_rbm {n : ℕ} (α : Finset (Fin n) → ℂ) :
    ∀ l : List (Finset (Fin n)),
      ∃ rbm : SpinRBM n (2 * l.length),
        ∀ v : Fin n → Fin 2,
          rbm.eval v = (l.map fun S => Complex.exp (α S * ∏ i ∈ S, spinVal (v i))).prod
  | [] => ⟨SpinRBM.one n, fun v => by simp⟩
  | S :: rest => by
    rcases spinInteraction_list_rbm α rest with ⟨rbmRest, hRest⟩
    rcases spinInteractionRBM S (α S) with ⟨rbmS, hS⟩
    have hm : 2 * rest.length + 2 = 2 * (S :: rest).length := by simp; omega
    rw [← hm]
    refine ⟨rbmRest.mul rbmS, fun v => ?_⟩
    rw [SpinRBM.eval_mul, hRest v, hS v, List.map_cons, List.prod_cons, mul_comm]

/-- Subsets of `Fin n` of cardinality at least `2`. -/
def highOrderSubsets (n : ℕ) : Finset (Finset (Fin n)) :=
  Finset.univ.filter fun S => 2 ≤ S.card

private lemma univ_finset_partition (n : ℕ) :
    let A₀ : Finset (Finset (Fin n)) := {∅}
    let A₁ : Finset (Finset (Fin n)) := Finset.univ.image fun i : Fin n => ({i} : Finset (Fin n))
    let A₂ : Finset (Finset (Fin n)) := highOrderSubsets n
    Finset.univ = A₀ ∪ (A₁ ∪ A₂) ∧ Disjoint A₀ (A₁ ∪ A₂) ∧ Disjoint A₁ A₂ := by
  intro A₀ A₁ A₂
  have h12 : Disjoint A₁ A₂ := by
    rw [Finset.disjoint_left]
    intro S hS1 hS2
    rcases Finset.mem_image.mp hS1 with ⟨i, _, rfl⟩
    have hcard : 2 ≤ ({i} : Finset (Fin n)).card := (Finset.mem_filter.mp hS2).2
    simp at hcard
  have h012 : Disjoint A₀ (A₁ ∪ A₂) := by
    rw [Finset.disjoint_left]
    intro S hS0 hS12
    have hSe : S = ∅ := Finset.mem_singleton.mp hS0
    subst hSe
    rcases Finset.mem_union.mp hS12 with h1 | h2
    · rcases Finset.mem_image.mp h1 with ⟨i, _, hi⟩
      exact Finset.singleton_ne_empty i hi
    · have hcard : 2 ≤ (∅ : Finset (Fin n)).card := (Finset.mem_filter.mp h2).2
      simp at hcard
  refine ⟨?_, h012, h12⟩
  ext S
  simp only [Finset.mem_univ, Finset.mem_union, Finset.mem_singleton, Finset.mem_image,
    highOrderSubsets, Finset.mem_filter, true_and, true_iff, A₀, A₁, A₂]
  rcases Nat.lt_trichotomy S.card 1 with h0 | h1 | hgt
  · left; exact Finset.card_eq_zero.mp (by omega)
  · right; left
    rcases Finset.card_eq_one.mp h1 with ⟨i, rfl⟩
    exact ⟨i, rfl⟩
  · right; right; omega

/-- There are exactly `2 ^ n - (n + 1)` subsets of `Fin n` of size at least `2`. -/
lemma highOrderSubsets_card (n : ℕ) : (highOrderSubsets n).card = 2 ^ n - (n + 1) := by
  rcases univ_finset_partition n with ⟨huniv, h012, h12⟩
  have hcard_univ : (Finset.univ : Finset (Finset (Fin n))).card = 2 ^ n := by
    simp [Fintype.card_finset]
  have hcard_A1 : (Finset.univ.image fun i : Fin n => ({i} : Finset (Fin n))).card = n := by
    rw [Finset.card_image_of_injective _ Finset.singleton_injective]
    simp
  have hsum : 2 ^ n = 1 + (n + (highOrderSubsets n).card) := by
    rw [← hcard_univ, huniv, Finset.card_union_of_disjoint h012,
      Finset.card_union_of_disjoint h12, Finset.card_singleton, hcard_A1]
  omega

/-- **Tight exact nonvanishing RBM representation**: every everywhere-nonzero
function `F : (Fin n → Fin 2) → ℂ` is realized identically by a complex binary
RBM with `2 * (2 ^ n - (n + 1))` hidden units (`0` hidden units for `n ≤ 1`). -/
theorem exactNonvanishing_rbm_tight {n : ℕ} (F : (Fin n → Fin 2) → ℂ)
    (hF : ∀ v : Fin n → Fin 2, F v ≠ 0) :
    ∃ rbm : BinaryRBM n (2 * (2 ^ n - (n + 1))),
      ∀ v : Fin n → Fin 2, rbm.eval v = F v := by
  let g : (Fin n → Fin 2) → ℂ := fun v => Complex.log (F v)
  let l : List (Finset (Fin n)) := (highOrderSubsets n).toList
  have hlen : 2 * l.length = 2 * (2 ^ n - (n + 1)) := by
    simp [l, highOrderSubsets_card]
  rcases spinInteraction_list_rbm (spinWalshCoeff g) l with ⟨highRBM, hHigh⟩
  let baseRBM : SpinRBM n 0 :=
    { scale := spinWalshCoeff g ∅
      visBias := fun i => spinWalshCoeff g {i}
      hidBias := Fin.elim0
      weights := Fin.elim0 }
  have hm : 0 + 2 * l.length = 2 * (2 ^ n - (n + 1)) := by omega
  rw [← hm]
  refine ⟨spinToBinary (baseRBM.mul highRBM), fun v => ?_⟩
  rw [spinToBinary_eval, SpinRBM.eval_mul, hHigh v]
  have hbase : baseRBM.eval v =
      Complex.exp (spinWalshCoeff g ∅ + ∑ i : Fin n, spinWalshCoeff g {i} * spinVal (v i)) := by
    rw [SpinRBM.eval_eq_prod]
    simp [baseRBM]
  have hprod :
      (l.map fun S => Complex.exp (spinWalshCoeff g S * ∏ i ∈ S, spinVal (v i))).prod =
      ∏ S ∈ highOrderSubsets n, Complex.exp (spinWalshCoeff g S * ∏ i ∈ S, spinVal (v i)) := by
    rw [Finset.prod_eq_multiset_prod, ← Finset.coe_toList (highOrderSubsets n),
      Multiset.map_coe, Multiset.prod_coe]
  rw [hbase, hprod, ← Complex.exp_sum, ← Complex.exp_add]
  rcases univ_finset_partition n with ⟨huniv, h012, h12⟩
  have hsplit :
      (spinWalshCoeff g ∅ + ∑ i : Fin n, spinWalshCoeff g {i} * spinVal (v i)) +
        ∑ S ∈ highOrderSubsets n, spinWalshCoeff g S * ∏ i ∈ S, spinVal (v i) =
      ∑ S : Finset (Fin n), spinWalshCoeff g S * ∏ i ∈ S, spinVal (v i) := by
    have hsum :
        (∑ S : Finset (Fin n), spinWalshCoeff g S * ∏ i ∈ S, spinVal (v i)) =
        (spinWalshCoeff g ∅ * ∏ i ∈ (∅ : Finset (Fin n)), spinVal (v i)) +
        ((∑ i : Fin n, spinWalshCoeff g {i} * ∏ j ∈ ({i} : Finset (Fin n)), spinVal (v j)) +
          ∑ S ∈ highOrderSubsets n, spinWalshCoeff g S * ∏ i ∈ S, spinVal (v i)) := by
      conv_lhs => rw [huniv]
      rw [Finset.sum_union h012, Finset.sum_union h12, Finset.sum_singleton,
        Finset.sum_image (fun a _ b _ hab => Finset.singleton_injective hab)]
    rw [hsum]
    simp [add_assoc]
  rw [hsplit, spinWalsh_inversion g v, Complex.exp_log (hF v)]

/-! ### Section 2: Exact Complex RBM Universality for Arbitrary `n`-Qubit States -/

/-- Single-hidden-unit binary RBM with `θ_u(v) = i π + d_H(v, u)`, evaluating to
`1 - exp(d_H(v, u))`, which vanishes if and only if `v = u`. -/
noncomputable def singlePointZeroRBM {n : ℕ} (u : Fin n → Fin 2) : BinaryRBM n 1 where
  scale := 0
  visBias := 0
  hidBias := fun _ => Real.pi * Complex.I + ∑ i : Fin n, bitVal (u i)
  weights := fun _ i => 1 - 2 * bitVal (u i)

/-- Real Hamming distance `d_H(v, u) = ∑_i 1_{u_i ≠ v_i}` on `{0, 1}^n`. -/
def hammingDistReal {n : ℕ} (u v : Fin n → Fin 2) : ℝ :=
  ∑ i : Fin n, if u i = v i then (0 : ℝ) else 1

private lemma hammingDistReal_eq_zero_iff {n : ℕ} (u v : Fin n → Fin 2) :
    hammingDistReal u v = 0 ↔ v = u := by
  unfold hammingDistReal
  rw [Finset.sum_eq_zero_iff_of_nonneg (fun i _ => by split_ifs <;> norm_num)]
  constructor
  · intro h
    funext i
    have hi := h i (Finset.mem_univ i)
    by_contra hne
    have hne' : u i ≠ v i := fun heq => hne heq.symm
    simp [hne'] at hi
  · rintro rfl i _
    simp

/-- Exact closed-form evaluation of `singlePointZeroRBM`: `1 - exp(d_H(v, u))`. -/
theorem singlePointZeroRBM_eval {n : ℕ} (u v : Fin n → Fin 2) :
    (singlePointZeroRBM u).eval v = ((1 - Real.exp (hammingDistReal u v) : ℝ) : ℂ) := by
  rw [BinaryRBM.eval_eq_prod, Fin.prod_univ_one]
  simp only [singlePointZeroRBM, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero,
    Complex.exp_zero, one_mul, BinaryRBM.theta]
  have hham :
      (∑ i : Fin n, bitVal (u i)) + ∑ i : Fin n, (1 - 2 * bitVal (u i)) * bitVal (v i) =
        (hammingDistReal u v : ℂ) := by
    rw [← Finset.sum_add_distrib, hammingDistReal]
    push_cast
    refine Finset.sum_congr rfl fun i _ => ?_
    generalize hu : u i = ui; generalize hv : v i = vi
    fin_cases ui <;> fin_cases vi <;> norm_num [bitVal]
  rw [add_assoc, hham, Complex.exp_add, Complex.exp_pi_mul_I, ← Complex.ofReal_exp]
  push_cast
  ring

/-- `singlePointZeroRBM u` vanishes at `v` if and only if `v = u`. -/
theorem singlePointZeroRBM_eval_eq_zero_iff {n : ℕ} (u v : Fin n → Fin 2) :
    (singlePointZeroRBM u).eval v = 0 ↔ v = u := by
  rw [singlePointZeroRBM_eval, Complex.ofReal_eq_zero, sub_eq_zero, eq_comm,
    Real.exp_eq_one_iff, hammingDistReal_eq_zero_iff]

/-- Product of `singlePointZeroRBM u` over a list `l` of configurations, using
`l.length` hidden units. -/
noncomputable def zeroListRBM {n : ℕ} : (l : List (Fin n → Fin 2)) → BinaryRBM n l.length
  | [] => BinaryRBM.one n
  | u :: rest => (zeroListRBM rest).mul (singlePointZeroRBM u)

lemma zeroListRBM_eval {n : ℕ} (l : List (Fin n → Fin 2)) (v : Fin n → Fin 2) :
    (zeroListRBM l).eval v = (l.map fun u => (singlePointZeroRBM u).eval v).prod := by
  induction l with
  | nil => simp [zeroListRBM]
  | cons u rest ih =>
    simp only [zeroListRBM, BinaryRBM.eval_mul, ih, List.map_cons, List.prod_cons, mul_comm]

lemma zeroListRBM_eval_eq_zero_iff {n : ℕ} (l : List (Fin n → Fin 2)) (v : Fin n → Fin 2) :
    (zeroListRBM l).eval v = 0 ↔ v ∈ l := by
  rw [zeroListRBM_eval, List.prod_eq_zero_iff]
  simp only [List.mem_map, singlePointZeroRBM_eval_eq_zero_iff]
  constructor
  · rintro ⟨u, hu, rfl⟩; exact hu
  · intro hv; exact ⟨v, hv, rfl⟩

/-- The zero set `Z(ψ) = {v ∈ {0, 1}^n | ψ(v) = 0}` of an `n`-qubit amplitude function. -/
noncomputable def zeroSet {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) : Finset (Fin n → Fin 2) :=
  open Classical in
  Finset.univ.filter fun v => ψ v = 0

@[simp] lemma mem_zeroSet {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) (v : Fin n → Fin 2) :
    v ∈ zeroSet ψ ↔ ψ v = 0 := by
  classical
  simp [zeroSet]

lemma zeroSet_card_le {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) :
    (zeroSet ψ).card ≤ 2 ^ n := by
  calc
    (zeroSet ψ).card ≤ (Finset.univ : Finset (Fin n → Fin 2)).card := Finset.card_le_univ _
    _ = 2 ^ n := by simp [Fintype.card_fin]

/-- **Exact complex RBM universality for arbitrary `n`-qubit quantum states**:
every `ψ : (Fin n → Fin 2) → ℂ` (including states with arbitrary zeros) is
realized identically by a complex binary RBM with
`|(zeroSet ψ)| + 2 * (2 ^ n - (n + 1))` hidden units. -/
theorem complex_rbm_quantum_exact {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) :
    ∃ rbm : BinaryRBM n ((zeroSet ψ).card + 2 * (2 ^ n - (n + 1))),
      ∀ v : Fin n → Fin 2, rbm.eval v = ψ v := by
  classical
  let l : List (Fin n → Fin 2) := (zeroSet ψ).toList
  have hlen : l.length = (zeroSet ψ).card := Finset.length_toList (zeroSet ψ)
  let rbmZ : BinaryRBM n l.length := zeroListRBM l
  have hZ_iff : ∀ v : Fin n → Fin 2, rbmZ.eval v = 0 ↔ ψ v = 0 := by
    intro v
    rw [zeroListRBM_eval_eq_zero_iff, Finset.mem_toList, mem_zeroSet]
  let F : (Fin n → Fin 2) → ℂ := fun v => if ψ v = 0 then 1 else ψ v / rbmZ.eval v
  have hF : ∀ v : Fin n → Fin 2, F v ≠ 0 := by
    intro v
    by_cases h0 : ψ v = 0
    · simp [F, h0]
    · simp only [F, ite_eq_right h0]
      exact div_ne_zero h0 (fun hz => h0 ((hZ_iff v).mp hz))
  rcases exactNonvanishing_rbm_tight F hF with ⟨rbmNZ, hNZ⟩
  rw [← hlen]
  refine ⟨rbmZ.mul rbmNZ, fun v => ?_⟩
  rw [BinaryRBM.eval_mul, hNZ v]
  by_cases h0 : ψ v = 0
  · have hz : rbmZ.eval v = 0 := (hZ_iff v).mpr h0
    simp [F, h0, hz]
  · have hzne : rbmZ.eval v ≠ 0 := fun hz => h0 ((hZ_iff v).mp hz)
    simp only [F, ite_eq_right h0]
    exact mul_div_cancel₀ (ψ v) hzne

/-- Coarse hidden-unit count corollary of `complex_rbm_quantum_exact`: every
`n`-qubit state is realized identically with at most `3 * 2 ^ n` hidden units. -/
theorem complex_rbm_quantum_exact_le {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) :
    ∃ (m : ℕ) (rbm : BinaryRBM n m),
      m ≤ 3 * 2 ^ n ∧ ∀ v : Fin n → Fin 2, rbm.eval v = ψ v := by
  rcases complex_rbm_quantum_exact ψ with ⟨rbm, hrbm⟩
  refine ⟨(zeroSet ψ).card + 2 * (2 ^ n - (n + 1)), rbm, ?_, hrbm⟩
  have hz : (zeroSet ψ).card ≤ 2 ^ n := zeroSet_card_le ψ
  have hsub : 2 ^ n - (n + 1) ≤ 2 ^ n := Nat.sub_le _ _
  omega

/-! ### Section 3: Bipartition Matrices and Exact RBM Entanglement Upper Bound -/

/-- Combine sub-configurations on a subset `S ⊆ Fin n` and its complement `Sᶜ`
into a full configuration on `Fin n`. -/
def joinConfig {n : ℕ} (S : Finset (Fin n))
    (vA : ↥S → Fin 2) (vB : ↥Sᶜ → Fin 2) : Fin n → Fin 2 :=
  fun i => if h : i ∈ S then vA ⟨i, h⟩ else vB ⟨i, Finset.mem_compl.mpr h⟩

/-- Bipartition (Schmidt) amplitude matrix `M_{v_A, v_B} = ψ(joinConfig S v_A v_B)`
across the cut `(S, Sᶜ)`. -/
def bipartitionMatrix {n : ℕ} (S : Finset (Fin n)) (ψ : (Fin n → Fin 2) → ℂ) :
    Matrix (↥S → Fin 2) (↥Sᶜ → Fin 2) ℂ :=
  fun vA vB => ψ (joinConfig S vA vB)

/-- Hidden units of `rbm` that couple to at least one visible unit in `S` and at
least one visible unit outside `S`. -/
noncomputable def boundaryHidden {n m : ℕ} (rbm : BinaryRBM n m)
    (S : Finset (Fin n)) : Finset (Fin m) :=
  open Classical in
  Finset.univ.filter fun j =>
    (∃ i ∈ S, rbm.weights j i ≠ 0) ∧ (∃ i ∉ S, rbm.weights j i ≠ 0)

@[simp] lemma mem_boundaryHidden {n m : ℕ} (rbm : BinaryRBM n m)
    (S : Finset (Fin n)) (j : Fin m) :
    j ∈ boundaryHidden rbm S ↔
      (∃ i ∈ S, rbm.weights j i ≠ 0) ∧ (∃ i ∉ S, rbm.weights j i ≠ 0) := by
  classical
  simp [boundaryHidden]

/-- Reusable rank upper bound: if `M a b = ∑ k : κ, φ k a * χ k b`, then
`M.rank ≤ Fintype.card κ`. -/
lemma matrix_rank_le_of_sum_mul {α β κ : Type*} [Fintype β] [Fintype κ]
    (M : Matrix α β ℂ) (φ : κ → α → ℂ) (χ : κ → β → ℂ)
    (hM : ∀ a b, M a b = ∑ k : κ, φ k a * χ k b) :
    M.rank ≤ Fintype.card κ := by
  let P : Matrix α κ ℂ := fun a k => φ k a
  let Q : Matrix κ β ℂ := fun k b => χ k b
  have hPQ : M = P * Q := by
    ext a b
    rw [Matrix.mul_apply]
    exact hM a b
  rw [hPQ]
  exact (Matrix.rank_mul_le_left P Q).trans (Matrix.rank_le_card_width P)

private lemma sum_joinConfig {n : ℕ} (S : Finset (Fin n))
    (w : Fin n → ℂ) (vA : ↥S → Fin 2) (vB : ↥Sᶜ → Fin 2) :
    (∑ i : Fin n, w i * bitVal (joinConfig S vA vB i)) =
      (∑ i : ↥S, w i.1 * bitVal (vA i)) +
      (∑ i : ↥Sᶜ, w i.1 * bitVal (vB i)) := by
  rw [← Finset.sum_add_sum_compl S]
  congr 1
  · rw [← Finset.sum_coe_sort S]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [joinConfig, i.2]
  · rw [← Finset.sum_coe_sort Sᶜ]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hi : i.1 ∉ S := Finset.mem_compl.mp i.2
    simp [joinConfig, hi]

/-- **Exact RBM entanglement upper bound (area law)**: for any binary RBM and
any subsystem `S ⊆ Fin n`, the Schmidt rank across `(S, Sᶜ)` is at most
`2 ^ (boundaryHidden rbm S).card`. -/
theorem rbm_schmidtRank_le {n m : ℕ} (rbm : BinaryRBM n m) (S : Finset (Fin n)) :
    (bipartitionMatrix S rbm.eval).rank ≤ 2 ^ (boundaryHidden rbm S).card := by
  classical
  let B : Finset (Fin m) := boundaryHidden rbm S
  let A_hid : Finset (Fin m) := Bᶜ.filter fun j => ∀ i ∉ S, rbm.weights j i = 0
  let C_hid : Finset (Fin m) := Bᶜ.filter fun j => ¬ (∀ i ∉ S, rbm.weights j i = 0)
  have hAC_disj : Disjoint A_hid C_hid := by
    rw [Finset.disjoint_left]
    intro j h1 h2
    exact (Finset.mem_filter.mp h2).2 (Finset.mem_filter.mp h1).2
  have hAC_union : A_hid ∪ C_hid = Bᶜ := by
    ext j
    simp only [Finset.mem_union, Finset.mem_filter, A_hid, C_hid]
    tauto
  let θA : Fin m → (↥S → Fin 2) → ℂ :=
    fun j vA => rbm.hidBias j + ∑ i : ↥S, rbm.weights j i.1 * bitVal (vA i)
  let θB : Fin m → (↥Sᶜ → Fin 2) → ℂ :=
    fun j vB => ∑ i : ↥Sᶜ, rbm.weights j i.1 * bitVal (vB i)
  let prefA : (↥S → Fin 2) → ℂ := fun vA =>
    Complex.exp (rbm.scale + ∑ i : ↥S, rbm.visBias i.1 * bitVal (vA i)) *
      ∏ j ∈ A_hid, (1 + Complex.exp (θA j vA))
  let prefB : (↥Sᶜ → Fin 2) → ℂ := fun vB =>
    Complex.exp (∑ i : ↥Sᶜ, rbm.visBias i.1 * bitVal (vB i)) *
      ∏ j ∈ C_hid, (1 + Complex.exp (rbm.hidBias j + θB j vB))
  let φ : (↥B → Fin 2) → (↥S → Fin 2) → ℂ := fun h vA =>
    prefA vA * ∏ j : ↥B, Complex.exp (bitVal (h j) * θA j.1 vA)
  let χ : (↥B → Fin 2) → (↥Sᶜ → Fin 2) → ℂ := fun h vB =>
    prefB vB * ∏ j : ↥B, Complex.exp (bitVal (h j) * θB j.1 vB)
  have hfact : ∀ vA vB,
      bipartitionMatrix S rbm.eval vA vB = ∑ h : ↥B → Fin 2, φ h vA * χ h vB := by
    intro vA vB
    simp only [bipartitionMatrix, BinaryRBM.eval_eq_prod]
    rw [sum_joinConfig S rbm.visBias vA vB, ← add_assoc, Complex.exp_add]
    rw [← Finset.prod_mul_prod_compl B, ← hAC_union, Finset.prod_union hAC_disj]
    have htheta : ∀ j : Fin m, rbm.theta (joinConfig S vA vB) j = θA j vA + θB j vB := by
      intro j
      simp only [BinaryRBM.theta, θA, θB, sum_joinConfig S (rbm.weights j) vA vB, add_assoc]
    have hA_prod :
        (∏ j ∈ A_hid, (1 + Complex.exp (rbm.theta (joinConfig S vA vB) j))) =
        ∏ j ∈ A_hid, (1 + Complex.exp (θA j vA)) := by
      refine Finset.prod_congr rfl fun j hj => ?_
      have hzero : ∀ i ∉ S, rbm.weights j i = 0 := (Finset.mem_filter.mp hj).2
      have hθB0 : θB j vB = 0 := by
        refine Finset.sum_eq_zero fun i _ => ?_
        rw [hzero i.1 (Finset.mem_compl.mp i.2), zero_mul]
      rw [htheta j, hθB0, add_zero]
    have hC_prod :
        (∏ j ∈ C_hid, (1 + Complex.exp (rbm.theta (joinConfig S vA vB) j))) =
        ∏ j ∈ C_hid, (1 + Complex.exp (rbm.hidBias j + θB j vB)) := by
      refine Finset.prod_congr rfl fun j hj => ?_
      have hjB : j ∉ B := Finset.mem_compl.mp (Finset.mem_filter.mp hj).1
      have hne_out : ∃ i ∉ S, rbm.weights j i ≠ 0 := by
        have hnot := (Finset.mem_filter.mp hj).2
        push Not at hnot
        exact hnot
      have hzero_in : ∀ i ∈ S, rbm.weights j i = 0 := by
        intro i hi
        by_contra hne
        exact hjB ((mem_boundaryHidden rbm S j).mpr ⟨⟨i, hi, hne⟩, hne_out⟩)
      have hsumA0 : ∑ i : ↥S, rbm.weights j i.1 * bitVal (vA i) = 0 := by
        refine Finset.sum_eq_zero fun i _ => ?_
        rw [hzero_in i.1 i.2, zero_mul]
      rw [htheta j]
      simp only [θA, hsumA0, add_zero]
    have hB_prod :
        (∏ j ∈ B, (1 + Complex.exp (rbm.theta (joinConfig S vA vB) j))) =
        ∑ h : ↥B → Fin 2,
          (∏ j : ↥B, Complex.exp (bitVal (h j) * θA j.1 vA)) *
          (∏ j : ↥B, Complex.exp (bitVal (h j) * θB j.1 vB)) := by
      rw [← Finset.prod_coe_sort B]
      have hterm : ∀ j : ↥B,
          1 + Complex.exp (rbm.theta (joinConfig S vA vB) j.1) =
          ∑ b : Fin 2,
            Complex.exp (bitVal b * θA j.1 vA) * Complex.exp (bitVal b * θB j.1 vB) := by
        intro j
        rw [Fin.sum_univ_two, htheta j.1, Complex.exp_add]
        simp [bitVal]
      simp_rw [hterm, Fintype.prod_sum, Finset.prod_mul_distrib]
    rw [hA_prod, hC_prod, hB_prod]
    have hpull :
        Complex.exp (rbm.scale + ∑ i : ↥S, rbm.visBias i.1 * bitVal (vA i)) *
          Complex.exp (∑ i : ↥Sᶜ, rbm.visBias i.1 * bitVal (vB i)) *
          ((∑ h : ↥B → Fin 2,
              (∏ j : ↥B, Complex.exp (bitVal (h j) * θA j.1 vA)) *
              (∏ j : ↥B, Complex.exp (bitVal (h j) * θB j.1 vB))) *
            ((∏ j ∈ A_hid, (1 + Complex.exp (θA j vA))) *
              ∏ j ∈ C_hid, (1 + Complex.exp (rbm.hidBias j + θB j vB)))) =
        (prefA vA * prefB vB) *
          ∑ h : ↥B → Fin 2,
            (∏ j : ↥B, Complex.exp (bitVal (h j) * θA j.1 vA)) *
            (∏ j : ↥B, Complex.exp (bitVal (h j) * θB j.1 vB)) := by
      dsimp only [prefA, prefB]
      ring
    rw [hpull, Finset.mul_sum]
    refine Finset.sum_congr rfl fun h _ => ?_
    dsimp only [φ, χ]
    ring
  have hrank := matrix_rank_le_of_sum_mul (bipartitionMatrix S rbm.eval) φ χ hfact
  have hcard : Fintype.card (↥B → Fin 2) = 2 ^ B.card := by
    simp [Fintype.card_fin]
  simpa [hcard] using hrank

/-! ### Section 4: Exact Volume-Law RBM Construction -/

/-- Left-half subsystem `{0, 1, ..., L - 1}` of a `2L`-qubit chain. -/
def leftHalf (L : ℕ) : Finset (Fin (2 * L)) :=
  Finset.univ.filter fun i => i.val < L

/-- Canonical equivalence `Fin L ≃ ↥(leftHalf L)`. -/
def leftHalfEquiv (L : ℕ) : Fin L ≃ ↥(leftHalf L) where
  toFun r := ⟨⟨r.val, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, r.isLt⟩⟩
  invFun i := ⟨i.1.val, (Finset.mem_filter.mp i.2).2⟩
  left_inv r := by ext; rfl
  right_inv i := by ext; rfl

/-- Canonical equivalence `Fin L ≃ ↥(leftHalf L)ᶜ`. -/
def rightHalfEquiv (L : ℕ) : Fin L ≃ ↥(leftHalf L)ᶜ where
  toFun r :=
    ⟨⟨L + r.val, by omega⟩, Finset.mem_compl.mpr (by simp [leftHalf])⟩
  invFun i :=
    ⟨i.1.val - L, by
      have hi : ¬ i.1.val < L := by
        simpa [leftHalf] using Finset.mem_compl.mp i.2
      omega⟩
  left_inv r := by ext; simp
  right_inv i := by
    ext
    have hi : ¬ i.1.val < L := by
      simpa [leftHalf] using Finset.mem_compl.mp i.2
    simp; omega

/-- A sum over `2 L` sites, grouped into the pairs `(r, L + r)`. -/
lemma sum_fin_two_mul {M : Type*} [AddCommMonoid M] {L : ℕ} (f : Fin (2 * L) → M) :
    (∑ i : Fin (2 * L), f i) =
      ∑ r : Fin L, (f ⟨r.val, by omega⟩ + f ⟨L + r.val, by omega⟩) := by
  rw [← Finset.sum_add_sum_compl (leftHalf L), Finset.sum_add_distrib]
  congr 1
  · rw [← Finset.sum_coe_sort (leftHalf L)]
    exact (Fintype.sum_equiv (leftHalfEquiv L) _ _ fun _ => rfl).symm
  · rw [← Finset.sum_coe_sort (leftHalf L)ᶜ]
    exact (Fintype.sum_equiv (rightHalfEquiv L) _ _ fun _ => rfl).symm

/-- Explicit `L`-hidden-unit binary RBM on `2L` qubits pairing site `r` with
site `L + r` via a controlled-`Z` phase, realizing
`v ↦ (-1)^(∑ r : Fin L, v_r * v_{L + r})`. -/
noncomputable def volumeLawRBM (L : ℕ) : BinaryRBM (2 * L) L where
  scale := (L : ℂ) * (-Complex.log (1 - Complex.I))
  visBias := fun _ => -(Real.pi * Complex.I / 2)
  hidBias := fun _ => -(Real.pi * Complex.I / 2)
  weights := fun r i =>
    if i.val = r.val ∨ i.val = L + r.val then Real.pi * Complex.I else 0

private lemma cz_single_factor (x y : Fin 2) :
    Complex.exp (-Complex.log (1 - Complex.I)
      - (Real.pi * Complex.I / 2) * bitVal x
      - (Real.pi * Complex.I / 2) * bitVal y) *
    (1 + Complex.exp (-(Real.pi * Complex.I / 2)
      + (Real.pi * Complex.I) * bitVal x
      + (Real.pi * Complex.I) * bitVal y)) =
    (-1 : ℂ) ^ ((x : ℕ) * (y : ℕ)) := by
  have h1i : (1 : ℂ) - Complex.I ≠ 0 := by
    intro h0
    have hre := congrArg Complex.re h0
    simp at hre
  have hlog : Complex.exp (-Complex.log (1 - Complex.I)) = (1 - Complex.I)⁻¹ := by
    rw [Complex.exp_neg, Complex.exp_log h1i]
  have hpi2 : Complex.exp (Real.pi * Complex.I / 2) = Complex.I := by
    rw [show Real.pi * Complex.I / 2 = (Real.pi / 2 : ℂ) * Complex.I by ring,
      Complex.exp_mul_I, Complex.cos_pi_div_two, Complex.sin_pi_div_two]
    simp
  have hneg_pi2 : Complex.exp (-(Real.pi * Complex.I / 2)) = -Complex.I := by
    rw [Complex.exp_neg, hpi2, Complex.inv_I]
  have hneg_pi : Complex.exp (-(Real.pi * Complex.I)) = -1 := by
    rw [Complex.exp_neg, Complex.exp_pi_mul_I]
    norm_num
  have h3pi2 : Complex.exp (-(Real.pi * Complex.I / 2) + Real.pi * Complex.I +
      Real.pi * Complex.I) = -Complex.I := by
    rw [show -(Real.pi * Complex.I / 2) + Real.pi * Complex.I + Real.pi * Complex.I =
        -(Real.pi * Complex.I / 2) + 2 * Real.pi * Complex.I by ring,
      Complex.exp_add, hneg_pi2, Complex.exp_two_pi_mul_I, mul_one]
  fin_cases x <;> fin_cases y
  · -- (0, 0)
    simp only [Fin.mk_zero, bitVal_zero, mul_zero, sub_zero, add_zero, pow_zero]
    rw [hlog, hneg_pi2]
    have : (1 : ℂ) + -Complex.I = 1 - Complex.I := by ring
    rw [this, inv_mul_cancel₀ h1i]
  · -- (0, 1)
    simp only [Fin.mk_zero, Fin.mk_one, bitVal_zero, bitVal_one, mul_zero, mul_one,
      sub_zero, add_zero, pow_zero]
    rw [sub_eq_add_neg, Complex.exp_add, hlog, hneg_pi2,
      show -(Real.pi * Complex.I / 2) + Real.pi * Complex.I = Real.pi * Complex.I / 2 by ring,
      hpi2]
    have hprod : -Complex.I * (1 + Complex.I) = 1 - Complex.I := by
      calc -Complex.I * (1 + Complex.I) = -Complex.I - Complex.I ^ 2 := by ring
        _ = -Complex.I - (-1) := by rw [Complex.I_sq]
        _ = 1 - Complex.I := by ring
    rw [mul_assoc, hprod, inv_mul_cancel₀ h1i]
  · -- (1, 0)
    simp only [Fin.mk_zero, Fin.mk_one, bitVal_zero, bitVal_one, mul_zero, mul_one,
      sub_zero, add_zero, pow_zero]
    rw [sub_eq_add_neg, Complex.exp_add, hlog, hneg_pi2,
      show -(Real.pi * Complex.I / 2) + Real.pi * Complex.I = Real.pi * Complex.I / 2 by ring,
      hpi2]
    have hprod : -Complex.I * (1 + Complex.I) = 1 - Complex.I := by
      calc -Complex.I * (1 + Complex.I) = -Complex.I - Complex.I ^ 2 := by ring
        _ = -Complex.I - (-1) := by rw [Complex.I_sq]
        _ = 1 - Complex.I := by ring
    rw [mul_assoc, hprod, inv_mul_cancel₀ h1i]
  · -- (1, 1)
    simp only [Fin.mk_one, bitVal_one, mul_one, pow_one]
    rw [show -Complex.log (1 - Complex.I) - Real.pi * Complex.I / 2 -
        Real.pi * Complex.I / 2 =
        -Complex.log (1 - Complex.I) + -(Real.pi * Complex.I) by ring,
      Complex.exp_add, hlog, hneg_pi, h3pi2]
    have : (1 : ℂ) + -Complex.I = 1 - Complex.I := by ring
    rw [this]
    calc (1 - Complex.I)⁻¹ * -1 * (1 - Complex.I)
        = -((1 - Complex.I)⁻¹ * (1 - Complex.I)) := by ring
      _ = -1 := by rw [inv_mul_cancel₀ h1i]

/-- Exact evaluation of `volumeLawRBM L`:
`(-1)^(∑ r : Fin L, v_r * v_{L + r})`. -/
theorem volumeLawRBM_eval (L : ℕ) (v : Fin (2 * L) → Fin 2) :
    (volumeLawRBM L).eval v =
      (-1 : ℂ) ^ (∑ r : Fin L, (v ⟨r.val, by omega⟩ : ℕ) * (v ⟨L + r.val, by omega⟩ : ℕ)) := by
  rw [BinaryRBM.eval_eq_prod]
  have hvis :
      (volumeLawRBM L).scale + ∑ i : Fin (2 * L), (volumeLawRBM L).visBias i * bitVal (v i) =
      ∑ r : Fin L, (-Complex.log (1 - Complex.I)
        - (Real.pi * Complex.I / 2) * bitVal (v ⟨r.val, by omega⟩)
        - (Real.pi * Complex.I / 2) * bitVal (v ⟨L + r.val, by omega⟩)) := by
    simp only [volumeLawRBM]
    rw [sum_fin_two_mul]
    have hL : (L : ℂ) * (-Complex.log (1 - Complex.I)) =
        ∑ _r : Fin L, (-Complex.log (1 - Complex.I)) := by
      simp [nsmul_eq_mul]
    rw [hL, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun r _ => by ring
  have htheta : ∀ r : Fin L,
      (volumeLawRBM L).theta v r =
        -(Real.pi * Complex.I / 2)
          + (Real.pi * Complex.I) * bitVal (v ⟨r.val, by omega⟩)
          + (Real.pi * Complex.I) * bitVal (v ⟨L + r.val, by omega⟩) := by
    intro r
    simp only [BinaryRBM.theta, volumeLawRBM]
    rw [sum_fin_two_mul]
    rw [Finset.sum_eq_single r]
    · simp [add_assoc]
    · intro k _ hkr
      have hk : k.val ≠ r.val := fun h => hkr (Fin.ext h)
      have h1 : k.val ≠ L + r.val := by omega
      have h2 : L + k.val ≠ r.val := by omega
      simp [hk, h1, h2]
    · intro h; exact absurd (Finset.mem_univ r) h
  rw [hvis, Complex.exp_sum]
  simp_rw [htheta]
  rw [← Finset.prod_mul_distrib]
  have hfac : ∀ r : Fin L,
      Complex.exp (-Complex.log (1 - Complex.I)
        - (Real.pi * Complex.I / 2) * bitVal (v ⟨r.val, by omega⟩)
        - (Real.pi * Complex.I / 2) * bitVal (v ⟨L + r.val, by omega⟩)) *
      (1 + Complex.exp (-(Real.pi * Complex.I / 2)
        + (Real.pi * Complex.I) * bitVal (v ⟨r.val, by omega⟩)
        + (Real.pi * Complex.I) * bitVal (v ⟨L + r.val, by omega⟩))) =
      (-1 : ℂ) ^ ((v ⟨r.val, by omega⟩ : ℕ) * (v ⟨L + r.val, by omega⟩ : ℕ)) :=
    fun r => cz_single_factor _ _
  simp_rw [hfac, Finset.prod_pow_eq_pow_sum]

/-- Every hidden unit of `volumeLawRBM L` crosses the cut `leftHalf L`. -/
lemma volumeLawRBM_boundaryHidden_card (L : ℕ) :
    (boundaryHidden (volumeLawRBM L) (leftHalf L)).card = L := by
  have hall : boundaryHidden (volumeLawRBM L) (leftHalf L) = Finset.univ := by
    ext r
    simp only [mem_boundaryHidden, Finset.mem_univ, iff_true]
    have hpiI : (Real.pi : ℂ) * Complex.I ≠ 0 :=
      mul_ne_zero (Complex.ofReal_ne_zero.mpr Real.pi_ne_zero) Complex.I_ne_zero
    refine ⟨⟨⟨r.val, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, r.isLt⟩, ?_⟩,
            ⟨⟨L + r.val, by omega⟩, by simp [leftHalf], ?_⟩⟩
    · simp [volumeLawRBM, hpiI]
    · simp [volumeLawRBM, hpiI]
  rw [hall, Finset.card_univ, Fintype.card_fin]

/-- Walsh--Hadamard orthogonality of the bipartition matrix of `volumeLawRBM L`:
`M * Mᴴ = (2 ^ L) • 1`. -/
theorem volumeLawRBM_bipartition_mul_conjTranspose (L : ℕ) :
    bipartitionMatrix (leftHalf L) (volumeLawRBM L).eval *
      (bipartitionMatrix (leftHalf L) (volumeLawRBM L).eval)ᴴ =
      ((2 ^ L : ℕ) : ℂ) • (1 : Matrix _ _ ℂ) := by
  set M := bipartitionMatrix (leftHalf L) (volumeLawRBM L).eval
  ext vA vA'
  simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, Matrix.smul_apply, Matrix.one_apply,
    smul_eq_mul, mul_ite, mul_one, mul_zero]
  have hM : ∀ uA uB,
      M uA uB = ∏ r : Fin L,
        (-1 : ℂ) ^ ((uA (leftHalfEquiv L r) : ℕ) * (uB (rightHalfEquiv L r) : ℕ)) := by
    intro uA uB
    simp only [M, bipartitionMatrix, volumeLawRBM_eval, Finset.prod_pow_eq_pow_sum]
    congr 1
    refine Finset.sum_congr rfl fun r _ => ?_
    have hL : (⟨r.val, by omega⟩ : Fin (2 * L)) ∈ leftHalf L :=
      Finset.mem_filter.mpr ⟨Finset.mem_univ _, r.isLt⟩
    have hR : (⟨L + r.val, by omega⟩ : Fin (2 * L)) ∉ leftHalf L := by simp [leftHalf]
    simp only [joinConfig, hL, hR, ↓reduceDIte]
    rfl
  have hstar : ∀ uA uB, star (M uA uB) = M uA uB := by
    intro uA uB
    rw [hM, star_prod]
    refine Finset.prod_congr rfl fun r _ => by rw [star_pow, star_neg, star_one]
  simp_rw [hstar, hM, ← Finset.prod_mul_distrib]
  let e : (Fin L → Fin 2) ≃ (↥(leftHalf L)ᶜ → Fin 2) :=
    Equiv.arrowCongr (rightHalfEquiv L) (Equiv.refl (Fin 2))
  rw [← Fintype.sum_equiv e (fun b : Fin L → Fin 2 =>
      ∏ r : Fin L,
        (-1 : ℂ) ^ ((vA (leftHalfEquiv L r) : ℕ) * (b r : ℕ)) *
        (-1 : ℂ) ^ ((vA' (leftHalfEquiv L r) : ℕ) * (b r : ℕ))) _ (fun b => by
      refine Finset.prod_congr rfl fun r _ => ?_
      simp [e])]
  rw [← Fintype.prod_sum (fun (r : Fin L) (x : Fin 2) =>
      (-1 : ℂ) ^ ((vA (leftHalfEquiv L r) : ℕ) * (x : ℕ)) *
      (-1 : ℂ) ^ ((vA' (leftHalfEquiv L r) : ℕ) * (x : ℕ)))]
  have hbit : ∀ a a' : Fin 2,
      (∑ x : Fin 2,
        (-1 : ℂ) ^ ((a : ℕ) * (x : ℕ)) * (-1 : ℂ) ^ ((a' : ℕ) * (x : ℕ))) =
      if a = a' then (2 : ℂ) else 0 := by
    intro a a'
    rw [Fin.sum_univ_two]
    fin_cases a <;> fin_cases a' <;> norm_num
  simp_rw [hbit]
  by_cases heq : vA = vA'
  · subst heq
    simp
  · rw [ite_eq_right heq]
    have hex : ∃ i : ↥(leftHalf L), vA i ≠ vA' i := by
      by_contra h; push Not at h; exact heq (funext h)
    rcases hex with ⟨i, hi⟩
    refine Finset.prod_eq_zero (Finset.mem_univ ((leftHalfEquiv L).symm i)) ?_
    simp [hi]

/-- **Exact volume-law entanglement of `volumeLawRBM L`**: its bipartition matrix
across `leftHalf L` has full Schmidt rank `2 ^ L`, saturating `rbm_schmidtRank_le`. -/
theorem rbm_volumeLaw_schmidtRank (L : ℕ) :
    (bipartitionMatrix (leftHalf L) (volumeLawRBM L).eval).rank = 2 ^ L := by
  let M := bipartitionMatrix (leftHalf L) (volumeLawRBM L).eval
  have hMM : M * Mᴴ = ((2 ^ L : ℕ) : ℂ) • (1 : Matrix _ _ ℂ) :=
    volumeLawRBM_bipartition_mul_conjTranspose L
  have hc : ((2 ^ L : ℕ) : ℂ) ≠ 0 := by
    norm_cast
    exact pow_ne_zero L (by norm_num)
  have hcardA : Fintype.card (↥(leftHalf L) → Fin 2) = 2 ^ L := by
    rw [Fintype.card_fun, Fintype.card_fin, ← Fintype.card_congr (leftHalfEquiv L),
      Fintype.card_fin]
  have hcardB : Fintype.card (↥(leftHalf L)ᶜ → Fin 2) = 2 ^ L := by
    rw [Fintype.card_fun, Fintype.card_fin, ← Fintype.card_congr (rightHalfEquiv L),
      Fintype.card_fin]
  have hle : M.rank ≤ 2 ^ L := by
    rw [← hcardB]
    exact Matrix.rank_le_card_width M
  have hge : 2 ^ L ≤ M.rank := by
    calc
      2 ^ L = Fintype.card (↥(leftHalf L) → Fin 2) := hcardA.symm
      _ = (1 : Matrix (↥(leftHalf L) → Fin 2) (↥(leftHalf L) → Fin 2) ℂ).rank :=
        Matrix.rank_one.symm
      _ = (((2 ^ L : ℕ) : ℂ) • (1 : Matrix _ _ ℂ)).rank :=
        (Matrix.rank_smul_of_mem_nonZeroDivisors _ (mem_nonZeroDivisors_of_ne_zero hc)).symm
      _ = (M * Mᴴ).rank := by rw [hMM]
      _ ≤ M.rank := Matrix.rank_mul_le_left M Mᴴ
  exact le_antisymm hle hge

/-! ### Section 5: Periodic MPS Entanglement Upper Bound and RBM--MPS Separation -/

private lemma ofFn_joinConfig_leftHalf (L : ℕ)
    (vA : ↥(leftHalf L) → Fin 2) (vB : ↥(leftHalf L)ᶜ → Fin 2) :
    List.ofFn (joinConfig (leftHalf L) vA vB) =
      List.ofFn (fun r : Fin L => vA (leftHalfEquiv L r)) ++
      List.ofFn (fun r : Fin L => vB (rightHalfEquiv L r)) := by
  refine List.ext_getElem (by simp; omega) fun k hk1 hk2 => ?_
  have hk2L : k < 2 * L := by simpa using hk1
  rw [List.getElem_ofFn, List.getElem_append]
  simp only [List.length_ofFn, List.getElem_ofFn]
  split_ifs with hkL
  · have hmem : (⟨k, hk2L⟩ : Fin (2 * L)) ∈ leftHalf L :=
      Finset.mem_filter.mpr ⟨Finset.mem_univ _, hkL⟩
    simp only [joinConfig, hmem, ↓reduceDIte]
    rfl
  · have hnmem : (⟨k, hk2L⟩ : Fin (2 * L)) ∉ leftHalf L := by
      simp [leftHalf, hkL]
    simp only [joinConfig, hnmem, ↓reduceDIte]
    congr 1
    ext
    simp only [rightHalfEquiv, Equiv.coe_fn_mk]
    omega

/-- **Periodic MPS half-chain entanglement upper bound**: for every `L`, bond
dimension `D`, and periodic MPS tensor `T : MPSTensor 2 D`, the half-chain
Schmidt rank of `T.mpv` is at most `D ^ 2`. -/
theorem mps_schmidtRank_le (L D : ℕ) (T : MPSTensor 2 D) :
    (bipartitionMatrix (leftHalf L) (fun v => T.mpv v)).rank ≤ D ^ 2 := by
  let wA : (↥(leftHalf L) → Fin 2) → List (Fin 2) :=
    fun vA => List.ofFn (fun r : Fin L => vA (leftHalfEquiv L r))
  let wB : (↥(leftHalf L)ᶜ → Fin 2) → List (Fin 2) :=
    fun vB => List.ofFn (fun r : Fin L => vB (rightHalfEquiv L r))
  let φ : (Fin D × Fin D) → (↥(leftHalf L) → Fin 2) → ℂ :=
    fun p vA => Kraus.evalWord T (wA vA) p.1 p.2
  let χ : (Fin D × Fin D) → (↥(leftHalf L)ᶜ → Fin 2) → ℂ :=
    fun p vB => Kraus.evalWord T (wB vB) p.2 p.1
  have hfact : ∀ vA vB,
      bipartitionMatrix (leftHalf L) (fun v => T.mpv v) vA vB =
        ∑ p : Fin D × Fin D, φ p vA * χ p vB := by
    intro vA vB
    simp only [bipartitionMatrix, MPTensor.mpv_eq, MPTensor.coeff_eq,
      ofFn_joinConfig_leftHalf, Kraus.evalWord_append, Matrix.trace, Matrix.diag,
      Matrix.mul_apply, Fintype.sum_prod_type, φ, χ, wA, wB]
  have hrank := matrix_rank_le_of_sum_mul
    (bipartitionMatrix (leftHalf L) (fun v => T.mpv v)) φ χ hfact
  have hcard : Fintype.card (Fin D × Fin D) = D ^ 2 := by
    simp [Fintype.card_prod, sq]
  simpa [hcard] using hrank

private lemma matrix_rank_smul_le {α β : Type*} [Fintype β]
    (c : ℂ) (M : Matrix α β ℂ) : (c • M).rank ≤ M.rank := by
  by_cases hc : c = 0
  · subst hc
    simp
  · rw [Matrix.rank_smul_of_mem_nonZeroDivisors M (mem_nonZeroDivisors_of_ne_zero hc)]

/-- `volumeLawRBM L` cannot be represented (even up to an arbitrary global scalar
`c : ℂ`) by any periodic MPS of bond dimension `D` whenever `D ^ 2 < 2 ^ L`. -/
theorem volumeLawRBM_not_mps {L D : ℕ} (hDL : D ^ 2 < 2 ^ L)
    (T : MPSTensor 2 D) (c : ℂ) :
    ∃ v : Fin (2 * L) → Fin 2, (volumeLawRBM L).eval v ≠ c * T.mpv v := by
  by_contra h
  push Not at h
  have hmat : bipartitionMatrix (leftHalf L) (volumeLawRBM L).eval =
      c • bipartitionMatrix (leftHalf L) (fun v => T.mpv v) := by
    ext vA vB
    simp [bipartitionMatrix, h]
  have hrank_eq := rbm_volumeLaw_schmidtRank L
  have hrank_le : (bipartitionMatrix (leftHalf L) (volumeLawRBM L).eval).rank ≤ D ^ 2 := by
    rw [hmat]
    exact (matrix_rank_smul_le c _).trans (mps_schmidtRank_le L D T)
  omega

/-- **Unconditional RBM--MPS entanglement separation**: whenever `D ^ 2 < 2 ^ L`,
there exists a linear-size `BinaryRBM (2 * L) L` whose wavefunction is not equal
to `c * T.mpv` for any periodic MPS `T : MPSTensor 2 D` and any scalar `c : ℂ`. -/
theorem rbm_volumeLaw_exceeds_mps {L D : ℕ} (hDL : D ^ 2 < 2 ^ L) :
    ∃ rbm : BinaryRBM (2 * L) L,
      ∀ (T : MPSTensor 2 D) (c : ℂ),
        ∃ v : Fin (2 * L) → Fin 2, rbm.eval v ≠ c * T.mpv v :=
  ⟨volumeLawRBM L, fun T c => volumeLawRBM_not_mps hDL T c⟩

end RBM
end RigorousNN
