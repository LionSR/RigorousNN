/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TensorRNN

/-!
# An Area Law for Tensor-RNNs

For every `L ≥ 2` a tensor-RNN with memories in `ℂ²` on the `L × L` lattice has a state whose
entanglement entropy across every cut of the snake ordering between the first and the last row is
`L log 2` (`TensorRNN.tensorRNN_areaLaw`). This is the example in the Supplemental Material of Wu,
Rossi, Vicentini, and Carleo (2023, `arXiv:2206.12363`, [Wu2023]). The wave function is
`2^(-L (L - 1) / 2)` if the last row repeats the first one and `0` otherwise
(`TensorRNN.areaLawNet_amplitude`).
-/

open scoped BigOperators
open ConditionalMovement

namespace RigorousNN.Autoregressive.TensorRNN

/-! ### The area law -/

/-- The tensor-RNN with memories in `ℂ²` that is constructed in the Supplemental Material of the
source. The first row stores its spins, the next rows copy the memories down, and the last row
compares its spins with the stored ones. -/
def areaLawNet (L : ℕ) : TensorRNN L (Fin 2) where
  T t σ := fun s i j => if L * (L - 1) ≤ t ∧ t % L ≠ 0 ∧ s = 0 ∧ i = 0 ∧ j = σ then 1 else 0
  Mx := 0
  My t σ := fun s j =>
    if L * (L - 1) ≤ t then (if t % L = 0 ∧ s = 0 ∧ j = σ then 1 else 0)
    else if L ≤ t ∧ s = j then 1 else 0
  bias t σ := fun s => if t < L ∧ s = σ then 1 else 0
  η t := fun s => if t < L * (L - 1) ∨ s = 0 then 1 else 0
  w t _ := fun s => if t = L * L - 1 ∧ s = 0 then 1 else 0
  c t _ := if t = L * L - 1 then 0 else 1

variable {L : ℕ}

lemma areaLaw_T (t : ℕ) (σ s i j : Fin 2) : (areaLawNet L).T t σ s i j =
    if L * (L - 1) ≤ t ∧ t % L ≠ 0 ∧ s = 0 ∧ i = 0 ∧ j = σ then 1 else 0 := rfl

lemma areaLaw_Mx : (areaLawNet L).Mx = 0 := rfl

lemma areaLaw_My (t : ℕ) (σ s j : Fin 2) : (areaLawNet L).My t σ s j =
    if L * (L - 1) ≤ t then (if t % L = 0 ∧ s = 0 ∧ j = σ then 1 else 0)
    else if L ≤ t ∧ s = j then 1 else 0 := rfl

lemma areaLaw_bias (t : ℕ) (σ s : Fin 2) :
    (areaLawNet L).bias t σ s = if t < L ∧ s = σ then 1 else 0 := rfl

lemma areaLaw_η (t : ℕ) (s : Fin 2) :
    (areaLawNet L).η t s = if t < L * (L - 1) ∨ s = 0 then 1 else 0 := rfl

lemma areaLaw_w (t : ℕ) (σ s : Fin 2) :
    (areaLawNet L).w t σ s = if t = L * L - 1 ∧ s = 0 then 1 else 0 := rfl

lemma areaLaw_c (t : ℕ) (σ : Fin 2) :
    (areaLawNet L).c t σ = if t = L * L - 1 then 0 else 1 := rfl

/-- In all rows but the last the memory is a positive multiple of the basis vector of the spin in
the first row and the same column, and both spins have the same conditional probability. -/
lemma areaLawNet_memory (hL : 2 ≤ L) (v : ℕ → Fin 2) : ∀ t < L * (L - 1),
    (∃ r : ℝ, 0 < r ∧ ∀ s, (areaLawNet L).memory l2Scale v t s =
      if s = v (snakeColumn L t) then (r : ℂ) else 0) ∧
    ∃ r : ℝ, 0 < r ∧ ∀ σ, (areaLawNet L).weight l2Scale v t σ = r := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro ht
  by_cases h1 : t < L
  · have hraw : ∀ σ s, (areaLawNet L).raw l2Scale v t σ s = if s = σ then 1 else 0 := fun σ s => by
      simp [raw, update, areaLaw_T, areaLaw_Mx, areaLaw_My, areaLaw_bias, ht.not_ge, h1,
        h1.not_ge, Matrix.mulVec, dotProduct]
    have hcol : snakeColumn L t = t := by
      simp [snakeColumn, Nat.div_eq_of_lt h1, Nat.mod_eq_of_lt h1]
    have hN : l2Scale ((areaLawNet L).raw l2Scale v t) = √2 := by
      simp only [l2Scale, hraw, Fin.sum_univ_two]
      norm_num
    refine ⟨⟨1 / √2, by positivity, fun s => ?_⟩, 1, one_pos, fun σ => ?_⟩
    · simp only [memory_eq, hraw, hN, hcol]
      split_ifs <;> simp
    · simp only [weight, hraw, areaLaw_η, ht, true_or, ite_true, one_mul]
      fin_cases σ <;> simp
  · have hLt : L ≤ t := by omega
    have hup : t - 1 - 2 * (t % L) < t := by omega
    obtain ⟨⟨r, hr, hm⟩, -⟩ := ih _ hup (by omega)
    rw [snakeColumn_up (by omega) hLt] at hm
    have hraw : ∀ σ s, (areaLawNet L).raw l2Scale v t σ s =
        if s = v (snakeColumn L t) then (r : ℂ) else 0 := fun σ s => by
      have hu : (areaLawNet L).up l2Scale v t =
          (areaLawNet L).memory l2Scale v (t - 1 - 2 * (t % L)) := by
        rw [up, ite_eq_left ⟨by omega, hLt⟩]
      rw [raw, update, hu, ← hm]
      simp [areaLaw_T, areaLaw_Mx, areaLaw_My, areaLaw_bias, ht.not_ge, h1, hLt, Matrix.mulVec,
        dotProduct]
    have hsum : ∑ s : Fin 2, ‖(if s = v (snakeColumn L t) then (r : ℂ) else 0)‖ ^ 2 = r ^ 2 := by
      rw [Finset.sum_eq_single_of_mem (v (snakeColumn L t)) (Finset.mem_univ _)]
      · simp
      · intro s _ hs
        simp [hs]
    have hN : 0 < l2Scale ((areaLawNet L).raw l2Scale v t) := by
      simp only [l2Scale, hraw, hsum]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      positivity
    refine ⟨⟨r / l2Scale ((areaLawNet L).raw l2Scale v t), by positivity, fun s => ?_⟩,
      r ^ 2, by positivity, fun σ => ?_⟩
    · rw [memory_eq]
      simp only [hraw]
      split_ifs <;> simp
    · rw [← hsum]
      simp only [weight, hraw, areaLaw_η, ht, true_or, ite_true, one_mul]

/-- In the last row the memory records whether all spins so far agree with the first row. -/
lemma areaLawNet_lastRow (hL : 2 ≤ L) (v : ℕ → Fin 2) : ∀ r < L,
    let t := L * (L - 1) + r
    let good := ∀ q < r, v (L * (L - 1) + q) = v (snakeColumn L (L * (L - 1) + q))
    (∃ a : ℝ, 0 < a ∧ ∀ s, (areaLawNet L).memory l2Scale v t s =
      if s = 0 ∧ good ∧ v t = v (snakeColumn L t) then (a : ℂ) else 0) ∧
    ∃ a : ℝ, 0 < a ∧ ∀ σ, (areaLawNet L).weight l2Scale v t σ =
      if good ∧ σ = v (snakeColumn L t) then a else 0 := by
  intro r
  induction r with
  | zero => ?_
  | succ r ih => ?_
  all_goals
    intro hr t good
    have hLL : L ≤ L * (L - 1) := Nat.le_mul_of_pos_right _ (by omega)
    have hmod : t % L = _ := (Nat.mul_add_mod _ _ _).trans (Nat.mod_eq_of_lt hr)
    have hLt : L ≤ t := by omega
    have hge : L * (L - 1) ≤ t := by omega
    -- the memory above
    have hupt : t - 1 - 2 * (t % L) < L * (L - 1) := by omega
    obtain ⟨⟨b, hb, hm⟩, -⟩ := areaLawNet_memory hL v _ hupt
    rw [snakeColumn_up (by omega) hLt] at hm
    have hu : ∀ s, (areaLawNet L).up l2Scale v t s =
        if s = v (snakeColumn L t) then (b : ℂ) else 0 := fun s => by
      rw [up, ite_eq_left ⟨by omega, hLt⟩, hm]
    -- the update
    obtain ⟨a, ha, hraw⟩ : ∃ a : ℝ, 0 < a ∧ ∀ σ s, (areaLawNet L).raw l2Scale v t σ s =
        if s = 0 ∧ good ∧ σ = v (snakeColumn L t) then (a : ℂ) else 0 := by
      first
      | refine ⟨b, hb, fun σ s => ?_⟩
        have hgood : good := fun q hq => absurd hq (Nat.not_lt_zero q)
        simp only [raw, update, areaLaw_T, areaLaw_Mx, areaLaw_My, areaLaw_bias, hge, hmod,
          Matrix.mulVec, dotProduct, hu, hLt.not_gt,
          hgood, true_and, ite_true, ne_eq, not_true_eq_false, false_and, ite_false, zero_mul,
          Finset.sum_const_zero, zero_add, Pi.zero_apply, Matrix.zero_apply, add_zero]
        by_cases hs : s = 0 <;> simp [hs, eq_comm]
      | obtain ⟨⟨a, ha, hp⟩, -⟩ := ih (by omega)
        have hl : ∀ s, (areaLawNet L).left l2Scale v t s =
            if s = 0 ∧ good then (a : ℂ) else 0 := fun s => by
          rw [left, ite_eq_right (by omega), show t - 1 = L * (L - 1) + r by omega, hp]
          congr 1
          simp only [good, Nat.lt_succ_iff_lt_or_eq, or_imp, forall_and, forall_eq]
        refine ⟨a * b, by positivity, fun σ s => ?_⟩
        simp only [raw, update, areaLaw_T, areaLaw_Mx, areaLaw_My, areaLaw_bias, hge, hmod,
          Matrix.mulVec, dotProduct, hu, hl,
          hLt.not_gt, true_and, ite_true, ne_eq, Nat.succ_ne_zero, not_false_eq_true, false_and,
          ite_false, zero_mul, Finset.sum_const_zero, add_zero, Pi.zero_apply, Matrix.zero_apply]
        by_cases hs : s = 0 <;> by_cases hg : good <;>
          simp [hs, hg, ite_and, eq_comm]
    have hterm : ∀ σ s, ‖(areaLawNet L).raw l2Scale v t σ s‖ ^ 2 =
        if s = 0 ∧ good ∧ σ = v (snakeColumn L t) then a ^ 2 else 0 := fun σ s => by
      rw [hraw]
      split_ifs <;> simp
    have hw : ∀ σ, (areaLawNet L).weight l2Scale v t σ =
        if good ∧ σ = v (snakeColumn L t) then a ^ 2 else 0 := fun σ => by
      simp only [weight, hterm, areaLaw_η, hge.not_gt, false_or]
      simp [Fin.sum_univ_two]
    refine ⟨?_, a ^ 2, by positivity, hw⟩
    by_cases hg : good
    · have hN : l2Scale ((areaLawNet L).raw l2Scale v t) = a := by
        simp only [l2Scale, hterm, hg, true_and]
        rw [Finset.sum_eq_single_of_mem (v (snakeColumn L t)) (Finset.mem_univ _)]
        · simp [Real.sqrt_sq ha.le]
        · intro σ _ hσ
          simp [hσ]
      refine ⟨1, one_pos, fun s => ?_⟩
      rw [memory_eq]
      simp only [hN, hraw]
      split_ifs
      · rw [div_self (by exact_mod_cast ha.ne'), Complex.ofReal_one]
      · simp
    · refine ⟨1, one_pos, fun s => ?_⟩
      rw [memory_eq]
      simp [hraw, hg]

/-- The wave function of the network: the last row repeats the first one, and all such
configurations have the same amplitude. -/
theorem areaLawNet_amplitude (hL : 2 ≤ L) (v : ℕ → Fin 2) :
    (areaLawNet L).amplitude l2Scale (L * L) v = (√(1 / 2) : ℂ) ^ (L * (L - 1)) *
      ∏ r ∈ Finset.range L, if v (L * (L - 1) + r) = v (snakeColumn L (L * (L - 1) + r))
        then 1 else 0 := by
  have hLL : L * L = L * (L - 1) + L := by
    rw [← Nat.mul_succ]; congr 1; omega
  have hLL' : L ≤ L * (L - 1) := Nat.le_mul_of_pos_right _ (by omega)
  rw [amplitude, hLL, Finset.prod_range_add]
  congr 1
  · rw [← Finset.card_range (L * (L - 1)), ← Finset.prod_const, Finset.card_range]
    refine Finset.prod_congr rfl fun t ht => ?_
    have ht := Finset.mem_range.1 ht
    obtain ⟨-, r, hr, hw⟩ := areaLawNet_memory hL v t ht
    have hp : (areaLawNet L).phase l2Scale v t = 1 := by
      have h1 : t ≠ L * L - 1 := by omega
      simp [phase, areaLaw_w, areaLaw_c, h1]
    simp only [hw, hp, Complex.arg_one, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    rw [show r / (2 • r) = 1 / 2 by rw [two_nsmul]; field_simp; norm_num]
    simp
  · by_cases hall : ∀ r < L, v (L * (L - 1) + r) = v (snakeColumn L (L * (L - 1) + r))
    · refine Finset.prod_congr rfl fun r hr => ?_
      have hr := Finset.mem_range.1 hr
      have hgood : ∀ q < r, v (L * (L - 1) + q) = v (snakeColumn L (L * (L - 1) + q)) :=
        fun q hq => hall q (by omega)
      obtain ⟨⟨a, ha, hm⟩, b, hb, hw⟩ := areaLawNet_lastRow hL v r hr
      have hp : Complex.arg ((areaLawNet L).phase l2Scale v (L * (L - 1) + r)) = 0 := by
        by_cases h1 : L * (L - 1) + r = L * L - 1
        · have : (areaLawNet L).phase l2Scale v (L * (L - 1) + r) = (a : ℂ) := by
            have hm0 := hm 0
            rw [ite_eq_left ⟨rfl, hgood, hall r hr⟩] at hm0
            simp [phase, areaLaw_w, areaLaw_c, h1, ← hm0]
          rw [this, Complex.arg_ofReal_of_nonneg ha.le]
        · simp [phase, areaLaw_w, areaLaw_c, h1]
      simp only [hp, hw, hall r hr]
      rw [Finset.sum_eq_single_of_mem (v (snakeColumn L (L * (L - 1) + r))) (Finset.mem_univ _)
        fun σ _ hσ => by simp [hσ]]
      rw [ite_eq_left ⟨hgood, trivial⟩, ite_eq_left ⟨hgood, rfl⟩, div_self hb.ne']
      simp
    · push Not at hall
      obtain ⟨r, hr, hne⟩ := hall
      obtain ⟨-, b, hb, hw⟩ := areaLawNet_lastRow hL v r hr
      rw [Finset.prod_eq_zero (Finset.mem_range.2 hr), Finset.prod_eq_zero (Finset.mem_range.2 hr)]
      · simp [hne]
      · simp only [hw]
        simp [hne]

/-- The reduced density matrix of the first `k` of `n` spins. -/
noncomputable def reducedDensity {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) (k : ℕ) :
    Matrix ({t : Fin n // (t : ℕ) < k} → Fin 2) ({t : Fin n // (t : ℕ) < k} → Fin 2) ℂ :=
  fun a a' => ∑ b : {t : Fin n // ¬ (t : ℕ) < k} → Fin 2,
    ψ ((Equiv.piEquivPiSubtypeProd _ _).symm (a, b)) *
      star (ψ ((Equiv.piEquivPiSubtypeProd _ _).symm (a', b)))

/-- The entropy of a matrix with `ρ² = c ρ` and trace `1` is `-log c`. -/
lemma traceEntropy_of_sq {m : Type*} [Fintype m] [DecidableEq m] {ρ : Matrix m m ℂ}
    (hρ : ρ.IsHermitian) {c : ℝ} (h2 : ρ * ρ = (c : ℂ) • ρ) (h1 : ρ.trace = 1) :
    QuantumSSA.traceEntropy ρ = -Real.log c := by
  have hev : ∀ i, Real.negMulLog (hρ.eigenvalues i) = -Real.log c * hρ.eigenvalues i := fun i => by
    have h := hρ.mulVec_eigenvectorBasis i
    have h3 : hρ.eigenvalues i * hρ.eigenvalues i = c * hρ.eigenvalues i := by
      have h4 := congrArg (fun A : Matrix m m ℂ => A.mulVec ⇑(hρ.eigenvectorBasis i)) h2
      simp only [← Matrix.mulVec_mulVec, Matrix.smul_mulVec, h, Matrix.mulVec_smul] at h4
      obtain ⟨j, hj⟩ : ∃ j, hρ.eigenvectorBasis i j ≠ 0 := by
        by_contra! h0
        exact hρ.eigenvectorBasis.orthonormal.ne_zero i (PiLp.ext h0)
      have h5 := congrFun h4 j
      simp only [Pi.smul_apply, Complex.real_smul, smul_eq_mul, ← mul_assoc] at h5
      exact Complex.ofReal_injective (by simpa using mul_right_cancel₀ hj h5)
    rcases eq_or_ne (hρ.eigenvalues i) 0 with h0 | h0
    · simp [h0]
    · rw [mul_right_cancel₀ h0 h3, Real.negMulLog]
      ring
  have htr : ∑ i, hρ.eigenvalues i = 1 := by
    have := hρ.trace_eq_sum_eigenvalues
    rw [h1] at this
    exact Complex.ofReal_injective (by simpa using this.symm)
  rw [QuantumSSA.traceEntropy_spectral ρ hρ, Finset.sum_congr rfl fun i _ => hev i,
    ← Finset.mul_sum, htr, mul_one]

/-- A product over a subtype of `Fin n` with the factor `2` on an interval. -/
lemma prod_two_interval {n p q : ℕ} (hq : q ≤ n) (P : Fin n → Prop) [DecidablePred P]
    (hP : ∀ t : Fin n, p ≤ t → (t : ℕ) < q → P t) :
    ∏ t : {t : Fin n // P t}, (if p ≤ (t.1 : ℕ) ∧ (t.1 : ℕ) < q then (2 : ℂ) else 1) =
      2 ^ (q - p) := by
  have h1 := Fintype.prod_subtype_mul_prod_subtype P
    fun t : Fin n => if p ≤ (t : ℕ) ∧ (t : ℕ) < q then (2 : ℂ) else 1
  rw [Finset.prod_eq_one (s := (Finset.univ : Finset {t : Fin n // ¬ P t})) fun t _ =>
    ite_eq_right fun h => t.2 (hP t h.1 h.2), mul_one] at h1
  rw [h1, Fin.prod_univ_eq_prod_range (fun t => if p ≤ t ∧ t < q then (2 : ℂ) else 1) n,
    Finset.prod_ite, Finset.prod_const, Finset.prod_const_one, mul_one,
    show (Finset.range n).filter (fun t => p ≤ t ∧ t < q) = Finset.Ico p q by
      ext t; simp; omega, Nat.card_Ico]

/-- The entries of the reduced density matrix of the network: it is constant on the pairs of
configurations with the same first row. -/
lemma areaLawNet_reducedDensity (hL : 2 ≤ L) {k : ℕ} (hk : L ≤ k) (hk' : k ≤ L * (L - 1))
    (a a' : {t : Fin (L * L) // (t : ℕ) < k} → Fin 2) :
    reducedDensity (fun v => (areaLawNet L).amplitude l2Scale (L * L) (extend v)) k a a' =
      if ∀ t : {t : Fin (L * L) // (t : ℕ) < k}, (t.1 : ℕ) < L → a t = a' t
        then (1 / 2 : ℂ) ^ k else 0 := by
  have hLL : L * L = L * (L - 1) + L := by
    rw [← Nat.mul_succ]; congr 1; omega
  have hcolk : ∀ t, snakeColumn L t < k := fun t => (snakeColumn_lt (by omega) t).trans_le hk
  let col : {t : Fin (L * L) // ¬ (t : ℕ) < k} → {t : Fin (L * L) // (t : ℕ) < k} := fun t =>
    ⟨⟨snakeColumn L t.1, (hcolk _).trans_le (by omega)⟩, hcolk _⟩
  have hamp : ∀ (a : {t : Fin (L * L) // (t : ℕ) < k} → Fin 2) b,
      (areaLawNet L).amplitude l2Scale (L * L)
        (extend ((Equiv.piEquivPiSubtypeProd (fun t : Fin (L * L) => (t : ℕ) < k)
          fun _ => Fin 2).symm (a, b))) = (√(1 / 2) : ℂ) ^ (L * (L - 1)) *
        ∏ t : {t : Fin (L * L) // ¬ (t : ℕ) < k},
          if L * (L - 1) ≤ (t.1 : ℕ) ∧ b t ≠ a (col t) then 0 else 1 := fun a b => by
    set V := (Equiv.piEquivPiSubtypeProd (fun t : Fin (L * L) => (t : ℕ) < k)
      fun _ => Fin 2).symm (a, b) with hV
    have hVb : ∀ t : {t : Fin (L * L) // ¬ (t : ℕ) < k}, extend V t.1 = b t := fun t => by
      rw [extend_val, hV, Equiv.piEquivPiSubtypeProd_symm_apply]
      simp [t.2]
    have hVa : ∀ t : {t : Fin (L * L) // (t : ℕ) < k}, extend V t.1 = a t := fun t => by
      rw [extend_val, hV, Equiv.piEquivPiSubtypeProd_symm_apply]
      simp [t.2]
    rw [areaLawNet_amplitude hL]
    congr 1
    have h1 := Fintype.prod_subtype_mul_prod_subtype (fun t : Fin (L * L) => (t : ℕ) < k)
      fun t => if L * (L - 1) ≤ (t : ℕ) ∧ extend V t ≠ extend V (snakeColumn L t)
        then (0 : ℂ) else 1
    rw [Finset.prod_eq_one fun t _ => ite_eq_right fun h => by have := t.2; omega, one_mul] at h1
    have h2 : ∀ t : {t : Fin (L * L) // ¬ (t : ℕ) < k},
        extend V (snakeColumn L t.1) = a (col t) := fun t => hVa (col t)
    simp only [hVb, h2] at h1
    rw [h1, Fin.prod_univ_eq_prod_range
      (fun t => if L * (L - 1) ≤ t ∧ extend V t ≠ extend V (snakeColumn L t) then (0 : ℂ) else 1)
      (L * L)]
    generalize extend V = V'
    rw [hLL, Finset.prod_range_add, Finset.prod_eq_one fun t ht => ite_eq_right fun h => by
        have := Finset.mem_range.1 ht; omega, one_mul]
    refine Finset.prod_congr rfl fun r _ => ?_
    simp only [Nat.le_add_right, true_and, ne_eq, ite_not]
  have hq : (√(1 / 2) : ℂ) ^ (L * (L - 1)) * star ((√(1 / 2) : ℂ) ^ (L * (L - 1))) =
      (1 / 2) ^ (L * (L - 1)) := by
    rw [star_pow, ← mul_pow, Complex.star_def, Complex.conj_ofReal, ← Complex.ofReal_mul,
      Real.mul_self_sqrt (by norm_num)]
    norm_num
  have hsum : reducedDensity (fun v => (areaLawNet L).amplitude l2Scale (L * L) (extend v)) k a a' =
      (1 / 2) ^ (L * (L - 1)) * ∏ t : {t : Fin (L * L) // ¬ (t : ℕ) < k},
        if L * (L - 1) ≤ (t.1 : ℕ) then (if a (col t) = a' (col t) then (1 : ℂ) else 0) else 2 := by
    have h1 : ∀ t : {t : Fin (L * L) // ¬ (t : ℕ) < k},
        (if L * (L - 1) ≤ (t.1 : ℕ) then (if a (col t) = a' (col t) then (1 : ℂ) else 0) else 2) =
        ∑ s : Fin 2, (if L * (L - 1) ≤ (t.1 : ℕ) ∧ s ≠ a (col t) then 0 else 1) *
          (if L * (L - 1) ≤ (t.1 : ℕ) ∧ s ≠ a' (col t) then 0 else 1) := fun t => by
      by_cases h : L * (L - 1) ≤ (t.1 : ℕ)
      · simp only [h, true_and, ite_true, ne_eq, ite_not, mul_ite, mul_one, mul_zero,
          ← ite_and, Fin.sum_univ_two]
        generalize a (col t) = x
        generalize a' (col t) = y
        fin_cases x <;> fin_cases y <;> simp
      · simp [h]
    simp only [reducedDensity, hamp, star_mul']
    rw [Finset.prod_congr rfl fun t _ => h1 t, Fintype.prod_sum, ← hq, Finset.mul_sum]
    refine Finset.sum_congr rfl fun b _ => ?_
    have h2 : ∀ a' : {t : Fin (L * L) // (t : ℕ) < k} → Fin 2,
        star (∏ t : {t : Fin (L * L) // ¬ (t : ℕ) < k},
          if L * (L - 1) ≤ (t.1 : ℕ) ∧ b t ≠ a' (col t) then (0 : ℂ) else 1) =
        ∏ t : {t : Fin (L * L) // ¬ (t : ℕ) < k},
          if L * (L - 1) ≤ (t.1 : ℕ) ∧ b t ≠ a' (col t) then (0 : ℂ) else 1 := fun a' => by
      rw [star_prod]
      exact Finset.prod_congr rfl fun t _ => by split_ifs <;> simp
    rw [h2, Finset.prod_mul_distrib]
    ring
  rw [hsum]
  split_ifs with h
  · have h3 : ∀ t : {t : Fin (L * L) // ¬ (t : ℕ) < k},
        (if L * (L - 1) ≤ (t.1 : ℕ) then (if a (col t) = a' (col t) then (1 : ℂ) else 0) else 2) =
        if k ≤ (t.1 : ℕ) ∧ (t.1 : ℕ) < L * (L - 1) then 2 else 1 := fun t => by
      have ht := t.2
      rw [ite_eq_left (h (col t) (snakeColumn_lt (by omega) _))]
      split_ifs <;> first | rfl | omega
    rw [Finset.prod_congr rfl fun t _ => h3 t,
      prod_two_interval (by omega) _ fun t ht _ => not_lt.2 ht]
    obtain ⟨m, hm⟩ := Nat.exists_eq_add_of_le hk'
    rw [hm, Nat.add_sub_cancel_left, pow_add, mul_assoc, ← mul_pow]
    norm_num
  · push Not at h
    obtain ⟨x, hx, hne⟩ := h
    -- the site of the last row in the column of `x`
    obtain ⟨r, hr, hcol⟩ : ∃ r < L, snakeColumn L (L * (L - 1) + r) = (x.1 : ℕ) := by
      by_cases he : Even (L - 1)
      · exact ⟨x.1, hx, by rw [snakeColumn_mul_add _ hx, ite_eq_left he]⟩
      · refine ⟨L - 1 - x.1, by omega, ?_⟩
        rw [snakeColumn_mul_add _ (by omega), ite_eq_right he]
        omega
    refine mul_eq_zero_of_right _ (Finset.prod_eq_zero
      (Finset.mem_univ ⟨⟨L * (L - 1) + r, by omega⟩, not_lt.2 (by simp; omega)⟩) ?_)
    have h4 : col ⟨⟨L * (L - 1) + r, by omega⟩, not_lt.2 (by simp; omega)⟩ = x :=
      Subtype.ext (Fin.ext hcol)
    rw [h4]
    simp [hne]

/-- **The area law of the tensor-RNN** (Wu, Rossi, Vicentini, and Carleo 2023, Supplemental
Material). On the `L × L` lattice there is a tensor-RNN with memories in `ℂ²` whose wave function is
normalized, and the reduced density matrix of every region that consists of the first `k` sites of
the snake ordering, contains the first row, and does not meet the last one, has the entropy
`L log 2`. -/
theorem tensorRNN_areaLaw (hL : 2 ≤ L) : ∃ net : TensorRNN L (Fin 2), ∀ k, L ≤ k →
    k ≤ L * (L - 1) →
      let ρ := reducedDensity (fun v : Fin (L * L) → Fin 2 =>
        net.amplitude l2Scale (L * L) (extend v)) k
      ρ.IsHermitian ∧ ρ.trace = 1 ∧ QuantumSSA.traceEntropy ρ = L * Real.log 2 := by
  refine ⟨areaLawNet L, ?_⟩
  intro k hk hk' ρ
  have hkn : k ≤ L * L := hk'.trans (Nat.mul_le_mul_left _ (Nat.sub_le _ _))
  have hρ : ∀ a a', ρ a a' = if ∀ t : {t : Fin (L * L) // (t : ℕ) < k}, (t.1 : ℕ) < L → a t = a' t
      then (1 / 2 : ℂ) ^ k else 0 := areaLawNet_reducedDensity hL hk hk'
  have hherm : ρ.IsHermitian := by
    ext a a'
    rw [Matrix.conjTranspose_apply, hρ, hρ]
    simp only [eq_comm (a := a' _)]
    split_ifs <;> simp
  have htr : ρ.trace = 1 := by
    have h1 : ∀ a, ρ a a = (1 / 2 : ℂ) ^ k := fun a => by rw [hρ, ite_eq_left fun _ _ => rfl]
    have h2 : Fintype.card {t : Fin (L * L) // (t : ℕ) < k} = k := by
      rw [Fintype.card_subtype, Fin.card_filter_val_lt, min_eq_right hkn]
    simp only [Matrix.trace, Matrix.diag, h1, Finset.sum_const, Finset.card_univ, Fintype.card_fun,
      Fintype.card_fin, h2, nsmul_eq_mul]
    push_cast
    rw [← mul_pow]
    norm_num
  have hsq : ρ * ρ = (((1 / 2 : ℝ) ^ L : ℝ) : ℂ) • ρ := by
    ext a a'
    rw [Matrix.mul_apply, Matrix.smul_apply, hρ a a']
    have h1 : ∀ c, ρ a c * ρ c a' =
        (if ∀ t : {t : Fin (L * L) // (t : ℕ) < k}, (t.1 : ℕ) < L → a t = a' t
          then (1 / 2 : ℂ) ^ k * (1 / 2) ^ k else 0) *
        ∏ t : {t : Fin (L * L) // (t : ℕ) < k}, if (t.1 : ℕ) < L ∧ c t ≠ a t then 0 else 1 :=
        fun c => by
      rw [hρ, hρ]
      by_cases h : ∀ t : {t : Fin (L * L) // (t : ℕ) < k}, (t.1 : ℕ) < L → a t = c t
      · rw [ite_eq_left h, Finset.prod_eq_one fun t _ => ite_eq_right fun h' =>
          h'.2 (h t h'.1).symm, mul_one]
        have h2 : (∀ t : {t : Fin (L * L) // (t : ℕ) < k}, (t.1 : ℕ) < L → c t = a' t) ↔
            ∀ t : {t : Fin (L * L) // (t : ℕ) < k}, (t.1 : ℕ) < L → a t = a' t :=
          forall₂_congr fun t ht => by rw [h t ht]
        simp only [h2, mul_ite, mul_zero]
      · rw [ite_eq_right h, zero_mul]
        push Not at h
        obtain ⟨t, ht, hne⟩ := h
        symm
        refine mul_eq_zero_of_right _ ?_
        refine Finset.prod_eq_zero (Finset.mem_univ t) ?_
        rw [ite_eq_left ⟨ht, hne.symm⟩]
    have h3 : ∑ c : {t : Fin (L * L) // (t : ℕ) < k} → Fin 2,
        ∏ t, (if (t.1 : ℕ) < L ∧ c t ≠ a t then (0 : ℂ) else 1) = 2 ^ (k - L) := by
      rw [← prod_two_interval hkn (fun t : Fin (L * L) => (t : ℕ) < k) fun t _ ht => ht,
        ← Fintype.prod_sum fun (t : {t : Fin (L * L) // (t : ℕ) < k}) (s : Fin 2) =>
          if (t.1 : ℕ) < L ∧ s ≠ a t then (0 : ℂ) else 1]
      refine Finset.prod_congr rfl fun t _ => ?_
      have ht := t.2
      by_cases h : (t.1 : ℕ) < L
      · simp [h, h.not_ge]
      · simp [h, not_lt.1 h, ht]
    rw [Finset.sum_congr rfl fun c _ => h1 c, ← Finset.mul_sum, h3]
    split_ifs
    · obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hk
      rw [Nat.add_sub_cancel_left, smul_eq_mul]
      push_cast
      rw [pow_add]
      have : (1 / 2 : ℂ) ^ m * 2 ^ m = 1 := by rw [← mul_pow]; norm_num
      linear_combination (1 / 2 : ℂ) ^ L * (1 / 2 : ℂ) ^ L * (1 / 2 : ℂ) ^ m * this
    · simp
  refine ⟨hherm, htr, ?_⟩
  rw [traceEntropy_of_sq hherm hsq htr, Real.log_pow, one_div, Real.log_inv]
  ring

end RigorousNN.Autoregressive.TensorRNN
