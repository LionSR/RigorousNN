/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.SBS.EPS
import RigorousNN.SBS.SBS
import RigorousNN.SBS.Jastrow
import RigorousNN.DBM.TensorNetworks
import RigorousNN.Stabilizer.Hypergraph

/-!
# Arbitrary Jastrow RBMs and Unified EPS / SBS-to-DBM Ansatz Hierarchy

Building on Glasser, Pancotti, August, Rodríguez, and Cirac (PRX 2018,
`arXiv:1710.04045`) and Gao & Duan (Nat. Commun. 2017, `arXiv:1701.05039`),
this file establishes:

1. **Arbitrary Jastrow wavefunctions (dropping nonvanishing)**:
   * `twoSpin_exact_rbm` — every two-spin factor `F : Fin 2 → Fin 2 → ℂ`
     (with arbitrary zeros) is realized identically by a `SpinRBM 2 m` with
     `m ≤ 2` hidden units.
   * `jastrow_exact_rbm` — every Jastrow wavefunction on `n` qubits (with
     arbitrary zeros) is realized identically by a `SpinRBM n m` with
     `m ≤ 2 * n.choose 2` hidden units.
   * `jastrow_approx_rbm` — every Jastrow wavefunction on `n` qubits (with
     arbitrary zeros) is approximated arbitrarily closely in both `ℓ^∞` and
     `ℓ^2` norms by a `SpinRBM n (n.choose 2)` using only `n.choose 2` hidden
     units.
2. **Unified Ansatz Hierarchy into Deep Boltzmann Machines**:
   * `eps_to_dbm` — every Entangled Plaquette State `eps` on `n` qubits with
     `P` plaquettes is realized identically by a two-hidden-layer DBM with
     `∑ p, 4 * 2 ^ (eps.plaquette p).card` hidden units and `P` deep units.
   * `bondString_to_dbm` & `sbs_to_dbm` — every multi-string String-Bond State
     on `n` qubits (with nonempty strings of bond dimension `D r ≤ 2 ^ k r`) is
     realized identically by a two-hidden-layer DBM with
     `∑ r, 8 * (sbs.strings r).len * (2 ^ k r) ^ 2` hidden units and
     `∑ r, (sbs.strings r).len * (k r + 1)` deep units.
-/

open scoped BigOperators

namespace RigorousNN
namespace SBS

open RigorousNN.RBM
open RigorousNN.DBM

/-! ### Exact and approximate RBMs for arbitrary Jastrow wavefunctions -/

private lemma exp_pi_I_div_two : Complex.exp (Real.pi * Complex.I / 2) = Complex.I := by
  rw [show Real.pi * Complex.I / 2 = (Real.pi / 2 : ℂ) * Complex.I by ring,
    Complex.exp_mul_I]
  simp [Complex.cos_pi_div_two, Complex.sin_pi_div_two]

private lemma exp_neg_pi_I_div_two :
    Complex.exp (-(Real.pi * Complex.I / 2)) = -Complex.I := by
  rw [Complex.exp_neg, exp_pi_I_div_two, Complex.inv_I]

private lemma cosh_pi_I_div_two : Complex.cosh (Real.pi * Complex.I / 2) = 0 := by
  rw [Complex.cosh, exp_pi_I_div_two, exp_neg_pi_I_div_two]
  ring

private lemma cosh_neg_pi_I_div_two : Complex.cosh (-(Real.pi * Complex.I / 2)) = 0 := by
  rw [Complex.cosh_neg, cosh_pi_I_div_two]

/-- A `1`-hidden-unit spin RBM realizing the identically zero wavefunction. -/
noncomputable def zeroSpinRBM (n : ℕ) : SpinRBM n 1 where
  scale := 0
  visBias := 0
  hidBias := fun _ => Real.pi * Complex.I / 2
  weights := 0

lemma zeroSpinRBM_eval (n : ℕ) (v : Fin n → Fin 2) :
    (zeroSpinRBM n).eval v = 0 := by
  rw [SpinRBM.eval_eq_prod]
  simp [zeroSpinRBM, SpinRBM.theta, cosh_pi_I_div_two]

/-- If `x a b = (t + p s a + q s b) / 4` satisfies `|x| ≤ 1`, with equality exactly at the zeros of
`F`, where `s = ∓ 1`, then `F` is an RBM: one hidden unit gives `2 cos (π x / 2)`, which has the
zeros of `F`, and the quotient has no zeros. -/
private lemma exists_rbm_of_zeros (F : Fin 2 → Fin 2 → ℂ) (t p q : ℤ)
    (h : ∀ a b : Fin 2, |t + p * ![-1, 1] a + q * ![-1, 1] b| ≤ 4 ∧
      (|t + p * ![-1, 1] a + q * ![-1, 1] b| = 4 ↔ F a b = 0)) :
    ∃ rbm : SpinRBM 2 2, ∀ a b : Fin 2, rbm.eval ![a, b] = F a b := by
  let x : Fin 2 → Fin 2 → ℤ := fun a b => t + p * ![-1, 1] a + q * ![-1, 1] b
  let g : SpinRBM 2 1 :=
    { scale := 0
      visBias := 0
      hidBias := fun _ => Real.pi / 8 * t * Complex.I
      weights := fun _ => ![Real.pi / 8 * p * Complex.I, Real.pi / 8 * q * Complex.I] }
  have hg : ∀ a b, g.eval ![a, b] = ((2 * Real.cos (Real.pi / 8 * x a b) : ℝ) : ℂ) := by
    intro a b
    have hs : ∀ a : Fin 2, spinVal a = ((![-1, 1] a : ℤ) : ℂ) := fun a => by
      fin_cases a <;> simp
    rw [SpinRBM.eval_eq_prod]
    simp only [g, SpinRBM.theta, Fin.prod_univ_one, Fin.sum_univ_two, Pi.zero_apply, zero_mul,
      Finset.sum_const_zero, add_zero, Complex.exp_zero, one_mul, Matrix.cons_val_zero,
      Matrix.cons_val_one, hs]
    push_cast
    rw [← Complex.cosh_mul_I]
    congr 2
    simp only [x]
    push_cast
    ring
  have hg0 : ∀ a b, g.eval ![a, b] = 0 ↔ F a b = 0 := by
    intro a b
    have hx := h a b
    change |x a b| ≤ 4 ∧ (|x a b| = 4 ↔ _) at hx
    rw [hg, ← hx.2, Complex.ofReal_eq_zero, mul_eq_zero_iff_left two_ne_zero, ← Real.cos_abs,
      abs_mul, abs_of_pos (by positivity : 0 < Real.pi / 8), ← Int.cast_abs]
    refine ⟨fun h0 => le_antisymm hx.1 (not_lt.1 fun hlt => ?_), fun h4 => ?_⟩
    · have h1 : ((|x a b| : ℤ) : ℝ) < 4 := by exact_mod_cast hlt
      have h2 : (0 : ℝ) ≤ (|x a b| : ℤ) := by exact_mod_cast abs_nonneg _
      refine (Real.cos_pos_of_mem_Ioo ⟨?_, ?_⟩).ne' h0 <;> nlinarith [Real.pi_pos]
    · rw [h4, show Real.pi / 8 * ((4 : ℤ) : ℝ) = Real.pi / 2 by push_cast; ring,
        Real.cos_pi_div_two]
  obtain ⟨r, hr⟩ := twoSpin_nonvanishing_rbm
    (fun a b => if F a b = 0 then 1 else F a b / g.eval ![a, b]) fun a b => by
      split_ifs with h0
      · exact one_ne_zero
      · exact div_ne_zero h0 (mt (hg0 a b).1 h0)
  refine ⟨g.mul r, fun a b => ?_⟩
  rw [SpinRBM.eval_mul, hr ![a, b]]
  change _ * (if F a b = 0 then 1 else F a b / g.eval ![a, b]) = _
  split_ifs with h0
  · rw [(hg0 a b).2 h0, h0, zero_mul]
  · exact mul_div_cancel₀ _ (mt (hg0 a b).1 h0)

/-- A set of at most two points of the square is the set where some `|t ± p ± q| ≤ 4` is an
equality; every other set has at most one point in its complement. -/
private lemma exists_affine_of_zeros : ∀ Z : Fin 2 → Fin 2 → Bool,
    (∃ a₀ b₀, ∀ a b, ¬ (a = a₀ ∧ b = b₀) → Z a b = true) ∨
      ∃ t : Fin 2, ∃ p q : Fin 5, ∀ a b : Fin 2,
        |2 * (t : ℤ) + ((p : ℤ) - 2) * ![-1, 1] a + ((q : ℤ) - 2) * ![-1, 1] b| ≤ 4 ∧
        (|2 * (t : ℤ) + ((p : ℤ) - 2) * ![-1, 1] a + ((q : ℤ) - 2) * ![-1, 1] b| = 4 ↔
          Z a b = true) := by
  decide

private noncomputable def singlePointNonzeroSpinRBM (u₀ u₁ : Fin 2) (c : ℂ) : SpinRBM 2 2 where
  scale := Complex.log (c / 4)
  visBias := 0
  hidBias := ![-(Real.pi * Complex.I / 4) * spinVal u₀, -(Real.pi * Complex.I / 4) * spinVal u₁]
  weights := ![![Real.pi * Complex.I / 4, 0], ![0, Real.pi * Complex.I / 4]]

private lemma threeZeros_spinRBM (F : Fin 2 → Fin 2 → ℂ) (u₀ u₁ : Fin 2)
    (hc : F u₀ u₁ ≠ 0) (h0 : ∀ a b : Fin 2, ¬ (a = u₀ ∧ b = u₁) → F a b = 0) :
    ∃ rbm : SpinRBM 2 2, ∀ a b : Fin 2, rbm.eval ![a, b] = F a b := by
  refine ⟨singlePointNonzeroSpinRBM u₀ u₁ (F u₀ u₁), fun a b => ?_⟩
  rw [SpinRBM.eval_eq_prod]
  simp only [singlePointNonzeroSpinRBM, SpinRBM.theta, Fin.prod_univ_two, Fin.sum_univ_two,
    Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero, zero_add,
    Matrix.cons_val_zero, Matrix.cons_val_one]
  have h4 : F u₀ u₁ / 4 ≠ 0 := div_ne_zero hc (by norm_num)
  rw [Complex.exp_log h4]
  have hfac : ∀ u x : Fin 2,
      2 * Complex.cosh (-(Real.pi * Complex.I / 4) * spinVal u +
        Real.pi * Complex.I / 4 * spinVal x) =
      if x = u then 2 else 0 := by
    intro u x
    fin_cases u <;> fin_cases x <;> simp only [Fin.mk_zero, Fin.mk_one, Fin.reduceEq, ↓reduceIte,
      spinVal_zero, spinVal_one]
    · rw [show -(Real.pi * Complex.I / 4) * -1 + Real.pi * Complex.I / 4 * -1 = 0 by ring,
        Complex.cosh_zero]; ring
    · rw [show -(Real.pi * Complex.I / 4) * -1 + Real.pi * Complex.I / 4 * 1 =
        Real.pi * Complex.I / 2 by ring, cosh_pi_I_div_two]; ring
    · rw [show -(Real.pi * Complex.I / 4) * 1 + Real.pi * Complex.I / 4 * -1 =
        -(Real.pi * Complex.I / 2) by ring, cosh_neg_pi_I_div_two]; ring
    · rw [show -(Real.pi * Complex.I / 4) * 1 + Real.pi * Complex.I / 4 * 1 = 0 by ring,
        Complex.cosh_zero]; ring
  rw [hfac u₀ a, hfac u₁ b]
  by_cases h : a = u₀ ∧ b = u₁
  · rcases h with ⟨rfl, rfl⟩
    simp only [↓reduceIte]
    ring
  · rw [h0 a b h]
    by_cases ha : a = u₀
    · have hb : b ≠ u₁ := fun hb => h ⟨ha, hb⟩
      simp [ha, hb]
    · simp [ha]

/-- **Exact two-spin RBM theorem (dropping nonvanishing)**: every complex two-spin
factor `F : Fin 2 → Fin 2 → ℂ` (even with arbitrary zeros) is realized identically
by a spin RBM with at most `2` hidden units. -/
theorem twoSpin_exact_rbm (F : Fin 2 → Fin 2 → ℂ) :
    ∃ (m : ℕ) (rbm : SpinRBM 2 m), m ≤ 2 ∧ ∀ a b : Fin 2, rbm.eval ![a, b] = F a b := by
  classical
  rcases exists_affine_of_zeros fun a b => decide (F a b = 0) with
    ⟨a₀, b₀, h⟩ | ⟨t, p, q, h⟩
  · simp only [decide_eq_true_eq] at h
    by_cases h0 : F a₀ b₀ = 0
    · refine ⟨1, zeroSpinRBM 2, one_le_two, fun a b => ?_⟩
      rw [zeroSpinRBM_eval]
      by_cases hab : a = a₀ ∧ b = b₀
      · rw [hab.1, hab.2, h0]
      · rw [h a b hab]
    · obtain ⟨rbm, hrbm⟩ := threeZeros_spinRBM F a₀ b₀ h0 h
      exact ⟨2, rbm, le_rfl, hrbm⟩
  · simp only [decide_eq_true_eq] at h
    obtain ⟨rbm, hrbm⟩ := exists_rbm_of_zeros F _ _ _ h
    exact ⟨2, rbm, le_rfl, hrbm⟩

/-- **Exact RBM representation of arbitrary Jastrow wavefunctions (dropping
nonvanishing)**: every Jastrow wavefunction `∏_{i < j} F i j (v i) (v j)` on
`n` qubits (with arbitrary vanishing entries) is realized identically by a spin
RBM with at most `2 * n.choose 2` hidden units. -/
theorem jastrow_exact_rbm {n : ℕ} (F : Fin n → Fin n → Fin 2 → Fin 2 → ℂ) :
    ∃ (m : ℕ) (rbm : SpinRBM n m),
      m ≤ 2 * n.choose 2 ∧
        ∀ v : Fin n → Fin 2,
          rbm.eval v =
            ∏ i : Fin n, ∏ j ∈ Finset.univ.filter (fun j => i < j), F i j (v i) (v j) := by
  obtain ⟨m, r, hm, hr⟩ := SpinRBM.exists_finset_prod_le (k := 2)
    ((Finset.univ ×ˢ Finset.univ).filter fun p : Fin n × Fin n => p.1 < p.2)
    (fun p v => F p.1 p.2 (v p.1) (v p.2)) fun p _ => by
      obtain ⟨m, r, hm, hr⟩ := twoSpin_exact_rbm (F p.1 p.2)
      exact ⟨m, r.comap ![p.1, p.2], hm, fun v => by
        rw [SpinRBM.eval_comap, ← hr]; congr 1; ext i; fin_cases i <;> rfl⟩
  rw [orderedPairs_card] at hm
  exact ⟨m, r, hm, fun v => (hr v).trans (prod_orderedPairs fun i j => F i j (v i) (v j))⟩

private lemma continuous_finset_prod_complex {ι : Type*} (s : Finset ι)
    (f : ι → ℝ → ℂ) (hf : ∀ i ∈ s, Continuous (f i)) :
    Continuous (fun x : ℝ => ∏ i ∈ s, f i x) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using continuous_const
  | @insert a s ha ih =>
    have hcont : (fun x : ℝ => ∏ i ∈ insert a s, f i x) =
        fun x : ℝ => f a x * ∏ i ∈ s, f i x := by
      funext x; exact Finset.prod_insert ha
    rw [hcont]
    exact (hf a (Finset.mem_insert_self a s)).mul
      (ih fun i hi => hf i (Finset.mem_insert_of_mem hi))

/-- **Approximate RBM representation of arbitrary Jastrow wavefunctions**:
every Jastrow wavefunction on `n` qubits (with arbitrary vanishing entries) is
approximated to within any `ε > 0` in both `ℓ^∞` and `ℓ^2` norms by a spin RBM
with only `n.choose 2` hidden units. -/
theorem jastrow_approx_rbm {n : ℕ} (F : Fin n → Fin n → Fin 2 → Fin 2 → ℂ)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ rbm : SpinRBM n (n.choose 2),
      (∀ v : Fin n → Fin 2, ‖rbm.eval v - jastrowWavefunction F v‖ < ε) ∧
      Real.sqrt (∑ v : Fin n → Fin 2, ‖rbm.eval v - jastrowWavefunction F v‖ ^ 2) < ε := by
  let Fδ : ℝ → Fin n → Fin n → Fin 2 → Fin 2 → ℂ := fun δ i j a b =>
    if F i j a b = 0 then (δ : ℂ) else F i j a b
  have hF0 : Fδ 0 = F := by
    funext i j a b
    by_cases h : F i j a b = 0 <;> simp [Fδ, h]
  have hcont : Continuous (fun (δ : ℝ) (v : Fin n → Fin 2) => jastrowWavefunction (Fδ δ) v) := by
    refine continuous_pi fun v =>
      continuous_finset_prod_complex _ _ fun i _ =>
        continuous_finset_prod_complex _ _ fun j _ => ?_
    by_cases h : F i j (v i) (v j) = 0
    · simpa [Fδ, h] using Complex.continuous_ofReal
    · simpa [Fδ, h] using continuous_const
  have h2pos : (0 : ℝ) < (2 : ℝ) ^ n := by positivity
  let r : ℝ := ε / (2 : ℝ) ^ n
  have hr : 0 < r := div_pos hε h2pos
  rcases Metric.continuousAt_iff.mp (hcont.continuousAt (x := (0 : ℝ))) r hr with
    ⟨δ₀, hδ₀, hball⟩
  let δ : ℝ := δ₀ / 2
  have hδ_pos : 0 < δ := half_pos hδ₀
  have hδ_lt : dist δ 0 < δ₀ := by
    rw [Real.dist_eq, sub_zero, abs_of_pos hδ_pos]
    dsimp [δ]; linarith
  have hdist : dist (fun v => jastrowWavefunction (Fδ δ) v)
      (fun v => jastrowWavefunction F v) < r := by
    simpa [hF0] using hball hδ_lt
  have hpt : ∀ v : Fin n → Fin 2,
      ‖jastrowWavefunction (Fδ δ) v - jastrowWavefunction F v‖ < r := by
    intro v
    have hv := (dist_pi_lt_iff hr).mp hdist v
    simpa [dist_eq_norm] using hv
  have hFδ_nz : ∀ i j : Fin n, i < j → ∀ a b : Fin 2, Fδ δ i j a b ≠ 0 := by
    intro i j _ a b
    by_cases h : F i j a b = 0
    · simp [Fδ, h, ne_of_gt hδ_pos]
    · simp [Fδ, h]
  rcases jastrow_nonvanishing_rbm (Fδ δ) hFδ_nz with ⟨rbm, hrbm⟩
  refine ⟨rbm, ?_, ?_⟩
  · intro v
    rw [hrbm v]
    have h1 : (1 : ℝ) ≤ (2 : ℝ) ^ n := one_le_pow₀ (by norm_num)
    have hr_le : r ≤ ε := div_le_self (le_of_lt hε) h1
    exact lt_of_lt_of_le (hpt v) hr_le
  · have hsum_lt :
        (∑ v : Fin n → Fin 2, ‖rbm.eval v - jastrowWavefunction F v‖ ^ 2) <
          ∑ _v : Fin n → Fin 2, r ^ 2 := by
      refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun v _ => ?_
      rw [hrbm v]
      have hnn : 0 ≤ ‖jastrowWavefunction (Fδ δ) v - jastrowWavefunction F v‖ := norm_nonneg _
      nlinarith [hpt v]
    have hcard : (∑ _v : Fin n → Fin 2, r ^ 2) = (2 : ℝ) ^ n * r ^ 2 := by
      simp [Finset.sum_const, Fintype.card_fin]
    have hr_sq_le : (2 : ℝ) ^ n * r ^ 2 ≤ ε ^ 2 := by
      have h1 : (1 : ℝ) ≤ (2 : ℝ) ^ n := one_le_pow₀ (by norm_num)
      have h2ne : (2 : ℝ) ^ n ≠ 0 := ne_of_gt h2pos
      have heq : (2 : ℝ) ^ n * r ^ 2 = ε ^ 2 / (2 : ℝ) ^ n := by
        dsimp [r]; field_simp [h2ne]
      rw [heq]
      exact div_le_self (sq_nonneg ε) h1
    have hlt_eps_sq : (∑ v : Fin n → Fin 2, ‖rbm.eval v - jastrowWavefunction F v‖ ^ 2) < ε ^ 2 :=
      lt_of_lt_of_le (hcard ▸ hsum_lt) hr_sq_le
    calc
      Real.sqrt (∑ v : Fin n → Fin 2, ‖rbm.eval v - jastrowWavefunction F v‖ ^ 2)
          < Real.sqrt (ε ^ 2) := Real.sqrt_lt_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
            hlt_eps_sq
      _ = ε := Real.sqrt_sq (le_of_lt hε)

/-! ### Unified Ansatz Hierarchy: Exact EPS-to-DBM and SBS-to-DBM Embeddings -/

private def deepBM_castDeep {n m₁ m₂ m₂' : ℕ} (h : m₂ = m₂')
    (dbm : DeepBM n m₁ m₂) : DeepBM n m₁ m₂' :=
  h ▸ dbm

private lemma deepBM_castDeep_eval {n m₁ m₂ m₂' : ℕ} (h : m₂ = m₂')
    (dbm : DeepBM n m₁ m₂) (v : Fin n → Fin 2) :
    (deepBM_castDeep h dbm).eval v = dbm.eval v := by
  subst h; rfl

/-- **Exact EPS-to-DBM Theorem**: every Entangled Plaquette State `eps` on `n`
qubits with `P` plaquettes is realized identically by a two-hidden-layer DBM
with `∑ p, 4 * 2 ^ (eps.plaquette p).card` hidden units and `P` deep units. -/
theorem eps_to_dbm {n P : ℕ} (eps : EntangledPlaquetteState n P) :
    ∃ dbm : DeepBM n (∑ p : Fin P, 4 * 2 ^ (eps.plaquette p).card) P,
      ∀ v : Fin n → Fin 2, dbm.eval v = eps.eval v := by
  classical
  let c : Fin P → ℕ := fun p => (eps.plaquette p).card
  let eP : (p : Fin P) → {i : Fin n // i ∈ eps.plaquette p} ≃ Fin (c p) := fun p =>
    (Fintype.equivFin _).trans (finCongr (Fintype.card_coe (eps.plaquette p)))
  let port : (p : Fin P) → Fin (c p) → Fin n ⊕ Fin 0 := fun p q =>
    Sum.inl ((eP p).symm q).1
  let T : (p : Fin P) → (Fin (c p) → Fin 2) → ℂ := fun p x =>
    eps.coeff p (fun i => x (eP p i))
  rcases factorGraph_to_dbm c port T with ⟨dbm, hdbm⟩
  have hP : 0 + P = P := zero_add P
  refine ⟨deepBM_castDeep hP dbm, fun v => ?_⟩
  rw [deepBM_castDeep_eval hP, hdbm v, Fintype.sum_unique]
  unfold EntangledPlaquetteState.eval
  refine Finset.prod_congr rfl fun p _ => ?_
  simp only [T, port, Sum.elim_inl, Equiv.symm_apply_apply]

/-- **Single-String-to-DBM Theorem**: every nonempty `BondString` on `n` qubits
with bond dimension `D ≤ 2 ^ k` is realized identically by a two-hidden-layer
DBM with `8 * str.len * (2 ^ k) ^ 2` hidden units and `str.len * (k + 1)` deep
units. -/
theorem bondString_to_dbm {n k : ℕ} (str : BondString n 2)
    (hlen : 1 ≤ str.len) (hD : str.bondDim ≤ 2 ^ k) :
    ∃ dbm : DeepBM n (8 * str.len * (2 ^ k) ^ 2) (str.len * (k + 1)),
      ∀ v : Fin n → Fin 2, dbm.eval v = str.eval v := by
  obtain ⟨dbm, hdbm⟩ := matrixProductTrace_to_dbm hlen hD str.sites str.tensor
  exact ⟨dbm, fun v => by rw [hdbm v, BondString.eval, MPSTensor.evalWord_ofFn_eq_prod]⟩

/-- **Exact Multi-String SBS-to-DBM Theorem**: every String-Bond State on `n`
qubits with `M` nonempty strings (`len r ≥ 1`) of bond dimensions
`D r ≤ 2 ^ k r` is realized identically by a two-hidden-layer DBM with
`∑ r, 8 * (sbs.strings r).len * (2 ^ k r) ^ 2` hidden units and
`∑ r, (sbs.strings r).len * (k r + 1)` deep units. -/
theorem sbs_to_dbm {n M : ℕ} (sbs : StringBondState n 2 M) (k : Fin M → ℕ)
    (hlen : ∀ r : Fin M, 1 ≤ (sbs.strings r).len)
    (hD : ∀ r : Fin M, (sbs.strings r).bondDim ≤ 2 ^ k r) :
    ∃ dbm : DeepBM n
        (∑ r : Fin M, 8 * (sbs.strings r).len * (2 ^ k r) ^ 2)
        (∑ r : Fin M, (sbs.strings r).len * (k r + 1)),
      ∀ v : Fin n → Fin 2, dbm.eval v = sbs.eval v := by
  induction M with
  | zero =>
    refine ⟨DeepBM.one n, fun v => ?_⟩
    simp only [StringBondState.eval, Finset.univ_eq_empty, Finset.prod_empty]
    exact DeepBM.eval_one n v
  | succ M ih =>
    let sbsRest : StringBondState n 2 M :=
      { strings := fun r => sbs.strings r.castSucc }
    rcases ih sbsRest (fun r => k r.castSucc) (fun r => hlen r.castSucc)
        (fun r => hD r.castSucc) with ⟨dbmRest, hRest⟩
    rcases bondString_to_dbm (sbs.strings (Fin.last M)) (hlen (Fin.last M))
        (hD (Fin.last M)) with ⟨dbmLast, hLast⟩
    rw [Fin.sum_univ_castSucc, Fin.sum_univ_castSucc]
    refine ⟨dbmRest.mul dbmLast, fun v => ?_⟩
    rw [DeepBM.eval_mul, hRest v, hLast v]
    unfold StringBondState.eval
    rw [Fin.prod_univ_castSucc]

end SBS
end RigorousNN
