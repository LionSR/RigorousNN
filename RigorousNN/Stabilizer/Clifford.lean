/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import QICLean.Circuit.Core.Qudit
import RigorousNN.Stabilizer.GaussSum

/-!
# Clifford circuits and exact RBM representations of stabilizer states

Following Lu, Gao & Duan (2019, `arXiv:1810.02352`, Theorem 2), this file
defines `CliffordGate` and `CliffordCircuit` over `H`, `S`, and `CZ` (matching
`QuantumCircuit.Qubit.hadamard` and `phaseShift` in QICLean), proves unitarity
and Gauss-sum closure under every Clifford gate, and establishes
`cliffordCircuit_has_exact_rbm`: every `n`-qubit Clifford-circuit stabilizer
state has an exact binary RBM with at most `n.choose 2 + n` hidden units.
-/

open scoped BigOperators

namespace RigorousNN
namespace Stabilizer

open RigorousNN.RBM

/-! ### Clifford Circuits and Main Stabilizer-to-RBM Theorem (Lu, Gao & Duan 2019) -/

/-- Elementary Clifford gates on `n` qubits: Hadamard `H`, phase `S`, and
controlled-`Z` (`CZ`) on distinct qubits. -/
inductive CliffordGate (n : ℕ) where
  | H (q : Fin n) : CliffordGate n
  | S (q : Fin n) : CliffordGate n
  | CZ (q₁ q₂ : Fin n) (hne : q₁ ≠ q₂) : CliffordGate n

/-- Action of a single `CliffordGate` on an `n`-qubit state vector
`ψ : (Fin n → Fin 2) → ℂ`, matching `QuantumCircuit.Qubit.hadamard` and
`QuantumCircuit.Qubit.phaseShift` in QICLean. -/
noncomputable def CliffordGate.apply {n : ℕ} (gate : CliffordGate n)
    (ψ : (Fin n → Fin 2) → ℂ) (v : Fin n → Fin 2) : ℂ :=
  match gate with
  | .H q =>
    ∑ b : Fin 2, QuantumCircuit.Qubit.hadamard (v q) b * ψ (Function.update v q b)
  | .S q =>
    QuantumCircuit.Qubit.phaseShift 2 (v q) (v q) * ψ v
  | .CZ q₁ q₂ _ =>
    QuantumCircuit.Qubit.controlled (QuantumCircuit.Qubit.phaseShift 1)
      (v q₁, v q₂) (v q₁, v q₂) * ψ v

/-- A Clifford circuit on `n` qubits is a finite sequence of elementary Clifford gates. -/
abbrev CliffordCircuit (n : ℕ) := List (CliffordGate n)

/-- The initial product state `|+⟩^{⊗ n}` with normalized amplitudes `2^{-n/2}`
(or unnormalized `1`; here we use the normalized `|+⟩^{⊗ n}` state). -/
noncomputable def plusState (n : ℕ) : (Fin n → Fin 2) → ℂ :=
  fun _ => (Complex.invSqrtTwo) ^ n

/-- Evaluate a `CliffordCircuit` sequentially on `|+⟩^{⊗ n}`. -/
noncomputable def CliffordCircuit.eval {n : ℕ} : CliffordCircuit n → (Fin n → Fin 2) → ℂ
  | [] => plusState n
  | g :: rest => g.apply (CliffordCircuit.eval rest)

private lemma norm_invSqrtTwo_sq : ‖Complex.invSqrtTwo‖ ^ 2 = (1 / 2 : ℝ) := by
  simpa [Complex.invSqrtTwo] using Complex.norm_invSqrt_sq (by norm_num : (0 : ℝ) ≤ 2)

private lemma invSqrtTwo_ne_zero : Complex.invSqrtTwo ≠ 0 :=
  Complex.invSqrt_ne_zero (by norm_num : (0 : ℝ) < 2)

/-- Each elementary Clifford gate preserves the `ℓ^2`-norm squared of a state vector. -/
lemma CliffordGate.norm_sq_preserve {n : ℕ} (gate : CliffordGate n) (ψ : (Fin n → Fin 2) → ℂ) :
    (∑ v : Fin n → Fin 2, ‖gate.apply ψ v‖ ^ 2) = ∑ v : Fin n → Fin 2, ‖ψ v‖ ^ 2 := by
  cases gate with
  | S q =>
    refine Finset.sum_congr rfl fun v _ => ?_
    simp only [CliffordGate.apply, norm_mul, QuantumCircuit.Qubit.phaseShift,
      Matrix.diagonal_apply_eq]
    have hnorm : ‖Complex.exp (2 * Real.pi * Complex.I * ((v q : ℕ) : ℂ) / (2 : ℂ) ^ 2)‖ = 1 := by
      rw [Complex.norm_exp]
      have hre : (2 * Real.pi * Complex.I * ((v q : ℕ) : ℂ) / (2 : ℂ) ^ 2).re = 0 := by
        rcases fin2_cases (v q) with hv | hv <;> rw [hv] <;>
          simp [show (2 : ℂ) ^ 2 = 4 by norm_num]
      rw [hre, Real.exp_zero]
    rw [hnorm, one_mul]
  | CZ q₁ q₂ hne =>
    refine Finset.sum_congr rfl fun v _ => ?_
    simp only [CliffordGate.apply, norm_mul, QuantumCircuit.Qubit.controlled_phaseShift,
      QuantumCircuit.Qudit.controlledPhase, Matrix.diagonal_apply_eq]
    have hnorm :
        ‖Complex.exp (2 * Real.pi * Complex.I * (((v q₁ : ℕ) * (v q₂ : ℕ) : ℂ)) /
          ((2 : ℕ) : ℂ) ^ 1)‖ = 1 := by
      rw [Complex.norm_exp]
      have hre : (2 * Real.pi * Complex.I * (((v q₁ : ℕ) * (v q₂ : ℕ) : ℂ)) /
          ((2 : ℕ) : ℂ) ^ 1).re = 0 := by
        rcases fin2_cases (v q₁) with h1 | h1 <;> rcases fin2_cases (v q₂) with h2 | h2 <;>
          rw [h1, h2] <;> simp
      rw [hre, Real.exp_zero]
    rw [hnorm, one_mul]
  | H q =>
    -- Group configurations by fixing all qubits other than `q`.
    let e : (Fin n → Fin 2) ≃ ({i : Fin n // i ≠ q} → Fin 2) × Fin 2 :=
      { toFun := fun v => (fun i => v i.1, v q)
        invFun := fun p i => if h : i = q then p.2 else p.1 ⟨i, h⟩
        left_inv := fun v => by ext i; by_cases h : i = q <;> simp [h]
        right_inv := fun ⟨f, b⟩ => Prod.ext (funext fun i => by simp [i.2]) (by simp) }
    rw [Fintype.sum_equiv e _ (fun p => ‖(H q).apply ψ (e.symm p)‖ ^ 2) (fun v => by simp),
      Fintype.sum_prod_type,
      Fintype.sum_equiv e (fun v => ‖ψ v‖ ^ 2) (fun p => ‖ψ (e.symm p)‖ ^ 2) (fun v => by simp),
      Fintype.sum_prod_type]
    congr 1; ext f
    rw [Fin.sum_univ_two, Fin.sum_univ_two]
    let v0 := e.symm (f, 0)
    let v1 := e.symm (f, 1)
    have hupd0 : Function.update v0 q 0 = v0 := Function.update_eq_self_iff.mpr (by simp [v0, e])
    have hupd01 : Function.update v0 q 1 = v1 := by
      ext i; by_cases h : i = q <;> simp [v0, v1, e, h]
    have hupd10 : Function.update v1 q 0 = v0 := by
      ext i; by_cases h : i = q <;> simp [v0, v1, e, h]
    have hupd1 : Function.update v1 q 1 = v1 := Function.update_eq_self_iff.mpr (by simp [v1, e])
    have hv0q : v0 q = 0 := by simp [v0, e]
    have hv1q : v1 q = 1 := by simp [v1, e]
    have ha0 : CliffordGate.apply (.H q) ψ v0 = Complex.invSqrtTwo * (ψ v0 + ψ v1) := by
      simp [CliffordGate.apply, Fin.sum_univ_two, hv0q, hupd0, hupd01,
        QuantumCircuit.Qubit.hadamard_apply]
      ring
    have ha1 : CliffordGate.apply (.H q) ψ v1 = Complex.invSqrtTwo * (ψ v0 - ψ v1) := by
      simp [CliffordGate.apply, Fin.sum_univ_two, hv1q, hupd10, hupd1,
        QuantumCircuit.Qubit.hadamard_apply]
      ring
    change ‖CliffordGate.apply (.H q) ψ v0‖ ^ 2 + ‖CliffordGate.apply (.H q) ψ v1‖ ^ 2 =
      ‖ψ v0‖ ^ 2 + ‖ψ v1‖ ^ 2
    rw [ha0, ha1, norm_mul, norm_mul, mul_pow, mul_pow, norm_invSqrtTwo_sq, ← mul_add]
    have hpar : ‖ψ v0 + ψ v1‖ ^ 2 + ‖ψ v0 - ψ v1‖ ^ 2 = 2 * (‖ψ v0‖ ^ 2 + ‖ψ v1‖ ^ 2) := by
      have h := parallelogram_law_with_norm ℝ (ψ v0) (ψ v1)
      nlinarith
    rw [hpar]; ring

/-- Every `CliffordCircuit` produces a unit-normalized state in `ℓ²`. -/
lemma CliffordCircuit.norm_sq_eq_one {n : ℕ} (C : CliffordCircuit n) :
    (∑ v : Fin n → Fin 2, ‖C.eval v‖ ^ 2) = 1 := by
  induction C with
  | nil =>
    simp only [CliffordCircuit.eval, plusState, norm_pow]
    have hpow : (‖Complex.invSqrtTwo‖ ^ n) ^ 2 = (1 / 2 : ℝ) ^ n := by
      rw [← pow_mul, mul_comm, pow_mul, norm_invSqrtTwo_sq]
    simp_rw [hpow]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fin,
      nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat]
    rw [← mul_pow]
    norm_num
  | cons g rest ih =>
    rw [CliffordCircuit.eval, g.norm_sq_preserve, ih]

/-- Every Clifford circuit state has unit `ℓ^2`-norm, hence is nonzero. -/
lemma CliffordCircuit.exists_nonzero {n : ℕ} (C : CliffordCircuit n) :
    ∃ v₀ : Fin n → Fin 2, C.eval v₀ ≠ 0 := by
  have hnorm := C.norm_sq_eq_one
  by_contra hall
  push Not at hall
  simp [hall] at hnorm

/-- Applying any elementary Clifford gate to a `BinaryGaussSum` produces another
`BinaryGaussSum` (adding `0` hidden variables for `S` and `CZ`, and `1` hidden
variable for `H`). -/
lemma CliffordGate.apply_gaussSum {n m : ℕ} (gate : CliffordGate n)
    (g : BinaryGaussSum n m) (hcs : g.constraints = []) :
    ∃ (m' : ℕ) (g' : BinaryGaussSum n m'),
      g'.constraints = [] ∧ ∀ v : Fin n → Fin 2, g'.eval v = gate.apply g.eval v := by
  have heval : ∀ v, g.eval v = g.scale * ∑ h, powI (g.exponent (joinBits v h)) := fun v => by
    simp [BinaryGaussSum.eval, hcs]
  cases gate with
  | S q =>
    obtain ⟨g', h0, hg'⟩ := (g.isQuadraticPhase.add (.bit 1 (Fin.castAdd m q))).exists_gaussSum
      g.scale_ne_zero []
    refine ⟨m, g', h0, fun v => ?_⟩
    have hS : QuantumCircuit.Qubit.phaseShift 2 (v q) (v q) = powI (bit4 (v q)) := by
      simp only [QuantumCircuit.Qubit.phaseShift, Matrix.diagonal_apply_eq]
      rcases fin2_cases (v q) with hv | hv <;> rw [hv]
      · simp [bit4]
      · simp only [Fin.val_one, Nat.cast_one, mul_one, bit4, powI_one]
        have heq : 2 * Real.pi * Complex.I / (2 : ℂ) ^ 2 = (Real.pi / 2 : ℂ) * Complex.I := by ring
        rw [heq, Complex.exp_mul_I]
        simp [Complex.cos_pi_div_two, Complex.sin_pi_div_two]
    simp only [hg', CliffordGate.apply, hS, heval, joinBits, Fin.append_left, one_mul, powI_add,
      ← Finset.sum_mul, List.map_nil, List.prod_nil]
    ring
  | CZ q₁ q₂ hne =>
    obtain ⟨g', h0, hg'⟩ := (g.isQuadraticPhase.add (.mul_bit 1 (Fin.castAdd m q₁)
      (Fin.castAdd m q₂))).exists_gaussSum g.scale_ne_zero []
    refine ⟨m, g', h0, fun v => ?_⟩
    have hCZ : QuantumCircuit.Qubit.controlled (QuantumCircuit.Qubit.phaseShift 1)
        (v q₁, v q₂) (v q₁, v q₂) = powI (twoMul 1 * bit4 (v q₁) * bit4 (v q₂)) := by
      rw [QuantumCircuit.Qubit.controlled_phaseShift]
      simp only [QuantumCircuit.Qudit.controlledPhase, Matrix.diagonal_apply_eq]
      rcases fin2_cases (v q₁) with h1 | h1 <;> rcases fin2_cases (v q₂) with h2 | h2 <;>
        rw [h1, h2]
      · simp [bit4]
      · simp [bit4]
      · simp [bit4]
      · rw [show twoMul 1 * bit4 1 * bit4 1 = 2 by decide, powI_two]
        simp only [Fin.val_one, Nat.cast_one, mul_one, pow_one, Nat.cast_ofNat]
        rw [show 2 * (Real.pi : ℂ) * Complex.I / (2 : ℂ) = Real.pi * Complex.I by ring,
          Complex.exp_pi_mul_I]
    simp only [hg', CliffordGate.apply, hCZ, heval, joinBits, Fin.append_left, powI_add,
      ← Finset.sum_mul, List.map_nil, List.prod_nil]
    ring
  | H q =>
    -- The new hidden bit `b` replaces `v q` in the old exponent.
    let σ : (Fin (n + (m + 1)) → Fin 2) → Fin (n + m) → Fin 2 := fun x =>
      joinBits (Function.update (fun i => x (Fin.castAdd (m + 1) i)) q
        (x (Fin.natAdd n (Fin.last m)))) fun j => x (Fin.natAdd n j.castSucc)
    have hσ : ∀ r, IsAffineForm fun x => bit2 (σ x r) := by
      refine Fin.addCases (fun i => ?_) fun j => ?_
      · rcases eq_or_ne i q with rfl | hi
        · simpa [σ, joinBits] using IsAffineForm.coord (Fin.natAdd n (Fin.last m))
        · simpa [σ, joinBits, hi] using IsAffineForm.coord (Fin.castAdd (m + 1) i)
      · simpa [σ, joinBits] using IsAffineForm.coord (Fin.natAdd n j.castSucc)
    obtain ⟨g', h0, hg'⟩ := ((IsQuadraticPhase.mul_bit 1 (Fin.castAdd (m + 1) q)
      (Fin.natAdd n (Fin.last m))).add (g.isQuadraticPhase.comp hσ)).exists_gaussSum
        (mul_ne_zero invSqrtTwo_ne_zero g.scale_ne_zero) []
    refine ⟨m + 1, g', h0, fun v => ?_⟩
    have hH : ∀ a b : Fin 2,
        (-1 : ℂ) ^ ((a : ℕ) * (b : ℕ)) = powI (twoMul 1 * bit4 a * bit4 b) := by
      have h2 : twoMul 1 * bit4 1 * bit4 1 = 2 := by decide
      intro a b
      rcases fin2_cases a with rfl | rfl <;> rcases fin2_cases b with rfl | rfl <;>
        simp [h2, show bit4 0 = 0 from rfl]
    rw [hg', ← (Fin.snocEquiv fun _ : Fin (m + 1) => Fin 2).sum_comp, Fintype.sum_prod_type,
      Finset.mul_sum]
    refine Finset.sum_congr rfl fun b _ => ?_
    simp only [heval, QuantumCircuit.Qubit.hadamard_apply, hH, joinBits, Fin.append_left,
      Fin.append_right, Fin.snocEquiv_apply, Fin.snoc_last, Fin.snoc_castSucc, σ, powI_add,
      ← Finset.mul_sum, List.map_nil, List.prod_nil]
    ring

/-- Every Clifford circuit on `n` qubits applied to `|+⟩^{⊗ n}` is represented
exactly by a `BinaryGaussSum` (with `0` initial parity constraints). -/
lemma CliffordCircuit.toGaussSum {n : ℕ} (C : CliffordCircuit n) :
    ∃ (m : ℕ) (g : BinaryGaussSum n m),
      g.constraints = [] ∧ ∀ v : Fin n → Fin 2, g.eval v = C.eval v := by
  induction C with
  | nil =>
    let g0 : BinaryGaussSum n 0 :=
      { scale := Complex.invSqrtTwo ^ n
        scale_ne_zero := pow_ne_zero n invSqrtTwo_ne_zero
        lin := 0
        quad := 0
        constraints := [] }
    refine ⟨0, g0, rfl, fun v => ?_⟩
    unfold BinaryGaussSum.eval BinaryGaussSum.exponent CliffordCircuit.eval plusState
    simp [g0, twoMul_zero]
  | cons gate rest ih =>
    rcases ih with ⟨m, g, hcs, hg⟩
    rcases gate.apply_gaussSum g hcs with ⟨m', g', hcs', hg'⟩
    refine ⟨m', g', hcs', fun v => ?_⟩
    rw [hg' v, CliffordCircuit.eval]
    have hfun : g.eval = CliffordCircuit.eval rest := funext hg
    rw [hfun]

/-- **Main Stabilizer-to-RBM Theorem (Lu, Gao & Duan 2019, Theorem 2 & Appendix C)**:
Every `n`-qubit stabilizer state generated from `|+⟩^{⊗ n}` by an arbitrary
Clifford circuit (`H`, `S`, `CZ`) has an exact binary RBM representation with at
most `n.choose 2 + n` hidden units. -/
theorem cliffordCircuit_has_exact_rbm {n : ℕ} (C : CliffordCircuit n) :
    ∃ (m : ℕ) (rbm : BinaryRBM n m),
      m ≤ n.choose 2 + n ∧ ∀ v : Fin n → Fin 2, rbm.eval v = C.eval v := by
  rcases C.toGaussSum with ⟨k, g, _, hg⟩
  rcases BinaryGaussSum.elim_all k g with hzero | ⟨qnf, hqnf⟩
  · exfalso
    rcases C.exists_nonzero with ⟨v₀, hv₀⟩
    exact hv₀ ((hg v₀).symm.trans (hzero v₀))
  · have hnz : ∃ v₀ : Fin n → Fin 2, qnf.eval v₀ ≠ 0 := by
      rcases C.exists_nonzero with ⟨v₀, hv₀⟩
      exact ⟨v₀, by rw [hqnf v₀, hg v₀]; exact hv₀⟩
    rcases qnf.exists_efficient_rbm hnz with ⟨m, rbm, hm, hrbm⟩
    exact ⟨m, rbm, hm, fun v => by rw [hrbm v, hqnf v, hg v]⟩


end Stabilizer
end RigorousNN
