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
  cases gate with
  | S q =>
    -- `phaseShift 2 (v q) (v q) = I ^ (v q) = powI (bit4 (v q))`.
    let g' : BinaryGaussSum n m :=
      { scale := g.scale
        scale_ne_zero := g.scale_ne_zero
        lin := fun a => g.lin a + if a = Fin.castAdd m q then 1 else 0
        quad := g.quad
        constraints := [] }
    refine ⟨m, g', rfl, fun v => ?_⟩
    unfold BinaryGaussSum.eval CliffordGate.apply
    dsimp only [g']
    simp only [hcs, List.map_nil, List.prod_nil, mul_one]
    have hS : QuantumCircuit.Qubit.phaseShift 2 (v q) (v q) = powI (bit4 (v q)) := by
      simp only [QuantumCircuit.Qubit.phaseShift, Matrix.diagonal_apply_eq]
      rcases fin2_cases (v q) with hv | hv <;> rw [hv]
      · simp [bit4]
      · simp only [Fin.val_one, Nat.cast_one, mul_one, bit4, powI_one]
        have heq : 2 * Real.pi * Complex.I / (2 : ℂ) ^ 2 = (Real.pi / 2 : ℂ) * Complex.I := by ring
        rw [heq, Complex.exp_mul_I]
        simp [Complex.cos_pi_div_two, Complex.sin_pi_div_two]
    rw [hS, mul_left_comm]
    congr 1
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun h _ => ?_
    rw [← powI_add]
    congr 1
    unfold BinaryGaussSum.exponent
    dsimp [g']
    simp only [add_mul, Finset.sum_add_distrib, ite_mul, one_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte, joinBits, Fin.append_left]
    ring
  | CZ q₁ q₂ hne =>
    -- `controlled (phaseShift 1) (v q₁, v q₂) = (-1)^(v q₁ * v q₂)`.
    let p₁ : Fin n := if q₁ < q₂ then q₁ else q₂
    let p₂ : Fin n := if q₁ < q₂ then q₂ else q₁
    have hp_lt : p₁ < p₂ := by
      rcases lt_or_gt_of_ne hne with h | h
      · simp [p₁, p₂, h]
      · simp [p₁, p₂, not_lt.mpr (le_of_lt h), h]
    let g' : BinaryGaussSum n m :=
      { scale := g.scale
        scale_ne_zero := g.scale_ne_zero
        lin := g.lin
        quad := fun a b => g.quad a b +
          if a = Fin.castAdd m p₁ ∧ b = Fin.castAdd m p₂ then 1 else 0
        constraints := [] }
    refine ⟨m, g', rfl, fun v => ?_⟩
    unfold BinaryGaussSum.eval CliffordGate.apply
    dsimp only [g']
    simp only [hcs, List.map_nil, List.prod_nil, mul_one]
    have hCZ : QuantumCircuit.Qubit.controlled (QuantumCircuit.Qubit.phaseShift 1)
        (v q₁, v q₂) (v q₁, v q₂) =
        powI (twoMul 1 * bit4 (v p₁) * bit4 (v p₂)) := by
      rw [QuantumCircuit.Qubit.controlled_phaseShift]
      simp only [QuantumCircuit.Qudit.controlledPhase, Matrix.diagonal_apply_eq]
      have hmul : (v q₁ : ℕ) * (v q₂ : ℕ) = (v p₁ : ℕ) * (v p₂ : ℕ) := by
        dsimp [p₁, p₂]; split_ifs <;> ring
      rw [show (((v q₁ : ℕ) * (v q₂ : ℕ) : ℂ)) =
          (((v q₁ : ℕ) * (v q₂ : ℕ) : ℕ) : ℂ) by push_cast; rfl, hmul]
      rcases fin2_cases (v p₁) with h1 | h1 <;> rcases fin2_cases (v p₂) with h2 | h2 <;>
        rw [h1, h2]
      · simp [bit4]
      · simp [bit4]
      · simp [bit4]
      · have htwo : twoMul 1 * bit4 1 * bit4 1 = 2 := by decide
        rw [htwo, powI_two]
        simp only [Fin.val_one, Nat.cast_one, mul_one, pow_one, Nat.cast_ofNat]
        rw [show 2 * (Real.pi : ℂ) * Complex.I / (2 : ℂ) = Real.pi * Complex.I by ring,
          Complex.exp_pi_mul_I]
    rw [hCZ, mul_left_comm]
    congr 1
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun h _ => ?_
    rw [← powI_add]
    congr 1
    unfold BinaryGaussSum.exponent
    dsimp [g']
    have hadd_quad :
        (∑ a : Fin (n + m), ∑ b : Fin (n + m) with a < b,
          twoMul (g.quad a b + if a = Fin.castAdd m p₁ ∧ b = Fin.castAdd m p₂ then 1 else 0) *
            bit4 (joinBits v h a) * bit4 (joinBits v h b)) =
        (∑ a : Fin (n + m), ∑ b : Fin (n + m) with a < b,
          twoMul (g.quad a b) * bit4 (joinBits v h a) * bit4 (joinBits v h b)) +
        twoMul 1 * bit4 (v p₁) * bit4 (v p₂) := by
      simp_rw [twoMul_add, add_mul, Finset.sum_add_distrib]
      congr 1
      have hfilt : ∀ a : Fin (n + m),
          (∑ b : Fin (n + m) with a < b,
            twoMul (if a = Fin.castAdd m p₁ ∧ b = Fin.castAdd m p₂ then 1 else 0) *
              bit4 (joinBits v h a) * bit4 (joinBits v h b)) =
          if a = Fin.castAdd m p₁ then twoMul 1 * bit4 (v p₁) * bit4 (v p₂) else 0 := by
        intro a
        by_cases ha : a = Fin.castAdd m p₁
        · subst ha
          rw [ite_eq_left rfl]
          have hmem : Fin.castAdd m p₂ ∈
              Finset.univ.filter (fun b : Fin (n + m) => Fin.castAdd m p₁ < b) := by
            simp [Fin.lt_def, hp_lt]
          rw [Finset.sum_eq_single (Fin.castAdd m p₂)]
          · simp [joinBits]
          · intro b _ hb; simp [hb, twoMul_zero]
          · intro h'; exact absurd hmem h'
        · rw [ite_eq_right ha]
          apply Finset.sum_eq_zero; intro b _; simp [ha, twoMul_zero]
      simp_rw [hfilt]
      simp
    rw [hadd_quad]
    ring
  | H q =>
    let oldPos : Fin (n + m) := Fin.castAdd m q
    let newH : Fin (n + (m + 1)) := Fin.last (n + m)
    let emb : Fin (n + m) → Fin (n + (m + 1)) := fun a =>
      if a = oldPos then newH else a.castSucc
    -- Construct `g' : BinaryGaussSum n (m + 1)`.
    let g' : BinaryGaussSum n (m + 1) :=
      { scale := Complex.invSqrtTwo * g.scale
        scale_ne_zero := mul_ne_zero invSqrtTwo_ne_zero g.scale_ne_zero
        lin := fun x =>
          if x = newH then g.lin oldPos
          else if x = oldPos.castSucc then 0
          else if h : x.val < n + m then g.lin ⟨x.val, h⟩ else 0
        quad := fun x y =>
          -- Hadamard coupling `v_q * t`:
          (if x = oldPos.castSucc ∧ y = newH then 1 else 0) +
          -- Transported couplings from `g.quad`:
          (if y = newH then
             if h : x.val < n + m then
               if (⟨x.val, h⟩ : Fin (n + m)) = oldPos then 0
               else if (⟨x.val, h⟩ : Fin (n + m)) < oldPos then g.quad ⟨x.val, h⟩ oldPos
               else g.quad oldPos ⟨x.val, h⟩
             else 0
           else if hx : x.val < n + m then
             if hy : y.val < n + m then
               if (⟨x.val, hx⟩ : Fin (n + m)) = oldPos ∨ (⟨y.val, hy⟩ : Fin (n + m)) = oldPos then 0
               else g.quad ⟨x.val, hx⟩ ⟨y.val, hy⟩
             else 0
           else 0)
        constraints := [] }
    refine ⟨m + 1, g', rfl, fun v => ?_⟩
    unfold BinaryGaussSum.eval CliffordGate.apply
    dsimp only [g']
    simp only [hcs, List.map_nil, List.prod_nil, mul_one]
    let eSnoc : Fin 2 × (Fin m → Fin 2) ≃ (Fin (m + 1) → Fin 2) :=
      { toFun := fun p => Fin.snoc p.2 p.1
        invFun := fun h => (h (Fin.last m), Fin.init h)
        left_inv := fun ⟨b, h'⟩ => Prod.ext (by simp) (funext fun i => by simp [Fin.init])
        right_inv := fun h => Fin.snoc_init_self h }
    rw [← Fintype.sum_equiv eSnoc _ _ (fun _ => rfl), Fintype.sum_prod_type]
    dsimp only [eSnoc]
    have hpull :
        (Complex.invSqrtTwo * g.scale) *
          (∑ b : Fin 2, ∑ h' : Fin m → Fin 2, powI (g'.exponent (joinBits v (Fin.snoc h' b)))) =
        ∑ b : Fin 2, QuantumCircuit.Qubit.hadamard (v q) b *
          (g.scale * ∑ h' : Fin m → Fin 2,
            powI (g.exponent (joinBits (Function.update v q b) h'))) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun b _ => ?_
      rw [QuantumCircuit.Qubit.hadamard_apply]
      have hH_pow : (-1 : ℂ) ^ ((v q : ℕ) * (b : ℕ)) = powI (twoMul 1 * bit4 (v q) * bit4 b) := by
        rcases fin2_cases (v q) with h1 | h1 <;> rcases fin2_cases b with h2 | h2 <;> rw [h1, h2]
        · simp [bit4]
        · simp [bit4]
        · simp [bit4]
        · have htwo : twoMul 1 * bit4 1 * bit4 1 = 2 := by decide
          rw [htwo]; simp
      rw [hH_pow]
      have hscale : Complex.invSqrtTwo * powI (twoMul 1 * bit4 (v q) * bit4 b) *
          (g.scale * ∑ h' : Fin m → Fin 2,
            powI (g.exponent (joinBits (Function.update v q b) h'))) =
          (Complex.invSqrtTwo * g.scale) *
            ∑ h' : Fin m → Fin 2,
              powI (twoMul 1 * bit4 (v q) * bit4 b +
                g.exponent (joinBits (Function.update v q b) h')) := by
        rw [Finset.mul_sum]
        have h1 : ∀ h' : Fin m → Fin 2,
            powI (twoMul 1 * bit4 (v q) * bit4 b +
              g.exponent (joinBits (Function.update v q b) h')) =
            powI (twoMul 1 * bit4 (v q) * bit4 b) *
              powI (g.exponent (joinBits (Function.update v q b) h')) :=
          fun h' => powI_add _ _
        simp_rw [h1, ← Finset.mul_sum]
        ring
      rw [hscale]
      congr 1
      refine Finset.sum_congr rfl fun h' _ => ?_
      congr 1
      let x := joinBits v (Fin.snoc h' b)
      let y := joinBits (Function.update v q b) h'
      have hx_emb : ∀ a : Fin (n + m), x (emb a) = y a := by
        intro a
        by_cases ha : a = oldPos
        · rw [ha]
          have h1 : emb oldPos = newH := by simp [emb]
          rw [h1]
          have hnew : newH = Fin.natAdd n (Fin.last m) := by ext; simp [newH]
          simp only [x, y, oldPos, joinBits]
          rw [hnew, Fin.append_right, Fin.snoc_last, Fin.append_left, Function.update_self]
        · have h1 : emb a = a.castSucc := by simp [emb, ha]
          rw [h1]
          refine Fin.addCases (fun i => ?_) (fun j => ?_) a ha
          · intro hne_old
            have hiq : i ≠ q := fun hi => hne_old (by subst hi; rfl)
            have hc : (Fin.castAdd m i).castSucc = Fin.castAdd (m + 1) i := by ext; simp
            rw [hc]
            simp [x, y, joinBits, Function.update_of_ne hiq]
          · intro _
            have hc : (Fin.natAdd n j).castSucc = Fin.natAdd n j.castSucc := by ext; simp
            rw [hc]
            simp [x, y, joinBits, Fin.snoc_castSucc]
      have hx_old : x oldPos.castSucc = v q := by
        have hc : oldPos.castSucc = Fin.castAdd (m + 1) q := by ext; simp [oldPos]
        rw [hc]; simp [x, joinBits]
      have hx_new : x newH = b := by
        have hnew : newH = Fin.natAdd n (Fin.last m) := by ext; simp [newH]
        simp only [x, joinBits]
        rw [hnew, Fin.append_right, Fin.snoc_last]
      -- Compare linear sums:
      have hlin_eq : (∑ a : Fin (n + (m + 1)), g'.lin a * bit4 (x a)) =
          ∑ a : Fin (n + m), g.lin a * bit4 (y a) := by
        rw [sum_univ_add_succ]
        have hlast : g'.lin (Fin.last (n + m)) * bit4 (x (Fin.last (n + m))) =
            g.lin oldPos * bit4 (y oldPos) := by
          have := hx_emb oldPos
          simp only [emb, ↓reduceIte] at this
          simp [g', newH, this]
        rw [hlast]
        have hcast_sum : (∑ a : Fin (n + m), g'.lin a.castSucc * bit4 (x a.castSucc)) =
            ∑ a : Fin (n + m), if a = oldPos then 0 else g.lin a * bit4 (y a) := by
          refine Finset.sum_congr rfl fun a _ => ?_
          by_cases ha : a = oldPos
          · subst ha
            have hne : oldPos.castSucc ≠ newH := Fin.castSucc_ne_last oldPos
            simp [g', hne]
          · have hne1 : a.castSucc ≠ newH := Fin.castSucc_ne_last a
            have hne2 : a.castSucc ≠ oldPos.castSucc := fun h => ha (Fin.castSucc_injective _ h)
            have hxa : x a.castSucc = y a := by
              have := hx_emb a; simpa [emb, ha] using this
            simp [g', hne1, hne2, a.isLt, ha, hxa]
        rw [hcast_sum, add_comm]
        conv_rhs => rw [← Finset.add_sum_erase _ _ (Finset.mem_univ oldPos)]
        congr 1
        have hfilt : (Finset.univ.filter fun a : Fin (n + m) => a ≠ oldPos) =
            Finset.univ.erase oldPos := by
          ext a; simp [and_comm]
        rw [← hfilt, Finset.sum_filter]
        refine Finset.sum_congr rfl fun a _ => by by_cases h : a = oldPos <;> simp [h]
      -- Compare quadratic sums:
      have hquad_eq :
          (∑ a : Fin (n + (m + 1)), ∑ c : Fin (n + (m + 1)) with a < c,
            twoMul (g'.quad a c) * bit4 (x a) * bit4 (x c)) =
          twoMul 1 * bit4 (v q) * bit4 b +
          (∑ a : Fin (n + m), ∑ c : Fin (n + m) with a < c,
            twoMul (g.quad a c) * bit4 (y a) * bit4 (y c)) := by
        rw [sum_univ_add_succ]
        have hlast_z : (∑ c : Fin (n + (m + 1)) with Fin.last (n + m) < c,
            twoMul (g'.quad (Fin.last (n + m)) c) *
              bit4 (x (Fin.last (n + m))) * bit4 (x c)) = 0 := by
          apply Finset.sum_eq_zero; intro c hc
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hc
          exact absurd hc (not_lt.mpr (Fin.le_last c))
        erw [hlast_z]
        rw [add_zero]
        have hinner : ∀ a : Fin (n + m),
            (∑ c : Fin ((n + m) + 1) with a.castSucc < c,
              twoMul (g'.quad a.castSucc c) * bit4 (x a.castSucc) * bit4 (x c)) =
            (∑ c : Fin (n + m) with a < c,
              twoMul (g'.quad a.castSucc c.castSucc) * bit4 (x a.castSucc) * bit4 (x c.castSucc)) +
            twoMul (g'.quad a.castSucc newH) * bit4 (x a.castSucc) * bit4 b := by
          intro a
          rw [Finset.sum_filter, Fin.sum_univ_castSucc, Finset.sum_filter]
          have hlt : a.castSucc < Fin.last (n + m) := Fin.castSucc_lt_last a
          simp only [Fin.castSucc_lt_castSucc_iff, ite_eq_left hlt, newH, hx_new]
        have hsum_inner :
            (∑ a : Fin (n + m), ∑ c : Fin (n + (m + 1)) with a.castSucc < c,
              twoMul (g'.quad a.castSucc c) * bit4 (x a.castSucc) * bit4 (x c)) =
            (∑ a : Fin (n + m), ∑ c : Fin (n + m) with a < c,
              twoMul (g'.quad a.castSucc c.castSucc) * bit4 (x a.castSucc) * bit4 (x c.castSucc)) +
            (∑ a : Fin (n + m),
              twoMul (g'.quad a.castSucc newH) * bit4 (x a.castSucc) * bit4 b) := by
          rw [← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl fun a _ => hinner a
        erw [hsum_inner]
        have hnewH_sum :
            (∑ a : Fin (n + m), twoMul (g'.quad a.castSucc newH) * bit4 (x a.castSucc) * bit4 b) =
            twoMul 1 * bit4 (v q) * bit4 b +
            (∑ a : Fin (n + m),
              if a = oldPos then 0
              else if a < oldPos then twoMul (g.quad a oldPos) * bit4 (y a) * bit4 (y oldPos)
              else twoMul (g.quad oldPos a) * bit4 (y oldPos) * bit4 (y a)) := by
          have hterm : ∀ a : Fin (n + m),
              twoMul (g'.quad a.castSucc newH) * bit4 (x a.castSucc) * bit4 b =
              (if a = oldPos then twoMul 1 * bit4 (v q) * bit4 b else 0) +
              (if a = oldPos then 0
               else if a < oldPos then twoMul (g.quad a oldPos) * bit4 (y a) * bit4 (y oldPos)
               else twoMul (g.quad oldPos a) * bit4 (y oldPos) * bit4 (y a)) := by
            intro a
            have hy_old : y oldPos = b := by
              have := hx_emb oldPos; simpa [emb, hx_new] using this.symm
            by_cases ha : a = oldPos
            · subst ha
              simp [g', hx_old, newH, oldPos.isLt]
            · have hne : a.castSucc ≠ oldPos.castSucc := fun h => ha (Fin.castSucc_injective _ h)
              have hxa : x a.castSucc = y a := by
                have := hx_emb a; simpa [emb, ha] using this
              by_cases hlt : a < oldPos
              · simp [g', hne, ha, hlt, hxa, hy_old, a.isLt]
              · simp [g', hne, ha, hlt, hxa, hy_old, a.isLt]; ring
          simp_rw [hterm, Finset.sum_add_distrib]
          simp
        have hrest_sum :
            (∑ a : Fin (n + m), ∑ c : Fin (n + m) with a < c,
              twoMul (g'.quad a.castSucc c.castSucc) * bit4 (x a.castSucc) * bit4 (x c.castSucc)) =
            ∑ a : Fin (n + m), ∑ c : Fin (n + m) with a < c,
              if a = oldPos ∨ c = oldPos then 0
              else twoMul (g.quad a c) * bit4 (y a) * bit4 (y c) := by
          refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun c _ => ?_
          have hne_c : c.castSucc ≠ newH := Fin.castSucc_ne_last c
          by_cases h : a = oldPos ∨ c = oldPos
          · simp [g', hne_c, a.isLt, c.isLt, h, twoMul_zero]
          · push Not at h
            have hxa : x a.castSucc = y a := by
              have := hx_emb a; simpa [emb, h.1] using this
            have hxc : x c.castSucc = y c := by
              have := hx_emb c; simpa [emb, h.2] using this
            simp [g', hne_c, a.isLt, c.isLt, h.1, h.2, hxa, hxc]
        rw [hnewH_sum, hrest_sum]
        have hrecombine :
            (∑ a : Fin (n + m), ∑ c : Fin (n + m) with a < c,
              if a = oldPos ∨ c = oldPos then 0
              else twoMul (g.quad a c) * bit4 (y a) * bit4 (y c)) +
            (∑ a : Fin (n + m),
              if a = oldPos then 0
              else if a < oldPos then twoMul (g.quad a oldPos) * bit4 (y a) * bit4 (y oldPos)
              else twoMul (g.quad oldPos a) * bit4 (y oldPos) * bit4 (y a)) =
            ∑ a : Fin (n + m), ∑ c : Fin (n + m) with a < c,
              twoMul (g.quad a c) * bit4 (y a) * bit4 (y c) := by
          have hsplit_g : ∀ a : Fin (n + m),
              (∑ c : Fin (n + m) with a < c, twoMul (g.quad a c) * bit4 (y a) * bit4 (y c)) =
              (∑ c : Fin (n + m) with a < c,
                if a = oldPos ∨ c = oldPos then 0
                else twoMul (g.quad a c) * bit4 (y a) * bit4 (y c)) +
              (∑ c : Fin (n + m) with a < c,
                if a = oldPos ∨ c = oldPos then twoMul (g.quad a c) * bit4 (y a) * bit4 (y c)
                else 0) := by
            intro a
            rw [← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun c _ => by split_ifs <;> simp
          simp_rw [hsplit_g, Finset.sum_add_distrib]
          congr 1
          have hinner_old : ∀ a : Fin (n + m),
              (∑ c : Fin (n + m) with a < c,
                if a = oldPos ∨ c = oldPos then
                  twoMul (g.quad a c) * bit4 (y a) * bit4 (y c) else 0) =
              (if a = oldPos then ∑ c : Fin (n + m) with oldPos < c,
                twoMul (g.quad oldPos c) * bit4 (y oldPos) * bit4 (y c) else 0) +
              (if a < oldPos then
                twoMul (g.quad a oldPos) * bit4 (y a) * bit4 (y oldPos) else 0) := by
            intro a
            by_cases ha : a = oldPos
            · subst ha
              simp
            · rw [ite_eq_right ha, zero_add]
              by_cases hlt : a < oldPos
              · rw [ite_eq_left hlt]
                have hmem : oldPos ∈ Finset.univ.filter (fun c : Fin (n + m) => a < c) := by
                  simp [hlt]
                rw [Finset.sum_eq_single oldPos]
                · simp
                · intro c _ hc; simp [ha, hc]
                · intro h'; exact absurd hmem h'
              · rw [ite_eq_right hlt]
                apply Finset.sum_eq_zero; intro c hc
                have hac : a < c := (Finset.mem_filter.mp hc).2
                have hcne : c ≠ oldPos := fun h => hlt (h ▸ hac)
                simp [ha, hcne]
          simp_rw [hinner_old, Finset.sum_add_distrib]
          simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
          rw [Finset.sum_filter, ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun a _ => ?_
          rcases lt_trichotomy a oldPos with hlt | rfl | hgt
          · simp [hlt, ne_of_lt hlt, not_lt.mpr (le_of_lt hlt)]
          · simp
          · simp [hgt, ne_of_gt hgt, not_lt.mpr (le_of_lt hgt)]
        rw [← add_assoc, add_comm _ (twoMul 1 * bit4 (v q) * bit4 b), add_assoc, hrecombine]
      unfold BinaryGaussSum.exponent
      rw [hlin_eq, hquad_eq]
      ring
    exact hpull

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
