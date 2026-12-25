/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import QICLean.Circuit.Core.Qudit
import RigorousNN.DBM.Defs

/-!
# Exact DBM Representations of Universal Quantum Circuits

Following Gao & Duan (Nat. Commun. 2017, `arXiv:1701.05039`, Theorem 2), this
file defines universal `n`-qubit quantum circuits over `{H, Z(θ), CZ}` (matching
`QuantumCircuit.Qubit.hadamard` and `QuantumCircuit.Qubit.phaseShift` in
`QICLean.Circuit.Core.Qudit`) and proves that every circuit of `G` elementary
gates acting on `|+⟩^{⊗ n}` is realized identically by a two-hidden-layer DBM
with at most `G` hidden units and at most `G` deep units.
-/

open scoped BigOperators

namespace RigorousNN
namespace DBM

open RigorousNN.RBM

/-- Elementary gates of a universal `n`-qubit quantum circuit:
Hadamard `H`, arbitrary diagonal phase `Z(θ)`, and controlled-`Z` (`CZ`). -/
inductive UniversalGate (n : ℕ) where
  | H (q : Fin n) : UniversalGate n
  | Z (q : Fin n) (θ : ℝ) : UniversalGate n
  | CZ (q₁ q₂ : Fin n) (hne : q₁ ≠ q₂) : UniversalGate n

/-- Action of a `UniversalGate` on an `n`-qubit state vector `ψ`, matching
`QuantumCircuit.Qubit.hadamard` and `QuantumCircuit.Qubit.controlled (phaseShift 1)`. -/
noncomputable def UniversalGate.apply {n : ℕ} (gate : UniversalGate n)
    (ψ : (Fin n → Fin 2) → ℂ) (v : Fin n → Fin 2) : ℂ :=
  match gate with
  | .H q =>
    ∑ b : Fin 2, QuantumCircuit.Qubit.hadamard (v q) b * ψ (Function.update v q b)
  | .Z q θ =>
    Complex.exp ((θ : ℂ) * Complex.I * bitVal (v q)) * ψ v
  | .CZ q₁ q₂ _ =>
    QuantumCircuit.Qubit.controlled (QuantumCircuit.Qubit.phaseShift 1)
      (v q₁, v q₂) (v q₁, v q₂) * ψ v

/-- Compatibility of `UniversalGate.Z` with `QuantumCircuit.Qubit.phaseShift k` in QICLean. -/
lemma UniversalGate.Z_eq_phaseShift {n : ℕ} (q : Fin n) (k : ℕ)
    (ψ : (Fin n → Fin 2) → ℂ) (v : Fin n → Fin 2) :
    (UniversalGate.Z q (2 * Real.pi / (2 : ℝ) ^ k)).apply ψ v =
      QuantumCircuit.Qubit.phaseShift k (v q) (v q) * ψ v := by
  simp only [UniversalGate.apply, QuantumCircuit.Qubit.phaseShift, Matrix.diagonal_apply_eq,
    bitVal]
  congr 2
  push_cast
  ring

/-- A universal quantum circuit on `n` qubits is a finite list of gates from `{H, Z(θ), CZ}`. -/
abbrev UniversalCircuit (n : ℕ) := List (UniversalGate n)

/-- Initial product state `|+⟩^{⊗ n}` with normalized amplitudes `2^{-n/2}`. -/
noncomputable def plusState (n : ℕ) : (Fin n → Fin 2) → ℂ :=
  fun _ => Complex.invSqrtTwo ^ n

/-- Sequential evaluation of a `UniversalCircuit` on `|+⟩^{⊗ n}`. -/
noncomputable def UniversalCircuit.eval {n : ℕ} : UniversalCircuit n → (Fin n → Fin 2) → ℂ
  | [] => plusState n
  | g :: rest => g.apply (UniversalCircuit.eval rest)

private lemma hadamard_eq_exp (x y : Fin 2) :
    QuantumCircuit.Qubit.hadamard x y =
      Complex.invSqrtTwo * Complex.exp ((Real.pi * Complex.I) * bitVal x * bitVal y) := by
  rw [QuantumCircuit.Qubit.hadamard_apply]
  congr 1
  fin_cases x <;> fin_cases y <;> simp [Complex.exp_pi_mul_I]

private lemma cz_eq_exp (x y : Fin 2) :
    QuantumCircuit.Qubit.controlled (QuantumCircuit.Qubit.phaseShift 1) (x, y) (x, y) =
      Complex.exp ((Real.pi * Complex.I) * bitVal x * bitVal y) := by
  rw [QuantumCircuit.Qubit.controlled_phaseShift]
  simp only [QuantumCircuit.Qudit.controlledPhase, Matrix.diagonal_apply_eq]
  fin_cases x <;> fin_cases y
  · simp
  · simp
  · simp
  · simp only [Fin.mk_one, Nat.cast_one, mul_one, Nat.cast_ofNat, pow_one, bitVal_one]
    congr 1; ring

/-- Applying any elementary gate to a `GeneralBM n k` produces a `GeneralBM n k'`
adding at most `1` latent bit and at most `1` quadratic edge. -/
lemma UniversalGate.apply_generalBM {n k : ℕ} (gate : UniversalGate n) (gbm : GeneralBM n k) :
    ∃ (k' : ℕ) (gbm' : GeneralBM n k'),
      k' ≤ k + 1 ∧ gbm'.edges.length ≤ gbm.edges.length + 1 ∧
      ∀ v : Fin n → Fin 2, gbm'.eval v = gate.apply gbm.eval v := by
  cases gate with
  | Z q θ =>
    let gbm' : GeneralBM n k :=
      { scale := gbm.scale
        bias := fun a => gbm.bias a + if a = Fin.castAdd k q then (θ : ℂ) * Complex.I else 0
        edges := gbm.edges }
    refine ⟨k, gbm', Nat.le_succ k, Nat.le_succ _, fun v => ?_⟩
    unfold GeneralBM.eval UniversalGate.apply
    dsimp only [gbm']
    rw [mul_left_comm]
    congr 1
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun d _ => ?_
    rw [← Complex.exp_add]
    congr 1
    simp only [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ↓reduceIte, Fin.append_left]
    ring
  | CZ q₁ q₂ _ =>
    let eNew : Fin (n + k) × Fin (n + k) × ℂ :=
      (Fin.castAdd k q₁, Fin.castAdd k q₂, Real.pi * Complex.I)
    let gbm' : GeneralBM n k :=
      { scale := gbm.scale
        bias := gbm.bias
        edges := eNew :: gbm.edges }
    refine ⟨k, gbm', Nat.le_succ k, le_rfl, fun v => ?_⟩
    unfold GeneralBM.eval UniversalGate.apply
    dsimp only [gbm']
    rw [cz_eq_exp, mul_left_comm]
    congr 1
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun d _ => ?_
    rw [← Complex.exp_add]
    congr 1
    simp only [List.map_cons, List.sum_cons, eNew, Fin.append_left]
    ring
  | H q =>
    -- A new latent bit `b` replaces `v q` in the old exponent.
    let new : Fin (n + (k + 1)) := Fin.natAdd n (Fin.last k)
    let emb : Fin (n + k) → Fin (n + (k + 1)) := Fin.addCases
      (fun i => if i = q then new else Fin.castAdd (k + 1) i) fun j => Fin.natAdd n j.castSucc
    let gbm' : GeneralBM n (k + 1) :=
      { scale := gbm.scale + Complex.log Complex.invSqrtTwo
        bias := pushCoeff emb gbm.bias
        edges := (Fin.castAdd (k + 1) q, new, Real.pi * Complex.I) ::
          gbm.edges.map fun e => (emb e.1, emb e.2.1, e.2.2) }
    refine ⟨k + 1, gbm', le_rfl, by simp [gbm'], fun v => ?_⟩
    have hemb : ∀ (b : Fin 2) (d : Fin k → Fin 2) a, Fin.append v (Fin.snoc d b) (emb a) =
        Fin.append (Function.update v q b) d a := by
      intro b d
      refine Fin.addCases (fun i => ?_) fun j => ?_
      · rcases eq_or_ne i q with rfl | hi
        · simp only [emb, new, Fin.addCases_left, ite_true, Fin.append_right, Fin.snoc_last,
            Fin.append_left, Function.update_self]
        · simp [emb, hi]
      · simp [emb]
    simp only [GeneralBM.eval, UniversalGate.apply, gbm', hadamard_eq_exp, Finset.mul_sum]
    rw [← (Fin.snocEquiv fun _ : Fin (k + 1) => Fin 2).sum_comp, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun d _ => ?_
    simp only [Fin.snocEquiv_apply, sum_pushCoeff_mul emb _ fun a =>
      bitVal (Fin.append v (Fin.snoc d b) a), hemb, List.map_cons, List.sum_cons, List.map_map,
      Function.comp_def, new, Fin.append_left, Fin.append_right, Fin.snoc_last, Complex.exp_add,
      Complex.exp_log (Complex.invSqrt_ne_zero (by norm_num : (0 : ℝ) < 2))]
    ring

/-- Every `UniversalCircuit n` of length `G` acting on `|+⟩^{⊗ n}` is represented
identically by a `GeneralBM n k` with `k ≤ G` and `edges.length ≤ G`. -/
lemma UniversalCircuit.toGeneralBM {n : ℕ} (C : UniversalCircuit n) :
    ∃ (k : ℕ) (gbm : GeneralBM n k),
      k ≤ C.length ∧ gbm.edges.length ≤ C.length ∧
      ∀ v : Fin n → Fin 2, gbm.eval v = C.eval v := by
  induction C with
  | nil =>
    have hinv_ne : Complex.invSqrtTwo ≠ 0 := Complex.invSqrt_ne_zero (by norm_num : (0 : ℝ) < 2)
    let g0 : GeneralBM n 0 :=
      { scale := Complex.log (Complex.invSqrtTwo ^ n)
        bias := 0
        edges := [] }
    refine ⟨0, g0, le_rfl, le_rfl, fun v => ?_⟩
    unfold GeneralBM.eval UniversalCircuit.eval plusState
    simp [g0, Complex.exp_log (pow_ne_zero n hinv_ne)]
  | cons gate rest ih =>
    rcases ih with ⟨k, gbm, hk, he, hgbm⟩
    rcases gate.apply_generalBM gbm with ⟨k', gbm', hk', he', hgbm'⟩
    refine ⟨k', gbm', by simp; omega, by simp; omega, fun v => ?_⟩
    rw [hgbm' v, UniversalCircuit.eval,
      show gbm.eval = UniversalCircuit.eval rest from funext hgbm]

/-- **Gao--Duan Quantum Circuit Theorem** (Nat. Commun. 2017, Theorem 2):
every `n`-qubit quantum state generated from `|+⟩^{⊗ n}` by a circuit of `G`
elementary gates from `{H, Z(θ), CZ}` is realized identically by a
two-hidden-layer DBM with at most `G` hidden units and at most `G` deep units. -/
theorem quantumCircuit_to_dbm {n : ℕ} (C : UniversalCircuit n) :
    ∃ (m₁ m₂ : ℕ) (dbm : DeepBM n m₁ m₂),
      m₁ ≤ C.length ∧ m₂ ≤ C.length ∧
      ∀ v : Fin n → Fin 2, dbm.eval v = C.eval v := by
  rcases C.toGeneralBM with ⟨k, gbm, hk, he, hgbm⟩
  rcases fbm_to_dbm gbm with ⟨dbm, hdbm⟩
  exact ⟨gbm.edges.length, k, dbm, he, hk, fun v => (hdbm v).trans (hgbm v)⟩

end DBM
end RigorousNN
