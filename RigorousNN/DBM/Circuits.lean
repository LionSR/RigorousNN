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
    let oldPos : Fin (n + k) := Fin.castAdd k q
    let newLat : Fin (n + (k + 1)) := Fin.last (n + k)
    let emb : Fin (n + k) → Fin (n + (k + 1)) := fun a =>
      if a = oldPos then newLat else a.castSucc
    let eH : Fin (n + (k + 1)) × Fin (n + (k + 1)) × ℂ :=
      (oldPos.castSucc, newLat, Real.pi * Complex.I)
    let gbm' : GeneralBM n (k + 1) :=
      { scale := gbm.scale + Complex.log Complex.invSqrtTwo
        bias := fun x =>
          if x = newLat then gbm.bias oldPos
          else if x = oldPos.castSucc then 0
          else if h : x.val < n + k then gbm.bias ⟨x.val, h⟩ else 0
        edges := eH :: gbm.edges.map fun e => (emb e.1, emb e.2.1, e.2.2) }
    refine ⟨k + 1, gbm', le_rfl, by simp [gbm'], fun v => ?_⟩
    unfold GeneralBM.eval UniversalGate.apply
    dsimp only [gbm']
    have hinv_ne : Complex.invSqrtTwo ≠ 0 := Complex.invSqrt_ne_zero (by norm_num : (0 : ℝ) < 2)
    rw [Complex.exp_add, Complex.exp_log hinv_ne]
    let eSnoc : Fin 2 × (Fin k → Fin 2) ≃ (Fin (k + 1) → Fin 2) :=
      { toFun := fun p => Fin.snoc p.2 p.1
        invFun := fun d => (d (Fin.last k), Fin.init d)
        left_inv := fun ⟨b, d⟩ => Prod.ext (by simp) (funext fun i => by simp [Fin.init])
        right_inv := fun d => Fin.snoc_init_self d }
    rw [← Fintype.sum_equiv eSnoc _ _ (fun _ => rfl), Fintype.sum_prod_type, Finset.mul_sum]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [hadamard_eq_exp]
    dsimp only [eSnoc]
    simp only [Equiv.coe_fn_mk]
    calc
      Complex.exp gbm.scale * Complex.invSqrtTwo *
          ∑ d : Fin k → Fin 2, _
          = Complex.invSqrtTwo * Complex.exp (Real.pi * Complex.I * bitVal (v q) * bitVal b) *
              (Complex.exp gbm.scale *
                ∑ d : Fin k → Fin 2,
                  Complex.exp
                    ((∑ a : Fin (n + k),
                        gbm.bias a * bitVal (Fin.append (Function.update v q b) d a)) +
                     (gbm.edges.map fun e =>
                        e.2.2 * bitVal (Fin.append (Function.update v q b) d e.1) *
                          bitVal (Fin.append (Function.update v q b) d e.2.1)).sum)) := by
            have hlhs :
                Complex.invSqrtTwo * Complex.exp (Real.pi * Complex.I * bitVal (v q) * bitVal b) *
                  (Complex.exp gbm.scale *
                    ∑ d : Fin k → Fin 2,
                      Complex.exp
                        ((∑ a : Fin (n + k),
                            gbm.bias a * bitVal (Fin.append (Function.update v q b) d a)) +
                         (gbm.edges.map fun e =>
                            e.2.2 * bitVal (Fin.append (Function.update v q b) d e.1) *
                              bitVal (Fin.append (Function.update v q b) d e.2.1)).sum)) =
                Complex.exp gbm.scale * Complex.invSqrtTwo *
                  ∑ d : Fin k → Fin 2,
                    Complex.exp
                      (Real.pi * Complex.I * bitVal (v q) * bitVal b +
                       ((∑ a : Fin (n + k),
                            gbm.bias a * bitVal (Fin.append (Function.update v q b) d a)) +
                         (gbm.edges.map fun e =>
                            e.2.2 * bitVal (Fin.append (Function.update v q b) d e.1) *
                              bitVal (Fin.append (Function.update v q b) d e.2.1)).sum)) := by
              simp_rw [Complex.exp_add, ← Finset.mul_sum]; ring
            rw [hlhs]
            congr 1
            refine Finset.sum_congr rfl fun d _ => ?_
            congr 1
            let x := Fin.append v (Fin.snoc d b)
            let y := Fin.append (Function.update v q b) d
            have hx_emb : ∀ a : Fin (n + k), x (emb a) = y a := by
              intro a
              by_cases ha : a = oldPos
              · subst ha
                have h1 : emb oldPos = newLat := by simp [emb]
                rw [h1]
                have hnew : newLat = Fin.natAdd n (Fin.last k) := by ext; simp [newLat]
                simp only [x, y, oldPos]
                rw [hnew, Fin.append_right, Fin.snoc_last, Fin.append_left, Function.update_self]
              · have h1 : emb a = a.castSucc := by simp [emb, ha]
                rw [h1]
                refine Fin.addCases (fun i => ?_) (fun j => ?_) a ha
                · intro hne_old
                  have hiq : i ≠ q := fun hi => hne_old (by subst hi; rfl)
                  have hc : (Fin.castAdd k i).castSucc = Fin.castAdd (k + 1) i := by ext; simp
                  rw [hc]; simp [x, y, Function.update_of_ne hiq]
                · intro _
                  have hc : (Fin.natAdd n j).castSucc = Fin.natAdd n j.castSucc := by ext; simp
                  rw [hc]; simp [x, y]
            have hx_old : x oldPos.castSucc = v q := by
              have hc : oldPos.castSucc = Fin.castAdd (k + 1) q := by ext; simp [oldPos]
              rw [hc]; simp [x]
            have hx_new : x newLat = b := by
              have hnew : newLat = Fin.natAdd n (Fin.last k) := by ext; simp [newLat]
              simp only [x]; rw [hnew, Fin.append_right, Fin.snoc_last]
            have hbias_eq :
                (∑ a : Fin (n + (k + 1)),
                  (if a = newLat then gbm.bias oldPos
                   else if a = oldPos.castSucc then 0
                   else if h : a.val < n + k then gbm.bias ⟨a.val, h⟩ else 0) * bitVal (x a)) =
                ∑ a : Fin (n + k), gbm.bias a * bitVal (y a) := by
              have hsplit : ∀ f : Fin (n + (k + 1)) → ℂ,
                  (∑ a : Fin (n + (k + 1)), f a) =
                    (∑ a : Fin (n + k), f a.castSucc) + f (Fin.last (n + k)) :=
                Fin.sum_univ_castSucc
              rw [hsplit]
              have hlast :
                  (if Fin.last (n + k) = newLat then gbm.bias oldPos
                   else if Fin.last (n + k) = oldPos.castSucc then 0
                   else if h : (Fin.last (n + k)).val < n + k then gbm.bias ⟨_, h⟩ else 0) *
                    bitVal (x (Fin.last (n + k))) =
                  gbm.bias oldPos * bitVal (y oldPos) := by
                have hyo : y oldPos = b := by
                  have := hx_emb oldPos; simpa [emb, hx_new] using this.symm
                simp [newLat, hx_new, hyo]
              rw [hlast]
              have hcast :
                  (∑ a : Fin (n + k),
                    (if a.castSucc = newLat then gbm.bias oldPos
                     else if a.castSucc = oldPos.castSucc then 0
                     else if h : a.castSucc.val < n + k then gbm.bias ⟨a.castSucc.val, h⟩ else 0) *
                      bitVal (x a.castSucc)) =
                  ∑ a : Fin (n + k), if a = oldPos then 0 else gbm.bias a * bitVal (y a) := by
                refine Finset.sum_congr rfl fun a _ => ?_
                have hne1 : a.castSucc ≠ newLat := Fin.castSucc_ne_last a
                by_cases ha : a = oldPos
                · subst ha; simp [hne1]
                · have hne2 : a.castSucc ≠ oldPos.castSucc :=
                    fun h => ha (Fin.castSucc_injective _ h)
                  have hxa : x a.castSucc = y a := by
                    have := hx_emb a; simpa [emb, ha] using this
                  simp [hne1, hne2, a.isLt, ha, hxa]
              rw [hcast, add_comm]
              conv_rhs => rw [← Finset.add_sum_erase _ _ (Finset.mem_univ oldPos)]
              congr 1
              have hfilt : (Finset.univ.filter fun a : Fin (n + k) => a ≠ oldPos) =
                  Finset.univ.erase oldPos := by ext a; simp [and_comm]
              rw [← hfilt, Finset.sum_filter]
              refine Finset.sum_congr rfl fun a _ => by by_cases h : a = oldPos <;> simp [h]
            have hedges_eq :
                ((eH :: gbm.edges.map fun e => (emb e.1, emb e.2.1, e.2.2)).map
                  fun e => e.2.2 * bitVal (x e.1) * bitVal (x e.2.1)).sum =
                Real.pi * Complex.I * bitVal (v q) * bitVal b +
                (gbm.edges.map fun e => e.2.2 * bitVal (y e.1) * bitVal (y e.2.1)).sum := by
              simp only [List.map_cons, List.sum_cons, eH, hx_old, hx_new, List.map_map]
              congr 1
              congr 1
              refine List.map_congr_left fun e _ => ?_
              simp only [Function.comp_apply, hx_emb]
            change (∑ a : Fin (n + (k + 1)),
                (if a = newLat then gbm.bias oldPos
                 else if a = oldPos.castSucc then 0
                 else if h : a.val < n + k then gbm.bias ⟨a.val, h⟩ else 0) * bitVal (x a)) +
              ((eH :: gbm.edges.map fun e => (emb e.1, emb e.2.1, e.2.2)).map
                fun e => e.2.2 * bitVal (x e.1) * bitVal (x e.2.1)).sum =
              Real.pi * Complex.I * bitVal (v q) * bitVal b +
                ((∑ a : Fin (n + k), gbm.bias a * bitVal (y a)) +
                 (gbm.edges.map fun e => e.2.2 * bitVal (y e.1) * bitVal (y e.2.1)).sum)
            rw [hbias_eq, hedges_eq]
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
