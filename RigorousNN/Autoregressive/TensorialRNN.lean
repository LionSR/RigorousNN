/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.LinearAlgebra.Matrix.Rank
import QICLean.Kraus.Word
import TNLean.MPS.Tensor.Defs
import RigorousNN.RBM.Entanglement

/-!
# Autoregressive Quantum States and Tensorial RNN Representations of MPS

Following Sharir et al. (PRL 2020) and Wu, Rossi, Vicentini, and Carleo
(Phys. Rev. Research 5, L032001, 2023, `arXiv:2206.12363`), this file formalizes:

1. **Autoregressive quantum states (`ARState`)**: conditional-amplitude models on
   `n` qubits with exact unit `ℓ²`-normalization (`ARState.norm_sq_eq_one`) and
   exact universal representation for every normalized `n`-qubit state with `n ≥ 1`
   (`exists_exact_ar_representation`, and up to a unit global phase for all `n` in
   `exists_exact_ar_representation_up_to_phase`).
2. **Open-boundary MPS ↔ Linear Tensorial RNN equivalence**: an exact
   evaluation-preserving bijection (`openMPSLinearRNNEquiv`,
   `openMPS_iff_linearTensorialRNN`) with hidden dimension *exactly* `D` (zero
   overhead), plus an exact translation-invariant realization of every periodic
   `TNLean` MPS `T : MPSTensor 2 D` by a `LinearTensorialRNN L (D * D)`
   (`periodicMPS_to_linearTensorialRNN`).
3. **Right-canonical MPS → exact Autoregressive Tensorial RNN**: every
   right-canonical open-boundary MPS of bond dimension `D` on `n ≥ 1` qubits is
   realized identically by an `ARTensorialRNN n D` of hidden dimension *exactly*
   `D` (`canonicalMPS_to_arTensorialRNN`).
4. **Information-theoretic tightness**: across every prefix cut `prefixCut n k`,
   every `LinearTensorialRNN n D` and `OpenMPS n D` has Schmidt rank at most `D`
   (`linearTensorialRNN_schmidtRank_le`, `openMPS_schmidtRank_le`,
   `linearTensorialRNN_hiddenDim_ge_schmidtRank`), yielding an unconditional
   separation from `RigorousNN.RBM.volumeLawRBM` whenever `D < 2 ^ L`
   (`rbm_volumeLaw_exceeds_linearRNN`).
5. **2D networks without copies and exact 2D area-law entanglement capacity**:
   every `TensorialRNN2D Lx Ly D`, a tensor network of PEPS type, has
   vertical-cut Schmidt rank at most `D ^ Ly`
   (`tensorialRNN2D_areaLaw_schmidtRank_le`), and an explicit `D = 2` network on
   a `2L × L` lattice saturates this bound with Schmidt rank `2 ^ L`
   (`tensorialRNN2D_achieves_areaLaw`). The tensor-RNN of the paper, whose memories are used at
   two later sites, is in `TensorRNN`.
-/

open scoped BigOperators Matrix

namespace RigorousNN
namespace Autoregressive

/-! ### Section 1: Autoregressive Quantum States -/

/-- An `n`-qubit autoregressive quantum state specifying normalized conditional
amplitudes `ψ_k(s | v_0, ..., v_{k-1})` for each site `k : Fin n`. -/
structure ARState (n : ℕ) where
  /-- Conditional amplitude at site `k` given the length-`k` prefix. -/
  cond : (k : Fin n) → (Fin k → Fin 2) → Fin 2 → ℂ
  /-- Conditional `ℓ²`-normalization at every site and prefix. -/
  cond_norm_sq : ∀ (k : Fin n) (pref : Fin k → Fin 2),
    ∑ s : Fin 2, ‖cond k pref s‖ ^ 2 = 1

/-- Prefix `(v_0, ..., v_{k-1})` of a configuration `v : Fin n → Fin 2`. -/
def ARState.prefixOf {n : ℕ} (v : Fin n → Fin 2) (k : Fin n) : Fin k → Fin 2 :=
  fun j => v ⟨j.1, lt_trans j.2 k.2⟩

/-- Wavefunction evaluation `ψ(v) = ∏_k cond k (prefixOf v k) (v k)`. -/
def ARState.eval {n : ℕ} (ar : ARState n) (v : Fin n → Fin 2) : ℂ :=
  ∏ k : Fin n, ar.cond k (ARState.prefixOf v k) (v k)

/-- Splitting `(Fin n → Fin 2) × Fin 2 ≃ (Fin (n + 1) → Fin 2)` via `Fin.snoc`. -/
private def snocEquiv (n : ℕ) : ((Fin n → Fin 2) × Fin 2) ≃ (Fin (n + 1) → Fin 2) where
  toFun p := Fin.snoc p.1 p.2
  invFun v := (Fin.init v, v (Fin.last n))
  left_inv p := by
    ext j
    · simp [Fin.init_snoc]
    · simp [Fin.snoc_last]
  right_inv v := by
    ext i
    refine Fin.lastCases ?_ (fun j => ?_) i
    · simp [Fin.snoc_last]
    · simp [Fin.snoc_castSucc, Fin.init]

/-- The first `n` sites of an autoregressive state on `n + 1` sites. -/
private def ARState.init {n : ℕ} (ar : ARState (n + 1)) : ARState n where
  cond k := ar.cond k.castSucc
  cond_norm_sq k := ar.cond_norm_sq k.castSucc

private lemma ARState.eval_snoc {n : ℕ} (ar : ARState (n + 1)) (pref : Fin n → Fin 2)
    (s : Fin 2) :
    ar.eval (Fin.snoc pref s) = ar.init.eval pref * ar.cond (Fin.last n) pref s := by
  unfold ARState.eval
  rw [Fin.prod_univ_castSucc]
  congr 1
  · refine Finset.prod_congr rfl fun k _ => ?_
    have hpref : ARState.prefixOf (Fin.snoc pref s) k.castSucc = ARState.prefixOf pref k := by
      funext j
      exact Fin.snoc_castSucc (α := fun _ => Fin 2) s pref ⟨j.1, lt_trans j.2 k.2⟩
    rw [hpref, Fin.snoc_castSucc]
    rfl
  · have hpref : ARState.prefixOf (Fin.snoc pref s) (Fin.last n) = pref := by
      funext j
      exact Fin.snoc_castSucc (α := fun _ => Fin 2) s pref j
    rw [hpref, Fin.snoc_last]

/-- Every autoregressive quantum state is automatically unit-normalized in `ℓ²`. -/
theorem ARState.norm_sq_eq_one {n : ℕ} (ar : ARState n) :
    (∑ v : Fin n → Fin 2, ‖ar.eval v‖ ^ 2) = 1 := by
  induction n with
  | zero =>
    have huniq : (Finset.univ : Finset (Fin 0 → Fin 2)) = {Fin.elim0} := by
      ext v
      simp only [Finset.mem_univ, Finset.mem_singleton, true_iff]
      funext i
      exact i.elim0
    rw [huniq, Finset.sum_singleton]
    simp [ARState.eval]
  | succ n ih =>
    rw [← Fintype.sum_equiv (snocEquiv n)
      (fun p => ‖ar.eval (Fin.snoc p.1 p.2)‖ ^ 2) _ (fun _ => rfl)]
    rw [Fintype.sum_prod_type]
    have hinner : ∀ pref : Fin n → Fin 2,
        (∑ s : Fin 2, ‖ar.eval (Fin.snoc pref s)‖ ^ 2) = ‖ar.init.eval pref‖ ^ 2 := by
      intro pref
      simp_rw [ar.eval_snoc pref, norm_mul, mul_pow, ← Finset.mul_sum,
        ar.cond_norm_sq (Fin.last n) pref, mul_one]
    simp_rw [hinner]
    exact ih ar.init

private lemma norm_ofReal_sqrt_sq {x : ℝ} (hx : 0 ≤ x) :
    ‖((Real.sqrt x : ℝ) : ℂ)‖ ^ 2 = x := by
  rw [Complex.norm_real, Real.norm_eq_abs, sq_abs, Real.sq_sqrt hx]

private lemma sum_ite_fin2_unit :
    (∑ s : Fin 2, ‖if s = (0 : Fin 2) then (1 : ℂ) else 0‖ ^ 2) = 1 := by
  rw [Fin.sum_univ_two]
  norm_num

/-- One site at a time: `ψ (p, s) = φ p * c p s`, where `φ p` is the norm of `ψ (p, ·)`. -/
private lemma exists_ar_eval_eq : ∀ {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ)
    (_ : (∑ v, ‖ψ v‖ ^ 2) = 1) (_ : n = 0 → ∀ v, ψ v = 1),
    ∃ ar : ARState n, ∀ v, ar.eval v = ψ v
  | 0, ψ, _, h₀ => ⟨⟨fun k => k.elim0, fun k => k.elim0⟩, fun v => by simp [ARState.eval, h₀ rfl v]⟩
  | n + 1, ψ, hψ, _ => by
    let N : (Fin n → Fin 2) → ℝ := fun p => ∑ s, ‖ψ (Fin.snoc p s)‖ ^ 2
    have hN : ∀ p, 0 ≤ N p := fun p => Finset.sum_nonneg fun s _ => sq_nonneg _
    have hN1 : ∑ p, N p = 1 := by
      rw [← hψ, ← (snocEquiv n).sum_comp, Fintype.sum_prod_type]
      rfl
    obtain ⟨ar, har⟩ := exists_ar_eval_eq (fun p => ((√(N p) : ℝ) : ℂ))
      (by simpa only [norm_ofReal_sqrt_sq (hN _)] using hN1) (by
        rintro rfl v
        rw [Fintype.sum_unique] at hN1
        rw [(congrArg N (Subsingleton.elim v _)).trans hN1, Real.sqrt_one, Complex.ofReal_one])
    let c : (Fin n → Fin 2) → Fin 2 → ℂ := fun p s =>
      if N p = 0 then if s = 0 then 1 else 0 else ψ (Fin.snoc p s) / ((√(N p) : ℝ) : ℂ)
    have hc : ∀ p, ∑ s, ‖c p s‖ ^ 2 = 1 := fun p => by
      by_cases h : N p = 0
      · simp only [c, h, ↓reduceIte]
        exact sum_ite_fin2_unit
      · simp only [c, h, ↓reduceIte, norm_div, div_pow, norm_ofReal_sqrt_sq (hN p),
          ← Finset.sum_div]
        exact div_self h
    have hcN : ∀ p s, ((√(N p) : ℝ) : ℂ) * c p s = ψ (Fin.snoc p s) := fun p s => by
      by_cases h : N p = 0
      · have h0 := (Finset.sum_eq_zero_iff_of_nonneg fun s _ => sq_nonneg _).mp h s
          (Finset.mem_univ s)
        rw [h, Real.sqrt_zero, Complex.ofReal_zero, zero_mul,
          norm_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp h0)]
      · simp only [c, h, ↓reduceIte]
        exact mul_div_cancel₀ _ (Complex.ofReal_ne_zero.mpr
          (Real.sqrt_ne_zero'.mpr ((hN p).lt_of_ne' h)))
    let ar₁ : ARState (n + 1) :=
      { cond := Fin.lastCases c ar.cond
        cond_norm_sq := Fin.lastCases (by simpa using hc) fun k => by
          simpa using ar.cond_norm_sq k }
    have h₁ : ar₁.init = ar := by
      simp [ar₁, ARState.init]
    refine ⟨ar₁, fun v => ?_⟩
    rw [← Fin.snoc_init_self v, ARState.eval_snoc, h₁, har, ← hcN]
    simp [ar₁]

/-- **Exact universal autoregressive factorization**: every unit-normalized
`n`-qubit quantum state with `n ≥ 1` is realized identically by an `ARState n`.
(For `n = 0`, every `ARState 0` evaluates identically to `1`, so `0 < n` is
necessary for exact equality without a global phase; see
`exists_exact_ar_representation_up_to_phase`.) -/
theorem exists_exact_ar_representation {n : ℕ} (hn : 0 < n) (ψ : (Fin n → Fin 2) → ℂ)
    (hψ : (∑ v : Fin n → Fin 2, ‖ψ v‖ ^ 2) = 1) :
    ∃ ar : ARState n, ∀ v : Fin n → Fin 2, ar.eval v = ψ v :=
  exists_ar_eval_eq ψ hψ fun h => absurd h hn.ne'

/-- Universal autoregressive factorization for all `n : ℕ` (including `n = 0`) up to
a unit global phase `ζ`. -/
theorem exists_exact_ar_representation_up_to_phase {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ)
    (hψ : (∑ v : Fin n → Fin 2, ‖ψ v‖ ^ 2) = 1) :
    ∃ (ζ : ℂ) (ar : ARState n), ‖ζ‖ = 1 ∧ ∀ v : Fin n → Fin 2, ζ * ar.eval v = ψ v := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · refine ⟨ψ Fin.elim0, ⟨fun k => k.elim0, fun k => k.elim0⟩, ?_, fun v => ?_⟩
    · have huniq : (Finset.univ : Finset (Fin 0 → Fin 2)) = {Fin.elim0} := by
        ext u; simp only [Finset.mem_univ, Finset.mem_singleton, true_iff]
        funext i; exact i.elim0
      rw [huniq, Finset.sum_singleton] at hψ
      nlinarith [norm_nonneg (ψ Fin.elim0)]
    · have hv : v = Fin.elim0 := by funext i; exact i.elim0
      subst hv
      simp [ARState.eval]
  · rcases exists_exact_ar_representation hn ψ hψ with ⟨ar, har⟩
    exact ⟨1, ar, by simp, fun v => by simp [har v]⟩

/-! ### Section 2: Open-Boundary MPS ↔ Linear Tensorial RNN -/

/-- Open-boundary Matrix Product State on `n` sites of bond dimension `D` and local dimension `d`,
by default on qubits. -/
structure OpenMPS (n D : ℕ) (d : ℕ := 2) where
  /-- Left boundary row vector. -/
  leftVec : Fin D → ℂ
  /-- Site-dependent `D × D` transfer matrices `A_k^{s}`. -/
  tensors : Fin n → Fin d → Matrix (Fin D) (Fin D) ℂ
  /-- Right boundary column vector. -/
  rightVec : Fin D → ℂ

/-- Left-contracted prefix vector `leftVec ᵥ* A_0^{v_0} ⋯ A_{k-1}^{v_{k-1}}`. -/
def OpenMPS.prefixVec {n D d : ℕ} (mps : OpenMPS n D d) (v : Fin n → Fin d) :
    (k : ℕ) → k ≤ n → (Fin D → ℂ)
  | 0, _ => mps.leftVec
  | k + 1, hk =>
      mps.prefixVec v k (Nat.le_of_succ_le hk) ᵥ* mps.tensors ⟨k, hk⟩ (v ⟨k, hk⟩)

/-- Amplitude evaluation of an open-boundary MPS on configuration `v`. -/
def OpenMPS.eval {n D d : ℕ} (mps : OpenMPS n D d) (v : Fin n → Fin d) : ℂ :=
  dotProduct (mps.prefixVec v n le_rfl) mps.rightVec

/-- Linear Tensorial Recurrent Neural Network on `n` qubits of hidden dimension `D`
with bilinear recurrence `h_{k+1} = h_k ᵥ* W_k(v_k)` and linear readout. -/
structure LinearTensorialRNN (n D : ℕ) where
  /-- Initial hidden state `h_0`. -/
  h0 : Fin D → ℂ
  /-- Site- and spin-dependent transition matrices `W_k(s)`. -/
  W : Fin n → Fin 2 → Matrix (Fin D) (Fin D) ℂ
  /-- Final readout vector. -/
  readout : Fin D → ℂ

/-- Hidden state `h_k` after processing the first `k` spins of `v`. -/
def LinearTensorialRNN.hiddenState {n D : ℕ} (rnn : LinearTensorialRNN n D)
    (v : Fin n → Fin 2) : (k : ℕ) → k ≤ n → (Fin D → ℂ)
  | 0, _ => rnn.h0
  | k + 1, hk =>
      rnn.hiddenState v k (Nat.le_of_succ_le hk) ᵥ* rnn.W ⟨k, hk⟩ (v ⟨k, hk⟩)

/-- Amplitude evaluation `⟨h_n, readout⟩` of a Linear Tensorial RNN. -/
def LinearTensorialRNN.eval {n D : ℕ} (rnn : LinearTensorialRNN n D)
    (v : Fin n → Fin 2) : ℂ :=
  dotProduct (rnn.hiddenState v n le_rfl) rnn.readout

/-- Exact parameter-level bijection `OpenMPS n D ≃ LinearTensorialRNN n D`
with hidden dimension *exactly* `D` (zero overhead). -/
def openMPSLinearRNNEquiv (n D : ℕ) : OpenMPS n D ≃ LinearTensorialRNN n D where
  toFun mps := ⟨mps.leftVec, mps.tensors, mps.rightVec⟩
  invFun rnn := ⟨rnn.h0, rnn.W, rnn.readout⟩
  left_inv _ := rfl
  right_inv _ := rfl

lemma openMPSLinearRNNEquiv_hiddenState {n D : ℕ} (mps : OpenMPS n D)
    (v : Fin n → Fin 2) :
    ∀ (k : ℕ) (hk : k ≤ n),
      (openMPSLinearRNNEquiv n D mps).hiddenState v k hk = mps.prefixVec v k hk
  | 0, _ => rfl
  | k + 1, hk => by
    rw [LinearTensorialRNN.hiddenState, OpenMPS.prefixVec,
      openMPSLinearRNNEquiv_hiddenState mps v k (Nat.le_of_succ_le hk)]
    rfl

/-- The bijection `openMPSLinearRNNEquiv` preserves wavefunctions identically. -/
@[simp] lemma openMPSLinearRNNEquiv_eval {n D : ℕ} (mps : OpenMPS n D)
    (v : Fin n → Fin 2) :
    (openMPSLinearRNNEquiv n D mps).eval v = mps.eval v := by
  simp only [LinearTensorialRNN.eval, OpenMPS.eval,
    openMPSLinearRNNEquiv_hiddenState mps v n le_rfl]
  rfl

/-- An `n`-qubit state is realized by an open-boundary MPS of bond dimension `D`
if and only if it is realized by a Linear Tensorial RNN of hidden dimension `D`. -/
theorem openMPS_iff_linearTensorialRNN {n D : ℕ} (ψ : (Fin n → Fin 2) → ℂ) :
    (∃ mps : OpenMPS n D, ∀ v : Fin n → Fin 2, mps.eval v = ψ v) ↔
    (∃ rnn : LinearTensorialRNN n D, ∀ v : Fin n → Fin 2, rnn.eval v = ψ v) := by
  constructor
  · rintro ⟨mps, hmps⟩
    exact ⟨openMPSLinearRNNEquiv n D mps, fun v => by rw [openMPSLinearRNNEquiv_eval, hmps v]⟩
  · rintro ⟨rnn, hrnn⟩
    refine ⟨(openMPSLinearRNNEquiv n D).symm rnn, fun v => ?_⟩
    rw [← openMPSLinearRNNEquiv_eval, Equiv.apply_symm_apply, hrnn v]

/-- Every periodic `TNLean` MPS `T : MPSTensor 2 D` on `L` sites is realized
identically by a translation-invariant `LinearTensorialRNN L (D * D)`. -/
theorem periodicMPS_to_linearTensorialRNN (L D : ℕ) (T : MPSTensor 2 D) :
    ∃ rnn : LinearTensorialRNN L (D * D),
      (∀ k₁ k₂ : Fin L, rnn.W k₁ = rnn.W k₂) ∧
      ∀ v : Fin L → Fin 2, rnn.eval v = T.mpv v := by
  let e : Fin D × Fin D ≃ Fin (D * D) := finProdFinEquiv
  let idVec : Fin (D * D) → ℂ := fun p => if (e.symm p).1 = (e.symm p).2 then 1 else 0
  let stepMat : Fin 2 → Matrix (Fin (D * D)) (Fin (D * D)) ℂ := fun s p q =>
    if (e.symm p).1 = (e.symm q).1 then T s (e.symm p).2 (e.symm q).2 else 0
  let rnn : LinearTensorialRNN L (D * D) :=
    { h0 := idVec
      W := fun _ => stepMat
      readout := idVec }
  refine ⟨rnn, fun _ _ => rfl, fun v => ?_⟩
  have hstate : ∀ (k : ℕ) (hk : k ≤ L) (a b : Fin D),
      rnn.hiddenState v k hk (e (a, b)) =
        Kraus.evalWord T ((List.ofFn v).take k) a b := by
    intro k
    induction k with
    | zero =>
      intro hk a b
      simp [rnn, LinearTensorialRNN.hiddenState, idVec, Matrix.one_apply]
    | succ k ih =>
      intro hk a b
      have hk_le : k ≤ L := Nat.le_of_succ_le hk
      change (rnn.hiddenState v k hk_le ᵥ* stepMat (v ⟨k, hk⟩)) (e (a, b)) = _
      rw [Matrix.vecMul, dotProduct]
      rw [← Fintype.sum_equiv e
        (fun p : Fin D × Fin D =>
          rnn.hiddenState v k hk_le (e p) * stepMat (v ⟨k, hk⟩) (e p) (e (a, b)))
        _ (fun _ => rfl)]
      rw [Fintype.sum_prod_type]
      have hterm : ∀ a' b' : Fin D,
          rnn.hiddenState v k hk_le (e (a', b')) *
            stepMat (v ⟨k, hk⟩) (e (a', b')) (e (a, b)) =
          if a' = a then
            Kraus.evalWord T ((List.ofFn v).take k) a' b' * T (v ⟨k, hk⟩) b' b
          else 0 := by
        intro a' b'
        rw [ih hk_le a' b']
        simp only [stepMat, Equiv.symm_apply_apply]
        split_ifs <;> ring
      simp_rw [hterm]
      rw [Finset.sum_eq_single a]
      · simp only [↓reduceIte]
        have htake : (List.ofFn v).take (k + 1) = (List.ofFn v).take k ++ [v ⟨k, hk⟩] := by
          rw [List.take_add_one]
          have hlen : k < (List.ofFn v).length := by simp; omega
          rw [List.getElem?_eq_getElem hlen, List.getElem_ofFn]
          simp
        rw [htake, Kraus.evalWord_append, Kraus.evalWord_cons, Kraus.evalWord_nil,
          Matrix.mul_one, Matrix.mul_apply]
      · intro a' _ ha'
        simp [ha']
      · intro h; exact absurd (Finset.mem_univ a) h
  unfold LinearTensorialRNN.eval
  rw [dotProduct]
  rw [← Fintype.sum_equiv e
    (fun p : Fin D × Fin D => rnn.hiddenState v L le_rfl (e p) * idVec (e p))
    _ (fun _ => rfl)]
  rw [Fintype.sum_prod_type]
  have htakeL : (List.ofFn v).take L = List.ofFn v := by
    rw [List.take_of_length_le (by simp)]
  simp only [hstate L le_rfl, htakeL, idVec, Equiv.symm_apply_apply, mul_ite, mul_one, mul_zero]
  simp only [MPTensor.mpv_eq, MPTensor.coeff_eq, Matrix.trace, Matrix.diag]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Finset.sum_eq_single a]
  · simp
  · intro b _ hb; simp [Ne.symm hb]
  · intro h; exact absurd (Finset.mem_univ a) h

/-! ### Section 3: Right-Canonical MPS → Exact Autoregressive Tensorial RNN -/

/-- Squared Euclidean norm `∑ α, ‖x α‖ ^ 2` of a complex hidden vector `x : Fin D → ℂ`. -/
noncomputable def vecNormSq {D : ℕ} (x : Fin D → ℂ) : ℝ :=
  ∑ α : Fin D, ‖x α‖ ^ 2

private lemma vecNormSq_nonneg {D : ℕ} (x : Fin D → ℂ) : 0 ≤ vecNormSq x :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

private lemma vecNormSq_zero {D : ℕ} : vecNormSq (0 : Fin D → ℂ) = 0 := by
  simp [vecNormSq]

private lemma vecNormSq_eq_zero_iff {D : ℕ} (x : Fin D → ℂ) : vecNormSq x = 0 ↔ x = 0 := by
  unfold vecNormSq
  rw [Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)]
  constructor
  · intro h
    funext α
    exact norm_eq_zero.mp (sq_eq_zero_iff.mp (h α (Finset.mem_univ α)))
  · rintro rfl α _
    simp

lemma vecNormSq_smul {D : ℕ} (c : ℂ) (x : Fin D → ℂ) :
    vecNormSq (c • x) = ‖c‖ ^ 2 * vecNormSq x := by
  unfold vecNormSq
  simp_rw [Pi.smul_apply, smul_eq_mul, norm_mul, mul_pow, ← Finset.mul_sum]

private lemma ofReal_norm_sq (z : ℂ) : ((‖z‖ : ℂ) ^ 2) = z * star z := by
  change ((‖z‖ : ℂ) ^ 2) = z * (starRingEnd ℂ) z
  rw [Complex.mul_conj, Complex.normSq_eq_norm_sq, Complex.ofReal_pow]

private lemma ofReal_vecNormSq {D : ℕ} (x : Fin D → ℂ) :
    ((vecNormSq x : ℝ) : ℂ) = ∑ α : Fin D, x α * star (x α) := by
  unfold vecNormSq
  push_cast
  refine Finset.sum_congr rfl fun α _ => ofReal_norm_sq (x α)

/-- Right-isometry preserves squared Euclidean norm summed over `s : Fin d`. -/
lemma sum_vecNormSq_vecMul {d d₁ d₂ : ℕ}
    (W : Fin d → Matrix (Fin d₁) (Fin d₂) ℂ)
    (hiso : ∑ s : Fin d, W s * (W s)ᴴ = 1) (h : Fin d₁ → ℂ) :
    (∑ s : Fin d, vecNormSq (h ᵥ* W s)) = vecNormSq h := by
  apply Complex.ofReal_injective
  push_cast
  simp_rw [ofReal_vecNormSq]
  have hterm : ∀ s : Fin d,
      (∑ β : Fin d₂, (h ᵥ* W s) β * star ((h ᵥ* W s) β)) =
        ∑ α : Fin d₁, ∑ γ : Fin d₁, h α * star (h γ) * (W s * (W s)ᴴ) α γ := by
    intro s
    have hmul : ∀ β : Fin d₂,
        (h ᵥ* W s) β * star ((h ᵥ* W s) β) =
          ∑ α : Fin d₁, ∑ γ : Fin d₁,
            h α * star (h γ) * (W s α β * (W s)ᴴ β γ) := by
      intro β
      simp only [Matrix.vecMul, dotProduct, star_sum, star_mul', Matrix.conjTranspose_apply]
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun α _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun γ _ => by ring
    simp_rw [hmul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun α _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun γ _ => ?_
    rw [← Finset.mul_sum, Matrix.mul_apply]
  simp_rw [hterm]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun α _ => ?_
  rw [Finset.sum_comm]
  have hinner : ∀ γ : Fin d₁,
      (∑ s : Fin d, h α * star (h γ) * (W s * (W s)ᴴ) α γ) =
        h α * star (h γ) * (if α = γ then 1 else 0) := by
    intro γ
    rw [← Finset.mul_sum]
    have hent : (∑ s : Fin d, (W s * (W s)ᴴ) α γ) =
        (1 : Matrix (Fin d₁) (Fin d₁) ℂ) α γ := by
      rw [← Matrix.sum_apply, hiso]
    rw [hent, Matrix.one_apply]
  simp_rw [hinner, mul_ite, mul_one, mul_zero]
  rw [Finset.sum_eq_single α]
  · simp
  · intro γ _ hγ; simp [Ne.symm hγ]
  · intro hmem; exact absurd (Finset.mem_univ α) hmem

/-- Final-site right-isometry preserves squared norm summed over `s : Fin 2`. -/
private lemma sum_dotProduct_norm_sq_of_last_iso {D : ℕ}
    (W : Fin 2 → Matrix (Fin D) (Fin D) ℂ) (r : Fin D → ℂ)
    (hiso : ∀ α β : Fin D,
      ∑ s : Fin 2, (W s *ᵥ r) α * star ((W s *ᵥ r) β) = if α = β then 1 else 0)
    (h : Fin D → ℂ) :
    (∑ s : Fin 2, ‖dotProduct (h ᵥ* W s) r‖ ^ 2) = vecNormSq h := by
  apply Complex.ofReal_injective
  push_cast
  rw [ofReal_vecNormSq]
  simp_rw [ofReal_norm_sq]
  have hterm : ∀ s : Fin 2,
      dotProduct (h ᵥ* W s) r * star (dotProduct (h ᵥ* W s) r) =
        ∑ α : Fin D, ∑ β : Fin D,
          h α * star (h β) * ((W s *ᵥ r) α * star ((W s *ᵥ r) β)) := by
    intro s
    rw [← Matrix.dotProduct_mulVec]
    simp only [dotProduct, star_sum, star_mul']
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun α _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun β _ => by ring
  simp_rw [hterm]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun α _ => ?_
  rw [Finset.sum_comm]
  have hinner : ∀ β : Fin D,
      (∑ s : Fin 2, h α * star (h β) * ((W s *ᵥ r) α * star ((W s *ᵥ r) β))) =
        h α * star (h β) * (if α = β then 1 else 0) := by
    intro β
    rw [← Finset.mul_sum, hiso α β]
  simp_rw [hinner, mul_ite, mul_one, mul_zero]
  rw [Finset.sum_eq_single α]
  · simp
  · intro β _ hβ; simp [Ne.symm hβ]
  · intro hmem; exact absurd (Finset.mem_univ α) hmem

/-- Right-canonical normalization of an open-boundary MPS: unit-norm left vector,
right-isometric bulk tensors `∑_s A_k^s (A_k^s)ᴴ = I`, and right-isometric final
contracted vectors `∑_s (A_{n-1}^s r)(A_{n-1}^s r)ᴴ = I`. -/
def OpenMPS.IsRightCanonical {n D : ℕ} (mps : OpenMPS n D) : Prop :=
  (∑ α : Fin D, ‖mps.leftVec α‖ ^ 2 = 1) ∧
  (∀ k : Fin n, k.1 + 1 < n →
    ∑ s : Fin 2, mps.tensors k s * (mps.tensors k s)ᴴ = 1) ∧
  (∀ (hn : 0 < n), ∀ α β : Fin D,
    ∑ s : Fin 2,
      (mps.tensors ⟨n - 1, Nat.sub_lt hn Nat.one_pos⟩ s *ᵥ mps.rightVec) α *
      star ((mps.tensors ⟨n - 1, Nat.sub_lt hn Nat.one_pos⟩ s *ᵥ mps.rightVec) β) =
      if α = β then 1 else 0)

/-- Renormalized Autoregressive Tensorial RNN of hidden dimension `D` on `n`
qubits, equipped with right-isometric transition tensors so that sequential
renormalization produces an exact normalized `ARState n`. -/
structure ARTensorialRNN (n D : ℕ) where
  /-- Unit-normalized initial hidden vector `h_0`. -/
  h0 : Fin D → ℂ
  /-- Site- and spin-dependent bilinear update tensors `W_k(s)`. -/
  W : Fin n → Fin 2 → Matrix (Fin D) (Fin D) ℂ
  /-- Final readout vector. -/
  readout : Fin D → ℂ
  /-- Unit norm of the initial hidden state. -/
  h0_norm_sq : ∑ α : Fin D, ‖h0 α‖ ^ 2 = 1
  /-- Bulk right-isometry condition. -/
  W_right_iso : ∀ k : Fin n, k.1 + 1 < n →
    ∑ s : Fin 2, W k s * (W k s)ᴴ = 1
  /-- Last-site right-isometry condition. -/
  last_right_iso : ∀ (hn : 0 < n), ∀ α β : Fin D,
    ∑ s : Fin 2,
      (W ⟨n - 1, Nat.sub_lt hn Nat.one_pos⟩ s *ᵥ readout) α *
      star ((W ⟨n - 1, Nat.sub_lt hn Nat.one_pos⟩ s *ᵥ readout) β) =
      if α = β then 1 else 0

/-- Renormalized hidden state recursion along a length-`k` prefix:
`h_{k+1} = (‖h_k ᵥ* W_k(v_k)‖)⁻¹ • (h_k ᵥ* W_k(v_k))` (or `0` on zero norm). -/
noncomputable def ARTensorialRNN.hiddenState {n D : ℕ} (rnn : ARTensorialRNN n D) :
    (k : ℕ) → k ≤ n → (Fin k → Fin 2) → (Fin D → ℂ)
  | 0, _, _ => rnn.h0
  | k + 1, hk, pref =>
      let prev := rnn.hiddenState k (Nat.le_of_succ_le hk) (Fin.init pref)
      let raw := prev ᵥ* rnn.W ⟨k, hk⟩ (pref (Fin.last k))
      let nsq := vecNormSq raw
      if nsq = 0 then 0 else (((Real.sqrt nsq)⁻¹ : ℝ) : ℂ) • raw

lemma ARTensorialRNN.hiddenState_norm_sq_zero_or_one {n D : ℕ}
    (rnn : ARTensorialRNN n D) :
    ∀ (k : ℕ) (hk : k ≤ n) (pref : Fin k → Fin 2),
      vecNormSq (rnn.hiddenState k hk pref) = 0 ∨
        vecNormSq (rnn.hiddenState k hk pref) = 1
  | 0, _, _ => Or.inr rnn.h0_norm_sq
  | k + 1, hk, pref => by
    dsimp only [ARTensorialRNN.hiddenState]
    set raw := rnn.hiddenState k (Nat.le_of_succ_le hk) (Fin.init pref) ᵥ*
      rnn.W ⟨k, hk⟩ (pref (Fin.last k))
    by_cases h0 : vecNormSq raw = 0
    · left
      simp [h0, vecNormSq_zero]
    · right
      simp only [h0, ↓reduceIte]
      rw [vecNormSq_smul, Complex.norm_real, Real.norm_eq_abs, sq_abs, inv_pow,
        Real.sq_sqrt (vecNormSq_nonneg raw)]
      exact inv_mul_cancel₀ h0

/-- The exact autoregressive quantum state `ARState n` induced by an
`ARTensorialRNN n D`. -/
noncomputable def ARTensorialRNN.toARState {n D : ℕ}
    (rnn : ARTensorialRNN n D) : ARState n where
  cond k pref s :=
    let h := rnn.hiddenState k.1 (Nat.le_of_lt k.2) pref
    if k.1 + 1 < n then
      if vecNormSq h = 0 then (if s = 0 then 1 else 0)
      else ((Real.sqrt (vecNormSq (h ᵥ* rnn.W k s)) : ℝ) : ℂ)
    else
      if vecNormSq h = 0 then (if s = 0 then 1 else 0)
      else dotProduct (h ᵥ* rnn.W k s) rnn.readout
  cond_norm_sq k pref := by
    dsimp only
    set h := rnn.hiddenState k.1 (Nat.le_of_lt k.2) pref
    by_cases hlt : k.1 + 1 < n
    · simp only [hlt, ↓reduceIte]
      by_cases hh0 : vecNormSq h = 0
      · simp only [hh0, ↓reduceIte]
        exact sum_ite_fin2_unit
      · simp only [hh0, ↓reduceIte]
        have hh1 : vecNormSq h = 1 :=
          (rnn.hiddenState_norm_sq_zero_or_one k.1 (Nat.le_of_lt k.2) pref).resolve_left hh0
        have hterm : ∀ s : Fin 2,
            ‖((Real.sqrt (vecNormSq (h ᵥ* rnn.W k s)) : ℝ) : ℂ)‖ ^ 2 =
              vecNormSq (h ᵥ* rnn.W k s) := fun s =>
          norm_ofReal_sqrt_sq (vecNormSq_nonneg _)
        simp_rw [hterm]
        rw [sum_vecNormSq_vecMul (rnn.W k) (rnn.W_right_iso k hlt) h, hh1]
    · simp only [hlt, ↓reduceIte]
      by_cases hh0 : vecNormSq h = 0
      · simp only [hh0, ↓reduceIte]
        exact sum_ite_fin2_unit
      · simp only [hh0, ↓reduceIte]
        have hh1 : vecNormSq h = 1 :=
          (rnn.hiddenState_norm_sq_zero_or_one k.1 (Nat.le_of_lt k.2) pref).resolve_left hh0
        have hn : 0 < n := Nat.zero_lt_of_lt k.2
        have hk_eq : k = ⟨n - 1, Nat.sub_lt hn Nat.one_pos⟩ := by
          ext; dsimp; omega
        rw [hk_eq, sum_dotProduct_norm_sq_of_last_iso _ rnn.readout (rnn.last_right_iso hn) h, hh1]

/-- Wavefunction evaluation of an Autoregressive Tensorial RNN. -/
noncomputable def ARTensorialRNN.eval {n D : ℕ} (rnn : ARTensorialRNN n D)
    (v : Fin n → Fin 2) : ℂ :=
  rnn.toARState.eval v

private lemma OpenMPS.prefixVec_congr_idx {n D : ℕ} (mps : OpenMPS n D) (v : Fin n → Fin 2)
    {k₁ k₂ : ℕ} (h : k₁ = k₂) (h₁ : k₁ ≤ n) (h₂ : k₂ ≤ n) :
    mps.prefixVec v k₁ h₁ = mps.prefixVec v k₂ h₂ := by
  subst h; rfl

/-- **Wu--Rossi--Vicentini--Carleo (PRR 2023) exact MPS-to-AR-RNN theorem**:
every right-canonical open-boundary MPS of bond dimension `D` on `n ≥ 1` qubits
is realized identically by an `ARTensorialRNN n D` of hidden dimension *exactly*
`D`, which is automatically unit-normalized in `ℓ²`. -/
theorem canonicalMPS_to_arTensorialRNN {n D : ℕ} (hn : 0 < n) (mps : OpenMPS n D)
    (hcan : mps.IsRightCanonical) :
    ∃ rnn : ARTensorialRNN n D,
      (∀ v : Fin n → Fin 2, rnn.eval v = mps.eval v) ∧
      (∑ v : Fin n → Fin 2, ‖rnn.eval v‖ ^ 2) = 1 := by
  let rnn : ARTensorialRNN n D :=
    { h0 := mps.leftVec
      W := mps.tensors
      readout := mps.rightVec
      h0_norm_sq := hcan.1
      W_right_iso := hcan.2.1
      last_right_iso := hcan.2.2 }
  refine ⟨rnn, fun v => ?_, rnn.toARState.norm_sq_eq_one⟩
  let prefOf : (m : ℕ) → m ≤ n → Fin m → Fin 2 :=
    fun m hm j => v ⟨j.1, lt_of_lt_of_le j.2 hm⟩
  let prefProd : (m : ℕ) → m ≤ n → ℂ := fun m hm =>
    ∏ j : Fin m, rnn.toARState.cond ⟨j.1, lt_of_lt_of_le j.2 hm⟩
      (ARState.prefixOf v ⟨j.1, lt_of_lt_of_le j.2 hm⟩) (v ⟨j.1, lt_of_lt_of_le j.2 hm⟩)
  have htel : ∀ (m : ℕ) (hm : m < n),
      prefProd m (Nat.le_of_lt hm) •
          rnn.hiddenState m (Nat.le_of_lt hm) (prefOf m (Nat.le_of_lt hm)) =
        mps.prefixVec v m (Nat.le_of_lt hm) ∧
      (vecNormSq (rnn.hiddenState m (Nat.le_of_lt hm) (prefOf m (Nat.le_of_lt hm))) = 0 →
        prefProd m (Nat.le_of_lt hm) = 0) := by
    intro m
    induction m with
    | zero =>
      intro hm
      refine ⟨?_, fun h0 => ?_⟩
      · simp [prefProd, ARTensorialRNN.hiddenState, OpenMPS.prefixVec, rnn]
      · have h1 : vecNormSq mps.leftVec = 1 := hcan.1
        change vecNormSq mps.leftVec = 0 at h0
        rw [h1] at h0
        exact absurd h0 one_ne_zero
    | succ m ih =>
      intro hm
      have hm_lt : m < n := Nat.lt_of_succ_lt hm
      rcases ih hm_lt with ⟨ih_vec, ih_zero⟩
      set h_m := rnn.hiddenState m (Nat.le_of_lt hm_lt) (prefOf m (Nat.le_of_lt hm_lt))
      set raw := h_m ᵥ* mps.tensors ⟨m, hm_lt⟩ (v ⟨m, hm_lt⟩)
      have hinit : Fin.init (prefOf (m + 1) (Nat.le_of_lt hm)) =
          prefOf m (Nat.le_of_lt hm_lt) := rfl
      have hlast : prefOf (m + 1) (Nat.le_of_lt hm) (Fin.last m) = v ⟨m, hm_lt⟩ := rfl
      have hstate_step :
          rnn.hiddenState (m + 1) (Nat.le_of_lt hm) (prefOf (m + 1) (Nat.le_of_lt hm)) =
            if vecNormSq raw = 0 then 0 else (((Real.sqrt (vecNormSq raw))⁻¹ : ℝ) : ℂ) • raw := by
        dsimp only [ARTensorialRNN.hiddenState]
        rw [hinit, hlast]
      have hprod_step :
          prefProd (m + 1) (Nat.le_of_lt hm) =
            prefProd m (Nat.le_of_lt hm_lt) *
              (if vecNormSq h_m = 0 then (if v ⟨m, hm_lt⟩ = 0 then 1 else 0)
               else ((Real.sqrt (vecNormSq raw) : ℝ) : ℂ)) := by
        dsimp only [prefProd]
        rw [Fin.prod_univ_castSucc]
        congr 1
        simp only [ARTensorialRNN.toARState, Fin.val_last, hm, ↓reduceIte]
        rfl
      rw [hstate_step, hprod_step]
      by_cases hh0 : vecNormSq h_m = 0
      · have hhm : h_m = 0 := (vecNormSq_eq_zero_iff h_m).mp hh0
        have hraw0 : raw = 0 := by simp [raw, hhm]
        have hnsq0 : vecNormSq raw = 0 := by rw [hraw0, vecNormSq_zero]
        have hp0 : prefProd m (Nat.le_of_lt hm_lt) = 0 := ih_zero hh0
        have hpm0 : mps.prefixVec v m (Nat.le_of_lt hm_lt) = 0 := by
          rw [← ih_vec, hp0, zero_smul]
        refine ⟨?_, fun _ => by simp [hp0]⟩
        simp [OpenMPS.prefixVec, hnsq0, hpm0]
      · simp only [hh0, ↓reduceIte]
        by_cases hraw0 : vecNormSq raw = 0
        · have hraw_eq : raw = 0 := (vecNormSq_eq_zero_iff raw).mp hraw0
          refine ⟨?_, fun _ => by simp [hraw0]⟩
          simp only [hraw0, ↓reduceIte, smul_zero, OpenMPS.prefixVec]
          rw [← ih_vec, Matrix.smul_vecMul]
          change 0 = prefProd m (Nat.le_of_lt hm_lt) • raw
          rw [hraw_eq, smul_zero]
        · simp only [hraw0, ↓reduceIte]
          have hpos : 0 < vecNormSq raw :=
            lt_of_le_of_ne (vecNormSq_nonneg raw) (Ne.symm hraw0)
          have hsqrt_ne : Real.sqrt (vecNormSq raw) ≠ 0 :=
            ne_of_gt (Real.sqrt_pos.mpr hpos)
          refine ⟨?_, fun hnorm0 => ?_⟩
          · rw [smul_smul, mul_assoc, ← Complex.ofReal_mul, mul_inv_cancel₀ hsqrt_ne,
              Complex.ofReal_one, mul_one, OpenMPS.prefixVec, ← ih_vec, Matrix.smul_vecMul]
          · exfalso
            rw [vecNormSq_smul, Complex.norm_real, Real.norm_eq_abs, sq_abs, inv_pow,
              Real.sq_sqrt (vecNormSq_nonneg raw), inv_mul_cancel₀ hraw0] at hnorm0
            exact one_ne_zero hnorm0
  have hsplit : rnn.eval v =
      prefProd (n - 1) (Nat.sub_le n 1) *
      rnn.toARState.cond ⟨n - 1, Nat.sub_lt hn Nat.one_pos⟩
        (ARState.prefixOf v ⟨n - 1, Nat.sub_lt hn Nat.one_pos⟩)
        (v ⟨n - 1, Nat.sub_lt hn Nat.one_pos⟩) := by
    have hpred : n - 1 + 1 = n := Nat.sub_add_cancel hn
    unfold ARTensorialRNN.eval ARState.eval
    let e : Fin (n - 1 + 1) ≃ Fin n := finCongr hpred
    rw [← Fintype.prod_equiv e
      (fun i => rnn.toARState.cond (e i) (ARState.prefixOf v (e i)) (v (e i)))
      _ (fun _ => rfl)]
    rw [Fin.prod_univ_castSucc]
    rfl
  have hmp_split : mps.eval v =
      dotProduct (mps.prefixVec v (n - 1) (Nat.sub_le n 1) ᵥ*
        mps.tensors ⟨n - 1, Nat.sub_lt hn Nat.one_pos⟩
          (v ⟨n - 1, Nat.sub_lt hn Nat.one_pos⟩))
        mps.rightVec := by
    have hpred : n - 1 + 1 = n := Nat.sub_add_cancel hn
    have hvec : mps.prefixVec v n le_rfl =
        mps.prefixVec v (n - 1) (Nat.sub_le n 1) ᵥ*
          mps.tensors ⟨n - 1, Nat.sub_lt hn Nat.one_pos⟩
            (v ⟨n - 1, Nat.sub_lt hn Nat.one_pos⟩) :=
      mps.prefixVec_congr_idx v hpred.symm le_rfl hpred.le
    unfold OpenMPS.eval
    rw [hvec]
  rcases htel (n - 1) (Nat.sub_lt hn Nat.one_pos) with ⟨hvec_last, hzero_last⟩
  set klast : Fin n := ⟨n - 1, Nat.sub_lt hn Nat.one_pos⟩
  have hnotlt : ¬ klast.1 + 1 < n := by simp [klast]; omega
  set h_last := rnn.hiddenState (n - 1) (Nat.sub_le n 1) (prefOf (n - 1) (Nat.sub_le n 1))
  rw [hsplit, hmp_split]
  have hcond_last : rnn.toARState.cond klast (ARState.prefixOf v klast) (v klast) =
      if vecNormSq h_last = 0 then (if v klast = 0 then 1 else 0)
      else dotProduct (h_last ᵥ* mps.tensors klast (v klast)) mps.rightVec := by
    simp only [ARTensorialRNN.toARState, hnotlt, ↓reduceIte]
    rfl
  rw [hcond_last]
  by_cases hh0 : vecNormSq h_last = 0
  · have hp0 : prefProd (n - 1) (Nat.sub_le n 1) = 0 := hzero_last hh0
    have hpm0 : mps.prefixVec v (n - 1) (Nat.sub_le n 1) = 0 := by
      rw [← hvec_last, hp0, zero_smul]
    simp [hp0, hpm0]
  · simp only [hh0, ↓reduceIte]
    rw [← smul_eq_mul, ← smul_dotProduct, ← Matrix.smul_vecMul, hvec_last]

/-! ### Section 4: Information-Theoretic Tightness & Schmidt-Rank Bounds -/

/-- Prefix subsystem `{0, 1, ..., k - 1}` of an `n`-qubit chain. -/
def prefixCut (n k : ℕ) : Finset (Fin n) :=
  Finset.univ.filter fun i => i.1 < k

/-- Backward suffix contraction of a `LinearTensorialRNN` over the last `r` sites. -/
private def LinearTensorialRNN.tailVec {n D : ℕ} (rnn : LinearTensorialRNN n D)
    (v : Fin n → Fin 2) : (r : ℕ) → r ≤ n → (Fin D → ℂ)
  | 0, _ => rnn.readout
  | r + 1, hr =>
      rnn.W ⟨n - (r + 1), by omega⟩ (v ⟨n - (r + 1), by omega⟩) *ᵥ
        rnn.tailVec v r (Nat.le_of_succ_le hr)

private lemma LinearTensorialRNN.hiddenState_congr_idx {n D : ℕ}
    (rnn : LinearTensorialRNN n D) (v : Fin n → Fin 2)
    {k₁ k₂ : ℕ} (h : k₁ = k₂) (h₁ : k₁ ≤ n) (h₂ : k₂ ≤ n) :
    rnn.hiddenState v k₁ h₁ = rnn.hiddenState v k₂ h₂ := by
  subst h; rfl

private lemma LinearTensorialRNN.dotProduct_hiddenState_tailVec {n D : ℕ}
    (rnn : LinearTensorialRNN n D) (v : Fin n → Fin 2) :
    ∀ (r : ℕ) (hr : r ≤ n),
      dotProduct (rnn.hiddenState v (n - r) (Nat.sub_le n r)) (rnn.tailVec v r hr) = rnn.eval v
  | 0, _ => rfl
  | r + 1, hr => by
    have hstep : n - (r + 1) + 1 = n - r := by omega
    have hle : n - (r + 1) + 1 ≤ n := by omega
    calc
      dotProduct (rnn.hiddenState v (n - (r + 1)) (Nat.sub_le n (r + 1)))
          (rnn.tailVec v (r + 1) hr)
        = dotProduct
            (rnn.hiddenState v (n - (r + 1)) (Nat.sub_le n (r + 1)) ᵥ*
              rnn.W ⟨n - (r + 1), by omega⟩ (v ⟨n - (r + 1), by omega⟩))
            (rnn.tailVec v r (Nat.le_of_succ_le hr)) := by
          exact Matrix.dotProduct_mulVec _ _ _
      _ = dotProduct (rnn.hiddenState v (n - (r + 1) + 1) hle)
            (rnn.tailVec v r (Nat.le_of_succ_le hr)) := rfl
      _ = dotProduct (rnn.hiddenState v (n - r) (Nat.sub_le n r))
            (rnn.tailVec v r (Nat.le_of_succ_le hr)) := by
          rw [rnn.hiddenState_congr_idx v hstep hle (Nat.sub_le n r)]
      _ = rnn.eval v :=
          rnn.dotProduct_hiddenState_tailVec v r (Nat.le_of_succ_le hr)

private lemma LinearTensorialRNN.hiddenState_congr {n D : ℕ}
    (rnn : LinearTensorialRNN n D) {v₁ v₂ : Fin n → Fin 2} :
    ∀ (m : ℕ) (hm : m ≤ n),
      (∀ i : Fin n, i.1 < m → v₁ i = v₂ i) →
      rnn.hiddenState v₁ m hm = rnn.hiddenState v₂ m hm
  | 0, _, _ => rfl
  | m + 1, hm, h => by
    simp only [LinearTensorialRNN.hiddenState]
    rw [rnn.hiddenState_congr m (Nat.le_of_succ_le hm) (fun i hi => h i (Nat.lt_succ_of_lt hi)),
      h ⟨m, hm⟩ (Nat.lt_succ_self m)]

private lemma LinearTensorialRNN.tailVec_congr {n D : ℕ}
    (rnn : LinearTensorialRNN n D) {v₁ v₂ : Fin n → Fin 2} :
    ∀ (r : ℕ) (hr : r ≤ n),
      (∀ i : Fin n, n - r ≤ i.1 → v₁ i = v₂ i) →
      rnn.tailVec v₁ r hr = rnn.tailVec v₂ r hr
  | 0, _, _ => rfl
  | r + 1, hr, h => by
    simp only [LinearTensorialRNN.tailVec]
    rw [rnn.tailVec_congr r (Nat.le_of_succ_le hr) (fun i hi => h i (by omega)),
      h ⟨n - (r + 1), by omega⟩ le_rfl]

/-- **Exact prefix-cut Schmidt-rank upper bound for Linear Tensorial RNNs**:
across any cut `prefixCut n k`, the bipartition matrix has rank at most `D`. -/
theorem linearTensorialRNN_schmidtRank_le {n D : ℕ}
    (rnn : LinearTensorialRNN n D) (k : ℕ) :
    (RigorousNN.RBM.bipartitionMatrix (prefixCut n k) rnn.eval).rank ≤ D := by
  let m : ℕ := min k n
  let r : ℕ := n - m
  have hm : m ≤ n := min_le_right k n
  have hr : r ≤ n := Nat.sub_le n m
  have hsub : n - r = m := by omega
  let φ : Fin D → (↥(prefixCut n k) → Fin 2) → ℂ := fun α vA =>
    rnn.hiddenState (RigorousNN.RBM.joinConfig (prefixCut n k) vA (fun _ => 0)) m hm α
  let χ : Fin D → (↥(prefixCut n k)ᶜ → Fin 2) → ℂ := fun α vB =>
    rnn.tailVec (RigorousNN.RBM.joinConfig (prefixCut n k) (fun _ => 0) vB) r hr α
  have hfact : ∀ vA vB,
      RigorousNN.RBM.bipartitionMatrix (prefixCut n k) rnn.eval vA vB =
        ∑ α : Fin D, φ α vA * χ α vB := by
    intro vA vB
    let v := RigorousNN.RBM.joinConfig (prefixCut n k) vA vB
    have hsplit : rnn.eval v =
        dotProduct (rnn.hiddenState v m hm) (rnn.tailVec v r hr) := by
      have h := rnn.dotProduct_hiddenState_tailVec v r hr
      rw [← h]
      congr 1
      generalize_proofs hp
      revert hp
      rw [hsub]
      intro _; rfl
    have hL : rnn.hiddenState v m hm =
        rnn.hiddenState (RigorousNN.RBM.joinConfig (prefixCut n k) vA (fun _ => 0)) m hm := by
      refine rnn.hiddenState_congr m hm fun i hi => ?_
      have him : i ∈ prefixCut n k :=
        Finset.mem_filter.mpr ⟨Finset.mem_univ i, lt_of_lt_of_le hi (min_le_left k n)⟩
      simp [v, RigorousNN.RBM.joinConfig, him]
    have hR : rnn.tailVec v r hr =
        rnn.tailVec (RigorousNN.RBM.joinConfig (prefixCut n k) (fun _ => 0) vB) r hr := by
      refine rnn.tailVec_congr r hr fun i hi => ?_
      have hnim : i ∉ prefixCut n k := by
        simp only [prefixCut, Finset.mem_filter, Finset.mem_univ, true_and]
        omega
      simp [v, RigorousNN.RBM.joinConfig, hnim]
    change rnn.eval v = _
    rw [hsplit, hL, hR, dotProduct]
  have hrank := RigorousNN.RBM.matrix_rank_le_of_sum_mul
    (RigorousNN.RBM.bipartitionMatrix (prefixCut n k) rnn.eval) φ χ hfact
  simpa [Fintype.card_fin] using hrank

/-- **Exact prefix-cut Schmidt-rank upper bound for open-boundary MPS**:
across any cut `prefixCut n k`, the bipartition matrix has rank at most `D`. -/
theorem openMPS_schmidtRank_le {n D : ℕ} (mps : OpenMPS n D) (k : ℕ) :
    (RigorousNN.RBM.bipartitionMatrix (prefixCut n k) mps.eval).rank ≤ D := by
  have heq : mps.eval = (openMPSLinearRNNEquiv n D mps).eval :=
    funext fun v => (openMPSLinearRNNEquiv_eval mps v).symm
  rw [heq]
  exact linearTensorialRNN_schmidtRank_le (openMPSLinearRNNEquiv n D mps) k

/-- **Information-theoretic hidden-dimension lower bound**: if a
`LinearTensorialRNN n D` represents `ψ` up to a nonzero scalar `c`, then its
hidden dimension `D` is at least the Schmidt rank of `ψ` across every prefix
cut `prefixCut n k`. -/
theorem linearTensorialRNN_hiddenDim_ge_schmidtRank {n D : ℕ}
    (rnn : LinearTensorialRNN n D) (k : ℕ) (ψ : (Fin n → Fin 2) → ℂ)
    {c : ℂ} (hc : c ≠ 0) (h : ∀ v : Fin n → Fin 2, rnn.eval v = c * ψ v) :
    (RigorousNN.RBM.bipartitionMatrix (prefixCut n k) ψ).rank ≤ D := by
  have hmat : RigorousNN.RBM.bipartitionMatrix (prefixCut n k) rnn.eval =
      c • RigorousNN.RBM.bipartitionMatrix (prefixCut n k) ψ := by
    ext vA vB
    simp [RigorousNN.RBM.bipartitionMatrix, h]
  have hrank_eq :
      (RigorousNN.RBM.bipartitionMatrix (prefixCut n k) rnn.eval).rank =
        (RigorousNN.RBM.bipartitionMatrix (prefixCut n k) ψ).rank := by
    rw [hmat, Matrix.rank_smul_of_mem_nonZeroDivisors _ (mem_nonZeroDivisors_of_ne_zero hc)]
  rw [← hrank_eq]
  exact linearTensorialRNN_schmidtRank_le rnn k

/-- **Unconditional separation between volume-law RBMs and 1D Linear Tensorial
RNNs**: whenever `D < 2 ^ L`, no `LinearTensorialRNN (2 * L) D` can represent
`RigorousNN.RBM.volumeLawRBM L` even up to an arbitrary scalar `c : ℂ`. -/
theorem rbm_volumeLaw_exceeds_linearRNN {L D : ℕ} (hDL : D < 2 ^ L) :
    ∀ (rnn : LinearTensorialRNN (2 * L) D) (c : ℂ),
      ∃ v : Fin (2 * L) → Fin 2,
        (RigorousNN.RBM.volumeLawRBM L).eval v ≠ c * rnn.eval v := by
  intro rnn c
  by_contra h
  push Not at h
  have hcut : prefixCut (2 * L) L = RigorousNN.RBM.leftHalf L := rfl
  have hmat : RigorousNN.RBM.bipartitionMatrix (RigorousNN.RBM.leftHalf L)
      (RigorousNN.RBM.volumeLawRBM L).eval =
      c • RigorousNN.RBM.bipartitionMatrix (RigorousNN.RBM.leftHalf L) rnn.eval := by
    ext vA vB
    simp [RigorousNN.RBM.bipartitionMatrix, h]
  have hrank_eq := RigorousNN.RBM.rbm_volumeLaw_schmidtRank L
  have hrank_smul : (c • RigorousNN.RBM.bipartitionMatrix (RigorousNN.RBM.leftHalf L)
      rnn.eval).rank ≤
      (RigorousNN.RBM.bipartitionMatrix (RigorousNN.RBM.leftHalf L) rnn.eval).rank := by
    by_cases hc : c = 0
    · subst hc; simp
    · rw [Matrix.rank_smul_of_mem_nonZeroDivisors _ (mem_nonZeroDivisors_of_ne_zero hc)]
  have hrank_le :
      (RigorousNN.RBM.bipartitionMatrix (RigorousNN.RBM.leftHalf L)
        (RigorousNN.RBM.volumeLawRBM L).eval).rank ≤ D := by
    rw [hmat]
    exact hrank_smul.trans (by rw [← hcut]; exact linearTensorialRNN_schmidtRank_le rnn L)
  omega

/-! ### Section 5: 2D Tensorial RNN & Exact 2D Area-Law Entanglement Capacity -/

/-- Open-boundary 2D multilinear network (equivalently 2D open-boundary PEPS) on an `Lx × Ly`
lattice with bond / hidden dimension `D`. Each bond is used once. This is not the tensor-RNN of
[Wu2023], which is `TensorRNN`. -/
structure TensorialRNN2D (Lx Ly D : ℕ) where
  /-- Left-boundary horizontal vectors along the `Ly` rows. -/
  initH : Fin Ly → Fin D → ℂ
  /-- Top-boundary vertical vectors along the `Lx` columns. -/
  initV : Fin Lx → Fin D → ℂ
  /-- Local 2D multilinear tensor `T x y s a b a' b'` contracting incoming
  horizontal/vertical bonds `(a, b)` and physical spin `s` to outgoing
  horizontal/vertical bonds `(a', b')`. -/
  T : Fin Lx → Fin Ly → Fin 2 → Fin D → Fin D → Fin D → Fin D → ℂ
  /-- Right-boundary horizontal readout vectors along the `Ly` rows. -/
  outH : Fin Ly → Fin D → ℂ
  /-- Bottom-boundary vertical readout vectors along the `Lx` columns. -/
  outV : Fin Lx → Fin D → ℂ

/-- Exact contraction evaluation of a 2D Tensorial RNN on a lattice spin
configuration `v : Fin Lx × Fin Ly → Fin 2`, summed over all horizontal bonds
`h : Fin (Lx + 1) → Fin Ly → Fin D` and vertical bonds
`u : Fin Lx → Fin (Ly + 1) → Fin D`. -/
def TensorialRNN2D.eval {Lx Ly D : ℕ} (net : TensorialRNN2D Lx Ly D)
    (v : Fin Lx × Fin Ly → Fin 2) : ℂ :=
  ∑ h : Fin (Lx + 1) → Fin Ly → Fin D,
    ∑ u : Fin Lx → Fin (Ly + 1) → Fin D,
      (∏ y : Fin Ly, net.initH y (h 0 y) * net.outH y (h (Fin.last Lx) y)) *
      (∏ x : Fin Lx, net.initV x (u x 0) * net.outV x (u x (Fin.last Ly))) *
      ∏ p : Fin Lx × Fin Ly,
        net.T p.1 p.2 (v p) (h p.1.castSucc p.2) (u p.1 p.2.castSucc)
          (h p.1.succ p.2) (u p.1 p.2.succ)

/-- Left-of-column-`cx` subsystem `{p : Fin Lx × Fin Ly | p.1 < cx}` of an
`Lx × Ly` 2D lattice. -/
def verticalCut2D (Lx Ly cx : ℕ) : Finset (Fin Lx × Fin Ly) :=
  Finset.univ.filter fun p => p.1.1 < cx

/-- Combine sub-configurations on `S ⊆ Fin Lx × Fin Ly` and `Sᶜ` into a full
2D lattice configuration. -/
def joinConfig2D {Lx Ly : ℕ} (S : Finset (Fin Lx × Fin Ly))
    (vA : ↥S → Fin 2) (vB : ↥Sᶜ → Fin 2) : Fin Lx × Fin Ly → Fin 2 :=
  fun p => if h : p ∈ S then vA ⟨p, h⟩ else vB ⟨p, Finset.mem_compl.mpr h⟩

/-- Bipartition (Schmidt) amplitude matrix across the vertical cut at column `cx`
on the `Lx × Ly` 2D lattice. -/
def bipartitionMatrix2D {Lx Ly : ℕ} (cx : ℕ) (ψ : (Fin Lx × Fin Ly → Fin 2) → ℂ) :
    Matrix (↥(verticalCut2D Lx Ly cx) → Fin 2) (↥(verticalCut2D Lx Ly cx)ᶜ → Fin 2) ℂ :=
  fun vA vB => ψ (joinConfig2D (verticalCut2D Lx Ly cx) vA vB)

/-- A sum over configurations `e` of `f e * g e` factorizes on each fibre of a map `b` to the cut, if
the part of `e` seen by `f` can be combined with the part of `e'` seen by `g`. Here `mix e e'` is
the combined configuration. -/
private lemma sum_mul_eq_sum_cut {E K : Type*} [Fintype E] [Fintype K] [DecidableEq K]
    (b : E → K) (mix : E → E → E) {f g : E → ℂ}
    (hb : ∀ e e', b e = b e' → b (mix e e') = b e)
    (hmix : ∀ e e', b e = b e' → mix (mix e e') (mix e' e) = e)
    (hf : ∀ e e', b e = b e' → f (mix e e') = f e)
    (hg : ∀ e e', b e = b e' → g (mix e e') = g e') :
    ∑ e, f e * g e =
      ∑ k, ((Finset.univ.filter (b · = k)).card : ℂ)⁻¹ * (∑ e with b e = k, f e) *
        ∑ e with b e = k, g e := by
  rw [← Finset.sum_fiberwise Finset.univ b]
  refine Finset.sum_congr rfl fun k _ => ?_
  set s := Finset.univ.filter (b · = k)
  have hs : ∀ {p : E × E}, p ∈ s ×ˢ s → b p.1 = k ∧ b p.2 = k := fun hp => by
    simpa [s] using hp
  have key : (∑ e ∈ s, f e) * ∑ e ∈ s, g e = s.card * ∑ e ∈ s, f e * g e := by
    rw [Finset.sum_mul_sum, ← Finset.sum_product']
    calc ∑ p ∈ s ×ˢ s, f p.1 * g p.2 = ∑ p ∈ s ×ˢ s, f p.1 * g p.1 := by
          refine Finset.sum_nbij' (fun p => (mix p.1 p.2, mix p.2 p.1))
            (fun p => (mix p.1 p.2, mix p.2 p.1)) ?_ ?_ ?_ ?_ ?_ <;> intro p hp <;>
            obtain ⟨h1, h2⟩ := hs hp <;> have h := h1.trans h2.symm
          · simp [s, hb _ _ h, hb _ _ h.symm, h1, h2]
          · simp [s, hb _ _ h, hb _ _ h.symm, h1, h2]
          · exact Prod.ext (hmix _ _ h) (hmix _ _ h.symm)
          · exact Prod.ext (hmix _ _ h) (hmix _ _ h.symm)
          · exact (congrArg₂ _ (hf _ _ h) (hg _ _ h)).symm
      _ = _ := by rw [Finset.sum_product, Finset.mul_sum]; simp
  rw [mul_assoc, key]
  rcases s.eq_empty_or_nonempty with h | h
  · simp [h]
  · rw [inv_mul_cancel_left₀ (Nat.cast_ne_zero.mpr h.card_ne_zero)]

/-- **Exact 2D area-law entanglement upper bound for 2D Tensorial RNNs**:
across any vertical cut at column `cx ≤ Lx`, the Schmidt rank of
`TensorialRNN2D Lx Ly D` is at most `D ^ Ly` (the bond capacity of the `Ly`
crossed horizontal edges). -/
theorem tensorialRNN2D_areaLaw_schmidtRank_le {Lx Ly D : ℕ}
    (net : TensorialRNN2D Lx Ly D) (cx : ℕ) (hcx : cx ≤ Lx) :
    (bipartitionMatrix2D cx net.eval).rank ≤ D ^ Ly := by
  let S := verticalCut2D Lx Ly cx
  let E := (Fin (Lx + 1) → Fin Ly → Fin D) × (Fin Lx → Fin (Ly + 1) → Fin D)
  let c : Fin (Lx + 1) := ⟨cx, Nat.lt_succ_of_le hcx⟩
  let W : E → Fin Lx → ℂ := fun e x => net.initV x (e.2 x 0) * net.outV x (e.2 x (Fin.last Ly))
  let T : E → Fin 2 → Fin Lx × Fin Ly → ℂ := fun e s p =>
    net.T p.1 p.2 s (e.1 p.1.castSucc p.2) (e.2 p.1 p.2.castSucc) (e.1 p.1.succ p.2)
      (e.2 p.1 p.2.succ)
  let f : (↥S → Fin 2) → E → ℂ := fun vA e =>
    (∏ y, net.initH y (e.1 0 y)) * (∏ x with x.1 < cx, W e x) * ∏ p : ↥S, T e (vA p) p
  let g : (↥Sᶜ → Fin 2) → E → ℂ := fun vB e =>
    (∏ y, net.outH y (e.1 (Fin.last Lx) y)) * (∏ x with ¬ x.1 < cx, W e x) *
      ∏ p : ↥Sᶜ, T e (vB p) p
  -- the bonds of `e` to the left of the cut and those of `e'` to the right
  let mix : E → E → E := fun e e' =>
    (fun x => if x ≤ c then e.1 x else e'.1 x, fun x => if x.1 < cx then e.2 x else e'.2 x)
  have hL : ∀ e e' x, x ≤ c → (mix e e').1 x = e.1 x := fun e e' x hx => ite_eq_left hx
  have hR : ∀ e e' x, e.1 c = e'.1 c → c ≤ x → (mix e e').1 x = e'.1 x := fun e e' x h hx => by
    rcases hx.eq_or_lt with rfl | hx
    · exact (hL e e' c le_rfl).trans h
    · exact ite_eq_right hx.not_ge
  have hL' : ∀ e e' x, x.1 < cx → (mix e e').2 x = e.2 x := fun e e' x hx => ite_eq_left hx
  have hR' : ∀ e e' x, ¬ x.1 < cx → (mix e e').2 x = e'.2 x := fun e e' x hx => ite_eq_right hx
  have hS : ∀ p : Fin Lx × Fin Ly, p ∈ S ↔ p.1.1 < cx := fun p => by simp [S, verticalCut2D]
  have hfact : ∀ vA vB, bipartitionMatrix2D cx net.eval vA vB = ∑ e, f vA e * g vB e := by
    intro vA vB
    rw [bipartitionMatrix2D, TensorialRNN2D.eval, ← Fintype.sum_prod_type']
    refine Finset.sum_congr rfl fun e _ => ?_
    have h1 := Finset.prod_filter_mul_prod_filter_not Finset.univ (fun x : Fin Lx => x.1 < cx) (W e)
    have h2 : ∏ p, T e (joinConfig2D S vA vB p) p =
        (∏ p : ↥S, T e (vA p) p) * ∏ p : ↥Sᶜ, T e (vB p) p := by
      rw [← Finset.prod_mul_prod_compl S, ← Finset.prod_coe_sort S, ← Finset.prod_coe_sort Sᶜ]
      congr 1 <;> refine Finset.prod_congr rfl fun p _ => ?_
      · simp [joinConfig2D, p.2]
      · simp [joinConfig2D, Finset.mem_compl.mp p.2]
    refine (congrArg₂ (· * ·) (congrArg₂ (· * ·) Finset.prod_mul_distrib h1.symm) h2).trans ?_
    simp only [f, g]
    ring
  have hrank := RigorousNN.RBM.matrix_rank_le_of_sum_mul (κ := Fin Ly → Fin D)
    (bipartitionMatrix2D cx net.eval) _ _ fun vA vB => (hfact vA vB).trans <|
      sum_mul_eq_sum_cut (fun e : E => e.1 c) mix (fun e e' _ => hL e e' c le_rfl)
        (fun e e' h => by
          refine Prod.ext (funext fun x => ?_) (funext fun x => ?_)
          · by_cases hx : x ≤ c
            · rw [hL _ _ x hx, hL _ _ x hx]
            · have hx := (not_le.mp hx).le
              rw [hR _ _ x ?_ hx, hR _ _ x h.symm hx]
              rw [hL _ _ c le_rfl, hL _ _ c le_rfl, h]
          · by_cases hx : x.1 < cx
            · rw [hL' _ _ x hx, hL' _ _ x hx]
            · rw [hR' _ _ x hx, hR' _ _ x hx])
        (fun e e' h => by
          refine congrArg₂ (· * ·) (congrArg₂ (· * ·) ?_ ?_) ?_
          · rw [hL _ _ 0 (Fin.zero_le _)]
          · refine Finset.prod_congr rfl fun x hx => ?_
            simp only [W, hL' _ _ x (Finset.mem_filter.mp hx).2]
          · refine Finset.prod_congr rfl fun p _ => ?_
            have hp := (hS p).mp p.2
            simp only [T, hL' _ _ p.1.1 hp, hL e e' p.1.1.castSucc (Fin.le_def.mpr hp.le),
              hL e e' p.1.1.succ (Fin.le_def.mpr hp)])
        (fun e e' h => by
          refine congrArg₂ (· * ·) (congrArg₂ (· * ·) ?_ ?_) ?_
          · rw [hR _ _ (Fin.last Lx) h (Fin.le_last _)]
          · refine Finset.prod_congr rfl fun x hx => ?_
            simp only [W, hR' _ _ x (Finset.mem_filter.mp hx).2]
          · refine Finset.prod_congr rfl fun p _ => ?_
            have hp := (hS p).not.mp (Finset.mem_compl.mp p.2)
            have hp' : cx ≤ p.1.1.1 := not_lt.mp hp
            simp only [T, hR' _ _ p.1.1 hp, hR e e' p.1.1.castSucc h (Fin.le_def.mpr hp'),
              hR e e' p.1.1.succ h (Fin.le_def.mpr (hp'.trans (Nat.le_succ _)))])
  simpa [Fintype.card_fin] using hrank

/-- Explicit `D = 2` 2D Tensorial RNN on a `2L × L` lattice consisting of `L`
decoupled horizontal copy (GHZ) wires, achieving maximal 2D area-law Schmidt
rank `2 ^ L` across the half-width vertical cut `cx = L`. -/
def areaLawNet2D (L : ℕ) : TensorialRNN2D (2 * L) L 2 where
  initH := fun _ _ => 1
  initV := fun _ b => if b = 0 then 1 else 0
  T := fun _ _ s a b a' b' => if a = s ∧ a' = s ∧ b = 0 ∧ b' = 0 then 1 else 0
  outH := fun _ _ => 1
  outV := fun _ b => if b = 0 then 1 else 0

/-- Exact evaluation of `areaLawNet2D L`: `1` iff every row has constant spin,
and `0` otherwise. -/
lemma areaLawNet2D_eval (L : ℕ) (v : Fin (2 * L) × Fin L → Fin 2) :
    (areaLawNet2D L).eval v =
      if ∀ y : Fin L, ∃ c : Fin 2, ∀ x : Fin (2 * L), v (x, y) = c then 1 else 0 := by
  rcases Nat.eq_zero_or_pos L with rfl | hL
  · have htriv : ∀ y : Fin 0, ∃ c : Fin 2, ∀ x : Fin (2 * 0), v (x, y) = c := fun y => y.elim0
    rw [ite_eq_left htriv]
    unfold TensorialRNN2D.eval
    have hh : (Finset.univ : Finset (Fin (2 * 0 + 1) → Fin 0 → Fin 2)) = {fun _ y => y.elim0} := by
      ext h; simp only [Finset.mem_univ, Finset.mem_singleton, true_iff]
      funext _ y; exact y.elim0
    have hu : (Finset.univ : Finset (Fin (2 * 0) → Fin (0 + 1) → Fin 2)) = {fun x => x.elim0} := by
      ext u; simp only [Finset.mem_univ, Finset.mem_singleton, true_iff]
      funext x; exact x.elim0
    rw [hh, Finset.sum_singleton, hu, Finset.sum_singleton]
    simp
  · by_cases hconst : ∀ y : Fin L, ∃ c : Fin 2, ∀ x : Fin (2 * L), v (x, y) = c
    · rw [ite_eq_left hconst]
      let c : Fin L → Fin 2 := fun y => v (⟨0, by omega⟩, y)
      have hvc : ∀ (x : Fin (2 * L)) (y : Fin L), v (x, y) = c y := by
        intro x y
        rcases hconst y with ⟨c₀, hc₀⟩
        rw [hc₀ x, show c y = c₀ from hc₀ ⟨0, by omega⟩]
      let h₀ : Fin (2 * L + 1) → Fin L → Fin 2 := fun _ y => c y
      let u₀ : Fin (2 * L) → Fin (L + 1) → Fin 2 := fun _ _ => 0
      unfold TensorialRNN2D.eval
      rw [Finset.sum_eq_single h₀]
      · rw [Finset.sum_eq_single u₀]
        · simp [areaLawNet2D, h₀, u₀, hvc]
        · intro u _ hne
          have hex : ∃ (x : Fin (2 * L)) (j : Fin (L + 1)), u x j ≠ 0 := by
            by_contra hall
            push Not at hall
            exact hne (funext fun x => funext fun j => hall x j)
          rcases hex with ⟨x, j, hxj⟩
          revert hxj
          refine Fin.cases ?_ (fun y => ?_) j
          · intro hxj
            have hprodV :
                (∏ x' : Fin (2 * L),
                  (areaLawNet2D L).initV x' (u x' 0) *
                    (areaLawNet2D L).outV x' (u x' (Fin.last L))) = 0 := by
              refine Finset.prod_eq_zero (Finset.mem_univ x) ?_
              simp [areaLawNet2D, hxj]
            rw [hprodV, mul_zero, zero_mul]
          · intro hxj
            have hprodT :
                (∏ p : Fin (2 * L) × Fin L,
                  (areaLawNet2D L).T p.1 p.2 (v p) (h₀ p.1.castSucc p.2) (u p.1 p.2.castSucc)
                    (h₀ p.1.succ p.2) (u p.1 p.2.succ)) = 0 := by
              refine Finset.prod_eq_zero (Finset.mem_univ (x, y)) ?_
              simp [areaLawNet2D, hxj]
            rw [hprodT, mul_zero]
        · intro hmem; exact absurd (Finset.mem_univ u₀) hmem
      · intro h _ hne
        have hex : ∃ (i : Fin (2 * L + 1)) (y : Fin L), h i y ≠ c y := by
          by_contra hall
          push Not at hall
          exact hne (funext fun i => funext fun y => hall i y)
        rcases hex with ⟨i, y, hiy⟩
        refine Finset.sum_eq_zero fun u _ => ?_
        have hprodT :
            (∏ p : Fin (2 * L) × Fin L,
              (areaLawNet2D L).T p.1 p.2 (v p) (h p.1.castSucc p.2) (u p.1 p.2.castSucc)
                (h p.1.succ p.2) (u p.1 p.2.succ)) = 0 := by
          by_cases hi0 : i.1 = 0
          · refine Finset.prod_eq_zero (Finset.mem_univ (⟨0, by omega⟩, y)) ?_
            have hi_eq : (⟨0, by omega⟩ : Fin (2 * L)).castSucc = i := by ext; simp [hi0]
            simp [areaLawNet2D, hi_eq, hvc, hiy]
          · let x : Fin (2 * L) := ⟨i.1 - 1, by omega⟩
            refine Finset.prod_eq_zero (Finset.mem_univ (x, y)) ?_
            have hi_eq : x.succ = i := by ext; dsimp [x]; omega
            simp [areaLawNet2D, hi_eq, hvc, hiy]
        rw [hprodT, mul_zero]
      · intro hmem; exact absurd (Finset.mem_univ h₀) hmem
    · rw [ite_eq_right hconst]
      have hex : ∃ y : Fin L, ∀ c : Fin 2, ∃ x : Fin (2 * L), v (x, y) ≠ c := by
        push Not at hconst
        exact hconst
      rcases hex with ⟨y, hy⟩
      unfold TensorialRNN2D.eval
      refine Finset.sum_eq_zero fun h _ => Finset.sum_eq_zero fun u _ => ?_
      have hprodT :
          (∏ p : Fin (2 * L) × Fin L,
            (areaLawNet2D L).T p.1 p.2 (v p) (h p.1.castSucc p.2) (u p.1 p.2.castSucc)
              (h p.1.succ p.2) (u p.1 p.2.succ)) = 0 := by
        by_contra hnz
        have hall : ∀ p : Fin (2 * L) × Fin L,
            h p.1.castSucc p.2 = v p ∧ h p.1.succ p.2 = v p := by
          intro p
          have hp_ne : (areaLawNet2D L).T p.1 p.2 (v p)
              (h p.1.castSucc p.2) (u p.1 p.2.castSucc)
              (h p.1.succ p.2) (u p.1 p.2.succ) ≠ 0 := by
            intro hp0
            exact hnz (Finset.prod_eq_zero (Finset.mem_univ p) hp0)
          dsimp only [areaLawNet2D] at hp_ne
          split_ifs at hp_ne with hcond
          · exact ⟨hcond.1, hcond.2.1⟩
          · exact absurd rfl hp_ne
        have hstep : ∀ (k : ℕ) (hk : k < 2 * L),
            h ⟨k, by omega⟩ y = h 0 y ∧ v (⟨k, hk⟩, y) = h 0 y := by
          intro k
          induction k with
          | zero =>
            intro hk
            have h0 := (hall (⟨0, hk⟩, y)).1
            exact ⟨rfl, h0.symm⟩
          | succ k ih =>
            intro hk
            have hk' : k < 2 * L := Nat.lt_of_succ_lt hk
            rcases ih hk' with ⟨_, hv_k⟩
            have hnext : h ⟨k + 1, by omega⟩ y = v (⟨k, hk'⟩, y) := (hall (⟨k, hk'⟩, y)).2
            have hcur : h ⟨k + 1, by omega⟩ y = v (⟨k + 1, hk⟩, y) := (hall (⟨k + 1, hk⟩, y)).1
            refine ⟨hnext.trans hv_k, hcur.symm.trans (hnext.trans hv_k)⟩
        rcases hy (h 0 y) with ⟨x, hx⟩
        exact hx (hstep x.1 x.2).2
      rw [hprodT, mul_zero]

/-- **2D Tensorial RNNs saturate the 2D area-law entanglement bound**: for every
`L : ℕ`, there exists a constant-hidden-dimension (`D = 2`) 2D Tensorial RNN on
a `2L × L` lattice whose half-width vertical-cut Schmidt rank is `2 ^ L`. -/
theorem tensorialRNN2D_achieves_areaLaw (L : ℕ) :
    ∃ net : TensorialRNN2D (2 * L) L 2,
      (bipartitionMatrix2D L net.eval).rank = 2 ^ L := by
  refine ⟨areaLawNet2D L, ?_⟩
  let S := verticalCut2D (2 * L) L L
  let M := bipartitionMatrix2D L (areaLawNet2D L).eval
  have hle : M.rank ≤ 2 ^ L :=
    tensorialRNN2D_areaLaw_schmidtRank_le (areaLawNet2D L) L (by omega)
  let rowA : (Fin L → Fin 2) → (↥S → Fin 2) := fun c p => c p.1.2
  let rowB : (Fin L → Fin 2) → (↥Sᶜ → Fin 2) := fun c p => c p.1.2
  let A : Matrix (Fin L → Fin 2) (↥S → Fin 2) ℂ := fun c vA => if vA = rowA c then 1 else 0
  let B : Matrix (↥Sᶜ → Fin 2) (Fin L → Fin 2) ℂ := fun vB c => if vB = rowB c then 1 else 0
  have hAMB : A * M * B = (1 : Matrix (Fin L → Fin 2) (Fin L → Fin 2) ℂ) := by
    ext c₁ c₂
    have hmul : (A * M * B) c₁ c₂ = M (rowA c₁) (rowB c₂) := by
      rw [Matrix.mul_apply]
      simp_rw [Matrix.mul_apply]
      dsimp only [A, B]
      rw [Finset.sum_eq_single (rowB c₂)]
      · simp only [↓reduceIte, mul_one]
        rw [Finset.sum_eq_single (rowA c₁)]
        · simp
        · intro vA _ hne; simp [hne]
        · intro hmem; exact absurd (Finset.mem_univ _) hmem
      · intro vB _ hne; simp [hne]
      · intro hmem; exact absurd (Finset.mem_univ _) hmem
    rw [hmul, Matrix.one_apply]
    change (areaLawNet2D L).eval (joinConfig2D S (rowA c₁) (rowB c₂)) = _
    rw [areaLawNet2D_eval]
    by_cases heq : c₁ = c₂
    · subst heq
      rw [ite_eq_left rfl, ite_eq_left]
      intro y
      refine ⟨c₁ y, fun x => ?_⟩
      by_cases hx : (x, y) ∈ S <;> simp [joinConfig2D, hx, rowA, rowB]
    · rw [ite_eq_right heq, ite_eq_right]
      have hex : ∃ y : Fin L, c₁ y ≠ c₂ y := by
        by_contra hall
        push Not at hall
        exact heq (funext hall)
      rcases hex with ⟨y, hy⟩
      have hLpos : 0 < L := Nat.zero_lt_of_lt y.2
      intro hall
      rcases hall y with ⟨c, hc⟩
      have h1 : joinConfig2D S (rowA c₁) (rowB c₂) (⟨0, by omega⟩, y) = c₁ y := by
        have hm : ((⟨0, by omega⟩ : Fin (2 * L)), y) ∈ S :=
          Finset.mem_filter.mpr ⟨Finset.mem_univ _, hLpos⟩
        simp [joinConfig2D, hm, rowA]
      have h2 : joinConfig2D S (rowA c₁) (rowB c₂) (⟨L, by omega⟩, y) = c₂ y := by
        have hnm : ((⟨L, by omega⟩ : Fin (2 * L)), y) ∉ S := by
          simp [S, verticalCut2D]
        simp [joinConfig2D, hnm, rowB]
      have hc1 : c₁ y = c := h1.symm.trans (hc ⟨0, by omega⟩)
      have hc2 : c₂ y = c := h2.symm.trans (hc ⟨L, by omega⟩)
      exact hy (hc1.trans hc2.symm)
  have hge : 2 ^ L ≤ M.rank := by
    calc
      2 ^ L = Fintype.card (Fin L → Fin 2) := by simp [Fintype.card_fin]
      _ = (1 : Matrix (Fin L → Fin 2) (Fin L → Fin 2) ℂ).rank := Matrix.rank_one.symm
      _ = (A * M * B).rank := by rw [hAMB]
      _ ≤ (A * M).rank := Matrix.rank_mul_le_left (A * M) B
      _ ≤ M.rank := Matrix.rank_mul_le_right A M
  exact le_antisymm hle hge

end Autoregressive
end RigorousNN
