/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.InnerProductSpace.GramSchmidtOrtho
import RigorousNN.Autoregressive.TensorialRNN

/-!
# Right-Canonical Open-Boundary MPS and Exact Autoregressive Tensorial RNNs

Every unit-normalized open-boundary Matrix Product State (`OpenMPS n D`) admits an exact
variable-bond right-canonical representation (`RightCanonicalMPS n D`) whose active bond
dimensions satisfy `d_0 = 1`, `d_k ≤ D`, `d_n = 1` and whose site transfer matrices satisfy
the exact right-isometry condition `∑_s A_k^s (A_k^s)ᴴ = I_{d_k}` at *every* site `k : Fin n`
(including the final site, removing the `D ≤ 2` obstruction of fixed-size `ARTensorialRNN`).

## Main definitions and results

* `RightCanonicalMPS` — variable-bond right-canonical open MPS with `d_0 = d_n = 1` and exact
  right-isometric transfer matrices at every site.
* `RightCanonicalMPS.toARState`, `RightCanonicalMPS.toARState_eval` — exact normalized
  autoregressive quantum state (`ARState n`) with hidden dimension at most `D`, reproducing all
  `2^n` amplitudes identically.
* `RightCanonicalMPS.toOpenMPS`, `RightCanonicalMPS.toOpenMPS_eval`,
  `RightCanonicalMPS.toOpenMPS_entry_norm_le_one` — zero-padded `OpenMPS n D` whose every
  tensor and boundary entry has complex modulus at most `1`.
* `exists_rightCanonical_of_openMPS` — exact right-canonicalization of any unit-normalized
  `OpenMPS n D` via orthonormal bases of suffix subspaces (`stdOrthonormalBasis`).
-/

open scoped BigOperators Matrix

namespace RigorousNN
namespace Autoregressive

/-! ### Part 1: Variable-Bond Right-Canonical Open MPS -/

/-- Variable-bond right-canonical open-boundary MPS on `n` qubits with bond dimensions
bounded by `D`, singleton endpoints (`bondDim 0 = 1`, `bondDim (Fin.last n) = 1`),
unit-norm left boundary vector, and right-isometric transfer tensors
`∑_s A_k^s (A_k^s)ᴴ = I` at every site `k : Fin n`. -/
structure RightCanonicalMPS (n D : ℕ) where
  /-- Active virtual bond dimension at each cut `0, 1, ..., n`. -/
  bondDim : Fin (n + 1) → ℕ
  /-- Every virtual bond dimension is at most `D`. -/
  bondDim_le : ∀ k : Fin (n + 1), bondDim k ≤ D
  /-- Singleton left endpoint space. -/
  bondDim_zero : bondDim 0 = 1
  /-- Singleton right endpoint space. -/
  bondDim_last : bondDim (Fin.last n) = 1
  /-- Unit-normalized left boundary row vector. -/
  leftVec : Fin (bondDim 0) → ℂ
  /-- Unit norm of the left boundary vector. -/
  leftVec_norm_sq : vecNormSq leftVec = 1
  /-- Site- and spin-dependent rectangular transfer matrices. -/
  tensors : (k : Fin n) → Fin 2 →
    Matrix (Fin (bondDim k.castSucc)) (Fin (bondDim k.succ)) ℂ
  /-- Exact right-isometry condition at every site `k : Fin n`. -/
  right_iso : ∀ k : Fin n, ∑ s : Fin 2, tensors k s * (tensors k s)ᴴ = 1

namespace RightCanonicalMPS

/-- Helper index `0` in `Fin (rc.bondDim (Fin.last n))`. -/
def lastIdx {n D : ℕ} (rc : RightCanonicalMPS n D) : Fin (rc.bondDim (Fin.last n)) :=
  ⟨0, by rw [rc.bondDim_last]; omega⟩

/-- Left-contracted prefix vector of a `RightCanonicalMPS` along `v`. -/
def prefixVec {n D : ℕ} (rc : RightCanonicalMPS n D) (v : Fin n → Fin 2) :
    (k : ℕ) → (hk : k ≤ n) → (Fin (rc.bondDim ⟨k, Nat.lt_succ_of_le hk⟩) → ℂ)
  | 0, _ => rc.leftVec
  | k + 1, hk =>
      rc.prefixVec v k (Nat.le_of_succ_le hk) ᵥ* rc.tensors ⟨k, hk⟩ (v ⟨k, hk⟩)

/-- Amplitude evaluation of a `RightCanonicalMPS` on computational basis state `v`. -/
def eval {n D : ℕ} (rc : RightCanonicalMPS n D) (v : Fin n → Fin 2) : ℂ :=
  rc.prefixVec v n le_rfl rc.lastIdx

/-- Right-isometry preserves squared Euclidean norm summed over `s : Fin 2`. -/
lemma sum_vecNormSq_vecMul {d₁ d₂ : ℕ}
    (W : Fin 2 → Matrix (Fin d₁) (Fin d₂) ℂ)
    (hiso : ∑ s : Fin 2, W s * (W s)ᴴ = 1) (h : Fin d₁ → ℂ) :
    (∑ s : Fin 2, vecNormSq (h ᵥ* W s)) = vecNormSq h := by
  have hofReal : ∀ (d : ℕ) (x : Fin d → ℂ),
      ((vecNormSq x : ℝ) : ℂ) = ∑ α : Fin d, x α * star (x α) := fun d x => by
    unfold vecNormSq
    push_cast
    refine Finset.sum_congr rfl fun α _ => ?_
    change ((‖x α‖ : ℂ) ^ 2) = x α * (starRingEnd ℂ) (x α)
    rw [Complex.mul_conj, Complex.normSq_eq_norm_sq, Complex.ofReal_pow]
  apply Complex.ofReal_injective
  push_cast
  simp_rw [hofReal]
  have hterm : ∀ s : Fin 2,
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
      (∑ s : Fin 2, h α * star (h γ) * (W s * (W s)ᴴ) α γ) =
        h α * star (h γ) * (if α = γ then 1 else 0) := by
    intro γ
    rw [← Finset.mul_sum]
    have hent : (∑ s : Fin 2, (W s * (W s)ᴴ) α γ) =
        (1 : Matrix (Fin d₁) (Fin d₁) ℂ) α γ := by
      rw [← Matrix.sum_apply, hiso]
    rw [hent, Matrix.one_apply]
  simp_rw [hinner, mul_ite, mul_one, mul_zero]
  rw [Finset.sum_eq_single α]
  · simp
  · intro γ _ hγ; simp [Ne.symm hγ]
  · intro hmem; exact absurd (Finset.mem_univ α) hmem

/-- Every entry of a right-isometric transfer matrix has modulus at most `1`. -/
lemma entry_norm_le_one {n D : ℕ} (rc : RightCanonicalMPS n D)
    (k : Fin n) (s : Fin 2)
    (α : Fin (rc.bondDim k.castSucc)) (β : Fin (rc.bondDim k.succ)) :
    ‖rc.tensors k s α β‖ ≤ 1 := by
  have hdiag : (∑ s' : Fin 2, (rc.tensors k s' * (rc.tensors k s')ᴴ) α α) = 1 := by
    have h1 := congrArg (fun M : Matrix _ _ ℂ => M α α) (rc.right_iso k)
    simpa only [Matrix.sum_apply, Matrix.one_apply_eq] using h1
  have hre : (∑ s' : Fin 2,
      ∑ β' : Fin (rc.bondDim k.succ), ‖rc.tensors k s' α β'‖ ^ 2) = 1 := by
    apply Complex.ofReal_injective
    rw [Complex.ofReal_one, ← hdiag]
    push_cast
    refine Finset.sum_congr rfl fun s' _ => ?_
    rw [Matrix.mul_apply]
    refine Finset.sum_congr rfl fun β' _ => ?_
    change ((‖rc.tensors k s' α β'‖ : ℂ) ^ 2) =
      rc.tensors k s' α β' * (starRingEnd ℂ) (rc.tensors k s' α β')
    rw [Complex.mul_conj, Complex.normSq_eq_norm_sq, Complex.ofReal_pow]
  have hsq : ‖rc.tensors k s α β‖ ^ 2 ≤ 1 := by
    have h1 : ‖rc.tensors k s α β‖ ^ 2 ≤
        ∑ β' : Fin (rc.bondDim k.succ), ‖rc.tensors k s α β'‖ ^ 2 :=
      Finset.single_le_sum (f := fun β' => ‖rc.tensors k s α β'‖ ^ 2)
        (fun _ _ => sq_nonneg _) (Finset.mem_univ β)
    have h2 : (∑ β' : Fin (rc.bondDim k.succ), ‖rc.tensors k s α β'‖ ^ 2) ≤
        ∑ s' : Fin 2, ∑ β' : Fin (rc.bondDim k.succ), ‖rc.tensors k s' α β'‖ ^ 2 :=
      Finset.single_le_sum
        (f := fun s' => ∑ β' : Fin (rc.bondDim k.succ), ‖rc.tensors k s' α β'‖ ^ 2)
        (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.mem_univ s)
    linarith
  nlinarith [norm_nonneg (rc.tensors k s α β)]

/-- Every entry of the unit-norm left boundary vector has modulus at most `1`. -/
lemma leftVec_norm_le_one {n D : ℕ} (rc : RightCanonicalMPS n D) (α : Fin (rc.bondDim 0)) :
    ‖rc.leftVec α‖ ≤ 1 := by
  have hsq : ‖rc.leftVec α‖ ^ 2 ≤ 1 := by
    have h1 : ‖rc.leftVec α‖ ^ 2 ≤ vecNormSq rc.leftVec :=
      Finset.single_le_sum (f := fun α' => ‖rc.leftVec α'‖ ^ 2)
        (fun _ _ => sq_nonneg _) (Finset.mem_univ α)
    linarith [rc.leftVec_norm_sq]
  nlinarith [norm_nonneg (rc.leftVec α)]

/-! ### Part 2: Exact Autoregressive Tensorial RNN (`ARState n`) -/

/-- Renormalized autoregressive hidden state recursion of `RightCanonicalMPS`:
`h_{k+1} = ‖h_k ᵥ* A_k^{v_k}‖⁻¹ • (h_k ᵥ* A_k^{v_k})` (or `0` on zero norm). -/
noncomputable def hiddenState {n D : ℕ} (rc : RightCanonicalMPS n D) :
    (k : ℕ) → (hk : k ≤ n) → (Fin k → Fin 2) →
      (Fin (rc.bondDim ⟨k, Nat.lt_succ_of_le hk⟩) → ℂ)
  | 0, _, _ => rc.leftVec
  | k + 1, hk, pref =>
      let prev := rc.hiddenState k (Nat.le_of_succ_le hk) (Fin.init pref)
      let raw := prev ᵥ* rc.tensors ⟨k, hk⟩ (pref (Fin.last k))
      let nsq := vecNormSq raw
      if nsq = 0 then 0 else (((Real.sqrt nsq)⁻¹ : ℝ) : ℂ) • raw

private lemma vecNormSq_nonneg' {d : ℕ} (x : Fin d → ℂ) : 0 ≤ vecNormSq x :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

private lemma vecNormSq_eq_zero_iff' {d : ℕ} (x : Fin d → ℂ) : vecNormSq x = 0 ↔ x = 0 := by
  unfold vecNormSq
  rw [Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)]
  constructor
  · intro h; funext α; exact norm_eq_zero.mp (sq_eq_zero_iff.mp (h α (Finset.mem_univ α)))
  · rintro rfl α _; simp

private lemma vecNormSq_smul' {d : ℕ} (c : ℂ) (x : Fin d → ℂ) :
    vecNormSq (c • x) = ‖c‖ ^ 2 * vecNormSq x := by
  unfold vecNormSq
  simp_rw [Pi.smul_apply, smul_eq_mul, norm_mul, mul_pow, ← Finset.mul_sum]

lemma hiddenState_norm_sq_zero_or_one {n D : ℕ} (rc : RightCanonicalMPS n D) :
    ∀ (k : ℕ) (hk : k ≤ n) (pref : Fin k → Fin 2),
      vecNormSq (rc.hiddenState k hk pref) = 0 ∨
        vecNormSq (rc.hiddenState k hk pref) = 1
  | 0, _, _ => Or.inr rc.leftVec_norm_sq
  | k + 1, hk, pref => by
    dsimp only [hiddenState]
    set raw := rc.hiddenState k (Nat.le_of_succ_le hk) (Fin.init pref) ᵥ*
      rc.tensors ⟨k, hk⟩ (pref (Fin.last k))
    by_cases h0 : vecNormSq raw = 0
    · left
      simp only [h0, ↓reduceIte]
      simp [vecNormSq]
    · right
      simp only [h0, ↓reduceIte]
      rw [vecNormSq_smul', Complex.norm_real, Real.norm_eq_abs, sq_abs, inv_pow,
        Real.sq_sqrt (vecNormSq_nonneg' raw)]
      exact inv_mul_cancel₀ h0

/-- Exact autoregressive quantum state (`ARState n`) realized by a `RightCanonicalMPS n D`
with hidden state dimension `≤ D` at every step. -/
noncomputable def toARState {n D : ℕ} (rc : RightCanonicalMPS n D) : ARState n where
  cond k pref s :=
    let h := rc.hiddenState k.1 (Nat.le_of_lt k.2) pref
    if hk : k.1 + 1 < n then
      if vecNormSq h = 0 then (if s = 0 then 1 else 0)
      else ((Real.sqrt (vecNormSq (h ᵥ* rc.tensors k s)) : ℝ) : ℂ)
    else
      if vecNormSq h = 0 then (if s = 0 then 1 else 0)
      else (h ᵥ* rc.tensors k s) ⟨0, by
        have hlast : k.succ = Fin.last n := by ext; simp; omega
        rw [hlast, rc.bondDim_last]; omega⟩
  cond_norm_sq k pref := by
    dsimp only
    set h := rc.hiddenState k.1 (Nat.le_of_lt k.2) pref
    have hunit2 : (∑ s : Fin 2, ‖(if s = 0 then (1 : ℂ) else 0)‖ ^ 2) = 1 := by
      rw [Fin.sum_univ_two]; norm_num
    by_cases hk : k.1 + 1 < n
    · simp only [hk, ↓reduceDIte]
      by_cases hh0 : vecNormSq h = 0
      · simp only [hh0, ↓reduceIte]; exact hunit2
      · simp only [hh0, ↓reduceIte]
        have hh1 : vecNormSq h = 1 :=
          (rc.hiddenState_norm_sq_zero_or_one k.1 (Nat.le_of_lt k.2) pref).resolve_left hh0
        have hterm : ∀ s : Fin 2,
            ‖((Real.sqrt (vecNormSq (h ᵥ* rc.tensors k s)) : ℝ) : ℂ)‖ ^ 2 =
              vecNormSq (h ᵥ* rc.tensors k s) := fun s => by
          rw [Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _),
            Real.sq_sqrt (vecNormSq_nonneg' _)]
        simp_rw [hterm]
        rw [sum_vecNormSq_vecMul (rc.tensors k) (rc.right_iso k) h, hh1]
    · simp only [hk, ↓reduceDIte]
      by_cases hh0 : vecNormSq h = 0
      · simp only [hh0, ↓reduceIte]; exact hunit2
      · simp only [hh0, ↓reduceIte]
        have hh1 : vecNormSq h = 1 :=
          (rc.hiddenState_norm_sq_zero_or_one k.1 (Nat.le_of_lt k.2) pref).resolve_left hh0
        have hlast : k.succ = Fin.last n := by ext; simp; omega
        have hdim1 : rc.bondDim k.succ = 1 := by rw [hlast, rc.bondDim_last]
        have hterm : ∀ s : Fin 2,
            ‖(h ᵥ* rc.tensors k s) ⟨0, by rw [hlast, rc.bondDim_last]; omega⟩‖ ^ 2 =
              vecNormSq (h ᵥ* rc.tensors k s) := fun s => by
          unfold vecNormSq
          rw [Finset.sum_eq_single (⟨0, by rw [hlast, rc.bondDim_last]; omega⟩ :
            Fin (rc.bondDim k.succ))]
          · intro b _ hb
            exfalso; apply hb; ext; dsimp; omega
          · intro hmem; exact absurd (Finset.mem_univ _) hmem
        simp_rw [hterm]
        rw [sum_vecNormSq_vecMul (rc.tensors k) (rc.right_iso k) h, hh1]

/-- Exact amplitude agreement: for every `RightCanonicalMPS n D` (`n ≥ 1`), the induced
normalized autoregressive state `rc.toARState` reproduces `rc.eval v` identically on all
`2^n` computational basis states. -/
theorem toARState_eval {n D : ℕ} (hn : 1 ≤ n) (rc : RightCanonicalMPS n D)
    (v : Fin n → Fin 2) :
    rc.toARState.eval v = rc.eval v := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  have hmlt : m ≤ m + 1 := Nat.le_succ m
  have haux : ∀ (k : ℕ) (hk : k ≤ m),
      let P : ℂ := ∏ j : Fin k,
        rc.toARState.cond ⟨j.1, by omega⟩
          (fun r : Fin j.1 => v ⟨r.1, by omega⟩) (v ⟨j.1, by omega⟩)
      let h := rc.hiddenState k (by omega) (fun r : Fin k => v ⟨r.1, by omega⟩)
      P • h = rc.prefixVec v k (by omega) ∧ (vecNormSq h = 0 → P = 0) := by
    intro k
    induction k with
    | zero =>
      intro _
      refine ⟨by
        simp only [Fin.prod_univ_zero, hiddenState, prefixVec]
        exact one_smul ℂ rc.leftVec, fun h0 => ?_⟩
      exfalso
      have h1 : vecNormSq rc.leftVec = 1 := rc.leftVec_norm_sq
      change vecNormSq rc.leftVec = 0 at h0
      linarith
    | succ k ihk =>
      intro hk
      have hkn : k + 1 < m + 1 := by omega
      have hkle : k ≤ m := by omega
      obtain ⟨ih_smul, ih_zero⟩ := ihk hkle
      set P : ℂ := ∏ j : Fin k,
        rc.toARState.cond ⟨j.1, by omega⟩
          (fun r : Fin j.1 => v ⟨r.1, by omega⟩) (v ⟨j.1, by omega⟩)
      set h := rc.hiddenState k (by omega) (fun r : Fin k => v ⟨r.1, by omega⟩)
      set raw := h ᵥ* rc.tensors ⟨k, by omega⟩ (v ⟨k, by omega⟩)
      have hpref_init :
          Fin.init (fun r : Fin (k + 1) => v ⟨r.1, by omega⟩) =
            (fun r : Fin k => v ⟨r.1, by omega⟩) := by funext r; rfl
      have hnext :
          rc.hiddenState (k + 1) (by omega) (fun r : Fin (k + 1) => v ⟨r.1, by omega⟩) =
            if vecNormSq raw = 0 then 0
            else (((Real.sqrt (vecNormSq raw))⁻¹ : ℝ) : ℂ) • raw := by
        dsimp only [hiddenState]; rw [hpref_init]; rfl
      have hcond :
          rc.toARState.cond ⟨k, by omega⟩ (fun r : Fin k => v ⟨r.1, by omega⟩)
              (v ⟨k, by omega⟩) =
            if vecNormSq h = 0 then (if v ⟨k, by omega⟩ = 0 then 1 else 0)
            else ((Real.sqrt (vecNormSq raw) : ℝ) : ℂ) := by
        simp only [toARState, hkn, ↓reduceDIte]; rfl
      have hpre_eq : rc.prefixVec v (k + 1) (by omega) = P • raw := by
        change rc.prefixVec v k (by omega) ᵥ* rc.tensors ⟨k, by omega⟩ (v ⟨k, by omega⟩) =
          P • raw
        rw [← ih_smul, Matrix.smul_vecMul]
      have hP_succ :
          (∏ j : Fin (k + 1),
            rc.toARState.cond ⟨j.1, by omega⟩
              (fun r : Fin j.1 => v ⟨r.1, by omega⟩) (v ⟨j.1, by omega⟩)) =
            P * rc.toARState.cond ⟨k, by omega⟩
              (fun r : Fin k => v ⟨r.1, by omega⟩) (v ⟨k, by omega⟩) :=
        Fin.prod_univ_castSucc _
      dsimp only
      rw [hP_succ, hnext, hcond]
      constructor
      · rw [hpre_eq]
        by_cases hh0 : vecNormSq h = 0
        · have hzero : h = 0 := (vecNormSq_eq_zero_iff' h).mp hh0
          have hraw0 : raw = 0 := by simp [raw, hzero]
          simp [hraw0, vecNormSq]
        · simp only [hh0, ↓reduceIte]
          by_cases hraw0 : vecNormSq raw = 0
          · have hr0 : raw = 0 := (vecNormSq_eq_zero_iff' raw).mp hraw0
            simp [hr0]
          · simp only [hraw0, ↓reduceIte]
            rw [smul_smul, mul_assoc]
            have hsqrt : Real.sqrt (vecNormSq raw) ≠ 0 := by
              intro hs
              exact hraw0 ((Real.sqrt_eq_zero (vecNormSq_nonneg' raw)).mp hs)
            have hcancel :
                ((Real.sqrt (vecNormSq raw) : ℝ) : ℂ) *
                  (((Real.sqrt (vecNormSq raw))⁻¹ : ℝ) : ℂ) = 1 := by
              rw [← Complex.ofReal_mul, mul_inv_cancel₀ hsqrt, Complex.ofReal_one]
            rw [hcancel, mul_one]
      · intro hnext0
        by_cases hh0 : vecNormSq h = 0
        · rw [ih_zero hh0, zero_mul]
        · simp only [hh0, ↓reduceIte]
          by_cases hraw0 : vecNormSq raw = 0
          · simp [hraw0]
          · exfalso
            simp only [hraw0, ↓reduceIte] at hnext0
            rw [vecNormSq_smul', Complex.norm_real, Real.norm_eq_abs, sq_abs, inv_pow,
              Real.sq_sqrt (vecNormSq_nonneg' raw),
              inv_mul_cancel₀ hraw0] at hnext0
            norm_num at hnext0
  obtain ⟨ih, hP_zero⟩ := haux m le_rfl
  unfold ARState.eval eval
  rw [Fin.prod_univ_castSucc]
  set P : ℂ := ∏ j : Fin m,
    rc.toARState.cond ⟨j.1, lt_of_lt_of_le j.2 hmlt⟩
      (fun r : Fin j.1 => v ⟨r.1, lt_of_lt_of_le (lt_trans r.2 j.2) hmlt⟩)
      (v ⟨j.1, lt_of_lt_of_le j.2 hmlt⟩)
  set h := rc.hiddenState m hmlt (fun r : Fin m => v ⟨r.1, lt_of_lt_of_le r.2 hmlt⟩)
  have hnotlt : ¬ (m + 1 < m + 1) := Nat.lt_irrefl _
  have hcond_last :
      rc.toARState.cond (Fin.last m) (fun r : Fin m => v ⟨r.1, lt_of_lt_of_le r.2 hmlt⟩)
          (v (Fin.last m)) =
        if vecNormSq h = 0 then (if v (Fin.last m) = 0 then 1 else 0)
        else (h ᵥ* rc.tensors (Fin.last m) (v (Fin.last m))) rc.lastIdx := by
    simp only [toARState, Fin.val_last, hnotlt, ↓reduceDIte]; rfl
  change P * rc.toARState.cond (Fin.last m)
      (fun r : Fin m => v ⟨r.1, lt_of_lt_of_le r.2 hmlt⟩) (v (Fin.last m)) =
    (rc.prefixVec v m hmlt ᵥ* rc.tensors (Fin.last m) (v (Fin.last m))) rc.lastIdx
  rw [hcond_last, ← ih, Matrix.smul_vecMul, Pi.smul_apply, smul_eq_mul]
  by_cases hh0 : vecNormSq h = 0
  · have hP0 : P = 0 := hP_zero hh0
    simp [hh0, hP0]
  · simp [hh0]

/-! ### Part 3: Zero-Padded `OpenMPS` with Entrywise Norm `≤ 1` -/

/-- Zero-pad a `RightCanonicalMPS n D` into a uniform `OpenMPS n D`. -/
def toOpenMPS {n D : ℕ} (rc : RightCanonicalMPS n D) : OpenMPS n D where
  leftVec i :=
    if h : i.val < rc.bondDim 0 then rc.leftVec ⟨i.val, h⟩ else 0
  tensors k s i j :=
    if hi : i.val < rc.bondDim k.castSucc then
      if hj : j.val < rc.bondDim k.succ then
        rc.tensors k s ⟨i.val, hi⟩ ⟨j.val, hj⟩
      else 0
    else 0
  rightVec j := if j.val = 0 then 1 else 0

private lemma toOpenMPS_prefixVec {n D : ℕ} (rc : RightCanonicalMPS n D)
    (v : Fin n → Fin 2) :
    ∀ (k : ℕ) (hk : k ≤ n) (i : Fin D),
      rc.toOpenMPS.prefixVec v k hk i =
        if h : i.val < rc.bondDim ⟨k, Nat.lt_succ_of_le hk⟩ then
          rc.prefixVec v k hk ⟨i.val, h⟩
        else 0
  | 0, _, _ => rfl
  | k + 1, hk, j => by
    have hkle : k ≤ n := Nat.le_of_succ_le hk
    rw [OpenMPS.prefixVec, Matrix.vecMul, dotProduct]
    simp_rw [rc.toOpenMPS_prefixVec v k hkle]
    by_cases hj : j.val < rc.bondDim ⟨k + 1, Nat.lt_succ_of_le hk⟩
    · rw [dite_eq_left hj, prefixVec, Matrix.vecMul, dotProduct]
      have hterm : ∀ i : Fin D,
          (if hi : i.val < rc.bondDim ⟨k, Nat.lt_succ_of_le hkle⟩ then
            rc.prefixVec v k hkle ⟨i.val, hi⟩ else 0) *
          rc.toOpenMPS.tensors ⟨k, hk⟩ (v ⟨k, hk⟩) i j =
          if hi : i.val < rc.bondDim ⟨k, Nat.lt_succ_of_le hkle⟩ then
            rc.prefixVec v k hkle ⟨i.val, hi⟩ *
              rc.tensors ⟨k, hk⟩ (v ⟨k, hk⟩) ⟨i.val, hi⟩ ⟨j.val, hj⟩
          else 0 := fun i => by
        by_cases hi : i.val < rc.bondDim ⟨k, Nat.lt_succ_of_le hkle⟩
        · have hi' : i.val < rc.bondDim (⟨k, hk⟩ : Fin n).castSucc := hi
          have hj' : j.val < rc.bondDim (⟨k, hk⟩ : Fin n).succ := hj
          simp only [toOpenMPS, hi, hi', hj', ↓reduceDIte]
        · simp only [hi, ↓reduceDIte, zero_mul]
      rw [Finset.sum_congr rfl (fun i _ => hterm i)]
      rw [← Finset.sum_subset (Finset.filter_subset
          (fun i : Fin D => i.val < rc.bondDim ⟨k, Nat.lt_succ_of_le hkle⟩) Finset.univ)
          (fun i _ hi => dite_eq_right (by simpa [Finset.mem_filter] using hi))]
      refine Finset.sum_bij'
        (fun i hi => ⟨i.val, (Finset.mem_filter.mp hi).2⟩)
        (fun α _ => ⟨α.val, lt_of_lt_of_le α.isLt (rc.bondDim_le _)⟩)
        (fun _ _ => Finset.mem_univ _)
        (fun α _ => Finset.mem_filter.mpr ⟨Finset.mem_univ _, α.isLt⟩)
        (fun _ _ => by ext; rfl)
        (fun _ _ => by ext; rfl)
        (fun i hi => by
          have hlt := (Finset.mem_filter.mp hi).2
          rw [dite_eq_left hlt])
    · rw [dite_eq_right hj]
      refine Finset.sum_eq_zero fun i _ => ?_
      by_cases hi : i.val < rc.bondDim ⟨k, Nat.lt_succ_of_le hkle⟩
      · have hi' : i.val < rc.bondDim (⟨k, hk⟩ : Fin n).castSucc := hi
        have hj' : ¬ (j.val < rc.bondDim (⟨k, hk⟩ : Fin n).succ) := hj
        simp only [toOpenMPS, hi, hi', hj', ↓reduceDIte, mul_zero]
      · simp only [hi, ↓reduceDIte, zero_mul]

/-- The zero-padded `OpenMPS n D` reproduces `rc.eval v` identically on all `2^n` bit strings. -/
theorem toOpenMPS_eval {n D : ℕ} (rc : RightCanonicalMPS n D)
    (v : Fin n → Fin 2) :
    rc.toOpenMPS.eval v = rc.eval v := by
  have hD : 1 ≤ D := rc.bondDim_last ▸ rc.bondDim_le (Fin.last n)
  rw [OpenMPS.eval, dotProduct]
  simp_rw [rc.toOpenMPS_prefixVec v n le_rfl]
  rw [Finset.sum_eq_single (⟨0, hD⟩ : Fin D)]
  · have h0 : (0 : ℕ) < rc.bondDim ⟨n, Nat.lt_succ_of_le le_rfl⟩ := by
      have : (⟨n, Nat.lt_succ_of_le le_rfl⟩ : Fin (n + 1)) = Fin.last n := rfl
      rw [this, rc.bondDim_last]; omega
    simp only [toOpenMPS, h0, ↓reduceDIte, ↓reduceIte, mul_one]
    rfl
  · intro j _ hj
    have hj0 : j.val ≠ 0 := fun h => hj (Fin.ext h)
    simp [toOpenMPS, hj0]
  · intro hmem; exact absurd (Finset.mem_univ _) hmem

/-- Every boundary and transfer-matrix entry of `rc.toOpenMPS` has modulus at most `1`. -/
theorem toOpenMPS_entry_norm_le_one {n D : ℕ} (rc : RightCanonicalMPS n D) :
    (∀ i : Fin D, ‖rc.toOpenMPS.leftVec i‖ ≤ 1) ∧
    (∀ (k : Fin n) (s : Fin 2) (i j : Fin D), ‖rc.toOpenMPS.tensors k s i j‖ ≤ 1) ∧
    (∀ j : Fin D, ‖rc.toOpenMPS.rightVec j‖ ≤ 1) := by
  refine ⟨?_, ?_, ?_⟩
  · intro i
    dsimp only [toOpenMPS]
    by_cases h : i.val < rc.bondDim 0
    · rw [dite_eq_left h]; exact rc.leftVec_norm_le_one ⟨i.val, h⟩
    · rw [dite_eq_right h, norm_zero]; exact zero_le_one
  · intro k s i j
    dsimp only [toOpenMPS]
    by_cases hi : i.val < rc.bondDim k.castSucc
    · rw [dite_eq_left hi]
      by_cases hj : j.val < rc.bondDim k.succ
      · rw [dite_eq_left hj]; exact rc.entry_norm_le_one k s ⟨i.val, hi⟩ ⟨j.val, hj⟩
      · rw [dite_eq_right hj, norm_zero]; exact zero_le_one
    · rw [dite_eq_right hi, norm_zero]; exact zero_le_one
  · intro j
    dsimp only [toOpenMPS]
    split_ifs <;> simp

end RightCanonicalMPS

/-! ### Part 4: Exact Right-Canonicalization of Any Unit-Normalized `OpenMPS` -/

section Canonicalization

/-- Join a length-`k` prefix and a length-`(n - k)` suffix into a length-`n` bit string. -/
private def joinBits {n k : ℕ} (hk : k ≤ n) (p : Fin k → Fin 2) (t : Fin (n - k) → Fin 2) :
    Fin n → Fin 2 :=
  fun i => if h : i.val < k then p ⟨i.val, h⟩ else t ⟨i.val - k, by omega⟩

/-- Suffix slice of a wavefunction `Φ` conditioned on prefix `p : Fin k → Fin 2`. -/
private noncomputable def suffixVec {n : ℕ} (Φ : (Fin n → Fin 2) → ℂ)
    (k : ℕ) (hk : k ≤ n) (p : Fin k → Fin 2) :
    EuclideanSpace ℂ (Fin (n - k) → Fin 2) :=
  (EuclideanSpace.equiv _ ℂ).symm (fun t => Φ (joinBits hk p t))

/-- One-bit slicing linear map `SuffixSpace n k →ₗ[ℂ] SuffixSpace n (k + 1)` fixing the first
suffix bit to `s : Fin 2`. -/
private noncomputable def sliceBit {n k : ℕ} (hk : k < n) (s : Fin 2) :
    EuclideanSpace ℂ (Fin (n - k) → Fin 2) →ₗ[ℂ]
      EuclideanSpace ℂ (Fin (n - (k + 1)) → Fin 2) where
  toFun x := (EuclideanSpace.equiv _ ℂ).symm fun t =>
    x (fun r => if hr : r.val = 0 then s else t ⟨r.val - 1, by omega⟩)
  map_add' x y := by ext t; rfl
  map_smul' c x := by ext t; rfl

private lemma sliceBit_suffixVec {n : ℕ} (Φ : (Fin n → Fin 2) → ℂ) {k : ℕ} (hk : k < n)
    (p : Fin k → Fin 2) (s : Fin 2) :
    sliceBit hk s (suffixVec Φ k (Nat.le_of_lt hk) p) =
      suffixVec Φ (k + 1) hk (Fin.snoc p s) := by
  ext t
  change Φ (joinBits (Nat.le_of_lt hk) p
      (fun r => if hr : r.val = 0 then s else t ⟨r.val - 1, by omega⟩)) =
    Φ (joinBits hk (Fin.snoc p s) t)
  congr 1
  funext i
  unfold joinBits
  by_cases hi : i.val < k
  · have hi' : i.val < k + 1 := by omega
    rw [dite_eq_left hi, dite_eq_left hi']
    have hidx : (⟨i.val, hi'⟩ : Fin (k + 1)) = (⟨i.val, hi⟩ : Fin k).castSucc := rfl
    rw [hidx, Fin.snoc_castSucc]
  · rw [dite_eq_right hi]
    by_cases heq : i.val = k
    · have hi' : i.val < k + 1 := by omega
      have h0 : i.val - k = 0 := by omega
      rw [dite_eq_left hi']
      dsimp only
      rw [dite_eq_left h0]
      have hidx : (⟨i.val, hi'⟩ : Fin (k + 1)) = Fin.last k := by ext; simp [heq]
      rw [hidx, Fin.snoc_last]
    · have hnot : ¬ (i.val < k + 1) := by omega
      have hne0 : ¬ (i.val - k = 0) := by omega
      rw [dite_eq_right hnot]
      dsimp only
      rw [dite_eq_right hne0]
      congr 1

/-- Bijection splitting `Fin (n - k) → Fin 2` into its head bit and tail suffix. -/
private def suffixSplitEquiv {n k : ℕ} (hk : k < n) :
    (Fin (n - k) → Fin 2) ≃ Fin 2 × (Fin (n - (k + 1)) → Fin 2) where
  toFun t := (t ⟨0, by omega⟩, fun r => t ⟨r.val + 1, by omega⟩)
  invFun p r := if h : r.val = 0 then p.1 else p.2 ⟨r.val - 1, by omega⟩
  left_inv t := by
    funext r
    dsimp only
    by_cases h : r.val = 0
    · rw [dite_eq_left h]; congr 1; ext; exact h.symm
    · rw [dite_eq_right h]; congr 1; ext; dsimp; omega
  right_inv p := by
    rcases p with ⟨s, t⟩
    ext
    · simp
    · simp

private lemma sum_inner_sliceBit {n k : ℕ} (hk : k < n)
    (x y : EuclideanSpace ℂ (Fin (n - k) → Fin 2)) :
    (∑ s : Fin 2, @inner ℂ _ _ (sliceBit hk s x) (sliceBit hk s y)) =
      @inner ℂ _ _ x y := by
  simp only [EuclideanSpace.inner_eq_star_dotProduct, dotProduct]
  rw [← Fintype.sum_prod_type']
  refine (Fintype.sum_equiv (suffixSplitEquiv hk).symm _ _ fun ⟨s, t⟩ => ?_).trans rfl
  rfl

/-- Right-contracted suffix vector of an `OpenMPS n D` from virtual index `α` at cut `k`. -/
private def openMPSRightVec {n D : ℕ} (mps : OpenMPS n D) :
    (k : ℕ) → (hk : k ≤ n) → Fin D → (Fin (n - k) → Fin 2) → ℂ
  | k, hk, α, t =>
      if h : k < n then
        ∑ β : Fin D,
          mps.tensors ⟨k, h⟩ (t ⟨0, by omega⟩) α β *
            openMPSRightVec mps (k + 1) h β (fun r => t ⟨r.val + 1, by omega⟩)
      else mps.rightVec α
termination_by k => n - k

private lemma openMPS_eval_split {n D : ℕ} (mps : OpenMPS n D)
    (v : Fin n → Fin 2) :
    ∀ (k : ℕ) (hk : k ≤ n),
      mps.eval v =
        ∑ α : Fin D,
          mps.prefixVec v k hk α *
            openMPSRightVec mps k hk α (fun r => v ⟨k + r.val, by omega⟩) := by
  suffices h : ∀ (m k : ℕ) (hm : n - k = m) (hk : k ≤ n),
      mps.eval v =
        ∑ α : Fin D,
          mps.prefixVec v k hk α *
            openMPSRightVec mps k hk α (fun r => v ⟨k + r.val, by omega⟩) from
    fun k hk => h (n - k) k rfl hk
  intro m
  induction m with
  | zero =>
    intro k hm hk
    have hkn : k = n := by omega
    subst hkn
    rw [OpenMPS.eval, dotProduct]
    refine Finset.sum_congr rfl fun α _ => ?_
    rw [openMPSRightVec]
    simp
  | succ m ih =>
    intro k hm hk
    have hlt : k < n := by omega
    have hih := ih (k + 1) (by omega) hlt
    rw [hih]
    have hpre : ∀ β : Fin D,
        mps.prefixVec v (k + 1) hlt β =
          ∑ α : Fin D,
            mps.prefixVec v k hk α * mps.tensors ⟨k, hlt⟩ (v ⟨k, hlt⟩) α β :=
      fun _ => rfl
    simp_rw [hpre, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun α _ => ?_
    rw [openMPSRightVec, dite_eq_left hlt, Finset.mul_sum]
    refine Finset.sum_congr rfl fun β _ => ?_
    have h0 :
        (⟨k + (⟨0, by omega⟩ : Fin (n - k)).val, by omega⟩ : Fin n) = ⟨k, hlt⟩ := by
      ext; simp
    have htail :
        (fun r : Fin (n - (k + 1)) => v ⟨k + (r.val + 1), by omega⟩) =
          (fun r : Fin (n - (k + 1)) => v ⟨k + 1 + r.val, by omega⟩) := by
      funext r; congr 1; ext; dsimp; omega
    rw [h0, htail, mul_assoc]

private lemma openMPS_prefixVec_joinBits {n D : ℕ} (mps : OpenMPS n D)
    {k : ℕ} (hk : k ≤ n) (p : Fin k → Fin 2) (t₁ t₂ : Fin (n - k) → Fin 2) :
    ∀ (j : ℕ) (hj : j ≤ k),
      mps.prefixVec (joinBits hk p t₁) j (hj.trans hk) =
        mps.prefixVec (joinBits hk p t₂) j (hj.trans hk)
  | 0, _ => rfl
  | j + 1, hj => by
    have hj' : j ≤ k := Nat.le_of_succ_le hj
    rw [OpenMPS.prefixVec, OpenMPS.prefixVec,
      openMPS_prefixVec_joinBits mps hk p t₁ t₂ j hj']
    have hbit :
        joinBits hk p t₁ ⟨j, hj.trans hk⟩ = joinBits hk p t₂ ⟨j, hj.trans hk⟩ := by
      simp [joinBits, show j < k by omega]
    rw [hbit]

/-- **Exact Right-Canonicalization of Unit-Normalized Open MPS**:
every `OpenMPS n D` with unit Euclidean norm (`∑ v, ‖mps.eval v‖^2 = 1`) admits an exact
variable-bond `RightCanonicalMPS n D` reproducing all `2^n` amplitudes identically. -/
theorem exists_rightCanonical_of_openMPS {n D : ℕ} (mps : OpenMPS n D)
    (hnorm : (∑ v : Fin n → Fin 2, ‖mps.eval v‖ ^ 2) = 1) :
    ∃ rc : RightCanonicalMPS n D, ∀ v : Fin n → Fin 2, rc.eval v = mps.eval v := by
  classical
  let V : (k : Fin (n + 1)) → Submodule ℂ (EuclideanSpace ℂ (Fin (n - k.1) → Fin 2)) :=
    fun k => Submodule.span ℂ (Set.range (suffixVec mps.eval k.1 (Nat.le_of_lt_succ k.2)))
  have hfin_le : ∀ k : Fin (n + 1), Module.finrank ℂ (V k) ≤ D := by
    intro k
    let Rvec : Fin D → EuclideanSpace ℂ (Fin (n - k.1) → Fin 2) :=
      fun α => (EuclideanSpace.equiv _ ℂ).symm
        (openMPSRightVec mps k.1 (Nat.le_of_lt_succ k.2) α)
    have hsub : V k ≤ Submodule.span ℂ (Set.range Rvec) := by
      rw [Submodule.span_le]
      rintro _ ⟨p, rfl⟩
      let t0 : Fin (n - k.1) → Fin 2 := fun _ => 0
      have hcomb : suffixVec mps.eval k.1 (Nat.le_of_lt_succ k.2) p =
          ∑ α : Fin D, mps.prefixVec (joinBits (Nat.le_of_lt_succ k.2) p t0)
              k.1 (Nat.le_of_lt_succ k.2) α • Rvec α := by
        ext t
        change mps.eval (joinBits (Nat.le_of_lt_succ k.2) p t) =
          (∑ α : Fin D, mps.prefixVec (joinBits (Nat.le_of_lt_succ k.2) p t0)
              k.1 (Nat.le_of_lt_succ k.2) α • Rvec α) t
        rw [openMPS_eval_split mps (joinBits (Nat.le_of_lt_succ k.2) p t)
          k.1 (Nat.le_of_lt_succ k.2)]
        rw [openMPS_prefixVec_joinBits mps (Nat.le_of_lt_succ k.2) p t t0 k.1 le_rfl]
        have hsum_apply :
            (∑ α : Fin D, mps.prefixVec (joinBits (Nat.le_of_lt_succ k.2) p t0)
                k.1 (Nat.le_of_lt_succ k.2) α • Rvec α) t =
              ∑ α : Fin D, mps.prefixVec (joinBits (Nat.le_of_lt_succ k.2) p t0)
                k.1 (Nat.le_of_lt_succ k.2) α * Rvec α t := by
          simp
        rw [hsum_apply]
        refine Finset.sum_congr rfl fun α _ => ?_
        congr 1
        have htail :
            (fun r : Fin (n - k.1) =>
                joinBits (Nat.le_of_lt_succ k.2) p t ⟨k.1 + r.val, by omega⟩) = t := by
          funext r
          unfold joinBits
          have hnot : ¬ (k.1 + r.val < k.1) := by omega
          rw [dite_eq_right hnot]
          congr 1; ext; dsimp; omega
        rw [htail]; rfl
      rw [hcomb]
      exact Submodule.sum_mem _ fun α _ =>
        Submodule.smul_mem _ _ (Submodule.subset_span ⟨α, rfl⟩)
    let φ : (Fin D → ℂ) →ₗ[ℂ] EuclideanSpace ℂ (Fin (n - k.1) → Fin 2) :=
      Fintype.linearCombination ℂ Rvec
    have hsub_range : V k ≤ LinearMap.range φ := by
      rw [Fintype.range_linearCombination]
      exact hsub
    calc Module.finrank ℂ (V k)
        ≤ Module.finrank ℂ (LinearMap.range φ) := Submodule.finrank_mono hsub_range
      _ ≤ Module.finrank ℂ (Fin D → ℂ) := LinearMap.finrank_range_le φ
      _ = D := by simp
  -- Global state vector in `SuffixSpace n 0`
  let Φ0 : EuclideanSpace ℂ (Fin (n - 0) → Fin 2) :=
    suffixVec mps.eval 0 (Nat.zero_le n) Fin.elim0
  have hΦ0_norm : ‖Φ0‖ ^ 2 = 1 := by
    rw [EuclideanSpace.norm_sq_eq]
    have hEq : (∑ t : Fin (n - 0) → Fin 2, ‖Φ0 t‖ ^ 2) =
        ∑ v : Fin n → Fin 2, ‖mps.eval v‖ ^ 2 := by
      refine Fintype.sum_equiv
        (Equiv.arrowCongr (finCongr (Nat.sub_zero n)) (Equiv.refl _))
        _ _ fun t => ?_
      change ‖mps.eval (joinBits (Nat.zero_le n) Fin.elim0 t)‖ ^ 2 =
        ‖mps.eval (fun i : Fin n => t (finCongr (Nat.sub_zero n).symm i))‖ ^ 2
      have harg : joinBits (Nat.zero_le n) Fin.elim0 t =
          (fun i : Fin n => t (finCongr (Nat.sub_zero n).symm i)) := by
        funext i; unfold joinBits; simp
      rw [harg]
    rw [hEq, hnorm]
  have hΦ0_ne : Φ0 ≠ 0 := by
    intro h0; rw [h0, norm_zero, zero_pow (by norm_num)] at hΦ0_norm; norm_num at hΦ0_norm
  have hdim0 : Module.finrank ℂ (V 0) = 1 := by
    have hrange : Set.range (suffixVec mps.eval 0 (Nat.zero_le n)) = {Φ0} := by
      ext x; simp only [Set.mem_range, Set.mem_singleton_iff]
      constructor
      · rintro ⟨p, rfl⟩; congr 1; funext i; exact Fin.elim0 i
      · rintro rfl; exact ⟨Fin.elim0, rfl⟩
    change Module.finrank ℂ
      (Submodule.span ℂ (Set.range (suffixVec mps.eval 0 (Nat.zero_le n)))) = 1
    rw [hrange, finrank_span_singleton hΦ0_ne]
  let emptyT : Fin (n - n) → Fin 2 := fun i => Fin.elim0 (Fin.cast (Nat.sub_self n) i)
  have hdimLast : Module.finrank ℂ (V (Fin.last n)) = 1 := by
    have htop_dim : Module.finrank ℂ (EuclideanSpace ℂ (Fin (n - n) → Fin 2)) = 1 := by
      rw [finrank_euclideanSpace, Fintype.card_fun, Fintype.card_fin, Fintype.card_fin,
        Nat.sub_self, pow_zero]
    have hle1 : Module.finrank ℂ (V (Fin.last n)) ≤ 1 :=
      (Submodule.finrank_le (V (Fin.last n))).trans_eq htop_dim
    have hne_bot : V (Fin.last n) ≠ ⊥ := by
      have hex : ∃ v : Fin n → Fin 2, mps.eval v ≠ 0 := by
        by_contra hall
        push Not at hall
        have h0 : (∑ v : Fin n → Fin 2, ‖mps.eval v‖ ^ 2) = 0 :=
          Finset.sum_eq_zero fun v _ => by simp [hall v]
        linarith
      obtain ⟨v, hv⟩ := hex
      intro hbot
      have hmem : suffixVec mps.eval n le_rfl v ∈ V (Fin.last n) :=
        Submodule.subset_span ⟨v, rfl⟩
      rw [hbot, Submodule.mem_bot] at hmem
      have hev : suffixVec mps.eval n le_rfl v emptyT = 0 := by
        rw [hmem]; rfl
      have hjoin : joinBits le_rfl v emptyT = v := by
        funext i; unfold joinBits; rw [dite_eq_left i.isLt]
      exact hv (by simpa [suffixVec, hjoin] using hev)
    have : Nontrivial (V (Fin.last n)) := Submodule.nontrivial_iff_ne_bot.mpr hne_bot
    have hpos : 0 < Module.finrank ℂ (V (Fin.last n)) := Module.finrank_pos
    omega
  -- Orthonormal basis of every suffix subspace `V k`
  let b : (k : Fin (n + 1)) → OrthonormalBasis (Fin (Module.finrank ℂ (V k))) ℂ (V k) :=
    fun k => stdOrthonormalBasis ℂ (V k)
  -- Closure of suffix subspaces under `sliceBit`
  have hslice_mem : ∀ (k : Fin n) (s : Fin 2) (x : V k.castSucc),
      sliceBit k.isLt s x.1 ∈ V k.succ := by
    intro k s x
    refine Submodule.span_induction (p := fun y _ => sliceBit k.isLt s y ∈ V k.succ)
      ?_ ?_ ?_ ?_ x.2
    · rintro _ ⟨p, rfl⟩
      change sliceBit k.isLt s (suffixVec mps.eval k.1 (Nat.le_of_lt k.isLt) p) ∈ V k.succ
      rw [sliceBit_suffixVec]
      exact Submodule.subset_span ⟨Fin.snoc p s, rfl⟩
    · simp
    · intro y₁ y₂ _ _ h₁ h₂; rw [map_add]; exact Submodule.add_mem _ h₁ h₂
    · intro c y _ hy; rw [map_smul]; exact Submodule.smul_mem _ c hy
  -- Unit phase at the 1-dimensional right boundary `Fin.last n`
  let last0 : Fin (Module.finrank ℂ (V (Fin.last n))) := ⟨0, by rw [hdimLast]; omega⟩
  let uPhase : ℂ := (b (Fin.last n) last0).1 emptyT
  have huPhase_norm : ‖uPhase‖ = 1 := by
    have hbnorm : ‖(b (Fin.last n) last0).1‖ = 1 :=
      (b (Fin.last n)).orthonormal.1 last0
    have hsq : ‖uPhase‖ ^ 2 = 1 := by
      have h1 : (∑ t : Fin (n - n) → Fin 2, ‖(b (Fin.last n) last0).1 t‖ ^ 2) = 1 := by
        have := (EuclideanSpace.norm_sq_eq (b (Fin.last n) last0).1).symm
        rw [hbnorm, one_pow] at this
        exact this
      rw [Finset.sum_eq_single emptyT] at h1
      · exact h1
      · intro t _ ht
        exfalso; apply ht; funext i; exact Fin.elim0 (Fin.cast (Nat.sub_self n) i)
      · intro hmem; exact absurd (Finset.mem_univ _) hmem
    nlinarith [norm_nonneg uPhase]
  -- Define left vector and transfer matrices
  let Φ0V : V 0 := ⟨Φ0, Submodule.subset_span ⟨Fin.elim0, rfl⟩⟩
  let leftV : Fin (Module.finrank ℂ (V 0)) → ℂ :=
    fun α => uPhase * @inner ℂ _ _ (b 0 α).1 Φ0
  let tens : (k : Fin n) → Fin 2 →
      Matrix (Fin (Module.finrank ℂ (V k.castSucc))) (Fin (Module.finrank ℂ (V k.succ))) ℂ :=
    fun k s α β =>
      @inner ℂ _ _ (b k.succ β).1 (sliceBit k.isLt s (b k.castSucc α).1)
  -- Verify `leftVec_norm_sq = 1`
  have hleft_norm : vecNormSq leftV = 1 := by
    unfold vecNormSq
    have hterm : ∀ α : Fin (Module.finrank ℂ (V 0)),
        ‖leftV α‖ ^ 2 = ‖(b 0).repr Φ0V α‖ ^ 2 := fun α => by
      dsimp only [leftV]
      rw [norm_mul, huPhase_norm, one_mul, OrthonormalBasis.repr_apply_apply]
      rfl
    simp_rw [hterm]
    have hparseval :
        (∑ α : Fin (Module.finrank ℂ (V 0)), ‖(b 0).repr Φ0V α‖ ^ 2) = ‖Φ0V‖ ^ 2 := by
      have := EuclideanSpace.norm_sq_eq ((b 0).repr Φ0V)
      rw [(b 0).repr.norm_map] at this
      exact this.symm
    rw [hparseval]
    exact hΦ0_norm
  -- Verify `right_iso` at every site `k : Fin n`
  have hright_iso : ∀ k : Fin n, ∑ s : Fin 2, tens k s * (tens k s)ᴴ = 1 := by
    intro k
    ext α γ
    rw [Matrix.sum_apply, Matrix.one_apply]
    have hmul : ∀ s : Fin 2,
        (tens k s * (tens k s)ᴴ) α γ =
          @inner ℂ _ _ (sliceBit k.isLt s (b k.castSucc γ).1)
            (sliceBit k.isLt s (b k.castSucc α).1) := by
      intro s
      rw [Matrix.mul_apply]
      let xα : V k.succ := ⟨_, hslice_mem k s (b k.castSucc α)⟩
      let xγ : V k.succ := ⟨_, hslice_mem k s (b k.castSucc γ)⟩
      have hparseval := (b k.succ).sum_inner_mul_inner xγ xα
      change (∑ j, tens k s α j * (tens k s)ᴴ j γ) = @inner ℂ _ _ xγ xα
      rw [← hparseval]
      refine Finset.sum_congr rfl fun β _ => ?_
      rw [Matrix.conjTranspose_apply, mul_comm]
      change (starRingEnd ℂ) (@inner ℂ _ _ ((b k.succ) β) xγ) *
          @inner ℂ _ _ ((b k.succ) β) xα =
        @inner ℂ _ _ xγ ((b k.succ) β) * @inner ℂ _ _ ((b k.succ) β) xα
      rw [inner_conj_symm]
    simp_rw [hmul, sum_inner_sliceBit]
    have hortho := (b k.castSucc).orthonormal
    by_cases hαγ : α = γ
    · subst hαγ
      simp only [↓reduceIte]
      change @inner ℂ _ _ (b k.castSucc α) (b k.castSucc α) = 1
      rw [inner_self_eq_norm_sq_to_K, hortho.1 α]; simp
    · simp only [hαγ, ↓reduceIte]
      exact hortho.2 (Ne.symm hαγ)
  let rc : RightCanonicalMPS n D :=
    { bondDim := fun k => Module.finrank ℂ (V k)
      bondDim_le := hfin_le
      bondDim_zero := hdim0
      bondDim_last := hdimLast
      leftVec := leftV
      leftVec_norm_sq := hleft_norm
      tensors := tens
      right_iso := hright_iso }
  -- Prove exact reconstruction at every cut `k ≤ n`
  have hrecon : ∀ (k : ℕ) (hk : k ≤ n) (v : Fin n → Fin 2),
      (∑ α : Fin (rc.bondDim ⟨k, Nat.lt_succ_of_le hk⟩),
          rc.prefixVec v k hk α • (b ⟨k, Nat.lt_succ_of_le hk⟩ α).1) =
        uPhase • suffixVec mps.eval k hk
          (fun r : Fin k => v ⟨r.1, lt_of_lt_of_le r.2 hk⟩) := by
    intro k
    induction k with
    | zero =>
      intro hk v
      have hsum : (∑ α : Fin (Module.finrank ℂ (V 0)),
          @inner ℂ _ _ (b 0 α).1 Φ0 • (b 0 α).1) = Φ0 := by
        have hrepr := (b 0).sum_repr' Φ0V
        have hcoe := congrArg (V 0).subtype hrepr
        rw [map_sum] at hcoe
        simp only [map_smul, Submodule.coe_subtype] at hcoe
        exact hcoe
      have hpref0 : (fun r : Fin 0 => v ⟨r.1, lt_of_lt_of_le r.2 hk⟩) = Fin.elim0 := by
        funext r; exact Fin.elim0 r
      rw [hpref0]
      change (∑ α : Fin (Module.finrank ℂ (V 0)),
          (uPhase * @inner ℂ _ _ (b 0 α).1 Φ0) • (b 0 α).1) = uPhase • Φ0
      simp_rw [mul_smul]
      rw [← Finset.smul_sum, hsum]
      rfl
    | succ k ih =>
      intro hk v
      have hkle : k ≤ n := Nat.le_of_succ_le hk
      have hih := ih hkle v
      -- Slice both sides by `sliceBit hk (v ⟨k, hk⟩)`
      have hslice_eq := congrArg (sliceBit hk (v ⟨k, hk⟩)) hih
      rw [map_sum, map_smul, sliceBit_suffixVec] at hslice_eq
      have hsnoc_pref :
          Fin.snoc (fun r : Fin k => v ⟨r.1, lt_of_lt_of_le r.2 hkle⟩) (v ⟨k, hk⟩) =
            (fun r : Fin (k + 1) => v ⟨r.1, lt_of_lt_of_le r.2 hk⟩) := by
        funext r
        refine Fin.lastCases ?_ (fun r' => ?_) r
        · simp
        · simp
      rw [hsnoc_pref] at hslice_eq
      rw [← hslice_eq]
      -- Expand each sliced basis vector in `b (k + 1)`
      have hexp : ∀ α : Fin (rc.bondDim ⟨k, Nat.lt_succ_of_le hkle⟩),
          sliceBit hk (v ⟨k, hk⟩) (b ⟨k, Nat.lt_succ_of_le hkle⟩ α).1 =
            ∑ β : Fin (rc.bondDim ⟨k + 1, Nat.lt_succ_of_le hk⟩),
              tens ⟨k, hk⟩ (v ⟨k, hk⟩) α β •
                (b ⟨k + 1, Nat.lt_succ_of_le hk⟩ β).1 := by
        intro α
        let y : V ⟨k + 1, Nat.lt_succ_of_le hk⟩ :=
          ⟨_, hslice_mem ⟨k, hk⟩ (v ⟨k, hk⟩) (b ⟨k, Nat.lt_succ_of_le hkle⟩ α)⟩
        have hrepr := (b ⟨k + 1, Nat.lt_succ_of_le hk⟩).sum_repr' y
        have hcoe := congrArg (V ⟨k + 1, Nat.lt_succ_of_le hk⟩).subtype hrepr
        rw [map_sum] at hcoe
        simp only [map_smul, Submodule.coe_subtype] at hcoe
        exact hcoe.symm
      simp_rw [map_smul, hexp, Finset.smul_sum, smul_smul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun β _ => ?_
      rw [← Finset.sum_smul]
      rfl
  refine ⟨rc, fun v => ?_⟩
  have hn_eq := hrecon n le_rfl v
  have hev : (∑ α : Fin (rc.bondDim (Fin.last n)),
      rc.prefixVec v n le_rfl α • (b (Fin.last n) α).1) emptyT =
        (uPhase • suffixVec mps.eval n le_rfl (fun r : Fin n => v ⟨r.1, r.2⟩)) emptyT :=
    congrArg (fun x : EuclideanSpace ℂ (Fin (n - n) → Fin 2) => x emptyT) hn_eq
  have hsum_apply :
      (∑ α : Fin (rc.bondDim (Fin.last n)),
          rc.prefixVec v n le_rfl α • (b (Fin.last n) α).1) emptyT =
        rc.eval v * uPhase := by
    have h1 :
        (∑ α : Fin (rc.bondDim (Fin.last n)),
            rc.prefixVec v n le_rfl α • (b (Fin.last n) α).1) emptyT =
          ∑ α : Fin (rc.bondDim (Fin.last n)),
            rc.prefixVec v n le_rfl α * (b (Fin.last n) α).1 emptyT := by simp
    rw [h1, Finset.sum_eq_single rc.lastIdx]
    · rfl
    · intro α _ hα
      exfalso; apply hα; ext; change α.val = 0
      have hlt : α.val < 1 := rc.bondDim_last ▸ α.isLt
      omega
    · intro hmem; exact absurd (Finset.mem_univ _) hmem
  have hrhs :
      (uPhase • suffixVec mps.eval n le_rfl (fun r : Fin n => v ⟨r.1, r.2⟩)) emptyT =
        uPhase * mps.eval v := by
    change uPhase * mps.eval (joinBits le_rfl (fun r : Fin n => v ⟨r.1, r.2⟩) emptyT) = _
    congr 2; funext i; unfold joinBits; rw [dite_eq_left i.isLt]
  rw [hsum_apply, hrhs] at hev
  have hu_ne : uPhase ≠ 0 := by
    intro h0; rw [h0, norm_zero] at huPhase_norm; norm_num at huPhase_norm
  exact mul_right_cancel₀ hu_ne (hev.trans (mul_comm uPhase (mps.eval v)))

end Canonicalization

end Autoregressive
end RigorousNN
