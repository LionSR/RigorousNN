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
  `OpenMPS n D`, by one factorization `A_k^s C_{k+1} = C_k T_k^s` for each site from the right end.
-/

open scoped BigOperators Matrix

namespace RigorousNN
namespace Autoregressive

/-! ### Part 1: Variable-Bond Right-Canonical Open MPS -/

/-- Variable-bond right-canonical open-boundary MPS on `n` sites of local dimension `d` (by default
qubits) with bond dimensions bounded by `D`, singleton endpoints (`bondDim 0 = 1`,
`bondDim (Fin.last n) = 1`), unit-norm left boundary vector, and right-isometric transfer tensors
`∑_s A_k^s (A_k^s)ᴴ = I` at every site `k : Fin n`. -/
structure RightCanonicalMPS (n D : ℕ) (d : ℕ := 2) where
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
  tensors : (k : Fin n) → Fin d →
    Matrix (Fin (bondDim k.castSucc)) (Fin (bondDim k.succ)) ℂ
  /-- Exact right-isometry condition at every site `k : Fin n`. -/
  right_iso : ∀ k : Fin n, ∑ s : Fin d, tensors k s * (tensors k s)ᴴ = 1

namespace RightCanonicalMPS

/-- Helper index `0` in `Fin (rc.bondDim (Fin.last n))`. -/
def lastIdx {n D d : ℕ} (rc : RightCanonicalMPS n D d) : Fin (rc.bondDim (Fin.last n)) :=
  ⟨0, by rw [rc.bondDim_last]; omega⟩

/-- Left-contracted prefix vector of a `RightCanonicalMPS` along `v`. -/
def prefixVec {n D d : ℕ} (rc : RightCanonicalMPS n D d) (v : Fin n → Fin d) :
    (k : ℕ) → (hk : k ≤ n) → (Fin (rc.bondDim ⟨k, Nat.lt_succ_of_le hk⟩) → ℂ)
  | 0, _ => rc.leftVec
  | k + 1, hk =>
      rc.prefixVec v k (Nat.le_of_succ_le hk) ᵥ* rc.tensors ⟨k, hk⟩ (v ⟨k, hk⟩)

/-- Amplitude evaluation of a `RightCanonicalMPS` on computational basis state `v`. -/
def eval {n D d : ℕ} (rc : RightCanonicalMPS n D d) (v : Fin n → Fin d) : ℂ :=
  rc.prefixVec v n le_rfl rc.lastIdx

/-- Every entry of a right-isometric transfer matrix has modulus at most `1`. -/
lemma entry_norm_le_one {n D d : ℕ} (rc : RightCanonicalMPS n D d)
    (k : Fin n) (s : Fin d)
    (α : Fin (rc.bondDim k.castSucc)) (β : Fin (rc.bondDim k.succ)) :
    ‖rc.tensors k s α β‖ ≤ 1 := by
  have hdiag : (∑ s' : Fin d, (rc.tensors k s' * (rc.tensors k s')ᴴ) α α) = 1 := by
    have h1 := congrArg (fun M : Matrix _ _ ℂ => M α α) (rc.right_iso k)
    simpa only [Matrix.sum_apply, Matrix.one_apply_eq] using h1
  have hre : (∑ s' : Fin d,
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
        ∑ s' : Fin d, ∑ β' : Fin (rc.bondDim k.succ), ‖rc.tensors k s' α β'‖ ^ 2 :=
      Finset.single_le_sum
        (f := fun s' => ∑ β' : Fin (rc.bondDim k.succ), ‖rc.tensors k s' α β'‖ ^ 2)
        (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.mem_univ s)
    linarith
  nlinarith [norm_nonneg (rc.tensors k s α β)]

/-- Every entry of the unit-norm left boundary vector has modulus at most `1`. -/
lemma leftVec_norm_le_one {n D d : ℕ} (rc : RightCanonicalMPS n D d) (α : Fin (rc.bondDim 0)) :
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
      rw [vecNormSq_smul, Complex.norm_real, Real.norm_eq_abs, sq_abs, inv_pow,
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
            rw [vecNormSq_smul, Complex.norm_real, Real.norm_eq_abs, sq_abs, inv_pow,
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

/-- Zero-padding commutes with the product of a row vector and a matrix. -/
private lemma vecMul_zeroPad {m₁ m₂ D : ℕ} (h₁ : m₁ ≤ D) {x : Fin D → ℂ} {x₀ : Fin m₁ → ℂ}
    {M : Matrix (Fin D) (Fin D) ℂ} {M₀ : Matrix (Fin m₁) (Fin m₂) ℂ}
    (hx : ∀ i, x i = if h : i.val < m₁ then x₀ ⟨i.val, h⟩ else 0)
    (hM : ∀ i j, M i j = if hi : i.val < m₁ then
      if hj : j.val < m₂ then M₀ ⟨i.val, hi⟩ ⟨j.val, hj⟩ else 0 else 0) (j : Fin D) :
    (x ᵥ* M) j = if hj : j.val < m₂ then (x₀ ᵥ* M₀) ⟨j.val, hj⟩ else 0 := by
  have h : (x ᵥ* M) j = ∑ i : Fin m₁, x₀ i * if hj : j.val < m₂ then M₀ i ⟨j.val, hj⟩ else 0 := by
    refine (Fintype.sum_of_injective (Fin.castLE h₁) (Fin.castLE_injective h₁) _ _
      (fun i hi => ?_) fun i => ?_).symm
    · rw [hx, dite_eq_right fun h => hi ⟨⟨i.val, h⟩, rfl⟩, zero_mul]
    · change _ = x _ * M _ j
      rw [hx, hM]
      simp
  rw [h]
  split_ifs
  · rfl
  · simp

/-- Zero-pad a `RightCanonicalMPS n D` into a uniform `OpenMPS n D`. -/
def toOpenMPS {n D d : ℕ} (rc : RightCanonicalMPS n D d) : OpenMPS n D d where
  leftVec i :=
    if h : i.val < rc.bondDim 0 then rc.leftVec ⟨i.val, h⟩ else 0
  tensors k s i j :=
    if hi : i.val < rc.bondDim k.castSucc then
      if hj : j.val < rc.bondDim k.succ then
        rc.tensors k s ⟨i.val, hi⟩ ⟨j.val, hj⟩
      else 0
    else 0
  rightVec j := if j.val = 0 then 1 else 0

private lemma toOpenMPS_prefixVec {n D d : ℕ} (rc : RightCanonicalMPS n D d)
    (v : Fin n → Fin d) :
    ∀ (k : ℕ) (hk : k ≤ n) (i : Fin D),
      rc.toOpenMPS.prefixVec v k hk i =
        if h : i.val < rc.bondDim ⟨k, Nat.lt_succ_of_le hk⟩ then
          rc.prefixVec v k hk ⟨i.val, h⟩
        else 0
  | 0, _, _ => rfl
  | k + 1, hk, j => vecMul_zeroPad (rc.bondDim_le _)
      (rc.toOpenMPS_prefixVec v k (Nat.le_of_succ_le hk)) (fun _ _ => rfl) j

/-- The zero-padded `OpenMPS n D` reproduces `rc.eval v` identically on all `2^n` bit strings. -/
theorem toOpenMPS_eval {n D d : ℕ} (rc : RightCanonicalMPS n D d)
    (v : Fin n → Fin d) :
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
theorem toOpenMPS_entry_norm_le_one {n D d : ℕ} (rc : RightCanonicalMPS n D d) :
    (∀ i : Fin D, ‖rc.toOpenMPS.leftVec i‖ ≤ 1) ∧
    (∀ (k : Fin n) (s : Fin d) (i j : Fin D), ‖rc.toOpenMPS.tensors k s i j‖ ≤ 1) ∧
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

/-- An open-boundary MPS can be written with any larger bond dimension. -/
lemma OpenMPS.exists_eval_eq_of_le {n D D' d : ℕ} (mps : OpenMPS n D d) (h : D ≤ D') :
    ∃ mps' : OpenMPS n D' d, ∀ v, mps'.eval v = mps.eval v := by
  let mps' : OpenMPS n D' d :=
    { leftVec := fun i => if hi : i.val < D then mps.leftVec ⟨i.val, hi⟩ else 0
      tensors := fun k s i j => if hi : i.val < D then
        if hj : j.val < D then mps.tensors k s ⟨i.val, hi⟩ ⟨j.val, hj⟩ else 0 else 0
      rightVec := fun j => if hj : j.val < D then mps.rightVec ⟨j.val, hj⟩ else 0 }
  have hpre : ∀ v (k : ℕ) (hk : k ≤ n) (i : Fin D'), mps'.prefixVec v k hk i =
      if hi : i.val < D then mps.prefixVec v k hk ⟨i.val, hi⟩ else 0 := fun v k => by
    induction k with
    | zero => exact fun _ _ => rfl
    | succ k ih => exact fun hk =>
        RightCanonicalMPS.vecMul_zeroPad h (ih (Nat.le_of_succ_le hk)) fun _ _ => rfl
  refine ⟨mps', fun v => (Fintype.sum_of_injective (Fin.castLE h) (Fin.castLE_injective h) _ _
    (fun i hi => ?_) fun i => ?_).symm⟩
  · rw [hpre, dite_eq_right fun h => hi ⟨⟨i.val, h⟩, rfl⟩, zero_mul]
  · rw [hpre]
    simp [mps']

/-! ### Part 4: Exact Right-Canonicalization of Any Unit-Normalized `OpenMPS` -/

section Canonicalization

variable {n d D : ℕ}

/-- The row vector `x A_0^{v_0} ⋯ A_{k-1}^{v_{k-1}}` for matrices with variable bond dimensions. -/
private def rowChain {bd : Fin (n + 1) → ℕ}
    (A : (k : Fin n) → Fin d → Matrix (Fin (bd k.castSucc)) (Fin (bd k.succ)) ℂ)
    (x : Fin (bd 0) → ℂ) (v : Fin n → Fin d) :
    (k : ℕ) → (hk : k ≤ n) → Fin (bd ⟨k, Nat.lt_succ_of_le hk⟩) → ℂ
  | 0, _ => x
  | k + 1, hk => rowChain A x v k (Nat.le_of_succ_le hk) ᵥ* A ⟨k, hk⟩ (v ⟨k, hk⟩)

/-- Absorb the first matrix into the initial vector. -/
private lemma rowChain_succ {bd : Fin (n + 2) → ℕ}
    (A : (k : Fin (n + 1)) → Fin d → Matrix (Fin (bd k.castSucc)) (Fin (bd k.succ)) ℂ)
    (x : Fin (bd 0) → ℂ) (v : Fin (n + 1) → Fin d) : ∀ (k : ℕ) (hk : k ≤ n),
    rowChain A x v (k + 1) (Nat.succ_le_succ hk) =
      rowChain (bd := fun j => bd j.succ) (fun j => A j.succ) (x ᵥ* A 0 (v 0))
        (fun j => v j.succ) k hk
  | 0, _ => rfl
  | k + 1, hk => by
    rw [rowChain, rowChain_succ A x v k (Nat.le_of_succ_le hk)]
    rfl

/-- Right isometries preserve the total squared norm. -/
private lemma sum_vecNormSq_rowChain : ∀ {n : ℕ} {bd : Fin (n + 1) → ℕ}
    (A : (k : Fin n) → Fin d → Matrix (Fin (bd k.castSucc)) (Fin (bd k.succ)) ℂ)
    (_ : ∀ k, ∑ s, A k s * (A k s)ᴴ = 1) (x : Fin (bd 0) → ℂ),
    ∑ v, vecNormSq (rowChain A x v n le_rfl) = vecNormSq x
  | 0, _, _, _, _ => by simp [rowChain]
  | n + 1, bd, A, hA, x => by
    rw [← (Fin.consEquiv fun _ : Fin (n + 1) => Fin d).sum_comp, Fintype.sum_prod_type]
    refine Eq.trans (Finset.sum_congr rfl fun s _ => ?_) (sum_vecNormSq_vecMul (A 0) (hA 0) x)
    refine Eq.trans (Finset.sum_congr rfl fun w _ => ?_) (sum_vecNormSq_rowChain
      (bd := fun j => bd j.succ) (fun j => A j.succ) (fun j => hA j.succ) (x ᵥ* A 0 s))
    exact congrArg vecNormSq (rowChain_succ A x (Fin.cons s w) n le_rfl)

/-- Every matrix `X` with `D` rows is `L * Q`, where the rows of `Q` are orthonormal and `Q` has at
most `D` rows. -/
private lemma exists_mul_rowIsometry {κ : Type*} [Fintype κ] (X : Matrix (Fin D) κ ℂ) :
    ∃ (r : ℕ) (L : Matrix (Fin D) (Fin r) ℂ) (Q : Matrix (Fin r) κ ℂ),
      r ≤ D ∧ Q * Qᴴ = 1 ∧ X = L * Q := by
  let row : Fin D → EuclideanSpace ℂ κ := fun i => (EuclideanSpace.equiv κ ℂ).symm (X i)
  let V := Submodule.span ℂ (Set.range row)
  let b := stdOrthonormalBasis ℂ V
  refine ⟨Module.finrank ℂ V, .of fun i j => @inner ℂ _ _ (b j : EuclideanSpace ℂ κ) (row i),
    .of fun j t => (b j : EuclideanSpace ℂ κ) t, ?_, ?_, ?_⟩
  · exact (finrank_range_le_card (R := ℂ) row).trans_eq (Fintype.card_fin D)
  · ext j l
    have h := orthonormal_iff_ite.mp b.orthonormal l j
    rw [Submodule.coe_inner, EuclideanSpace.inner_eq_star_dotProduct] at h
    rw [Matrix.one_apply, Matrix.mul_apply]
    exact h.trans (by simp only [eq_comm])
  · ext i t
    have h := b.sum_repr' ⟨row i, Submodule.subset_span ⟨i, rfl⟩⟩
    have h' := congrArg (fun y : V => (y : EuclideanSpace ℂ κ) t) h
    simpa [Matrix.mul_apply, row] using h'.symm

/-- Right-canonical form from the right end to the left end, by one factorization
`A_k^s C_{k+1} = C_k T_k^s` for each site. -/
private lemma exists_rightIsometric_chain (hD : 1 ≤ D) (R : Fin D → ℂ) : ∀ {n : ℕ}
    (A : Fin n → Fin d → Matrix (Fin D) (Fin D) ℂ),
    ∃ (bd : Fin (n + 1) → ℕ)
      (T : (k : Fin n) → Fin d → Matrix (Fin (bd k.castSucc)) (Fin (bd k.succ)) ℂ)
      (C : Matrix (Fin D) (Fin (bd 0)) ℂ) (hlast : bd (Fin.last n) = 1),
      (∀ k, bd k ≤ D) ∧ (∀ k, ∑ s, T k s * (T k s)ᴴ = 1) ∧
      ∀ x v, rowChain (bd := fun _ => D) A x v n le_rfl ⬝ᵥ R =
        rowChain T (x ᵥ* C) v n le_rfl ⟨0, hlast.symm ▸ Nat.one_pos⟩
  | 0, _ => ⟨fun _ => 1, fun k => k.elim0, .of fun i _ => R i, rfl, fun _ => hD,
      fun k => k.elim0, fun _ _ => rfl⟩
  | n + 1, A => by
    obtain ⟨bd, T, C, hlast, hbd, hT, heval⟩ := exists_rightIsometric_chain hD R
      fun k => A k.succ
    obtain ⟨r, L, Q, hr, hQ, hX⟩ := exists_mul_rowIsometry
      (.of fun i (p : Fin d × Fin (bd 0)) => (A 0 p.1 * C) i p.2)
    let T₀ : Fin d → Matrix (Fin r) (Fin (bd 0)) ℂ := fun s => .of fun i j => Q i (s, j)
    have hstep : ∀ s, A 0 s * C = L * T₀ s := fun s => by
      ext i j
      exact congrFun (congrFun hX i) (s, j)
    have hT₀ : ∑ s, T₀ s * (T₀ s)ᴴ = 1 := by
      rw [← hQ]
      ext i j
      simp only [Matrix.sum_apply, Matrix.mul_apply, Fintype.sum_prod_type]
      rfl
    refine ⟨Fin.cons r bd, Fin.cases T₀ T, L, hlast, Fin.cases hr hbd, Fin.cases hT₀ hT,
      fun x v => ?_⟩
    refine (congrArg (· ⬝ᵥ R) (rowChain_succ (bd := fun _ => D) A x v n le_rfl)).trans ?_
    refine (heval _ _).trans ?_
    rw [Matrix.vecMul_vecMul, hstep, ← Matrix.vecMul_vecMul]
    exact (congrFun (rowChain_succ (bd := Fin.cons r bd) (Fin.cases T₀ T) (x ᵥ* L) v n le_rfl)
      _).symm

private lemma OpenMPS.prefixVec_eq_rowChain (mps : OpenMPS n D d) (v : Fin n → Fin d) :
    ∀ (k : ℕ) (hk : k ≤ n), mps.prefixVec v k hk =
      rowChain (bd := fun _ => D) mps.tensors mps.leftVec v k hk
  | 0, _ => rfl
  | k + 1, hk => by rw [OpenMPS.prefixVec, prefixVec_eq_rowChain mps v k]; rfl

private lemma RightCanonicalMPS.prefixVec_eq_rowChain (rc : RightCanonicalMPS n D d)
    (v : Fin n → Fin d) : ∀ (k : ℕ) (hk : k ≤ n), rc.prefixVec v k hk =
      rowChain rc.tensors rc.leftVec v k hk
  | 0, _ => rfl
  | k + 1, hk => by rw [RightCanonicalMPS.prefixVec, prefixVec_eq_rowChain rc v k]; rfl

/-- **Exact Right-Canonicalization of Unit-Normalized Open MPS**:
every `OpenMPS n D` with unit Euclidean norm (`∑ v, ‖mps.eval v‖^2 = 1`) admits an exact
variable-bond `RightCanonicalMPS n D` reproducing all `2^n` amplitudes identically. -/
theorem exists_rightCanonical_of_openMPS {n D d : ℕ} (mps : OpenMPS n D d)
    (hnorm : (∑ v : Fin n → Fin d, ‖mps.eval v‖ ^ 2) = 1) :
    ∃ rc : RightCanonicalMPS n D d, ∀ v : Fin n → Fin d, rc.eval v = mps.eval v := by
  have hD : 1 ≤ D := by
    rcases Nat.eq_zero_or_pos D with rfl | h
    · simp [OpenMPS.eval] at hnorm
    · exact h
  obtain ⟨bd, T, C, hlast, hbd, hT, heval⟩ :=
    exists_rightIsometric_chain hD mps.rightVec mps.tensors
  set y := mps.leftVec ᵥ* C
  have hev : ∀ v, mps.eval v = rowChain T y v n le_rfl ⟨0, hlast.symm ▸ Nat.one_pos⟩ := fun v => by
    rw [OpenMPS.eval, OpenMPS.prefixVec_eq_rowChain, heval]
  have hy : vecNormSq y = 1 := by
    rw [← sum_vecNormSq_rowChain T hT y, ← hnorm]
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [hev, vecNormSq]
    exact Fintype.sum_eq_single _ fun j hj => absurd (Fin.ext (by
      have := j.isLt; have : bd ⟨n, Nat.lt_succ_self n⟩ = 1 := hlast; simp; omega)) hj
  cases n with
  | zero => exact ⟨⟨bd, hbd, hlast, hlast, y, hy, T, hT⟩, fun v => (hev v).symm⟩
  | succ n =>
    -- Absorb the unit vector `y` into the first site.
    let T₀ : Fin d → Matrix (Fin 1) (Fin (bd (Fin.succ 0))) ℂ := fun s => .of fun _ => y ᵥ* T 0 s
    have hT₀ : ∑ s, T₀ s * (T₀ s)ᴴ = 1 := by
      ext i j
      obtain rfl : i = j := Subsingleton.elim i j
      have h : ∀ s, (T₀ s * (T₀ s)ᴴ) i i = (vecNormSq (y ᵥ* T 0 s) : ℂ) := fun s => by
        rw [Matrix.mul_apply, vecNormSq, Complex.ofReal_sum]
        refine Finset.sum_congr rfl fun β _ => ?_
        rw [Complex.ofReal_pow, ← Complex.mul_conj']
        rfl
      rw [Matrix.one_apply_eq, Matrix.sum_apply, Finset.sum_congr rfl fun s _ => h s,
        ← Complex.ofReal_sum]
      exact congrArg _ ((sum_vecNormSq_vecMul (T 0) (hT 0) y).trans hy)
    let rc : RightCanonicalMPS (n + 1) D d :=
      { bondDim := Fin.cons 1 fun k => bd k.succ
        bondDim_le := Fin.cases hD fun k => hbd k.succ
        bondDim_zero := rfl
        bondDim_last := hlast
        leftVec := fun _ => 1
        leftVec_norm_sq := by simp [vecNormSq]
        tensors := Fin.cases T₀ fun k => T k.succ
        right_iso := Fin.cases hT₀ fun k => hT k.succ }
    refine ⟨rc, fun v => ?_⟩
    rw [RightCanonicalMPS.eval, RightCanonicalMPS.prefixVec_eq_rowChain, hev]
    refine (congrFun (rowChain_succ rc.tensors rc.leftVec v n le_rfl) _).trans
      (Eq.trans ?_ (congrFun (rowChain_succ T y v n le_rfl) _).symm)
    have h : rc.leftVec ᵥ* rc.tensors 0 (v 0) = y ᵥ* T 0 (v 0) := by
      ext β
      exact (Fin.sum_univ_one fun α : Fin 1 => 1 * T₀ (v 0) α β).trans (one_mul _)
    exact congrArg (fun z => rowChain (bd := fun j => bd j.succ) (fun j => T j.succ) z
      (fun j => v j.succ) n le_rfl _) h

end Canonicalization

end Autoregressive
end RigorousNN
