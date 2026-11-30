/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import TNLean.MPS.AreaLaw.Approximation.MPSApproximation
import RigorousNN.DBM.TensorNetworks
import RigorousNN.Autoregressive.CanonicalMPS
import RigorousNN.Autoregressive.MPSReLU
import RigorousNN.NTC.TensorContraction

/-!
# End-to-End Neural Quantum State Approximations for 1D Gapped Ground States

Connects TNLean's unconditional 1D area law and polynomial-bond MPS approximation
(`TNLean.MPS.AreaLaw.exists_isOpenMPS_norm_sub_le_of_error_rpow`) directly to five neural
quantum state families in RigorousNN — end-to-end in Lean with zero external hypotheses and
explicit polynomial resource bounds:

1. **TNLean `IsOpenMPS` $\to$ `RigorousNN.Autoregressive.OpenMPS`** (`obcChainTensor_to_openMPS`,
   `isOpenMPS_to_openMPS`): exact zero-padded conversion preserving amplitudes identically.
2. **Exact `OpenMPS` $\to$ Two-Hidden-Layer DBM** (`openMPS_to_dbm`): compiles any open-boundary
   MPS of bond dimension `D ≥ 1` on `n ≥ 1` qubits into a `DeepBM` via `factorGraph_to_dbm` with
   `m₁ ≤ 32 * n * D^2` hidden units and the tight path-graph count
   `m₂ ≤ (n - 1) * Nat.clog 2 D + n` deep units (contracting boundary vectors into sites `0` and
   `n - 1`).
3. **Quantitative nonvanishing shift & explicit-polynomial softplus MPS compilers**
   (`openMPS_exists_nonvanishing_shift_unit`, `unitOpenMPS_softplus_nqs_parallel`,
   `unitOpenMPS_softplus_nqs_sequential`): combines `exists_rightCanonical_of_openMPS`
   (entrywise modulus `≤ 1`), quantitative pigeonhole (`fMin ≥ δ / (8 * 4^N)`), and the explicit
   split-circuit bound `B ≤ (16 * (D + 1))^(N + 1)` to compile any unit-normalized `OpenMPS N D`
   into a pure softplus NQS with explicit polynomial depth and neuron counts.
4. **End-to-end 1D gapped local Hamiltonian ground-state theorems** (all with normalized `ℓ²`
   error `≤ ε` and quantum state fidelity `≥ 1 - ε²`):
   * `gapped_1d_chain_polynomial_openMPS`: polynomial-bond `OpenMPS` approximation.
   * `gapped_1d_chain_polynomial_relu`: polynomial-width, depth-`L` native ReLU FNN (`Layer L 1`).
   * `gapped_1d_chain_polynomial_tensorialRNN`: polynomial-hidden-dimension `LinearTensorialRNN`.
   * `gapped_1d_chain_polynomial_arTensorialRNN`: exact normalized autoregressive state
     (`RightCanonicalMPS.toARState : ARState L`) with hidden dimension `≤ D = poly(L / ε)`.
   * `gapped_1d_chain_polynomial_dbm`: polynomial-size two-hidden-layer `DeepBM` with tight
     `m₂ ≤ (L - 1) * Nat.clog 2 D + L`.
   * `gapped_1d_chain_softplus_nqs_parallel` & `gapped_1d_chain_softplus_nqs_sequential`:
     pure softplus NQS (`Layer (4 * (L * 2)) 2`) via Sharir–Shashua–Carleo (2022) with **explicit
     polynomial** depth `O(L² log²(L / ε))` and neuron count `poly(L, 1 / ε)`.
-/

open scoped BigOperators Matrix Matrix.Norms.L2Operator

namespace RigorousNN
namespace NTC

open RigorousNN.NN RigorousNN.DBM RigorousNN.Autoregressive
open ManyBody (ChainInteraction IsGapped groundSpace)
open TNLean.MPS.AreaLaw

/-! ### Part 1: Exact Conversion from TNLean `IsOpenMPS` to `OpenMPS` -/

/-- Exact evaluation of `OpenMPS.prefixVec` as a sum over virtual bond paths. -/
private lemma openMPS_prefixVec_eq_sum {n D : ℕ} (mps : OpenMPS n D)
    (v : Fin n → Fin 2) :
    ∀ (k : ℕ) (hk : k ≤ n) (b : Fin D),
      mps.prefixVec v k hk b =
        ∑ α : Fin (k + 1) → Fin D,
          if α (Fin.last k) = b then
            mps.leftVec (α 0) *
              ∏ j : Fin k,
                mps.tensors ⟨j.val, lt_of_lt_of_le j.isLt hk⟩
                  (v ⟨j.val, lt_of_lt_of_le j.isLt hk⟩) (α j.castSucc) (α j.succ)
          else 0 := by
  intro k
  induction k with
  | zero =>
    intro hk b
    have h0 : (0 : Fin 1) = Fin.last 0 := rfl
    rw [OpenMPS.prefixVec]
    let e : (Fin 1 → Fin D) ≃ Fin D :=
      { toFun := fun α => α 0
        invFun := fun a _ => a
        left_inv := fun α => by funext i; fin_cases i; rfl
        right_inv := fun _ => rfl }
    rw [Fintype.sum_equiv e _ (fun a : Fin D => if a = b then mps.leftVec a else 0)
      (fun α => by
        dsimp only [e, Equiv.coe_fn_mk]
        rw [← h0, Fin.prod_univ_zero, mul_one])]
    simp
  | succ k ih =>
    intro hk b
    have hkle : k ≤ n := Nat.le_of_succ_le hk
    rw [OpenMPS.prefixVec, Matrix.vecMul, dotProduct]
    simp_rw [ih hkle]
    have hmove :
        (∑ a : Fin D,
          (∑ α : Fin (k + 1) → Fin D,
            if α (Fin.last k) = a then
              mps.leftVec (α 0) *
                ∏ j : Fin k,
                  mps.tensors ⟨j.val, lt_of_lt_of_le j.isLt hkle⟩
                    (v ⟨j.val, lt_of_lt_of_le j.isLt hkle⟩) (α j.castSucc) (α j.succ)
            else 0) * mps.tensors ⟨k, hk⟩ (v ⟨k, hk⟩) a b) =
        ∑ α : Fin (k + 1) → Fin D,
          mps.leftVec (α 0) *
            (∏ j : Fin k,
              mps.tensors ⟨j.val, lt_of_lt_of_le j.isLt hkle⟩
                (v ⟨j.val, lt_of_lt_of_le j.isLt hkle⟩) (α j.castSucc) (α j.succ)) *
            mps.tensors ⟨k, hk⟩ (v ⟨k, hk⟩) (α (Fin.last k)) b := by
      simp_rw [Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun α _ => ?_
      simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
    rw [hmove]
    let eSnoc : ((Fin (k + 1) → Fin D) × Fin D) ≃ (Fin (k + 2) → Fin D) :=
      { toFun := fun p => Fin.snoc p.1 p.2
        invFun := fun β => (Fin.init β, β (Fin.last (k + 1)))
        left_inv := fun ⟨α, c⟩ => Prod.ext (by simp) (by simp)
        right_inv := fun β => Fin.snoc_init_self β }
    rw [← Fintype.sum_equiv eSnoc
      (fun p : (Fin (k + 1) → Fin D) × Fin D =>
        if p.2 = b then
          mps.leftVec (p.1 0) *
            (∏ j : Fin k,
              mps.tensors ⟨j.val, lt_of_lt_of_le j.isLt hkle⟩
                (v ⟨j.val, lt_of_lt_of_le j.isLt hkle⟩) (p.1 j.castSucc) (p.1 j.succ)) *
            mps.tensors ⟨k, hk⟩ (v ⟨k, hk⟩) (p.1 (Fin.last k)) p.2
        else 0)]
    · rw [Fintype.sum_prod_type]
      refine Finset.sum_congr rfl fun α _ => ?_
      simp
    · intro ⟨α, c⟩
      let β : Fin (k + 2) → Fin D := Fin.snoc α c
      change (if c = b then
          mps.leftVec (α 0) *
            (∏ j : Fin k,
              mps.tensors ⟨j.val, lt_of_lt_of_le j.isLt hkle⟩
                (v ⟨j.val, lt_of_lt_of_le j.isLt hkle⟩) (α j.castSucc) (α j.succ)) *
            mps.tensors ⟨k, hk⟩ (v ⟨k, hk⟩) (α (Fin.last k)) c
        else 0) =
        if β (Fin.last (k + 1)) = b then
          mps.leftVec (β 0) *
            ∏ j : Fin (k + 1),
              mps.tensors ⟨j.val, lt_of_lt_of_le j.isLt hk⟩
                (v ⟨j.val, lt_of_lt_of_le j.isLt hk⟩) (β j.castSucc) (β j.succ)
        else 0
      have hβ_last : β (Fin.last (k + 1)) = c := by simp [β]
      have hβ_c : ∀ p : Fin (k + 1), β p.castSucc = α p := fun p => by simp [β]
      rw [hβ_last]
      by_cases hc : c = b
      · simp only [hc, ↓reduceIte]
        have h0 : β (0 : Fin (k + 2)) = α 0 := by
          have : (0 : Fin (k + 2)) = (0 : Fin (k + 1)).castSucc := rfl
          rw [this, hβ_c]
        rw [h0, Fin.prod_univ_castSucc, mul_assoc]
        congr 2
        · refine Finset.prod_congr rfl fun j _ => ?_
          have h1 : (j.castSucc.castSucc : Fin (k + 2)) = j.castSucc.castSucc := rfl
          have h2 : (j.castSucc.succ : Fin (k + 2)) = j.succ.castSucc := by ext; rfl
          rw [h1, h2, hβ_c, hβ_c]
          rfl
        · have h1 : ((Fin.last k).castSucc : Fin (k + 2)) = (Fin.last k).castSucc := rfl
          have h2 : ((Fin.last k).succ : Fin (k + 2)) = Fin.last (k + 1) := by ext; simp
          rw [h1, h2, hβ_c, hβ_last, hc]
          rfl
      · simp [hc]

/-- Exact virtual-path sum formula for `OpenMPS.eval`. -/
theorem openMPS_eval_eq_sum {n D : ℕ} (mps : OpenMPS n D) (v : Fin n → Fin 2) :
    mps.eval v =
      ∑ α : Fin (n + 1) → Fin D,
        mps.leftVec (α 0) *
          (∏ j : Fin n, mps.tensors j (v j) (α j.castSucc) (α j.succ)) *
          mps.rightVec (α (Fin.last n)) := by
  rw [OpenMPS.eval, dotProduct]
  simp_rw [openMPS_prefixVec_eq_sum mps v n le_rfl, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun α _ => ?_
  simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]

/-- Convert a TNLean `OBCChainTensor 2 D n` (with scalar factor `c` and `1 ≤ D`) into a
`RigorousNN.Autoregressive.OpenMPS n D` via zero-padding. -/
def obcChainTensor_to_openMPS {n D : ℕ} (hD : 1 ≤ D)
    (A : OBCChainTensor 2 D n) (c : ℂ) : OpenMPS n D where
  leftVec := Pi.single ⟨0, hD⟩ c
  tensors := A.zeroPad
  rightVec := Pi.single ⟨0, hD⟩ 1

private lemma zeroPad_apply_eq {D m₁ m₂ : ℕ} (M : Matrix (Fin m₁) (Fin m₂) ℂ)
    (i j : Fin D) :
    Matrix.zeroPad D M i j =
      if hi : i.val < m₁ then if hj : j.val < m₂ then M ⟨i.val, hi⟩ ⟨j.val, hj⟩ else 0 else 0 := by
  simp [Matrix.zeroPad]

/-- The zero-padded `OpenMPS` agrees with `c * A.coeff` on every bit string. -/
theorem obcChainTensor_to_openMPS_eval {n D : ℕ} (hD : 1 ≤ D)
    (A : OBCChainTensor 2 D n) (c : ℂ) (v : Fin n → Fin 2) :
    (obcChainTensor_to_openMPS hD A c).eval v = c * A.coeff v := by
  classical
  rw [openMPS_eval_eq_sum, OBCChainTensor.coeff, Finset.mul_sum]
  have hterm : ∀ α : Fin (n + 1) → Fin D,
      (obcChainTensor_to_openMPS hD A c).leftVec (α 0) *
        (∏ j : Fin n,
          (obcChainTensor_to_openMPS hD A c).tensors j (v j) (α j.castSucc) (α j.succ)) *
        (obcChainTensor_to_openMPS hD A c).rightVec (α (Fin.last n)) =
      if h : ∀ k : Fin (n + 1), (α k).val < A.bondDim k then
        c * ∏ j : Fin n,
          A.tensor j (v j) ⟨(α j.castSucc).val, h j.castSucc⟩ ⟨(α j.succ).val, h j.succ⟩
      else 0 := by
    intro α
    by_cases h : ∀ k : Fin (n + 1), (α k).val < A.bondDim k
    · rw [dite_eq_left h]
      dsimp only [obcChainTensor_to_openMPS]
      have h0 : α 0 = ⟨0, hD⟩ := by
        apply Fin.ext
        have := h 0; rw [A.left_dim] at this; dsimp; omega
      have hlast : α (Fin.last n) = ⟨0, hD⟩ := by
        apply Fin.ext
        have := h (Fin.last n); rw [A.right_dim] at this; dsimp; omega
      rw [h0, hlast, Pi.single_eq_same, Pi.single_eq_same, mul_one]
      congr 1
      refine Finset.prod_congr rfl fun j _ => ?_
      change Matrix.zeroPad D (A.tensor j (v j)) (α j.castSucc) (α j.succ) = _
      rw [zeroPad_apply_eq, dite_eq_left (h j.castSucc), dite_eq_left (h j.succ)]
    · rw [dite_eq_right h]
      push Not at h
      obtain ⟨k, hk⟩ := h
      by_cases hk0 : k = 0
      · subst hk0
        have hne : α 0 ≠ ⟨0, hD⟩ := by
          intro heq
          have : (α 0).val = 0 := congrArg Fin.val heq
          rw [A.left_dim] at hk
          omega
        simp [obcChainTensor_to_openMPS, Pi.single_eq_of_ne hne]
      · have hpos : 0 < k.val := Nat.pos_of_ne_zero (fun hv => hk0 (Fin.ext hv))
        let j : Fin n := ⟨k.val - 1, by omega⟩
        have hj : j.succ = k := by ext; simp [j]; omega
        have hnot : ¬ (α j.succ).val < A.bondDim j.succ := by rw [hj]; omega
        have hzero :
            (obcChainTensor_to_openMPS hD A c).tensors j (v j) (α j.castSucc) (α j.succ) = 0 := by
          change Matrix.zeroPad D (A.tensor j (v j)) (α j.castSucc) (α j.succ) = 0
          rw [zeroPad_apply_eq]
          by_cases h1 : (α j.castSucc).val < A.bondDim j.castSucc
          · rw [dite_eq_left h1, dite_eq_right hnot]
          · rw [dite_eq_right h1]
        have hprod :
            (∏ i : Fin n,
              (obcChainTensor_to_openMPS hD A c).tensors i (v i) (α i.castSucc) (α i.succ)) = 0 :=
          Finset.prod_eq_zero (Finset.mem_univ j) hzero
        rw [hprod, mul_zero, zero_mul]
  rw [Finset.sum_congr rfl (fun α _ => hterm α)]
  let lift : ((k : Fin (n + 1)) → Fin (A.bondDim k)) → (Fin (n + 1) → Fin D) :=
    fun β k => ⟨(β k).val, lt_of_lt_of_le (β k).isLt (A.bondDim_le k)⟩
  rw [← Finset.sum_subset (Finset.filter_subset
      (fun α : Fin (n + 1) → Fin D => ∀ k : Fin (n + 1), (α k).val < A.bondDim k) Finset.univ)
      (fun α _ hα => by
        have hnot : ¬ ∀ k : Fin (n + 1), (α k).val < A.bondDim k := by
          simpa [Finset.mem_filter] using hα
        exact dite_eq_right hnot)]
  refine (Finset.sum_bij'
    (fun β _ => lift β)
    (fun α hα => fun k => ⟨(α k).val, (Finset.mem_filter.mp hα).2 k⟩)
    (s := Finset.univ)
    (t := Finset.univ.filter (fun α : Fin (n + 1) → Fin D =>
      ∀ k : Fin (n + 1), (α k).val < A.bondDim k))
    ?_ ?_ ?_ ?_ ?_).symm
  · intro β _
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, fun k => (β k).isLt⟩
  · intro _ _; exact Finset.mem_univ _
  · intro β _; funext k; ext; simp [lift]
  · intro α hα; funext k; ext; rfl
  · intro β _
    have hlt : ∀ k : Fin (n + 1), (lift β k).val < A.bondDim k := fun k => (β k).isLt
    rw [dite_eq_left hlt]

/-- Any state satisfying TNLean's `IsOpenMPS n 2 D ψ` is represented identically by a
`RigorousNN.Autoregressive.OpenMPS n (max 1 D)`. -/
theorem isOpenMPS_to_openMPS {n D : ℕ} {ψ : (Fin n → Fin 2) → ℂ}
    (h : IsOpenMPS n 2 D ψ) :
    ∃ mps : OpenMPS n (max 1 D), ∀ v : Fin n → Fin 2, mps.eval v = ψ v := by
  obtain ⟨A, c, _, hψ⟩ := h
  refine ⟨obcChainTensor_to_openMPS (le_max_left 1 D) A c, fun v => ?_⟩
  rw [obcChainTensor_to_openMPS_eval, hψ v]

/-! ### Part 2: Exact Open-Boundary MPS to Two-Hidden-Layer DBM -/

private lemma pow_clog_two_le_two_mul {D : ℕ} (hD : 1 ≤ D) :
    2 ^ Nat.clog 2 D ≤ 2 * D := by
  rcases h : Nat.clog 2 D with _ | k
  · simp; omega
  · have hlt : 2 ^ k < D := by
      by_contra hge
      push Not at hge
      have hle : Nat.clog 2 D ≤ k :=
        (Nat.clog_le_iff_le_pow (by norm_num : 1 < 2)).mpr hge
      omega
    rw [pow_succ]; omega

/-- Contracting `leftVec` into site `0` and `rightVec` into site `m + 1` leaves only the `m + 1`
internal virtual bonds of an open-boundary MPS on `m + 2` qubits. -/
private lemma openMPS_eval_eq_sum_internal {m D : ℕ} (mps : OpenMPS (m + 2) D)
    (v : Fin (m + 2) → Fin 2) :
    mps.eval v =
      ∑ β : Fin (m + 1) → Fin D,
        (∑ a : Fin D, mps.leftVec a * mps.tensors 0 (v 0) a (β 0)) *
        (∏ j : Fin m, mps.tensors j.succ.castSucc (v j.succ.castSucc) (β j.castSucc) (β j.succ)) *
        (∑ b : Fin D,
          mps.tensors (Fin.last (m + 1)) (v (Fin.last (m + 1))) (β (Fin.last m)) b *
            mps.rightVec b) := by
  rw [openMPS_eval_eq_sum]
  let e : (Fin (m + 1) → Fin D) × (Fin D × Fin D) ≃ (Fin (m + 3) → Fin D) :=
    { toFun := fun p => Fin.cons p.2.1 (Fin.snoc p.1 p.2.2)
      invFun := fun α =>
        (fun i : Fin (m + 1) => α i.succ.castSucc, (α 0, α (Fin.last (m + 2))))
      left_inv := fun ⟨β, a, b⟩ => by
        refine Prod.ext ?_ (Prod.ext (by simp) (by simp))
        funext i; simp
      right_inv := fun α => by
        funext i
        refine Fin.cases ?_ (fun j => ?_) i
        · simp
        · refine Fin.lastCases ?_ (fun k => ?_) j
          · simp
          · simp }
  rw [← Fintype.sum_equiv e _ _ (fun _ => rfl), Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun β _ => ?_
  rw [Fintype.sum_prod_type]
  have hterm : ∀ (a b : Fin D),
      mps.leftVec (e (β, a, b) 0) *
        (∏ j : Fin (m + 2),
          mps.tensors j (v j) (e (β, a, b) j.castSucc) (e (β, a, b) j.succ)) *
        mps.rightVec (e (β, a, b) (Fin.last (m + 2))) =
      (mps.leftVec a * mps.tensors 0 (v 0) a (β 0)) *
        (∏ j : Fin m,
          mps.tensors j.succ.castSucc (v j.succ.castSucc) (β j.castSucc) (β j.succ)) *
        (mps.tensors (Fin.last (m + 1)) (v (Fin.last (m + 1))) (β (Fin.last m)) b *
          mps.rightVec b) := by
    intro a b
    have h0 : e (β, a, b) 0 = a := by simp [e]
    have h1 : e (β, a, b) (0 : Fin (m + 2)).succ = β 0 := by
      simp only [e, Equiv.coe_fn_mk, Fin.cons_succ]
      have : (0 : Fin (m + 2)) = (0 : Fin (m + 1)).castSucc := rfl
      rw [this, Fin.snoc_castSucc]
    have hlast : e (β, a, b) (Fin.last (m + 2)) = b := by simp [e]
    have hprev : e (β, a, b) (Fin.last (m + 1)).castSucc = β (Fin.last m) := by
      have hsc : (Fin.last (m + 1)).castSucc = (Fin.last m).castSucc.succ := by ext; simp
      rw [hsc]
      simp [e]
    have hprod :
        (∏ j : Fin (m + 2),
          mps.tensors j (v j) (e (β, a, b) j.castSucc) (e (β, a, b) j.succ)) =
        mps.tensors 0 (v 0) a (β 0) *
          (∏ j : Fin m,
            mps.tensors j.succ.castSucc (v j.succ.castSucc) (β j.castSucc) (β j.succ)) *
          mps.tensors (Fin.last (m + 1)) (v (Fin.last (m + 1))) (β (Fin.last m)) b := by
      rw [Fin.prod_univ_succ, Fin.prod_univ_castSucc]
      have h0c : (0 : Fin (m + 2)).castSucc = 0 := rfl
      have hlast_eq : (Fin.last m).succ = Fin.last (m + 1) := by ext; simp
      have hmid :
          (∏ j : Fin m,
            mps.tensors j.castSucc.succ (v j.castSucc.succ)
              (e (β, a, b) j.castSucc.succ.castSucc) (e (β, a, b) j.castSucc.succ.succ)) =
          ∏ j : Fin m,
            mps.tensors j.succ.castSucc (v j.succ.castSucc) (β j.castSucc) (β j.succ) := by
        refine Finset.prod_congr rfl fun j _ => ?_
        have hji : j.castSucc.succ = j.succ.castSucc := by ext; rfl
        have hlc : j.castSucc.succ.castSucc = j.castSucc.castSucc.succ := by ext; rfl
        have hrc : j.castSucc.succ.succ = j.succ.castSucc.succ := by ext; rfl
        rw [hlc, hrc, hji]
        simp only [e, Equiv.coe_fn_mk, Fin.cons_succ, Fin.snoc_castSucc]
      rw [h0c, h0, h1, hmid, hlast_eq, hprev]
      have hll : (Fin.last (m + 1)).succ = Fin.last (m + 2) := by ext; simp
      rw [hll, hlast]
      ring
    rw [h0, hlast, hprod]
    ring
  simp_rw [hterm]
  simp_rw [← Finset.mul_sum, ← Finset.sum_mul]

/-- **Exact Open-Boundary MPS to Two-Hidden-Layer DBM**: every open-boundary MPS on `n ≥ 1`
qubits of bond dimension `D ≥ 1` is realized identically by a `DeepBM` with at most
`32 * n * D ^ 2` hidden units and the exact path-graph count `(n - 1) * Nat.clog 2 D + n`
deep units. -/
theorem openMPS_to_dbm {n D : ℕ} (hn : 1 ≤ n) (hD : 1 ≤ D) (mps : OpenMPS n D) :
    ∃ (m₁ m₂ : ℕ) (dbm : DeepBM n m₁ m₂),
      m₁ ≤ 32 * n * D ^ 2 ∧
      m₂ ≤ (n - 1) * Nat.clog 2 D + n ∧
      ∀ v : Fin n → Fin 2, dbm.eval v = mps.eval v := by
  by_cases hn1 : n = 1
  · subst hn1
    let c : Fin 1 → ℕ := fun _ => 1
    let port : (i : Fin 1) → Fin (c i) → Fin 1 ⊕ Fin 0 := fun i _ => Sum.inl i
    let T : (i : Fin 1) → (Fin (c i) → Fin 2) → ℂ := fun _ x => mps.eval (fun _ => x 0)
    rcases factorGraph_to_dbm c port T with ⟨dbm, hdbm⟩
    have hm₁ : (∑ u : Fin 1, 4 * 2 ^ (c u)) ≤ 32 * 1 * D ^ 2 := by
      simp only [c, Fin.sum_univ_one]
      have hD2 : 1 ≤ D ^ 2 := Nat.one_le_pow 2 D hD
      omega
    refine ⟨∑ u : Fin 1, 4 * 2 ^ (c u), 0 + 1, dbm, hm₁, by omega, fun v => ?_⟩
    rw [hdbm v]
    have hcard : (Finset.univ : Finset (Fin 0 → Fin 2)) = {Fin.elim0} := by
      ext f; simp only [Finset.mem_univ, Finset.mem_singleton, true_iff]
      funext i; exact Fin.elim0 i
    rw [hcard, Finset.sum_singleton, Fin.prod_univ_one]
    change mps.eval (fun _ => v 0) = mps.eval v
    congr 1; funext i; fin_cases i; rfl
  · obtain ⟨m, rfl⟩ : ∃ m, n = m + 2 := ⟨n - 2, by omega⟩
    let k : ℕ := Nat.clog 2 D
    have hDk : D ≤ 2 ^ k := Nat.le_pow_clog (by norm_num : 1 < 2) D
    let eBits : (Fin k → Fin 2) ≃ Fin (2 ^ k) := finFunctionFinEquiv
    let eLat : Fin (m + 1) × Fin k ≃ Fin ((m + 1) * k) := finProdFinEquiv
    let c : Fin (m + 2) → ℕ := fun _ => (k + k) + 1
    let port : (i : Fin (m + 2)) → Fin ((k + k) + 1) → Fin (m + 2) ⊕ Fin ((m + 1) * k) :=
      Fin.cases
        (Fin.cons (Sum.inl 0)
          (Fin.addCases (motive := fun _ => Fin (m + 2) ⊕ Fin ((m + 1) * k))
            (fun r => Sum.inr (eLat (0, r))) (fun r => Sum.inr (eLat (0, r)))))
        (Fin.lastCases
          (Fin.cons (Sum.inl (Fin.last (m + 1)))
            (Fin.addCases (motive := fun _ => Fin (m + 2) ⊕ Fin ((m + 1) * k))
              (fun r => Sum.inr (eLat (Fin.last m, r)))
              (fun r => Sum.inr (eLat (Fin.last m, r)))))
          (fun j => Fin.cons (Sum.inl j.succ.castSucc)
            (Fin.addCases (motive := fun _ => Fin (m + 2) ⊕ Fin ((m + 1) * k))
              (fun r => Sum.inr (eLat (j.castSucc, r)))
              (fun r => Sum.inr (eLat (j.succ, r))))))
    let leftF : Fin 2 → Fin D → ℂ := fun s b =>
      ∑ a : Fin D, mps.leftVec a * mps.tensors 0 s a b
    let rightF : Fin 2 → Fin D → ℂ := fun s a =>
      ∑ b : Fin D, mps.tensors (Fin.last (m + 1)) s a b * mps.rightVec b
    let T : (i : Fin (m + 2)) → (Fin ((k + k) + 1) → Fin 2) → ℂ :=
      Fin.cases
        (fun x =>
          let b := (eBits (fun r => x (Fin.castAdd k r).succ)).val
          if hb : b < D then leftF (x 0) ⟨b, hb⟩ else 0)
        (Fin.lastCases
          (fun x =>
            let a := (eBits (fun r => x (Fin.castAdd k r).succ)).val
            if ha : a < D then rightF (x 0) ⟨a, ha⟩ else 0)
          (fun j x =>
            let a := (eBits (fun r => x (Fin.castAdd k r).succ)).val
            let b := (eBits (fun r => x (Fin.natAdd k r).succ)).val
            if ha : a < D then
              if hb : b < D then mps.tensors j.succ.castSucc (x 0) ⟨a, ha⟩ ⟨b, hb⟩ else 0
            else 0))
    rcases factorGraph_to_dbm c port T with ⟨dbm, hdbm⟩
    have hm₁ : (∑ u : Fin (m + 2), 4 * 2 ^ (c u)) ≤ 32 * (m + 2) * D ^ 2 := by
      have hH : (∑ u : Fin (m + 2), 4 * 2 ^ (c u)) = 8 * (m + 2) * (2 ^ k) ^ 2 := by
        simp only [c, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
        rw [pow_succ, pow_add]; ring
      rw [hH]
      have h2k : 2 ^ k ≤ 2 * D := pow_clog_two_le_two_mul hD
      have hsq : (2 ^ k) ^ 2 ≤ 4 * D ^ 2 := by
        calc (2 ^ k) ^ 2 ≤ (2 * D) ^ 2 := Nat.pow_le_pow_left h2k 2
          _ = 4 * D ^ 2 := by ring
      calc 8 * (m + 2) * (2 ^ k) ^ 2
          ≤ 8 * (m + 2) * (4 * D ^ 2) := Nat.mul_le_mul_left _ hsq
        _ = 32 * (m + 2) * D ^ 2 := by ring
    refine ⟨∑ u : Fin (m + 2), 4 * 2 ^ (c u), (m + 1) * k + (m + 2), dbm, hm₁,
      by simp [k], fun v => ?_⟩
    rw [hdbm v, openMPS_eval_eq_sum_internal]
    let eAll : (Fin (m + 1) → Fin (2 ^ k)) ≃ (Fin ((m + 1) * k) → Fin 2) :=
      (Equiv.piCongrRight fun _ => eBits.symm).trans
        (((Equiv.curry (Fin (m + 1)) (Fin k) (Fin 2)).symm).trans
          (Equiv.arrowCongr eLat (Equiv.refl (Fin 2))))
    rw [← Fintype.sum_equiv eAll _ _ (fun _ => rfl)]
    have hprod_eq : ∀ α : Fin (m + 1) → Fin (2 ^ k),
        (∏ i : Fin (m + 2), T i (fun p => Sum.elim v (eAll α) (port i p))) =
        if h : ∀ j : Fin (m + 1), (α j).val < D then
          leftF (v 0) ⟨(α 0).val, h 0⟩ *
            (∏ j : Fin m, mps.tensors j.succ.castSucc (v j.succ.castSucc)
              ⟨(α j.castSucc).val, h j.castSucc⟩ ⟨(α j.succ).val, h j.succ⟩) *
            rightF (v (Fin.last (m + 1))) ⟨(α (Fin.last m)).val, h (Fin.last m)⟩
        else 0 := by
      intro α
      rw [Fin.prod_univ_succ, Fin.prod_univ_castSucc]
      have hT0 : T 0 (fun p => Sum.elim v (eAll α) (port 0 p)) =
          if h0 : (α 0).val < D then leftF (v 0) ⟨(α 0).val, h0⟩ else 0 := by
        have hv0 : Sum.elim v (eAll α) (port 0 0) = v 0 := by simp [port]
        have hb0 : (fun r : Fin k => Sum.elim v (eAll α) (port 0 (Fin.castAdd k r).succ)) =
            eBits.symm (α 0) := by
          funext r; simp [port, eAll]
        dsimp only [T, Fin.cases_zero]
        rw [hv0, hb0, Equiv.apply_symm_apply]
      have hTlast :
          T (Fin.last m).succ (fun p => Sum.elim v (eAll α) (port (Fin.last m).succ p)) =
          if hL : (α (Fin.last m)).val < D then
            rightF (v (Fin.last (m + 1))) ⟨(α (Fin.last m)).val, hL⟩
          else 0 := by
        have hvL : Sum.elim v (eAll α) (port (Fin.last m).succ 0) = v (Fin.last (m + 1)) := by
          simp only [port, Fin.cases_succ, Fin.lastCases_last, Fin.cons_zero, Sum.elim_inl]
        have haL : (fun r : Fin k =>
            Sum.elim v (eAll α) (port (Fin.last m).succ (Fin.castAdd k r).succ)) =
            eBits.symm (α (Fin.last m)) := by
          funext r
          simp only [port, Fin.cases_succ, Fin.lastCases_last, Fin.cons_succ,
            Fin.addCases_left, Sum.elim_inr, eAll]
          simp
        simp only [T, Fin.cases_succ, Fin.lastCases_last]
        rw [hvL, haL, Equiv.apply_symm_apply]
      have hTmid : ∀ j : Fin m,
          T j.castSucc.succ (fun p => Sum.elim v (eAll α) (port j.castSucc.succ p)) =
          if ha : (α j.castSucc).val < D then
            if hb : (α j.succ).val < D then
              mps.tensors j.succ.castSucc (v j.succ.castSucc)
                ⟨(α j.castSucc).val, ha⟩ ⟨(α j.succ).val, hb⟩
            else 0
          else 0 := fun j => by
        have hvj : Sum.elim v (eAll α) (port j.castSucc.succ 0) = v j.succ.castSucc := by
          simp only [port, Fin.cases_succ, Fin.lastCases_castSucc, Fin.cons_zero, Sum.elim_inl]
        have haj : (fun r : Fin k =>
            Sum.elim v (eAll α) (port j.castSucc.succ (Fin.castAdd k r).succ)) =
            eBits.symm (α j.castSucc) := by
          funext r
          simp only [port, Fin.cases_succ, Fin.lastCases_castSucc, Fin.cons_succ,
            Fin.addCases_left, Sum.elim_inr, eAll]
          simp
        have hbj : (fun r : Fin k =>
            Sum.elim v (eAll α) (port j.castSucc.succ (Fin.natAdd k r).succ)) =
            eBits.symm (α j.succ) := by
          funext r
          simp only [port, Fin.cases_succ, Fin.lastCases_castSucc, Fin.cons_succ,
            Fin.addCases_right, Sum.elim_inr, eAll]
          simp
        simp only [T, Fin.cases_succ, Fin.lastCases_castSucc]
        rw [hvj, haj, hbj, Equiv.apply_symm_apply, Equiv.apply_symm_apply]
      rw [hT0, hTlast]
      simp_rw [hTmid]
      by_cases h : ∀ j : Fin (m + 1), (α j).val < D
      · rw [dite_eq_left h, dite_eq_left (h 0), dite_eq_left (h (Fin.last m))]
        have hmid_eq :
            (∏ j : Fin m,
              if ha : (α j.castSucc).val < D then
                if hb : (α j.succ).val < D then
                  mps.tensors j.succ.castSucc (v j.succ.castSucc)
                    ⟨(α j.castSucc).val, ha⟩ ⟨(α j.succ).val, hb⟩
                else 0
              else 0) =
            ∏ j : Fin m, mps.tensors j.succ.castSucc (v j.succ.castSucc)
              ⟨(α j.castSucc).val, h j.castSucc⟩ ⟨(α j.succ).val, h j.succ⟩ :=
          Finset.prod_congr rfl fun j _ => by
            rw [dite_eq_left (h j.castSucc), dite_eq_left (h j.succ)]
        rw [hmid_eq]; ring
      · rw [dite_eq_right h]
        push Not at h
        obtain ⟨j, hj⟩ := h
        by_cases hj0 : j = 0
        · subst hj0
          have hnot0 : ¬ (α 0).val < D := by omega
          rw [dite_eq_right hnot0, zero_mul]
        · by_cases hjL : j = Fin.last m
          · subst hjL
            have hnotL : ¬ (α (Fin.last m)).val < D := by omega
            rw [dite_eq_right hnotL, mul_zero, mul_zero]
          · have hlt : j.val < m := by
              have hle := j.isLt
              have hne : j.val ≠ m := fun he => hjL (Fin.ext he)
              omega
            let i : Fin m := ⟨j.val, hlt⟩
            have hi : i.castSucc = j := Fin.ext rfl
            have hnotj : ¬ (α j).val < D := by omega
            have hzero :
                (∏ x : Fin m,
                  if ha : (α x.castSucc).val < D then
                    if hb : (α x.succ).val < D then
                      mps.tensors x.succ.castSucc (v x.succ.castSucc)
                        ⟨(α x.castSucc).val, ha⟩ ⟨(α x.succ).val, hb⟩
                    else 0
                  else 0) = 0 :=
              Finset.prod_eq_zero (Finset.mem_univ i) (by rw [hi, dite_eq_right hnotj])
            rw [hzero, zero_mul, mul_zero]
    rw [Finset.sum_congr rfl (fun α _ => hprod_eq α)]
    let lift : (Fin (m + 1) → Fin D) → (Fin (m + 1) → Fin (2 ^ k)) :=
      fun β j => ⟨(β j).val, lt_of_lt_of_le (β j).isLt hDk⟩
    rw [← Finset.sum_subset (Finset.filter_subset
        (fun α : Fin (m + 1) → Fin (2 ^ k) => ∀ j : Fin (m + 1), (α j).val < D) Finset.univ)
        (fun α _ hα => by
          have hnot : ¬ ∀ j : Fin (m + 1), (α j).val < D := by
            simpa [Finset.mem_filter] using hα
          exact dite_eq_right hnot)]
    refine (Finset.sum_bij'
      (fun β _ => lift β)
      (fun α hα => fun j => ⟨(α j).val, (Finset.mem_filter.mp hα).2 j⟩)
      (s := Finset.univ)
      (t := Finset.univ.filter (fun α : Fin (m + 1) → Fin (2 ^ k) =>
        ∀ j : Fin (m + 1), (α j).val < D))
      ?_ ?_ ?_ ?_ ?_).symm
    · intro β _; exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, fun j => (β j).isLt⟩
    · intro _ _; exact Finset.mem_univ _
    · intro β _; funext j; ext; simp [lift]
    · intro α hα; funext j; ext; rfl
    · intro β _
      have hlt : ∀ j : Fin (m + 1), (lift β j).val < D := fun j => (β j).isLt
      rw [dite_eq_left hlt]

/-! ### Part 3: Quantitative Nonvanishing Shift, Fidelity, and Universal Softplus MPS Compilers -/

/-- Direct sum of an `OpenMPS n D` with the bond-1 constant amplitude `c`, increasing bond
dimension by `1`. -/
def openMPSAddConst {n D : ℕ} (mps : OpenMPS n D) (c : ℂ) : OpenMPS n (D + 1) where
  leftVec := Fin.snoc mps.leftVec c
  tensors k s i j :=
    Fin.lastCases
      (Fin.lastCases 1 (fun _ => 0) j)
      (fun i' => Fin.lastCases 0 (fun j' => mps.tensors k s i' j') j)
      i
  rightVec := Fin.snoc mps.rightVec 1

private lemma openMPSAddConst_prefixVec {n D : ℕ} (mps : OpenMPS n D) (c : ℂ)
    (v : Fin n → Fin 2) :
    ∀ (k : ℕ) (hk : k ≤ n),
      (openMPSAddConst mps c).prefixVec v k hk = Fin.snoc (mps.prefixVec v k hk) c := by
  intro k
  induction k with
  | zero => intro _; rfl
  | succ k ih =>
    intro hk
    have hkle : k ≤ n := Nat.le_of_succ_le hk
    rw [OpenMPS.prefixVec, ih hkle]
    funext j
    rw [Matrix.vecMul, dotProduct, Fin.sum_univ_castSucc]
    refine Fin.lastCases ?_ (fun j' => ?_) j
    · simp [openMPSAddConst]
    · simp [openMPSAddConst, OpenMPS.prefixVec, Matrix.vecMul, dotProduct]

/-- `openMPSAddConst` adds `c` uniformly to every basis amplitude. -/
theorem openMPSAddConst_eval {n D : ℕ} (mps : OpenMPS n D) (c : ℂ) (v : Fin n → Fin 2) :
    (openMPSAddConst mps c).eval v = mps.eval v + c := by
  rw [OpenMPS.eval, openMPSAddConst_prefixVec, dotProduct, Fin.sum_univ_castSucc]
  simp only [openMPSAddConst, Fin.snoc_castSucc, Fin.snoc_last, mul_one]
  rfl

/-- `openMPSAddConst` preserves entrywise modulus `≤ 1` whenever `‖c‖ ≤ 1`. -/
lemma openMPSAddConst_entry_norm_le_one {n D : ℕ} (mps : OpenMPS n D) {c : ℂ}
    (hc : ‖c‖ ≤ 1)
    (hL : ∀ i : Fin D, ‖mps.leftVec i‖ ≤ 1)
    (hT : ∀ (k : Fin n) (s : Fin 2) (i j : Fin D), ‖mps.tensors k s i j‖ ≤ 1)
    (hR : ∀ j : Fin D, ‖mps.rightVec j‖ ≤ 1) :
    (∀ i : Fin (D + 1), ‖(openMPSAddConst mps c).leftVec i‖ ≤ 1) ∧
    (∀ (k : Fin n) (s : Fin 2) (i j : Fin (D + 1)),
      ‖(openMPSAddConst mps c).tensors k s i j‖ ≤ 1) ∧
    (∀ j : Fin (D + 1), ‖(openMPSAddConst mps c).rightVec j‖ ≤ 1) := by
  refine ⟨?_, ?_, ?_⟩
  · intro i
    refine Fin.lastCases ?_ (fun i' => ?_) i
    · simpa [openMPSAddConst] using hc
    · simpa [openMPSAddConst] using hL i'
  · intro k s i j
    refine Fin.lastCases ?_ (fun i' => ?_) i
    · refine Fin.lastCases ?_ (fun j' => ?_) j <;> simp [openMPSAddConst]
    · refine Fin.lastCases ?_ (fun j' => ?_) j
      · simp [openMPSAddConst]
      · simpa [openMPSAddConst] using hT k s i' j'
  · intro j
    refine Fin.lastCases ?_ (fun j' => ?_) j
    · simp [openMPSAddConst]
    · simpa [openMPSAddConst] using hR j'

/-- **Quantitative Pigeonhole Margin**: any finite set `S` of reals leaves a point `t ∈ (0, r)`
at distance at least `r / (2 * (S.card + 1))` from every element of `S`. -/
theorem exists_mem_Ioo_dist_ge_of_finset {r : ℝ} (hr : 0 < r) (S : Finset ℝ) :
    ∃ t ∈ Set.Ioo (0 : ℝ) r, ∀ s ∈ S, r / (2 * ((S.card : ℝ) + 1)) ≤ |t - s| := by
  classical
  let M : ℕ := S.card + 1
  have hMpos : (0 : ℝ) < (M : ℝ) := by exact_mod_cast Nat.succ_pos S.card
  let h : ℝ := r / (M : ℝ)
  have hh : 0 < h := div_pos hr hMpos
  let hit : Finset (Fin M) :=
    Finset.univ.filter fun j : Fin M => ∃ s ∈ S, (j.val : ℝ) * h ≤ s ∧ s < ((j.val : ℝ) + 1) * h
  have hcard : hit.card ≤ S.card := by
    let pick : Fin M → ℝ := fun j =>
      if hmem : ∃ s ∈ S, (j.val : ℝ) * h ≤ s ∧ s < ((j.val : ℝ) + 1) * h then
        Classical.choose hmem
      else 0
    have hmap : ∀ j ∈ hit, pick j ∈ S := by
      intro j hj
      have hex : ∃ s ∈ S, (j.val : ℝ) * h ≤ s ∧ s < ((j.val : ℝ) + 1) * h :=
        (Finset.mem_filter.mp hj).2
      simpa only [pick, dite_eq_left hex] using (Classical.choose_spec hex).1
    have hinj : Set.InjOn pick hit := by
      intro j₁ hj₁ j₂ hj₂ heq
      have hex₁ : ∃ s ∈ S, (j₁.val : ℝ) * h ≤ s ∧ s < ((j₁.val : ℝ) + 1) * h :=
        (Finset.mem_filter.mp hj₁).2
      have hex₂ : ∃ s ∈ S, (j₂.val : ℝ) * h ≤ s ∧ s < ((j₂.val : ℝ) + 1) * h :=
        (Finset.mem_filter.mp hj₂).2
      have hs₁ := (Classical.choose_spec hex₁).2
      have hs₂ := (Classical.choose_spec hex₂).2
      have hpeq : Classical.choose hex₁ = Classical.choose hex₂ := by
        simpa only [pick, dite_eq_left hex₁, dite_eq_left hex₂] using heq
      rw [hpeq] at hs₁
      by_contra hne
      rcases lt_or_gt_of_ne (Fin.val_ne_of_ne hne) with hlt | hgt
      · have hle : ((j₁.val : ℝ) + 1) ≤ (j₂.val : ℝ) := by exact_mod_cast hlt
        have hmul : ((j₁.val : ℝ) + 1) * h ≤ (j₂.val : ℝ) * h :=
          mul_le_mul_of_nonneg_right hle hh.le
        linarith
      · have hle : ((j₂.val : ℝ) + 1) ≤ (j₁.val : ℝ) := by exact_mod_cast hgt
        have hmul : ((j₂.val : ℝ) + 1) * h ≤ (j₁.val : ℝ) * h :=
          mul_le_mul_of_nonneg_right hle hh.le
        linarith
    exact Finset.card_le_card_of_injOn pick hmap hinj
  have hlt : hit.card < (Finset.univ : Finset (Fin M)).card := by
    rw [Finset.card_univ, Fintype.card_fin]
    omega
  obtain ⟨j, _, hjnot⟩ := Finset.exists_mem_notMem_of_card_lt_card hlt
  have hmiss : ∀ s ∈ S, ¬ ((j.val : ℝ) * h ≤ s ∧ s < ((j.val : ℝ) + 1) * h) := by
    intro s hs
    have hnot : ¬ ∃ s' ∈ S, (j.val : ℝ) * h ≤ s' ∧ s' < ((j.val : ℝ) + 1) * h := by
      simpa [hit] using hjnot
    exact fun hpair => hnot ⟨s, hs, hpair⟩
  let t : ℝ := ((j.val : ℝ) + 1 / 2) * h
  refine ⟨t, ⟨?_, ?_⟩, fun s hs => ?_⟩
  · have hj0 : (0 : ℝ) ≤ (j.val : ℝ) := Nat.cast_nonneg _
    exact mul_pos (by linarith) hh
  · have hjM : ((j.val : ℝ) + 1) ≤ (M : ℝ) := by exact_mod_cast j.isLt
    have h1 : ((j.val : ℝ) + 1 / 2) * h < (M : ℝ) * h :=
      mul_lt_mul_of_pos_right (by linarith) hh
    have hMh : (M : ℝ) * h = r := mul_div_cancel₀ r hMpos.ne'
    dsimp only [t]
    linarith
  · have hhalf : r / (2 * ((S.card : ℝ) + 1)) = h / 2 := by
      dsimp only [h, M]
      push_cast
      field_simp [hMpos.ne']
    rw [hhalf]
    have hnot := hmiss s hs
    by_cases hle : s < (j.val : ℝ) * h
    · have hpos : h / 2 < t - s := by dsimp only [t]; linarith
      rw [abs_of_pos (by linarith)]; linarith
    · push Not at hle
      have hge : ((j.val : ℝ) + 1) * h ≤ s := by
        by_contra hlt'
        push Not at hlt'
        exact hnot ⟨hle, hlt'⟩
      have hneg : t - s ≤ -(h / 2) := by dsimp only [t]; linarith
      rw [abs_of_nonpos (by linarith)]; linarith

/-- Euclidean vector associated with a qubit wavefunction `Fin n → Fin 2 → ℂ`. -/
noncomputable def qubitVec {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) :
    EuclideanSpace ℂ (Fin n → Fin 2) :=
  (EuclideanSpace.equiv (Fin n → Fin 2) ℂ).symm ψ

private lemma norm_qubitVec_sq {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) :
    ‖qubitVec ψ‖ ^ 2 = normSq ψ := by
  rw [EuclideanSpace.norm_sq_eq]
  rfl

private lemma inner_qubitVec {n : ℕ} (ψ φ : (Fin n → Fin 2) → ℂ) :
    @inner ℂ _ _ (qubitVec ψ) (qubitVec φ) = innerProd ψ φ := by
  rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct]
  unfold innerProd qubitVec
  refine Finset.sum_congr rfl fun s _ => ?_
  simp [mul_comm]

/-- Any `OpenMPS n D` with entrywise modulus `≤ 1` can be perturbed within `ℓ²` distance
`δ ∈ (0, 1]` by an `OpenMPS n (D + 1)` that preserves entrywise modulus `≤ 1` and has explicit
quantitative real/imaginary margin `δ / (8 * 4 ^ n)` on all `2 ^ n` basis states. -/
theorem openMPS_exists_nonvanishing_shift_unit {n D : ℕ} (mps : OpenMPS n D)
    (hL : ∀ i : Fin D, ‖mps.leftVec i‖ ≤ 1)
    (hT : ∀ (k : Fin n) (s : Fin 2) (i j : Fin D), ‖mps.tensors k s i j‖ ≤ 1)
    (hR : ∀ j : Fin D, ‖mps.rightVec j‖ ≤ 1)
    {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1) :
    ∃ mps' : OpenMPS n (D + 1),
      (∀ i : Fin (D + 1), ‖mps'.leftVec i‖ ≤ 1) ∧
      (∀ (k : Fin n) (s : Fin 2) (i j : Fin (D + 1)), ‖mps'.tensors k s i j‖ ≤ 1) ∧
      (∀ j : Fin (D + 1), ‖mps'.rightVec j‖ ≤ 1) ∧
      ‖qubitVec mps'.eval - qubitVec mps.eval‖ ≤ δ ∧
      ∀ v : Fin n → Fin 2,
        δ / (8 * (4 : ℝ) ^ n) ≤ |(mps'.eval v).re| ∧
        δ / (8 * (4 : ℝ) ^ n) ≤ |(mps'.eval v).im| := by
  classical
  let r : ℝ := δ / (2 * Real.sqrt ((2 : ℝ) ^ n))
  have hr : 0 < r := by positivity
  let Sre : Finset ℝ := Finset.univ.image (fun v : Fin n → Fin 2 => -(mps.eval v).re)
  let Sim : Finset ℝ := Finset.univ.image (fun v : Fin n → Fin 2 => -(mps.eval v).im)
  obtain ⟨δr, hδr_Ioo, hδr_dist⟩ := exists_mem_Ioo_dist_ge_of_finset hr Sre
  obtain ⟨δi, hδi_Ioo, hδi_dist⟩ := exists_mem_Ioo_dist_ge_of_finset hr Sim
  let c : ℂ := (δr : ℂ) + Complex.I * (δi : ℂ)
  let mps' : OpenMPS n (D + 1) := openMPSAddConst mps c
  have hnorm_c : ‖c‖ ≤ 2 * r := by
    calc ‖c‖ ≤ |c.re| + |c.im| := Complex.norm_le_abs_re_add_abs_im c
      _ = |δr| + |δi| := by simp [c]
      _ = δr + δi := by rw [abs_of_pos hδr_Ioo.1, abs_of_pos hδi_Ioo.1]
      _ ≤ 2 * r := by linarith [hδr_Ioo.2, hδi_Ioo.2]
  have h2n_ge1 : (1 : ℝ) ≤ (2 : ℝ) ^ n := one_le_pow₀ (by norm_num)
  have hsqrt_ge1 : 1 ≤ Real.sqrt ((2 : ℝ) ^ n) := by
    rw [← Real.sqrt_one]; exact Real.sqrt_le_sqrt h2n_ge1
  have hnorm_c_le1 : ‖c‖ ≤ 1 := by
    have h2r_le : 2 * r ≤ δ := by
      dsimp only [r]
      have hpos : (0 : ℝ) < Real.sqrt ((2 : ℝ) ^ n) := by positivity
      have hrew : 2 * (δ / (2 * Real.sqrt ((2 : ℝ) ^ n))) = δ / Real.sqrt ((2 : ℝ) ^ n) := by
        field_simp [hpos.ne']
      rw [hrew]
      exact div_le_self hδ.le hsqrt_ge1
    linarith
  have hent := openMPSAddConst_entry_norm_le_one mps hnorm_c_le1 hL hT hR
  have hdist : ‖qubitVec mps'.eval - qubitVec mps.eval‖ ≤ δ := by
    have hsq : ‖qubitVec mps'.eval - qubitVec mps.eval‖ ^ 2 ≤ δ ^ 2 := by
      rw [EuclideanSpace.norm_sq_eq]
      have hsum :
          (∑ v : Fin n → Fin 2, ‖(qubitVec mps'.eval - qubitVec mps.eval) v‖ ^ 2) =
            (2 : ℝ) ^ n * ‖c‖ ^ 2 := by
        have hterm : ∀ v : Fin n → Fin 2,
            ‖(qubitVec mps'.eval - qubitVec mps.eval) v‖ ^ 2 = ‖c‖ ^ 2 := fun v => by
          have : (qubitVec mps'.eval - qubitVec mps.eval) v = c := by
            change mps'.eval v - mps.eval v = c
            rw [openMPSAddConst_eval mps c v, add_sub_cancel_left]
          rw [this]
        simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fin,
          nsmul_eq_mul]
        push_cast; ring
      rw [hsum]
      have h2r : (2 * r) ^ 2 = δ ^ 2 / (2 : ℝ) ^ n := by
        dsimp only [r]
        have hpos : (0 : ℝ) < (2 : ℝ) ^ n := by positivity
        have hsq' : (Real.sqrt ((2 : ℝ) ^ n)) ^ 2 = (2 : ℝ) ^ n := Real.sq_sqrt hpos.le
        field_simp [hpos.ne', (Real.sqrt_pos.mpr hpos).ne']
        rw [hsq']
      calc (2 : ℝ) ^ n * ‖c‖ ^ 2
          ≤ (2 : ℝ) ^ n * (2 * r) ^ 2 :=
            mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hnorm_c 2) (by positivity)
        _ = (2 : ℝ) ^ n * (δ ^ 2 / (2 : ℝ) ^ n) := by rw [h2r]
        _ = δ ^ 2 := mul_div_cancel₀ _ (by positivity)
    nlinarith [norm_nonneg (qubitVec mps'.eval - qubitVec mps.eval)]
  have hS_le : ∀ S : Finset ℝ, S.card ≤ 2 ^ n →
      δ / (8 * (4 : ℝ) ^ n) ≤ r / (2 * ((S.card : ℝ) + 1)) := by
    intro S hScard
    have hsqrt_le : Real.sqrt ((2 : ℝ) ^ n) ≤ (2 : ℝ) ^ n := by
      calc Real.sqrt ((2 : ℝ) ^ n) ≤ Real.sqrt (((2 : ℝ) ^ n) ^ 2) :=
            Real.sqrt_le_sqrt (by nlinarith)
        _ = (2 : ℝ) ^ n := Real.sqrt_sq (by positivity)
    have hcard_le : (S.card : ℝ) + 1 ≤ 2 * (2 : ℝ) ^ n := by
      have hc : (S.card : ℝ) ≤ (2 : ℝ) ^ n := by exact_mod_cast hScard
      linarith
    have hden_le : 4 * Real.sqrt ((2 : ℝ) ^ n) * ((S.card : ℝ) + 1) ≤ 8 * (4 : ℝ) ^ n := by
      have h4n : (4 : ℝ) ^ n = ((2 : ℝ) ^ n) ^ 2 := by
        rw [← pow_mul, mul_comm, pow_mul]; norm_num
      rw [h4n]
      nlinarith [Real.sqrt_nonneg ((2 : ℝ) ^ n)]
    have hrew : r / (2 * ((S.card : ℝ) + 1)) =
        δ / (4 * Real.sqrt ((2 : ℝ) ^ n) * ((S.card : ℝ) + 1)) := by
      dsimp only [r]
      have hpos : (0 : ℝ) < Real.sqrt ((2 : ℝ) ^ n) := by positivity
      have hcard_pos : (0 : ℝ) < (S.card : ℝ) + 1 := by positivity
      field_simp [hpos.ne', hcard_pos.ne']
      ring
    rw [hrew]
    exact div_le_div_of_nonneg_left hδ.le (by positivity) hden_le
  have hSre_card : Sre.card ≤ 2 ^ n := by
    calc Sre.card ≤ (Finset.univ : Finset (Fin n → Fin 2)).card := Finset.card_image_le
      _ = 2 ^ n := by simp
  have hSim_card : Sim.card ≤ 2 ^ n := by
    calc Sim.card ≤ (Finset.univ : Finset (Fin n → Fin 2)).card := Finset.card_image_le
      _ = 2 ^ n := by simp
  refine ⟨mps', hent.1, hent.2.1, hent.2.2, hdist, fun v => ?_⟩
  have hev : mps'.eval v = mps.eval v + c := openMPSAddConst_eval mps c v
  constructor
  · have hmem : -(mps.eval v).re ∈ Sre := Finset.mem_image_of_mem _ (Finset.mem_univ v)
    have h1 := hδr_dist _ hmem
    have h2 : |δr - -(mps.eval v).re| = |(mps'.eval v).re| := by
      rw [hev]; simp [c, add_comm]
    rw [← h2]
    exact (hS_le Sre hSre_card).trans h1
  · have hmem : -(mps.eval v).im ∈ Sim := Finset.mem_image_of_mem _ (Finset.mem_univ v)
    have h1 := hδi_dist _ hmem
    have h2 : |δi - -(mps.eval v).im| = |(mps'.eval v).im| := by
      rw [hev]; simp [c, add_comm]
    rw [← h2]
    exact (hS_le Sim hSim_card).trans h1

/-- Normalized `ℓ²` closeness `≤ δ` up to a global phase implies quantum state fidelity
`1 - δ ^ 2 ≤ fidelity Ω ψ`. -/
theorem fidelity_ge_one_sub_sq_of_normalized_dist_le {n : ℕ}
    {Ω : EuclideanSpace ℂ (Fin n → Fin 2)} (hΩ : ‖Ω‖ = 1)
    {ψ : (Fin n → Fin 2) → ℂ} (hψ : qubitVec ψ ≠ 0)
    {θ δ : ℝ}
    (hdist :
      ‖((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
          Complex.exp ((θ : ℂ) * Complex.I) • Ω‖ ≤ δ) :
    1 - δ ^ 2 ≤ fidelity (fun v => Ω v) ψ := by
  let u : EuclideanSpace ℂ (Fin n → Fin 2) := ((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ
  have hψp : 0 < ‖qubitVec ψ‖ := norm_pos_iff.mpr hψ
  have hu : ‖u‖ = 1 := by
    rw [norm_smul, Complex.norm_real, Real.norm_of_nonneg (inv_nonneg.mpr hψp.le),
      inv_mul_cancel₀ hψp.ne']
  have hphase : ‖Complex.exp ((θ : ℂ) * Complex.I)‖ = 1 := by simp [mul_comm]
  have hfid_eq : fidelity (fun v => Ω v) ψ = ‖@inner ℂ _ _ Ω u‖ ^ 2 := by
    have hΩvec : qubitVec (fun v => Ω v) = Ω := rfl
    have hinner : @inner ℂ _ _ Ω u =
        ((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) * innerProd (fun v => Ω v) ψ := by
      change @inner ℂ _ _ (qubitVec (fun v => Ω v)) u = _
      dsimp only [u]
      rw [inner_smul_right, inner_qubitVec]
    have hΩsq : normSq (fun v => Ω v) = 1 := by
      rw [← norm_qubitVec_sq, hΩvec, hΩ, one_pow]
    rw [hinner, norm_mul, mul_pow, Complex.norm_real,
      Real.norm_of_nonneg (inv_nonneg.mpr hψp.le), inv_pow, norm_qubitVec_sq]
    unfold fidelity
    rw [hΩsq, one_mul, div_eq_inv_mul]
  rw [hfid_eq]
  by_cases hδ2 : 2 ≤ δ ^ 2
  · nlinarith [sq_nonneg ‖@inner ℂ _ _ Ω u‖]
  · push Not at hδ2
    have hsq : ‖u - Complex.exp ((θ : ℂ) * Complex.I) • Ω‖ ^ 2 ≤ δ ^ 2 := by
      have hδ0 : 0 ≤ δ := (norm_nonneg _).trans hdist
      exact pow_le_pow_left₀ (norm_nonneg _) hdist 2
    rw [@norm_sub_sq ℂ _ _ _ _ u (Complex.exp ((θ : ℂ) * Complex.I) • Ω),
      hu, norm_smul, hphase, hΩ, one_mul] at hsq
    have hre_le :
        RCLike.re (@inner ℂ _ _ u (Complex.exp ((θ : ℂ) * Complex.I) • Ω)) ≤
          ‖@inner ℂ _ _ Ω u‖ := by
      calc RCLike.re (@inner ℂ _ _ u (Complex.exp ((θ : ℂ) * Complex.I) • Ω))
          ≤ ‖@inner ℂ _ _ u (Complex.exp ((θ : ℂ) * Complex.I) • Ω)‖ := Complex.re_le_norm _
        _ = ‖@inner ℂ _ _ (Complex.exp ((θ : ℂ) * Complex.I) • Ω) u‖ := by
            rw [← inner_conj_symm, RCLike.norm_conj]
        _ = ‖@inner ℂ _ _ Ω u‖ := by
            rw [inner_smul_left, norm_mul, RCLike.norm_conj, hphase, one_mul]
    have h1 : 1 - δ ^ 2 / 2 ≤ ‖@inner ℂ _ _ Ω u‖ := by linarith
    have hpos : 0 ≤ 1 - δ ^ 2 / 2 := by linarith
    nlinarith [sq_nonneg (δ ^ 2 / 2)]

/-- Unit-vector `ℓ²` closeness `‖qubitVec ψ - Ω‖ ≤ δ` implies quantum state fidelity
`1 - δ ^ 2 ≤ fidelity (fun v => Ω v) ψ`. -/
theorem fidelity_ge_one_sub_sq_of_unit_dist_le {n : ℕ}
    {Ω : EuclideanSpace ℂ (Fin n → Fin 2)} (hΩ : ‖Ω‖ = 1)
    {ψ : (Fin n → Fin 2) → ℂ} (hψ : ‖qubitVec ψ‖ = 1) {δ : ℝ}
    (hdist : ‖qubitVec ψ - Ω‖ ≤ δ) :
    1 - δ ^ 2 ≤ fidelity (fun v => Ω v) ψ := by
  have hne : qubitVec ψ ≠ 0 := norm_ne_zero_iff.mp (by linarith)
  refine fidelity_ge_one_sub_sq_of_normalized_dist_le hΩ hne (θ := 0) ?_
  simpa [hψ] using hdist

/-- High fidelity `1 - δ^2 ≤ fidelity ψ φ` implies normalized `ℓ²` closeness `≤ 2 * δ` up to a
global phase. -/
private lemma normalized_dist_le_of_fidelity {n : ℕ} {ψ φ : (Fin n → Fin 2) → ℂ}
    (hψ : qubitVec ψ ≠ 0) (hφ : qubitVec φ ≠ 0) {δ : ℝ} (hδ0 : 0 ≤ δ)
    (hfid : 1 - δ ^ 2 ≤ fidelity ψ φ) :
    ∃ θ : ℝ,
      ‖((‖qubitVec φ‖⁻¹ : ℝ) : ℂ) • qubitVec φ -
          Complex.exp ((θ : ℂ) * Complex.I) •
            (((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ)‖ ≤ 2 * δ := by
  let u : EuclideanSpace ℂ (Fin n → Fin 2) := ((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ
  let w : EuclideanSpace ℂ (Fin n → Fin 2) := ((‖qubitVec φ‖⁻¹ : ℝ) : ℂ) • qubitVec φ
  have hψp : 0 < ‖qubitVec ψ‖ := norm_pos_iff.mpr hψ
  have hφp : 0 < ‖qubitVec φ‖ := norm_pos_iff.mpr hφ
  have hu : ‖u‖ = 1 := by
    rw [norm_smul, Complex.norm_real, Real.norm_of_nonneg (inv_nonneg.mpr hψp.le),
      inv_mul_cancel₀ hψp.ne']
  have hw : ‖w‖ = 1 := by
    rw [norm_smul, Complex.norm_real, Real.norm_of_nonneg (inv_nonneg.mpr hφp.le),
      inv_mul_cancel₀ hφp.ne']
  let z : ℂ := @inner ℂ _ _ u w
  have hz_sq : ‖z‖ ^ 2 = fidelity ψ φ := by
    have hz_eq : z = ((‖qubitVec ψ‖⁻¹ * ‖qubitVec φ‖⁻¹ : ℝ) : ℂ) * innerProd ψ φ := by
      dsimp only [z, u, w]
      rw [inner_smul_left, inner_smul_right, inner_qubitVec]
      simp only [Complex.conj_ofReal, Complex.ofReal_mul]
      ring
    rw [hz_eq, norm_mul, mul_pow, Complex.norm_real,
      Real.norm_of_nonneg (by positivity : 0 ≤ ‖qubitVec ψ‖⁻¹ * ‖qubitVec φ‖⁻¹),
      mul_pow, inv_pow, inv_pow, norm_qubitVec_sq, norm_qubitVec_sq]
    unfold fidelity
    ring
  have hz_le1 : ‖z‖ ≤ 1 := by
    calc ‖z‖ ≤ ‖u‖ * ‖w‖ := norm_inner_le_norm u w
      _ = 1 := by rw [hu, hw, mul_one]
  have h1_sub : 1 - ‖z‖ ≤ δ ^ 2 := by
    have hsq_le : ‖z‖ ^ 2 ≤ ‖z‖ := by nlinarith [norm_nonneg z]
    linarith [hz_sq ▸ hfid]
  let θ : ℝ := Complex.arg z
  refine ⟨θ, ?_⟩
  have hphase : ‖Complex.exp ((θ : ℂ) * Complex.I)‖ = 1 := by
    simp [mul_comm]
  have hinner_rot :
      (@inner ℂ _ _ (Complex.exp ((θ : ℂ) * Complex.I) • u) w).re = ‖z‖ := by
    rw [inner_smul_left]
    have hconj : starRingEnd ℂ (Complex.exp ((θ : ℂ) * Complex.I)) =
        Complex.exp (-((θ : ℂ) * Complex.I)) := by
      rw [← Complex.exp_conj]
      simp
    rw [hconj]
    have hmul : Complex.exp (-((θ : ℂ) * Complex.I)) * z = (‖z‖ : ℂ) := by
      conv_lhs => rw [← Complex.norm_mul_exp_arg_mul_I z]
      change Complex.exp (-((θ : ℂ) * Complex.I)) *
          ((‖z‖ : ℂ) * Complex.exp ((θ : ℂ) * Complex.I)) = (‖z‖ : ℂ)
      rw [← mul_assoc, mul_comm (Complex.exp _) (‖z‖ : ℂ), mul_assoc, ← Complex.exp_add]
      simp
    rw [hmul, Complex.ofReal_re]
  have hnorm_sq :
      ‖w - Complex.exp ((θ : ℂ) * Complex.I) • u‖ ^ 2 = 2 - 2 * ‖z‖ := by
    rw [@norm_sub_sq ℂ _ _ _ _ w (Complex.exp ((θ : ℂ) * Complex.I) • u),
      hw, norm_smul, hphase, hu, one_mul]
    have hre : RCLike.re (@inner ℂ _ _ w (Complex.exp ((θ : ℂ) * Complex.I) • u)) = ‖z‖ := by
      change (@inner ℂ _ _ w (Complex.exp ((θ : ℂ) * Complex.I) • u)).re = ‖z‖
      rw [← inner_conj_symm, Complex.conj_re, hinner_rot]
    rw [hre]
    ring
  have hle_sq : ‖w - Complex.exp ((θ : ℂ) * Complex.I) • u‖ ^ 2 ≤ (2 * δ) ^ 2 := by
    rw [hnorm_sq]
    nlinarith
  nlinarith [norm_nonneg (w - Complex.exp ((θ : ℂ) * Complex.I) • u)]

/-- Explicit logarithmic readout scale `K(N, D, δ) = O(N log D + log(1 / δ))` controlling the
bisection-readout depth and neuron overhead when compiling any unit-normalized `OpenMPS N D` into
a pure softplus NQS within normalized `ℓ²` error `δ ∈ (0, 1]`. -/
noncomputable def softplusMPSLogScale (N D : ℕ) (δ : ℝ) : ℝ :=
  18 + (2 * (N : ℝ) + 1) * (Real.log (16 * ((D + 1 : ℕ) : ℝ)) / Real.log 2) +
    2 * (Real.log (1 / δ) / Real.log 2)

private lemma softplusMPSLogScale_bound {N D : ℕ} {δ B : ℝ}
    (hδ : 0 < δ) (hδ1 : δ ≤ 1)
    (hB_ge : δ / (32 * (4 : ℝ) ^ N) ≤ B)
    (hB_le : B ≤ (16 * ((D + 1 : ℕ) : ℝ)) ^ (N + 1)) :
    let fMin := δ / (32 * (4 : ℝ) ^ N)
    let Q := 24 * (B + 1) / (fMin * (δ / 4))
    let K := Real.log (12 * Q) / Real.log 2 + 1
    1 ≤ K ∧ K ≤ softplusMPSLogScale N D δ := by
  intro fMin Q K
  have hfMin_pos : 0 < fMin := by positivity
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hQ_ge1 : 1 ≤ Q := by
    dsimp only [Q]
    rw [one_le_div (mul_pos hfMin_pos (by linarith))]
    nlinarith
  have hK_ge1 : 1 ≤ K := by
    have hlog_nn : 0 ≤ Real.log (12 * Q) := Real.log_nonneg (by linarith)
    dsimp only [K]
    linarith [div_nonneg hlog_nn hlog2_pos.le]
  refine ⟨hK_ge1, ?_⟩
  have hbase_ge1 : (1 : ℝ) ≤ 16 * ((D + 1 : ℕ) : ℝ) := by
    have hD1 : (1 : ℝ) ≤ ((D + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos D
    linarith
  have hbase_ge4 : (4 : ℝ) ≤ 16 * ((D + 1 : ℕ) : ℝ) := by
    have hD1 : (1 : ℝ) ≤ ((D + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos D
    linarith
  have hpow_ge1 : (1 : ℝ) ≤ (16 * ((D + 1 : ℕ) : ℝ)) ^ (N + 1) := one_le_pow₀ hbase_ge1
  have h4N_le : (4 : ℝ) ^ N ≤ (16 * ((D + 1 : ℕ) : ℝ)) ^ N :=
    pow_le_pow_left₀ (by norm_num) hbase_ge4 N
  have h12Q_le :
      12 * Q ≤ (2 : ℝ) ^ 17 * (16 * ((D + 1 : ℕ) : ℝ)) ^ (2 * N + 1) * (1 / δ) ^ 2 := by
    have hQ_eq : 12 * Q = 36864 * (B + 1) * (4 : ℝ) ^ N * (1 / δ) ^ 2 := by
      dsimp only [Q, fMin]
      field_simp [hδ.ne']
      ring
    rw [hQ_eq]
    have hB1 : B + 1 ≤ 2 * (16 * ((D + 1 : ℕ) : ℝ)) ^ (N + 1) := by linarith
    have hprod : (B + 1) * (4 : ℝ) ^ N ≤
        2 * (16 * ((D + 1 : ℕ) : ℝ)) ^ (2 * N + 1) := by
      calc (B + 1) * (4 : ℝ) ^ N
          ≤ (2 * (16 * ((D + 1 : ℕ) : ℝ)) ^ (N + 1)) * (16 * ((D + 1 : ℕ) : ℝ)) ^ N :=
            mul_le_mul hB1 h4N_le (by positivity) (by positivity)
        _ = 2 * ((16 * ((D + 1 : ℕ) : ℝ)) ^ (N + 1) * (16 * ((D + 1 : ℕ) : ℝ)) ^ N) := by ring
        _ = 2 * (16 * ((D + 1 : ℕ) : ℝ)) ^ (2 * N + 1) := by
            rw [← pow_add, show N + 1 + N = 2 * N + 1 by omega]
    have hcoeff : (36864 : ℝ) * (2 * (16 * ((D + 1 : ℕ) : ℝ)) ^ (2 * N + 1)) ≤
        (2 : ℝ) ^ 17 * (16 * ((D + 1 : ℕ) : ℝ)) ^ (2 * N + 1) := by
      have hp0 : 0 ≤ (16 * ((D + 1 : ℕ) : ℝ)) ^ (2 * N + 1) := by positivity
      nlinarith [show (36864 : ℝ) * 2 ≤ (2 : ℝ) ^ 17 by norm_num]
    calc 36864 * (B + 1) * (4 : ℝ) ^ N * (1 / δ) ^ 2
        = 36864 * ((B + 1) * (4 : ℝ) ^ N) * (1 / δ) ^ 2 := by ring
      _ ≤ 36864 * (2 * (16 * ((D + 1 : ℕ) : ℝ)) ^ (2 * N + 1)) * (1 / δ) ^ 2 :=
          mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left hprod (by norm_num)) (by positivity)
      _ ≤ (2 : ℝ) ^ 17 * (16 * ((D + 1 : ℕ) : ℝ)) ^ (2 * N + 1) * (1 / δ) ^ 2 :=
          mul_le_mul_of_nonneg_right hcoeff (by positivity)
  have hlog_rhs :
      Real.log ((2 : ℝ) ^ 17 * (16 * ((D + 1 : ℕ) : ℝ)) ^ (2 * N + 1) * (1 / δ) ^ 2) /
        Real.log 2 + 1 = softplusMPSLogScale N D δ := by
    rw [Real.log_mul (by positivity) (by positivity),
      Real.log_mul (by positivity) (by positivity),
      Real.log_pow, Real.log_pow, Real.log_pow]
    dsimp only [softplusMPSLogScale]
    push_cast
    field_simp [hlog2_pos.ne']
    ring
  have hlog_le :
      Real.log (12 * Q) ≤
        Real.log ((2 : ℝ) ^ 17 * (16 * ((D + 1 : ℕ) : ℝ)) ^ (2 * N + 1) * (1 / δ) ^ 2) :=
    Real.log_le_log (by linarith) h12Q_le
  rw [← hlog_rhs]
  dsimp only [K]
  linarith [div_le_div_of_nonneg_right hlog_le hlog2_pos.le]

/-- Combine unit-MPS shift error `δ / 4` and softplus fidelity `1 - (δ / 4)^2` into normalized
`ℓ²` closeness `≤ δ` up to a global phase. -/
private lemma softplus_unit_mps_error_combine {N : ℕ}
    {Φ Φ' ψ : (Fin N → Fin 2) → ℂ} {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1)
    (hΦ_norm : ‖qubitVec Φ‖ = 1)
    (hshift : ‖qubitVec Φ' - qubitVec Φ‖ ≤ δ / 4)
    (hψ_ne : qubitVec ψ ≠ 0)
    (hfid : 1 - (δ / 4) ^ 2 ≤ fidelity Φ' ψ) :
    ∃ θ : ℝ,
      ‖((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
          Complex.exp ((θ : ℂ) * Complex.I) • qubitVec Φ‖ ≤ δ := by
  have hΦ'_norm_ge : 3 / 4 ≤ ‖qubitVec Φ'‖ := by
    have htri := norm_sub_norm_le (qubitVec Φ) (qubitVec Φ')
    rw [norm_sub_rev] at htri
    linarith
  have hΦ'_ne : qubitVec Φ' ≠ 0 := norm_ne_zero_iff.mp (by linarith)
  have hΦ'_pos : 0 < ‖qubitVec Φ'‖ := norm_pos_iff.mpr hΦ'_ne
  obtain ⟨θ, hrot⟩ := normalized_dist_le_of_fidelity hΦ'_ne hψ_ne (by linarith) hfid
  have hunit_diff :
      ‖((‖qubitVec Φ'‖⁻¹ : ℝ) : ℂ) • qubitVec Φ' - qubitVec Φ‖ ≤ δ / 2 := by
    have hsplit :
        ((‖qubitVec Φ'‖⁻¹ : ℝ) : ℂ) • qubitVec Φ' - qubitVec Φ =
          ((‖qubitVec Φ'‖⁻¹ - 1 : ℝ) : ℂ) • qubitVec Φ' + (qubitVec Φ' - qubitVec Φ) := by
      simp only [Complex.ofReal_sub, Complex.ofReal_one, sub_smul, one_smul]
      abel
    rw [hsplit]
    have h1 : ‖((‖qubitVec Φ'‖⁻¹ - 1 : ℝ) : ℂ) • qubitVec Φ'‖ = |1 - ‖qubitVec Φ'‖| := by
      rw [norm_smul, Complex.norm_real, Real.norm_eq_abs]
      calc |‖qubitVec Φ'‖⁻¹ - 1| * ‖qubitVec Φ'‖
          = |‖qubitVec Φ'‖⁻¹ - 1| * |‖qubitVec Φ'‖| := by rw [abs_of_pos hΦ'_pos]
        _ = |(‖qubitVec Φ'‖⁻¹ - 1) * ‖qubitVec Φ'‖| := (abs_mul _ _).symm
        _ = |1 - ‖qubitVec Φ'‖| := by
            rw [sub_mul, inv_mul_cancel₀ hΦ'_pos.ne', one_mul]
    have h2 : |1 - ‖qubitVec Φ'‖| ≤ ‖qubitVec Φ' - qubitVec Φ‖ := by
      rw [← hΦ_norm]
      simpa only [norm_sub_rev] using abs_norm_sub_norm_le (qubitVec Φ) (qubitVec Φ')
    have htri := norm_add_le
      (((‖qubitVec Φ'‖⁻¹ - 1 : ℝ) : ℂ) • qubitVec Φ') (qubitVec Φ' - qubitVec Φ)
    linarith
  have hphase : ‖Complex.exp ((θ : ℂ) * Complex.I)‖ = 1 := by simp [mul_comm]
  refine ⟨θ, ?_⟩
  have hrew :
      ((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
          Complex.exp ((θ : ℂ) * Complex.I) • qubitVec Φ =
        (((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
          Complex.exp ((θ : ℂ) * Complex.I) •
            (((‖qubitVec Φ'‖⁻¹ : ℝ) : ℂ) • qubitVec Φ')) +
        Complex.exp ((θ : ℂ) * Complex.I) •
          (((‖qubitVec Φ'‖⁻¹ : ℝ) : ℂ) • qubitVec Φ' - qubitVec Φ) := by
    simp only [smul_sub]; abel
  rw [hrew]
  have htri := norm_add_le
    (((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
      Complex.exp ((θ : ℂ) * Complex.I) • (((‖qubitVec Φ'‖⁻¹ : ℝ) : ℂ) • qubitVec Φ'))
    (Complex.exp ((θ : ℂ) * Complex.I) •
      (((‖qubitVec Φ'‖⁻¹ : ℝ) : ℂ) • qubitVec Φ' - qubitVec Φ))
  rw [norm_smul, hphase, one_mul] at htri
  linarith

/-- **Universal Unit-Normalized `OpenMPS` $\to$ Explicit-Polynomial Parallel Softplus NQS**:
every unit-normalized `OpenMPS N D` (`N, D ≥ 1`) is approximated within normalized `ℓ²` error
`δ ∈ (0, 1]` (up to global phase) by a pure softplus `Layer (4 * (N * 2)) 2` with explicit
polynomial depth and neuron counts in `(N, D, 1 / δ)`. -/
theorem unitOpenMPS_softplus_nqs_parallel {N D : ℕ} (hN : 1 ≤ N) (_hD : 1 ≤ D)
    (mps : OpenMPS N D) (hmps_norm : ‖qubitVec mps.eval‖ = 1)
    {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1) :
    let K := softplusMPSLogScale N D δ
    ∃ (η : ℝ) (net : Layer (4 * (N * 2)) 2),
      0 < η ∧
      net.IsSoftplus ∧
      (net.depth : ℝ) ≤
        ((9 * (Nat.clog 2 N + 1) * (Nat.clog 2 (max 2 (D + 1)) + 1) *
            Nat.clog 2 (4 * max 2 (D + 1)) : ℕ) : ℝ) +
          (10 * K ^ 2 + 6 * K + 5) ∧
      (net.numNeurons : ℝ) ≤
        ((852 * N * (D + 1) ^ 3 : ℕ) : ℝ) +
          (360 * K ^ 2 + 84 * K + 2 * (Real.log (384 / δ) / Real.sqrt (δ / 96)) + 24) ∧
      (let ψ : (Fin N → Fin 2) → ℂ := fun v =>
         let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
         Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))
       qubitVec ψ ≠ 0 ∧
       ∃ θ : ℝ,
         ‖((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
             Complex.exp ((θ : ℂ) * Complex.I) • qubitVec mps.eval‖ ≤ δ) := by
  classical
  have hnorm_sum : (∑ v : Fin N → Fin 2, ‖mps.eval v‖ ^ 2) = 1 := by
    have hsq := norm_qubitVec_sq mps.eval
    rw [hmps_norm, one_pow] at hsq
    exact hsq.symm
  obtain ⟨rc, hrc⟩ := exists_rightCanonical_of_openMPS mps hnorm_sum
  have hcan_eval : ∀ v : Fin N → Fin 2, rc.toOpenMPS.eval v = mps.eval v := fun v =>
    (rc.toOpenMPS_eval v).trans (hrc v)
  have hcan_vec : qubitVec rc.toOpenMPS.eval = qubitVec mps.eval := by ext v; exact hcan_eval v
  have hent := rc.toOpenMPS_entry_norm_le_one
  obtain ⟨mps', hL', hT', hR', hshift, hgap_mps⟩ :=
    openMPS_exists_nonvanishing_shift_unit rc.toOpenMPS hent.1 hent.2.1 hent.2.2
      (by linarith : 0 < δ / 4) (by linarith : δ / 4 ≤ 1)
  have hfMin_eq : δ / 4 / (8 * (4 : ℝ) ^ N) = δ / (32 * (4 : ℝ) ^ N) := by ring
  rw [hfMin_eq] at hgap_mps
  set fMin : ℝ := δ / (32 * (4 : ℝ) ^ N)
  have hfMin_pos : 0 < fMin := by positivity
  have hχ : 1 ≤ D + 1 := by omega
  obtain ⟨η, net, hη, hsp, hdepth, hneur, _hlog, hfid⟩ :=
    mps_parallel_log_depth_softplus_nqs hN hχ mps' hfMin_pos
      (by linarith : 0 < δ / 4) (by linarith : δ / 4 ≤ 1) hgap_mps
  set B := splitComplexOutBound (mpsParCircuit hN mps') fMin (Finset.univ.image mpsOneHot)
  have hB_ge : fMin ≤ B := le_splitComplexOutBound _ _ _
  have hfMin_le_pow : fMin ≤ (16 * ((D + 1 : ℕ) : ℝ)) ^ (N + 1) := by
    have hf1 : fMin ≤ 1 := by
      dsimp only [fMin]
      have h4N : (1 : ℝ) ≤ (4 : ℝ) ^ N := one_le_pow₀ (by norm_num)
      rw [div_le_one (by positivity)]; linarith
    have hpow1 : (1 : ℝ) ≤ (16 * ((D + 1 : ℕ) : ℝ)) ^ (N + 1) := by
      refine one_le_pow₀ ?_
      have hD1 : (1 : ℝ) ≤ ((D + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos D
      linarith
    linarith
  have hB_le : B ≤ (16 * ((D + 1 : ℕ) : ℝ)) ^ (N + 1) :=
    splitComplexOutBound_mpsParCircuit_le hN hχ mps' hL' hT' hR' hfMin_le_pow
  obtain ⟨hK1, hKle⟩ := softplusMPSLogScale_bound hδ hδ1 hB_ge hB_le
  set K_act : ℝ := Real.log (12 * (24 * (B + 1) / (fMin * (δ / 4)))) / Real.log 2 + 1
  set K : ℝ := softplusMPSLogScale N D δ
  have hdepth' : (net.depth : ℝ) ≤
      ((9 * (Nat.clog 2 N + 1) * (Nat.clog 2 (max 2 (D + 1)) + 1) *
          Nat.clog 2 (4 * max 2 (D + 1)) : ℕ) : ℝ) +
        (10 * K ^ 2 + 6 * K + 5) := by
    have hpoly : 10 * K_act ^ 2 + 6 * K_act + 5 ≤ 10 * K ^ 2 + 6 * K + 5 := by nlinarith
    linarith
  have hneur' : (net.numNeurons : ℝ) ≤
      ((852 * N * (D + 1) ^ 3 : ℕ) : ℝ) +
        (360 * K ^ 2 + 84 * K + 2 * (Real.log (384 / δ) / Real.sqrt (δ / 96)) + 24) := by
    have hpoly : 360 * K_act ^ 2 + 84 * K_act ≤ 360 * K ^ 2 + 84 * K := by nlinarith
    have h384 : (96 : ℝ) / (δ / 4) = 384 / δ := by ring
    have h96 : (δ / 4) / 24 = δ / 96 := by ring
    rw [h384, h96] at hneur
    linarith
  let ψ : (Fin N → Fin 2) → ℂ := fun v =>
    let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
    Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))
  have hψ_ne : qubitVec ψ ≠ 0 := by
    intro h0
    have hv0 : ψ (fun _ => 0) = 0 := congrArg (fun f => f (fun _ => 0)) h0
    exact Complex.exp_ne_zero _ hv0
  rw [hcan_vec] at hshift
  obtain ⟨θ, hdist⟩ := softplus_unit_mps_error_combine hδ hδ1 hmps_norm hshift hψ_ne hfid
  exact ⟨η, net, hη, hsp, hdepth', hneur', hψ_ne, θ, hdist⟩

/-- **Universal Unit-Normalized `OpenMPS` $\to$ Explicit-Polynomial Sequential Softplus NQS**:
analogous explicit-polynomial compilation using the sequential MPS contraction
(`O(N * (D + 1)^2)` body neurons). -/
theorem unitOpenMPS_softplus_nqs_sequential {N D : ℕ} (hN : 1 ≤ N) (_hD : 1 ≤ D)
    (mps : OpenMPS N D) (hmps_norm : ‖qubitVec mps.eval‖ = 1)
    {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1) :
    let K := softplusMPSLogScale N D δ
    ∃ (η : ℝ) (net : Layer (4 * (N * 2)) 2),
      0 < η ∧
      net.IsSoftplus ∧
      (net.depth : ℝ) ≤
        ((9 * N * (Nat.clog 2 (max 2 (D + 1)) + 1) *
            Nat.clog 2 (4 * max 2 (D + 1)) : ℕ) : ℝ) +
          (10 * K ^ 2 + 6 * K + 5) ∧
      (net.numNeurons : ℝ) ≤
        ((852 * N * (D + 1) ^ 2 : ℕ) : ℝ) +
          (360 * K ^ 2 + 84 * K + 2 * (Real.log (384 / δ) / Real.sqrt (δ / 96)) + 24) ∧
      (let ψ : (Fin N → Fin 2) → ℂ := fun v =>
         let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
         Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))
       qubitVec ψ ≠ 0 ∧
       ∃ θ : ℝ,
         ‖((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
             Complex.exp ((θ : ℂ) * Complex.I) • qubitVec mps.eval‖ ≤ δ) := by
  classical
  have hnorm_sum : (∑ v : Fin N → Fin 2, ‖mps.eval v‖ ^ 2) = 1 := by
    have hsq := norm_qubitVec_sq mps.eval
    rw [hmps_norm, one_pow] at hsq
    exact hsq.symm
  obtain ⟨rc, hrc⟩ := exists_rightCanonical_of_openMPS mps hnorm_sum
  have hcan_eval : ∀ v : Fin N → Fin 2, rc.toOpenMPS.eval v = mps.eval v := fun v =>
    (rc.toOpenMPS_eval v).trans (hrc v)
  have hcan_vec : qubitVec rc.toOpenMPS.eval = qubitVec mps.eval := by ext v; exact hcan_eval v
  have hent := rc.toOpenMPS_entry_norm_le_one
  obtain ⟨mps', hL', hT', hR', hshift, hgap_mps⟩ :=
    openMPS_exists_nonvanishing_shift_unit rc.toOpenMPS hent.1 hent.2.1 hent.2.2
      (by linarith : 0 < δ / 4) (by linarith : δ / 4 ≤ 1)
  have hfMin_eq : δ / 4 / (8 * (4 : ℝ) ^ N) = δ / (32 * (4 : ℝ) ^ N) := by ring
  rw [hfMin_eq] at hgap_mps
  set fMin : ℝ := δ / (32 * (4 : ℝ) ^ N)
  have hfMin_pos : 0 < fMin := by positivity
  have hχ : 1 ≤ D + 1 := by omega
  obtain ⟨η, net, hη, hsp, hdepth, hneur, _hlog, hfid⟩ :=
    mps_sequential_softplus_nqs hN hχ mps' hfMin_pos
      (by linarith : 0 < δ / 4) (by linarith : δ / 4 ≤ 1) hgap_mps
  set B := splitComplexOutBound (mpsSeqCircuit hN mps') fMin (Finset.univ.image mpsOneHot)
  have hB_ge : fMin ≤ B := le_splitComplexOutBound _ _ _
  have hfMin_le_pow : fMin ≤ (16 * ((D + 1 : ℕ) : ℝ)) ^ (N + 1) := by
    have hf1 : fMin ≤ 1 := by
      dsimp only [fMin]
      have h4N : (1 : ℝ) ≤ (4 : ℝ) ^ N := one_le_pow₀ (by norm_num)
      rw [div_le_one (by positivity)]; linarith
    have hpow1 : (1 : ℝ) ≤ (16 * ((D + 1 : ℕ) : ℝ)) ^ (N + 1) := by
      refine one_le_pow₀ ?_
      have hD1 : (1 : ℝ) ≤ ((D + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos D
      linarith
    linarith
  have hB_le : B ≤ (16 * ((D + 1 : ℕ) : ℝ)) ^ (N + 1) :=
    splitComplexOutBound_mpsSeqCircuit_le hN hχ mps' hL' hT' hR' hfMin_le_pow
  obtain ⟨hK1, hKle⟩ := softplusMPSLogScale_bound hδ hδ1 hB_ge hB_le
  set K_act : ℝ := Real.log (12 * (24 * (B + 1) / (fMin * (δ / 4)))) / Real.log 2 + 1
  set K : ℝ := softplusMPSLogScale N D δ
  have hdepth' : (net.depth : ℝ) ≤
      ((9 * N * (Nat.clog 2 (max 2 (D + 1)) + 1) *
          Nat.clog 2 (4 * max 2 (D + 1)) : ℕ) : ℝ) +
        (10 * K ^ 2 + 6 * K + 5) := by
    have hpoly : 10 * K_act ^ 2 + 6 * K_act + 5 ≤ 10 * K ^ 2 + 6 * K + 5 := by nlinarith
    linarith
  have hneur' : (net.numNeurons : ℝ) ≤
      ((852 * N * (D + 1) ^ 2 : ℕ) : ℝ) +
        (360 * K ^ 2 + 84 * K + 2 * (Real.log (384 / δ) / Real.sqrt (δ / 96)) + 24) := by
    have hpoly : 360 * K_act ^ 2 + 84 * K_act ≤ 360 * K ^ 2 + 84 * K := by nlinarith
    have h384 : (96 : ℝ) / (δ / 4) = 384 / δ := by ring
    have h96 : (δ / 4) / 24 = δ / 96 := by ring
    rw [h384, h96] at hneur
    linarith
  let ψ : (Fin N → Fin 2) → ℂ := fun v =>
    let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
    Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))
  have hψ_ne : qubitVec ψ ≠ 0 := by
    intro h0
    have hv0 : ψ (fun _ => 0) = 0 := congrArg (fun f => f (fun _ => 0)) h0
    exact Complex.exp_ne_zero _ hv0
  rw [hcan_vec] at hshift
  obtain ⟨θ, hdist⟩ := softplus_unit_mps_error_combine hδ hδ1 hmps_norm hshift hψ_ne hfid
  exact ⟨η, net, hη, hsp, hdepth', hneur', hψ_ne, θ, hdist⟩

/-! ### Part 4: End-to-End 1D Gapped Local Hamiltonian Ground-State NQS Theorems -/

/-- Explicit polynomial bond-dimension constants extracted from TNLean's 1D area law
(`exists_isOpenMPS_norm_sub_le_of_error_rpow`) for qubits (`q = 2`). -/
noncomputable def chainBondPrefactor (R : ℕ) (J Δ : ℝ) : ℝ :=
  let C_E : ℝ := 8 * ManyBody.chainCrossConst R * (2 : ℝ) ^ (2 * (R + 1)) * J
  let m : ℕ :=
    ⌈max (max (max 4 (4 * C_E / Δ))
      (128 * Real.sqrt ((1 + J / Δ) * ManyBody.chainBudgetConst 2 R)))
      (4096 * Real.exp 1 * (1 + J / Δ) * ManyBody.chainBudgetConst 2 R)⌉₊
  let C_int := 8 * (m : ℝ) * R * Real.log 2 + 1 + 2 * C_E / Δ
  let s := Real.sqrt ((1 + J / Δ) * ManyBody.chainBudgetConst 2 R)
  Real.exp C_int * (2 * tailPrefactorRoot) ^ (64 * s) + 1

/-- Explicit polynomial bond-dimension exponent for 1D gapped qubit chains. -/
noncomputable def chainBondExponent (R : ℕ) (J Δ : ℝ) : ℝ :=
  64 * Real.sqrt ((1 + J / Δ) * ManyBody.chainBudgetConst 2 R)

/-- **End-to-End 1D Gapped Ground State $\to$ `OpenMPS`**: every unique gapped ground state of a
finite-range qubit chain Hamiltonian (`ChainInteraction L 2 R`) is approximated within any
`ε ∈ (0, 1]` (and fidelity `≥ 1 - ε²`) by a normalized `OpenMPS L D` with polynomial bond
dimension `D ≤ C(R, J, Δ) * (L / ε) ^ c(R, J, Δ)`. -/
theorem gapped_1d_chain_polynomial_openMPS
    {R : ℕ} {J Δ : ℝ} (hJ : 0 ≤ J) (hΔ : 0 < Δ)
    {L : ℕ} (hL : 1 ≤ L) (h : ChainInteraction L 2 R)
    (hh : ∀ X, (h.term X).IsHermitian) (hhJ : ∀ X, ‖h.term X‖ ≤ J)
    {E₀ : ℝ} {Ω : EuclideanSpace ℂ (Fin L → Fin 2)}
    (hΩ : ‖Ω‖ = 1) (hgap : IsGapped h.hamiltonian E₀ Δ)
    (hspan : groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω})
    {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1) :
    ∃ (D : ℕ) (mps : OpenMPS L D),
      1 ≤ D ∧
      (D : ℝ) ≤ chainBondPrefactor R J Δ * ((L : ℝ) / ε) ^ chainBondExponent R J Δ ∧
      ‖qubitVec mps.eval‖ = 1 ∧
      ‖qubitVec mps.eval - Ω‖ ≤ ε ∧
      1 - ε ^ 2 ≤ fidelity (fun v => Ω v) mps.eval := by
  obtain ⟨Φ, hΦ, D₀, hMPS, herr, hD₀⟩ :=
    exists_isOpenMPS_norm_sub_le_of_error_rpow (q := 2) (by omega) hJ hΔ hL h hh hhJ
      hΩ hgap hspan hε hε1
  obtain ⟨mps, hmps⟩ := isOpenMPS_to_openMPS hMPS
  have hvec : qubitVec mps.eval = Φ := by
    ext v; exact hmps v
  have hLε : 1 ≤ (L : ℝ) / ε := by
    have hL1 : (1 : ℝ) ≤ (L : ℝ) := by exact_mod_cast hL
    rw [one_le_div hε]; linarith
  have hpow_ge1 : 1 ≤ ((L : ℝ) / ε) ^ chainBondExponent R J Δ :=
    Real.one_le_rpow hLε (by unfold chainBondExponent; positivity)
  have hD_le : ((max 1 D₀ : ℕ) : ℝ) ≤
      chainBondPrefactor R J Δ * ((L : ℝ) / ε) ^ chainBondExponent R J Δ := by
    have hmax : ((max 1 D₀ : ℕ) : ℝ) ≤ (D₀ : ℝ) + 1 := by
      rcases le_total 1 D₀ with h1 | h1
      · rw [max_eq_right h1]; linarith
      · rw [max_eq_left h1]; norm_cast; omega
    have hpre : chainBondPrefactor R J Δ * ((L : ℝ) / ε) ^ chainBondExponent R J Δ =
        (chainBondPrefactor R J Δ - 1) * ((L : ℝ) / ε) ^ chainBondExponent R J Δ +
          ((L : ℝ) / ε) ^ chainBondExponent R J Δ := by ring
    rw [hpre]
    have hterm1 : (D₀ : ℝ) ≤
        (chainBondPrefactor R J Δ - 1) * ((L : ℝ) / ε) ^ chainBondExponent R J Δ := by
      simpa only [chainBondPrefactor, chainBondExponent, add_sub_cancel_right,
        Nat.cast_ofNat] using hD₀
    linarith
  have hnorm : ‖qubitVec mps.eval‖ = 1 := by rwa [hvec]
  have herr' : ‖qubitVec mps.eval - Ω‖ ≤ ε := by rwa [hvec]
  exact ⟨max 1 D₀, mps, le_max_left 1 D₀, hD_le, hnorm, herr',
    fidelity_ge_one_sub_sq_of_unit_dist_le hΩ hnorm herr'⟩

/-- **End-to-End 1D Gapped Ground State $\to$ Deep ReLU FNN**: every unique gapped ground state of
a finite-range qubit chain Hamiltonian (`L ≥ 1`) is approximated within `ε ∈ (0, 1]` (and fidelity
`≥ 1 - ε²`) by a pair of native depth-`L` ReLU MLPs (`Layer L 1`) of polynomial width
`≤ L + 4 D`. -/
theorem gapped_1d_chain_polynomial_relu
    {R : ℕ} {J Δ : ℝ} (hJ : 0 ≤ J) (hΔ : 0 < Δ)
    {L : ℕ} (hL : 1 ≤ L) (h : ChainInteraction L 2 R)
    (hh : ∀ X, (h.term X).IsHermitian) (hhJ : ∀ X, ‖h.term X‖ ≤ J)
    {E₀ : ℝ} {Ω : EuclideanSpace ℂ (Fin L → Fin 2)}
    (hΩ : ‖Ω‖ = 1) (hgap : IsGapped h.hamiltonian E₀ Δ)
    (hspan : groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω})
    {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1) :
    ∃ (D : ℕ) (netRe netIm : Layer L 1),
      1 ≤ D ∧
      (D : ℝ) ≤ chainBondPrefactor R J Δ * ((L : ℝ) / ε) ^ chainBondExponent R J Δ ∧
      netRe.IsReLUMLP ∧ netRe.depth = L ∧ netRe.width ≤ L + 4 * D ∧
      netIm.IsReLUMLP ∧ netIm.depth = L ∧ netIm.width ≤ L + 4 * D ∧
      (let ψ : (Fin L → Fin 2) → ℂ := fun v =>
         ((netRe.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ) +
           Complex.I * ((netIm.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ)
       ‖qubitVec ψ‖ = 1 ∧ ‖qubitVec ψ - Ω‖ ≤ ε ∧ 1 - ε ^ 2 ≤ fidelity (fun v => Ω v) ψ) := by
  obtain ⟨r, rfl⟩ : ∃ r, L = r + 1 := ⟨L - 1, by omega⟩
  obtain ⟨D, mps, hD1, hDle, hnorm, herr, _⟩ :=
    gapped_1d_chain_polynomial_openMPS hJ hΔ hL h hh hhJ hΩ hgap hspan hε hε1
  obtain ⟨netRe, netIm, ⟨hR1, hR2, hR3⟩, ⟨hI1, hI2, hI3⟩, heval⟩ := openMPS_exact_relu mps
  let ψ : (Fin (r + 1) → Fin 2) → ℂ := fun v =>
    ((netRe.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ) +
      Complex.I * ((netIm.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ)
  have hvec : qubitVec ψ = qubitVec mps.eval := by
    ext v
    have hv := heval v
    change ((netRe.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ) +
        Complex.I * ((netIm.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ) = mps.eval v
    rw [hv.1, hv.2, mul_comm Complex.I, Complex.re_add_im]
  have hnorm' : ‖qubitVec ψ‖ = 1 := by rwa [hvec]
  have herr' : ‖qubitVec ψ - Ω‖ ≤ ε := by rwa [hvec]
  exact ⟨D, netRe, netIm, hD1, hDle, hR1, hR2, by omega, hI1, hI2, by omega,
    hnorm', herr', fidelity_ge_one_sub_sq_of_unit_dist_le hΩ hnorm' herr'⟩

/-- **End-to-End 1D Gapped Ground State $\to$ 1D Linear Tensorial RNN**: every unique gapped
ground state of a finite-range qubit chain Hamiltonian (`L ≥ 1`) is approximated within
`ε ∈ (0, 1]` (and fidelity `≥ 1 - ε²`) by a `LinearTensorialRNN L D` of polynomial hidden
dimension `D ≤ C(R, J, Δ) * (L / ε) ^ c(R, J, Δ)`. -/
theorem gapped_1d_chain_polynomial_tensorialRNN
    {R : ℕ} {J Δ : ℝ} (hJ : 0 ≤ J) (hΔ : 0 < Δ)
    {L : ℕ} (hL : 1 ≤ L) (h : ChainInteraction L 2 R)
    (hh : ∀ X, (h.term X).IsHermitian) (hhJ : ∀ X, ‖h.term X‖ ≤ J)
    {E₀ : ℝ} {Ω : EuclideanSpace ℂ (Fin L → Fin 2)}
    (hΩ : ‖Ω‖ = 1) (hgap : IsGapped h.hamiltonian E₀ Δ)
    (hspan : groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω})
    {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1) :
    ∃ (D : ℕ) (rnn : LinearTensorialRNN L D),
      1 ≤ D ∧
      (D : ℝ) ≤ chainBondPrefactor R J Δ * ((L : ℝ) / ε) ^ chainBondExponent R J Δ ∧
      ‖qubitVec rnn.eval‖ = 1 ∧
      ‖qubitVec rnn.eval - Ω‖ ≤ ε ∧
      1 - ε ^ 2 ≤ fidelity (fun v => Ω v) rnn.eval := by
  obtain ⟨D, mps, hD1, hDle, hnorm, herr, _⟩ :=
    gapped_1d_chain_polynomial_openMPS hJ hΔ hL h hh hhJ hΩ hgap hspan hε hε1
  let rnn : LinearTensorialRNN L D := openMPSLinearRNNEquiv L D mps
  have hvec : qubitVec rnn.eval = qubitVec mps.eval := by
    ext v; exact openMPSLinearRNNEquiv_eval mps v
  have hnorm' : ‖qubitVec rnn.eval‖ = 1 := by rwa [hvec]
  have herr' : ‖qubitVec rnn.eval - Ω‖ ≤ ε := by rwa [hvec]
  exact ⟨D, rnn, hD1, hDle, hnorm', herr',
    fidelity_ge_one_sub_sq_of_unit_dist_le hΩ hnorm' herr'⟩

/-- **End-to-End 1D Gapped Ground State $\to$ Exact Autoregressive Tensorial RNN (`ARState L`)**:
every unique gapped ground state of a finite-range qubit chain Hamiltonian (`L ≥ 1`) is
approximated within `ε ∈ (0, 1]` (and fidelity `≥ 1 - ε²`) by a right-canonical variable-bond
autoregressive tensorial RNN (`rc.toARState : ARState L`, normalized at every conditional step)
with hidden state dimension `rc.bondDim k ≤ D ≤ C(R, J, Δ) * (L / ε) ^ c(R, J, Δ)`. -/
theorem gapped_1d_chain_polynomial_arTensorialRNN
    {R : ℕ} {J Δ : ℝ} (hJ : 0 ≤ J) (hΔ : 0 < Δ)
    {L : ℕ} (hL : 1 ≤ L) (h : ChainInteraction L 2 R)
    (hh : ∀ X, (h.term X).IsHermitian) (hhJ : ∀ X, ‖h.term X‖ ≤ J)
    {E₀ : ℝ} {Ω : EuclideanSpace ℂ (Fin L → Fin 2)}
    (hΩ : ‖Ω‖ = 1) (hgap : IsGapped h.hamiltonian E₀ Δ)
    (hspan : groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω})
    {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1) :
    ∃ (D : ℕ) (rc : RightCanonicalMPS L D),
      1 ≤ D ∧
      (D : ℝ) ≤ chainBondPrefactor R J Δ * ((L : ℝ) / ε) ^ chainBondExponent R J Δ ∧
      ‖qubitVec rc.toARState.eval‖ = 1 ∧
      ‖qubitVec rc.toARState.eval - Ω‖ ≤ ε ∧
      1 - ε ^ 2 ≤ fidelity (fun v => Ω v) rc.toARState.eval := by
  obtain ⟨D, mps, hD1, hDle, hnorm, herr, _⟩ :=
    gapped_1d_chain_polynomial_openMPS hJ hΔ hL h hh hhJ hΩ hgap hspan hε hε1
  have hnorm_sum : (∑ v : Fin L → Fin 2, ‖mps.eval v‖ ^ 2) = 1 := by
    have hsq := norm_qubitVec_sq mps.eval
    rw [hnorm, one_pow] at hsq
    exact hsq.symm
  obtain ⟨rc, hrc⟩ := exists_rightCanonical_of_openMPS mps hnorm_sum
  have hvec : qubitVec rc.toARState.eval = qubitVec mps.eval := by
    ext v; exact (rc.toARState_eval hL v).trans (hrc v)
  have hnorm' : ‖qubitVec rc.toARState.eval‖ = 1 := by rwa [hvec]
  have herr' : ‖qubitVec rc.toARState.eval - Ω‖ ≤ ε := by rwa [hvec]
  exact ⟨D, rc, hD1, hDle, hnorm', herr',
    fidelity_ge_one_sub_sq_of_unit_dist_le hΩ hnorm' herr'⟩

/-- **End-to-End 1D Gapped Ground State $\to$ Two-Hidden-Layer DBM**: every unique gapped ground
state of a finite-range qubit chain Hamiltonian (`L ≥ 1`) is approximated within `ε ∈ (0, 1]`
(and fidelity `≥ 1 - ε²`) by a two-hidden-layer `DeepBM L m₁ m₂` with `m₁ ≤ 32 L D²` hidden units
and the tight path-graph count `m₂ ≤ (L - 1) ⌈log₂ D⌉ + L` deep units. -/
theorem gapped_1d_chain_polynomial_dbm
    {R : ℕ} {J Δ : ℝ} (hJ : 0 ≤ J) (hΔ : 0 < Δ)
    {L : ℕ} (hL : 1 ≤ L) (h : ChainInteraction L 2 R)
    (hh : ∀ X, (h.term X).IsHermitian) (hhJ : ∀ X, ‖h.term X‖ ≤ J)
    {E₀ : ℝ} {Ω : EuclideanSpace ℂ (Fin L → Fin 2)}
    (hΩ : ‖Ω‖ = 1) (hgap : IsGapped h.hamiltonian E₀ Δ)
    (hspan : groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω})
    {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1) :
    ∃ (D m₁ m₂ : ℕ) (dbm : DeepBM L m₁ m₂),
      1 ≤ D ∧
      (D : ℝ) ≤ chainBondPrefactor R J Δ * ((L : ℝ) / ε) ^ chainBondExponent R J Δ ∧
      m₁ ≤ 32 * L * D ^ 2 ∧
      m₂ ≤ (L - 1) * Nat.clog 2 D + L ∧
      ‖qubitVec dbm.eval‖ = 1 ∧
      ‖qubitVec dbm.eval - Ω‖ ≤ ε ∧
      1 - ε ^ 2 ≤ fidelity (fun v => Ω v) dbm.eval := by
  obtain ⟨D, mps, hD1, hDle, hnorm, herr, _⟩ :=
    gapped_1d_chain_polynomial_openMPS hJ hΔ hL h hh hhJ hΩ hgap hspan hε hε1
  obtain ⟨m₁, m₂, dbm, hm₁, hm₂, heval⟩ := openMPS_to_dbm hL hD1 mps
  have hvec : qubitVec dbm.eval = qubitVec mps.eval := by
    ext v; exact heval v
  have hnorm' : ‖qubitVec dbm.eval‖ = 1 := by rwa [hvec]
  have herr' : ‖qubitVec dbm.eval - Ω‖ ≤ ε := by rwa [hvec]
  exact ⟨D, m₁, m₂, dbm, hD1, hDle, hm₁, hm₂, hnorm', herr',
    fidelity_ge_one_sub_sq_of_unit_dist_le hΩ hnorm' herr'⟩

/-- **End-to-End 1D Gapped Ground State $\to$ Explicit-Polynomial Parallel Softplus NQS
(`arXiv:2103.10293`)**: every unique gapped ground state of a finite-range qubit chain Hamiltonian
(`L ≥ 1`) is approximated within normalized `ℓ²` error `ε ∈ (0, 1]` (up to global phase, hence
fidelity `≥ 1 - ε²`) by a pure softplus feedforward layer `Layer (4 * (L * 2)) 2` with explicit
polynomial depth `O(L² log²(L / ε))` and explicit polynomial neuron count `poly(L, 1 / ε)`. -/
theorem gapped_1d_chain_softplus_nqs_parallel
    {R : ℕ} {J Δ : ℝ} (hJ : 0 ≤ J) (hΔ : 0 < Δ)
    {L : ℕ} (hL : 1 ≤ L) (h : ChainInteraction L 2 R)
    (hh : ∀ X, (h.term X).IsHermitian) (hhJ : ∀ X, ‖h.term X‖ ≤ J)
    {E₀ : ℝ} {Ω : EuclideanSpace ℂ (Fin L → Fin 2)}
    (hΩ : ‖Ω‖ = 1) (hgap : IsGapped h.hamiltonian E₀ Δ)
    (hspan : groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω})
    {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1) :
    ∃ (D : ℕ) (η : ℝ) (net : Layer (4 * (L * 2)) 2),
      1 ≤ D ∧ 0 < η ∧
      (D : ℝ) ≤ chainBondPrefactor R J Δ * ((L : ℝ) / (ε / 2)) ^ chainBondExponent R J Δ ∧
      net.IsSoftplus ∧
      (let K := softplusMPSLogScale L D (ε / 2)
       (net.depth : ℝ) ≤
         ((9 * (Nat.clog 2 L + 1) * (Nat.clog 2 (max 2 (D + 1)) + 1) *
             Nat.clog 2 (4 * max 2 (D + 1)) : ℕ) : ℝ) +
           (10 * K ^ 2 + 6 * K + 5) ∧
       (net.numNeurons : ℝ) ≤
         ((852 * L * (D + 1) ^ 3 : ℕ) : ℝ) +
           (360 * K ^ 2 + 84 * K + 2 * (Real.log (768 / ε) / Real.sqrt (ε / 192)) + 24)) ∧
      (let ψ : (Fin L → Fin 2) → ℂ := fun v =>
         let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
         Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))
       qubitVec ψ ≠ 0 ∧
       (∃ θ : ℝ,
         ‖((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
             Complex.exp ((θ : ℂ) * Complex.I) • Ω‖ ≤ ε) ∧
       1 - ε ^ 2 ≤ fidelity (fun v => Ω v) ψ) := by
  obtain ⟨D, mps, hD1, hDle, hΦ_norm, hΦ_err, _⟩ :=
    gapped_1d_chain_polynomial_openMPS hJ hΔ hL h hh hhJ hΩ hgap hspan
      (by linarith : 0 < ε / 2) (by linarith : ε / 2 ≤ 1)
  obtain ⟨η, net, hη, hsp, hdepth, hneur, hψ_ne, θ, hcomp⟩ :=
    unitOpenMPS_softplus_nqs_parallel hL hD1 mps hΦ_norm
      (by linarith : 0 < ε / 2) (by linarith : ε / 2 ≤ 1)
  have h768 : (384 : ℝ) / (ε / 2) = 768 / ε := by ring
  have h192 : (ε / 2) / 96 = ε / 192 := by ring
  rw [h768, h192] at hneur
  let ψ : (Fin L → Fin 2) → ℂ := fun v =>
    let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
    Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))
  have hphase : ‖Complex.exp ((θ : ℂ) * Complex.I)‖ = 1 := by simp [mul_comm]
  have hdist :
      ‖((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
          Complex.exp ((θ : ℂ) * Complex.I) • Ω‖ ≤ ε := by
    have hsplit :
        ((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ - Complex.exp ((θ : ℂ) * Complex.I) • Ω =
          (((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
            Complex.exp ((θ : ℂ) * Complex.I) • qubitVec mps.eval) +
          Complex.exp ((θ : ℂ) * Complex.I) • (qubitVec mps.eval - Ω) := by
      simp only [smul_sub]; abel
    rw [hsplit]
    have htri := norm_add_le
      (((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
        Complex.exp ((θ : ℂ) * Complex.I) • qubitVec mps.eval)
      (Complex.exp ((θ : ℂ) * Complex.I) • (qubitVec mps.eval - Ω))
    rw [norm_smul, hphase, one_mul] at htri
    linarith
  exact ⟨D, η, net, hD1, hη, hDle, hsp, ⟨hdepth, hneur⟩, hψ_ne, ⟨θ, hdist⟩,
    fidelity_ge_one_sub_sq_of_normalized_dist_le hΩ hψ_ne hdist⟩

/-- **End-to-End 1D Gapped Ground State $\to$ Explicit-Polynomial Sequential Softplus NQS
(`arXiv:2103.10293`)**: analogous explicit-polynomial compilation using the sequential MPS
contraction (`O(L * (D + 1)^2)` body neurons). -/
theorem gapped_1d_chain_softplus_nqs_sequential
    {R : ℕ} {J Δ : ℝ} (hJ : 0 ≤ J) (hΔ : 0 < Δ)
    {L : ℕ} (hL : 1 ≤ L) (h : ChainInteraction L 2 R)
    (hh : ∀ X, (h.term X).IsHermitian) (hhJ : ∀ X, ‖h.term X‖ ≤ J)
    {E₀ : ℝ} {Ω : EuclideanSpace ℂ (Fin L → Fin 2)}
    (hΩ : ‖Ω‖ = 1) (hgap : IsGapped h.hamiltonian E₀ Δ)
    (hspan : groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω})
    {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1) :
    ∃ (D : ℕ) (η : ℝ) (net : Layer (4 * (L * 2)) 2),
      1 ≤ D ∧ 0 < η ∧
      (D : ℝ) ≤ chainBondPrefactor R J Δ * ((L : ℝ) / (ε / 2)) ^ chainBondExponent R J Δ ∧
      net.IsSoftplus ∧
      (let K := softplusMPSLogScale L D (ε / 2)
       (net.depth : ℝ) ≤
         ((9 * L * (Nat.clog 2 (max 2 (D + 1)) + 1) *
             Nat.clog 2 (4 * max 2 (D + 1)) : ℕ) : ℝ) +
           (10 * K ^ 2 + 6 * K + 5) ∧
       (net.numNeurons : ℝ) ≤
         ((852 * L * (D + 1) ^ 2 : ℕ) : ℝ) +
           (360 * K ^ 2 + 84 * K + 2 * (Real.log (768 / ε) / Real.sqrt (ε / 192)) + 24)) ∧
      (let ψ : (Fin L → Fin 2) → ℂ := fun v =>
         let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
         Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))
       qubitVec ψ ≠ 0 ∧
       (∃ θ : ℝ,
         ‖((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
             Complex.exp ((θ : ℂ) * Complex.I) • Ω‖ ≤ ε) ∧
       1 - ε ^ 2 ≤ fidelity (fun v => Ω v) ψ) := by
  obtain ⟨D, mps, hD1, hDle, hΦ_norm, hΦ_err, _⟩ :=
    gapped_1d_chain_polynomial_openMPS hJ hΔ hL h hh hhJ hΩ hgap hspan
      (by linarith : 0 < ε / 2) (by linarith : ε / 2 ≤ 1)
  obtain ⟨η, net, hη, hsp, hdepth, hneur, hψ_ne, θ, hcomp⟩ :=
    unitOpenMPS_softplus_nqs_sequential hL hD1 mps hΦ_norm
      (by linarith : 0 < ε / 2) (by linarith : ε / 2 ≤ 1)
  have h768 : (384 : ℝ) / (ε / 2) = 768 / ε := by ring
  have h192 : (ε / 2) / 96 = ε / 192 := by ring
  rw [h768, h192] at hneur
  let ψ : (Fin L → Fin 2) → ℂ := fun v =>
    let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
    Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))
  have hphase : ‖Complex.exp ((θ : ℂ) * Complex.I)‖ = 1 := by simp [mul_comm]
  have hdist :
      ‖((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
          Complex.exp ((θ : ℂ) * Complex.I) • Ω‖ ≤ ε := by
    have hsplit :
        ((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ - Complex.exp ((θ : ℂ) * Complex.I) • Ω =
          (((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
            Complex.exp ((θ : ℂ) * Complex.I) • qubitVec mps.eval) +
          Complex.exp ((θ : ℂ) * Complex.I) • (qubitVec mps.eval - Ω) := by
      simp only [smul_sub]; abel
    rw [hsplit]
    have htri := norm_add_le
      (((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
        Complex.exp ((θ : ℂ) * Complex.I) • qubitVec mps.eval)
      (Complex.exp ((θ : ℂ) * Complex.I) • (qubitVec mps.eval - Ω))
    rw [norm_smul, hphase, one_mul] at htri
    linarith
  exact ⟨D, η, net, hD1, hη, hDle, hsp, ⟨hdepth, hneur⟩, hψ_ne, ⟨θ, hdist⟩,
    fidelity_ge_one_sub_sq_of_normalized_dist_le hΩ hψ_ne hdist⟩

end NTC
end RigorousNN
