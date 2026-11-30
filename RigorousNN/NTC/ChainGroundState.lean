/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import TNLean.MPS.AreaLaw.Approximation.MPSApproximation
import RigorousNN.DBM.TensorNetworks
import RigorousNN.Autoregressive.MPSReLU
import RigorousNN.NTC.TensorContraction

/-!
# End-to-End Neural Quantum State Approximations for 1D Gapped Ground States

Connects TNLean's unconditional 1D area law and polynomial-bond MPS approximation
(`TNLean.MPS.AreaLaw.exists_isOpenMPS_norm_sub_le_of_error_rpow`) directly to four neural
quantum state families in RigorousNN — end-to-end in Lean with zero external hypotheses:

1. **TNLean `IsOpenMPS` $\to$ `RigorousNN.Autoregressive.OpenMPS`** (`obcChainTensor_to_openMPS`,
   `isOpenMPS_to_openMPS`): exact zero-padded conversion preserving amplitudes identically.
2. **Exact `OpenMPS` $\to$ Two-Hidden-Layer DBM** (`openMPS_to_dbm`): compiles any site-dependent
   open-boundary MPS of bond dimension `D ≥ 1` into a `DeepBM` via `factorGraph_to_dbm` with
   `m₁ ≤ 32 * L * D^2` hidden units and `m₂ ≤ (L + 1) * Nat.clog 2 D + L` deep units.
3. **Rank-1 nonvanishing shift** (`openMPSAddConst`, `openMPS_exists_nonvanishing_shift`):
   perturbs any `OpenMPS L D` by a tiny constant amplitude within `OpenMPS L (D + 1)` to ensure
   strictly nonzero real and imaginary parts everywhere on `{0, 1}^L`.
4. **End-to-end 1D gapped local Hamiltonian ground-state theorems**:
   * `gapped_1d_chain_polynomial_openMPS`: polynomial-bond `OpenMPS` approximation.
   * `gapped_1d_chain_polynomial_relu`: polynomial-width, depth-`L` native ReLU FNN (`Layer L 1`).
   * `gapped_1d_chain_polynomial_tensorialRNN`: polynomial-hidden-dimension `LinearTensorialRNN`.
   * `gapped_1d_chain_polynomial_dbm`: polynomial-size two-hidden-layer `DeepBM`.
   * `gapped_1d_chain_softplus_nqs_parallel` & `gapped_1d_chain_softplus_nqs_sequential`:
     pure softplus NQS (`Layer (4 * (L * 2)) 2`) via Sharir–Shashua–Carleo (2022), achieving
     normalized `ℓ²` error `≤ ε` up to a global phase.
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

/-- **Exact Open-Boundary MPS to Two-Hidden-Layer DBM**: every open-boundary MPS on `n ≥ 1`
qubits of bond dimension `D ≥ 1` is realized identically by a `DeepBM` with at most
`32 * n * D ^ 2` hidden units and `(n + 1) * Nat.clog 2 D + n` deep units. -/
theorem openMPS_to_dbm {n D : ℕ} (hn : 1 ≤ n) (hD : 1 ≤ D) (mps : OpenMPS n D) :
    ∃ (m₁ m₂ : ℕ) (dbm : DeepBM n m₁ m₂),
      m₁ ≤ 32 * n * D ^ 2 ∧
      m₂ ≤ (n + 1) * Nat.clog 2 D + n ∧
      ∀ v : Fin n → Fin 2, dbm.eval v = mps.eval v := by
  let k : ℕ := Nat.clog 2 D
  have hDk : D ≤ 2 ^ k := Nat.le_pow_clog (by norm_num : 1 < 2) D
  let eBits : (Fin k → Fin 2) ≃ Fin (2 ^ k) := finFunctionFinEquiv
  let eLat : Fin (n + 1) × Fin k ≃ Fin ((n + 1) * k) := finProdFinEquiv
  let c : Fin n → ℕ := fun _ => (k + k) + 1
  let port : (i : Fin n) → Fin ((k + k) + 1) → Fin n ⊕ Fin ((n + 1) * k) := fun i =>
    Fin.cons (Sum.inl i)
      (Fin.addCases (motive := fun _ => Fin n ⊕ Fin ((n + 1) * k))
        (fun r => Sum.inr (eLat (i.castSucc, r)))
        (fun r => Sum.inr (eLat (i.succ, r))))
  let siteFactor : Fin n → Fin 2 → Fin D → Fin D → ℂ := fun i s a b =>
    (if i.val = 0 then mps.leftVec a else 1) *
      mps.tensors i s a b *
      (if i.val + 1 = n then mps.rightVec b else 1)
  let T : (i : Fin n) → (Fin ((k + k) + 1) → Fin 2) → ℂ := fun i x =>
    let s := x 0
    let a := (eBits (fun r => x (Fin.castAdd k r).succ)).val
    let b := (eBits (fun r => x (Fin.natAdd k r).succ)).val
    if ha : a < D then if hb : b < D then siteFactor i s ⟨a, ha⟩ ⟨b, hb⟩ else 0 else 0
  rcases factorGraph_to_dbm c port T with ⟨dbm, hdbm⟩
  have hH : (∑ u : Fin n, 4 * 2 ^ (c u)) = 8 * n * (2 ^ k) ^ 2 := by
    simp only [c, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
    rw [pow_succ, pow_add]; ring
  have hm₁ : ∑ u : Fin n, 4 * 2 ^ (c u) ≤ 32 * n * D ^ 2 := by
    rw [hH]
    have h2k : 2 ^ k ≤ 2 * D := pow_clog_two_le_two_mul hD
    have hsq : (2 ^ k) ^ 2 ≤ 4 * D ^ 2 := by
      calc (2 ^ k) ^ 2 ≤ (2 * D) ^ 2 := Nat.pow_le_pow_left h2k 2
        _ = 4 * D ^ 2 := by ring
    calc 8 * n * (2 ^ k) ^ 2 ≤ 8 * n * (4 * D ^ 2) := Nat.mul_le_mul_left _ hsq
      _ = 32 * n * D ^ 2 := by ring
  refine ⟨∑ u : Fin n, 4 * 2 ^ (c u), (n + 1) * k + n, dbm, hm₁, le_rfl, fun v => ?_⟩
  rw [hdbm v, openMPS_eval_eq_sum]
  let eAll : (Fin (n + 1) → Fin (2 ^ k)) ≃ (Fin ((n + 1) * k) → Fin 2) :=
    (Equiv.piCongrRight fun _ => eBits.symm).trans
      (((Equiv.curry (Fin (n + 1)) (Fin k) (Fin 2)).symm).trans
        (Equiv.arrowCongr eLat (Equiv.refl (Fin 2))))
  rw [← Fintype.sum_equiv eAll _ _ (fun _ => rfl)]
  have hprod_eq : ∀ α : Fin (n + 1) → Fin (2 ^ k),
      (∏ i : Fin n, T i (fun p => Sum.elim v (eAll α) (port i p))) =
      if h : ∀ j : Fin (n + 1), (α j).val < D then
        ∏ i : Fin n, siteFactor i (v i) ⟨(α i.castSucc).val, h i.castSucc⟩
          ⟨(α i.succ).val, h i.succ⟩
      else 0 := by
    intro α
    have hterm : ∀ i : Fin n,
        T i (fun p => Sum.elim v (eAll α) (port i p)) =
          if ha : (α i.castSucc).val < D then
            if hb : (α i.succ).val < D then
              siteFactor i (v i) ⟨(α i.castSucc).val, ha⟩ ⟨(α i.succ).val, hb⟩
            else 0
          else 0 := by
      intro i
      dsimp only [T]
      have h0 : Sum.elim v (eAll α) (port i 0) = v i := by simp [port]
      have h1 : (fun r : Fin k => Sum.elim v (eAll α) (port i (Fin.castAdd k r).succ)) =
          eBits.symm (α i.castSucc) := by
        funext r
        simp [port, eAll]
      have h2 : (fun r : Fin k => Sum.elim v (eAll α) (port i (Fin.natAdd k r).succ)) =
          eBits.symm (α i.succ) := by
        funext r
        simp only [port, Fin.cons_succ, Fin.addCases_right, Sum.elim_inr, eAll]
        simp
      rw [h0, h1, h2, Equiv.apply_symm_apply, Equiv.apply_symm_apply]
    rw [Finset.prod_congr rfl (fun i _ => hterm i)]
    by_cases h : ∀ j : Fin (n + 1), (α j).val < D
    · rw [dite_eq_left h]
      refine Finset.prod_congr rfl fun i _ => ?_
      rw [dite_eq_left (h i.castSucc), dite_eq_left (h i.succ)]
    · rw [dite_eq_right h]
      push Not at h
      obtain ⟨j, hj⟩ := h
      by_cases hj0 : j.val < n
      · let i : Fin n := ⟨j.val, hj0⟩
        have hi : i.castSucc = j := by ext; rfl
        refine Finset.prod_eq_zero (Finset.mem_univ i) ?_
        rw [hi, dite_eq_right (by omega)]
      · let i : Fin n := ⟨n - 1, by omega⟩
        have hi : i.succ = j := by ext; simp [i]; omega
        refine Finset.prod_eq_zero (Finset.mem_univ i) ?_
        rw [hi]
        by_cases ha : (α i.castSucc).val < D
        · rw [dite_eq_left ha, dite_eq_right (by omega)]
        · rw [dite_eq_right ha]
  rw [Finset.sum_congr rfl (fun α _ => hprod_eq α)]
  have hsite_prod : ∀ α : Fin (n + 1) → Fin D,
      (∏ i : Fin n, siteFactor i (v i) (α i.castSucc) (α i.succ)) =
        mps.leftVec (α 0) *
          (∏ i : Fin n, mps.tensors i (v i) (α i.castSucc) (α i.succ)) *
          mps.rightVec (α (Fin.last n)) := by
    intro α
    simp only [siteFactor, Finset.prod_mul_distrib]
    have hL : (∏ i : Fin n, if i.val = 0 then mps.leftVec (α i.castSucc) else 1) =
        mps.leftVec (α 0) := by
      rw [Finset.prod_eq_single (⟨0, hn⟩ : Fin n)]
      · simp
      · intro b _ hb
        have : b.val ≠ 0 := fun h0 => hb (Fin.ext h0)
        simp [this]
      · intro h; exact absurd (Finset.mem_univ _) h
    have hR : (∏ i : Fin n, if i.val + 1 = n then mps.rightVec (α i.succ) else 1) =
        mps.rightVec (α (Fin.last n)) := by
      rw [Finset.prod_eq_single (⟨n - 1, by omega⟩ : Fin n)]
      · have h1 : n - 1 + 1 = n := by omega
        have h2 : (⟨n - 1, by omega⟩ : Fin n).succ = Fin.last n := by ext; simp; omega
        simp [h1, h2]
      · intro b _ hb
        have hblt : b.val < n := b.isLt
        have : b.val + 1 ≠ n := fun h1 => hb (Fin.ext (by dsimp; omega))
        simp [this]
      · intro h; exact absurd (Finset.mem_univ _) h
    rw [hL, hR]
  let lift : (Fin (n + 1) → Fin D) → (Fin (n + 1) → Fin (2 ^ k)) :=
    fun β j => ⟨(β j).val, lt_of_lt_of_le (β j).isLt hDk⟩
  rw [← Finset.sum_subset (Finset.filter_subset
      (fun α : Fin (n + 1) → Fin (2 ^ k) => ∀ j : Fin (n + 1), (α j).val < D) Finset.univ)
      (fun α _ hα => by
        have hnot : ¬ ∀ j : Fin (n + 1), (α j).val < D := by
          simpa [Finset.mem_filter] using hα
        exact dite_eq_right hnot)]
  refine (Finset.sum_bij'
    (fun β _ => lift β)
    (fun α hα => fun j => ⟨(α j).val, (Finset.mem_filter.mp hα).2 j⟩)
    (s := Finset.univ)
    (t := Finset.univ.filter (fun α : Fin (n + 1) → Fin (2 ^ k) =>
      ∀ j : Fin (n + 1), (α j).val < D))
    ?_ ?_ ?_ ?_ ?_).symm
  · intro β _; exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, fun j => (β j).isLt⟩
  · intro _ _; exact Finset.mem_univ _
  · intro β _; funext j; ext; simp [lift]
  · intro α hα; funext j; ext; rfl
  · intro β _
    have hlt : ∀ j : Fin (n + 1), (lift β j).val < D := fun j => (β j).isLt
    rw [dite_eq_left hlt]
    exact (hsite_prod β).symm

/-! ### Part 3: Rank-1 Nonvanishing Shift and Fidelity-to-Distance Lemma -/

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

/-- Helper: any finite set of reals misses some point in `(0, r)` when `0 < r`. -/
private lemma exists_mem_Ioo_not_mem_finset {r : ℝ} (hr : 0 < r) (S : Finset ℝ) :
    ∃ t ∈ Set.Ioo (0 : ℝ) r, t ∉ (S : Set ℝ) := by
  have hinf : (Set.Ioo (0 : ℝ) r).Infinite := Set.Ioo_infinite hr
  have hne : (Set.Ioo (0 : ℝ) r \ (S : Set ℝ)).Nonempty :=
    (hinf.sdiff S.finite_toSet).nonempty
  obtain ⟨t, ht1, ht2⟩ := hne
  exact ⟨t, ht1, ht2⟩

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

/-- Any `OpenMPS n D` can be perturbed within `ℓ²` distance `δ > 0` by an `OpenMPS n (D + 1)`
whose real and imaginary parts are uniformly bounded away from zero by some `fMin > 0`. -/
theorem openMPS_exists_nonvanishing_shift {n D : ℕ} (mps : OpenMPS n D)
    {δ : ℝ} (hδ : 0 < δ) :
    ∃ (mps' : OpenMPS n (D + 1)) (fMin : ℝ),
      0 < fMin ∧
      ‖qubitVec mps'.eval - qubitVec mps.eval‖ ≤ δ ∧
      ∀ v : Fin n → Fin 2, fMin ≤ |(mps'.eval v).re| ∧ fMin ≤ |(mps'.eval v).im| := by
  classical
  let r : ℝ := δ / (2 * Real.sqrt ((2 : ℝ) ^ n))
  have hr : 0 < r := by positivity
  let Sre : Finset ℝ := Finset.univ.image (fun v : Fin n → Fin 2 => -(mps.eval v).re)
  let Sim : Finset ℝ := Finset.univ.image (fun v : Fin n → Fin 2 => -(mps.eval v).im)
  obtain ⟨δr, hδr_Ioo, hδr_not⟩ := exists_mem_Ioo_not_mem_finset hr Sre
  obtain ⟨δi, hδi_Ioo, hδi_not⟩ := exists_mem_Ioo_not_mem_finset hr Sim
  let c : ℂ := (δr : ℂ) + Complex.I * (δi : ℂ)
  let mps' : OpenMPS n (D + 1) := openMPSAddConst mps c
  have hne : ∀ v : Fin n → Fin 2, (mps'.eval v).re ≠ 0 ∧ (mps'.eval v).im ≠ 0 := by
    intro v
    have hev : mps'.eval v = mps.eval v + c := openMPSAddConst_eval mps c v
    constructor
    · intro h0
      have : (mps.eval v).re + δr = 0 := by simpa [hev, c] using h0
      have hmem : δr ∈ (Sre : Set ℝ) := by
        simp only [Sre, Finset.coe_image, Finset.coe_univ, Set.image_univ, Set.mem_range]
        exact ⟨v, by linarith⟩
      exact hδr_not hmem
    · intro h0
      have : (mps.eval v).im + δi = 0 := by simpa [hev, c] using h0
      have hmem : δi ∈ (Sim : Set ℝ) := by
        simp only [Sim, Finset.coe_image, Finset.coe_univ, Set.image_univ, Set.mem_range]
        exact ⟨v, by linarith⟩
      exact hδi_not hmem
  let fMin : ℝ :=
    Finset.univ.inf' Finset.univ_nonempty
      (fun v : Fin n → Fin 2 => min |(mps'.eval v).re| |(mps'.eval v).im|)
  have hfMin_pos : 0 < fMin := by
    rw [Finset.lt_inf'_iff]
    intro v _
    exact lt_min (abs_pos.mpr (hne v).1) (abs_pos.mpr (hne v).2)
  have hnorm_c : ‖c‖ ≤ 2 * r := by
    calc ‖c‖ ≤ |c.re| + |c.im| := Complex.norm_le_abs_re_add_abs_im c
      _ = |δr| + |δi| := by simp [c]
      _ = δr + δi := by rw [abs_of_pos hδr_Ioo.1, abs_of_pos hδi_Ioo.1]
      _ ≤ 2 * r := by linarith [hδr_Ioo.2, hδi_Ioo.2]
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
  refine ⟨mps', fMin, hfMin_pos, hdist, fun v => ?_⟩
  have hle : fMin ≤ min |(mps'.eval v).re| |(mps'.eval v).im| :=
    Finset.inf'_le _ (Finset.mem_univ v)
  exact ⟨hle.trans (min_le_left _ _), hle.trans (min_le_right _ _)⟩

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
`ε ∈ (0, 1]` by a normalized `OpenMPS L D` with polynomial bond dimension
`D ≤ C(R, J, Δ) * (L / ε) ^ c(R, J, Δ)`. -/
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
      ‖qubitVec mps.eval - Ω‖ ≤ ε := by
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
  refine ⟨max 1 D₀, mps, le_max_left 1 D₀, hD_le, ?_, ?_⟩
  · rwa [hvec]
  · rwa [hvec]

/-- **End-to-End 1D Gapped Ground State $\to$ Deep ReLU FNN**: every unique gapped ground state of
a finite-range qubit chain Hamiltonian (`L ≥ 1`) is approximated within `ε ∈ (0, 1]` by a pair of
native depth-`L` ReLU MLPs (`Layer L 1`) of polynomial width `≤ L + 4 D`. -/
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
      ‖qubitVec (fun v =>
          ((netRe.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ) +
            Complex.I * ((netIm.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ)) - Ω‖ ≤ ε := by
  obtain ⟨r, rfl⟩ : ∃ r, L = r + 1 := ⟨L - 1, by omega⟩
  obtain ⟨D, mps, hD1, hDle, _, herr⟩ :=
    gapped_1d_chain_polynomial_openMPS hJ hΔ hL h hh hhJ hΩ hgap hspan hε hε1
  obtain ⟨netRe, netIm, ⟨hR1, hR2, hR3⟩, ⟨hI1, hI2, hI3⟩, heval⟩ := openMPS_exact_relu mps
  have hvec :
      qubitVec (fun v : Fin (r + 1) → Fin 2 =>
        ((netRe.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ) +
          Complex.I * ((netIm.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ)) =
        qubitVec mps.eval := by
    ext v
    have hv := heval v
    change ((netRe.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ) +
        Complex.I * ((netIm.eval (fun i => ((v i : ℕ) : ℝ)) 0 : ℝ) : ℂ) = mps.eval v
    rw [hv.1, hv.2, mul_comm Complex.I, Complex.re_add_im]
  refine ⟨D, netRe, netIm, hD1, hDle, hR1, hR2, by omega, hI1, hI2, by omega, ?_⟩
  rwa [hvec]

/-- **End-to-End 1D Gapped Ground State $\to$ 1D Linear Tensorial RNN**: every unique gapped
ground state of a finite-range qubit chain Hamiltonian (`L ≥ 1`) is approximated within
`ε ∈ (0, 1]` by a `LinearTensorialRNN L D` of polynomial hidden dimension
`D ≤ C(R, J, Δ) * (L / ε) ^ c(R, J, Δ)`. -/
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
      ‖qubitVec rnn.eval - Ω‖ ≤ ε := by
  obtain ⟨D, mps, hD1, hDle, hnorm, herr⟩ :=
    gapped_1d_chain_polynomial_openMPS hJ hΔ hL h hh hhJ hΩ hgap hspan hε hε1
  let rnn : LinearTensorialRNN L D := openMPSLinearRNNEquiv L D mps
  have hvec : qubitVec rnn.eval = qubitVec mps.eval := by
    ext v; exact openMPSLinearRNNEquiv_eval mps v
  refine ⟨D, rnn, hD1, hDle, ?_, ?_⟩
  · rwa [hvec]
  · rwa [hvec]

/-- **End-to-End 1D Gapped Ground State $\to$ Two-Hidden-Layer DBM**: every unique gapped ground
state of a finite-range qubit chain Hamiltonian (`L ≥ 1`) is approximated within `ε ∈ (0, 1]` by
a two-hidden-layer `DeepBM L m₁ m₂` with polynomial hidden and deep neuron counts. -/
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
      m₂ ≤ (L + 1) * Nat.clog 2 D + L ∧
      ‖qubitVec dbm.eval‖ = 1 ∧
      ‖qubitVec dbm.eval - Ω‖ ≤ ε := by
  obtain ⟨D, mps, hD1, hDle, hnorm, herr⟩ :=
    gapped_1d_chain_polynomial_openMPS hJ hΔ hL h hh hhJ hΩ hgap hspan hε hε1
  obtain ⟨m₁, m₂, dbm, hm₁, hm₂, heval⟩ := openMPS_to_dbm hL hD1 mps
  have hvec : qubitVec dbm.eval = qubitVec mps.eval := by
    ext v; exact heval v
  refine ⟨D, m₁, m₂, dbm, hD1, hDle, hm₁, hm₂, ?_, ?_⟩
  · rwa [hvec]
  · rwa [hvec]

/-- Combine `OpenMPS` approximation, rank-1 nonvanishing shift, and any softplus NQS compiler
achieving fidelity `≥ 1 - (ε / 6)^2` into a normalized `ℓ²` ground-state bound `≤ ε`. -/
private lemma softplus_nqs_error_combine {L : ℕ}
    {Ω : EuclideanSpace ℂ (Fin L → Fin 2)}
    {Φ Φ' ψ : (Fin L → Fin 2) → ℂ} {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hΦ_norm : ‖qubitVec Φ‖ = 1)
    (hΦ_err : ‖qubitVec Φ - Ω‖ ≤ ε / 3)
    (hshift : ‖qubitVec Φ' - qubitVec Φ‖ ≤ ε / 6)
    (hψ_ne : qubitVec ψ ≠ 0)
    (hfid : 1 - (ε / 6) ^ 2 ≤ fidelity Φ' ψ) :
    ∃ θ : ℝ,
      ‖((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
          Complex.exp ((θ : ℂ) * Complex.I) • Ω‖ ≤ ε := by
  have hΦ'_norm_ge : 5 / 6 ≤ ‖qubitVec Φ'‖ := by
    have htri := norm_sub_norm_le (qubitVec Φ) (qubitVec Φ')
    rw [norm_sub_rev] at htri
    linarith
  have hΦ'_ne : qubitVec Φ' ≠ 0 := norm_ne_zero_iff.mp (by linarith)
  have hΦ'_pos : 0 < ‖qubitVec Φ'‖ := norm_pos_iff.mpr hΦ'_ne
  obtain ⟨θ, hrot⟩ := normalized_dist_le_of_fidelity hΦ'_ne hψ_ne (by linarith) hfid
  have hunit_diff :
      ‖((‖qubitVec Φ'‖⁻¹ : ℝ) : ℂ) • qubitVec Φ' - qubitVec Φ‖ ≤ ε / 3 := by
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
  have hphase : ‖Complex.exp ((θ : ℂ) * Complex.I)‖ = 1 := by
    simp [mul_comm]
  refine ⟨θ, ?_⟩
  have hrew :
      ((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ - Complex.exp ((θ : ℂ) * Complex.I) • Ω =
        (((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
          Complex.exp ((θ : ℂ) * Complex.I) •
            (((‖qubitVec Φ'‖⁻¹ : ℝ) : ℂ) • qubitVec Φ')) +
        Complex.exp ((θ : ℂ) * Complex.I) •
          ((((‖qubitVec Φ'‖⁻¹ : ℝ) : ℂ) • qubitVec Φ' - qubitVec Φ) +
            (qubitVec Φ - Ω)) := by
    simp only [smul_add, smul_sub]; abel
  rw [hrew]
  have htri1 := norm_add_le
    (((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
      Complex.exp ((θ : ℂ) * Complex.I) • (((‖qubitVec Φ'‖⁻¹ : ℝ) : ℂ) • qubitVec Φ'))
    (Complex.exp ((θ : ℂ) * Complex.I) •
      ((((‖qubitVec Φ'‖⁻¹ : ℝ) : ℂ) • qubitVec Φ' - qubitVec Φ) + (qubitVec Φ - Ω)))
  have htri2 := norm_add_le
    (((‖qubitVec Φ'‖⁻¹ : ℝ) : ℂ) • qubitVec Φ' - qubitVec Φ) (qubitVec Φ - Ω)
  rw [norm_smul, hphase, one_mul] at htri1
  linarith

/-- **End-to-End 1D Gapped Ground State $\to$ Parallel Log-Depth Softplus NQS
(`arXiv:2103.10293`)**: every unique gapped ground state of a finite-range qubit chain Hamiltonian
(`L ≥ 1`) is approximated within normalized `ℓ²` error `ε ∈ (0, 1]` (up to global phase) by a
pure softplus feedforward layer `Layer (4 * (L * 2)) 2` compiled from the balanced parallel MPS
contraction of bond dimension `χ = D + 1 ≤ poly(L / ε)`. -/
theorem gapped_1d_chain_softplus_nqs_parallel
    {R : ℕ} {J Δ : ℝ} (hJ : 0 ≤ J) (hΔ : 0 < Δ)
    {L : ℕ} (hL : 1 ≤ L) (h : ChainInteraction L 2 R)
    (hh : ∀ X, (h.term X).IsHermitian) (hhJ : ∀ X, ‖h.term X‖ ≤ J)
    {E₀ : ℝ} {Ω : EuclideanSpace ℂ (Fin L → Fin 2)}
    (hΩ : ‖Ω‖ = 1) (hgap : IsGapped h.hamiltonian E₀ Δ)
    (hspan : groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω})
    {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1) :
    ∃ (D : ℕ) (fMin B η : ℝ) (net : Layer (4 * (L * 2)) 2),
      1 ≤ D ∧ 0 < fMin ∧ 0 < η ∧
      (D : ℝ) ≤ chainBondPrefactor R J Δ * ((L : ℝ) / (ε / 3)) ^ chainBondExponent R J Δ ∧
      net.IsSoftplus ∧
      (let Q := 24 * (B + 1) / (fMin * (ε / 6))
       let K := Real.log (12 * Q) / Real.log 2 + 1
       (net.depth : ℝ) ≤
         ((9 * (Nat.clog 2 L + 1) * (Nat.clog 2 (max 2 (D + 1)) + 1) *
             Nat.clog 2 (4 * max 2 (D + 1)) : ℕ) : ℝ) +
           (10 * K ^ 2 + 6 * K + 5) ∧
       (net.numNeurons : ℝ) ≤
         ((852 * L * (D + 1) ^ 3 : ℕ) : ℝ) +
           (360 * K ^ 2 + 84 * K + 2 * (Real.log (96 / (ε / 6)) / Real.sqrt ((ε / 6) / 24)) +
             24)) ∧
      (let ψ : (Fin L → Fin 2) → ℂ := fun v =>
         let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
         Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))
       qubitVec ψ ≠ 0 ∧
       ∃ θ : ℝ,
         ‖((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
             Complex.exp ((θ : ℂ) * Complex.I) • Ω‖ ≤ ε) := by
  classical
  obtain ⟨D, mps, hD1, hDle, hΦ_norm, hΦ_err⟩ :=
    gapped_1d_chain_polynomial_openMPS hJ hΔ hL h hh hhJ hΩ hgap hspan
      (by linarith : 0 < ε / 3) (by linarith : ε / 3 ≤ 1)
  obtain ⟨mps', fMin, hfMin, hshift, hgap_mps⟩ :=
    openMPS_exists_nonvanishing_shift mps (by linarith : 0 < ε / 6)
  have hχ : 1 ≤ D + 1 := by omega
  obtain ⟨η, net, hη, hsp, hdepth, hneur, _hlog, hfid⟩ :=
    mps_parallel_log_depth_softplus_nqs hL hχ mps' hfMin
      (by linarith : 0 < ε / 6) (by linarith : ε / 6 ≤ 1) hgap_mps
  let B := splitComplexOutBound (mpsParCircuit hL mps') fMin (Finset.univ.image mpsOneHot)
  let ψ : (Fin L → Fin 2) → ℂ := fun v =>
    let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
    Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))
  have hψ_ne : qubitVec ψ ≠ 0 := by
    intro h0
    have hv0 : ψ (fun _ => 0) = 0 := congrArg (fun f => f (fun _ => 0)) h0
    exact Complex.exp_ne_zero _ hv0
  obtain ⟨θ, hdist⟩ :=
    softplus_nqs_error_combine hε hε1 hΦ_norm hΦ_err hshift hψ_ne hfid
  exact ⟨D, fMin, B, η, net, hD1, hfMin, hη, hDle, hsp, ⟨hdepth, hneur⟩, hψ_ne, θ, hdist⟩

/-- **End-to-End 1D Gapped Ground State $\to$ Sequential Softplus NQS (`arXiv:2103.10293`)**:
analogous end-to-end compilation using the sequential MPS contraction (`O(L * D^2)` neurons). -/
theorem gapped_1d_chain_softplus_nqs_sequential
    {R : ℕ} {J Δ : ℝ} (hJ : 0 ≤ J) (hΔ : 0 < Δ)
    {L : ℕ} (hL : 1 ≤ L) (h : ChainInteraction L 2 R)
    (hh : ∀ X, (h.term X).IsHermitian) (hhJ : ∀ X, ‖h.term X‖ ≤ J)
    {E₀ : ℝ} {Ω : EuclideanSpace ℂ (Fin L → Fin 2)}
    (hΩ : ‖Ω‖ = 1) (hgap : IsGapped h.hamiltonian E₀ Δ)
    (hspan : groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω})
    {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1) :
    ∃ (D : ℕ) (fMin B η : ℝ) (net : Layer (4 * (L * 2)) 2),
      1 ≤ D ∧ 0 < fMin ∧ 0 < η ∧
      (D : ℝ) ≤ chainBondPrefactor R J Δ * ((L : ℝ) / (ε / 3)) ^ chainBondExponent R J Δ ∧
      net.IsSoftplus ∧
      (let Q := 24 * (B + 1) / (fMin * (ε / 6))
       let K := Real.log (12 * Q) / Real.log 2 + 1
       (net.depth : ℝ) ≤
         ((9 * L * (Nat.clog 2 (max 2 (D + 1)) + 1) *
             Nat.clog 2 (4 * max 2 (D + 1)) : ℕ) : ℝ) +
           (10 * K ^ 2 + 6 * K + 5) ∧
       (net.numNeurons : ℝ) ≤
         ((852 * L * (D + 1) ^ 2 : ℕ) : ℝ) +
           (360 * K ^ 2 + 84 * K + 2 * (Real.log (96 / (ε / 6)) / Real.sqrt ((ε / 6) / 24)) +
             24)) ∧
      (let ψ : (Fin L → Fin 2) → ℂ := fun v =>
         let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
         Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))
       qubitVec ψ ≠ 0 ∧
       ∃ θ : ℝ,
         ‖((‖qubitVec ψ‖⁻¹ : ℝ) : ℂ) • qubitVec ψ -
             Complex.exp ((θ : ℂ) * Complex.I) • Ω‖ ≤ ε) := by
  classical
  obtain ⟨D, mps, hD1, hDle, hΦ_norm, hΦ_err⟩ :=
    gapped_1d_chain_polynomial_openMPS hJ hΔ hL h hh hhJ hΩ hgap hspan
      (by linarith : 0 < ε / 3) (by linarith : ε / 3 ≤ 1)
  obtain ⟨mps', fMin, hfMin, hshift, hgap_mps⟩ :=
    openMPS_exists_nonvanishing_shift mps (by linarith : 0 < ε / 6)
  have hχ : 1 ≤ D + 1 := by omega
  obtain ⟨η, net, hη, hsp, hdepth, hneur, _hlog, hfid⟩ :=
    mps_sequential_softplus_nqs hL hχ mps' hfMin
      (by linarith : 0 < ε / 6) (by linarith : ε / 6 ≤ 1) hgap_mps
  let B := splitComplexOutBound (mpsSeqCircuit hL mps') fMin (Finset.univ.image mpsOneHot)
  let ψ : (Fin L → Fin 2) → ℂ := fun v =>
    let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
    Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))
  have hψ_ne : qubitVec ψ ≠ 0 := by
    intro h0
    have hv0 : ψ (fun _ => 0) = 0 := congrArg (fun f => f (fun _ => 0)) h0
    exact Complex.exp_ne_zero _ hv0
  obtain ⟨θ, hdist⟩ :=
    softplus_nqs_error_combine hε hε1 hΦ_norm hΦ_err hshift hψ_ne hfid
  exact ⟨D, fMin, B, η, net, hD1, hfMin, hη, hDle, hsp, ⟨hdepth, hneur⟩, hψ_ne, θ, hdist⟩

end NTC
end RigorousNN
