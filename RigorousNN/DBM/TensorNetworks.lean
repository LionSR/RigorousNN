/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Data.Fintype.Fin
import Mathlib.Data.Fintype.Sigma
import Mathlib.Data.Nat.Log
import QICLean.Algebra.Matrix.MatrixCyclicPathSum
import TNLean.MPS.Tensor.Words.CyclicTrace
import TNLean.PEPS.Tensor.Network.Defs
import RigorousNN.DBM.Gadgets

/-!
# Exact DBM Representations of Matrix Product States and PEPS

Following Gao & Duan (Nat. Commun. 2017, `arXiv:1701.05039`, Theorem 3), this
file proves a reusable factor-graph-to-DBM theorem (`factorGraph_to_dbm`) using
the exact Walsh--RBM local-tensor gadgets of `RigorousNN.DBM.Gadgets`, and
specializes it directly to:

* `matrixProductTrace_to_dbm` — the trace of an ordered product of `L ≥ 1` site-dependent
  matrices, each reading one qubit. Matrix product states and the strings of a
  string-bond state are the instances.
* `mps_to_dbm` — every translation-invariant MPS (`TNLean.MPS.Tensor.Defs`,
  `MPTensor.mpv`) on `n ≥ 1` qubits with bond dimension `D ≤ 2^k` is realized
  identically by a two-hidden-layer DBM with `8 * n * (2^k)^2` hidden units and
  `n * (k + 1)` deep units.
* `peps_to_dbm` — every finite-graph PEPS (`TNLean.PEPS.Tensor.Network.Defs`,
  `TNLean.PEPS.stateCoeff`) on `Fin n` with bond dimensions `≤ 2^k` and maximum
  degree `dMax` is realized identically by a two-hidden-layer DBM with at most
  `8 * n * (2^k)^dMax` hidden units and `|E| * k + n` deep units.
-/

open scoped BigOperators

namespace RigorousNN
namespace DBM

open RigorousNN.RBM

/-- General exact factor-graph-to-DBM contraction: given `n` visible qubits,
`dLat` shared deep bits, and `K` local tensors `T u : (Fin (c u) → Fin 2) → ℂ`
wired to ports `port u : Fin (c u) → Fin n ⊕ Fin dLat`, the contracted amplitude
`∑ d, ∏ u, T u (readPort u v d)` is realized identically by a two-hidden-layer
DBM with `∑ u, 4 * 2^(c u)` hidden units and `dLat + K` deep units. -/
theorem factorGraph_to_dbm {n dLat K : ℕ}
    (c : Fin K → ℕ)
    (port : (u : Fin K) → Fin (c u) → Fin n ⊕ Fin dLat)
    (T : (u : Fin K) → (Fin (c u) → Fin 2) → ℂ) :
    ∃ dbm : DeepBM n (∑ u : Fin K, 4 * 2 ^ (c u)) (dLat + K),
      ∀ v : Fin n → Fin 2,
        dbm.eval v =
          ∑ d : Fin dLat → Fin 2,
            ∏ u : Fin K, T u (fun p => Sum.elim v d (port u p)) := by
  classical
  choose rbm hrbm using fun u =>
    exactNonvanishing_rbm (nonvanishingShift (T u)) (nonvanishingShift_ne_zero (T u))
  -- The units are `v`, the deep bits `d`, and one selector bit `s u` for each tensor.
  let wire : (u : Fin K) → Fin (c u + 1) → Fin (n + (dLat + K)) := fun u =>
    Fin.snoc (fun p => (port u p).elim (Fin.castAdd _) fun r => Fin.natAdd n (Fin.castAdd K r))
      (Fin.natAdd n (Fin.natAdd dLat u))
  have hwire : ∀ v d s u, Fin.append v (Fin.append d s) ∘ wire u =
      (Fin.snoc (fun p => Sum.elim v d (port u p)) (s u) : Fin (c u + 1) → Fin 2) := by
    intro v d s u
    refine funext (Fin.lastCases (by simp [wire]) fun p => ?_)
    cases h : port u p <;> simp [wire, h]
  obtain ⟨r, hr⟩ := BinaryRBM.exists_prod _ fun u => (rbm u).comap (wire u)
  rw [show ∑ u, 4 * 2 ^ c u = ∑ u, 2 * 2 ^ (c u + 1) from
    Finset.sum_congr rfl fun u _ => by ring]
  refine ⟨DeepBM.ofRBM r, fun v => ?_⟩
  rw [DeepBM.eval_ofRBM, ← (Fin.appendEquiv dLat K).sum_comp, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun d _ => ?_
  simp only [hr, BinaryRBM.eval_comap, Fin.appendEquiv, Equiv.coe_fn_mk, hwire, hrbm]
  rw [← Fintype.prod_sum fun u t =>
    nonvanishingShift (T u) (Fin.snoc (fun p => Sum.elim v d (port u p)) t)]
  exact Finset.prod_congr rfl fun u _ => nonvanishingShift_sum _ _

/-- The trace of a nonempty matrix product as a sum over closed paths of bond indices
(`Matrix.trace_ofFn_prod_eq_sum_cyclic`, with the successor written modulo `L`). -/
private lemma trace_ofFn_prod_eq_sum {L D : ℕ} (hL : 1 ≤ L)
    (M : Fin L → Matrix (Fin D) (Fin D) ℂ) :
    (List.ofFn M).prod.trace =
      ∑ α : Fin L → Fin D,
        ∏ i : Fin L, M i (α i) (α ⟨(i.val + 1) % L, Nat.mod_lt _ (by omega)⟩) := by
  obtain ⟨L, rfl⟩ := Nat.exists_eq_add_of_le' hL
  rw [Matrix.trace_ofFn_prod_eq_sum_cyclic]
  refine Finset.sum_congr rfl fun α _ => Finset.prod_congr rfl fun i _ => ?_
  congr 2
  ext
  simp [finRotate_apply, Fin.val_add]

/-- **Traces of matrix products are DBM amplitudes.** For site-dependent matrices `M i s` of size
`D ≤ 2 ^ k`, where the `i`-th factor reads the qubit `sites i`, the trace of the ordered product is
realized by a DBM with `8 * L * (2 ^ k) ^ 2` hidden and `L * (k + 1)` deep units: write every bond
index in `k` bits and contract the resulting factor graph. -/
theorem matrixProductTrace_to_dbm {n L D k : ℕ} (hL : 1 ≤ L) (hD : D ≤ 2 ^ k)
    (sites : Fin L → Fin n) (M : Fin L → Fin 2 → Matrix (Fin D) (Fin D) ℂ) :
    ∃ dbm : DeepBM n (8 * L * (2 ^ k) ^ 2) (L * (k + 1)),
      ∀ v : Fin n → Fin 2,
        dbm.eval v = (List.ofFn fun i => M i (v (sites i))).prod.trace := by
  let eBits : (Fin k → Fin 2) ≃ Fin (2 ^ k) := finFunctionFinEquiv
  let eLat : Fin L × Fin k ≃ Fin (L * k) := finProdFinEquiv
  let c : Fin L → ℕ := fun _ => (k + k) + 1
  let port : (i : Fin L) → Fin ((k + k) + 1) → Fin n ⊕ Fin (L * k) := fun i =>
    Fin.cons (Sum.inl (sites i))
      (Fin.addCases (motive := fun _ => Fin n ⊕ Fin (L * k))
        (fun r => Sum.inr (eLat (i, r)))
        (fun r => Sum.inr (eLat (⟨(i.val + 1) % L, Nat.mod_lt _ (by omega)⟩, r))))
  let T : (i : Fin L) → (Fin ((k + k) + 1) → Fin 2) → ℂ := fun i x =>
    let s := x 0
    let a := (eBits (fun r => x (Fin.castAdd k r).succ)).val
    let b := (eBits (fun r => x (Fin.natAdd k r).succ)).val
    if ha : a < D then
      if hb : b < D then M i s ⟨a, ha⟩ ⟨b, hb⟩ else 0
    else 0
  rcases factorGraph_to_dbm c port T with ⟨dbm, hdbm⟩
  have hH : (∑ u : Fin L, 4 * 2 ^ (c u)) = 8 * L * (2 ^ k) ^ 2 := by
    simp only [c, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
    rw [pow_succ, pow_add]
    ring
  have hD_cnt : L * k + L = L * (k + 1) := by ring
  rw [← hH, ← hD_cnt]
  refine ⟨dbm, fun v => ?_⟩
  rw [hdbm v, trace_ofFn_prod_eq_sum hL]
  let eAll : (Fin L → Fin (2 ^ k)) ≃ (Fin (L * k) → Fin 2) :=
    (Equiv.piCongrRight fun _ => eBits.symm).trans
      (((Equiv.curry (Fin L) (Fin k) (Fin 2)).symm).trans
        (Equiv.arrowCongr eLat (Equiv.refl (Fin 2))))
  rw [← Fintype.sum_equiv eAll _ _ (fun _ => rfl)]
  have hprod_eq : ∀ α : Fin L → Fin (2 ^ k),
      (∏ i : Fin L, T i (fun p => Sum.elim v (eAll α) (port i p))) =
      if h : ∀ i : Fin L, (α i).val < D then
        ∏ i : Fin L,
          M i (v (sites i)) ⟨(α i).val, h i⟩
            ⟨(α ⟨(i.val + 1) % L, Nat.mod_lt _ (by omega)⟩).val,
              h ⟨(i.val + 1) % L, Nat.mod_lt _ (by omega)⟩⟩
      else 0 := by
    intro α
    have hterm : ∀ i : Fin L,
        T i (fun p => Sum.elim v (eAll α) (port i p)) =
          if ha : (α i).val < D then
            if hb : (α ⟨(i.val + 1) % L, Nat.mod_lt _ (by omega)⟩).val < D then
              M i (v (sites i)) ⟨(α i).val, ha⟩
                ⟨(α ⟨(i.val + 1) % L, Nat.mod_lt _ (by omega)⟩).val, hb⟩
            else 0
          else 0 := by
      intro i
      dsimp only [T]
      have h0 : Sum.elim v (eAll α) (port i 0) = v (sites i) := by simp [port]
      have h1 : (fun r : Fin k => Sum.elim v (eAll α) (port i (Fin.castAdd k r).succ)) =
          eBits.symm (α i) := by
        funext r; simp [port, eAll]
      have h2 : (fun r : Fin k => Sum.elim v (eAll α) (port i (Fin.natAdd k r).succ)) =
          eBits.symm (α ⟨(i.val + 1) % L, Nat.mod_lt _ (by omega)⟩) := by
        funext r
        simp only [port, Fin.cons_succ, Fin.addCases_right, Sum.elim_inr, eAll,
          Equiv.trans_apply, Equiv.arrowCongr_apply, Function.comp_apply, Equiv.refl_apply,
          Equiv.symm_apply_apply, Equiv.curry_symm_apply, Function.uncurry_apply_pair,
          Equiv.piCongrRight_apply, Pi.map_apply]
      simp only [h0, h1, h2, Equiv.apply_symm_apply]
    simp_rw [hterm]
    by_cases hall : ∀ i : Fin L, (α i).val < D
    · rw [dite_eq_left hall]
      refine Finset.prod_congr rfl fun i _ => ?_
      rw [dite_eq_left (hall i), dite_eq_left (hall _)]
    · rw [dite_eq_right hall]
      push Not at hall
      rcases hall with ⟨i, hi⟩
      refine Finset.prod_eq_zero (Finset.mem_univ i) ?_
      rw [dite_eq_right (not_lt.mpr hi)]
  rw [Finset.sum_congr rfl fun α _ => hprod_eq α]
  let S : Finset (Fin L → Fin (2 ^ k)) :=
    Finset.univ.filter fun α => ∀ i : Fin L, (α i).val < D
  have hsum_filt :
      (∑ α : Fin L → Fin (2 ^ k),
        if h : ∀ i : Fin L, (α i).val < D then
          ∏ i : Fin L,
            M i (v (sites i)) ⟨(α i).val, h i⟩
              ⟨(α ⟨(i.val + 1) % L, Nat.mod_lt _ (by omega)⟩).val,
                h ⟨(i.val + 1) % L, Nat.mod_lt _ (by omega)⟩⟩
        else 0) =
      ∑ α ∈ S,
        if h : ∀ i : Fin L, (α i).val < D then
          ∏ i : Fin L,
            M i (v (sites i)) ⟨(α i).val, h i⟩
              ⟨(α ⟨(i.val + 1) % L, Nat.mod_lt _ (by omega)⟩).val,
                h ⟨(i.val + 1) % L, Nat.mod_lt _ (by omega)⟩⟩
        else 0 := by
    symm
    refine Finset.sum_subset (Finset.subset_univ S) fun α _ hnot => ?_
    have hnf : ¬ ∀ i : Fin L, (α i).val < D := fun h =>
      hnot (Finset.mem_filter.mpr ⟨Finset.mem_univ α, h⟩)
    exact dite_eq_right hnf
  rw [hsum_filt]
  refine Finset.sum_bij (fun α hα i => ⟨(α i).val, (Finset.mem_filter.mp hα).2 i⟩) ?_ ?_ ?_ ?_
  · intro _ _; exact Finset.mem_univ _
  · intro α₁ _ α₂ _ heq
    funext i
    exact Fin.ext (congrArg (fun f : Fin L → Fin D => (f i).val) heq)
  · intro β _
    refine ⟨fun i => ⟨(β i).val, lt_of_lt_of_le (β i).isLt hD⟩,
      Finset.mem_filter.mpr ⟨Finset.mem_univ _, fun i => (β i).isLt⟩, ?_⟩
    funext i; ext; rfl
  · intro α hα
    rw [dite_eq_left (Finset.mem_filter.mp hα).2]

/-- **Gao--Duan Matrix Product State Theorem** (Nat. Commun. 2017, Theorem 3,
MPS case): every translation-invariant MPS (`MPTensor.mpv` in
`TNLean.MPS.Tensor.Defs`) on `n ≥ 1` qubits with bond dimension `D ≤ 2^k` is
realized identically by a two-hidden-layer DBM with `8 * n * (2^k)^2` hidden
units and `n * (k + 1)` deep units. -/
theorem mps_to_dbm {n D k : ℕ} (hn : 1 ≤ n) (hD : D ≤ 2 ^ k)
    (A : MPSTensor 2 D) :
    ∃ dbm : DeepBM n (8 * n * (2 ^ k) ^ 2) (n * (k + 1)),
      ∀ v : Fin n → Fin 2, dbm.eval v = MPTensor.mpv A v := by
  obtain ⟨dbm, hdbm⟩ := matrixProductTrace_to_dbm hn hD id fun _ => A
  exact ⟨dbm, fun v => by
    rw [hdbm v, MPTensor.mpv_eq, MPTensor.coeff_eq, MPSTensor.evalWord_ofFn_eq_prod]; rfl⟩

/-- **Gao--Duan PEPS Theorem** (Nat. Commun. 2017, Theorem 3, general graph PEPS):
every finite-graph PEPS (`TNLean.PEPS.Tensor G 2` and `TNLean.PEPS.stateCoeff` in
`TNLean.PEPS.Tensor.Network.Defs`) on `Fin n` with bond dimensions `≤ 2^k` and
maximum vertex degree `≤ dMax` is realized identically by a two-hidden-layer DBM
with at most `8 * n * (2^k)^dMax` hidden units and `|E| * k + n` deep units. -/
theorem peps_to_dbm {n k dMax : ℕ} (G : SimpleGraph (Fin n)) [DecidableRel G.Adj]
    (A : TNLean.PEPS.Tensor G 2)
    (hD : ∀ e : ManyBody.Edge G, A.bondDim e ≤ 2 ^ k)
    (hdeg : ∀ v : Fin n, Fintype.card (TNLean.PEPS.IncidentEdge G v) ≤ dMax) :
    ∃ (m₁ : ℕ) (dbm : DeepBM n m₁ (Fintype.card (ManyBody.Edge G) * k + n)),
      m₁ ≤ 8 * n * (2 ^ k) ^ dMax ∧
      ∀ σ : Fin n → Fin 2, dbm.eval σ = TNLean.PEPS.stateCoeff A σ := by
  classical
  let E : ℕ := Fintype.card (ManyBody.Edge G)
  let eEdge : ManyBody.Edge G ≃ Fin E := Fintype.equivFin (ManyBody.Edge G)
  let eBits : (Fin k → Fin 2) ≃ Fin (2 ^ k) := finFunctionFinEquiv
  let eLat : Fin E × Fin k ≃ Fin (E * k) := finProdFinEquiv
  let deg : Fin n → ℕ := fun v => Fintype.card (TNLean.PEPS.IncidentEdge G v)
  let eInc : (v : Fin n) → TNLean.PEPS.IncidentEdge G v ≃ Fin (deg v) :=
    fun v => Fintype.equivFin (TNLean.PEPS.IncidentEdge G v)
  let eIncBits : (v : Fin n) → Fin (deg v) × Fin k ≃ Fin (deg v * k) :=
    fun _ => finProdFinEquiv
  let c : Fin n → ℕ := fun v => deg v * k + 1
  let port : (v : Fin n) → Fin (deg v * k + 1) → Fin n ⊕ Fin (E * k) := fun v =>
    Fin.cons (Sum.inl v) fun q =>
      let pr := (eIncBits v).symm q
      Sum.inr (eLat (eEdge ((eInc v).symm pr.1).1, pr.2))
  let T : (v : Fin n) → (Fin (deg v * k + 1) → Fin 2) → ℂ := fun v x =>
    let ηv : TNLean.PEPS.IncidentEdge G v → Fin (2 ^ k) := fun ie =>
      eBits fun r => x (eIncBits v (eInc v ie, r)).succ
    if h : ∀ ie : TNLean.PEPS.IncidentEdge G v, (ηv ie).val < A.bondDim ie.1 then
      A.component v (fun ie => ⟨(ηv ie).val, h ie⟩) (x 0)
    else 0
  rcases factorGraph_to_dbm c port T with ⟨dbm, hdbm⟩
  have hm₁_le : (∑ v : Fin n, 4 * 2 ^ (c v)) ≤ 8 * n * (2 ^ k) ^ dMax := by
    have hterm : ∀ v : Fin n, 4 * 2 ^ (c v) ≤ 8 * (2 ^ k) ^ dMax := by
      intro v
      dsimp only [c]
      rw [pow_succ, mul_comm (deg v) k, pow_mul,
        show 4 * ((2 ^ k) ^ deg v * 2) = 8 * (2 ^ k) ^ deg v by ring]
      exact Nat.mul_le_mul_left 8 (Nat.pow_le_pow_right (by positivity) (hdeg v))
    calc
      (∑ v : Fin n, 4 * 2 ^ (c v)) ≤ ∑ _v : Fin n, 8 * (2 ^ k) ^ dMax :=
        Finset.sum_le_sum fun v _ => hterm v
      _ = n * (8 * (2 ^ k) ^ dMax) := by simp
      _ = 8 * n * (2 ^ k) ^ dMax := by ring
  refine ⟨∑ v : Fin n, 4 * 2 ^ (c v), dbm, hm₁_le, fun σ => ?_⟩
  rw [hdbm σ]
  unfold TNLean.PEPS.stateCoeff
  let eAll : (ManyBody.Edge G → Fin (2 ^ k)) ≃ (Fin (E * k) → Fin 2) :=
    (Equiv.arrowCongr eEdge.symm (Equiv.refl (Fin (2 ^ k)))).symm.trans
      ((Equiv.piCongrRight fun _ => eBits.symm).trans
        (((Equiv.curry (Fin E) (Fin k) (Fin 2)).symm).trans
          (Equiv.arrowCongr eLat (Equiv.refl (Fin 2)))))
  rw [← Fintype.sum_equiv eAll _ _ (fun _ => rfl)]
  have hread : ∀ (η : ManyBody.Edge G → Fin (2 ^ k)) (v : Fin n)
      (ie : TNLean.PEPS.IncidentEdge G v),
      eBits (fun r => Sum.elim σ (eAll η) (port v (eIncBits v (eInc v ie, r)).succ)) = η ie.1 := by
    intro η v ie
    have harg : (fun r : Fin k =>
        Sum.elim σ (eAll η) (port v (eIncBits v (eInc v ie, r)).succ)) =
        eBits.symm (η ie.1) := by
      funext r
      simp [port, eAll]
    rw [harg, Equiv.apply_symm_apply]
  have hprod_eq : ∀ η : ManyBody.Edge G → Fin (2 ^ k),
      (∏ v : Fin n, T v (fun p => Sum.elim σ (eAll η) (port v p))) =
      if h : ∀ e : ManyBody.Edge G, (η e).val < A.bondDim e then
        ∏ v : Fin n, A.component v (fun ie => ⟨(η ie.1).val, h ie.1⟩) (σ v)
      else 0 := by
    intro η
    have hterm : ∀ v : Fin n,
        T v (fun p => Sum.elim σ (eAll η) (port v p)) =
          if h : ∀ ie : TNLean.PEPS.IncidentEdge G v, (η ie.1).val < A.bondDim ie.1 then
            A.component v (fun ie => ⟨(η ie.1).val, h ie⟩) (σ v)
          else 0 := by
      intro v
      dsimp only [T]
      have h0 : Sum.elim σ (eAll η) (port v 0) = σ v := by simp [port]
      simp_rw [hread η v, h0]
    simp_rw [hterm]
    by_cases hall : ∀ e : ManyBody.Edge G, (η e).val < A.bondDim e
    · rw [dite_eq_left hall]
      refine Finset.prod_congr rfl fun v _ => ?_
      rw [dite_eq_left (fun ie : TNLean.PEPS.IncidentEdge G v => hall ie.1)]
    · rw [dite_eq_right hall]
      push Not at hall
      rcases hall with ⟨e, he⟩
      let v₀ : Fin n := e.1.1
      let ie₀ : TNLean.PEPS.IncidentEdge G v₀ := ⟨e, Or.inl rfl⟩
      refine Finset.prod_eq_zero (Finset.mem_univ v₀) ?_
      have hnv : ¬ ∀ ie : TNLean.PEPS.IncidentEdge G v₀, (η ie.1).val < A.bondDim ie.1 :=
        fun h => not_lt.mpr he (h ie₀)
      exact dite_eq_right hnv
  rw [Finset.sum_congr rfl fun η _ => hprod_eq η]
  let S : Finset (ManyBody.Edge G → Fin (2 ^ k)) :=
    Finset.univ.filter fun η => ∀ e : ManyBody.Edge G, (η e).val < A.bondDim e
  have hsum_filt :
      (∑ η : ManyBody.Edge G → Fin (2 ^ k),
        if h : ∀ e : ManyBody.Edge G, (η e).val < A.bondDim e then
          ∏ v : Fin n, A.component v (fun ie => ⟨(η ie.1).val, h ie.1⟩) (σ v)
        else 0) =
      ∑ η ∈ S,
        if h : ∀ e : ManyBody.Edge G, (η e).val < A.bondDim e then
          ∏ v : Fin n, A.component v (fun ie => ⟨(η ie.1).val, h ie.1⟩) (σ v)
        else 0 := by
    symm
    refine Finset.sum_subset (Finset.subset_univ S) fun η _ hnot => ?_
    have hnf : ¬ ∀ e : ManyBody.Edge G, (η e).val < A.bondDim e := fun h =>
      hnot (Finset.mem_filter.mpr ⟨Finset.mem_univ η, h⟩)
    exact dite_eq_right hnf
  rw [hsum_filt]
  refine Finset.sum_bij (fun η hη e => ⟨(η e).val, (Finset.mem_filter.mp hη).2 e⟩) ?_ ?_ ?_ ?_
  · intro _ _; exact Finset.mem_univ _
  · intro η₁ h₁ η₂ h₂ heq
    funext e
    exact Fin.ext (congrArg (fun f : TNLean.PEPS.VirtualConfig A => (f e).val) heq)
  · intro η' _
    refine ⟨fun e => ⟨(η' e).val, lt_of_lt_of_le (η' e).isLt (hD e)⟩,
      Finset.mem_filter.mpr ⟨Finset.mem_univ _, fun e => (η' e).isLt⟩, ?_⟩
    funext e; ext; rfl
  · intro η hη
    rw [dite_eq_left (Finset.mem_filter.mp hη).2]

end DBM
end RigorousNN
