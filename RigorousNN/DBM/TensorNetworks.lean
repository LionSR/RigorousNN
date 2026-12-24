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
  -- Realize each local tensor `T u` via its nonvanishing lift `nonvanishingShift (T u)`.
  let rbmU : (u : Fin K) → BinaryRBM (c u + 1) (2 * 2 ^ (c u + 1)) :=
    fun u => (exactNonvanishing_rbm (nonvanishingShift (T u))
      (nonvanishingShift_ne_zero (T u))).choose
  have hrbmU : ∀ u y, (rbmU u).eval y = nonvanishingShift (T u) y :=
    fun u => (exactNonvanishing_rbm (nonvanishingShift (T u))
      (nonvanishingShift_ne_zero (T u))).choose_spec
  let M : Fin K → ℕ := fun u => 2 * 2 ^ (c u + 1)
  have hM_eq : ∀ u, M u = 4 * 2 ^ (c u) := fun u => by dsimp [M]; ring
  have hcardH : Fintype.card (Σ u : Fin K, Fin (M u)) = ∑ u : Fin K, 4 * 2 ^ (c u) := by
    simp [Fintype.card_sigma, hM_eq]
  let eH : (Σ u : Fin K, Fin (M u)) ≃ Fin (∑ u : Fin K, 4 * 2 ^ (c u)) :=
    (Fintype.equivFin _).trans (finCongr hcardH)
  -- Helper: map local port `p : Fin (c u + 1)` to `Fin n ⊕ Fin (dLat + K)`.
  let gport : (u : Fin K) → Fin (c u + 1) → Fin n ⊕ Fin (dLat + K) := fun u =>
    Fin.lastCases (Sum.inr (Fin.natAdd dLat u))
      (fun p => Sum.map id (Fin.castAdd K) (port u p))
  let dbm : DeepBM n (∑ u : Fin K, 4 * 2 ^ (c u)) (dLat + K) :=
    { scale := ∑ u : Fin K, (rbmU u).scale
      visBias := fun i =>
        ∑ u : Fin K, ∑ p : Fin (c u + 1),
          if gport u p = Sum.inl i then (rbmU u).visBias p else 0
      hidBias := fun j => (rbmU (eH.symm j).1).hidBias (eH.symm j).2
      deepBias := fun r =>
        ∑ u : Fin K, ∑ p : Fin (c u + 1),
          if gport u p = Sum.inr r then (rbmU u).visBias p else 0
      visHid := fun j i =>
        ∑ p : Fin (c (eH.symm j).1 + 1),
          if gport (eH.symm j).1 p = Sum.inl i then
            (rbmU (eH.symm j).1).weights (eH.symm j).2 p
          else 0
      hidDeep := fun r j =>
        ∑ p : Fin (c (eH.symm j).1 + 1),
          if gport (eH.symm j).1 p = Sum.inr r then
            (rbmU (eH.symm j).1).weights (eH.symm j).2 p
          else 0 }
  refine ⟨dbm, fun v => ?_⟩
  unfold DeepBM.eval
  dsimp only [dbm]
  let eD : (Fin dLat → Fin 2) × (Fin K → Fin 2) ≃ (Fin (dLat + K) → Fin 2) :=
    { toFun := fun p => Fin.append p.1 p.2
      invFun := fun d => (fun r => d (Fin.castAdd K r), fun u => d (Fin.natAdd dLat u))
      left_inv := fun ⟨d₁, d₂⟩ =>
        Prod.ext (funext fun r => by simp) (funext fun u => by simp)
      right_inv := fun d => funext fun r =>
        Fin.addCases (fun a => by simp) (fun b => by simp) r }
  let eHfun : ((u : Fin K) → Fin (M u) → Fin 2) ≃
      (Fin (∑ u : Fin K, 4 * 2 ^ (c u)) → Fin 2) :=
    { toFun := fun h j => h (eH.symm j).1 (eH.symm j).2
      invFun := fun h u a => h (eH ⟨u, a⟩)
      left_inv := fun h => funext fun u => funext fun a => by
        dsimp only; rw [eH.symm_apply_apply]
      right_inv := fun h => funext fun j => by simp }
  rw [Finset.sum_comm, ← Fintype.sum_equiv eD _ _ (fun _ => rfl), Fintype.sum_prod_type,
    Finset.mul_sum]
  refine Finset.sum_congr rfl fun d _ => ?_
  rw [Finset.mul_sum]
  -- Evaluate the inner sum over `(s, h)` as `∏ u, F u (Fin.snoc (readPort u v d) (s u))`.
  have hinner_s : ∀ s : Fin K → Fin 2,
      Complex.exp (∑ u : Fin K, (rbmU u).scale) *
        (∑ h : Fin (∑ u : Fin K, 4 * 2 ^ (c u)) → Fin 2,
          Complex.exp
            ((∑ i : Fin n,
                (∑ u : Fin K, ∑ p : Fin (c u + 1),
                  if gport u p = Sum.inl i then (rbmU u).visBias p else 0) * bitVal (v i)) +
             (∑ j : Fin (∑ u : Fin K, 4 * 2 ^ (c u)),
                (rbmU (eH.symm j).1).hidBias (eH.symm j).2 * bitVal (h j)) +
             (∑ r : Fin (dLat + K),
                (∑ u : Fin K, ∑ p : Fin (c u + 1),
                  if gport u p = Sum.inr r then (rbmU u).visBias p else 0) *
                  bitVal (eD (d, s) r)) +
             (∑ j : Fin (∑ u : Fin K, 4 * 2 ^ (c u)), ∑ i : Fin n,
                (∑ p : Fin (c (eH.symm j).1 + 1),
                  if gport (eH.symm j).1 p = Sum.inl i then
                    (rbmU (eH.symm j).1).weights (eH.symm j).2 p else 0) *
                  bitVal (h j) * bitVal (v i)) +
             (∑ r : Fin (dLat + K), ∑ j : Fin (∑ u : Fin K, 4 * 2 ^ (c u)),
                (∑ p : Fin (c (eH.symm j).1 + 1),
                  if gport (eH.symm j).1 p = Sum.inr r then
                    (rbmU (eH.symm j).1).weights (eH.symm j).2 p else 0) *
                  bitVal (eD (d, s) r) * bitVal (h j)))) =
      ∏ u : Fin K, nonvanishingShift (T u) (Fin.snoc (fun p => Sum.elim v d (port u p)) (s u)) := by
    intro s
    let tot : Fin n ⊕ Fin (dLat + K) → Fin 2 := Sum.elim v (eD (d, s))
    have hread : ∀ (u : Fin K) (p : Fin (c u + 1)),
        tot (gport u p) =
          (Fin.snoc (fun q => Sum.elim v d (port u q)) (s u) : Fin (c u + 1) → Fin 2) p := by
      intro u p
      refine Fin.lastCases ?_ (fun q => ?_) p
      · simp [tot, gport, eD]
      · simp only [gport, Fin.lastCases_castSucc, Fin.snoc_castSucc]
        cases hq : port u q with
        | inl i => simp [tot]
        | inr r => simp [tot, eD]
    rw [← Fintype.sum_equiv eHfun _ _ (fun _ => rfl)]
    have hexp_factor : ∀ h : (u : Fin K) → Fin (M u) → Fin 2,
        Complex.exp (∑ u : Fin K, (rbmU u).scale) *
          Complex.exp
            ((∑ i : Fin n,
                (∑ u : Fin K, ∑ p : Fin (c u + 1),
                  if gport u p = Sum.inl i then (rbmU u).visBias p else 0) * bitVal (v i)) +
             (∑ j : Fin (∑ u : Fin K, 4 * 2 ^ (c u)),
                (rbmU (eH.symm j).1).hidBias (eH.symm j).2 * bitVal (eHfun h j)) +
             (∑ r : Fin (dLat + K),
                (∑ u : Fin K, ∑ p : Fin (c u + 1),
                  if gport u p = Sum.inr r then (rbmU u).visBias p else 0) *
                  bitVal (eD (d, s) r)) +
             (∑ j : Fin (∑ u : Fin K, 4 * 2 ^ (c u)), ∑ i : Fin n,
                (∑ p : Fin (c (eH.symm j).1 + 1),
                  if gport (eH.symm j).1 p = Sum.inl i then
                    (rbmU (eH.symm j).1).weights (eH.symm j).2 p else 0) *
                  bitVal (eHfun h j) * bitVal (v i)) +
             (∑ r : Fin (dLat + K), ∑ j : Fin (∑ u : Fin K, 4 * 2 ^ (c u)),
                (∑ p : Fin (c (eH.symm j).1 + 1),
                  if gport (eH.symm j).1 p = Sum.inr r then
                    (rbmU (eH.symm j).1).weights (eH.symm j).2 p else 0) *
                  bitVal (eD (d, s) r) * bitVal (eHfun h j))) =
        ∏ u : Fin K,
          Complex.exp (rbmU u).scale *
            Complex.exp
              ((∑ p : Fin (c u + 1), (rbmU u).visBias p * bitVal (tot (gport u p))) +
               (∑ a : Fin (M u), (rbmU u).hidBias a * bitVal (h u a)) +
               (∑ a : Fin (M u), ∑ p : Fin (c u + 1),
                  (rbmU u).weights a p * bitVal (h u a) * bitVal (tot (gport u p)))) := by
      intro h
      simp_rw [← Complex.exp_add]
      rw [← Complex.exp_sum]
      congr 1
      have hvis_deep :
          (∑ i : Fin n,
            (∑ u : Fin K, ∑ p : Fin (c u + 1),
              if gport u p = Sum.inl i then (rbmU u).visBias p else 0) * bitVal (v i)) +
          (∑ r : Fin (dLat + K),
            (∑ u : Fin K, ∑ p : Fin (c u + 1),
              if gport u p = Sum.inr r then (rbmU u).visBias p else 0) *
              bitVal (eD (d, s) r)) =
          ∑ u : Fin K, ∑ p : Fin (c u + 1), (rbmU u).visBias p * bitVal (tot (gport u p)) := by
        have hsum_port :
            (∑ i : Fin n,
              (∑ u : Fin K, ∑ p : Fin (c u + 1),
                if gport u p = Sum.inl i then (rbmU u).visBias p else 0) * bitVal (v i)) +
            (∑ r : Fin (dLat + K),
              (∑ u : Fin K, ∑ p : Fin (c u + 1),
                if gport u p = Sum.inr r then (rbmU u).visBias p else 0) *
                bitVal (eD (d, s) r)) =
            ∑ z : Fin n ⊕ Fin (dLat + K),
              (∑ u : Fin K, ∑ p : Fin (c u + 1),
                if gport u p = z then (rbmU u).visBias p else 0) * bitVal (tot z) := by
          rw [Fintype.sum_sum_type]; rfl
        rw [hsum_port]
        simp_rw [Finset.sum_mul]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun u _ => ?_
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun p _ => ?_
        simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
      have hhid :
          (∑ j : Fin (∑ u : Fin K, 4 * 2 ^ (c u)),
            (rbmU (eH.symm j).1).hidBias (eH.symm j).2 * bitVal (eHfun h j)) =
          ∑ u : Fin K, ∑ a : Fin (M u), (rbmU u).hidBias a * bitVal (h u a) := by
        rw [Fintype.sum_equiv eH.symm
          (fun j => (rbmU (eH.symm j).1).hidBias (eH.symm j).2 * bitVal (eHfun h j))
          (fun q : Σ u : Fin K, Fin (M u) => (rbmU q.1).hidBias q.2 * bitVal (h q.1 q.2))
          (fun _ => rfl), Fintype.sum_sigma]
      have hcoupl :
          (∑ j : Fin (∑ u : Fin K, 4 * 2 ^ (c u)), ∑ i : Fin n,
            (∑ p : Fin (c (eH.symm j).1 + 1),
              if gport (eH.symm j).1 p = Sum.inl i then
                (rbmU (eH.symm j).1).weights (eH.symm j).2 p else 0) *
              bitVal (eHfun h j) * bitVal (v i)) +
          (∑ r : Fin (dLat + K), ∑ j : Fin (∑ u : Fin K, 4 * 2 ^ (c u)),
            (∑ p : Fin (c (eH.symm j).1 + 1),
              if gport (eH.symm j).1 p = Sum.inr r then
                (rbmU (eH.symm j).1).weights (eH.symm j).2 p else 0) *
              bitVal (eD (d, s) r) * bitVal (eHfun h j)) =
          ∑ u : Fin K, ∑ a : Fin (M u), ∑ p : Fin (c u + 1),
            (rbmU u).weights a p * bitVal (h u a) * bitVal (tot (gport u p)) := by
        rw [Finset.sum_comm (s := Finset.univ (α := Fin (dLat + K))), ← Finset.sum_add_distrib]
        rw [Fintype.sum_equiv eH.symm _ (fun q : Σ u : Fin K, Fin (M u) =>
          ∑ p : Fin (c q.1 + 1),
            (rbmU q.1).weights q.2 p * bitVal (h q.1 q.2) * bitVal (tot (gport q.1 p)))]
        · exact Fintype.sum_sigma _
        · intro j
          set u := (eH.symm j).1
          set a := (eH.symm j).2
          have hjval : eHfun h j = h u a := rfl
          rw [hjval]
          have hsum_z :
              (∑ i : Fin n,
                (∑ p : Fin (c u + 1), if gport u p = Sum.inl i then (rbmU u).weights a p else 0) *
                  bitVal (h u a) * bitVal (v i)) +
              (∑ r : Fin (dLat + K),
                (∑ p : Fin (c u + 1), if gport u p = Sum.inr r then (rbmU u).weights a p else 0) *
                  bitVal (eD (d, s) r) * bitVal (h u a)) =
              ∑ z : Fin n ⊕ Fin (dLat + K),
                (∑ p : Fin (c u + 1), if gport u p = z then (rbmU u).weights a p else 0) *
                  bitVal (h u a) * bitVal (tot z) := by
            rw [Fintype.sum_sum_type]
            congr 1
            refine Finset.sum_congr rfl fun r _ => by simp [tot]; ring
          rw [hsum_z]
          simp_rw [Finset.sum_mul]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun p _ => ?_
          simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
          rfl
      simp_rw [Finset.sum_add_distrib]
      linear_combination hvis_deep + hhid + hcoupl
    rw [Finset.mul_sum]
    simp_rw [hexp_factor]
    rw [← Fintype.prod_sum (fun (u : Fin K) (hu : Fin (M u) → Fin 2) =>
      Complex.exp (rbmU u).scale *
        Complex.exp
          ((∑ p : Fin (c u + 1), (rbmU u).visBias p * bitVal (tot (gport u p))) +
           (∑ a : Fin (M u), (rbmU u).hidBias a * bitVal (hu a)) +
           (∑ a : Fin (M u), ∑ p : Fin (c u + 1),
              (rbmU u).weights a p * bitVal (hu a) * bitVal (tot (gport u p)))))]
    refine Finset.prod_congr rfl fun u _ => ?_
    rw [← Finset.mul_sum]
    have hev : (rbmU u).eval (fun p => tot (gport u p)) =
        nonvanishingShift (T u) (Fin.snoc (fun q => Sum.elim v d (port u q)) (s u)) := by
      rw [hrbmU u]
      congr 1; funext p; exact hread u p
    exact hev
  simp_rw [hinner_s]
  rw [← Fintype.prod_sum (fun (u : Fin K) (su : Fin 2) =>
    nonvanishingShift (T u) (Fin.snoc (fun p => Sum.elim v d (port u p)) su))]
  refine Finset.prod_congr rfl fun u _ => nonvanishingShift_sum (T u) _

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
