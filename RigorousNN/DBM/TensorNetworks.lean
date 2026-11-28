/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Data.Fintype.Fin
import Mathlib.Data.Fintype.Sigma
import Mathlib.Data.Nat.Log
import TNLean.MPS.Tensor.Defs
import TNLean.PEPS.Tensor.Network.Defs
import RigorousNN.DBM.Gadgets

/-!
# Exact DBM Representations of Matrix Product States and PEPS

Following Gao & Duan (Nat. Commun. 2017, `arXiv:1701.05039`, Theorem 3), this
file proves a reusable factor-graph-to-DBM theorem (`factorGraph_to_dbm`) using
the exact Walsh--RBM local-tensor gadgets of `RigorousNN.DBM.Gadgets`, and
specializes it directly to:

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
      have hrearr :
          (∑ u : Fin K, (rbmU u).scale) +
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
          (∑ u : Fin K, (rbmU u).scale) +
            ((∑ i : Fin n,
                (∑ u : Fin K, ∑ p : Fin (c u + 1),
                  if gport u p = Sum.inl i then (rbmU u).visBias p else 0) * bitVal (v i)) +
             (∑ r : Fin (dLat + K),
                (∑ u : Fin K, ∑ p : Fin (c u + 1),
                  if gport u p = Sum.inr r then (rbmU u).visBias p else 0) *
                  bitVal (eD (d, s) r))) +
            (∑ j : Fin (∑ u : Fin K, 4 * 2 ^ (c u)),
              (rbmU (eH.symm j).1).hidBias (eH.symm j).2 * bitVal (eHfun h j)) +
            ((∑ j : Fin (∑ u : Fin K, 4 * 2 ^ (c u)), ∑ i : Fin n,
                (∑ p : Fin (c (eH.symm j).1 + 1),
                  if gport (eH.symm j).1 p = Sum.inl i then
                    (rbmU (eH.symm j).1).weights (eH.symm j).2 p else 0) *
                  bitVal (eHfun h j) * bitVal (v i)) +
             (∑ r : Fin (dLat + K), ∑ j : Fin (∑ u : Fin K, 4 * 2 ^ (c u)),
                (∑ p : Fin (c (eH.symm j).1 + 1),
                  if gport (eH.symm j).1 p = Sum.inr r then
                    (rbmU (eH.symm j).1).weights (eH.symm j).2 p else 0) *
                  bitVal (eD (d, s) r) * bitVal (eHfun h j))) := by ring
      rw [hrearr, hvis_deep, hhid, hcoupl]
      simp_rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun u _ => by ring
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

private lemma evalWord_trace_eq_sum {n D : ℕ} (hn : 1 ≤ n)
    (A : MPSTensor 2 D) (v : Fin n → Fin 2) :
    MPTensor.mpv A v =
      ∑ α : Fin n → Fin D,
        ∏ i : Fin n, A (v i) (α i) (α ⟨(i.val + 1) % n, Nat.mod_lt _ (by omega)⟩) := by
  -- Express `(Kraus.evalWord A (List.ofFn v)) a b` via intermediate virtual indices.
  have hword : ∀ (m : ℕ) (w : Fin m → Fin 2) (a b : Fin D),
      Kraus.evalWord A (List.ofFn w) a b =
        ∑ β : Fin m → Fin D,
          (if hm : m = 0 then (if a = b then 1 else 0)
           else (if β ⟨0, Nat.pos_of_ne_zero hm⟩ = a then 1 else 0) *
             ∏ i : Fin m,
               A (w i) (β i)
                 (if h : i.val + 1 < m then β ⟨i.val + 1, h⟩ else b)) := by
    intro m
    induction m with
    | zero =>
      intro w a b
      rw [Fintype.sum_unique]
      simp [Matrix.one_apply]
    | succ m ih =>
      intro w a b
      rw [List.ofFn_succ, Kraus.evalWord, Matrix.mul_apply]
      let eCons : Fin D × (Fin m → Fin D) ≃ (Fin (m + 1) → Fin D) :=
        { toFun := fun p => Fin.cons p.1 p.2
          invFun := fun β => (β 0, fun i => β i.succ)
          left_inv := fun ⟨x, β⟩ => Prod.ext (by simp) (funext fun i => by simp)
          right_inv := fun β => Fin.cons_self_tail β }
      rw [← Fintype.sum_equiv eCons _ _ (fun _ => rfl), Fintype.sum_prod_type]
      simp only [Nat.succ_ne_zero, ↓reduceDIte]
      have hsingle : ∀ f : Fin D → ℂ,
          (∑ x : Fin D, (if x = a then (1 : ℂ) else 0) * f x) = f a := by
        intro f
        rw [Finset.sum_eq_single a]
        · simp
        · intro x _ hx; simp [hx]
        · intro h; exact absurd (Finset.mem_univ a) h
      have hrew : ∀ x : Fin D,
          (∑ β : Fin m → Fin D,
            (if eCons (x, β) ⟨0, Nat.zero_lt_succ m⟩ = a then (1 : ℂ) else 0) *
              ∏ i : Fin (m + 1),
                A (w i) (eCons (x, β) i)
                  (if h : i.val + 1 < m + 1 then eCons (x, β) ⟨i.val + 1, h⟩ else b)) =
          (if x = a then (1 : ℂ) else 0) *
            ∑ β : Fin m → Fin D,
              ∏ i : Fin (m + 1),
                A (w i) ((Fin.cons x β : Fin (m + 1) → Fin D) i)
                  (if h : i.val + 1 < m + 1 then
                    (Fin.cons x β : Fin (m + 1) → Fin D) ⟨i.val + 1, h⟩ else b) := by
        intro x
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun β _ => by
          change (if (Fin.cons x β : Fin (m + 1) → Fin D) ⟨0, Nat.zero_lt_succ m⟩ = a then
              (1 : ℂ) else 0) *
            ∏ i : Fin (m + 1),
              A (w i) ((Fin.cons x β : Fin (m + 1) → Fin D) i)
                (if h : i.val + 1 < m + 1 then
                  (Fin.cons x β : Fin (m + 1) → Fin D) ⟨i.val + 1, h⟩ else b) = _
          simp only [Fin.mk_zero, Fin.cons_zero]
      simp_rw [hrew]
      rw [hsingle]
      cases m with
      | zero =>
        conv_rhs => rw [Fintype.sum_unique]
        simp only [List.ofFn_zero, Kraus.evalWord, Matrix.one_apply, mul_ite, mul_one, mul_zero,
          Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
        simp
      | succ m' =>
        simp_rw [ih (fun i => w i.succ)]
        simp only [Nat.succ_ne_zero, ↓reduceDIte, Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun β _ => ?_
        have hstep : ∀ c : Fin D,
            A (w 0) a c * ((if β 0 = c then (1 : ℂ) else 0) *
              ∏ i : Fin (m' + 1),
                A (w i.succ) (β i)
                  (if h : i.val + 1 < m' + 1 then β ⟨i.val + 1, h⟩ else b)) =
            (if c = β 0 then
              A (w 0) a (β 0) *
                ∏ i : Fin (m' + 1),
                  A (w i.succ) (β i)
                    (if h : i.val + 1 < m' + 1 then β ⟨i.val + 1, h⟩ else b)
             else 0) := by
          intro c
          by_cases hc : c = β 0
          · subst hc; simp
          · simp [hc, Ne.symm hc]
        have hsum_c :
            (∑ c : Fin D,
              A (w 0) a c * ((if β ⟨0, Nat.zero_lt_succ m'⟩ = c then (1 : ℂ) else 0) *
                ∏ i : Fin (m' + 1),
                  A (w i.succ) (β i)
                    (if h : i.val + 1 < m' + 1 then β ⟨i.val + 1, h⟩ else b))) =
            A (w 0) a (β 0) *
              ∏ i : Fin (m' + 1),
                A (w i.succ) (β i)
                  (if h : i.val + 1 < m' + 1 then β ⟨i.val + 1, h⟩ else b) := by
          have h0 : (⟨0, Nat.zero_lt_succ m'⟩ : Fin (m' + 1)) = 0 := rfl
          simp_rw [h0, hstep]
          simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
        rw [hsum_c]
        conv_rhs => rw [Fin.prod_univ_succ]
        have h0lt : (0 : ℕ) + 1 < m' + 1 + 1 := by omega
        simp only [Fin.cons_zero, Fin.val_zero, h0lt, ↓reduceDIte]
        have h0eq : (⟨0 + 1, h0lt⟩ : Fin (m' + 1 + 1)) = (0 : Fin (m' + 1)).succ := by ext; simp
        rw [h0eq, Fin.cons_succ]
        congr 1
        refine Finset.prod_congr rfl fun i _ => ?_
        by_cases hi : i.val + 1 < m' + 1
        · simp only [hi, ↓reduceDIte, Fin.val_succ, add_lt_add_iff_right]
          have hidx : (⟨i.val + 1 + 1, by omega⟩ : Fin (m' + 1 + 1)) =
              (⟨i.val + 1, hi⟩ : Fin (m' + 1)).succ := by ext; simp
          rw [hidx, Fin.cons_succ, Fin.cons_succ]
        · have hi0 : ¬ (i.val < m') := by omega
          simp [hi, hi0]
  unfold MPTensor.mpv MPTensor.coeff Matrix.trace Matrix.diag
  simp_rw [hword n v]
  have hn0 : n ≠ 0 := by omega
  simp only [hn0, ↓reduceDIte]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun α _ => ?_
  rw [Finset.sum_eq_single (α ⟨0, by omega⟩)]
  · simp only [↓reduceIte, one_mul]
    refine Finset.prod_congr rfl fun i _ => ?_
    by_cases hi : i.val + 1 < n
    · rw [dite_eq_left hi]
      congr 2; ext; exact (Nat.mod_eq_of_lt hi).symm
    · rw [dite_eq_right hi]
      have hlast : i.val + 1 = n := by omega
      congr 2; ext; simp [hlast]
  · intro a _ ha
    simp [Ne.symm ha]
  · intro h; exact absurd (Finset.mem_univ _) h

/-- **Gao--Duan Matrix Product State Theorem** (Nat. Commun. 2017, Theorem 3,
MPS case): every translation-invariant MPS (`MPTensor.mpv` in
`TNLean.MPS.Tensor.Defs`) on `n ≥ 1` qubits with bond dimension `D ≤ 2^k` is
realized identically by a two-hidden-layer DBM with `8 * n * (2^k)^2` hidden
units and `n * (k + 1)` deep units. -/
theorem mps_to_dbm {n D k : ℕ} (hn : 1 ≤ n) (hD : D ≤ 2 ^ k)
    (A : MPSTensor 2 D) :
    ∃ dbm : DeepBM n (8 * n * (2 ^ k) ^ 2) (n * (k + 1)),
      ∀ v : Fin n → Fin 2, dbm.eval v = MPTensor.mpv A v := by
  let eBits : (Fin k → Fin 2) ≃ Fin (2 ^ k) := finFunctionFinEquiv
  let eLat : Fin n × Fin k ≃ Fin (n * k) := finProdFinEquiv
  let c : Fin n → ℕ := fun _ => (k + k) + 1
  let port : (i : Fin n) → Fin ((k + k) + 1) → Fin n ⊕ Fin (n * k) := fun i =>
    Fin.cons (Sum.inl i)
      (Fin.addCases (motive := fun _ => Fin n ⊕ Fin (n * k))
        (fun r => Sum.inr (eLat (i, r)))
        (fun r => Sum.inr (eLat (⟨(i.val + 1) % n, Nat.mod_lt _ (by omega)⟩, r))))
  let T : (i : Fin n) → (Fin ((k + k) + 1) → Fin 2) → ℂ := fun _ x =>
    let s := x 0
    let a := (eBits (fun r => x (Fin.castAdd k r).succ)).val
    let b := (eBits (fun r => x (Fin.natAdd k r).succ)).val
    if ha : a < D then if hb : b < D then A s ⟨a, ha⟩ ⟨b, hb⟩ else 0 else 0
  rcases factorGraph_to_dbm c port T with ⟨dbm, hdbm⟩
  have hH : (∑ u : Fin n, 4 * 2 ^ (c u)) = 8 * n * (2 ^ k) ^ 2 := by
    simp only [c, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
    rw [pow_succ, pow_add]
    ring
  have hD_cnt : n * k + n = n * (k + 1) := by ring
  rw [← hH, ← hD_cnt]
  refine ⟨dbm, fun v => by
    rw [hdbm v, evalWord_trace_eq_sum hn A v]
    let eAll : (Fin n → Fin (2 ^ k)) ≃ (Fin (n * k) → Fin 2) :=
      (Equiv.piCongrRight fun _ => eBits.symm).trans
        (((Equiv.curry (Fin n) (Fin k) (Fin 2)).symm).trans
          (Equiv.arrowCongr eLat (Equiv.refl (Fin 2))))
    rw [← Fintype.sum_equiv eAll _ _ (fun _ => rfl)]
    have hprod_eq : ∀ α : Fin n → Fin (2 ^ k),
        (∏ i : Fin n, T i (fun p => Sum.elim v (eAll α) (port i p))) =
        if h : ∀ i : Fin n, (α i).val < D then
          ∏ i : Fin n,
            A (v i) ⟨(α i).val, h i⟩
              ⟨(α ⟨(i.val + 1) % n, Nat.mod_lt _ (by omega)⟩).val,
                h ⟨(i.val + 1) % n, Nat.mod_lt _ (by omega)⟩⟩
        else 0 := by
      intro α
      have hterm : ∀ i : Fin n,
          T i (fun p => Sum.elim v (eAll α) (port i p)) =
            if ha : (α i).val < D then
              if hb : (α ⟨(i.val + 1) % n, Nat.mod_lt _ (by omega)⟩).val < D then
                A (v i) ⟨(α i).val, ha⟩
                  ⟨(α ⟨(i.val + 1) % n, Nat.mod_lt _ (by omega)⟩).val, hb⟩
              else 0
            else 0 := by
        intro i
        dsimp only [T]
        have h0 : Sum.elim v (eAll α) (port i 0) = v i := by simp [port]
        have h1 : (fun r : Fin k => Sum.elim v (eAll α) (port i (Fin.castAdd k r).succ)) =
            eBits.symm (α i) := by
          funext r; simp [port, eAll]
        have h2 : (fun r : Fin k => Sum.elim v (eAll α) (port i (Fin.natAdd k r).succ)) =
            eBits.symm (α ⟨(i.val + 1) % n, Nat.mod_lt _ (by omega)⟩) := by
          funext r
          simp only [port, Fin.cons_succ, Fin.addCases_right, Sum.elim_inr, eAll,
            Equiv.trans_apply, Equiv.arrowCongr_apply, Function.comp_apply, Equiv.refl_apply,
            Equiv.symm_apply_apply, Equiv.curry_symm_apply, Function.uncurry_apply_pair,
            Equiv.piCongrRight_apply, Pi.map_apply]
        simp only [h0, h1, h2, Equiv.apply_symm_apply]
      simp_rw [hterm]
      by_cases hall : ∀ i : Fin n, (α i).val < D
      · rw [dite_eq_left hall]
        refine Finset.prod_congr rfl fun i _ => ?_
        rw [dite_eq_left (hall i), dite_eq_left (hall _)]
      · rw [dite_eq_right hall]
        push Not at hall
        rcases hall with ⟨i, hi⟩
        refine Finset.prod_eq_zero (Finset.mem_univ i) ?_
        rw [dite_eq_right (not_lt.mpr hi)]
    rw [Finset.sum_congr rfl fun α _ => hprod_eq α]
    -- Restrict sum over `α : Fin n → Fin (2^k)` to `α' : Fin n → Fin D`.
    let S : Finset (Fin n → Fin (2 ^ k)) :=
      Finset.univ.filter fun α => ∀ i : Fin n, (α i).val < D
    have hsum_filt :
        (∑ α : Fin n → Fin (2 ^ k),
          if h : ∀ i : Fin n, (α i).val < D then
            ∏ i : Fin n,
              A (v i) ⟨(α i).val, h i⟩
                ⟨(α ⟨(i.val + 1) % n, Nat.mod_lt _ (by omega)⟩).val,
                  h ⟨(i.val + 1) % n, Nat.mod_lt _ (by omega)⟩⟩
          else 0) =
        ∑ α ∈ S,
          if h : ∀ i : Fin n, (α i).val < D then
            ∏ i : Fin n,
              A (v i) ⟨(α i).val, h i⟩
                ⟨(α ⟨(i.val + 1) % n, Nat.mod_lt _ (by omega)⟩).val,
                  h ⟨(i.val + 1) % n, Nat.mod_lt _ (by omega)⟩⟩
          else 0 := by
      symm
      refine Finset.sum_subset (Finset.subset_univ S) fun α _ hnot => ?_
      have hnf : ¬ ∀ i : Fin n, (α i).val < D := fun h =>
        hnot (Finset.mem_filter.mpr ⟨Finset.mem_univ α, h⟩)
      exact dite_eq_right hnf
    rw [hsum_filt]
    refine Finset.sum_bij (fun α hα i => ⟨(α i).val, (Finset.mem_filter.mp hα).2 i⟩) ?_ ?_ ?_ ?_
    · intro _ _; exact Finset.mem_univ _
    · intro α₁ h₁ α₂ h₂ heq
      funext i
      exact Fin.ext (congrArg (fun f : Fin n → Fin D => (f i).val) heq)
    · intro β _
      refine ⟨fun i => ⟨(β i).val, lt_of_lt_of_le (β i).isLt hD⟩,
        Finset.mem_filter.mpr ⟨Finset.mem_univ _, fun i => (β i).isLt⟩, ?_⟩
      funext i; ext; rfl
    · intro α hα
      rw [dite_eq_left (Finset.mem_filter.mp hα).2]⟩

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
