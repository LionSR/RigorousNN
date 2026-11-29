/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.DeBruijnState
import RigorousNN.Autoregressive.GraphPEPS
import RigorousNN.Autoregressive.OneHeadGraphState

/-!
# Bounded-width softmax attention for the explicit de Bruijn graph state

The conditional phase at one site depends only on its earlier neighbors.
The same normalized state also has a PEPS of bond two on its de Bruijn
edges and imposes a large bond on every binary tensor tree.
-/

namespace RigorousNN.Autoregressive.DeBruijn

open Finset

private theorem shift_equation {d : ℕ} (p : Vertex (d + 1)) (b : Bool) :
    2 * ((siteEquiv (d + 1)) (shiftIn p b)).val + (p 0).toNat =
      ((siteEquiv (d + 1)) p).val + b.toNat * 2 ^ (d + 1) := by
  have htail (j : Fin d) : shiftIn p b j.castSucc = p j.succ := by
    have hj : j.val + 1 < d + 1 := by omega
    simp [shiftIn, hj]
    rfl
  have hlast : shiftIn p b (Fin.last d) = b := by simp [shiftIn]
  rw [siteEquiv_value, siteEquiv_value, Fin.sum_univ_castSucc
        (fun j : Fin (d + 1) => (shiftIn p b j).toNat * 2 ^ j.val),
      Fin.sum_univ_succ (fun j : Fin (d + 1) => (p j).toNat * 2 ^ j.val)]
  simp only [htail, hlast, Fin.val_castSucc, Fin.val_last, Fin.val_zero, pow_zero,
    Nat.mul_one, Fin.val_succ, pow_succ, ← Nat.mul_assoc, ← Finset.sum_mul]
  ring

/-- Under the actual binary site numbering, the shift that appends a one
never decreases the site index. Only the zero-appending shift can be earlier. -/
theorem site_le_shift_true {d : ℕ} (p : Vertex d) :
    siteEquiv d p ≤ siteEquiv d (shiftIn p true) := by
  cases d with
  | zero => exact Fin.le_last _
  | succ d =>
    have he := shift_equation p true
    have hp := (siteEquiv (d + 1) p).isLt
    have hbit : (p 0).toNat ≤ 1 := by cases p 0 <;> decide
    simp only [Bool.toNat_true, one_mul] at he
    change (siteEquiv (d + 1) p).val ≤ _
    omega

private theorem incoming_le_two {d : ℕ} (hd : 0 < d) (p : Vertex d) :
    (univ.filter (fun q : Vertex d => ∃ b : Bool, p = shiftIn q b)).card ≤ 2 := by
  let first (q : Vertex d) := q ⟨0, hd⟩
  have hinj : Set.InjOn first ↑(univ.filter (fun q : Vertex d => ∃ b : Bool, p = shiftIn q b)) := by
    intro q hq v hv he
    obtain ⟨b, hb⟩ := (mem_filter.mp hq).2
    obtain ⟨c, hc⟩ := (mem_filter.mp hv).2
    funext j
    by_cases hj : j.val = 0
    · have hidx : j = ⟨0, hd⟩ := Fin.ext hj
      simpa only [hidx] using he
    · let t : Fin d := ⟨j.val - 1, by omega⟩
      have ht : t.val + 1 < d := by dsimp [t]; omega
      have eqj : (⟨t.val + 1, ht⟩ : Fin d) = j := Fin.ext (by dsimp [t]; omega)
      have heq := congrFun (hb.symm.trans hc) t
      simpa only [shiftIn, ht, ↓reduceDIte, eqj] using heq
  exact (card_le_card_of_injOn first (t := univ) (fun _ _ => mem_univ _) hinj).trans_eq (by decide)

/-- Every site has at most three earlier phase neighbors: at most two
predecessors and the successor obtained by appending zero. -/
theorem earlier_neighbors_le_three {d : ℕ} (i : Fin (2 ^ d)) :
    (univ.filter fun j : Fin (2 ^ d) => j < i ∧ ((phase d j i).val = 1)).card ≤ 3 := by
  classical
  by_cases hd : 0 < d
  · let e := siteEquiv d
    let p := e.symm i
    let incoming := univ.filter (fun q : Vertex d => ∃ b : Bool, p = shiftIn q b)
    have hcover (j : Fin (2 ^ d)) (hj : j < i ∧ (phase d j i).val = 1) :
        e.symm j ∈ insert (shiftIn p false) incoming := by
      have ha : Adj p (e.symm j) := by
        apply adj_comm.mpr
        by_contra hn
        have h := hj.2
        change ((if Adj (e.symm j) p then 1 else 0 : ZMod 2)).val = 1 at h
        simp [hn] at h
      rcases ha.2 with ⟨b, hb⟩ | ⟨b, hb⟩
      · cases b with
        | false => exact mem_insert.mpr (Or.inl hb)
        | true =>
          have hle := site_le_shift_true p
          rw [← hb] at hle
          exact False.elim (hj.1.not_ge (by simpa [p,e] using hle))
      · exact mem_insert_of_mem (mem_filter.mpr ⟨mem_univ _, b, hb⟩)
    have hsize := card_le_card_of_injOn e.symm
      (s := univ.filter fun j : Fin (2 ^ d) => j < i ∧ (phase d j i).val = 1)
      (fun j hj => hcover j (mem_filter.mp hj).2) e.symm.injective.injOn
    have hi : incoming.card ≤ 2 := incoming_le_two hd p
    exact hsize.trans (by have := card_insert_le (shiftIn p false) incoming; omega)
  · obtain rfl : d = 0 := by omega
    exact (card_le_univ _).trans (by decide)

/-- The PEPS support graph is exactly the word-shift graph under the binary
site labeling. In particular virtual bonds only join actual de Bruijn neighbors. -/
theorem supportGraph_adj {d : ℕ} (i j : Fin (2 ^ d)) :
    (GraphPEPS.supportGraph (phase d)).Adj i j ↔
      Adj ((siteEquiv d).symm i) ((siteEquiv d).symm j) := by
  change ((i < j ∧ phase d i j ≠ 0) ∨ (j < i ∧ phase d j i ≠ 0)) ↔ _
  have hentry (a b : Fin (2 ^ d)) :
      phase d a b ≠ 0 ↔ Adj ((siteEquiv d).symm a) ((siteEquiv d).symm b) := by
    simp [phase, GraphBoundary.phase]
  simp only [hentry]
  rcases lt_trichotomy i j with h | rfl | h
  · simp [h, h.asymm]
  · simp [Adj]
  · simp [h, h.asymm, adj_comm]

/-- Three heads with two-dimensional positional queries and keys, identity output projection,
and a shared normalized complex readout. -/
noncomputable def threeHeadState (d : ℕ) : CausalTransformerQS (2 ^ d) 3 2 3 :=
  sparseGraphAttention (phase d) earlier_neighbors_le_three

/-- The readout is fixed across sites and word lengths. All graph dependence
enters through the address schedule of the three heads. -/
theorem three_head_exact (d : ℕ) :
    (∀ i, (threeHeadState d).readout i = sparsePhaseReadout) ∧
    ∀ v, (threeHeadState d).eval v = (quadraticPhaseTransformer (phase d)).eval v :=
  ⟨sparseGraphAttention_readout _ _, sparseGraphAttention_eval _ _⟩

/-- The graph-aligned PEPS and the three-head transformer represent exactly
the same normalized amplitudes. Each actual graph edge carries a virtual bit. -/
theorem three_head_peps (d : ℕ) :
    ∃ A : TNLean.PEPS.Tensor (GraphPEPS.supportGraph (phase d)) 2,
      (∀ e, A.bondDim e = 2) ∧ ∀ v, TNLean.PEPS.stateCoeff A v = (threeHeadState d).eval v := by
  obtain ⟨A, hdim, he⟩ := GraphPEPS.exact_on_support (phase d)
  exact ⟨A, hdim, fun v => (he v).trans ((three_head_exact d).2 v).symm⟩

/-- No choice of the binary tree topology or leaf ordering removes the bond
obstruction for the concrete three-head state. -/
theorem three_head_tree_error {d : ℕ} (hd : 2 ≤ d)
    (D : ℕ) (tree : TreeTensor (2 ^ d) D univ) (b : Fin D → ℂ) :
    1 - (D : ℝ) / 2 ^ treeRankBound d ≤
      ∑ v, ‖(threeHeadState d).eval v - tree.eval b v‖ ^ 2 := by
  simpa only [(three_head_exact d).2, sparseGraphReLUNet_eval] using
    (relu_tree_separation d hd).2.2 D tree b

/-- The three width-two heads evaluate the 65,536-site state exactly. Even
bond 2^227 incurs total squared error at least one half. -/
theorem explicit_three_head_65536 (D : ℕ) (tree : TreeTensor (2 ^ 16) D univ)
    (b : Fin D → ℂ) (hD : D ≤ 2 ^ 227) :
    1 / 2 ≤ ∑ v, ‖(threeHeadState 16).eval v - tree.eval b v‖ ^ 2 := by
  simpa only [(three_head_exact 16).2, sparseGraphReLUNet_eval] using
    explicit_65536_half_error.2.2 D tree b hD

/-- An alternative exact representation uses one scalar-output head whose
query and keys have six positional coordinates. -/
noncomputable def oneHeadState (d : ℕ) : CausalTransformerQS (2 ^ d) 1 6 1 :=
  oneHeadGraphAttention (H := 3) (phase d)

/-- The single polynomial head and the three direct-address heads give
identical normalized amplitudes on every binary string. -/
theorem one_head_eq_three (d : ℕ) (v : Fin (2 ^ d) → Fin 2) :
    (oneHeadState d).eval v = (threeHeadState d).eval v :=
  (oneHeadGraphAttention_eval (phase d) earlier_neighbors_le_three v).trans
    ((three_head_exact d).2 v).symm

/-- Perturbing every scalar context by at most 1/24 still recovers every
amplitude of the explicit graph state exactly. -/
theorem one_head_robust (d : ℕ)
    (y : (i : Fin (2 ^ d)) → (Fin i → Fin 2) → ℝ)
    (hy : ∀ i p, |y i p - (oneHeadState d).prefixContext i p 0| ≤ 1 / 24)
    (v : Fin (2 ^ d) → Fin 2) :
    computedOneHeadState (H := 3) (phase d) y v = (threeHeadState d).eval v := by
  refine (oneHeadGraphAttention_robust (phase d) earlier_neighbors_le_three
    (by decide) y ?_ v).trans ((three_head_exact d).2 v).symm
  simpa only [oneHeadState, Nat.cast_ofNat, show (8 : ℝ) * 3 = 24 by norm_num] using hy

/-- Every binary tensor tree, with any ordering and topology, obeys the
same squared amplitude error lower bound against the single-head state. -/
theorem one_head_tree_error {d : ℕ} (hd : 2 ≤ d)
    (D : ℕ) (tree : TreeTensor (2 ^ d) D univ) (b : Fin D → ℂ) :
    1 - (D : ℝ) / 2 ^ treeRankBound d ≤
      ∑ v, ‖(oneHeadState d).eval v - tree.eval b v‖ ^ 2 := by
  simpa only [one_head_eq_three] using three_head_tree_error hd D tree b

/-- On 65,536 sites a single head gives the exact state, while bond 2^227
still incurs total squared amplitude error at least one half. -/
theorem explicit_one_head_65536 (D : ℕ) (tree : TreeTensor (2 ^ 16) D univ)
    (b : Fin D → ℂ) (hD : D ≤ 2 ^ 227) :
    1 / 2 ≤ ∑ v, ‖(oneHeadState 16).eval v - tree.eval b v‖ ^ 2 := by
  simpa only [one_head_eq_three] using explicit_three_head_65536 D tree b hD

end RigorousNN.Autoregressive.DeBruijn
