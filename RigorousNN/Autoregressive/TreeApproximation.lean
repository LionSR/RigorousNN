/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TreeRankWidth
import RigorousNN.Autoregressive.SchmidtTailBounds

/-! # Fixed-bond approximation when the topology of a tensor tree may vary -/

namespace RigorousNN.Autoregressive

open RBM

/-- Complex amplitude vectors realized by some full binary tensor tree of bond D. -/
def treeStates (n D : ℕ) : Set (EuclideanSpace ℂ (Fin n → Fin 2)) :=
  {φ | ∃ (t : TreeTensor n D Finset.univ) (b : Fin D → ℂ), t.eval b = WithLp.ofLp φ}

/-- The all-topology class is closed: only finitely many families of physical
clusters are possible, and a family imposes closed flattening rank constraints. -/
theorem isClosed_treeStates (n D : ℕ) : IsClosed (treeStates n D) := by
  classical
  let C := {c : Finset (Finset (Fin n)) // ∃ t : TreeTensor n 1 Finset.univ, t.clusterSet = c}
  let K (c : C) : Set (EuclideanSpace ℂ (Fin n → Fin 2)) :=
    {φ | ∀ U ∈ c.val, (bipartitionMatrix U (WithLp.ofLp φ)).rank ≤ D}
  have he : treeStates n D = ⋃ c : C, K c := by
    ext φ
    constructor
    · rintro ⟨t, b, ht⟩
      let c : C := ⟨t.template.clusterSet, t.template, rfl⟩
      apply Set.mem_iUnion.mpr ⟨c, ?_⟩
      intro U hU
      rw [← ht]
      exact t.rank_le_of_cluster b (t.template_sameLayout.hasCluster
        (t.template.hasCluster_of_mem_clusterSet hU))
    · intro h
      obtain ⟨c, hc⟩ := Set.mem_iUnion.mp h
      obtain ⟨t, ht⟩ := c.property
      obtain ⟨t', b, _, hφ⟩ := (t.sameLayout_iff_cluster_ranks (WithLp.ofLp φ)).mpr
        fun U hU => hc U (ht ▸ hU.mem_clusterSet)
      exact ⟨t', b, hφ⟩
  rw [he]
  apply isClosed_iUnion_of_finite
  intro c
  simp only [K, Set.ofPred_forall]
  apply isClosed_iInter
  intro U
  apply isClosed_iInter
  intro _
  apply (Matrix.isClosed_setOf_rank_le D).preimage
  exact continuous_pi fun x => continuous_pi fun y =>
    PiLp.continuous_apply 2 _ (joinConfig U x y)

private theorem treeStates_nonempty {n : ℕ} (hn : 0 < n) (D : ℕ) : (treeStates n D).Nonempty := by
  obtain ⟨t⟩ := TreeTensor.exists_template (Finset.univ : Finset (Fin n))
    (Finset.card_pos.mp (by simpa using hn))
  have h0 (U : Finset (Fin n)) : (bipartitionMatrix U 0).rank ≤ D := by
    rw [show bipartitionMatrix U 0 = 0 by rfl, Matrix.rank_zero]
    exact Nat.zero_le _
  obtain ⟨z,b,_,hz⟩ := (t.sameLayout_iff_cluster_ranks 0).mpr fun U _ => h0 U
  exact ⟨WithLp.toLp 2 (0 : (Fin n → Fin 2) → ℂ), z, b, hz⟩

/-- A best finite-bond approximation exists jointly over all complex tensors,
all binary-tree topologies and all physical labelings. -/
theorem exists_best_tree {n : ℕ} (hn : 0 < n) (D : ℕ) (ψ : EuclideanSpace ℂ (Fin n → Fin 2)) :
    ∃ (t : TreeTensor n D Finset.univ) (b : Fin D → ℂ), ∀ (s : TreeTensor n D Finset.univ)
      (c : Fin D → ℂ), ‖WithLp.toLp 2 (t.eval b) - ψ‖ ≤ ‖WithLp.toLp 2 (s.eval c) - ψ‖ := by
  obtain ⟨φ, ⟨t,b,ht⟩, hdist⟩ :=
    (isClosed_treeStates n D).exists_infDist_eq_dist (treeStates_nonempty hn D) ψ
  refine ⟨t, b, fun s c => ?_⟩
  have hmem : WithLp.toLp 2 (s.eval c) ∈ treeStates n D := ⟨s, c, rfl⟩
  have h := Metric.infDist_le_dist_of_mem (x := ψ) hmem
  rw [ht, WithLp.toLp_ofLp, ← dist_eq_norm, dist_comm φ, ← hdist]
  simpa only [dist_eq_norm, norm_sub_rev ψ] using h

/-- Allowing the topology to change with the tolerance does not enlarge the
class at arbitrarily small error, for fixed site count and bond dimension. -/
theorem arb_close_tree_iff_exact {n : ℕ} (hn : 0 < n) (D : ℕ)
    (ψ : EuclideanSpace ℂ (Fin n → Fin 2)) :
    (∀ ε : ℝ, 0 < ε → ∃ (t : TreeTensor n D Finset.univ) (b : Fin D → ℂ),
      ‖WithLp.toLp 2 (t.eval b) - ψ‖ < ε) ↔ ψ ∈ treeStates n D := by
  constructor
  · intro ha
    obtain ⟨t,b,hb⟩ := exists_best_tree hn D ψ
    have he : WithLp.toLp 2 (t.eval b) = ψ := by
      by_contra! hne
      obtain ⟨s,c,hs⟩ := ha _ (norm_pos_iff.mpr (sub_ne_zero.mpr hne))
      exact (hb s c).not_gt hs
    exact ⟨t, b, congrArg WithLp.ofLp he⟩
  · rintro ⟨t,b,he⟩ ε hε
    exact ⟨t, b, by simpa [he] using hε⟩

end RigorousNN.Autoregressive
