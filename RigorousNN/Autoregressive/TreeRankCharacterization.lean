/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TreeResidualBasis
import RigorousNN.Autoregressive.GraphCutRank

/-! # Exact tree tensor representations at prescribed virtual widths -/

namespace RigorousNN.Autoregressive.TreeTensor

open RigorousNN.RBM

/-- Equality of the rooted binary topology, ordered branches and physical leaf labels.
The two trees may have different complex tensors and different bond dimensions. -/
inductive SameLayout {n d D : ℕ} : {S : Finset (Fin n)} →
    TreeTensor n d S → TreeTensor n D S → Prop
  | leaf (i : Fin n) (A : Fin 2 → Fin d → ℂ) (B : Fin 2 → Fin D → ℂ) :
      SameLayout (.leaf i A) (.leaf i B)
  | branch {L R : Finset (Fin n)} (hd : Disjoint L R)
      {l : TreeTensor n d L} {l' : TreeTensor n D L}
      {r : TreeTensor n d R} {r' : TreeTensor n D R}
      (A : Fin d → Fin d → Fin d → ℂ) (B : Fin D → Fin D → Fin D → ℂ)
      (hl : SameLayout l l') (hr : SameLayout r r') :
      SameLayout (.branch hd l r A) (.branch hd l' r' B)

variable {n d D : ℕ} {S U : Finset (Fin n)}

/-- The finite set of all rooted clusters of a tensor tree. -/
def clusterSet {S : Finset (Fin n)} (t : TreeTensor n d S) : Finset (Finset (Fin n)) :=
  match t with
  | .leaf i _ => {{i}}
  | @TreeTensor.branch _ _ L R _ l r _ => insert (L ∪ R) (l.clusterSet ∪ r.clusterSet)

theorem HasCluster.mem_clusterSet {t : TreeTensor n d S} (h : t.HasCluster U) :
    U ∈ t.clusterSet := by
  induction h with
  | root t => cases t <;> simp [clusterSet]
  | left _ _ _ _ _ ih => simp [clusterSet, ih]
  | right _ _ _ _ _ ih => simp [clusterSet, ih]

theorem hasCluster_of_mem_clusterSet (t : TreeTensor n d S) (h : U ∈ t.clusterSet) :
    t.HasCluster U := by
  induction t with
  | leaf i A =>
    simp only [clusterSet, Finset.mem_singleton] at h
    subst U
    exact .root _
  | branch hd l r A ihl ihr =>
    simp only [clusterSet, Finset.mem_insert, Finset.mem_union] at h
    rcases h with rfl | h | h
    · exact .root _
    · exact .left hd l r A (ihl h)
    · exact .right hd l r A (ihr h)

theorem SameLayout.clusterSet_eq {l : TreeTensor n d S} {r : TreeTensor n D S}
    (h : l.SameLayout r) : l.clusterSet = r.clusterSet := by
  induction h with
  | leaf => rfl
  | branch _ _ _ _ _ h₁ h₂ => simp [clusterSet, h₁, h₂]

theorem SameLayout.hasCluster {l : TreeTensor n d S} {r : TreeTensor n D S}
    (h : l.SameLayout r) (hl : l.HasCluster U) : r.HasCluster U :=
  hasCluster_of_mem_clusterSet r (h.clusterSet_eq ▸ hl.mem_clusterSet)

private theorem realize_frame (t : TreeTensor n d S) (ψ : (Fin n → Fin 2) → ℂ)
    (h : ∀ U : Finset (Fin n), t.HasCluster U → (bipartitionMatrix U ψ).rank ≤ D)
    (I : RowFrame (bipartitionMatrix S ψ) D) :
    ∃ t' : TreeTensor n D S, t.SameLayout t' ∧
      ∀ v a, t'.features v a = I.coord a (residual S ψ v) := by
  induction t with
  | leaf i A =>
    let B (b : Fin 2) (a : Fin D) := I.coord a ((bipartitionMatrix {i} ψ).row (fun _ => b))
    refine ⟨.leaf i B, .leaf _ _ _, fun v a => ?_⟩
    change I.coord a ((bipartitionMatrix {i} ψ).row _) = I.coord a ((bipartitionMatrix {i} ψ).row _)
    congr 2
    funext j
    exact congrArg v (Finset.mem_singleton.mp j.property).symm
  | @branch L R hd l r A ihl ihr =>
    have hL (U : Finset (Fin n)) (hc : l.HasCluster U) :=
      h U (.left hd l r A hc)
    have hR (U : Finset (Fin n)) (hc : r.HasCluster U) :=
      h U (.right hd l r A hc)
    obtain ⟨IL⟩ := exists_rowFrame (bipartitionMatrix L ψ) (hL L (.root _))
    obtain ⟨IR⟩ := exists_rowFrame (bipartitionMatrix R ψ) (hR R (.root _))
    obtain ⟨l', hll, hfl⟩ := ihl hL IL
    obtain ⟨r', hrr, hfr⟩ := ihr hR IR
    let B (a b c : Fin D) := I.coord a
      (residual (L ∪ R) ψ (fill R (IR.site c) (fill L (IL.site b) 0)))
    refine ⟨.branch hd l' r' B, .branch hd A B hll hrr, fun v a => ?_⟩
    change (∑ b, ∑ c, B a b c * l'.features v b * r'.features v c) = _
    rw [residual_union hd IL IR v, map_sum]
    simp only [map_sum, map_smul, smul_eq_mul, hfl, hfr, B]
    apply Finset.sum_congr rfl
    intro b _
    apply Finset.sum_congr rfl
    intro c _
    ring

/-- A wavefunction has an exact bond-D representation on this same tree precisely
when every cluster flattening has rank at most D. This includes the zero state and D=0. -/
theorem sameLayout_iff_cluster_ranks (t : TreeTensor n d Finset.univ)
    (ψ : (Fin n → Fin 2) → ℂ) :
    (∃ (t' : TreeTensor n D Finset.univ) (b : Fin D → ℂ), t.SameLayout t' ∧ t'.eval b = ψ) ↔
      ∀ U : Finset (Fin n), t.HasCluster U → (bipartitionMatrix U ψ).rank ≤ D := by
  constructor
  · rintro ⟨t', b, hl, rfl⟩ U hU
    exact t'.rank_le_of_cluster b (hl.hasCluster hU)
  · intro h
    obtain ⟨I⟩ := exists_rowFrame (bipartitionMatrix Finset.univ ψ) (h _ (.root _))
    obtain ⟨t', ht, hf⟩ := realize_frame t ψ h I
    let b (a : Fin D) := ψ (fill Finset.univ (I.site a) 0)
    refine ⟨t', b, ht, ?_⟩
    funext v
    rw [expand_frame I v]
    unfold eval
    apply Finset.sum_congr rfl
    intro a _
    rw [hf, mul_comm]
    congr 1
    unfold b
    congr 1
    funext i
    simp [fill]

/-- On any fixed tree, the edge ranks required by a normalized graph-phase state
are the powers of two given by crossing binary adjacency ranks. -/
theorem graph_sameLayout_iff_cutRanks (t : TreeTensor n d Finset.univ)
    (Q : Fin n → Fin n → ZMod 2) :
    (∃ (t' : TreeTensor n D Finset.univ) (b : Fin D → ℂ), t.SameLayout t' ∧
      t'.eval b = (quadraticPhaseTransformer Q).eval) ↔
      ∀ U : Finset (Fin n), t.HasCluster U → 2 ^ (crossingAdjacency Q U).rank ≤ D := by
  rw [sameLayout_iff_cluster_ranks]
  simp only [quadraticPhaseTransformer_cutRank]

end RigorousNN.Autoregressive.TreeTensor
