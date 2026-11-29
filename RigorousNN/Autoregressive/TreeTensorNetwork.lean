/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.RBM.Entanglement

/-!
# Arbitrary binary tree tensor networks and balanced edge separators

A tree carries physical site labels at its leaves. Children have disjoint label
sets, and each internal vertex carries an arbitrary complex three-index tensor.
The full tree contracts against an arbitrary boundary vector at its root.
-/

namespace RigorousNN.Autoregressive

open RigorousNN.RBM

/-- A rooted binary tensor tree with bond dimension D and physical leaf set S. -/
inductive TreeTensor (n D : ℕ) : Finset (Fin n) → Type
  | leaf (i : Fin n) (A : Fin 2 → Fin D → ℂ) : TreeTensor n D {i}
  | branch {L R : Finset (Fin n)} (hd : Disjoint L R) (left : TreeTensor n D L)
      (right : TreeTensor n D R) (A : Fin D → Fin D → Fin D → ℂ) : TreeTensor n D (L ∪ R)

namespace TreeTensor

variable {n D : ℕ} {S L R : Finset (Fin n)}

private noncomputable def combine (A : Fin D → Fin D → Fin D → ℂ) (x y : Fin D → ℂ) :
    Fin D → ℂ := fun a => ∑ b, ∑ c, A a b c * x b * y c

/-- Contract all vertices below the root, leaving the parent bond open. -/
noncomputable def features {S : Finset (Fin n)} (tree : TreeTensor n D S)
    (v : Fin n → Fin 2) : Fin D → ℂ :=
  match tree with
  | .leaf i A => A (v i)
  | .branch _ l r A => combine A (l.features v) (r.features v)

/-- Scalar amplitude after attaching a boundary vector to the remaining bond. -/
noncomputable def eval (t : TreeTensor n D S) (boundary : Fin D → ℂ) (v : Fin n → Fin 2) : ℂ :=
  ∑ a, boundary a * t.features v a

private theorem features_congr (t : TreeTensor n D S) (v w : Fin n → Fin 2)
    (h : ∀ i ∈ S, v i = w i) : t.features v = t.features w := by
  induction t with
  | leaf i A => simp [features, h i]
  | branch hd l r A ihl ihr =>
    exact congrArg₂ (combine A) (ihl fun i hi => h i (Finset.mem_union_left _ hi))
      (ihr fun i hi => h i (Finset.mem_union_right _ hi))

/-- Coefficients above a subtree depend only on spins outside its leaf set. -/
private def HasEnvironment (t : TreeTensor n D S) (ψ : (Fin n → Fin 2) → ℂ) : Prop :=
  ∃ E : (Fin n → Fin 2) → Fin D → ℂ,
    (∀ v w, (∀ i ∉ S, v i = w i) → E v = E w) ∧
    ∀ v, ψ v = ∑ a, E v a * t.features v a

private theorem environment_rank (t : TreeTensor n D S) (ψ : (Fin n → Fin 2) → ℂ)
    (he : t.HasEnvironment ψ) : (bipartitionMatrix S ψ).rank ≤ D := by
  obtain ⟨E, hE, hf⟩ := he
  let F (a : Fin D) (x : ↥S → Fin 2) := t.features (joinConfig S x 0) a
  let G (a : Fin D) (y : ↥Sᶜ → Fin 2) := E (joinConfig S 0 y) a
  refine (matrix_rank_le_of_sum_mul _ F G (fun x y => ?_)).trans_eq (Fintype.card_fin D)
  change ψ (joinConfig S x y) = _
  rw [hf]
  have hx : t.features (joinConfig S x y) = t.features (joinConfig S x 0) :=
    t.features_congr _ _ fun i hi => by simp [joinConfig, hi]
  have hy : E (joinConfig S x y) = E (joinConfig S 0 y) :=
    hE _ _ fun i hi => by simp [joinConfig, hi]
  simp only [hx, hy, F, G]
  apply Finset.sum_congr rfl
  intro a _
  exact mul_comm _ _

private noncomputable def aboveLeft (A : Fin D → Fin D → Fin D → ℂ) (e y : Fin D → ℂ) :
    Fin D → ℂ := fun b => ∑ a, ∑ c, e a * A a b c * y c

private theorem sum_combine_left (A : Fin D → Fin D → Fin D → ℂ) (e x y : Fin D → ℂ) :
    (∑ a, e a * combine A x y a) = ∑ b, aboveLeft A e y b * x b := by
  simp only [combine, aboveLeft, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro b _
  apply Finset.sum_congr rfl
  intro a _
  apply Finset.sum_congr rfl
  intro c _
  ring

private theorem combine_swap (A : Fin D → Fin D → Fin D → ℂ) (x y : Fin D → ℂ) :
    combine A x y = combine (fun a c b => A a b c) y x := by
  funext a
  unfold combine
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro c _
  apply Finset.sum_congr rfl
  intro b _
  ring

private theorem descend_left (hd : Disjoint L R) (l : TreeTensor n D L) (r : TreeTensor n D R)
    (A : Fin D → Fin D → Fin D → ℂ) {ψ : (Fin n → Fin 2) → ℂ}
    (he : (.branch hd l r A : TreeTensor n D (L ∪ R)).HasEnvironment ψ) : l.HasEnvironment ψ := by
  obtain ⟨E, hE, hf⟩ := he
  refine ⟨fun v => aboveLeft A (E v) (r.features v), ?_, fun v => ?_⟩
  · intro v w h
    apply congrArg₂ (aboveLeft A)
    · exact hE _ _ fun i hi => h i fun hil => hi (Finset.mem_union_left _ hil)
    · exact r.features_congr _ _ fun i hir => h i (fun hil => Finset.disjoint_left.mp hd hil hir)
  · exact (hf v).trans (sum_combine_left _ _ _ _)

private theorem descend_right (hd : Disjoint L R) (l : TreeTensor n D L) (r : TreeTensor n D R)
    (A : Fin D → Fin D → Fin D → ℂ) {ψ : (Fin n → Fin 2) → ℂ}
    (he : (.branch hd l r A : TreeTensor n D (L ∪ R)).HasEnvironment ψ) : r.HasEnvironment ψ := by
  obtain ⟨E, hE, hf⟩ := he
  let B := fun a c b => A a b c
  refine ⟨fun v => aboveLeft B (E v) (l.features v), ?_, fun v => ?_⟩
  · intro v w h
    apply congrArg₂ (aboveLeft B)
    · exact hE _ _ fun i hi => h i fun hir => hi (Finset.mem_union_right _ hir)
    · exact l.features_congr _ _ fun i hil => h i (Finset.disjoint_left.mp hd hil)
  · rw [hf]
    change (∑ a, E v a * combine A (l.features v) (r.features v) a) = _
    rw [combine_swap A]
    exact sum_combine_left _ _ _ _

/-- A cluster is the leaf set of an actual rooted subtree. -/
inductive HasCluster {n D : ℕ} :
    {S : Finset (Fin n)} → TreeTensor n D S → Finset (Fin n) → Prop
  | root {S : Finset (Fin n)} (t : TreeTensor n D S) : HasCluster t S
  | left {L R U : Finset (Fin n)} (hd : Disjoint L R) (l : TreeTensor n D L)
      (r : TreeTensor n D R) (A : Fin D → Fin D → Fin D → ℂ)
      (hl : HasCluster l U) : HasCluster (.branch hd l r A) U
  | right {L R U : Finset (Fin n)} (hd : Disjoint L R) (l : TreeTensor n D L)
      (r : TreeTensor n D R) (A : Fin D → Fin D → Fin D → ℂ)
      (hr : HasCluster r U) : HasCluster (.branch hd l r A) U

private theorem rank_of_cluster_env {U : Finset (Fin n)} (t : TreeTensor n D S)
    (ψ : (Fin n → Fin 2) → ℂ) (hc : t.HasCluster U) (he : t.HasEnvironment ψ) :
    (bipartitionMatrix U ψ).rank ≤ D := by
  induction hc with
  | root t => exact environment_rank t ψ he
  | left hd l r A _ ih => exact ih (descend_left hd l r A he)
  | right hd l r A _ ih => exact ih (descend_right hd l r A he)

/-- The amplitude matrix at any edge of the specified tree factors through that bond. -/
theorem rank_le_of_cluster {U : Finset (Fin n)} (t : TreeTensor n D S)
    (b : Fin D → ℂ) (h : t.HasCluster U) : (bipartitionMatrix U (t.eval b)).rank ≤ D :=
  rank_of_cluster_env t _ h ⟨fun _ => b, fun _ _ _ => rfl, fun _ => rfl⟩

private theorem separatorAux {k : ℕ} (hk : 0 < k) (t : TreeTensor n D S)
    (ψ : (Fin n → Fin 2) → ℂ) (ht : k ≤ S.card) (he : t.HasEnvironment ψ) :
    ∃ U : Finset (Fin n), t.HasCluster U ∧ k ≤ U.card ∧ U.card ≤ max 1 (2 * k - 2) ∧
      (bipartitionMatrix U ψ).rank ≤ D := by
  induction t with
  | leaf i A =>
    refine ⟨{i}, .root _, ht, ?_, environment_rank _ _ he⟩
    simp only [Finset.card_singleton]
    omega
  | @branch L R hd l r A ihl ihr =>
    by_cases hcap : (L ∪ R).card ≤ max 1 (2 * k - 2)
    · exact ⟨L ∪ R, .root _, ht, hcap, environment_rank _ _ he⟩
    rw [Finset.card_union_of_disjoint hd] at hcap
    by_cases hl : k ≤ L.card
    · obtain ⟨U, hc, h⟩ := ihl hl (descend_left hd l r A he)
      exact ⟨U, .left hd l r A hc, h⟩
    · obtain ⟨U, hc, h⟩ := ihr (by omega) (descend_right hd l r A he)
      exact ⟨U, .right hd l r A hc, h⟩

/-- Rounded balanced-edge separator. When n ≥ 2, k = ceil(n/3) is admissible. -/
theorem sharp_balanced_cut {n k D : ℕ} (hk : 0 < k) (hn : 3 * k ≤ n + 2) (hn₂ : 2 ≤ n)
    (t : TreeTensor n D Finset.univ) (boundary : Fin D → ℂ) :
    ∃ U : Finset (Fin n), t.HasCluster U ∧ k ≤ U.card ∧ k ≤ Uᶜ.card ∧
      (bipartitionMatrix U (t.eval boundary)).rank ≤ D := by
  obtain ⟨U, hc, hl, hu, hr⟩ := separatorAux hk t (t.eval boundary) (by simp; omega)
    ⟨fun _ => boundary, fun _ _ _ => rfl, fun _ => rfl⟩
  refine ⟨U, hc, hl, ?_, hr⟩
  simp only [Finset.card_compl, Fintype.card_fin]
  omega

/-- Every full binary tensor tree on at least 3k sites has an edge separating two
sets of at least k physical sites. The Schmidt rank there is at most D.
Site labels, tree topology, branch tensors, leaf tensors and boundary are arbitrary. -/
theorem balanced_cut {n k D : ℕ} (hk : 0 < k) (hn : 3 * k ≤ n)
    (t : TreeTensor n D Finset.univ) (boundary : Fin D → ℂ) :
    ∃ U : Finset (Fin n), t.HasCluster U ∧ k ≤ U.card ∧ k ≤ Uᶜ.card ∧
      (bipartitionMatrix U (t.eval boundary)).rank ≤ D := by
  exact t.sharp_balanced_cut hk (by omega) (by omega) boundary

end TreeTensor
end RigorousNN.Autoregressive
