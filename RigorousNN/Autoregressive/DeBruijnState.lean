/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.DeBruijnBoundary
import RigorousNN.Autoregressive.GraphBoundaryRank
import RigorousNN.Autoregressive.TreeGraphSeparation

/-!
# An explicit sparse graph state requiring near-exponential tree bond dimension

Take the undirected binary de Bruijn graph on `n=2^d` qubits. Each vertex has
at most four neighbors. Its canonical routes and bounded degree give a rank
obstruction of order `n/log n` in the exponent, for every binary tensor tree.
-/

namespace RigorousNN.Autoregressive.DeBruijn

open Finset
open RigorousNN.Autoregressive

/-- Little-endian binary expansion bijects the site indices with the words. -/
def siteEquiv (d : ℕ) : Vertex d ≃ Fin (2 ^ d) :=
  ((Equiv.refl (Fin d)).arrowCongr finTwoEquiv.symm).trans finFunctionFinEquiv

/-- Numerical formula for the binary site label, with coordinate zero the
least significant bit. -/
theorem siteEquiv_value {d : ℕ} (p : Vertex d) :
    (siteEquiv d p).val = ∑ j, (p j).toNat * 2 ^ j.val := by
  rw [siteEquiv, Equiv.trans_apply, finFunctionFinEquiv_apply]
  apply Finset.sum_congr rfl
  intro j _
  change (finTwoEquiv.symm (p j)).val * 2 ^ j.val = _
  cases p j <;> rfl

/-- Explicit loopless, symmetric de Bruijn adjacency used in the graph phase. -/
def phase (d : ℕ) := GraphBoundary.phase (siteEquiv d) Adj

/-- Shift a new bit into the first coordinate, discarding the last. -/
private def shiftBack {d : ℕ} (p : Vertex d) (b : Bool) : Vertex d := fun j =>
  if h : j.val = 0 then b else p ⟨j.val - 1, by omega⟩

private theorem predecessor {d : ℕ} (hd : 0 < d) (p q : Vertex d) (b : Bool)
    (h : p = shiftIn q b) : q = shiftBack p (q ⟨0, hd⟩) := by
  funext j
  by_cases hj : j.val = 0
  · have he : j = ⟨0, hd⟩ := Fin.ext hj
    simp [he, shiftBack]
  · have h₁ : j.val - 1 + 1 = j.val := by omega
    have h₂ : j.val - 1 + 1 < d := by omega
    simp only [shiftBack, hj, ↓reduceDIte, h, shiftIn, h₂]
    congr 1
    exact Fin.ext h₁.symm

/-- The two forward shifts and two backward shifts exhaust the neighbors,
possibly with coincidences at short or periodic words. -/
theorem degree_le_four {d : ℕ} (p : Vertex d) : (univ.filter (Adj p)).card ≤ 4 := by
  classical
  by_cases hd : 0 < d
  · let succ := univ.image (shiftIn p)
    let pred := univ.image (shiftBack p)
    have hs : univ.filter (Adj p) ⊆ succ ∪ pred := by
      intro q hq
      rcases (mem_filter.mp hq).2.2 with ⟨b, rfl⟩ | ⟨b, hb⟩
      · exact mem_union_left _ (mem_image_of_mem _ (mem_univ b))
      · exact mem_union_right _ (mem_image.mpr ⟨_, mem_univ _, (predecessor hd p q b hb).symm⟩)
    have hsucc : succ.card ≤ 2 := card_image_le.trans_eq (by decide)
    have hpred : pred.card ≤ 2 := card_image_le.trans_eq (by decide)
    exact ((card_le_card hs).trans (card_union_le _ _)).trans (by omega)
  · obtain rfl : d = 0 := by omega
    exact (card_le_univ _).trans (by decide)

/-- At most two undirected edges per vertex on average. -/
theorem edge_count_le (d : ℕ) : (phaseEdges (phase d)).card ≤ 2 * (2 ^ d) := by
  have h := GraphBoundary.twice_edges_le (siteEquiv d) Adj (fun _ _ => adj_comm) degree_le_four
  change 2 * (phaseEdges (phase d)).card ≤ 2 ^ d * 4 at h
  omega

/-- An inner boundary vertex gives a nonzero column of the cut matrix, and
every row of that matrix has support at most four. -/
theorem boundary_le_rank {d : ℕ} (S : Finset (Fin (2 ^ d))) :
    (boundary (S.map (siteEquiv d).symm.toEmbedding)).card ≤
      (crossingAdjacency (phase d) S).rank * 4 :=
  GraphBoundary.boundary_le_rank_mul (siteEquiv d) Adj (fun _ _ => adj_comm) degree_le_four S

/-- Cut rank controls the number of ordered pairs separated by the cut. -/
theorem cut_product_le {d : ℕ} (S : Finset (Fin (2 ^ d))) :
    S.card * Sᶜ.card ≤ (crossingAdjacency (phase d) S).rank * 4 * d * 2 ^ d := by
  let T := S.map (siteEquiv d).symm.toEmbedding
  have hs : T.card = S.card := card_map _
  have hc : Tᶜ.card = Sᶜ.card := by simp [card_compl, hs, Vertex]
  have h := routed_boundary_bound T
  rw [hs, hc] at h
  exact h.trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (boundary_le_rank S)))

private theorem third_product {a b n : ℕ} (hab : a + b = n)
    (ha : n / 3 ≤ a) (hb : n / 3 ≤ b) : 2 * (n - 2) * n ≤ 9 * (a * b) := by
  let k := n / 3
  have hk : n - 2 ≤ 3 * k := by dsimp [k]; omega
  have hk' : 2 * n ≤ 3 * (n - k) := by dsimp [k]; omega
  have hp : k * (n - k) ≤ a * b := by
    obtain ⟨x, hx⟩ := Nat.exists_eq_add_of_le ha
    obtain ⟨y, hy⟩ := Nat.exists_eq_add_of_le hb
    change a = k + x at hx
    change b = k + y at hy
    have hn : n - k = k + x + y := by omega
    rw [hx, hy, hn]
    nlinarith
  calc
    _ = (n - 2) * (2 * n) := by ring
    _ ≤ (3 * k) * (3 * (n - k)) := Nat.mul_le_mul hk hk'
    _ = 9 * (k * (n - k)) := by ring
    _ ≤ _ := Nat.mul_le_mul_left _ hp

/-- Integer ceiling of `(2^d - 2)/(18d)` for positive word length. -/
def treeRankBound (d : ℕ) : ℕ := (2 ^ d - 2 + (18 * d - 1)) / (18 * d)

private theorem ceil_bound {l h r : ℕ} (hpos : 0 < h) (hle : l ≤ h * r) :
    (l + (h - 1)) / h ≤ r := by
  apply Nat.le_of_lt_succ
  apply (Nat.div_lt_iff_lt_mul hpos).mpr
  calc
    _ < h * r + h := by omega
    _ = _ := by simp [Nat.succ_mul, Nat.mul_comm]

/-- A balanced cut has binary rank at least the ceiling of `(n-2)/(18d)`.
The factor eighteen uses both sides' full sizes. -/
theorem third_rank {d : ℕ} (hd : 2 ≤ d) (S : Finset (Fin (2 ^ d)))
    (hin : 2 ^ d / 3 ≤ S.card) (hout : 2 ^ d / 3 ≤ Sᶜ.card) :
    treeRankBound d ≤ (crossingAdjacency (phase d) S).rank := by
  have hab : S.card + Sᶜ.card = 2 ^ d := by simp
  have h := (third_product hab hin hout).trans (Nat.mul_le_mul_left 9 (cut_product_le S))
  apply ceil_bound (by omega : 0 < 18 * d)
  apply Nat.le_of_mul_le_mul_right (c := 2 * 2 ^ d) _ (by positivity)
  calc
    _ = 2 * (2 ^ d - 2) * 2 ^ d := by ring
    _ ≤ _ := h
    _ = _ := by ring

/-- An explicit linear-size, three-hidden-layer ReLU graph-state amplitude
versus every complex binary tensor tree, allowing any topology and leaf order. -/
theorem relu_tree_separation (d : ℕ) (hd : 2 ≤ d) :
    let n := 2 ^ d
    let r := treeRankBound d
    let net := sparseGraphReLUNet (phase d)
    net.hiddenUnits ≤ 6 * n + 1 ∧ net.nonzeroParameters ≤ 20 * n + 1 ∧
    ∀ (D : ℕ) (tree : TreeTensor n D Finset.univ) (b : Fin D → ℂ),
      1 - (D : ℝ) / 2 ^ r ≤
        ∑ v, ‖(net.eval FNN.relu (FNN.bitEmbed v) 0 : ℂ) - tree.eval b v‖ ^ 2 := by
  dsimp only
  have he := edge_count_le d
  refine ⟨?_, ?_, fun D tree b => ?_⟩
  · rw [sparseGraphReLUNet_hiddenUnits]
    omega
  · exact (sparseGraphReLUNet_parameters _).trans (by omega)
  have hn : 4 ≤ 2 ^ d := (Nat.pow_le_pow_right (by decide) hd : 2 ^ 2 ≤ 2 ^ d)
  simp only [sparseGraphReLUNet_eval]
  exact tree_error_of_balanced_rank (k := 2 ^ d / 3) (by omega) (by omega)
    (phase d) (fun S => third_rank hd S) D tree b

/-- On 65536 explicitly labeled sites a linear-parameter ReLU representation
forces squared coefficient error at least one half for every binary tree
of bond dimension at most 2^227. -/
theorem explicit_65536_half_error :
    let net := sparseGraphReLUNet (phase 16)
    net.hiddenUnits ≤ 393217 ∧ net.nonzeroParameters ≤ 1310721 ∧
      ∀ (D : ℕ) (tree : TreeTensor (2 ^ 16) D Finset.univ) (b : Fin D → ℂ), D ≤ 2 ^ 227 →
        1 / 2 ≤ ∑ v, ‖(net.eval FNN.relu (FNN.bitEmbed v) 0 : ℂ) - tree.eval b v‖ ^ 2 := by
  obtain ⟨hwidth, hparams, herr⟩ := relu_tree_separation 16 (by decide)
  refine ⟨hwidth.trans_eq (by decide), hparams.trans_eq (by decide), fun D tree b hD => ?_⟩
  have hx := herr D tree b
  rw [show treeRankBound 16 = 228 by decide] at hx
  have hreal : (D : ℝ) ≤ 2 ^ 227 := by exact_mod_cast hD
  refine le_trans ?_ hx
  rw [le_sub_comm, div_le_iff₀ (by positivity)]
  nlinarith only [hreal]

end RigorousNN.Autoregressive.DeBruijn
