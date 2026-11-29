/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.RobustLogOdds

/-!
# The cost of sharing key banks across attention heads

Multi-query attention shares keys across all heads. Grouped-query attention
shares them within groups. We measure the row distributions before value
readout, with a fixed finite bank and arbitrary real query/key coordinates.
Stacking the heads makes the minimum common width exactly the ordinary rank
of all reference log odds taken together. Sharing arbitrary groups cannot
always decrease total key coordinates per token, even with log-odds error.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Attention

open Finset Matrix

/-- Put the query rows of all heads into a single matrix. -/
def stackHeads {H m n : ℕ} (P : Fin H → Matrix (Fin m) (Fin n) ℝ) :
    Matrix (Fin (H * m)) (Fin n) ℝ :=
  Matrix.of fun k j => P (finProdFinEquiv.symm k).1 (finProdFinEquiv.symm k).2 j

/-- Select the query rows of one head from a stacked matrix. -/
def headRows {H m n : ℕ} (A : Matrix (Fin (H * m)) (Fin n) ℝ) (h : Fin H) :
    Matrix (Fin m) (Fin n) ℝ := Matrix.of fun i j => A (finProdFinEquiv (h,i)) j

/-- Unstacking a family restores its original head. -/
theorem headRows_stackHeads {H m n : ℕ} (P : Fin H → Matrix (Fin m) (Fin n) ℝ) (h : Fin H) :
    headRows (stackHeads P) h = P h := by
  ext i j
  simp only [stackHeads,headRows,Matrix.of_apply,Equiv.symm_apply_apply]

private theorem head_softmax {H m n : ℕ} (A : Matrix (Fin (H * m)) (Fin n) ℝ) (h : Fin H) :
    headRows (softmax A) h = softmax (headRows A h) := by rfl

private theorem head_logOdds {H m n : ℕ} (A : Matrix (Fin (H * m)) (Fin n) ℝ) (h : Fin H)
    (ref : Fin n) : headRows (logOdds A ref) h = logOdds (headRows A h) ref := by rfl

/-- Row selection commutes with a shared right factor. -/
theorem headRows_mul {H m n r : ℕ} (A : Matrix (Fin (H * m)) (Fin r) ℝ)
    (B : Matrix (Fin r) (Fin n) ℝ) (h : Fin H) :
    headRows (A * B) h = headRows A h * B := by rfl

/-- Minimum width when all heads use one key bank (multi-query attention).
The reference column can be any key. Zero width covers uniform rows. -/
theorem multiQuery_min_width {H m n : ℕ} (P : Fin H → Matrix (Fin m) (Fin n) ℝ) (ref : Fin n)
    (hp : ∀ h i j, 0 < P h i j) (hs : ∀ h i, ∑ j, P h i j = 1) :
    let width := (logOdds (stackHeads P) ref).rank
    (∃ (Q : Fin H → Matrix (Fin m) (Fin width) ℝ) (K : Matrix (Fin n) (Fin width) ℝ),
      ∀ h, softmax (Q h * K.transpose) = P h) ∧
    ∀ (r : ℕ) (Q : Fin H → Matrix (Fin m) (Fin r) ℝ) (K : Matrix (Fin n) (Fin r) ℝ),
      (∀ h, softmax (Q h * K.transpose) = P h) → width ≤ r := by
  obtain ⟨existsOne,lower⟩ := softmax_min_dimension (stackHeads P) ref
    (fun i j => hp _ _ j) (fun i => hs _ _)
  constructor
  · obtain ⟨U,K,hU⟩ := existsOne
    refine ⟨headRows U,K,fun h => ?_⟩
    rw [← headRows_mul, ← head_softmax, hU, headRows_stackHeads]
  · intro r Q K hQ
    apply lower r (stackHeads Q) K
    ext i j
    obtain ⟨⟨h,t⟩,rfl⟩ := finProdFinEquiv.surjective i
    change softmax (headRows (stackHeads Q) h * K.transpose) t j = _
    rw [headRows_stackHeads, hQ]
    simp only [stackHeads, Matrix.of_apply, Equiv.symm_apply_apply]

/-- A grouped key bank at total coordinate cost `G * r` is a shared key bank
of that dimension, by putting each query in its group's coordinate block. -/
theorem pack_grouped_heads {H m n G r : ℕ} (group : Fin H → Fin G)
    (Q : Fin H → Matrix (Fin m) (Fin r) ℝ) (K : Fin G → Matrix (Fin n) (Fin r) ℝ) :
    ∃ (U : Matrix (Fin (H * m)) (Fin (G * r)) ℝ) (V : Matrix (Fin n) (Fin (G * r)) ℝ),
      ∀ h, headRows (U * V.transpose) h = Q h * (K (group h)).transpose := by
  let u (hi : Fin H × Fin m) (gc : Fin G × Fin r) :=
    if gc.1 = group hi.1 then Q hi.1 hi.2 gc.2 else 0
  let v (j : Fin n) (gc : Fin G × Fin r) := K gc.1 j gc.2
  let U := Matrix.of fun i c => u (finProdFinEquiv.symm i) (finProdFinEquiv.symm c)
  let V := Matrix.of fun j c => v j (finProdFinEquiv.symm c)
  refine ⟨U,V,fun h => ?_⟩
  ext i j
  simp only [headRows, Matrix.of_apply, Matrix.mul_apply, Matrix.transpose_apply]
  rw [← finProdFinEquiv.sum_comp (fun c => U (finProdFinEquiv (h,i)) c * V j c),
    Fintype.sum_prod_type]
  simp only [U,V,u,v,Matrix.of_apply,Equiv.symm_apply_apply,ite_mul,zero_mul]
  simp [Finset.sum_ite_irrel]

/-- For every head count, independent width and allowed reference-log-odds
error there are `H` individually width-`d` heads for which *any* assignment
to `G` key banks of common width `r` requires `H * d ≤ G * r`.
The same keys are presented to all heads, with `d` query rows per head. -/
theorem grouped_query_total_width {H d : ℕ} {ε : ℝ} (hε : 0 ≤ ε) :
    ∃ P : Fin H → Matrix (Fin d) (Fin (H * d + 1)) ℝ,
      (∀ h, ∃ (Q : Matrix (Fin d) (Fin d) ℝ) (K : Matrix (Fin (H * d + 1)) (Fin d) ℝ),
        softmax (Q * K.transpose) = P h) ∧
      ∀ (G r : ℕ) (group : Fin H → Fin G) (Q : Fin H → Matrix (Fin d) (Fin r) ℝ)
        (K : Fin G → Matrix (Fin (H * d + 1)) (Fin r) ℝ),
        (∀ h i j, |logOdds (softmax (Q h * (K (group h)).transpose)) 0 i j -
          logOdds (P h) 0 i j| ≤ ε) → H * d ≤ G * r := by
  let t := 4 * ((H * d : ℕ) : ℝ) * (ε + Real.log 2) + 1
  let S := softplusScores (H * d) t
  refine ⟨headRows (softmax S),fun h => ?_,?_⟩
  · refine ⟨1,(headRows S h).transpose,?_⟩
    simp [head_softmax]
  · intro G r group Q K herr
    obtain ⟨U,V,hpack⟩ := pack_grouped_heads group Q K
    apply softplus_logOdds_require_width (t := t) hε (by dsimp [t]; linarith) U V
    intro i j
    obtain ⟨⟨h,a⟩,rfl⟩ := finProdFinEquiv.surjective i
    change |headRows (logOdds (softmax (U * V.transpose)) 0) h a j -
      headRows (logOdds (softmax S) 0) h a j| ≤ _
    rw [head_logOdds, head_softmax, hpack, head_logOdds]
    exact herr h a j

end RigorousNN.Autoregressive.Attention
