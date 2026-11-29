/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Transformer
import RigorousNN.Autoregressive.WalshCutRank

/-!
# Entanglement across arbitrary cuts of the graph-state transformers

For either exact graph-state transformer, the Schmidt rank across a subsystem
is the exponential of the binary rank of the crossing adjacency matrix. The cut
can be disconnected. Internal edges contribute phases on only one side.
-/

open scoped BigOperators Matrix

namespace RigorousNN.Autoregressive

open RigorousNN.RBM

private def bitScalar (v : Fin 2) : ZMod 2 := v

private def bitPhase (a : ZMod 2) : ℂ := (-1) ^ a.val

private lemma bitPhase_add (a b : ZMod 2) :
    bitPhase (a + b) = bitPhase a * bitPhase b := by
  have h (x y : Fin 2) : (-1 : ℂ) ^ (x + y).val = (-1) ^ x.val * (-1) ^ y.val := by
    fin_cases x <;> fin_cases y <;> norm_num [Fin.add_def]
  exact h a b

private lemma bitPhase_mul (a b : ZMod 2) :
    bitPhase (a * b) = (-1 : ℂ) ^ (a.val * b.val) := by
  have h (x y : Fin 2) :
      (-1 : ℂ) ^ (x * y).val = (-1) ^ (x.val * y.val) := by
    fin_cases x <;> fin_cases y <;> norm_num [Fin.mul_def]
  exact h a b

private lemma bitPhase_mul_three (a b c : ZMod 2) :
    bitPhase (a * b * c) = (-1 : ℂ) ^ (a.val * b.val * c.val) := by
  have h (x y z : Fin 2) :
      (-1 : ℂ) ^ (x * y * z).val = (-1) ^ (x.val * y.val * z.val) := by
    fin_cases x <;> fin_cases y <;> fin_cases z <;> norm_num [Fin.mul_def]
  exact h a b c

private lemma bitPhase_sum {α : Type*} (s : Finset α) (f : α → ZMod 2) :
    bitPhase (∑ i ∈ s, f i) = ∏ i ∈ s, bitPhase (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [bitPhase]
  | insert a s ha ih => simp [Finset.sum_insert ha, Finset.prod_insert ha, bitPhase_add, ih]

private def upper {n : ℕ} (Q : Fin n → Fin n → ZMod 2) (i j : Fin n) : ZMod 2 :=
  if i < j then Q i j else 0

/-- Binary adjacency across a cut, with the source's strictly upper-triangular indexing.
The two orientations account for arbitrary placements of sites along the input sequence. -/
def crossingAdjacency {n : ℕ} (Q : Fin n → Fin n → ZMod 2) (S : Finset (Fin n)) :
    Matrix ↥Sᶜ ↥S (ZMod 2) :=
  fun j i => upper Q i j + upper Q j i

/-- Symmetric adjacency data restrict directly to the rectangular crossing matrix. -/
theorem crossingAdjacency_apply_of_symmetric {n : ℕ}
    (Q : Fin n → Fin n → ZMod 2) (hQ : ∀ i j, Q i j = Q j i)
    (S : Finset (Fin n)) (j : ↥Sᶜ) (i : S) : crossingAdjacency Q S j i = Q j i := by
  have hne : i.val ≠ j.val := fun he => (Finset.mem_compl.mp j.property) (he ▸ i.property)
  rcases lt_or_gt_of_ne hne with h | h
  · simp [crossingAdjacency, upper, h, h.asymm, hQ i j]
  · simp [crossingAdjacency, upper, h, h.asymm]

private def quadForm {α : Type*} [Fintype α] (M : α → α → ZMod 2)
    (v : α → ZMod 2) := ∑ i, ∑ j, M i j * v i * v j

private lemma quadraticPhase_eq_bitPhase {n : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (v : Fin n → Fin 2) :
    (quadraticPhaseTransformer Q).eval v = Complex.invSqrtTwo ^ n *
      bitPhase (quadForm (upper Q) (fun i => bitScalar (v i))) := by
  rw [quadraticPhaseTransformer_eval]
  congr 1
  unfold quadForm
  simp_rw [bitPhase_sum, bitPhase_mul_three]
  apply Finset.prod_congr rfl
  intro i _
  rw [Finset.prod_filter]
  apply Finset.prod_congr rfl
  intro j _
  by_cases h : i < j <;> simp [upper, h]
  rfl

private lemma sumAtCut {n : ℕ} (S : Finset (Fin n)) (f : Fin n → ZMod 2) :
    (∑ i, f i) = (∑ i : S, f i) + ∑ j : ↥Sᶜ, f j := by
  rw [Finset.sum_coe_sort, Finset.sum_coe_sort, Finset.sum_add_sum_compl]

private lemma quadForm_joinConfig {n : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (S : Finset (Fin n)) (a : ↥S → Fin 2) (b : ↥Sᶜ → Fin 2) :
    quadForm (upper Q) (fun i => bitScalar (joinConfig S a b i)) =
      quadForm (fun i j : S => upper Q i j) (fun i => bitScalar (a i)) +
        (∑ j : ↥Sᶜ, (crossingAdjacency Q S).mulVec (fun i => bitScalar (a i)) j * bitScalar (b j)) +
        quadForm (fun i j : ↥Sᶜ => upper Q i j) (fun j => bitScalar (b j)) := by
  have hcross : (∑ j : ↥Sᶜ,
      (crossingAdjacency Q S).mulVec (fun i => bitScalar (a i)) j * bitScalar (b j)) =
      (∑ i : S, ∑ j : ↥Sᶜ, upper Q i j * bitScalar (a i) * bitScalar (b j)) +
        ∑ j : ↥Sᶜ, ∑ i : S, upper Q j i * bitScalar (b j) * bitScalar (a i) := by
    unfold Matrix.mulVec dotProduct crossingAdjacency
    simp_rw [Finset.sum_mul, add_mul, Finset.sum_add_distrib]
    congr 1
    · exact Finset.sum_comm
    · apply Finset.sum_congr rfl
      intro j _
      apply Finset.sum_congr rfl
      intro i _
      ring
  rw [hcross]
  unfold quadForm
  simp_rw [sumAtCut S, Finset.sum_add_distrib]
  have ha (i : S) : joinConfig S a b i = a i := by simp [joinConfig, i.property]
  have hb (j : ↥Sᶜ) : joinConfig S a b j = b j := by
    simp [joinConfig, Finset.mem_compl.mp j.property]
  simp_rw [ha, hb]
  ac_rfl

/-- Cut entries factor into row and column phases and the crossing Walsh character.
The normalization is included in the row factor. -/
theorem quadraticPhaseTransformer_cut_factors {n : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (S : Finset (Fin n)) :
    ∃ (l : (↥S → ZMod 2) → ℂ) (r : (↥Sᶜ → ZMod 2) → ℂ),
      (∀ a, ‖l a‖ = ‖Complex.invSqrtTwo‖ ^ n) ∧ (∀ b, ‖r b‖ = 1) ∧
      bipartitionMatrix S (quadraticPhaseTransformer Q).eval =
        Matrix.of (fun (a : ↥S → ZMod 2) (b : ↥Sᶜ → ZMod 2) =>
          l a * walshRows (crossingAdjacency Q S).mulVec a b * r b) := by
  let l (a : ↥S → ZMod 2) := Complex.invSqrtTwo ^ n *
    bitPhase (quadForm (fun i j : S => upper Q i j) a)
  let r (b : ↥Sᶜ → ZMod 2) := bitPhase (quadForm (fun i j : ↥Sᶜ => upper Q i j) b)
  let M : Matrix (↥S → ZMod 2) (↥Sᶜ → ZMod 2) ℂ :=
    Matrix.of (fun a b => l a * walshRows (crossingAdjacency Q S).mulVec a b * r b)
  have hmat : bipartitionMatrix S (quadraticPhaseTransformer Q).eval =
      M := by
    ext a b
    change (quadraticPhaseTransformer Q).eval (joinConfig S a b) =
      l (fun i => bitScalar (a i)) *
        walshRows (crossingAdjacency Q S).mulVec (fun i => bitScalar (a i))
          (fun j => bitScalar (b j)) * r (fun j => bitScalar (b j))
    simp only [quadraticPhase_eq_bitPhase,
      quadForm_joinConfig, bitPhase_add, bitPhase_sum, bitPhase_mul, walshRows, l, r]
    ring
  exact ⟨l, r, fun a => by simp [l, bitPhase], fun b => by simp [r, bitPhase], hmat⟩

/-- The two-head softmax transformer's Schmidt rank across any cut is
`2 ^ rank_F₂(crossingAdjacency)`. -/
theorem quadraticPhaseTransformer_cutRank {n : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (S : Finset (Fin n)) :
    (bipartitionMatrix S (quadraticPhaseTransformer Q).eval).rank =
      2 ^ (crossingAdjacency Q S).rank := by
  obtain ⟨l, r, hl, hr, hmat⟩ := quadraticPhaseTransformer_cut_factors Q S
  rw [hmat]
  apply weightedBinaryBilinearPhase_rank (crossingAdjacency Q S) l r
  · intro a h
    have := hl a
    rw [h, norm_zero] at this
    exact (pow_ne_zero _ (norm_ne_zero_iff.mpr Complex.invSqrtTwo_ne_zero)) this.symm
  · intro b h
    simpa [h] using hr b

/-- One-head unnormalized linear attention has the same Schmidt rank, on every cut. -/
theorem quadraticPhaseLinearTransformer_cutRank {n : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (S : Finset (Fin n)) :
    (bipartitionMatrix S (quadraticPhaseLinearTransformer Q).eval).rank =
      2 ^ (crossingAdjacency Q S).rank := by
  have h : (quadraticPhaseLinearTransformer Q).eval = (quadraticPhaseTransformer Q).eval := by
    funext v
    rw [quadraticPhaseLinearTransformer_eval, quadraticPhaseTransformer_eval]
  rw [h, quadraticPhaseTransformer_cutRank]

/-- Any sampled submatrix of the crossing adjacency certifies an entanglement lower bound.
Rows or columns can be reordered or repeated. -/
theorem quadraticPhaseTransformer_cutRank_ge_of_submatrix {n r : ℕ}
    {ι κ : Type*} [Fintype κ] (Q : Fin n → Fin n → ZMod 2) (S : Finset (Fin n))
    (rows : ι → ↥Sᶜ) (cols : κ → S)
    (hr : r ≤ ((crossingAdjacency Q S).submatrix rows cols).rank) :
    2 ^ r ≤ (bipartitionMatrix S (quadraticPhaseTransformer Q).eval).rank := by
  rw [quadraticPhaseTransformer_cutRank]
  exact Nat.pow_le_pow_right (by decide) (hr.trans (Matrix.rank_submatrix_le _ _ _))

end RigorousNN.Autoregressive
