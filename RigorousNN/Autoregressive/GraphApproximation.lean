/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.FlatSchmidtSpectrum
import RigorousNN.Autoregressive.GraphCutRank

/-!
# Approximate Schmidt rank for graph-state transformers

Across each cut the repeated Walsh frequencies have equal multiplicity. The normalized
cut marginal is therefore a scalar multiple of a projection. Its support size is the
exponential of the binary crossing rank, giving an exact fidelity law at each cut.
-/

open scoped BigOperators Matrix ComplexOrder

namespace RigorousNN.Autoregressive

open RigorousNN.RBM

private lemma mul_star_eq_norm_sq (z : ℂ) : z * star z = (‖z‖ ^ 2 : ℝ) := by
  rw [Complex.sq_norm]
  exact Complex.mul_conj _

/-- Uniform row magnitudes, column phases, and equal frequency multiplicities give
a flat nonzero spectrum for the (possibly rectangular) weighted Walsh matrix. -/
private theorem weightedWalsh_flat {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq Y]
    (f : X → Y → ZMod 2) (l : X → ℂ) (r : (Y → ZMod 2) → ℂ)
    {s : ℝ} (hs : 0 < s) (hl : ∀ x, ‖l x‖ = s) (hr : ∀ y, ‖r y‖ = 1)
    {k : ℕ} (hk : 0 < k)
    (hf : ∀ x, (Finset.univ.filter fun z => f z = f x).card = k) :
    let C := Matrix.of (fun x y => l x * walshRows f x y * r y)
    ∃ μ : ℝ, 0 < μ ∧ (C * Cᴴ) * (C * Cᴴ) = (μ : ℂ) • (C * Cᴴ) := by
  classical
  let C := Matrix.of (fun x y => l x * walshRows f x y * r y)
  let m : ℝ := 2 ^ Fintype.card Y
  have hG (x z : X) : (C * Cᴴ) x z =
      if f x = f z then l x * star (l z) * (m : ℂ) else 0 := by
    calc
      _ = l x * star (l z) * (walshRows f * (walshRows f)ᴴ) x z := by
        rw [Matrix.mul_apply, Matrix.mul_apply, Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro y _
        have hyr : r y * star (r y) = 1 := by rw [mul_star_eq_norm_sq, hr]; norm_num
        simp only [C, Matrix.conjTranspose_apply, Matrix.of_apply, star_mul']
        linear_combination l x * walshRows f x y * star (l z) * star (walshRows f z y) * hyr
      _ = _ := by rw [walshRows_gram]; split_ifs <;> simp [m]
  refine ⟨s ^ 2 * m * k, by dsimp [m]; positivity, ?_⟩
  change (C * Cᴴ) * (C * Cᴴ) = ((s ^ 2 * m * k : ℝ) : ℂ) • (C * Cᴴ)
  ext x z
  rw [Matrix.mul_apply, Matrix.smul_apply]
  simp_rw [hG]
  by_cases hxz : f x = f z
  · rw [ite_eq_left hxz]
    have heq : ∀ t : X,
        (if f x = f t then l x * star (l t) * (m : ℂ) else 0) *
          (if f t = f z then l t * star (l z) * (m : ℂ) else 0) =
        if f t = f x then (s ^ 2 : ℝ) * (m : ℂ) * (l x * star (l z) * (m : ℂ)) else 0 := by
      intro t
      by_cases ht : f t = f x
      · simp only [ite_eq_left ht, ite_eq_left ht.symm, ite_eq_left (ht.trans hxz)]
        have hlt := mul_star_eq_norm_sq (l t)
        rw [hl] at hlt
        push_cast at *
        linear_combination l x * star (l z) * (m : ℂ) ^ 2 * hlt
      · simp [ht, Ne.symm ht]
    simp_rw [heq]
    rw [← Finset.sum_filter, Finset.sum_const, hf, nsmul_eq_mul, smul_eq_mul]
    push_cast
    ring
  · rw [ite_eq_right hxz, smul_zero]
    apply Finset.sum_eq_zero
    intro t _
    by_cases ht : f x = f t
    · have htz : f t ≠ f z := fun hz => hxz (ht.trans hz)
      rw [ite_eq_right htz, mul_zero]
    · simp [ht]

private theorem graphCut_flat {n : ℕ} (Q : Fin n → Fin n → ZMod 2) (S : Finset (Fin n)) :
    let C := bipartitionMatrix S (quadraticPhaseTransformer Q).eval
    ∃ μ : ℝ, 0 < μ ∧ (C * Cᴴ) * (C * Cᴴ) = (μ : ℂ) • (C * Cᴴ) := by
  classical
  obtain ⟨l, r, hl, hr, hC⟩ := quadraticPhaseTransformer_cut_factors Q S
  let F := (crossingAdjacency Q S).mulVecLin
  let k := (Finset.univ.filter fun z => F z = F 0).card
  have hk : 0 < k := Finset.card_pos.mpr ⟨0, Finset.mem_filter.mpr ⟨Finset.mem_univ _, rfl⟩⟩
  have hf (x : ↥S → ZMod 2) : (Finset.univ.filter fun z => F z = F x).card = k :=
    AddMonoidHom.card_fiber_eq_of_mem_range F ⟨x, rfl⟩ ⟨0, rfl⟩
  have hs : 0 < ‖Complex.invSqrtTwo‖ ^ n := pow_pos (norm_pos_iff.mpr Complex.invSqrtTwo_ne_zero) _
  have h := weightedWalsh_flat (crossingAdjacency Q S).mulVec l r hs hl hr hk hf
  dsimp only
  rw [hC]
  exact h

private lemma graphCut_unit {n : ℕ} (Q : Fin n → Fin n → ZMod 2) (S : Finset (Fin n)) :
    ‖Matrix.toEuclid (bipartitionMatrix S (quadraticPhaseTransformer Q).eval)‖ ^ 2 = 1 := by
  rw [EuclideanSpace.norm_sq_eq]
  calc
    _ = ∑ v, ‖(quadraticPhaseTransformer Q).eval v‖ ^ 2 :=
      Fintype.sum_equiv (cutConfigEquiv S) _ _ (fun _ => rfl)
    _ = _ := (quadraticPhaseTransformer Q).norm_sq_eq_one

/-- For arbitrary cuts, all nonzero eigenvalues of the reduced density matrix coincide:
multiplying the marginal by itself rescales it by the reciprocal Schmidt rank. -/
theorem quadraticPhaseTransformer_flat_marginal {n : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (S : Finset (Fin n)) :
    let C := bipartitionMatrix S (quadraticPhaseTransformer Q).eval
    (C * Cᴴ) * (C * Cᴴ) = ((((2 : ℝ) ^ (crossingAdjacency Q S).rank)⁻¹ : ℝ) : ℂ) • (C * Cᴴ) := by
  obtain ⟨μ, hμ, hflat⟩ := graphCut_flat Q S
  have hs := (flatGram_spectral_cap _ hμ hflat (graphCut_unit Q S)).1
  rw [quadraticPhaseTransformer_cutRank] at hs
  push_cast at hs
  have heq : μ = ((2 : ℝ) ^ (crossingAdjacency Q S).rank)⁻¹ := by
    field_simp
    exact hs
  simpa [heq] using hflat

/-- Every candidate's squared overlap at an arbitrary graph cut obeys the Schmidt-rank
budget. For a unit candidate this is its fidelity. -/
theorem quadraticPhaseTransformer_cut_overlap_le {n d : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (S : Finset (Fin n)) (ψ : (Fin n → Fin 2) → ℂ) (hψ : (bipartitionMatrix S ψ).rank ≤ d) :
    ‖∑ v, star ((quadraticPhaseTransformer Q).eval v) * ψ v‖ ^ 2 ≤
      (d : ℝ) / 2 ^ (crossingAdjacency Q S).rank * ∑ v, ‖ψ v‖ ^ 2 := by
  have hflat := quadraticPhaseTransformer_flat_marginal Q S
  let γ := ((2 : ℝ) ^ (crossingAdjacency Q S).rank)⁻¹
  have hγ : 0 < γ := by dsimp [γ]; positivity
  have hG := (flatGram_spectral_cap _ hγ hflat (graphCut_unit Q S)).2
  rw [div_eq_inv_mul]
  exact cut_overlap_le S _ _ γ hγ.le hG hψ

/-- Squared-error lower bound at any graph cut, allowing unnormalized wavefunctions. -/
theorem quadraticPhaseTransformer_cut_error_ge {n d : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (S : Finset (Fin n)) (ψ : (Fin n → Fin 2) → ℂ) (hψ : (bipartitionMatrix S ψ).rank ≤ d) :
    1 - (d : ℝ) / 2 ^ (crossingAdjacency Q S).rank ≤
      ∑ v, ‖(quadraticPhaseTransformer Q).eval v - ψ v‖ ^ 2 :=
  squaredError_ge_of_overlap _ _ (quadraticPhaseTransformer Q).norm_sq_eq_one _ (by positivity)
    (quadraticPhaseTransformer_cut_overlap_le Q S ψ hψ)

/-- The maximum squared overlap over unit wavefunctions of cut rank at most `k` is
exactly `k/2^r` for `1 ≤ k ≤ 2^r`, where `r` is the binary crossing rank. The
candidates are expressed as their unrestricted coefficient matrices at this single cut. -/
theorem quadraticPhaseTransformer_optimal_cut_fidelity {n k : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (S : Finset (Fin n)) (hk₁ : 1 ≤ k) (hk : k ≤ 2 ^ (crossingAdjacency Q S).rank) :
    let C := bipartitionMatrix S (quadraticPhaseTransformer Q).eval
    IsGreatest {s : ℝ | ∃ B : Matrix (↥S → Fin 2) (↥Sᶜ → Fin 2) ℂ,
      ‖Matrix.toEuclid B‖ ^ 2 = 1 ∧ B.rank ≤ k ∧ ‖(Cᴴ * B).trace‖ ^ 2 = s}
      (k / (2 : ℝ) ^ (crossingAdjacency Q S).rank) := by
  rw [← quadraticPhaseTransformer_cutRank Q S] at hk
  dsimp only
  rw [div_eq_mul_inv]
  exact flatGram_optimal_fidelity _ (by positivity) (quadraticPhaseTransformer_flat_marginal Q S)
    (graphCut_unit Q S) hk₁ hk

/-- The one-head linear-attention graph-state realization obeys the same robust
approximation obstruction as its two-head softmax counterpart. -/
theorem quadraticPhaseLinearTransformer_cut_error_ge {n d : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (S : Finset (Fin n)) (ψ : (Fin n → Fin 2) → ℂ) (hψ : (bipartitionMatrix S ψ).rank ≤ d) :
    1 - (d : ℝ) / 2 ^ (crossingAdjacency Q S).rank ≤
      ∑ v, ‖(quadraticPhaseLinearTransformer Q).eval v - ψ v‖ ^ 2 := by
  simpa only [quadraticPhaseLinearTransformer_eval, quadraticPhaseTransformer_eval] using
    quadraticPhaseTransformer_cut_error_ge Q S ψ hψ

end RigorousNN.Autoregressive
