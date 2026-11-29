/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.GenericMatrixRanks
import RigorousNN.Autoregressive.SchmidtApproximation
import RigorousNN.Autoregressive.UniversalTreeWidth

/-! # Sharp worst-case tree tensor width, even for constant-magnitude phase states -/

namespace RigorousNN.Autoregressive

open RBM

private theorem infinite_norm_level {c : ℂ} (hc : c ≠ 0) :
    ({z : ℂ | ‖z‖ = ‖c‖} : Set ℂ).Infinite := by
  let g := fun (x : ℝ) => c * (Circle.exp x : ℂ)
  have hg : Set.InjOn g (Set.Ico 0 Real.pi) := by
    intro x hx y hy h
    apply Circle.exp_injOn_Ico (by linarith [Real.pi_pos] : Real.pi - 0 ≤ 2 * Real.pi) hx hy
    apply Subtype.ext
    exact mul_left_cancel₀ hc h
  apply Set.Infinite.mono (s := g '' Set.Ico 0 Real.pi) ?_ ((Set.Ico_infinite Real.pi_pos).image hg)
  rintro _ ⟨x, _, rfl⟩
  simp [g]

/-- Constant magnitudes coexist with maximal Schmidt *rank* simultaneously
at all cuts. No requirement is placed on the nonzero Schmidt coefficients. -/
theorem exists_phase_all_cut_ranks (n : ℕ) :
    ∃ ψ : (Fin n → Fin 2) → ℂ,
      (∀ v, ‖ψ v‖ ^ 2 = (2 : ℝ)⁻¹ ^ n) ∧ (∑ v, ‖ψ v‖ ^ 2 = 1) ∧
      ∀ S : Finset (Fin n), (bipartitionMatrix S ψ).rank = min (2 ^ S.card) (2 ^ Sᶜ.card) := by
  let T := {z : ℂ | ‖z‖ = ‖Complex.invSqrtTwo ^ n‖}
  obtain ⟨ψ, hmag, hr⟩ := exists_simultaneous_full_rank
    (fun S : Finset (Fin n) => ↥S → Fin 2) (fun S => ↥Sᶜ → Fin 2)
    (fun S => (cutConfigEquiv S).toEmbedding) T
    (infinite_norm_level (pow_ne_zero n Complex.invSqrtTwo_ne_zero))
  have hm (v) : ‖ψ v‖ ^ 2 = (2 : ℝ)⁻¹ ^ n := by
    have h := hmag v
    change ‖ψ v‖ = ‖Complex.invSqrtTwo ^ n‖ at h
    rw [h, norm_pow, ← pow_mul, Nat.mul_comm n 2, pow_mul, Complex.norm_invSqrtTwo_sq]
  refine ⟨ψ, hm, ?_, fun S => ?_⟩
  · simp_rw [hm]
    simp [nsmul_eq_mul]
  · have hM : (Matrix.of fun i j => ψ ((cutConfigEquiv S).toEmbedding (i,j))) =
        bipartitionMatrix S ψ := by rfl
    simpa only [hM, Fintype.card_fun, Fintype.card_fin, Fintype.card_coe] using hr S

/-- The best-layout worst-case exact tensor-tree bond is 2^ceil(n/3) for n≥2.
A single normalized constant-magnitude wavefunction witnesses the lower bound
against all layouts, and also attains its exact threshold. -/
theorem exists_phase_sharp_tree_width {n : ℕ} (hn : 2 ≤ n) :
    ∃ ψ : (Fin n → Fin 2) → ℂ,
      (∀ v, ‖ψ v‖ ^ 2 = (2 : ℝ)⁻¹ ^ n) ∧ (∑ v, ‖ψ v‖ ^ 2 = 1) ∧
      ∀ D : ℕ, (∃ (t : TreeTensor n D Finset.univ) (b : Fin D → ℂ), t.eval b = ψ) ↔
        2 ^ ((n + 2) / 3) ≤ D := by
  obtain ⟨ψ, hm, hu, hr⟩ := exists_phase_all_cut_ranks n
  obtain ⟨t₀, h₀⟩ := universal_tree_width (n := n) (by omega)
  obtain ⟨t₁, b₁, hshape, heval⟩ := h₀ ψ
  refine ⟨ψ, hm, hu, fun D => ⟨?_, ?_⟩⟩
  · rintro ⟨t, b, he⟩
    obtain ⟨S, _, hl, hc, ht⟩ := t.sharp_balanced_cut (k := (n + 2) / 3) (by omega) (by omega) hn b
    rw [he, hr] at ht
    exact (le_min (Nat.pow_le_pow_right (by decide : 0 < 2) hl)
      (Nat.pow_le_pow_right (by decide : 0 < 2) hc)).trans ht
  · intro hd
    have hs := (t₀.sameLayout_iff_cluster_ranks ψ).mp ⟨t₁, b₁, hshape, heval⟩
    obtain ⟨t₂, b₂, _, he₂⟩ := (t₀.sameLayout_iff_cluster_ranks ψ).mpr
      fun U hU => (hs U hU).trans hd
    exact ⟨t₂, b₂, he₂⟩

end RigorousNN.Autoregressive
