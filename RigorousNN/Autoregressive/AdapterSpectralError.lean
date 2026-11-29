/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.RealLowRankApproximation

/-! # Irreducible and rank-truncation errors of a frozen-feature real adapter -/

@[expose] public section
namespace RigorousNN.Autoregressive.Attention

open Matrix
open scoped Matrix

variable {I J S T : Type*} [Fintype I] [Fintype J] [Fintype S] [Fintype T]

/-- The exact attainable least-squares threshold consists of the inaccessible
part of the target plus the discarded squared singular values of its
accessible projection. The projections depend only on the two designs. -/
theorem adapter_spectral_error (X : Matrix I S ℝ) (Y : Matrix T J ℝ) :
    ∃ (G : Matrix S I ℝ) (H : Matrix J T ℝ), ∀ (R : Matrix I J ℝ) (r : ℕ) (e : ℝ),
      let C := (X * G) * R * (H * Y)
      (∃ B : Matrix S T ℝ, B.rank ≤ r ∧ fitLoss R (X * B * Y) ≤ e) ↔
        fitLoss R C + singularTail C r ≤ e := by
  obtain ⟨G, H, h⟩ := adapter_least_squares X Y
  refine ⟨G, H, fun R r e => ?_⟩
  let C := (X * G) * R * (H * Y)
  dsimp only
  have hh := h R r e
  dsimp only at hh
  rw [hh]
  change (∃ B : Matrix I J ℝ, B.rank ≤ r ∧ fitLoss R C + fitLoss C B ≤ e) ↔
    fitLoss R C + singularTail C r ≤ e
  constructor
  · rintro ⟨B, hr, he⟩
    linarith only [singularTail_le_fitLoss C B r hr, he]
  · intro he
    obtain ⟨B, hr, hb⟩ := exists_fitLoss_eq_singularTail C r
    exact ⟨B, hr, by rw [hb]; exact he⟩

/-- A real adapter attains the spectral optimum for every target and budget.
Both lower and upper conclusions concern the fitted matrix in the original
observation coordinates. -/
theorem exists_optimal_spectral_adapter (X : Matrix I S ℝ) (Y : Matrix T J ℝ) :
    ∃ (G : Matrix S I ℝ) (H : Matrix J T ℝ), ∀ (R : Matrix I J ℝ) (r : ℕ),
      let C := (X * G) * R * (H * Y)
      ∃ B : Matrix S T ℝ, B.rank ≤ r ∧
        fitLoss R (X * B * Y) = fitLoss R C + singularTail C r ∧
        ∀ Z : Matrix S T ℝ, Z.rank ≤ r → fitLoss R (X * B * Y) ≤ fitLoss R (X * Z * Y) := by
  obtain ⟨G, H, h⟩ := adapter_spectral_error X Y
  refine ⟨G, H, fun R r => ?_⟩
  let C := (X * G) * R * (H * Y)
  let opt := fitLoss R C + singularTail C r
  obtain ⟨B, hr, hle⟩ := (h R r opt).mpr le_rfl
  have hmin (Z : Matrix S T ℝ) (hz : Z.rank ≤ r) : opt ≤ fitLoss R (X * Z * Y) :=
    (h R r _).mp ⟨Z, hz, le_rfl⟩
  exact ⟨B, hr, le_antisymm hle (hmin B hr), fun Z hz => hle.trans (hmin Z hz)⟩

end RigorousNN.Autoregressive.Attention
