/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SharedCoreMatrices
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.LinearAlgebra.Matrix.Rank

/-! # Exact spectral reconstruction from a finite word Hankel block -/

@[expose] public section
namespace RigorousNN.Autoregressive.SharedCore

open Finset Matrix Module
open scoped Matrix

variable {K A : Type*} [Field K] {d e : ℕ}

/-- Word Hankel block with chosen prefix and suffix dictionaries. -/
def hankelBlock (f : List A → K) (P : Fin d → List A) (S : Fin e → List A) :
    Matrix (Fin d) (Fin e) K := Matrix.of fun i j => f (P i ++ S j)

/-- Hankel block with one symbol inserted between prefix and suffix. -/
def shiftedBlock (f : List A → K) (P : Fin d → List A) (S : Fin e → List A) (a : A) :
    Matrix (Fin d) (Fin e) K := Matrix.of fun i j => f (P i ++ a :: S j)

/-- Coefficients in the prefix basis are the hidden state. The `H⁻¹` factors
therefore lie on the left in column-vector coordinates. -/
noncomputable def spectralCore (f : List A → K) (P S : Fin d → List A) :
    SharedCore K A (Fin d → K) where
  initial := (hankelBlock f P S).transpose⁻¹ *ᵥ fun j => f (S j)
  transition a := ((hankelBlock f P S).transpose⁻¹ * (shiftedBlock f P S a).transpose).mulVecLin
  readout := dotProductEquiv K _ (fun i => f (P i))

/-- The residual function represented by a coefficient vector. -/
def synthesize (f : List A → K) (P : Fin d → List A) (c : Fin d → K) : residualSpace f :=
  ∑ i, c i • (⟨residual f (P i), residual_mem f _⟩ : residualSpace f)

theorem synthesize_apply (f : List A → K) (P : Fin d → List A) (c : Fin d → K) (s : List A) :
    (synthesize f P c).val s = ∑ i, c i * f (P i ++ s) := by
  simp [synthesize, residual, Finset.sum_apply]

/-- Measurements of a residual on the suffix dictionary. -/
def observeSuffixes (f : List A → K) (S : Fin d → List A) : residualSpace f →ₗ[K] (Fin d → K) :=
  LinearMap.pi fun j => (LinearMap.proj (S j)).comp (residualSpace f).subtype

/-- Every finite measurement block is a lower bound on the dimension of
the full residual space. -/
theorem hankelBlock_rank_le (f : List A → K) [FiniteDimensional K (residualSpace f)]
    (P : Fin d → List A) (S : Fin e → List A) :
    (hankelBlock f P S).rank ≤ Module.finrank K (residualSpace f) := by
  rw [Matrix.rank_eq_finrank_span_row]
  have h : Submodule.span K (Set.range (hankelBlock f P S).row) ≤
      LinearMap.range (observeSuffixes f S) := by
    apply Submodule.span_le.mpr
    rintro _ ⟨i, rfl⟩
    exact ⟨⟨residual f (P i), residual_mem f _⟩, rfl⟩
  exact (Submodule.finrank_mono h).trans (observeSuffixes f S).finrank_range_le

theorem observe_synthesize (f : List A → K) (P : Fin d → List A) (S : Fin e → List A)
    (c : Fin d → K) :
    observeSuffixes f S (synthesize f P c) = (hankelBlock f P S).transpose *ᵥ c := by
  funext j
  change (synthesize f P c).val (S j) = _
  simp [synthesize_apply, hankelBlock, Matrix.mulVec, dotProduct, mul_comm]

/-- Inverting a full-rank block makes suffix observation injective on every
residual if the Hankel dimension is bounded by the dictionary size. -/
theorem observeSuffixes_injective (f : List A → K) (P S : Fin d → List A)
    [FiniteDimensional K (residualSpace f)] (hd : finrank K (residualSpace f) ≤ d)
    (hH : IsUnit (hankelBlock f P S).det) : Function.Injective (observeSuffixes f S) := by
  let E := observeSuffixes f S
  have hH' : IsUnit (hankelBlock f P S).transpose := by
    rw [Matrix.isUnit_iff_isUnit_det, Matrix.det_transpose]
    exact hH
  have hsur : Function.Surjective E := by
    intro y
    obtain ⟨c, hc⟩ := (Matrix.mulVec_surjective_iff_isUnit.mpr hH') y
    exact ⟨synthesize f P c, (observe_synthesize f P S c).trans hc⟩
  have hdim : finrank K (residualSpace f) = finrank K (Fin d → K) :=
    le_antisymm (by simpa using hd) (LinearMap.finrank_le_finrank_of_surjective hsur)
  exact (LinearMap.injective_iff_surjective_of_finrank_eq_finrank hdim).mpr hsur

private theorem next_observation (f : List A → K) (P S : Fin d → List A) (a : A)
    (x : Fin d → K) :
    observeSuffixes f S ((residualModel f).transition a (synthesize f P x)) =
      (shiftedBlock f P S a).transpose *ᵥ x := by
  funext j
  change (synthesize f P x).val (a :: S j) = _
  simp [synthesize_apply, shiftedBlock, Matrix.mulVec, dotProduct, mul_comm]

/-- Under a rank bound and an invertible observed block, the spectral
parameters constructed from finitely many word values recover the full series. -/
theorem spectralCore_score (f : List A → K) (P S : Fin d → List A)
    [FiniteDimensional K (residualSpace f)] (hd : finrank K (residualSpace f) ≤ d)
    (hH : IsUnit (hankelBlock f P S).det) : (spectralCore f P S).score = f := by
  let M := spectralCore f P S
  let N := residualModel f
  let H := (hankelBlock f P S).transpose
  have hinv : IsUnit H.det := by simpa [H] using hH
  have he := observeSuffixes_injective f P S hd hH
  have hinit : synthesize f P M.initial = N.initial := by
    apply he
    rw [observe_synthesize]
    change H *ᵥ (H⁻¹ *ᵥ _) = _
    rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hinv, Matrix.one_mulVec]
    rfl
  have hstep (a : A) (x : Fin d → K) :
      synthesize f P (M.transition a x) = N.transition a (synthesize f P x) := by
    apply he
    rw [observe_synthesize, next_observation]
    change H *ᵥ ((H⁻¹ * _) *ᵥ x) = _
    rw [Matrix.mulVec_mulVec, ← Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hinv, Matrix.one_mul]
  have hrun (w : List A) (x : Fin d → K) :
      synthesize f P (M.advance w x) = N.advance w (synthesize f P x) := by
    induction w generalizing x with
    | nil => rfl
    | cons a w ih => rw [advance_cons, advance_cons, ih, hstep]
  have hout (x : Fin d → K) : M.readout x = N.readout (synthesize f P x) := by
    change (fun i => f (P i)) ⬝ᵥ x = (synthesize f P x).val []
    simp [dotProduct, synthesize_apply, mul_comm]
  funext w
  change M.readout (M.advance w M.initial) = f w
  rw [hout, hrun, hinit]
  exact congrFun (residualModel_score f) w

/-- Equality of boundary measurements, the central block, and its symbol
shifts certifies equality on all words within the bounded-rank model class. -/
theorem eq_of_hankel_observations (f g : List A → K) (P S : Fin d → List A)
    [FiniteDimensional K (residualSpace f)] [FiniteDimensional K (residualSpace g)]
    (hf : finrank K (residualSpace f) ≤ d) (hg : finrank K (residualSpace g) ≤ d)
    (hH : IsUnit (hankelBlock f P S).det)
    (hp : ∀ i, f (P i) = g (P i)) (hs : ∀ j, f (S j) = g (S j))
    (hb : hankelBlock f P S = hankelBlock g P S)
    (ha : ∀ a, shiftedBlock f P S a = shiftedBlock g P S a) : f = g := by
  have hHg : IsUnit (hankelBlock g P S).det := hb ▸ hH
  have he : spectralCore f P S = spectralCore g P S := by
    unfold spectralCore
    simp only [hb, hp, hs, ha]
  exact (spectralCore_score f P S hf hH).symm.trans
    ((congrArg score he).trans (spectralCore_score g P S hg hHg))

end RigorousNN.Autoregressive.SharedCore
