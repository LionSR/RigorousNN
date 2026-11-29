/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.RawAttentionDepth

/-!
# Exact reciprocals separate normalized and unnormalized feature attention

A two-key normalized linear head has output 1/(1+x) on nonnegative inputs.
A finite unnormalized attention circuit, even with arbitrary finite routing,
cannot agree with this output on an infinite set of nonnegative reals.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.ParallelIteration.RawDepth

open Polynomial
open scoped Polynomial Matrix

/-- A rational function has an exact finite raw-attention representation on
an infinite nonsingular input set precisely when it has a polynomial quotient
within the depth budget. -/
theorem rational_exact_iff (keys : Keys) (t : ℕ) (P D : ℝ[X]) {S : Set ℝ}
    (hS : S.Infinite) (hD : ∀ x ∈ S, D.eval x ≠ 0) :
    (∃ f, Circuit keys t f ∧ ∀ x ∈ S, f x = P.eval x / D.eval x) ↔
      ∃ r : ℝ[X], r.natDegree ≤ keys.arity ^ t ∧ D*r = P := by
  classical
  constructor
  · rintro ⟨f,hf,hval⟩
    obtain ⟨C,hd,hpieces⟩ := hf.degree_bound
    have hmem : P ∈ C.image (fun r => D*r) := by
      apply target_mem_pieces P _ hS
      intro x hx
      obtain ⟨r,hr,he⟩ := hpieces x
      refine ⟨D*r, Finset.mem_image.mpr ⟨r,hr,rfl⟩, ?_⟩
      rw [eval_mul, ←he, hval x hx]
      field_simp [hD x hx]
    obtain ⟨r,hr,heq⟩ := Finset.mem_image.mp hmem
    exact ⟨r,hd r hr,heq⟩
  · rintro ⟨r,hr,hprod⟩
    refine ⟨fun x => r.eval x, (polynomial_exact_iff keys t r).mpr hr, ?_⟩
    intro x hx
    rw [←hprod, eval_mul]
    field_simp [hD x hx]

/-- Fixed one-hot keys with affine query (1,x), and scalar values 1,0.
On x≥0 the unnormalized weights are nonnegative and their sum is positive. -/
noncomputable def normalizedReciprocal (x : ℝ) : ℝ :=
  let q : Matrix (Fin 1) (Fin 2) ℝ := Matrix.of fun _ => ![1,x]
  (Attention.normalizedLinearMixer q 1 *ᵥ ![1,0]) 0

theorem normalizedReciprocal_eq (x : ℝ) : normalizedReciprocal x = 1/(1+x) := by
  simp [normalizedReciprocal, Matrix.mulVec, dotProduct, Fin.sum_univ_two,
    Attention.normalizedLinearMixer_apply]

/-- Width-two normalized linear attention separates from every finite raw
attention depth and width, with either fixed or mutable keys, for exact
agreement on any infinite set of nonnegative inputs. -/
theorem normalized_reciprocal_separation (keys : Keys) (t : ℕ) {S : Set ℝ}
    (hS : S.Infinite) (hpos : ∀ x ∈ S, 0 ≤ x) :
    ¬ ∃ f, Circuit keys t f ∧ ∀ x ∈ S, f x = normalizedReciprocal x := by
  rintro ⟨f,hf,hval⟩
  have hd (x : ℝ) (hx : x ∈ S) : (1+X : ℝ[X]).eval x ≠ 0 := by
    simpa using (show (1:ℝ)+x ≠ 0 by linarith [hpos x hx])
  obtain ⟨r,_,he⟩ := (rational_exact_iff keys t 1 (1+X) hS hd).mp
    ⟨f,hf,fun x hx => by simpa [normalizedReciprocal_eq] using hval x hx⟩
  have h := congrArg (fun p : ℝ[X] => p.eval (-1)) he
  norm_num at h

end RigorousNN.Autoregressive.ParallelIteration.RawDepth
