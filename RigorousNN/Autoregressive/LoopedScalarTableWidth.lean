/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedRadixStencil
public import RigorousNN.FNN.ScalarTableWidth

/-!
# Exact shallow width of the scalar attention neighborhood code

For the normalized scalar rounded head, ordered `m`-symbol neighborhoods form
an evenly spaced grid of `m³` distinct reals. With zero observation noise, a
ReLU hidden layer equipped with a free affine skip can represent every
real-valued table on these neighborhoods if and only if its width is at least
`m³−2`.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape.Scalar

open RigorousNN.FNN.ScalarTableWidth

private theorem eval_scale {h : ℕ} (o s : ℝ) (a b c : Fin h → ℝ) (factor x : ℝ) :
    FNN.ScalarTableWidth.eval o s a b c (factor*x) =
      FNN.ScalarTableWidth.eval o (s*factor) (fun j => a j*factor) b c x := by
  simp [FNN.ScalarTableWidth.eval, mul_assoc]

private noncomputable def layout {A : Type*} {m : ℕ} (e : A ≃ Fin m) (hm : 2 ≤ m) :
    (A × A × A) ≃ Fin (m^3-2+2) := by
  classical
  let := Fintype.ofEquiv (Fin m) e.symm
  have hm3 := Nat.pow_le_pow_left hm 3
  have hsize : m^3-2+2 = m^3 := by omega
  let f (t : A × A × A) : Fin (m^3-2+2) := ⟨packed e.toEmbedding t, by
    have hh := packed_le e.toEmbedding t hm
    unfold intervals at hh
    omega⟩
  apply Equiv.ofBijective f
  apply (Fintype.bijective_iff_injective_and_card f).mpr
  refine ⟨fun s t he => packed_injective e.toEmbedding (by omega) (congrArg Fin.val he), ?_⟩
  have hcard : Fintype.card A = m := by simpa using Fintype.card_congr e
  rw [Fintype.card_fin, hsize]
  simp [hcard, pow_succ, Nat.mul_assoc]

private theorem encoder_grid {A : Type*} {m : ℕ} (e : A ≃ Fin m) (hm : 2 ≤ m)
    (t : A × A × A) :
    stencilEncoder e.toEmbedding t = ((intervals m : ℝ)⁻¹) * ((layout e hm t).val : ℝ) := by
  have hs := stencilEncoder_eq e.toEmbedding hm t
  have hh := Nat.pow_le_pow_left hm 3
  have hp : (intervals m : ℝ) ≠ 0 := by
    exact_mod_cast (show intervals m ≠ 0 by unfold intervals; omega)
  change _ = (intervals m : ℝ)⁻¹ * (packed e.toEmbedding t : ℝ)
  rw [← hs, ← mul_assoc, inv_mul_cancel₀ hp, one_mul]

/-- Universal table interpolation by a shallow ReLU readout with affine skip
has the exact worst-case width `m³−2` on this scalar head. -/
theorem stencil_readout_width_iff {A : Type*} {m : ℕ} (e : A ≃ Fin m) (hm : 2 ≤ m) (h : ℕ) :
    (∀ y : A × A × A → ℝ, ∃ (o s : ℝ) (a b c : Fin h → ℝ),
      ∀ t, FNN.ScalarTableWidth.eval o s a b c (stencilEncoder e.toEmbedding t) = y t) ↔
    m ^ 3 - 2 ≤ h := by
  have hwidth := all_tables_width_iff (m^3-2) h
  let p := layout e hm
  have hs (t : A × A × A) : stencilEncoder e.toEmbedding t =
      (intervals m : ℝ)⁻¹ * (p t).val := encoder_grid e hm t
  constructor
  · intro hfit
    apply hwidth.mp
    intro y
    obtain ⟨o,s,a,b,c,hy⟩ := hfit (fun t => y (p t).val)
    refine ⟨o,s*(intervals m : ℝ)⁻¹,fun j => a j*(intervals m : ℝ)⁻¹,b,c,fun k hk => ?_⟩
    let i : Fin (m^3-2+2) := ⟨k,hk⟩
    have hh := hy (p.symm i)
    rw [hs, p.apply_symm_apply, eval_scale] at hh
    exact hh
  · intro hn y
    let labels (k : ℕ) := if hk : k < m^3-2+2 then y (p.symm ⟨k,hk⟩) else 0
    obtain ⟨o,s,a,b,c,hy⟩ := hwidth.mpr hn labels
    refine ⟨o,s*intervals m,fun j => a j*intervals m,b,c,fun t => ?_⟩
    rw [← eval_scale, stencilEncoder_eq e.toEmbedding hm]
    change FNN.ScalarTableWidth.eval o s a b c ((p t).val : ℝ) = y t
    rw [hy (p t).val (p t).isLt]
    simp [labels, (p t).isLt]

end RigorousNN.Autoregressive.LoopedTape.Scalar
