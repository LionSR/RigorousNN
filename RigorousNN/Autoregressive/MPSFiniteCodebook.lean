/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.MPSDyadicRounding

/-! # A finite full-wavefunction codebook for normalized matrix-product states -/

namespace RigorousNN.Autoregressive.MPSPrecision

open Finset Matrix
open scoped Matrix BigOperators

noncomputable section

private abbrev Numerator (b : ℕ) := ↥(Icc (-(2 : ℤ) ^ b) ((2 : ℤ) ^ b))

private theorem card_numerator (b : ℕ) : Fintype.card (Numerator b) = 2 ^ (b + 1) + 1 := by
  rw [Fintype.card_coe, Int.card_Icc]
  have h : (2 : ℤ) ^ b + 1 - -2 ^ b = ((2 ^ (b + 1) + 1 : ℕ) : ℤ) := by
    push_cast
    rw [pow_succ]
    ring
  rw [h, Int.toNat_natCast]

/-- One bounded signed real and imaginary numerator per padded site entry. -/
private abbrev Description (d D n b : ℕ) :=
  Fin n → Fin d → Fin D → Fin D → Numerator b × Numerator b

private def complexOfCode {b : ℕ} (v : Numerator b × Numerator b) : ℂ :=
  ⟨(v.1.val : ℝ) / 2 ^ b, (v.2.val : ℝ) / 2 ^ b⟩

private theorem code_of_box {b : ℕ} {z : ℂ} (hz : DyadicUnitBox b z) :
    ∃ v : Numerator b × Numerator b, complexOfCode v = z := by
  obtain ⟨u, v, hu, hv, h₁, h₂⟩ := hz
  refine ⟨(⟨u, mem_Icc.mpr (abs_le.mp hu)⟩, ⟨v, mem_Icc.mpr (abs_le.mp hv)⟩), ?_⟩
  exact Complex.ext h₁.symm h₂.symm

private def decode {d D n b : ℕ} (hD : 0 < D) (c : Description d D n b) (w : Fin n → Fin d) :
    ℂ := MPSChainTensor.eval (fun p s i j => complexOfCode (c p s i j)) w
    ⟨0, hD⟩ ⟨0, hD⟩

private theorem card_description (d D n b : ℕ) :
    Fintype.card (Description d D n b) = (2 ^ (b + 1) + 1) ^ (2 * n * d * D ^ 2) := by
  classical
  simp only [Description, Fintype.card_pi_const, Fintype.card_prod,
    card_numerator, ← sq, ← pow_mul]
  congr 1
  ring

private theorem code_of_chain {d D n b : ℕ} (R : OBCChainTensor d D n)
    (hR : ∀ p s i j, DyadicUnitBox b (R.tensor p s i j)) :
    ∃ c : Description d D n b, decode R.bondBound_pos c = R.coeff := by
  classical
  have hz : DyadicUnitBox b (0 : ℂ) := by
    exact dyadic_zero b ▸ dyadic_box b 0 (by simp)
  have hp (p s i j) : DyadicUnitBox b (OBCChainTensor.zeroPad R p s i j) := by
    by_cases hi : i.val < R.bondDim p.castSucc <;> by_cases hj : j.val < R.bondDim p.succ <;>
      simp only [OBCChainTensor.zeroPad, Matrix.zeroPad, hi, hj, ↓reduceDIte]
    · exact hR _ _ _ _
    all_goals exact hz
  choose c hc using fun p s i j => code_of_box (hp p s i j)
  refine ⟨c, ?_⟩
  funext w
  rw [R.coeff_eq_eval_zeroPad w]
  simp only [decode, hc]

/-- A single finite set covers every normalized length-`n+1` open MPS of bond
cap `D` in global amplitude error, regardless of the input tensor gauges. -/
theorem exists_dyadic_codebook (d D n b : ℕ) (hD : 0 < D) {ε : ℝ}
    (hε : 0 ≤ ε) (hε₁ : ε ≤ 1)
    (hbits : 4 * (n + 1 : ℕ) * Real.sqrt d * D ≤ (2 : ℝ) ^ b * ε) :
    ∃ C : Finset ((Fin (n + 1) → Fin d) → ℂ),
      C.card ≤ (2 ^ (b + 1) + 1) ^ (2 * (n + 1) * d * D ^ 2) ∧
      ∀ B : OBCChainTensor d D (n + 1), star B.coeff ⬝ᵥ B.coeff = 1 →
        ∃ φ ∈ C, (∑ w, ‖φ w - B.coeff w‖ ^ 2) ≤ ε ^ 2 := by
  classical
  let C := univ.image (decode (d := d) (n := n + 1) (b := b) hD)
  refine ⟨C, ?_, ?_⟩
  · exact card_image_le.trans (by rw [card_univ, card_description])
  · intro B hB
    obtain ⟨R, _, hc, he⟩ := exists_dyadic_chain_of_bits B hB b hε hε₁ hbits
    obtain ⟨c, h⟩ := code_of_chain R hc
    exact ⟨_, mem_image_of_mem _ (mem_univ c), h ▸ he⟩

end
end RigorousNN.Autoregressive.MPSPrecision
