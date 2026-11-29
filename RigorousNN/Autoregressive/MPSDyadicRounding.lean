/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.MPSPerturbation

/-! # Dyadic coefficients suffice for the whole state of a normalized open tensor train -/

namespace RigorousNN.Autoregressive.MPSPrecision

open Finset Matrix
open scoped Matrix BigOperators

noncomputable section

variable {d D n : ℕ}

/-- Independently round both components down to multiples of `2⁻ᵇ`. -/
def dyadic (b : ℕ) (z : ℂ) : ℂ :=
  ⟨(⌊(2 : ℝ) ^ b * z.re⌋ : ℤ) / (2 : ℝ) ^ b,
   (⌊(2 : ℝ) ^ b * z.im⌋ : ℤ) / (2 : ℝ) ^ b⟩

@[simp] theorem dyadic_zero (b : ℕ) : dyadic b 0 = 0 := by simp [dyadic, Complex.ext_iff]

private theorem floor_gap (b : ℕ) (x : ℝ) :
    |(⌊(2 : ℝ) ^ b * x⌋ : ℤ) / (2 : ℝ) ^ b - x| ≤ 1 / (2 : ℝ) ^ b := by
  have hp : (0 : ℝ) < 2 ^ b := by positivity
  have hl := Int.floor_le ((2 : ℝ) ^ b * x)
  have hu := Int.lt_floor_add_one ((2 : ℝ) ^ b * x)
  rw [show (⌊(2 : ℝ) ^ b * x⌋ : ℤ) / (2 : ℝ) ^ b - x =
    (⌊(2 : ℝ) ^ b * x⌋ - (2 : ℝ) ^ b * x) / (2 : ℝ) ^ b by field_simp,
    abs_div, abs_of_pos hp]
  exact div_le_div_of_nonneg_right (abs_le.mpr ⟨by linarith, by linarith⟩) hp.le

theorem dyadic_error (b : ℕ) (z : ℂ) : ‖dyadic b z - z‖ ≤ 2 / (2 : ℝ) ^ b := by
  refine (Complex.norm_le_abs_re_add_abs_im _).trans ?_
  calc
    _ ≤ 1 / (2 : ℝ) ^ b + 1 / (2 : ℝ) ^ b := add_le_add (floor_gap b z.re) (floor_gap b z.im)
    _ = _ := by ring

/-- Component numerators bounded by the dyadic denominator. -/
def DyadicUnitBox (b : ℕ) (z : ℂ) : Prop :=
  ∃ u v : ℤ, |u| ≤ (2 : ℤ) ^ b ∧ |v| ≤ (2 : ℤ) ^ b ∧
    z.re = u / (2 : ℝ) ^ b ∧ z.im = v / (2 : ℝ) ^ b

private theorem floor_bound (b : ℕ) (x : ℝ) (h : |x| ≤ 1) : |⌊(2 : ℝ) ^ b * x⌋| ≤ 2 ^ b := by
  have hp : 0 ≤ (2 : ℝ) ^ b := by positivity
  have hl := mul_le_mul_of_nonneg_left (abs_le.mp h).1 hp
  have hu := mul_le_mul_of_nonneg_left (abs_le.mp h).2 hp
  apply abs_le.mpr
  constructor
  · exact Int.le_floor.mpr (by push_cast; simpa using hl)
  · have hu' : (2 : ℝ) ^ b * x ≤ 2 ^ b := by simpa only [mul_one] using hu
    exact (Int.floor_le_floor hu').trans_eq (by
      exact_mod_cast (Int.floor_intCast (R := ℝ) ((2 : ℤ) ^ b)))

theorem dyadic_box (b : ℕ) (z : ℂ) (hz : ‖z‖ ≤ 1) : DyadicUnitBox b (dyadic b z) :=
  ⟨_, _, floor_bound b z.re ((Complex.abs_re_le_norm z).trans hz),
    floor_bound b z.im ((Complex.abs_im_le_norm z).trans hz), rfl, rfl⟩

private theorem iso_mass {a b : ℕ} (T : Fin d → Matrix (Fin a) (Fin b) ℂ)
    (hT : ∑ s, (T s)ᴴ * T s = 1) (x : Fin b → ℂ) :
    (∑ s, ∑ i, ‖(T s *ᵥ x) i‖ ^ 2) = ∑ i, ‖x i‖ ^ 2 := by
  have h : ∑ s, star (T s *ᵥ x) ⬝ᵥ (T s *ᵥ x) = star x ⬝ᵥ x := by
    calc
      _ = ∑ s, star x ⬝ᵥ (((T s)ᴴ * T s) *ᵥ x) := by
        simp only [Matrix.star_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec]
      _ = star x ⬝ᵥ ((∑ s, (T s)ᴴ * T s) *ᵥ x) := by rw [Matrix.sum_mulVec, dotProduct_sum]
      _ = _ := by rw [hT, Matrix.one_mulVec]
  have hr := congrArg Complex.re h
  simpa only [dotProduct, Pi.star_apply, Complex.star_def, ← Complex.normSq_eq_conj_mul_self,
    Complex.re_sum, Complex.ofReal_re, Complex.normSq_eq_norm_sq] using hr

private theorem pad_stack {a b : ℕ} (T : Fin d → Matrix (Fin a) (Fin b) ℂ) (ha : a ≤ D)
    (hb : b ≤ D) (hT : ∑ s, (T s)ᴴ * T s = 1) :
    StackBound (fun s => Matrix.zeroPad D (T s)) 1 := by
  intro x
  let y (j : Fin b) := x (j.castLE hb)
  let z (j : Fin D) := if hj : j.val < b then y ⟨j.val, hj⟩ else 0
  have htrunc (s) : Matrix.zeroPad D (T s) *ᵥ x = Matrix.zeroPad D (T s) *ᵥ z := by
    ext i
    simp only [Matrix.mulVec, dotProduct]
    apply sum_congr rfl
    intro j _
    by_cases hj : j.val < b
    · simp [z, hj, y]
    · simp [z, hj, Matrix.zeroPad]
  have hs (s) : (∑ i, ‖(Matrix.zeroPad D (T s) *ᵥ x) i‖ ^ 2) =
      ∑ i, ‖(T s *ᵥ y) i‖ ^ 2 := by
    rw [htrunc s, Matrix.zeroPad_mulVec (T s) y hb,
      Fin.sum_castLE_extend_zero (fun i => ‖(T s *ᵥ y) i‖ ^ 2) ha]
    apply sum_congr rfl
    intro i _
    by_cases hi : i.val < a <;> simp [hi]
  simp only [hs, iso_mass T hT, one_pow, one_mul]
  rw [Fin.sum_castLE_extend_zero (fun i => ‖y i‖ ^ 2) hb]
  apply sum_le_sum
  intro i _
  split
  · exact le_rfl
  · exact sq_nonneg _

private theorem entry_norm {a b : ℕ} (T : Fin d → Matrix (Fin a) (Fin b) ℂ)
    (hT : ∑ s, (T s)ᴴ * T s = 1) (s : Fin d) (i : Fin a) (j : Fin b) : ‖T s i j‖ ≤ 1 := by
  classical
  have h := iso_mass T hT (Pi.single j 1)
  simp only [Matrix.mulVec_single_one] at h
  have he : (∑ z : Fin b, ‖(Pi.single j (1 : ℂ) : Fin b → ℂ) z‖ ^ 2) = 1 := by
    simp [Pi.single_apply, apply_ite]
  rw [he] at h
  have hle : ‖T s i j‖ ^ 2 ≤ ∑ s, ∑ i, ‖(T s).col j i‖ ^ 2 :=
    (single_le_sum (fun i _ => sq_nonneg ((T s).col j i |> norm)) (mem_univ i)).trans
      (single_le_sum (fun s _ => sum_nonneg (s := univ) fun i _ => sq_nonneg ‖(T s).col j i‖)
        (mem_univ s))
  rw [h] at hle
  nlinarith [norm_nonneg (T s i j)]

/-- Rounding preserves the exact list of virtual bond dimensions. -/
def roundChain (b : ℕ) (A : OBCChainTensor d D n) : OBCChainTensor d D n :=
  { A with tensor := fun p s => (A.tensor p s).map (dyadic b) }

private theorem rounded_pad (b : ℕ) (A : OBCChainTensor d D n) (p : Fin n) (s : Fin d)
    (i j : Fin D) :
    OBCChainTensor.zeroPad (roundChain b A) p s i j =
      dyadic b (OBCChainTensor.zeroPad A p s i j) := by
  by_cases hi : i.val < A.bondDim p.castSucc <;> by_cases hj : j.val < A.bondDim p.succ <;>
    simp [roundChain, OBCChainTensor.zeroPad, Matrix.zeroPad, hi, hj]


/-- Every normalized positive-length open MPS has a bounded dyadic approximation
with no increase at any bond. The error is summed over all physical words. -/
theorem exists_dyadic_chain (B : OBCChainTensor d D (n + 1))
    (hB : star B.coeff ⬝ᵥ B.coeff = 1) (b : ℕ) :
    ∃ R : OBCChainTensor d D (n + 1), (∀ k, R.bondDim k ≤ B.bondDim k) ∧
      (∀ p s i j, DyadicUnitBox b (R.tensor p s i j)) ∧
      (∑ w, ‖R.coeff w - B.coeff w‖ ^ 2) ≤
        ((1 + Real.sqrt d * D * (2 / (2 : ℝ) ^ b)) ^ (n + 1) - 1) ^ 2 := by
  classical
  obtain ⟨A, hAB, hbond, hiso⟩ := B.exists_isometric_coeff_eq_of_norm hB
  let R := roundChain b A
  let δ := Real.sqrt d * D * (2 / (2 : ℝ) ^ b)
  have hδ : 0 ≤ δ := by dsimp [δ]; positivity
  have hq (p) : StackBound (OBCChainTensor.zeroPad A p) 1 :=
    pad_stack (A.tensor p) (A.bondDim_le p.castSucc) (A.bondDim_le p.succ) (hiso p)
  have he (p) : StackBound (OBCChainTensor.zeroPad R p - OBCChainTensor.zeroPad A p) δ := by
    apply stackBound_of_entrywise
    intro s i j
    change ‖OBCChainTensor.zeroPad (roundChain b A) p s i j - _‖ ≤ _
    rw [rounded_pad]
    exact dyadic_error b _
  let z : Fin D := ⟨0, B.bondBound_pos⟩
  let x : Fin D → ℂ := Pi.single z 1
  have hx : ‖(WithLp.toLp 2 x : EuclideanSpace ℂ (Fin D))‖ = 1 := by
    apply (sq_eq_sq₀ (norm_nonneg _) zero_le_one).mp
    simp [x]
  have herr := (chain_perturbation _ _ _ x hδ hq he).2
  rw [hx, mul_one] at herr
  let F := chainField (OBCChainTensor.zeroPad R) x - chainField (OBCChainTensor.zeroPad A) x
  have ev (C : OBCChainTensor d D (n + 1)) w :
      chainField (OBCChainTensor.zeroPad C) x w z = C.coeff w := by
    rw [C.coeff_eq_eval_zeroPad]
    simp only [chainField, x, Matrix.mulVec_single_one]
    rfl
  have hF w : F w z = R.coeff w - B.coeff w := by
    change chainField _ x w z - chainField _ x w z = _
    rw [ev, ev, hAB]
  refine ⟨R, hbond, fun p s i j => dyadic_box b _ (entry_norm _ (hiso p) s i j), ?_⟩
  calc
    _ = ∑ w, ‖F w z‖ ^ 2 := by simp only [hF]
    _ ≤ ∑ w, ∑ j, ‖F w j‖ ^ 2 := sum_le_sum fun w _ =>
      single_le_sum (fun j _ => sq_nonneg ‖F w j‖) (mem_univ z)
    _ = familyNorm F ^ 2 := (familyNorm_sq F).symm
    _ ≤ _ := pow_le_pow_left₀ (familyNorm_nonneg F) herr 2

/-- A sufficient fractional-bit budget for a prescribed global amplitude error. -/
theorem exists_dyadic_chain_of_bits (B : OBCChainTensor d D (n + 1))
    (hB : star B.coeff ⬝ᵥ B.coeff = 1) (b : ℕ) {ε : ℝ} (_hε : 0 ≤ ε) (hε₁ : ε ≤ 1)
    (hbits : 4 * (n + 1 : ℕ) * Real.sqrt d * D ≤ (2 : ℝ) ^ b * ε) :
    ∃ R : OBCChainTensor d D (n + 1), (∀ k, R.bondDim k ≤ B.bondDim k) ∧
      (∀ p s i j, DyadicUnitBox b (R.tensor p s i j)) ∧
      (∑ w, ‖R.coeff w - B.coeff w‖ ^ 2) ≤ ε ^ 2 := by
  obtain ⟨R, hb, hg, he⟩ := exists_dyadic_chain B hB b
  refine ⟨R, hb, hg, he.trans ?_⟩
  let δ := Real.sqrt d * D * (2 / (2 : ℝ) ^ b)
  have hδ : 0 ≤ δ := by dsimp [δ]; positivity
  have hδn : (n + 1 : ℕ) * δ ≤ ε / 2 := by
    dsimp [δ]
    have hp : 0 < (2 : ℝ) ^ b := by positivity
    rw [show (↑(n + 1) : ℝ) * (Real.sqrt d * D * (2 / (2 : ℝ) ^ b)) =
      (2 * (n + 1 : ℕ) * Real.sqrt d * D) / (2 : ℝ) ^ b by ring, div_le_iff₀ hp]
    linarith
  have hl := product_error_le_linear hδ (n + 1) (hδn.trans (by linarith))
  have hp : 1 ≤ (1 + δ) ^ (n + 1) := one_le_pow₀ (by linarith)
  apply pow_le_pow_left₀ (sub_nonneg.mpr hp)
  linarith

end
end RigorousNN.Autoregressive.MPSPrecision
