/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import TNLean.MPS.Tensor.VaryingBond.IsometricChain

/-!
# Finite-precision propagation over all configurations of a tensor train

An isometric site acts jointly on its physical outputs. Measuring this joint
operator avoids a separate worst-case bound for each configuration.
-/

namespace RigorousNN.Autoregressive.MPSPrecision

open Finset Matrix
open scoped Matrix BigOperators

noncomputable section

variable {d D n : ℕ}

/-- ℓ² norm over every physical configuration and every bond coordinate. -/
def familyNorm {X : Type*} [Fintype X] (f : X → Fin D → ℂ) : ℝ :=
  ‖(WithLp.toLp 2 (fun p : X × Fin D => f p.1 p.2) : EuclideanSpace ℂ (X × Fin D))‖

@[simp] theorem familyNorm_sq {X : Type*} [Fintype X] (f : X → Fin D → ℂ) :
    familyNorm f ^ 2 = ∑ x, ∑ j, ‖f x j‖ ^ 2 := by
  simp [familyNorm, EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type]

theorem familyNorm_nonneg {X : Type*} [Fintype X] (f : X → Fin D → ℂ) :
    0 ≤ familyNorm f := norm_nonneg _

theorem familyNorm_add_le {X : Type*} [Fintype X] (f g : X → Fin D → ℂ) :
    familyNorm (f + g) ≤ familyNorm f + familyNorm g := norm_add_le
      (WithLp.toLp 2 (fun p : X × Fin D => f p.1 p.2)) (WithLp.toLp 2 (fun p => g p.1 p.2))

/-- Bound on the stacked operator consisting of all matrices at one site. -/
def StackBound (Q : Fin d → Matrix (Fin D) (Fin D) ℂ) (ρ : ℝ) : Prop :=
  ∀ x : Fin D → ℂ, (∑ a, ∑ i, ‖(Q a *ᵥ x) i‖ ^ 2) ≤ ρ ^ 2 * ∑ i, ‖x i‖ ^ 2

private def consEquiv (d n : ℕ) : (Fin d × (Fin n → Fin d)) ≃ (Fin (n + 1) → Fin d) where
  toFun p := Fin.cons p.1 p.2
  invFun v := (v 0, Fin.tail v)
  left_inv p := by simp [Fin.tail_cons]
  right_inv v := Fin.cons_self_tail v

private def extend (Q : Fin d → Matrix (Fin D) (Fin D) ℂ) (f : (Fin n → Fin d) → Fin D → ℂ)
    (v : Fin (n + 1) → Fin d) := Q (v 0) *ᵥ f (Fin.tail v)

private theorem extend_norm (Q : Fin d → Matrix (Fin D) (Fin D) ℂ) {ρ : ℝ}
    (hρ : 0 ≤ ρ) (h : StackBound Q ρ) (f : (Fin n → Fin d) → Fin D → ℂ) :
    familyNorm (extend Q f) ≤ ρ * familyNorm f := by
  rw [← sq_le_sq₀ (familyNorm_nonneg _) (mul_nonneg hρ (familyNorm_nonneg _)),
    familyNorm_sq, mul_pow, familyNorm_sq]
  rw [← (consEquiv d n).sum_comp (fun v => ∑ i, ‖extend Q f v i‖ ^ 2), Fintype.sum_prod_type]
  simp only [consEquiv, Equiv.coe_fn_mk, extend, Fin.cons_zero, Fin.tail_cons]
  rw [sum_comm, mul_sum]
  exact sum_le_sum fun v _ => h (f v)

/-- Hidden vector for all words of a fixed length, using TNLean's ordered
chain contraction. -/
def chainField (Q : MPSChainTensor d D n) (x : Fin D → ℂ) (v : Fin n → Fin d) : Fin D → ℂ :=
  MPSChainTensor.eval Q v *ᵥ x

private theorem chainField_succ (Q : MPSChainTensor d D (n + 1)) (x : Fin D → ℂ) :
    chainField Q x = extend (Q 0) (chainField (fun j => Q j.succ) x) := by
  funext v
  rw [chainField, MPSChainTensor.eval_succ, ← Matrix.mulVec_mulVec]
  rfl

private theorem extend_sub (Q S : Fin d → Matrix (Fin D) (Fin D) ℂ)
    (f g : (Fin n → Fin d) → Fin D → ℂ) :
    extend S g - extend Q f = extend Q (g - f) + extend (S - Q) g := by
  funext v
  simp only [extend, Pi.sub_apply, Pi.add_apply, Matrix.mulVec_sub, Matrix.sub_mulVec]
  abel

private theorem normL2_zero (Q : MPSChainTensor d D 0) (x : Fin D → ℂ) :
    familyNorm (chainField Q x) = ‖(WithLp.toLp 2 x : EuclideanSpace ℂ (Fin D))‖ := by
  apply (sq_eq_sq₀ (familyNorm_nonneg _) (norm_nonneg _)).mp
  simp [familyNorm_sq, EuclideanSpace.norm_sq_eq, chainField]

/-- If the exact sites are joint contractions and the errors in their stacked
operators are bounded by `δ`, the error of the complete wavefunction grows
by at most `(1+δ)^n-1` times the boundary norm. -/
theorem chain_perturbation (n : ℕ) (Q S : MPSChainTensor d D n) (x : Fin D → ℂ)
    {δ : ℝ} (hδ : 0 ≤ δ) (hq : ∀ p, StackBound (Q p) 1)
    (he : ∀ p, StackBound (S p - Q p) δ) :
    familyNorm (chainField Q x) ≤ ‖(WithLp.toLp 2 x : EuclideanSpace ℂ (Fin D))‖ ∧
    familyNorm (chainField S x - chainField Q x) ≤
      ((1 + δ) ^ n - 1) * ‖(WithLp.toLp 2 x : EuclideanSpace ℂ (Fin D))‖ := by
  induction n with
  | zero =>
    have h : chainField S x = chainField Q x := by funext v; simp [chainField]
    rw [normL2_zero Q x, h, sub_self]
    simp [familyNorm]
    rfl
  | succ n ih =>
    let Q' : MPSChainTensor d D n := fun p => Q p.succ
    let S' : MPSChainTensor d D n := fun p => S p.succ
    let f := chainField Q' x
    let g := chainField S' x
    obtain ⟨hf, hdiff⟩ := ih Q' S' (fun p => hq p.succ) (fun p => he p.succ)
    have hg : familyNorm g ≤ familyNorm (g - f) + familyNorm f :=
      by simpa only [sub_add_cancel] using familyNorm_add_le (g - f) f
    rw [chainField_succ, chainField_succ S, extend_sub]
    constructor
    · exact (show familyNorm (extend (Q 0) f) ≤ familyNorm f by
        simpa only [one_mul] using extend_norm (Q 0) zero_le_one (hq 0) f).trans hf
    · calc
        _ ≤ familyNorm (extend (Q 0) (g - f)) + familyNorm (extend (S 0 - Q 0) g) :=
          familyNorm_add_le _ _
        _ ≤ familyNorm (g - f) + δ * familyNorm g := add_le_add
          (by simpa using extend_norm (Q 0) zero_le_one (hq 0) (g - f))
          (extend_norm _ hδ (he 0) g)
        _ ≤ _ := by
          have hqf : familyNorm f ≤ _ := hf
          have heg : familyNorm (g - f) ≤ _ := hdiff
          have hb := mul_le_mul_of_nonneg_left (hg.trans (add_le_add heg hqf)) hδ
          rw [pow_succ]
          nlinarith only [heg, hb]

/-- Entrywise perturbations of size `η` give joint operator perturbation
at most `sqrt(d) D η` for physical alphabet size `d` and bond dimension `D`. -/
theorem stackBound_of_entrywise (Q : Fin d → Matrix (Fin D) (Fin D) ℂ) {η : ℝ}
    (h : ∀ a i j, ‖Q a i j‖ ≤ η) :
    StackBound Q (Real.sqrt d * D * η) := by
  intro x
  have hrow (a i) : ‖(Q a *ᵥ x) i‖ ^ 2 ≤ (D * η ^ 2) * ∑ j, ‖x j‖ ^ 2 := by
    have htri : ‖(Q a *ᵥ x) i‖ ≤ ∑ j, ‖Q a i j‖ * ‖x j‖ := by
      simpa only [Matrix.mulVec, dotProduct, norm_mul] using
        (norm_sum_le (s := univ) (f := fun j => Q a i j * x j))
    have hc : (∑ j, ‖Q a i j‖ ^ 2) ≤ D * η ^ 2 := by
      simpa using sum_le_sum (s := univ) (fun j _ => pow_le_pow_left₀ (norm_nonneg _) (h a i j) 2)
    exact ((sq_le_sq₀ (norm_nonneg _) (sum_nonneg fun j _ => by positivity)).mpr htri).trans
      ((sum_mul_sq_le_sq_mul_sq univ (fun j => ‖Q a i j‖) (fun j => ‖x j‖)).trans
        (mul_le_mul_of_nonneg_right hc (sum_nonneg fun j _ => sq_nonneg _)))
  calc
    _ ≤ ∑ _a : Fin d, ∑ _i : Fin D, (D * η ^ 2) * ∑ j, ‖x j‖ ^ 2 :=
      sum_le_sum fun a _ => sum_le_sum fun i _ => hrow a i
    _ = _ := by
      simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_pow,
        Real.sq_sqrt (Nat.cast_nonneg d)]
      ring

/-- A linear bound with explicit constants in the small-error regime. -/
theorem product_error_le_linear {δ : ℝ} (hδ : 0 ≤ δ) (n : ℕ) (h : n * δ ≤ 1 / 2) :
    (1 + δ) ^ n - 1 ≤ 2 * n * δ := by
  have hx (k : ℕ) : (1 + δ) ^ k * (1 - k * δ) ≤ 1 := by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [pow_succ, Nat.cast_succ, mul_assoc]
      refine (mul_le_mul_of_nonneg_left ?_ (by positivity)).trans ih
      nlinarith [mul_nonneg (Nat.cast_nonneg k : (0 : ℝ) ≤ k) (sq_nonneg δ), sq_nonneg δ]
  have hpos : 0 < 1 - n * δ := by linarith
  apply (le_of_mul_le_mul_right (a := 1 - n * δ) ?_ hpos)
  have hz : 0 ≤ (n * δ) * (1 - 2 * (n * δ)) :=
    mul_nonneg (mul_nonneg (Nat.cast_nonneg n) hδ) (by linarith)
  nlinarith only [hx n, hz]

end
end RigorousNN.Autoregressive.MPSPrecision
