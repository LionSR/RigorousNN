/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.FDeriv.Pi
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import RigorousNN.NN.ExternalMemory

/-!
# The gradient of attention

Attention with a scale, a mask and dropout factors (`AttentionScheme`) is
`O = (P ∘ Z) V` with `P = softmax (mask (scale • Q Kᵀ))`. Let `φ` be a function of the output with
the gradient `dO`. `AttentionScheme.hasFDerivAt_loss` proves the formulas of Dao et al. for the
gradient of `φ` with respect to the inputs:

* `dV = (P ∘ Z)ᵀ dO`,
* `dS = P ∘ (dP - D)` with `dP = Z ∘ (dO Vᵀ)` and `Dᵢ = ⟨dOᵢ, Oᵢ⟩`,
* `dQ = scale • dS K` and `dK = scale • dSᵀ Q`.

The inputs are words in the slow memory of `RigorousNN.NN.ExternalMemory`, so that
`FlashAttentionBackward` can use these formulas as they are.

## References

* [DFERR22] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré, *FlashAttention: Fast and
  Memory-Efficient Exact Attention with IO-Awareness*, arXiv:2205.14135, Appendix B.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

/-- The parameters of attention that are not trained. -/
structure AttentionScheme (N : ℕ) where
  /-- The factor of the scores, usually `1 / √d`. -/
  scale : ℝ
  /-- The pairs of a query and a key that are kept. The other scores are set to `-∞`. -/
  mask : Fin N → Fin N → Bool
  /-- The dropout factors, `0` or `1 / (1 - p)`. -/
  drop : Fin N → Fin N → ℝ

namespace AttentionScheme

variable {N d : ℕ} {X : Type} (σ : AttentionScheme N)

/-- The exponential of the scaled score, and `0` for an excluded pair. -/
noncomputable def expScore (m : AttentionAddr N d X → ℝ) (i j : Fin N) : ℝ :=
  if σ.mask i j then Real.exp (σ.scale * scoreOf m i j) else 0

/-- The attention probabilities. A row without visible keys is `0`. -/
noncomputable def prob (m : AttentionAddr N d X → ℝ) (i j : Fin N) : ℝ :=
  σ.expScore m i j / ∑ l, σ.expScore m i l

/-- The output. -/
noncomputable def out (m : AttentionAddr N d X → ℝ) (i : Fin N) (c : Fin d) : ℝ :=
  ∑ j, σ.prob m i j * σ.drop i j * m (.v j c)

/-- The gradient with respect to the probabilities. -/
def gradP (m : AttentionAddr N d X → ℝ) (dO : Fin N → Fin d → ℝ) (i j : Fin N) : ℝ :=
  (∑ c, dO i c * m (.v j c)) * σ.drop i j

/-- The gradient with respect to the scaled scores. -/
noncomputable def gradS (m : AttentionAddr N d X → ℝ) (dO : Fin N → Fin d → ℝ) (i j : Fin N) :
    ℝ :=
  σ.prob m i j * (σ.gradP m dO i j - ∑ c, dO i c * σ.out m i c)

/-- The gradient with respect to the queries. -/
noncomputable def gradQ (m : AttentionAddr N d X → ℝ) (dO : Fin N → Fin d → ℝ) (i : Fin N)
    (c : Fin d) : ℝ :=
  σ.scale * ∑ j, σ.gradS m dO i j * m (.k j c)

/-- The gradient with respect to the keys. -/
noncomputable def gradK (m : AttentionAddr N d X → ℝ) (dO : Fin N → Fin d → ℝ) (j : Fin N)
    (c : Fin d) : ℝ :=
  σ.scale * ∑ i, σ.gradS m dO i j * m (.q i c)

/-- The gradient with respect to the values. -/
noncomputable def gradV (m : AttentionAddr N d X → ℝ) (dO : Fin N → Fin d → ℝ) (j : Fin N)
    (c : Fin d) : ℝ :=
  ∑ i, σ.prob m i j * σ.drop i j * dO i c

lemma expScore_nonneg (m : AttentionAddr N d X → ℝ) (i j : Fin N) : 0 ≤ σ.expScore m i j := by
  unfold expScore; split_ifs <;> positivity

/-- `Dᵢ` is also the sum of `P ∘ dP` over the row ([DFERR22], equation for `Dᵢ`). -/
lemma sum_prob_mul_gradP (m : AttentionAddr N d X → ℝ) (dO : Fin N → Fin d → ℝ) (i : Fin N) :
    ∑ j, σ.prob m i j * σ.gradP m dO i j = ∑ c, dO i c * σ.out m i c := by
  simp only [gradP, out, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- The output is an average with softmax weights over the visible keys, with the dropout factors in
the values. -/
lemma out_eq_softAvg (m : AttentionAddr N d X → ℝ) (i : Fin N) (c : Fin d) :
    σ.out m i c = softAvg (fun j => σ.scale * scoreOf m i j) (fun j c => σ.drop i j * m (.v j c))
      (Finset.univ.filter fun j => σ.mask i j) c := by
  simp only [out, prob, expScore, softAvg, Finset.sum_filter, Finset.sum_div]
  refine Finset.sum_congr rfl fun j _ => ?_
  split_ifs <;> ring

/-- Attention without scale, mask and dropout. -/
def plain (N : ℕ) : AttentionScheme N := ⟨1, fun _ _ => true, fun _ _ => 1⟩

/-- Without scale, mask and dropout the output is `softmax (Q Kᵀ) V`. -/
lemma plain_out (m : AttentionAddr N d X → ℝ) (i : Fin N) :
    (plain N).out m i = attentionOut m i := by
  ext c
  simp [plain, out, prob, expScore, attentionOut, softAvg, Finset.sum_div, div_mul_eq_mul_div]

variable [Fintype X]

/-- The coordinate at an address. -/
noncomputable abbrev coord (a : AttentionAddr N d X) : (AttentionAddr N d X → ℝ) →L[ℝ] ℝ :=
  ContinuousLinearMap.proj a

/-- The derivative of the scaled score. -/
noncomputable def scoreDeriv (m : AttentionAddr N d X → ℝ) (i j : Fin N) :
    (AttentionAddr N d X → ℝ) →L[ℝ] ℝ :=
  σ.scale • ∑ c, (m (.q i c) • coord (.k j c) + m (.k j c) • coord (.q i c))

lemma hasFDerivAt_expScore (m : AttentionAddr N d X → ℝ) (i j : Fin N) :
    HasFDerivAt (fun m => σ.expScore m i j) (σ.expScore m i j • σ.scoreDeriv m i j) m := by
  unfold expScore
  split_ifs
  · have h : HasFDerivAt (fun m : AttentionAddr N d X → ℝ => σ.scale * scoreOf m i j)
        (σ.scoreDeriv m i j) m := by
      refine HasFDerivAt.const_mul (HasFDerivAt.fun_sum fun c _ => ?_) σ.scale
      exact (hasFDerivAt_apply (𝕜 := ℝ) (AttentionAddr.q i c) m).mul
        (hasFDerivAt_apply (𝕜 := ℝ) (AttentionAddr.k j c) m)
    exact h.exp
  · simpa using hasFDerivAt_const (0 : ℝ) m

/-- **The derivative of the softmax.** -/
lemma hasFDerivAt_prob (m : AttentionAddr N d X → ℝ) (i j : Fin N) :
    HasFDerivAt (fun m => σ.prob m i j)
      (σ.prob m i j • (σ.scoreDeriv m i j - ∑ l, σ.prob m i l • σ.scoreDeriv m i l)) m := by
  by_cases hij : σ.mask i j
  · have hpos : 0 < ∑ l, σ.expScore m i l :=
      Finset.sum_pos' (fun l _ => σ.expScore_nonneg m i l)
        ⟨j, Finset.mem_univ _, by simp only [expScore, hij, ite_true]; positivity⟩
    have h := (σ.hasFDerivAt_expScore m i j).mul
      ((hasDerivAt_inv hpos.ne').comp_hasFDerivAt m
        (HasFDerivAt.fun_sum fun l (_ : l ∈ Finset.univ) => σ.hasFDerivAt_expScore m i l))
    have h' : HasFDerivAt (fun m => σ.prob m i j) _ m := h
    convert h' using 1
    ext δ
    simp only [prob, smul_apply, sub_apply, sum_apply, add_apply, smul_eq_mul,
      Function.comp_apply]
    simp only [div_mul_eq_mul_div, ← Finset.sum_div]
    field_simp
    ring
  · have h0 : ∀ m : AttentionAddr N d X → ℝ, σ.prob m i j = 0 := fun m => by
      simp [prob, expScore, hij]
    simp only [h0, zero_smul]
    exact hasFDerivAt_const (0 : ℝ) m

/-- The linear form with the coefficients `dQ`, `dK`, `dV`. -/
noncomputable def inputForm (dQ dK dV : Fin N → Fin d → ℝ) :
    (AttentionAddr N d X → ℝ) →L[ℝ] ℝ :=
  ∑ i, ∑ c, (dQ i c • coord (.q i c) + dK i c • coord (.k i c) + dV i c • coord (.v i c))

/-- The derivative of the output, paired with `dO`. -/
lemma hasFDerivAt_pairing (m : AttentionAddr N d X → ℝ) (dO : Fin N → Fin d → ℝ) :
    HasFDerivAt (fun m => ∑ i, ∑ c, dO i c * σ.out m i c)
      (inputForm (σ.gradQ m dO) (σ.gradK m dO) (σ.gradV m dO)) m := by
  have h : HasFDerivAt (fun m => ∑ i, ∑ c, dO i c * σ.out m i c) _ m :=
    HasFDerivAt.fun_sum fun i _ => HasFDerivAt.fun_sum fun c _ => HasFDerivAt.const_mul
      (HasFDerivAt.fun_sum fun j _ => ((σ.hasFDerivAt_prob m i j).mul_const (σ.drop i j)).mul
        (hasFDerivAt_apply (𝕜 := ℝ) (AttentionAddr.v j c) m)) (dO i c)
  refine h.congr_fderiv ?_
  ext δ
  set ds : Fin N → Fin N → ℝ := fun i j => σ.scoreDeriv m i j δ with hds
  -- The derivative in the direction `δ`, in terms of the derivatives of the scores.
  have e1 : ∀ i, ∑ c, dO i c * ∑ j, (σ.prob m i j * σ.drop i j * δ (.v j c) + m (.v j c) *
      (σ.drop i j * (σ.prob m i j * (ds i j - ∑ l, σ.prob m i l * ds i l)))) =
      ∑ c, ∑ j, σ.prob m i j * σ.drop i j * dO i c * δ (.v j c) +
        ∑ j, σ.gradS m dO i j * ds i j := by
    intro i
    have h1 : ∑ j, σ.gradS m dO i j * ds i j =
        ∑ j, σ.gradP m dO i j * (σ.prob m i j * (ds i j - ∑ l, σ.prob m i l * ds i l)) := by
      simp only [gradS, ← σ.sum_prob_mul_gradP m dO i, mul_sub, sub_mul, Finset.sum_sub_distrib]
      congr 1
      · exact Finset.sum_congr rfl fun j _ => by ring
      · simp only [← mul_assoc]
        rw [← Finset.sum_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [mul_comm (σ.prob m i j), ← mul_assoc]
        simp only [mul_comm]
    rw [h1]
    simp only [gradP, Finset.sum_add_distrib, Finset.mul_sum, mul_add, Finset.sum_mul]
    congr 1
    · exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
    · rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  have e2 : ∀ i j, ds i j =
      σ.scale * ∑ c, (m (.q i c) * δ (.k j c) + m (.k j c) * δ (.q i c)) := fun i j => by
    simp [hds, scoreDeriv]
  simp only [sum_apply, add_apply,
    smul_apply, sub_apply, smul_eq_mul, inputForm,
    ContinuousLinearMap.proj_apply]
  refine (Finset.sum_congr rfl fun i _ => e1 i).trans ?_
  simp only [e2, gradQ, gradK, gradV, Finset.sum_add_distrib, Finset.mul_sum, mul_add,
    Finset.sum_mul]
  have s1 : ∑ i, ∑ j, ∑ c, σ.gradS m dO i j * (σ.scale * (m (.q i c) * δ (.k j c))) =
      ∑ j, ∑ c, ∑ i, σ.scale * (σ.gradS m dO i j * m (.q i c)) * δ (.k j c) := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  have s2 : ∑ i, ∑ j, ∑ c, σ.gradS m dO i j * (σ.scale * (m (.k j c) * δ (.q i c))) =
      ∑ i, ∑ c, ∑ j, σ.scale * (σ.gradS m dO i j * m (.k j c)) * δ (.q i c) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  have s3 : ∑ i, ∑ c, ∑ j, σ.prob m i j * σ.drop i j * dO i c * δ (.v j c) =
      ∑ j, ∑ c, ∑ i, σ.prob m i j * σ.drop i j * dO i c * δ (.v j c) := by
    simp only [Finset.sum_comm (s := Finset.univ (α := Fin d))]
    rw [Finset.sum_comm]
  rw [s1, s2, s3]
  ring

/-- **The gradient of attention** ([DFERR22], Section "Memory-efficient backward pass"). If `φ` has
the gradient `dO` at the output, the derivative of `φ ∘ out` with respect to the inputs is given by
`dQ`, `dK` and `dV`. -/
theorem hasFDerivAt_loss (m : AttentionAddr N d X → ℝ) {φ : (Fin N → Fin d → ℝ) → ℝ}
    {L : (Fin N → Fin d → ℝ) →L[ℝ] ℝ} (hφ : HasFDerivAt φ L (σ.out m)) :
    let dO := fun i c => L (Pi.single i (Pi.single c 1))
    HasFDerivAt (fun m => φ (σ.out m))
      (inputForm (σ.gradQ m dO) (σ.gradK m dO) (σ.gradV m dO)) m := by
  intro dO
  have hL : ∀ w : Fin N → Fin d → ℝ, L w = ∑ i, ∑ c, dO i c * w i c := fun w => by
    have hw : w = ∑ i, ∑ c, w i c • Pi.single i (Pi.single c (1 : ℝ)) := by
      ext i c
      simp [Finset.sum_apply, Pi.single_apply, ite_apply, Finset.sum_ite_eq]
    conv_lhs => rw [hw]
    simp only [map_sum, map_smul, smul_eq_mul, dO, mul_comm]
  have hdiff : HasFDerivAt (σ.out (X := X) (d := d)) (fderiv ℝ σ.out m) m := by
    refine DifferentiableAt.hasFDerivAt ?_
    refine differentiableAt_pi.2 fun i => differentiableAt_pi.2 fun c => ?_
    exact (HasFDerivAt.fun_sum fun j _ => ((σ.hasFDerivAt_prob m i j).mul_const (σ.drop i j)).mul
        (hasFDerivAt_apply (𝕜 := ℝ) (AttentionAddr.v j c) m)).differentiableAt
  have h1 := hφ.comp m hdiff
  have h2 : HasFDerivAt (fun m => L (σ.out m)) (L.comp (fderiv ℝ σ.out m)) m :=
    L.hasFDerivAt.comp m hdiff
  simp only [hL] at h2
  rw [← h2.unique (σ.hasFDerivAt_pairing m dO)]
  exact h1

end AttentionScheme

end NN
end RigorousNN
