/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Data.ZMod.Basic
import Mathlib.Algebra.Field.ZMod
import Mathlib.Data.Nat.Choose.Sum
import Mathlib.LinearAlgebra.Basis.VectorSpace
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.LinearAlgebra.StdBasis
import RigorousNN.Basic
import RigorousNN.Stabilizer.Gadgets

/-!
# Stabilizer quadratic normal form and exact RBM construction

Following Dehaene & De Moor (2003) and Lu, Gao & Duan (2019, `arXiv:1810.02352`,
Theorem 2), this file formalizes:

1. Modular phase arithmetic over `ZMod 4` and `ZMod 2` (`powI`, `twoMul`,
   `lift4`, `mod2`, and the squaring identity `lift4 (mod2 z) = z * z`).
2. `QuadraticNormalForm` — the closed-form stabilizer wavefunction
   `Ψ(v) = C · i^{l(v)} (-1)^{q(v)} ∏_r δ(L_r(v) = 0 mod 2)`, its exact RBM
   realization (`QuadraticNormalForm.toRBM`), and `𝔽₂` constraint compression to
   at most `n` affine parity constraints (yielding `≤ n.choose 2 + n` hidden units).
-/

open scoped BigOperators

namespace RigorousNN
namespace Stabilizer

open RigorousNN.RBM

/-! ### Modular phase arithmetic over `ZMod 4` and `ZMod 2` -/

/-- `powI z = i^(z.val)` for `z : ZMod 4`. -/
def powI (z : ZMod 4) : ℂ := Complex.I ^ z.val

/-- Embed `ZMod 2 → ZMod 4` by doubling (`0 ↦ 0`, `1 ↦ 2`). -/
def twoMul (b : ZMod 2) : ZMod 4 := if b = 0 then 0 else 2

/-- Lift `ZMod 2 → ZMod 4` (`0 ↦ 0`, `1 ↦ 1`). -/
def lift4 (b : ZMod 2) : ZMod 4 := if b = 0 then 0 else 1

/-- Project `ZMod 4 → ZMod 2` modulo 2. -/
def mod2 (z : ZMod 4) : ZMod 2 := (z.val : ZMod 2)

/-- Embed `Fin 2 → ZMod 2`. -/
def bit2 (b : Fin 2) : ZMod 2 := (b.val : ZMod 2)

/-- Embed `Fin 2 → ZMod 4`. -/
def bit4 (b : Fin 2) : ZMod 4 := (b.val : ZMod 4)

lemma zmod2_add_self (x : ZMod 2) : x + x = 0 := by
  revert x; decide

lemma zmod2_cases (b : ZMod 2) : b = 0 ∨ b = 1 := by
  have h : (b.val : ZMod 2) = b := ZMod.natCast_zmod_val b
  have hlt : b.val < 2 := ZMod.val_lt b
  interval_cases hv : b.val
  · left; simpa [hv] using h.symm
  · right; simpa [hv] using h.symm

lemma zmod4_cases (z : ZMod 4) : z = 0 ∨ z = 1 ∨ z = 2 ∨ z = 3 := by
  have h : (z.val : ZMod 4) = z := ZMod.natCast_zmod_val z
  have hlt : z.val < 4 := ZMod.val_lt z
  interval_cases hv : z.val
  · left; simpa [hv] using h.symm
  · right; left; simpa [hv] using h.symm
  · right; right; left; simpa [hv] using h.symm
  · right; right; right; simpa [hv] using h.symm

lemma fin2_cases (b : Fin 2) : b = 0 ∨ b = 1 := by
  have hlt : b.val < 2 := b.isLt
  interval_cases hv : b.val
  · left; exact Fin.ext hv
  · right; exact Fin.ext hv

lemma powI_natCast (k : ℕ) : powI (k : ZMod 4) = Complex.I ^ k := by
  unfold powI
  rw [ZMod.val_natCast]
  have hdiv := Nat.div_add_mod k 4
  conv_rhs => rw [← hdiv, pow_add, pow_mul]
  have hI4 : (Complex.I : ℂ) ^ 4 = 1 := by
    rw [show (4 : ℕ) = 2 * 2 by rfl, pow_mul, Complex.I_sq]; norm_num
  rw [hI4, one_pow, one_mul]

@[simp] lemma powI_zero : powI 0 = 1 := by simpa using powI_natCast 0
@[simp] lemma powI_one : powI 1 = Complex.I := by simpa using powI_natCast 1
@[simp] lemma powI_two : powI 2 = -1 := by simpa [Complex.I_sq] using powI_natCast 2
@[simp] lemma powI_three : powI 3 = -Complex.I := by
  simpa [pow_succ, Complex.I_sq] using powI_natCast 3

lemma powI_add (a b : ZMod 4) : powI (a + b) = powI a * powI b := by
  rw [← ZMod.natCast_zmod_val a, ← ZMod.natCast_zmod_val b, ← Nat.cast_add,
    powI_natCast, powI_natCast, powI_natCast, pow_add]

lemma powI_sum {ι : Type*} (s : Finset ι) (f : ι → ZMod 4) :
    powI (∑ i ∈ s, f i) = ∏ i ∈ s, powI (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.prod_insert ha, powI_add, ih]

lemma powI_twoMul (b : ZMod 2) : powI (twoMul b) = (-1 : ℂ) ^ b.val := by
  rcases zmod2_cases b with rfl | rfl
  · simp [twoMul]
  · have h1 : (1 : ZMod 2) ≠ 0 := by decide
    have hv : (1 : ZMod 2).val = 1 := rfl
    simp [twoMul, h1, hv]

lemma twoMul_zero : twoMul 0 = 0 := by decide
lemma twoMul_add (a b : ZMod 2) : twoMul (a + b) = twoMul a + twoMul b := by
  revert a b; decide

lemma twoMul_sum {ι : Type*} (s : Finset ι) (f : ι → ZMod 2) :
    twoMul (∑ i ∈ s, f i) = ∑ i ∈ s, twoMul (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [twoMul_zero]
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha, twoMul_add, ih]

lemma mod2_zero : mod2 0 = 0 := by decide
lemma mod2_add (a b : ZMod 4) : mod2 (a + b) = mod2 a + mod2 b := by
  revert a b; decide

lemma mod2_mul (a b : ZMod 4) : mod2 (a * b) = mod2 a * mod2 b := by
  revert a b; decide

lemma mod2_sum {ι : Type*} (s : Finset ι) (f : ι → ZMod 4) :
    mod2 (∑ i ∈ s, f i) = ∑ i ∈ s, mod2 (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [mod2_zero]
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha, mod2_add, ih]

lemma mod2_lift4 (b : ZMod 2) : mod2 (lift4 b) = b := by
  revert b; decide

lemma mod2_bit4 (b : Fin 2) : mod2 (bit4 b) = bit2 b := by
  revert b; decide

lemma lift4_bit2 (b : Fin 2) : lift4 (bit2 b) = bit4 b := by
  revert b; decide

lemma lift4_mul (a b : ZMod 2) : lift4 (a * b) = lift4 a * lift4 b := by
  revert a b; decide

lemma lift4_sq (a : ZMod 2) : lift4 a * lift4 a = lift4 a := by
  revert a; decide

lemma bit4_sq (b : Fin 2) : bit4 b * bit4 b = bit4 b := by
  revert b; decide

lemma bit2_sq (b : Fin 2) : bit2 b * bit2 b = bit2 b := by
  revert b; decide

/-- Core modular identity of Lu--Gao--Duan Appendix C: for every `z : ZMod 4`,
`(z mod 2)` lifted to `ZMod 4` equals `z ^ 2` in `ZMod 4`. -/
lemma lift4_mod2_eq_sq (z : ZMod 4) : lift4 (mod2 z) = z * z := by
  revert z; decide

lemma two_mul_lift4 (a : ZMod 2) : (2 : ZMod 4) * lift4 a = twoMul a := by
  revert a; decide

lemma mul_twoMul (k : ZMod 4) (a : ZMod 2) : k * twoMul a = twoMul (mod2 k * a) := by
  revert k a; decide

lemma twoMul_mul (a b : ZMod 2) : twoMul (a * b) = twoMul a * lift4 b := by
  revert a b; decide

lemma twoMul_mul_bit4 (a : ZMod 2) (b : Fin 2) :
    twoMul (a * bit2 b) = twoMul a * bit4 b := by
  revert a b; decide

lemma twoMul_bit2_mul_bit2 (a b : Fin 2) :
    twoMul (bit2 a * bit2 b) = (2 : ZMod 4) * bit4 a * bit4 b := by
  revert a b; decide

lemma powI_eq_exp (z : ZMod 4) :
    powI z = Complex.exp ((z.val : ℂ) * (Real.pi * Complex.I / 2)) := by
  have hexpI : Complex.exp (Real.pi * Complex.I / 2) = Complex.I := by
    rw [show Real.pi * Complex.I / 2 = (Real.pi / 2 : ℂ) * Complex.I by ring,
      Complex.exp_mul_I]
    simp [Complex.cos_pi_div_two, Complex.sin_pi_div_two]
  rw [Complex.exp_nat_mul, hexpI, powI]

lemma sum_sq_fin {N : ℕ} (u : Fin N → ZMod 4) :
    (∑ i : Fin N, u i) * (∑ j : Fin N, u j) =
      (∑ i : Fin N, u i * u i) +
      (2 : ZMod 4) * (∑ i : Fin N, ∑ j : Fin N with i < j, u i * u j) := by
  rw [Finset.sum_mul]
  simp_rw [Finset.mul_sum]
  have hsplit : ∀ i : Fin N,
      (∑ j : Fin N, u i * u j) =
      u i * u i + (∑ j : Fin N with i < j, u i * u j) +
      (∑ j : Fin N with j < i, u i * u j) := by
    intro i
    have hlt_eq : (Finset.univ : Finset (Fin N)) =
        insert i ((Finset.univ.filter fun j : Fin N => i < j) ∪
          (Finset.univ.filter fun j : Fin N => j < i)) := by
      ext j
      simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_union, Finset.mem_filter,
        true_and, true_iff]
      rcases lt_trichotomy i j with h | rfl | h
      · exact Or.inr (Or.inl h)
      · exact Or.inl rfl
      · exact Or.inr (Or.inr h)
    have hdisj : Disjoint (Finset.univ.filter fun j : Fin N => i < j)
        (Finset.univ.filter fun j : Fin N => j < i) := by
      rw [Finset.disjoint_filter]
      intro j _ h1 h2
      exact lt_asymm h1 h2
    have hnotmem : i ∉ (Finset.univ.filter fun j : Fin N => i < j) ∪
        (Finset.univ.filter fun j : Fin N => j < i) := by
      simp
    conv_lhs => rw [hlt_eq]
    rw [Finset.sum_insert hnotmem, Finset.sum_union hdisj, add_assoc]
  simp_rw [hsplit, Finset.sum_add_distrib]
  have hcomm : (∑ i : Fin N, ∑ j : Fin N with j < i, u i * u j) =
      ∑ i : Fin N, ∑ j : Fin N with i < j, u i * u j := by
    simp_rw [Finset.sum_filter]
    rw [Finset.sum_comm]
    congr 1; ext i; congr 1; ext j
    rw [mul_comm]
  rw [hcomm, add_assoc]
  congr 1
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [two_mul]

/-- Exact expansion of `k * lift4 (c + ∑ r, α_r x_r)` in `ZMod 4` into constant,
linear, and strictly upper-triangular even quadratic terms. -/
lemma mul_lift4_affine {N : ℕ} (k : ZMod 4) (c : ZMod 2) (α : Fin N → ZMod 2)
    (x : Fin N → Fin 2) :
    k * lift4 (c + ∑ r : Fin N, α r * bit2 (x r)) =
      k * lift4 c +
      (∑ r : Fin N, (k * (lift4 (α r) + twoMul (c * α r))) * bit4 (x r)) +
      (∑ r : Fin N, ∑ s : Fin N with r < s,
        twoMul (mod2 k * α r * α s) * bit4 (x r) * bit4 (x s)) := by
  let z : ZMod 4 := lift4 c + ∑ r : Fin N, lift4 (α r) * bit4 (x r)
  have hmod : mod2 z = c + ∑ r : Fin N, α r * bit2 (x r) := by
    dsimp [z]
    rw [mod2_add, mod2_lift4, mod2_sum]
    congr 1
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [mod2_mul, mod2_lift4, mod2_bit4]
  rw [← hmod, lift4_mod2_eq_sq]
  dsimp [z]
  have hsq :
      (lift4 c + ∑ r : Fin N, lift4 (α r) * bit4 (x r)) *
      (lift4 c + ∑ r : Fin N, lift4 (α r) * bit4 (x r)) =
      lift4 c +
      (∑ r : Fin N, (lift4 (α r) + twoMul (c * α r)) * bit4 (x r)) +
      (∑ r : Fin N, ∑ s : Fin N with r < s, twoMul (α r * α s) * bit4 (x r) * bit4 (x s)) := by
    have hdiag : ∀ r : Fin N,
        (lift4 (α r) * bit4 (x r)) * (lift4 (α r) * bit4 (x r)) =
        lift4 (α r) * bit4 (x r) := by
      intro r
      calc
        (lift4 (α r) * bit4 (x r)) * (lift4 (α r) * bit4 (x r))
            = (lift4 (α r) * lift4 (α r)) * (bit4 (x r) * bit4 (x r)) := by ring
        _ = lift4 (α r) * bit4 (x r) := by rw [lift4_sq, bit4_sq]
    have hcross : ∀ r s : Fin N,
        (2 : ZMod 4) * ((lift4 (α r) * bit4 (x r)) * (lift4 (α s) * bit4 (x s))) =
        twoMul (α r * α s) * bit4 (x r) * bit4 (x s) := by
      intro r s
      calc
        (2 : ZMod 4) * ((lift4 (α r) * bit4 (x r)) * (lift4 (α s) * bit4 (x s)))
            = ((2 : ZMod 4) * (lift4 (α r) * lift4 (α s))) * bit4 (x r) * bit4 (x s) := by ring
        _ = ((2 : ZMod 4) * lift4 (α r * α s)) * bit4 (x r) * bit4 (x s) := by rw [← lift4_mul]
        _ = twoMul (α r * α s) * bit4 (x r) * bit4 (x s) := by rw [two_mul_lift4]
    have hlin : ∀ r : Fin N,
        (2 : ZMod 4) * (lift4 c * (lift4 (α r) * bit4 (x r))) =
        twoMul (c * α r) * bit4 (x r) := by
      intro r
      calc
        (2 : ZMod 4) * (lift4 c * (lift4 (α r) * bit4 (x r)))
            = ((2 : ZMod 4) * (lift4 c * lift4 (α r))) * bit4 (x r) := by ring
        _ = ((2 : ZMod 4) * lift4 (c * α r)) * bit4 (x r) := by rw [← lift4_mul]
        _ = twoMul (c * α r) * bit4 (x r) := by rw [two_mul_lift4]
    calc
      (lift4 c + ∑ r : Fin N, lift4 (α r) * bit4 (x r)) *
      (lift4 c + ∑ r : Fin N, lift4 (α r) * bit4 (x r))
          = lift4 c * lift4 c +
            (2 : ZMod 4) * (lift4 c * ∑ r : Fin N, lift4 (α r) * bit4 (x r)) +
            (∑ r : Fin N, lift4 (α r) * bit4 (x r)) * (∑ r : Fin N, lift4 (α r) * bit4 (x r)) := by
              ring
      _ = lift4 c +
          (∑ r : Fin N, twoMul (c * α r) * bit4 (x r)) +
          ((∑ r : Fin N, lift4 (α r) * bit4 (x r)) +
           (∑ r : Fin N, ∑ s : Fin N with r < s,
             twoMul (α r * α s) * bit4 (x r) * bit4 (x s))) := by
            rw [lift4_sq, sum_sq_fin]
            congr 1
            · congr 1
              rw [Finset.mul_sum, Finset.mul_sum]
              congr 1; ext r; exact hlin r
            · congr 1
              · congr 1; ext r; exact hdiag r
              · rw [Finset.mul_sum]
                congr 1; ext r
                rw [Finset.mul_sum]
                congr 1; ext s; exact hcross r s
      _ = lift4 c +
          (∑ r : Fin N, (lift4 (α r) + twoMul (c * α r)) * bit4 (x r)) +
          (∑ r : Fin N, ∑ s : Fin N with r < s, twoMul (α r * α s) * bit4 (x r) * bit4 (x s)) := by
            have hadd : (∑ r : Fin N, twoMul (c * α r) * bit4 (x r)) +
                (∑ r : Fin N, lift4 (α r) * bit4 (x r)) =
                ∑ r : Fin N, (lift4 (α r) + twoMul (c * α r)) * bit4 (x r) := by
              rw [← Finset.sum_add_distrib]
              congr 1; ext r; ring
            rw [← add_assoc, add_assoc (lift4 c), hadd]
  rw [hsq, mul_add, mul_add]
  congr 1
  · congr 1
    rw [Finset.mul_sum]
    congr 1; ext r; ring
  · rw [Finset.mul_sum]
    congr 1; ext r
    rw [Finset.mul_sum]
    congr 1; ext s
    calc
      k * (twoMul (α r * α s) * bit4 (x r) * bit4 (x s))
          = (k * twoMul (α r * α s)) * bit4 (x r) * bit4 (x s) := by ring
      _ = twoMul (mod2 k * (α r * α s)) * bit4 (x r) * bit4 (x s) := by rw [mul_twoMul]
      _ = twoMul (mod2 k * α r * α s) * bit4 (x r) * bit4 (x s) := by rw [← mul_assoc]

/-- Exact expansion of `twoMul ((c + ∑ r, α_r x_r) * (∑ s, β_s x_s))` in `ZMod 4`
into linear and strictly upper-triangular quadratic terms. -/
lemma twoMul_affine_mul_linear {N : ℕ} (c : ZMod 2) (α β : Fin N → ZMod 2)
    (x : Fin N → Fin 2) :
    twoMul ((c + ∑ r : Fin N, α r * bit2 (x r)) * (∑ s : Fin N, β s * bit2 (x s))) =
      (∑ r : Fin N, twoMul (c * β r + α r * β r) * bit4 (x r)) +
      (∑ r : Fin N, ∑ s : Fin N with r < s,
        twoMul (α r * β s + α s * β r) * bit4 (x r) * bit4 (x s)) := by
  have hprod :
      (c + ∑ r : Fin N, α r * bit2 (x r)) * (∑ s : Fin N, β s * bit2 (x s)) =
      (∑ r : Fin N, (c * β r + α r * β r) * bit2 (x r)) +
      (∑ r : Fin N, ∑ s : Fin N with r < s, (α r * β s + α s * β r) * bit2 (x r) * bit2 (x s)) := by
    rw [add_mul, Finset.mul_sum, Finset.sum_mul]
    simp_rw [Finset.mul_sum]
    have hsplit : ∀ r : Fin N,
        (∑ s : Fin N, α r * bit2 (x r) * (β s * bit2 (x s))) =
        (α r * β r) * bit2 (x r) +
        (∑ s : Fin N with r < s, α r * β s * bit2 (x r) * bit2 (x s)) +
        (∑ s : Fin N with s < r, α r * β s * bit2 (x r) * bit2 (x s)) := by
      intro r
      have hlt_eq : (Finset.univ : Finset (Fin N)) =
          insert r ((Finset.univ.filter fun s : Fin N => r < s) ∪
            (Finset.univ.filter fun s : Fin N => s < r)) := by
        ext s
        simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_union, Finset.mem_filter,
          true_and, true_iff]
        rcases lt_trichotomy r s with h | rfl | h
        · exact Or.inr (Or.inl h)
        · exact Or.inl rfl
        · exact Or.inr (Or.inr h)
      have hdisj : Disjoint (Finset.univ.filter fun s : Fin N => r < s)
          (Finset.univ.filter fun s : Fin N => s < r) := by
        rw [Finset.disjoint_filter]; intro s _ h1 h2; exact lt_asymm h1 h2
      have hnotmem : r ∉ (Finset.univ.filter fun s : Fin N => r < s) ∪
          (Finset.univ.filter fun s : Fin N => s < r) := by simp
      conv_lhs => rw [hlt_eq]
      rw [Finset.sum_insert hnotmem, Finset.sum_union hdisj, add_assoc]
      congr 1
      · calc
          α r * bit2 (x r) * (β r * bit2 (x r))
              = (α r * β r) * (bit2 (x r) * bit2 (x r)) := by ring
          _ = (α r * β r) * bit2 (x r) := by rw [bit2_sq]
      · congr 1
        · congr 1; ext s; ring
        · congr 1; ext s; ring
    simp_rw [hsplit, Finset.sum_add_distrib]
    have hcomm : (∑ r : Fin N, ∑ s : Fin N with s < r, α r * β s * bit2 (x r) * bit2 (x s)) =
        ∑ r : Fin N, ∑ s : Fin N with r < s, α s * β r * bit2 (x r) * bit2 (x s) := by
      simp_rw [Finset.sum_filter]
      rw [Finset.sum_comm]
      congr 1; ext r; congr 1; ext s
      by_cases h : r < s <;> simp [h]
      ring
    rw [hcomm]
    have h1 : (∑ s : Fin N, c * (β s * bit2 (x s))) + (∑ r : Fin N, α r * β r * bit2 (x r)) =
        ∑ r : Fin N, (c * β r + α r * β r) * bit2 (x r) := by
      rw [← Finset.sum_add_distrib]
      congr 1; ext r; ring
    have h2 : (∑ r : Fin N, ∑ s : Fin N with r < s, α r * β s * bit2 (x r) * bit2 (x s)) +
        (∑ r : Fin N, ∑ s : Fin N with r < s, α s * β r * bit2 (x r) * bit2 (x s)) =
        ∑ r : Fin N, ∑ s : Fin N with r < s, (α r * β s + α s * β r) * bit2 (x r) * bit2 (x s) := by
      rw [← Finset.sum_add_distrib]
      congr 1; ext r
      rw [← Finset.sum_add_distrib]
      congr 1; ext s; ring
    rw [← add_assoc, ← add_assoc, h1, add_assoc, h2]
  rw [hprod, twoMul_add, twoMul_sum, twoMul_sum]
  congr 1
  · congr 1; ext r; exact twoMul_mul_bit4 _ _
  · congr 1; ext r
    rw [twoMul_sum]
    congr 1; ext s
    rw [twoMul_mul_bit4, twoMul_mul_bit4]

/-! ### Quadratic Normal Form and Exact RBM Construction -/

/-- A single affine parity constraint `c + ∑_i a_i v_i = 0 (mod 2)` on `n` qubits. -/
structure ParityConstraint (n : ℕ) where
  const : ZMod 2
  coeff : Fin n → ZMod 2

/-- Evaluate an affine parity constraint in `ZMod 2`. -/
def ParityConstraint.evalMod2 {n : ℕ} (pc : ParityConstraint n) (v : Fin n → Fin 2) : ZMod 2 :=
  pc.const + ∑ i : Fin n, pc.coeff i * bit2 (v i)

/-- Indicator `1` if the parity constraint holds, `0` otherwise. -/
def ParityConstraint.indicator {n : ℕ} (pc : ParityConstraint n) (v : Fin n → Fin 2) : ℂ :=
  if pc.evalMod2 v = 0 then 1 else 0

/-- Realize a single `ParityConstraint` with `1` RBM hidden unit. -/
noncomputable def ParityConstraint.toRBM {n : ℕ} (pc : ParityConstraint n) : BinaryRBM n 1 :=
  parityConstraintRBM ⟨pc.const.val, ZMod.val_lt _⟩
    (fun i => ⟨(pc.coeff i).val, ZMod.val_lt _⟩)

lemma ParityConstraint.toRBM_eval {n : ℕ} (pc : ParityConstraint n) (v : Fin n → Fin 2) :
    pc.toRBM.eval v = pc.indicator v := by
  rw [ParityConstraint.toRBM, parityConstraintRBM_eval]
  unfold parityIndicator ParityConstraint.indicator ParityConstraint.evalMod2
  have hcast : (((pc.const.val + ∑ i : Fin n, (pc.coeff i).val * (v i).val : ℕ) : ZMod 2)) =
      pc.const + ∑ i : Fin n, pc.coeff i * bit2 (v i) := by
    push_cast
    simp only [ZMod.natCast_zmod_val, bit2]
  have hiff : (pc.const.val + ∑ i : Fin n, (pc.coeff i).val * (v i).val) % 2 = 0 ↔
      pc.const + ∑ i : Fin n, pc.coeff i * bit2 (v i) = 0 := by
    rw [← hcast, ZMod.natCast_eq_zero_iff]
    exact Nat.dvd_iff_mod_eq_zero.symm
  by_cases h : (pc.const.val + ∑ i : Fin n, (pc.coeff i).val * (v i).val) % 2 = 0
  · rw [ite_eq_left h, ite_eq_left (hiff.mp h)]
  · rw [ite_eq_right h, ite_eq_right (fun h' => h (hiff.mpr h'))]

/-- Dehaene--De Moor--Lu--Gao--Duan quadratic normal form on `n` qubits:
`Ψ(v) = scale · i^{∑ l_i v_i} (-1)^{∑_{i<j} Q_{ij} v_i v_j} ∏_{pc ∈ constraints} δ(pc(v) = 0)`. -/
structure QuadraticNormalForm (n : ℕ) where
  scale : ℂ
  scale_ne_zero : scale ≠ 0
  lin : Fin n → ZMod 4
  quad : Fin n → Fin n → ZMod 2
  constraints : List (ParityConstraint n)

/-- Evaluate a `QuadraticNormalForm` on a basis configuration `v : Fin n → Fin 2`. -/
def QuadraticNormalForm.eval {n : ℕ} (qnf : QuadraticNormalForm n) (v : Fin n → Fin 2) : ℂ :=
  qnf.scale *
    powI (∑ i : Fin n, qnf.lin i * bit4 (v i)) *
    (∏ i : Fin n, ∏ j : Fin n with i < j, powI (twoMul (qnf.quad i j) * bit4 (v i) * bit4 (v j))) *
    (qnf.constraints.map fun pc => pc.indicator v).prod

/-- List of strictly upper-triangular pairs `(i, j)` (`i < j`) where `quad i j ≠ 0`. -/
noncomputable def activePairs {n : ℕ} (quad : Fin n → Fin n → ZMod 2) : List (Fin n × Fin n) :=
  ((Finset.univ ×ˢ Finset.univ).filter fun p : Fin n × Fin n => p.1 < p.2 ∧ quad p.1 p.2 ≠ 0).toList

lemma activePairs_length_le {n : ℕ} (quad : Fin n → Fin n → ZMod 2) :
    (activePairs quad).length ≤ n.choose 2 := by
  classical
  let allPairs : Finset (Fin n × Fin n) :=
    (Finset.univ ×ˢ Finset.univ).filter fun p : Fin n × Fin n => p.1 < p.2
  have hsub : ((Finset.univ ×ˢ Finset.univ).filter
      fun p : Fin n × Fin n => p.1 < p.2 ∧ quad p.1 p.2 ≠ 0) ⊆ allPairs := by
    intro p hp
    exact Finset.mem_filter.mpr ⟨(Finset.mem_filter.mp hp).1, (Finset.mem_filter.mp hp).2.1⟩
  have hcard_all : allPairs.card = n.choose 2 := orderedPairs_card n
  calc
    (activePairs quad).length
        = ((Finset.univ ×ˢ Finset.univ).filter
            fun p : Fin n × Fin n => p.1 < p.2 ∧ quad p.1 p.2 ≠ 0).card :=
          Finset.length_toList _
    _ ≤ allPairs.card := Finset.card_le_card hsub
    _ = n.choose 2 := hcard_all

/-- Multiply a list of `ParityConstraint` RBMs into a single RBM of width `constraints.length`. -/
noncomputable def constraintsToRBM {n : ℕ} :
    (cs : List (ParityConstraint n)) → BinaryRBM n cs.length
  | [] => BinaryRBM.one n
  | pc :: rest => (constraintsToRBM rest).mul pc.toRBM

lemma constraintsToRBM_eval {n : ℕ} (cs : List (ParityConstraint n)) (v : Fin n → Fin 2) :
    (constraintsToRBM cs).eval v = (cs.map fun pc => pc.indicator v).prod := by
  induction cs with
  | nil => simp [constraintsToRBM]
  | cons pc rest ih =>
    simp only [constraintsToRBM, BinaryRBM.eval_mul, ih, ParityConstraint.toRBM_eval,
      List.map_cons, List.prod_cons]
    ring

/-- Realize `scale * powI (∑ i, lin i * bit4 (v i))` with `0` hidden units. -/
noncomputable def linearPhaseRBM {n : ℕ} (scale : ℂ) (lin : Fin n → ZMod 4) : BinaryRBM n 0 where
  scale := Complex.log scale
  visBias := fun i => ((lin i).val : ℂ) * (Real.pi * Complex.I / 2)
  hidBias := Fin.elim0
  weights := Fin.elim0

lemma linearPhaseRBM_eval {n : ℕ} {scale : ℂ} (hscale : scale ≠ 0)
    (lin : Fin n → ZMod 4) (v : Fin n → Fin 2) :
    (linearPhaseRBM scale lin).eval v = scale * powI (∑ i : Fin n, lin i * bit4 (v i)) := by
  rw [BinaryRBM.eval_eq_prod]
  simp only [linearPhaseRBM, Finset.univ_eq_empty, Finset.prod_empty, mul_one]
  rw [Complex.exp_add, Complex.exp_log hscale, Complex.exp_sum, powI_sum]
  congr 1
  congr 1
  ext i
  rw [powI_eq_exp]
  rcases fin2_cases (v i) with hvi | hvi <;> rw [hvi]
  · simp [bitVal, bit4]
  · simp [bitVal, bit4]

/-- Construct an exact binary RBM realizing any `QuadraticNormalForm` with
`(activePairs qnf.quad).length + qnf.constraints.length` hidden units. -/
noncomputable def QuadraticNormalForm.toRBM {n : ℕ} (qnf : QuadraticNormalForm n) :
    BinaryRBM n (0 + (activePairs qnf.quad).length + qnf.constraints.length) :=
  ((linearPhaseRBM qnf.scale qnf.lin).mul (graphState_rbm (activePairs qnf.quad)).choose).mul
    (constraintsToRBM qnf.constraints)

/-- Exact evaluation of `QuadraticNormalForm.toRBM`. -/
theorem QuadraticNormalForm.toRBM_eval {n : ℕ} (qnf : QuadraticNormalForm n) (v : Fin n → Fin 2) :
    qnf.toRBM.eval v = qnf.eval v := by
  unfold QuadraticNormalForm.toRBM QuadraticNormalForm.eval
  rw [BinaryRBM.eval_mul, BinaryRBM.eval_mul,
    linearPhaseRBM_eval qnf.scale_ne_zero,
    (graphState_rbm (activePairs qnf.quad)).choose_spec v,
    constraintsToRBM_eval]
  congr 1
  congr 1
  -- Show `graphState (activePairs qnf.quad) v` matches the upper-triangular product.
  unfold graphState activePairs
  set S : Finset (Fin n × Fin n) :=
    (Finset.univ ×ˢ Finset.univ).filter fun p : Fin n × Fin n => p.1 < p.2 ∧ qnf.quad p.1 p.2 ≠ 0
  have hlist : (S.toList.map fun e => (-1 : ℂ) ^ ((v e.1 : ℕ) * (v e.2 : ℕ))).prod =
      ∏ e ∈ S, (-1 : ℂ) ^ ((v e.1 : ℕ) * (v e.2 : ℕ)) := by
    rw [Finset.prod_eq_multiset_prod, ← Finset.coe_toList S, Multiset.map_coe, Multiset.prod_coe]
  rw [hlist]
  have hdouble : (∏ i : Fin n, ∏ j : Fin n with i < j,
      powI (twoMul (qnf.quad i j) * bit4 (v i) * bit4 (v j))) =
      ∏ p ∈ (Finset.univ ×ˢ Finset.univ).filter (fun p : Fin n × Fin n => p.1 < p.2),
        powI (twoMul (qnf.quad p.1 p.2) * bit4 (v p.1) * bit4 (v p.2)) := by
    rw [Finset.prod_filter, Finset.prod_product]
    congr 1; ext i
    rw [Finset.prod_filter]
  rw [hdouble]
  symm
  have hsub : S ⊆ (Finset.univ ×ˢ Finset.univ).filter (fun p : Fin n × Fin n => p.1 < p.2) := by
    intro p hp
    exact Finset.mem_filter.mpr ⟨(Finset.mem_filter.mp hp).1, (Finset.mem_filter.mp hp).2.1⟩
  rw [← Finset.prod_subset hsub]
  · refine Finset.prod_congr rfl fun p hp => ?_
    have hq1 : qnf.quad p.1 p.2 = 1 := by
      have hne : qnf.quad p.1 p.2 ≠ 0 := (Finset.mem_filter.mp hp).2.2
      rcases zmod2_cases (qnf.quad p.1 p.2) with hq | hq
      · exact absurd hq hne
      · exact hq
    rw [hq1]
    rcases fin2_cases (v p.1) with h1 | h1 <;> rcases fin2_cases (v p.2) with h2 | h2 <;>
      rw [h1, h2]
    · simp [bit4]
    · simp [bit4]
    · simp [bit4]
    · have htwo : twoMul 1 * bit4 1 * bit4 1 = 2 := by decide
      rw [htwo]; simp
  · intro p hp hnotS
    have hq0 : qnf.quad p.1 p.2 = 0 := by
      by_contra hne
      exact hnotS (Finset.mem_filter.mpr
        ⟨(Finset.mem_filter.mp hp).1, (Finset.mem_filter.mp hp).2, hne⟩)
    simp [hq0, twoMul_zero]

/-- `𝔽₂`-linear constraint compression: any consistent list of affine parity
constraints on `Fin n → Fin 2` is equivalent to a list of at most `n` affine
parity constraints. -/
theorem compressParityConstraints {n : ℕ} (cs : List (ParityConstraint n))
    (v₀ : Fin n → Fin 2) (hv₀ : ∀ pc ∈ cs, pc.evalMod2 v₀ = 0) :
    ∃ cs' : List (ParityConstraint n), cs'.length ≤ n ∧
      ∀ v : Fin n → Fin 2,
        (cs'.map fun pc => pc.indicator v).prod = (cs.map fun pc => pc.indicator v).prod := by
  classical
  have : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  -- Subspace of `𝔽₂^n` spanned by the constraint coefficient vectors.
  let U : Submodule (ZMod 2) (Fin n → ZMod 2) :=
    Submodule.span (ZMod 2) { a : Fin n → ZMod 2 | ∃ pc ∈ cs, pc.coeff = a }
  let k : ℕ := Module.finrank (ZMod 2) U
  have hk_le : k ≤ n := by
    calc
      k = Module.finrank (ZMod 2) U := rfl
      _ ≤ Module.finrank (ZMod 2) (Fin n → ZMod 2) := Submodule.finrank_le U
      _ = n := by simp
  let b : Module.Basis (Fin k) (ZMod 2) U := Module.finBasis (ZMod 2) U
  let cs' : List (ParityConstraint n) :=
    List.ofFn fun j : Fin k =>
      { const := ∑ i : Fin n, (b j).1 i * bit2 (v₀ i)
        coeff := (b j).1 }
  refine ⟨cs', by simp [cs', hk_le], fun v => ?_⟩
  let d : Fin n → ZMod 2 := fun i => bit2 (v i) - bit2 (v₀ i)
  have hdot_iff : ∀ (pc : ParityConstraint n), pc.evalMod2 v₀ = 0 →
      (pc.evalMod2 v = 0 ↔ ∑ i : Fin n, pc.coeff i * d i = 0) := by
    intro pc h0
    have hdiff : ∑ i : Fin n, pc.coeff i * d i = pc.evalMod2 v - pc.evalMod2 v₀ := by
      simp only [d, ParityConstraint.evalMod2, mul_sub, Finset.sum_sub_distrib]
      ring
    rw [hdiff, h0, sub_zero]
  have hcs'_v0 : ∀ pc ∈ cs', pc.evalMod2 v₀ = 0 := by
    intro pc hpc
    rw [List.mem_ofFn] at hpc
    rcases hpc with ⟨j, rfl⟩
    simp only [ParityConstraint.evalMod2]
    exact zmod2_add_self _
  have hiff : (∀ pc ∈ cs', pc.evalMod2 v = 0) ↔ (∀ pc ∈ cs, pc.evalMod2 v = 0) := by
    constructor
    · intro h' pc hpc
      rw [hdot_iff pc (hv₀ pc hpc)]
      have hmem : pc.coeff ∈ U := Submodule.subset_span ⟨pc, hpc, rfl⟩
      have hcoeff_eq : pc.coeff = ∑ j : Fin k, (b.repr ⟨pc.coeff, hmem⟩ j) • (b j).1 := by
        have h1 := congrArg U.subtype (b.sum_repr ⟨pc.coeff, hmem⟩)
        rw [map_sum] at h1
        simp only [map_smul, Submodule.coe_subtype] at h1
        exact h1.symm
      rw [hcoeff_eq]
      simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_mul]
      rw [Finset.sum_comm]
      apply Finset.sum_eq_zero
      intro j _
      have hj : ∑ i : Fin n, (b j).1 i * d i = 0 := by
        have hmemj : (⟨∑ i : Fin n, (b j).1 i * bit2 (v₀ i), (b j).1⟩ : ParityConstraint n) ∈ cs' :=
          List.mem_ofFn.mpr ⟨j, rfl⟩
        exact (hdot_iff _ (hcs'_v0 _ hmemj)).mp (h' _ hmemj)
      calc
        ∑ i : Fin n, (b.repr ⟨pc.coeff, hmem⟩ j * (b j).1 i) * d i
            = b.repr ⟨pc.coeff, hmem⟩ j * ∑ i : Fin n, (b j).1 i * d i := by
              rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => by ring
        _ = 0 := by rw [hj, mul_zero]
    · intro h pc hpc
      rw [hdot_iff pc (hcs'_v0 pc hpc)]
      rw [List.mem_ofFn] at hpc
      rcases hpc with ⟨j, rfl⟩
      set a := (b j).1
      have hmem : a ∈ U := (b j).2
      clear_value a
      induction hmem using Submodule.span_induction with
      | mem a ha =>
        rcases ha with ⟨pc₀, hpc₀, rfl⟩
        exact (hdot_iff pc₀ (hv₀ pc₀ hpc₀)).mp (h pc₀ hpc₀)
      | zero => simp
      | add a₁ a₂ _ _ ih₁ ih₂ =>
        simp only [Pi.add_apply, add_mul, Finset.sum_add_distrib, ih₁, ih₂, add_zero]
      | smul c a _ ih =>
        simp only [Pi.smul_apply, smul_eq_mul]
        calc
          ∑ i : Fin n, (c * a i) * d i = c * ∑ i : Fin n, a i * d i := by
            rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => by ring
          _ = 0 := by rw [ih, mul_zero]
  have hprod_ind : ∀ (l : List (ParityConstraint n)),
      (l.map fun pc => pc.indicator v).prod = if ∀ pc ∈ l, pc.evalMod2 v = 0 then 1 else 0 := by
    intro l
    induction l with
    | nil => simp
    | cons a rest ih =>
      rw [List.map_cons, List.prod_cons, ih, ParityConstraint.indicator]
      by_cases ha : a.evalMod2 v = 0 <;> by_cases hr : ∀ pc ∈ rest, pc.evalMod2 v = 0 <;>
        simp [ha, hr]
  rw [hprod_ind cs', hprod_ind cs]
  by_cases h : ∀ pc ∈ cs, pc.evalMod2 v = 0
  · rw [ite_eq_left (hiff.mpr h), ite_eq_left h]
  · rw [ite_eq_right (fun h' => h (hiff.mp h')), ite_eq_right h]

/-- Every nonzero `QuadraticNormalForm` on `n` qubits is realized identically by
a binary RBM with at most `n.choose 2 + n` hidden units. -/
theorem QuadraticNormalForm.exists_efficient_rbm {n : ℕ} (qnf : QuadraticNormalForm n)
    (hnonzero : ∃ v₀ : Fin n → Fin 2, qnf.eval v₀ ≠ 0) :
    ∃ (m : ℕ) (rbm : BinaryRBM n m), m ≤ n.choose 2 + n ∧ ∀ v, rbm.eval v = qnf.eval v := by
  rcases hnonzero with ⟨v₀, hv₀⟩
  have hv₀_cs : ∀ pc ∈ qnf.constraints, pc.evalMod2 v₀ = 0 := by
    intro pc hpc
    by_contra hne
    apply hv₀
    unfold QuadraticNormalForm.eval
    have hzero : (0 : ℂ) ∈ qnf.constraints.map fun c => c.indicator v₀ := by
      refine List.mem_map.mpr ⟨pc, hpc, ?_⟩
      simp [ParityConstraint.indicator, hne]
    rw [List.prod_eq_zero hzero, mul_zero]
  rcases compressParityConstraints qnf.constraints v₀ hv₀_cs with ⟨cs', hcs'_len, hcs'_eq⟩
  let qnf' : QuadraticNormalForm n :=
    { scale := qnf.scale
      scale_ne_zero := qnf.scale_ne_zero
      lin := qnf.lin
      quad := qnf.quad
      constraints := cs' }
  refine ⟨0 + (activePairs qnf'.quad).length + qnf'.constraints.length, qnf'.toRBM, ?_, fun v => ?_⟩
  · have h1 := activePairs_length_le qnf'.quad
    dsimp [qnf'] at h1 ⊢
    omega
  · rw [qnf'.toRBM_eval]
    unfold QuadraticNormalForm.eval
    dsimp [qnf']
    rw [hcs'_eq v]


end Stabilizer
end RigorousNN
