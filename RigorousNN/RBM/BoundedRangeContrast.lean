/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecificLimits.Normed
import RigorousNN.RBM.GappedContrast

/-!
# Constant contrast with bounded dynamic range

`RigorousNN.RBM.rbm_gapped_contrast_lower_bound` assumes that no hidden angle
reaches the unit circle. Here hidden angles may wind around it; the only
assumption is that every hidden factor `1 + exp (θ j v)` has modulus in
`[exp (-T), exp T]`.

Two ingredients replace the geometric series of the gapped case.

* **Rank times sup norm.** If every column of `M` lies in a space spanned by
  `r` functions and `|M| ≤ B`, then `|∑ H M| ≤ B √r √(κ |X| |Y|)` for a matrix `H`
  with orthogonal rows of squared norm `κ`. This is Lindsey's lemma after an
  orthonormal change of basis, with the Frobenius norm of `M`.
* **Expansion around the midpoint.** Put `t = ‖1 + α β‖ ^ 2 ∈ [a, b]`, `c` the
  midpoint and `s = (t - c) / c`, so `|s| ≤ q = (b - a) / (b + a) < 1`. Since
  `t = 1 + 2 Re (α β) + |α|^2 |β|^2`, each column of `s ^ k` is a polynomial of
  degree `2 k` in `Re α` and `Im α`, hence lies in a space of dimension
  `(2 k + 1) ^ 2`. Expanding `log (1 + s)` and summing the terms gives the
  correlation bound `(|log c| / 2 + (3 / 2) q / (1 - q)) √(κ |X| |Y|)`.

For the Walsh--Hadamard pattern of `|+⟩^{2L} - ∏ CZ |+⟩^{2L}` this yields an
exponential hidden-unit lower bound at fixed contrast.

## Main results

* `span_bilinear_sum_sq_le`, `abs_span_sum_le` — rank times Frobenius and sup norm.
* `monoSpan`, `pow_mem_monoSpan` — powers of quadratic polynomials.
* `abs_sum_log_norm_one_add_le_of_range`,
  `abs_sum_log_norm_one_add_le_of_exp_range` — one factor.
* `rbm_boundedRange_logAmplitude_correlation_le`,
  `rbm_boundedRange_contrast_lower_bound` — the RBM statements.
-/

open scoped BigOperators
open Finset

namespace RigorousNN
namespace RBM

section Abstract

variable {X Y : Type*} [Fintype X] [Fintype Y]

/-! ### Rank times Frobenius norm -/

/-- Orthonormal coordinates on a subspace of `X → ℝ`: a family `β` of
`finrank W` functions of unit Euclidean norm such that every `f ∈ W` is
`∑ k, ⟨β k, f⟩ β k` and satisfies Parseval's identity. -/
private lemma exists_orthonormal_coords (W : Submodule ℝ (X → ℝ)) :
    ∃ β : Fin (Module.finrank ℝ W) → X → ℝ,
      (∀ k, ∑ x, β k x ^ 2 = 1) ∧
      ∀ f ∈ W, (∀ x, f x = ∑ k, (∑ x', β k x' * f x') * β k x) ∧
        ∑ k, (∑ x', β k x' * f x') ^ 2 = ∑ x, f x ^ 2 := by
  classical
  let e : (X → ℝ) ≃ₗ[ℝ] EuclideanSpace ℝ X := (WithLp.linearEquiv 2 ℝ (X → ℝ)).symm
  let W' : Submodule ℝ (EuclideanSpace ℝ X) :=
    W.map (e : (X → ℝ) →ₗ[ℝ] EuclideanSpace ℝ X)
  have hrank : Module.finrank ℝ W' = Module.finrank ℝ W := LinearEquiv.finrank_map_eq e W
  let b : OrthonormalBasis (Fin (Module.finrank ℝ W)) ℝ W' :=
    (stdOrthonormalBasis ℝ W').reindex (finCongr hrank)
  have hinner : ∀ (k : Fin (Module.finrank ℝ W)) (w : W'),
      inner ℝ (b k) w = ∑ x, (b k : EuclideanSpace ℝ X) x * (w : EuclideanSpace ℝ X) x := by
    intro k w
    rw [Submodule.coe_inner, PiLp.inner_apply]
    exact Finset.sum_congr rfl fun x _ => by simp [mul_comm]
  refine ⟨fun k x => (b k : EuclideanSpace ℝ X) x, fun k => ?_, fun f hf => ?_⟩
  · have h1 : ‖(b k : EuclideanSpace ℝ X)‖ ^ 2 = 1 := by
      rw [Submodule.norm_coe, b.orthonormal.1 k, one_pow]
    rwa [EuclideanSpace.real_norm_sq_eq] at h1
  · set w : W' := ⟨e f, Submodule.mem_map_of_mem hf⟩ with hw
    have hwx : ∀ x, (w : EuclideanSpace ℝ X) x = f x := fun x => rfl
    refine ⟨fun x => ?_, ?_⟩
    · have h := congrArg (fun v : W' => (v : EuclideanSpace ℝ X) x) (b.sum_repr' w)
      simp only [Submodule.coe_sum, Submodule.coe_smul, hinner, hwx, WithLp.ofLp_sum,
        WithLp.ofLp_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul] at h
      exact h.symm
    · have h := b.sum_sq_norm_inner_right w
      rw [← Submodule.norm_coe w, EuclideanSpace.real_norm_sq_eq] at h
      simp only [Real.norm_eq_abs, sq_abs, hinner, hwx] at h
      exact h

/-- **Rank times Frobenius norm.** Let the rows of `H` be pairwise orthogonal
with common squared norm `κ`. If every column of `M` lies in the span of the
functions `φ i`, `i : ι`, then the correlation of `M` with `H` satisfies
`(∑ H M) ^ 2 ≤ κ |ι| ∑ M ^ 2`. This is Lindsey's lemma for matrices of rank at
most `|ι|`, with the Frobenius norm in place of a product of vector norms. -/
theorem span_bilinear_sum_sq_le {ι : Type*} [Fintype ι] {H : X → Y → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    (φ : ι → X → ℝ) {M : X → Y → ℝ}
    (hM : ∀ y, (fun x => M x y) ∈ Submodule.span ℝ (Set.range φ)) :
    (∑ x, ∑ y, H x y * M x y) ^ 2 ≤ κ * Fintype.card ι * ∑ x, ∑ y, M x y ^ 2 := by
  classical
  by_cases hX : IsEmpty X
  · simp
  have hκ : 0 ≤ κ := by
    obtain ⟨x⟩ := not_isEmpty_iff.mp hX
    rw [← hdiag x]
    exact Finset.sum_nonneg fun y _ => mul_self_nonneg _
  obtain ⟨β, hβ, hexp⟩ := exists_orthonormal_coords (Submodule.span ℝ (Set.range φ))
  have hR : Module.finrank ℝ (Submodule.span ℝ (Set.range φ)) ≤ Fintype.card ι :=
    finrank_range_le_card φ
  set c : Fin (Module.finrank ℝ (Submodule.span ℝ (Set.range φ))) → Y → ℝ :=
    fun k y => ∑ x', β k x' * M x' y with hc
  have hMexp : ∀ x y, M x y = ∑ k, c k y * β k x := fun x y => (hexp _ (hM y)).1 x
  have hpars : ∀ y, ∑ k, c k y ^ 2 = ∑ x, M x y ^ 2 := fun y => (hexp _ (hM y)).2
  have hsum : ∑ k, ∑ x, ∑ y, H x y * β k x * c k y = ∑ x, ∑ y, H x y * M x y := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun y _ => ?_
    rw [hMexp x y, Finset.mul_sum]
    exact Finset.sum_congr rfl fun k _ => by ring
  have hk : ∀ k, (∑ x, ∑ y, H x y * β k x * c k y) ^ 2 ≤ κ * ∑ y, c k y ^ 2 := fun k => by
    have h := bilinear_sum_sq_le hdiag hoff (β k) (c k)
    rwa [hβ k, mul_one] at h
  have hfrob : ∑ k, ∑ y, c k y ^ 2 = ∑ x, ∑ y, M x y ^ 2 := by
    rw [Finset.sum_comm, Finset.sum_congr rfl fun y _ => hpars y, Finset.sum_comm]
  have hnn : 0 ≤ ∑ x, ∑ y, M x y ^ 2 :=
    Finset.sum_nonneg fun x _ => Finset.sum_nonneg fun y _ => sq_nonneg _
  calc (∑ x, ∑ y, H x y * M x y) ^ 2
      = (∑ k, ∑ x, ∑ y, H x y * β k x * c k y) ^ 2 := by rw [hsum]
    _ ≤ (Module.finrank ℝ (Submodule.span ℝ (Set.range φ)) : ℝ) *
          ∑ k, (∑ x, ∑ y, H x y * β k x * c k y) ^ 2 := by
        have h := sq_sum_le_card_mul_sum_sq (s := Finset.univ)
          (f := fun k => ∑ x, ∑ y, H x y * β k x * c k y)
        simpa using h
    _ ≤ (Module.finrank ℝ (Submodule.span ℝ (Set.range φ)) : ℝ) *
          ∑ k, κ * ∑ y, c k y ^ 2 :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun k _ => hk k) (Nat.cast_nonneg _)
    _ = (Module.finrank ℝ (Submodule.span ℝ (Set.range φ)) : ℝ) *
          (κ * ∑ x, ∑ y, M x y ^ 2) := by rw [← Finset.mul_sum, hfrob]
    _ ≤ (Fintype.card ι : ℝ) * (κ * ∑ x, ∑ y, M x y ^ 2) :=
        mul_le_mul_of_nonneg_right (by exact_mod_cast hR) (mul_nonneg hκ hnn)
    _ = κ * Fintype.card ι * ∑ x, ∑ y, M x y ^ 2 := by ring

/-- **Rank times sup norm.** If every column of `M` lies in the span of the
functions `φ i`, `i : ι`, and `|M x y| ≤ B`, then the correlation of `M` with a
matrix `H` whose rows are orthogonal of squared norm `κ` is at most
`B √|ι| √(κ |X| |Y|)`. -/
theorem abs_span_sum_le {ι : Type*} [Fintype ι] {H : X → Y → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    (φ : ι → X → ℝ) {M : X → Y → ℝ} {B : ℝ} (hB0 : 0 ≤ B)
    (hM : ∀ y, (fun x => M x y) ∈ Submodule.span ℝ (Set.range φ))
    (hB : ∀ x y, |M x y| ≤ B) :
    |∑ x, ∑ y, H x y * M x y| ≤
      B * Real.sqrt (Fintype.card ι) * Real.sqrt (κ * Fintype.card X * Fintype.card Y) := by
  by_cases hX : IsEmpty X
  · simp
  have hκ : 0 ≤ κ := by
    obtain ⟨x⟩ := not_isEmpty_iff.mp hX
    rw [← hdiag x]
    exact Finset.sum_nonneg fun y _ => mul_self_nonneg _
  have hfrob : ∑ x, ∑ y, M x y ^ 2 ≤ Fintype.card X * (Fintype.card Y * B ^ 2) := by
    calc ∑ x, ∑ y, M x y ^ 2 ≤ ∑ _x : X, ∑ _y : Y, B ^ 2 :=
          Finset.sum_le_sum fun x _ => Finset.sum_le_sum fun y _ => by
            rw [← sq_abs]
            exact pow_le_pow_left₀ (abs_nonneg _) (hB x y) 2
      _ = Fintype.card X * (Fintype.card Y * B ^ 2) := by simp
  have hK : 0 ≤ κ * Fintype.card X * Fintype.card Y := by positivity
  have hsq : (∑ x, ∑ y, H x y * M x y) ^ 2 ≤
      (B * Real.sqrt (Fintype.card ι) * Real.sqrt (κ * Fintype.card X * Fintype.card Y)) ^ 2 := by
    calc (∑ x, ∑ y, H x y * M x y) ^ 2
        ≤ κ * Fintype.card ι * ∑ x, ∑ y, M x y ^ 2 := span_bilinear_sum_sq_le hdiag hoff φ hM
      _ ≤ κ * Fintype.card ι * (Fintype.card X * (Fintype.card Y * B ^ 2)) :=
          mul_le_mul_of_nonneg_left hfrob (by positivity)
      _ = (B * Real.sqrt (Fintype.card ι) *
            Real.sqrt (κ * Fintype.card X * Fintype.card Y)) ^ 2 := by
          rw [mul_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg _), Real.sq_sqrt hK]
          ring
  exact abs_le_of_sq_le_sq hsq (by positivity)

end Abstract


/-! ### Monomials in two real functions -/

section Monomials

variable {X : Type*}

/-- The span of the monomials `p ^ i * p' ^ j` with `i, j ≤ d`. -/
def monoSpan (p p' : X → ℝ) (d : ℕ) : Submodule ℝ (X → ℝ) :=
  Submodule.span ℝ (Set.range fun ij : Fin (d + 1) × Fin (d + 1) =>
    fun x => p x ^ (ij.1 : ℕ) * p' x ^ (ij.2 : ℕ))

lemma mono_mem_monoSpan (p p' : X → ℝ) {d i j : ℕ} (hi : i ≤ d) (hj : j ≤ d) :
    (fun x => p x ^ i * p' x ^ j) ∈ monoSpan p p' d :=
  Submodule.subset_span ⟨(⟨i, Nat.lt_succ_of_le hi⟩, ⟨j, Nat.lt_succ_of_le hj⟩), rfl⟩

/-- Products of monomial combinations add degrees. -/
lemma mul_mem_monoSpan (p p' : X → ℝ) {d e : ℕ} {f g : X → ℝ}
    (hf : f ∈ monoSpan p p' d) (hg : g ∈ monoSpan p p' e) :
    f * g ∈ monoSpan p p' (d + e) := by
  have hgen : ∀ i j : ℕ, i ≤ d → j ≤ d →
      (fun x => p x ^ i * p' x ^ j) * g ∈ monoSpan p p' (d + e) := by
    intro i j hi hj
    have hle : monoSpan p p' e ≤ (monoSpan p p' (d + e)).comap
        (LinearMap.mulLeft ℝ (fun x => p x ^ i * p' x ^ j)) := by
      refine Submodule.span_le.mpr ?_
      rintro _ ⟨⟨k, l⟩, rfl⟩
      simp only [SetLike.mem_coe, Submodule.mem_comap, LinearMap.mulLeft_apply]
      have heq : (fun x => p x ^ i * p' x ^ j) * (fun x => p x ^ (k : ℕ) * p' x ^ (l : ℕ)) =
          fun x => p x ^ (i + k) * p' x ^ (j + l) := by
        funext x
        simp only [Pi.mul_apply]
        ring
      rw [heq]
      have hk := k.isLt
      have hl := l.isLt
      exact mono_mem_monoSpan p p' (by omega) (by omega)
    exact hle hg
  have hle : monoSpan p p' d ≤ (monoSpan p p' (d + e)).comap (LinearMap.mulRight ℝ g) := by
    refine Submodule.span_le.mpr ?_
    rintro _ ⟨⟨i, j⟩, rfl⟩
    simp only [SetLike.mem_coe, Submodule.mem_comap, LinearMap.mulRight_apply]
    exact hgen i j (Nat.lt_succ_iff.mp i.isLt) (Nat.lt_succ_iff.mp j.isLt)
  exact hle hf

/-- Powers of a quadratic combination of monomials. -/
lemma pow_mem_monoSpan (p p' : X → ℝ) {f : X → ℝ} (hf : f ∈ monoSpan p p' 2) (k : ℕ) :
    f ^ k ∈ monoSpan p p' (2 * k) := by
  induction k with
  | zero =>
    have h : f ^ 0 = fun x => p x ^ 0 * p' x ^ 0 := by
      funext x
      simp
    rw [h]
    exact mono_mem_monoSpan p p' le_rfl le_rfl
  | succ k ih =>
    rw [pow_succ, show 2 * (k + 1) = 2 * k + 2 by ring]
    exact mul_mem_monoSpan p p' ih hf

end Monomials

/-! ### One hidden factor with bounded dynamic range -/

section Factor

variable {X Y : Type*} [Fintype X] [Fintype Y]

/-- The squared modulus of `1 + a b`. -/
lemma norm_one_add_mul_sq (a b : ℂ) :
    ‖1 + a * b‖ ^ 2 = 1 + 2 * (a.re * b.re - a.im * b.im) +
      (a.re ^ 2 + a.im ^ 2) * (b.re ^ 2 + b.im ^ 2) := by
  rw [Complex.sq_norm, Complex.normSq_apply]
  simp only [Complex.add_re, Complex.one_re, Complex.mul_re, Complex.add_im,
    Complex.one_im, Complex.mul_im]
  ring

/-- **One factor with bounded dynamic range.** Let the rows of `H` be orthogonal
with squared norm `κ`, and let `a ≤ ‖1 + α x * β y‖ ^ 2 ≤ b` with `a > 0`. Then
`log ‖1 + α x * β y‖` has correlation at most
`(|log ((a + b) / 2)| / 2 + (3 / 2) (b - a) / (2 a)) √(κ |X| |Y|)` with `H`.

The factor may wind around the origin: only its modulus is constrained. Around
the midpoint `c` of `[a, b]`, `log t = log c + ∑ k ≥ 1, (-1)^(k+1) s^k / k` with
`s = (t - c) / c`, and `s ^ k` is, column by column, a polynomial of degree
`2 k` in `Re α` and `Im α`; the rank-times-sup-norm bound applies to each term. -/
theorem abs_sum_log_norm_one_add_le_of_range {H : X → Y → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    {α : X → ℂ} {β : Y → ℂ} {a b : ℝ} (ha : 0 < a)
    (hrange : ∀ x y, a ≤ ‖1 + α x * β y‖ ^ 2 ∧ ‖1 + α x * β y‖ ^ 2 ≤ b) :
    |∑ x, ∑ y, H x y * Real.log ‖1 + α x * β y‖| ≤
      (|Real.log ((a + b) / 2)| / 2 + 3 / 2 * ((b - a) / (2 * a))) *
        Real.sqrt (κ * Fintype.card X * Fintype.card Y) := by
  classical
  by_cases hXY : IsEmpty X ∨ IsEmpty Y
  · rcases hXY with hX | hY <;> simp
  push Not at hXY
  obtain ⟨⟨x₀⟩, ⟨y₀⟩⟩ := hXY
  have hab : a ≤ b := (hrange x₀ y₀).1.trans (hrange x₀ y₀).2
  set C : ℝ := Real.sqrt (κ * Fintype.card X * Fintype.card Y) with hC
  have hC0 : 0 ≤ C := Real.sqrt_nonneg _
  set c : ℝ := (a + b) / 2 with hc
  have hcpos : 0 < c := by rw [hc]; linarith
  set q : ℝ := (b - a) / (b + a) with hq
  have hq0 : 0 ≤ q := div_nonneg (by linarith) (by linarith)
  have hq1 : q < 1 := by rw [hq, div_lt_one (by linarith)]; linarith
  set t : X → Y → ℝ := fun x y => ‖1 + α x * β y‖ ^ 2 with ht
  set s : X → Y → ℝ := fun x y => (t x y - c) / c with hs
  have hsq : ∀ x y, |s x y| ≤ q := by
    intro x y
    have h1 := (hrange x y).1
    have h2 := (hrange x y).2
    simp only [hs, ht]
    rw [abs_div, abs_of_pos hcpos, div_le_iff₀ hcpos, abs_le]
    have hqc : q * c = (b - a) / 2 := by
      have hba : b + a ≠ 0 := by linarith
      rw [hq, hc]
      field_simp
      ring
    constructor <;> nlinarith
  have hs1 : ∀ x y, |s x y| < 1 := fun x y => (hsq x y).trans_lt hq1
  -- the logarithm around the midpoint
  have hlog : ∀ x y, Real.log ‖1 + α x * β y‖ =
      Real.log c / 2 + Real.log (1 + s x y) / 2 := by
    intro x y
    have hpos : 0 < ‖1 + α x * β y‖ := by
      have h1 := (hrange x y).1
      by_contra h0
      push Not at h0
      have : ‖1 + α x * β y‖ = 0 := le_antisymm h0 (norm_nonneg _)
      rw [this] at h1
      norm_num at h1
      linarith
    have h1s : 0 < 1 + s x y := by linarith [(abs_lt.mp (hs1 x y)).1]
    have htcs : t x y = c * (1 + s x y) := by
      simp only [hs]
      field_simp
      ring
    have h2 : Real.log (t x y) = 2 * Real.log ‖1 + α x * β y‖ := by
      simp only [ht]
      rw [Real.log_pow]
      push_cast
      ring
    rw [htcs, Real.log_mul hcpos.ne' h1s.ne'] at h2
    linarith
  -- monomials in `Re α` and `Im α`
  set p : X → ℝ := fun x => (α x).re with hp
  set p' : X → ℝ := fun x => (α x).im with hp'
  have hcol : ∀ y, (fun x => s x y) ∈ monoSpan p p' 2 := by
    intro y
    have heq : (fun x => s x y) =
        ((1 - c) / c) • (fun x => p x ^ 0 * p' x ^ 0) +
        (2 * (β y).re / c) • (fun x => p x ^ 1 * p' x ^ 0) +
        (-(2 * (β y).im) / c) • (fun x => p x ^ 0 * p' x ^ 1) +
        (((β y).re ^ 2 + (β y).im ^ 2) / c) • (fun x => p x ^ 2 * p' x ^ 0) +
        (((β y).re ^ 2 + (β y).im ^ 2) / c) • (fun x => p x ^ 0 * p' x ^ 2) := by
      funext x
      simp only [hs, ht, hp, hp', norm_one_add_mul_sq, Pi.add_apply, Pi.smul_apply,
        smul_eq_mul]
      field_simp
      ring
    rw [heq]
    refine Submodule.add_mem _ (Submodule.add_mem _ (Submodule.add_mem _
      (Submodule.add_mem _ ?_ ?_) ?_) ?_) ?_ <;>
      exact Submodule.smul_mem _ _ (mono_mem_monoSpan p p' (by norm_num) (by norm_num))
  -- each term of the series
  have hterm : ∀ k : ℕ, |∑ x, ∑ y, H x y * s x y ^ k| ≤ q ^ k * (2 * k + 1) * C := by
    intro k
    have hmem : ∀ y, (fun x => s x y ^ k) ∈ Submodule.span ℝ (Set.range
        fun ij : Fin (2 * k + 1) × Fin (2 * k + 1) =>
          fun x => p x ^ (ij.1 : ℕ) * p' x ^ (ij.2 : ℕ)) := by
      intro y
      have h := pow_mem_monoSpan p p' (hcol y) k
      have heq : (fun x => s x y) ^ k = fun x => s x y ^ k := by
        funext x
        simp
      rw [heq] at h
      exact h
    have h := abs_span_sum_le hdiag hoff _ (pow_nonneg hq0 k) hmem
      (fun x y => by rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) (hsq x y) k)
    have hcard : Real.sqrt (Fintype.card (Fin (2 * k + 1) × Fin (2 * k + 1))) = 2 * k + 1 := by
      rw [Fintype.card_prod, Fintype.card_fin]
      push_cast
      rw [Real.sqrt_mul_self (by positivity)]
    rw [hcard] at h
    exact h
  -- the series for `log (1 + s)`
  have hser : ∀ x y, HasSum (fun n : ℕ => -((-1 : ℝ) ^ (n + 1)) / (n + 1) * s x y ^ (n + 1))
      (Real.log (1 + s x y)) := by
    intro x y
    have h := Real.hasSum_pow_div_log_of_abs_lt_one (x := -s x y) (by rw [abs_neg]; exact hs1 x y)
    rw [sub_neg_eq_add] at h
    have h' := h.neg
    rw [neg_neg] at h'
    convert h' using 1
    funext n
    rw [neg_pow]
    ring_nf
  have hsum : HasSum (fun n : ℕ => -((-1 : ℝ) ^ (n + 1)) / (n + 1) *
      ∑ x, ∑ y, H x y * s x y ^ (n + 1)) (∑ x, ∑ y, H x y * Real.log (1 + s x y)) := by
    have h : HasSum (fun n : ℕ => ∑ x, ∑ y,
        H x y * (-((-1 : ℝ) ^ (n + 1)) / (n + 1) * s x y ^ (n + 1)))
        (∑ x, ∑ y, H x y * Real.log (1 + s x y)) :=
      hasSum_sum fun x _ => hasSum_sum fun y _ => (hser x y).mul_left (H x y)
    convert h using 1
    funext n
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun y _ => by ring
  have hbound : ∀ n : ℕ, ‖-((-1 : ℝ) ^ (n + 1)) / (n + 1) *
      ∑ x, ∑ y, H x y * s x y ^ (n + 1)‖ ≤ 3 * q * C * q ^ n := by
    intro n
    have hcoef : |-((-1 : ℝ) ^ (n + 1)) / (n + 1)| = 1 / (n + 1) := by
      rw [abs_div, abs_neg, abs_pow, abs_neg, abs_one, one_pow,
        abs_of_pos (by positivity : (0 : ℝ) < n + 1)]
    have h := hterm (n + 1)
    push_cast at h
    rw [Real.norm_eq_abs, abs_mul, hcoef]
    have hn : (0 : ℝ) < n + 1 := by positivity
    calc 1 / (n + 1) * |∑ x, ∑ y, H x y * s x y ^ (n + 1)|
        ≤ 1 / (n + 1) * (q ^ (n + 1) * (2 * (n + 1) + 1) * C) :=
          mul_le_mul_of_nonneg_left h (by positivity)
      _ = q ^ (n + 1) * C * ((2 * (n + 1) + 1) / (n + 1)) := by
          field_simp
      _ ≤ q ^ (n + 1) * C * 3 := by
          apply mul_le_mul_of_nonneg_left _ (by positivity)
          rw [div_le_iff₀ hn]
          linarith
      _ = 3 * q * C * q ^ n := by ring
  have hgeom : HasSum (fun n : ℕ => 3 * q * C * q ^ n) (3 * q * C * (1 - q)⁻¹) :=
    (hasSum_geometric_of_lt_one hq0 hq1).mul_left _
  have hlog1 := hsum.norm_le_of_bounded hgeom hbound
  rw [Real.norm_eq_abs] at hlog1
  have hratio : q * (1 - q)⁻¹ = (b - a) / (2 * a) := by
    have hba : b + a ≠ 0 := by linarith
    have h1q : 1 - q = 2 * a / (b + a) := by
      rw [hq]
      field_simp
      ring
    rw [h1q, inv_div, hq]
    field_simp
  have hH : |∑ x, ∑ y, H x y| ≤ C := by
    have h := abs_bilinear_sum_le hdiag hoff (p := fun _ => (1 : ℝ)) (q := fun _ => (1 : ℝ))
      zero_le_one zero_le_one (fun _ => by simp) (fun _ => by simp)
    have heq : (∑ x, ∑ y, H x y * (fun _ : X => (1 : ℝ)) x * (fun _ : Y => (1 : ℝ)) y) =
        ∑ x, ∑ y, H x y := by simp
    rw [heq, one_mul, one_mul] at h
    exact h
  have hsplit : ∑ x, ∑ y, H x y * Real.log ‖1 + α x * β y‖ =
      Real.log c / 2 * ∑ x, ∑ y, H x y +
        (∑ x, ∑ y, H x y * Real.log (1 + s x y)) / 2 := by
    simp only [hlog, Finset.mul_sum, Finset.sum_div, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
    ring
  rw [hsplit]
  calc |Real.log c / 2 * ∑ x, ∑ y, H x y + (∑ x, ∑ y, H x y * Real.log (1 + s x y)) / 2|
      ≤ |Real.log c| / 2 * |∑ x, ∑ y, H x y| +
          |∑ x, ∑ y, H x y * Real.log (1 + s x y)| / 2 := by
        refine (abs_add_le _ _).trans (le_of_eq ?_)
        rw [abs_mul, abs_div, abs_div, abs_two]
    _ ≤ |Real.log c| / 2 * C + 3 * q * C * (1 - q)⁻¹ / 2 := by
        gcongr
    _ = (|Real.log c| / 2 + 3 / 2 * (q * (1 - q)⁻¹)) * C := by ring
    _ = _ := by rw [hratio]

/-- **One factor with modulus in `[exp (-T), exp T]`.** The correlation of
`log ‖1 + α x * β y‖` with `H` is at most `(T + exp (4 T)) √(κ |X| |Y|)`. -/
theorem abs_sum_log_norm_one_add_le_of_exp_range {H : X → Y → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    {α : X → ℂ} {β : Y → ℂ} {T : ℝ} (hT : 0 ≤ T)
    (hrange : ∀ x y, Real.exp (-T) ≤ ‖1 + α x * β y‖ ∧ ‖1 + α x * β y‖ ≤ Real.exp T) :
    |∑ x, ∑ y, H x y * Real.log ‖1 + α x * β y‖| ≤
      (T + Real.exp (4 * T)) * Real.sqrt (κ * Fintype.card X * Fintype.card Y) := by
  set a : ℝ := Real.exp (-(2 * T)) with ha
  set b : ℝ := Real.exp (2 * T) with hb
  have hapos : 0 < a := Real.exp_pos _
  have hrange2 : ∀ x y, a ≤ ‖1 + α x * β y‖ ^ 2 ∧ ‖1 + α x * β y‖ ^ 2 ≤ b := by
    intro x y
    have h1 := (hrange x y).1
    have h2 := (hrange x y).2
    have hsa : a = Real.exp (-T) ^ 2 := by rw [ha, ← Real.exp_nat_mul]; ring_nf
    have hsb : b = Real.exp T ^ 2 := by rw [hb, ← Real.exp_nat_mul]; ring_nf
    rw [hsa, hsb]
    exact ⟨pow_le_pow_left₀ (Real.exp_pos _).le h1 2,
      pow_le_pow_left₀ (norm_nonneg _) h2 2⟩
  have h := abs_sum_log_norm_one_add_le_of_range hdiag hoff hapos hrange2
  have hab1 : a * b = 1 := by rw [ha, hb, ← Real.exp_add]; simp
  have hab : a ≤ b := by rw [ha, hb]; exact Real.exp_le_exp.mpr (by linarith)
  have hc1 : 1 ≤ (a + b) / 2 := by nlinarith [sq_nonneg (a - 1)]
  have hlogc : |Real.log ((a + b) / 2)| / 2 ≤ T := by
    rw [abs_of_nonneg (Real.log_nonneg hc1)]
    have : Real.log ((a + b) / 2) ≤ Real.log b :=
      Real.log_le_log (by linarith) (by linarith)
    rw [hb, Real.log_exp] at this
    linarith
  have hfrac : 3 / 2 * ((b - a) / (2 * a)) ≤ Real.exp (4 * T) := by
    have hba : b / a = Real.exp (4 * T) := by
      rw [ha, hb, ← Real.exp_sub]
      ring_nf
    have : (b - a) / (2 * a) = (b / a - 1) / 2 := by field_simp
    rw [this, hba]
    linarith [Real.exp_pos (4 * T)]
  calc _ ≤ _ := h
    _ ≤ (T + Real.exp (4 * T)) * Real.sqrt (κ * Fintype.card X * Fintype.card Y) :=
        mul_le_mul_of_nonneg_right (by linarith) (Real.sqrt_nonneg _)

end Factor


/-! ### Restricted Boltzmann machines with bounded hidden factors -/

/-- **Log-amplitude correlation with bounded dynamic range.** If every hidden
factor of an RBM has modulus in `[exp (-T), exp T]`, its log-amplitude has
correlation at most `(A + m (T + exp (4 T))) √(κ |X| |Y|)` with a matrix `H`
whose rows are orthogonal of squared norm `κ`. Hidden angles may cross the unit
circle; only the modulus of each factor is constrained. -/
theorem rbm_boundedRange_logAmplitude_correlation_le {n m : ℕ} (rbm : BinaryRBM n m)
    (S : Finset (Fin n)) {H : (↥S → Fin 2) → (↥Sᶜ → Fin 2) → ℝ} {κ : ℝ}
    (hdiag : ∀ x, ∑ y, H x y * H x y = κ)
    (hoff : ∀ x x', x ≠ x' → ∑ y, H x y * H x' y = 0)
    {T A : ℝ} (hT : 0 ≤ T)
    (hrange : ∀ v j, Real.exp (-T) ≤ ‖1 + Complex.exp (rbm.theta v j)‖ ∧
      ‖1 + Complex.exp (rbm.theta v j)‖ ≤ Real.exp T)
    (hA : |rbm.scale.re| + ∑ i, |(rbm.visBias i).re| ≤ A) :
    |∑ x, ∑ y, H x y * Real.log ‖rbm.eval (joinConfig S x y)‖| ≤
      (A + m * (T + Real.exp (4 * T))) *
        Real.sqrt (κ * Fintype.card (↥S → Fin 2) * Fintype.card (↥Sᶜ → Fin 2)) := by
  classical
  have hne : ∀ v j, 1 + Complex.exp (rbm.theta v j) ≠ 0 := by
    intro v j h0
    have h := (hrange v j).1
    rw [h0, norm_zero] at h
    linarith [Real.exp_pos (-T)]
  refine rbm_logAmplitude_correlation_le_of_units rbm S hdiag hoff hne hA fun j => ?_
  set α : (↥S → Fin 2) → ℂ := fun x =>
    Complex.exp (rbm.hidBias j + ∑ i : ↥S, rbm.weights j i * bitVal (x i)) with hα
  set β : (↥Sᶜ → Fin 2) → ℂ := fun y =>
    Complex.exp (∑ i : ↥Sᶜ, rbm.weights j i * bitVal (y i)) with hβ
  have hprod : ∀ x y, Complex.exp (rbm.theta (joinConfig S x y) j) = α x * β y :=
    fun x y => rbm.exp_theta_joinConfig S j x y
  have h := abs_sum_log_norm_one_add_le_of_exp_range hdiag hoff (α := α) (β := β) hT
    (fun x y => by rw [← hprod]; exact hrange _ j)
  simpa only [hprod] using h

/-- **Hidden-unit lower bound at fixed contrast with bounded dynamic range.**
Let every hidden factor of an RBM on `2 L` qubits have modulus in
`[exp (-T), exp T]`, and let `A` bound the real parts of the scale and visible
biases. If the log-modulus of the amplitude is at least `τ + Γ / 2` where
`ψ_L v = -1` and at most `τ - Γ / 2` where `ψ_L v = 1`, for `ψ_L = volumeLawRBM L`,
then `Γ / 2 * 2 ^ L ≤ (A + |τ| + m (T + exp (4 T))) √(2 ^ L)`.

Hidden angles may cross the unit circle. For fixed `Γ, A, τ, T` the number of
hidden units grows like `2 ^ (L / 2)`, and the bound stays exponential as long
as `exp (4 T)` is small compared with `2 ^ (L / 2)`. -/
theorem rbm_boundedRange_contrast_lower_bound {L m : ℕ} (rbm : BinaryRBM (2 * L) m)
    {T A τ Γ : ℝ} (hT : 0 ≤ T)
    (hrange : ∀ v j, Real.exp (-T) ≤ ‖1 + Complex.exp (rbm.theta v j)‖ ∧
      ‖1 + Complex.exp (rbm.theta v j)‖ ≤ Real.exp T)
    (hA : |rbm.scale.re| + ∑ i, |(rbm.visBias i).re| ≤ A)
    (hallowed : ∀ v, (volumeLawRBM L).eval v = -1 → τ + Γ / 2 ≤ Real.log ‖rbm.eval v‖)
    (hforbidden : ∀ v, (volumeLawRBM L).eval v = 1 → Real.log ‖rbm.eval v‖ ≤ τ - Γ / 2) :
    Γ / 2 * 2 ^ L ≤ (A + |τ| + m * (T + Real.exp (4 * T))) * Real.sqrt (2 ^ L) := by
  have hdiag : ∀ x, ∑ y, pairSign L x y * pairSign L x y = (2 : ℝ) ^ L := fun x => by
    rw [pairSign_row_inner, ite_eq_left rfl]
  have hoff : ∀ x x', x ≠ x' → ∑ y, pairSign L x y * pairSign L x' y = 0 := fun x x' h => by
    rw [pairSign_row_inner, ite_eq_right h]
  have hcorr := rbm_boundedRange_logAmplitude_correlation_le rbm (leftHalf L) hdiag hoff hT
    hrange hA
  rw [card_leftHalf_config, card_rightHalf_config] at hcorr
  push_cast at hcorr
  have h := contrast_lower_bound_of_correlation rbm hcorr hallowed hforbidden
  have hrw : A + (m : ℝ) * (T + Real.exp (4 * T)) + |τ| =
      A + |τ| + m * (T + Real.exp (4 * T)) := by ring
  rwa [hrw] at h

end RBM
end RigorousNN
