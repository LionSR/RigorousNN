/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Analysis.Complex.Polynomial.Basic
import Mathlib.Analysis.InnerProductSpace.LinearMap
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.RingTheory.Artinian.Module
import Mathlib.Topology.Bases

/-!
# The conditional probability at one site of a tensor-RNN and the coefficients of the update

In the tensor-RNN of Wu, Rossi, Vicentini, and Carleo (2023, `arXiv:2206.12363`, [Wu2023]) the
memory at a site is `f_σ(x, y) / N`, where `x` and `y` are two previous memories and `f_σ` is affine
in each of them. With the weights `1`, the probability of the spin `σ` is proportional to
`|f_σ(x, y)|²`.

We fix `χ` of the `(χ + 1)²` coefficients of every entry of `f_0`, those of the products `x_i · 1`,
and of `f_1`, those of `1 · y_i`. This fixes a basis of the memory space for each spin. If
`f_0 = x` and `f_1 = y + 2 e`, a variation of the other coefficients that does not change the
conditional probabilities to first order is zero (`variation_eq_zero`). It is sufficient to know
this for finitely many inputs of the form `x = w_m / √m`, with unit vectors `w_m`
(`exists_inputs`).
`TensorRNNStrictTensor` shows that a network can have these inputs, and counts parameters.
-/

open scoped BigOperators Matrix Topology ComplexConjugate

namespace RigorousNN.Autoregressive.TensorRNN

variable {ι : Type*} [Fintype ι]

/-- The coefficients of the update at one site: the entry `c σ s a b` belongs to the product of the
`a`-th entry of `(1, hx)` and the `b`-th entry of `(1, hy)`. -/
abbrev SiteCoeff (ι : Type*) := Fin 2 → ι → Option ι → Option ι → ℂ

/-- The vector `(1, x)`. -/
def affineVec (x : ι → ℂ) (a : Option ι) : ℂ := a.elim 1 x

/-- The update with coefficients `c`. -/
def evalCoeff (c : SiteCoeff ι) (x y : ι → ℂ) (σ : Fin 2) (s : ι) : ℂ :=
  ∑ a, ∑ b, c σ s a b * affineVec x a * affineVec y b

/-! ### The derivative of a conditional probability at one site -/

/-- The free coordinates of a variation of the coefficients of one spin: the products with the entry
`1` of the first vector, and the products of two entries of the memories. -/
abbrev Free (ι : Type*) := Option ι ⊕ ι × ι

/-- The matrix with the free coordinates `u`; the entries for `(some i, none)` are `0`. -/
def core (u : Free ι → ℂ) : Option ι → Option ι → ℂ
  | none, b => u (.inl b)
  | some _, none => 0
  | some i, some j => u (.inr (i, j))

/-- The variations of the coefficients of one site. For the spin `0` the entries of `Mx` are fixed,
and for the spin `1` those of `My`. -/
abbrev Variation (ι : Type*) := Fin 2 → ι → Free ι → ℂ

/-- The coefficients of a variation. -/
def Variation.coeff : Variation ι →ₗ[ℝ] SiteCoeff ι where
  toFun u σ s a b := if σ = 0 then core (u 0 s) a b else core (u 1 s) b a
  map_add' u v := by
    funext σ s a b
    cases a <;> cases b <;> fin_cases σ <;> simp [core]
  map_smul' r u := by
    funext σ s a b
    cases a <;> cases b <;> fin_cases σ <;> simp [core]

/-- The unnormalized probability of the spin `σ` for the inputs `x` and `y`. -/
noncomputable def siteWeight (c : SiteCoeff ι) (x y : ι → ℂ) (σ : Fin 2) : ℝ :=
  ∑ s, ‖evalCoeff c x y σ s‖ ^ 2

/-- Half the derivative of `siteWeight` in the direction `d`. -/
noncomputable def siteDeriv (c d : SiteCoeff ι) (x y : ι → ℂ) (σ : Fin 2) : ℝ :=
  ∑ s, (conj (evalCoeff c x y σ s) * evalCoeff d x y σ s).re

/-- The derivative of the conditional probability of the spin `1` in the direction `d`, up to a
nonzero factor. -/
noncomputable def siteWronskian (c : SiteCoeff ι) (x y : ι → ℂ) (d : SiteCoeff ι) : ℝ :=
  siteWeight c x y 0 * siteDeriv c d x y 1 - siteWeight c x y 1 * siteDeriv c d x y 0

lemma quartic_eq_zero {a b c d e : ℝ}
    (h : ∀ t : ℝ, a + b * t + c * t ^ 2 + d * t ^ 3 + e * t ^ 4 = 0) :
    a = 0 ∧ b = 0 ∧ c = 0 ∧ d = 0 ∧ e = 0 := by
  have h0 := h 0
  have h1 := h 1
  have h2 := h (-1)
  have h3 := h 2
  have h4 := h (-2)
  norm_num at h0 h1 h2 h3 h4
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> linarith

lemma eq_zero_of_re_form {T : ι → ι → ℂ}
    (h : ∀ x : ι → ℂ, ∀ z : ℂ, (∑ s, conj (x s) * ∑ i, z * T s i * x i).re = 0) : T = 0 := by
  classical
  have h1 : ∀ x : ι → ℂ, ∑ s, conj (x s) * ∑ i, T s i * x i = 0 := fun x => by
    have h2 : ∀ z : ℂ, (z * ∑ s, conj (x s) * ∑ i, T s i * x i).re = 0 := fun z => by
      rw [← h x z, Finset.mul_sum]
      congr 1
      refine Finset.sum_congr rfl fun s _ => ?_
      rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring
    have h3 := h2 1
    have h4 := h2 Complex.I
    apply Complex.ext
    · simpa using h3
    · simpa using h4
  have h2 : Matrix.toEuclideanLin (𝕜 := ℂ) (Matrix.of T) = 0 := by
    rw [← inner_map_self_eq_zero]
    intro x
    have := congrArg conj (h1 x)
    simpa [PiLp.inner_apply, Matrix.toLpLin_apply, Matrix.mulVec, dotProduct, mul_comm] using this
  have h3 : Matrix.of T = 0 := by simpa using h2
  exact h3

/-- A variation of the coefficients with free coordinates `u` is determined by the derivative of
`|x + β e|²`. -/
lemma core_eq_zero {u : ι → Free ι → ℂ} (β : ι → ℂ)
    (h : ∀ x y : ι → ℂ, ∑ s, (conj (x s + β s) *
      ∑ a, ∑ b, core (u s) a b * affineVec x a * affineVec y b).re = 0) : u = 0 := by
  classical
  -- the parts of degree 1 and 2 in `x`
  let P : (ι → ℂ) → ι → ℂ := fun y s => u s (.inl none) + ∑ j, u s (.inl (some j)) * y j
  let Q : (ι → ℂ) → ι → ι → ℂ := fun y s i => ∑ j, u s (.inr (i, j)) * y j
  have hs : ∀ (t : ℝ) (x y : ι → ℂ) (s : ι), ∑ a, ∑ b, core (u s) a b *
      affineVec (fun i => (t : ℂ) * x i) a * affineVec y b = P y s + t * ∑ i, Q y s i * x i := by
    intro t x y s
    simp only [Fintype.sum_option, core, affineVec, Option.elim_none, Option.elim_some, mul_one,
      zero_mul, zero_add, P, Q, Finset.mul_sum, Finset.sum_mul]
    congr 1
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  have h2 : ∀ x y : ι → ℂ, (∑ s, (conj (β s) * P y s).re) = 0 ∧
      (∑ s, (conj (x s) * P y s).re + ∑ s, (conj (β s) * ∑ i, Q y s i * x i).re) = 0 ∧
        (∑ s, (conj (x s) * ∑ i, Q y s i * x i).re) = 0 := fun x y => by
    have := quartic_eq_zero (a := ∑ s, (conj (β s) * P y s).re)
      (b := ∑ s, (conj (x s) * P y s).re + ∑ s, (conj (β s) * ∑ i, Q y s i * x i).re)
      (c := ∑ s, (conj (x s) * ∑ i, Q y s i * x i).re) (d := 0) (e := 0) fun t => by
        rw [zero_mul, zero_mul, add_zero, add_zero, ← h (fun i => (t : ℂ) * x i) y]
        simp only [hs, add_mul, Finset.sum_mul, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun s _ => ?_
        simp only [map_add, map_mul, Complex.conj_ofReal, Complex.add_re, Complex.mul_re,
          Complex.mul_im, Complex.add_im, Complex.ofReal_re, Complex.ofReal_im]
        ring
    exact ⟨this.1, this.2.1, this.2.2.1⟩
  have hQ : ∀ y, Q y = 0 := fun y => eq_zero_of_re_form fun x z => by
    have := (h2 x fun j => z * y j).2.2
    rw [Complex.re_sum, ← this]
    refine Finset.sum_congr rfl fun s _ => ?_
    congr 2
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Q, Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by ring
  have hP : ∀ y, P y = 0 := fun y => by
    have := (h2 (P y) y).2.1
    simp only [hQ, Pi.zero_apply, zero_mul, Finset.sum_const_zero, mul_zero, Complex.zero_re,
      add_zero, ← Complex.normSq_eq_conj_mul_self, Complex.ofReal_re] at this
    funext s
    exact Complex.normSq_eq_zero.1
      ((Finset.sum_eq_zero_iff_of_nonneg fun _ _ => Complex.normSq_nonneg _).1 this s
        (Finset.mem_univ s))
  have h0 : ∀ s, u s (.inl none) = 0 := fun s => by simpa [P] using congrFun (hP 0) s
  funext s k
  rcases k with (_ | j) | ⟨i, j⟩
  · exact h0 s
  · simpa [P, h0, Pi.single_apply] using congrFun (hP (Pi.single j 1)) s
  · simpa [Q, Pi.single_apply] using congrFun (congrFun (hQ (Pi.single j 1)) s) i

variable [DecidableEq ι]

/-- The coefficients of the updates `x` for the spin `0` and `y + 2 e` for the spin `1`, where `e`
is the unit vector at `s₀`. -/
def baseCoeff (s₀ : ι) : SiteCoeff ι := fun σ s a b =>
  if σ = 0 then if a = some s ∧ b = none then 1 else 0
  else if a = none then if b = some s then 1 else if b = none ∧ s = s₀ then 2 else 0 else 0

lemma evalCoeff_base_zero (s₀ : ι) (x y : ι → ℂ) (s : ι) :
    evalCoeff (baseCoeff s₀) x y 0 s = x s := by
  simp [evalCoeff, baseCoeff, Fintype.sum_option, affineVec]

lemma evalCoeff_base_one (s₀ : ι) (x y : ι → ℂ) (s : ι) :
    evalCoeff (baseCoeff s₀) x y 1 s = y s + (if s = s₀ then 2 else 0) := by
  simp [evalCoeff, baseCoeff, Fintype.sum_option, affineVec, add_comm]

omit [DecidableEq ι] in
lemma siteDeriv_smul_left (c d : SiteCoeff ι) (x y : ι → ℂ) (σ : Fin 2) (γ β : ι → ℂ)
    (hc : ∀ t : ℝ, ∀ s, evalCoeff c (fun i => (t : ℂ) * x i) y σ s = β s + t * γ s) :
    ∃ b e : ℝ, ∀ t : ℝ, siteDeriv c d (fun i => (t : ℂ) * x i) y σ =
      siteDeriv c d 0 y σ + b * t + e * t ^ 2 := by
  let P : ι → ℂ := fun s => ∑ b, d σ s none b * affineVec y b
  let Q : ι → ℂ := fun s => ∑ i, ∑ b, d σ s (some i) b * x i * affineVec y b
  have hd : ∀ (t : ℝ) s, evalCoeff d (fun i => (t : ℂ) * x i) y σ s = P s + t * Q s := fun t s => by
    simp only [evalCoeff, P, Q, Fintype.sum_option (α := ι) (f := fun a => ∑ b, _), affineVec,
      Option.elim_none, Option.elim_some, mul_one, Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  have h0 : (0 : ι → ℂ) = fun i => ((0 : ℝ) : ℂ) * x i := by funext i; simp
  refine ⟨∑ s, ((conj (β s) * Q s).re + (conj (γ s) * P s).re), ∑ s, (conj (γ s) * Q s).re,
    fun t => ?_⟩
  rw [h0]
  simp only [siteDeriv, hc, hd, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun s _ => ?_
  simp only [map_add, map_mul, Complex.conj_ofReal, Complex.add_re, Complex.mul_re,
    Complex.mul_im, Complex.add_im, Complex.ofReal_re, Complex.ofReal_im]
  ring

/-- The coefficients with the two memories exchanged. -/
def SiteCoeff.swap (c : SiteCoeff ι) : SiteCoeff ι := fun σ s a b => c σ s b a

omit [DecidableEq ι] in
lemma evalCoeff_swap (c : SiteCoeff ι) (x y : ι → ℂ) :
    evalCoeff (SiteCoeff.swap c) y x = evalCoeff c x y := by
  funext σ s
  rw [evalCoeff, Finset.sum_comm]
  exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => mul_right_comm _ _ _

omit [DecidableEq ι] in
lemma siteDeriv_swap (c d : SiteCoeff ι) (x y : ι → ℂ) :
    siteDeriv (SiteCoeff.swap c) (SiteCoeff.swap d) y x = siteDeriv c d x y := by
  funext σ
  simp only [siteDeriv, evalCoeff_swap]

/-- **The derivatives of the conditional probability determine the variation**, if all inputs are
allowed. -/
theorem variation_eq_zero (s₀ : ι) (u : Variation ι)
    (h : ∀ x y, siteWronskian (baseCoeff s₀) x y (Variation.coeff u) = 0) : u = 0 := by
  set d := Variation.coeff u with hd
  let N : (ι → ℂ) → ℝ := fun y => ∑ s, ‖y s + (if s = s₀ then 2 else 0)‖ ^ 2
  have hw0 : ∀ x y, siteWeight (baseCoeff s₀) x y 0 = ∑ s, ‖x s‖ ^ 2 := fun x y => by
    simp [siteWeight, evalCoeff_base_zero]
  have hw1 : ∀ x y, siteWeight (baseCoeff s₀) x y 1 = N y := fun x y => by
    simp [siteWeight, evalCoeff_base_one, N]
  have hpos : ∀ x : ι → ℂ, x ≠ 0 → 0 < ∑ s, ‖x s‖ ^ 2 := fun x hx => by
    obtain ⟨s, hs⟩ := Function.ne_iff.1 hx
    exact Finset.sum_pos' (fun _ _ => by positivity)
      ⟨s, Finset.mem_univ _, pow_pos (norm_pos_iff.2 hs) 2⟩
  have key : ∀ x y, (∑ s, ‖x s‖ ^ 2) * siteDeriv (baseCoeff s₀) d x y 1 =
      N y * siteDeriv (baseCoeff s₀) d x y 0 := fun x y => by
    have := h x y
    rw [siteWronskian, hw0, hw1] at this
    linarith
  -- scaling of `x`
  have hx : ∀ x y, x ≠ 0 → siteDeriv (baseCoeff s₀) d x y 1 = siteDeriv (baseCoeff s₀) d 0 y 1 ∧
      N y * siteDeriv (baseCoeff s₀) d 0 y 0 = 0 ∧
      ∀ t : ℝ, N y * siteDeriv (baseCoeff s₀) d (fun i => (t : ℂ) * x i) y 0 =
        t ^ 2 * (N y * siteDeriv (baseCoeff s₀) d x y 0) := by
    intro x y hx
    obtain ⟨b, e, h0⟩ := siteDeriv_smul_left (baseCoeff s₀) d x y 0 x 0 fun t s => by
      simp [evalCoeff_base_zero]
    obtain ⟨b', e', h1⟩ := siteDeriv_smul_left (baseCoeff s₀) d x y 1 0
      (fun s => y s + if s = s₀ then 2 else 0) fun t s => by simp [evalCoeff_base_one]
    have hq := quartic_eq_zero
      (a := -(N y * siteDeriv (baseCoeff s₀) d 0 y 0)) (b := -(N y * b))
      (c := (∑ s, ‖x s‖ ^ 2) * siteDeriv (baseCoeff s₀) d 0 y 1 - N y * e)
      (d := (∑ s, ‖x s‖ ^ 2) * b') (e := (∑ s, ‖x s‖ ^ 2) * e') fun t => by
        have := key (fun i => (t : ℂ) * x i) y
        rw [h0, h1] at this
        simp only [norm_mul, Complex.norm_real, Real.norm_eq_abs, mul_pow, sq_abs,
          ← Finset.mul_sum] at this
        linarith
    obtain ⟨q1, q2, q3, q4, q5⟩ := hq
    have hp := (hpos x hx).ne'
    have hb := (mul_eq_zero.1 q4).resolve_left hp
    have he := (mul_eq_zero.1 q5).resolve_left hp
    have e1 : x = fun i => ((1 : ℝ) : ℂ) * x i := by funext i; simp
    have g1 := h1 1
    have g0 := h0 1
    rw [← e1] at g1 g0
    refine ⟨by rw [g1, hb, he]; ring, by linarith, fun t => ?_⟩
    rw [h0, g0]
    linear_combination (t ^ 2 - 1) * q1 + (t ^ 2 - t) * q2
  have hD1 : ∀ x y, siteDeriv (baseCoeff s₀) d x y 1 =
      siteDeriv (baseCoeff s₀) d 0 y 1 := fun x y => by
    by_cases h0 : x = 0
    · rw [h0]
    · exact (hx x y h0).1
  have hN0 : N 0 = 4 := by simp [N, apply_ite, ite_pow]; norm_num
  have hD00 : ∀ x, siteDeriv (baseCoeff s₀) d x 0 0 = 0 := fun x => by
    by_cases h0 : x = 0
    · simp [h0, siteDeriv, evalCoeff_base_zero]
    · have h1 := (hx x 0 h0).2.2 (-1)
      have h2 : siteDeriv (baseCoeff s₀) d (fun i => ((-1 : ℝ) : ℂ) * x i) 0 0 =
          -siteDeriv (baseCoeff s₀) d x 0 0 := by
        simp only [siteDeriv, evalCoeff_base_zero, ← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun s _ => ?_
        have : ∀ x' : ι → ℂ, evalCoeff d x' 0 0 s = u 0 s (.inl none) := fun x' => by
          simp [evalCoeff, hd, Variation.coeff, Fintype.sum_option, affineVec, core]
        simp [this]
      rw [h2, hN0] at h1
      linarith
  have hD0 : ∀ x y, siteDeriv (baseCoeff s₀) d x y 0 = 0 := fun x y => by
    by_cases h0 : x = 0
    · simp [h0, siteDeriv, evalCoeff_base_zero]
    by_cases hy : y = 0
    · rw [hy, hD00]
    obtain ⟨b, e, h1⟩ := siteDeriv_smul_left (SiteCoeff.swap (baseCoeff s₀)) (SiteCoeff.swap d) y x
      0 0 x fun t s => by simp [evalCoeff_swap, evalCoeff_base_zero]
    obtain ⟨b', e', h2⟩ := siteDeriv_smul_left (SiteCoeff.swap (baseCoeff s₀)) (SiteCoeff.swap d) y
      0 1 y (fun s => if s = s₀ then 2 else 0) fun t s => by
        simp [evalCoeff_swap, evalCoeff_base_one, add_comm]
    simp only [siteDeriv_swap, hD00] at h1 h2
    have hN : ∀ t : ℝ, N (fun i => (t : ℂ) * y i) =
        4 + t * (4 * (y s₀).re) + t ^ 2 * ∑ s, ‖y s‖ ^ 2 := fun t => by
      have h3 : ∀ s, ‖(t : ℂ) * y s + (if s = s₀ then 2 else 0)‖ ^ 2 =
          (if s = s₀ then 4 + t * (4 * (y s).re) else 0) + t ^ 2 * ‖y s‖ ^ 2 := fun s => by
        split_ifs <;> simp only [Complex.sq_norm, Complex.normSq_apply] <;> simp <;> ring
      simp only [N, h3, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true,
        ← Finset.mul_sum]
    have hp := (hpos y hy).ne'
    obtain ⟨-, -, -, q4, q5⟩ := quartic_eq_zero
      (a := -((∑ s, ‖x s‖ ^ 2) * siteDeriv (baseCoeff s₀) d 0 0 1))
      (b := 4 * b - (∑ s, ‖x s‖ ^ 2) * b')
      (c := 4 * e + 4 * (y s₀).re * b - (∑ s, ‖x s‖ ^ 2) * e')
      (d := 4 * (y s₀).re * e + (∑ s, ‖y s‖ ^ 2) * b) (e := (∑ s, ‖y s‖ ^ 2) * e) fun t => by
        have := key x fun i => (t : ℂ) * y i
        rw [hD1, h1, h2, hN] at this
        linear_combination -this
    have he := (mul_eq_zero.1 q5).resolve_left hp
    rw [he, mul_zero, zero_add] at q4
    have hb := (mul_eq_zero.1 q4).resolve_left hp
    have g := h1 1
    simpa [he, hb] using g
  have hD1' : ∀ x y, siteDeriv (baseCoeff s₀) d x y 1 = 0 := fun x y => by
    have hz : (Pi.single s₀ 1 : ι → ℂ) ≠ 0 := by simp
    have := key (Pi.single s₀ 1) y
    rw [hD0, mul_zero, hD1] at this
    rw [hD1]
    exact (mul_eq_zero.1 this).resolve_left (hpos _ hz).ne'
  have hu0 : u 0 = 0 := core_eq_zero 0 fun x y => by
    rw [← hD0 x y]
    simp only [siteDeriv, evalCoeff_base_zero, Pi.zero_apply, add_zero]
    rfl
  have hu1 : u 1 = 0 := core_eq_zero (fun s => if s = s₀ then 2 else 0) fun x y => by
    rw [← hD1' y x, ← siteDeriv_swap]
    simp only [siteDeriv, evalCoeff_swap (baseCoeff s₀), evalCoeff_base_one]
    rfl
  funext σ
  fin_cases σ
  · exact hu0
  · exact hu1

/-! ### Finitely many inputs suffice -/

/-- A function on `ℝ` that is given by a polynomial. -/
def PolyFun (f : ℝ → ℂ) : Prop := ∃ p : Polynomial ℂ, ∀ t : ℝ, f t = p.eval (t : ℂ)

namespace PolyFun
variable {f g : ℝ → ℂ}

lemma const (c : ℂ) : PolyFun fun _ => c := ⟨.C c, fun _ => by simp⟩

lemma add (hf : PolyFun f) (hg : PolyFun g) : PolyFun fun t => f t + g t := by
  obtain ⟨p, hp⟩ := hf
  obtain ⟨q, hq⟩ := hg
  exact ⟨p + q, fun t => by simp [hp, hq]⟩

lemma mul (hf : PolyFun f) (hg : PolyFun g) : PolyFun fun t => f t * g t := by
  obtain ⟨p, hp⟩ := hf
  obtain ⟨q, hq⟩ := hg
  exact ⟨p * q, fun t => by simp [hp, hq]⟩

lemma star (hf : PolyFun f) : PolyFun fun t => starRingEnd ℂ (f t) := by
  obtain ⟨p, hp⟩ := hf
  exact ⟨p.map (starRingEnd ℂ), fun t => by
    change starRingEnd ℂ (f t) = _
    rw [hp, Polynomial.eval_map, Polynomial.eval₂_eq_eval_map, ← Polynomial.eval_map_apply,
      Complex.conj_ofReal]⟩

lemma re (hf : PolyFun f) : PolyFun fun t => ((f t).re : ℂ) := by
  simpa only [Complex.re_eq_add_conj, div_eq_mul_inv] using (hf.add hf.star).mul (const 2⁻¹)

lemma sum {α : Type*} (s : Finset α) {f : α → ℝ → ℂ} (h : ∀ a, PolyFun (f a)) :
    PolyFun fun t => ∑ a ∈ s, f a t := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using const 0
  | insert a s ha ih => simpa only [Finset.sum_insert ha] using (h a).add ih

lemma eq_zero (hf : PolyFun f) (h : {t | f t = 0}.Infinite) (t : ℝ) : f t = 0 := by
  obtain ⟨p, hp⟩ := hf
  have : p = 0 := Polynomial.eq_zero_of_infinite_isRoot p <|
    (h.image Complex.ofReal_injective.injOn).mono <| by
      rintro _ ⟨t, ht, rfl⟩
      exact (hp t).symm.trans ht
  simp [hp, this]

end PolyFun

omit [DecidableEq ι] in
lemma polyFun_siteWronskian (c d : SiteCoeff ι) (x x' y y' : ι → ℂ) :
    PolyFun fun t => (siteWronskian c (x + (t : ℂ) • x') (y + (t : ℂ) • y') d : ℂ) := by
  have h1 : ∀ (z z' : ι → ℂ) a, PolyFun fun t => affineVec (z + (t : ℂ) • z') a := fun z z' a => by
    cases a with
    | none => exact .const 1
    | some i => exact (PolyFun.const (z i)).add (PolyFun.mul ⟨.X, fun t => by simp⟩ (.const (z' i)))
  have h2 : ∀ (c : SiteCoeff ι) σ s, PolyFun fun t =>
      evalCoeff c (x + (t : ℂ) • x') (y + (t : ℂ) • y') σ s := fun c σ s =>
    .sum _ fun a => .sum _ fun b => ((PolyFun.const _).mul (h1 x x' a)).mul (h1 y y' b)
  have h3 : ∀ σ, PolyFun fun t => (siteWeight c (x + (t : ℂ) • x') (y + (t : ℂ) • y') σ : ℂ) := by
    intro σ
    simp only [siteWeight, Complex.ofReal_sum, Complex.ofReal_pow, ← Complex.conj_mul']
    exact .sum _ fun s => (h2 c σ s).star.mul (h2 c σ s)
  have h4 : ∀ σ, PolyFun fun t =>
      (siteDeriv c d (x + (t : ℂ) • x') (y + (t : ℂ) • y') σ : ℂ) := by
    intro σ
    simp only [siteDeriv, Complex.ofReal_sum]
    exact .sum _ fun s => ((h2 c σ s).star.mul (h2 d σ s)).re
  obtain ⟨p, hp⟩ := ((h3 0).mul (h4 1)).add ((PolyFun.const (-1)).mul ((h3 1).mul (h4 0)))
  exact ⟨p, fun t => by rw [← hp]; simp only [siteWronskian]; push_cast; ring⟩

omit [DecidableEq ι] in
lemma continuous_siteWronskian (c d : SiteCoeff ι) {X : Type*} [TopologicalSpace X]
    {x y : X → ι → ℂ} (hx : Continuous x) (hy : Continuous y) :
    Continuous fun p => siteWronskian c (x p) (y p) d := by
  have h1 : ∀ {x : X → ι → ℂ}, Continuous x → ∀ a, Continuous fun p => affineVec (x p) a :=
    fun h a => by
      cases a with
      | none => exact continuous_const
      | some i => exact (continuous_apply i).comp h
  have h2 : ∀ (c : SiteCoeff ι) σ s, Continuous fun p => evalCoeff c (x p) (y p) σ s :=
    fun c σ s => continuous_finsetSum _ fun a _ => continuous_finsetSum _ fun b _ =>
      (continuous_const.mul (h1 hx a)).mul (h1 hy b)
  have h3 : ∀ σ, Continuous fun p => siteWeight c (x p) (y p) σ := fun σ =>
    continuous_finsetSum _ fun s _ => (h2 c σ s).norm.pow 2
  have h4 : ∀ σ, Continuous fun p => siteDeriv c d (x p) (y p) σ := fun σ =>
    continuous_finsetSum _ fun s _ => Complex.continuous_re.comp
      ((Complex.continuous_conj.comp (h2 c σ s)).mul (h2 d σ s))
  exact ((h3 0).mul (h4 1)).sub ((h3 1).mul (h4 0))

/-- The unit vectors whose entry at `s₀` has a positive real part. -/
def halfSphere (s₀ : ι) : Set (ι → ℂ) := {x | ∑ s, ‖x s‖ ^ 2 = 1 ∧ 0 < (x s₀).re}

lemma single_mem_halfSphere (s₀ : ι) : Pi.single s₀ 1 ∈ halfSphere s₀ := by
  constructor
  · rw [Finset.sum_eq_single s₀ (fun s _ hs => by simp [hs]) (by simp)]
    simp
  · simp

omit [DecidableEq ι] in
/-- There is a sequence of unit vectors `w m` such that a function that is a polynomial on every
line and vanishes at the points `w m / √m` is zero. -/
lemma exists_seq (s₀ : ι) : ∃ w : ℕ → ι → ℂ, (∀ m, w m ∈ halfSphere s₀) ∧
    ∀ f : (ι → ℂ) → ℝ, Continuous f →
      (∀ x x', PolyFun fun t => (f (x + (t : ℂ) • x') : ℂ)) →
        (∀ m : ℕ, 0 < m → f (((√m)⁻¹ : ℂ) • w m) = 0) → ∀ x, f x = 0 := by
  classical
  have : Nonempty (halfSphere s₀) := ⟨⟨_, single_mem_halfSphere s₀⟩⟩
  let e := TopologicalSpace.denseSeq (halfSphere s₀)
  refine ⟨fun m => e m.unpair.1, fun m => (e m.unpair.1).2, fun f hc hp h => ?_⟩
  have h1 : ∀ l, ∀ t : ℝ, f ((t : ℂ) • (e l : ι → ℂ)) = 0 := by
    intro l t
    have := (hp 0 (e l)).eq_zero ?_ t
    · simpa using this
    have hinj : Function.Injective fun j : ℕ => (√(Nat.pair l (j + 1) : ℕ))⁻¹ := fun i j hij => by
      have h2 := Real.sqrt_inj (Nat.cast_nonneg _) (Nat.cast_nonneg _) |>.1 (inv_injective hij)
      have h3 := (Nat.pair_eq_pair.1 (Nat.cast_injective h2)).2
      omega
    refine (Set.infinite_range_of_injective hinj).mono ?_
    rintro _ ⟨j, rfl⟩
    have := h (Nat.pair l (j + 1)) (lt_of_lt_of_le (Nat.succ_pos j) (Nat.right_le_pair _ _))
    simpa only [Nat.unpair_pair, Set.mem_ofPred_eq, Complex.ofReal_inv, zero_add,
      Complex.ofReal_eq_zero] using this
  have h2 : ∀ x ∈ halfSphere s₀, ∀ t : ℝ, f ((t : ℂ) • x) = 0 := by
    intro x hx t
    have hcl : IsClosed {x : halfSphere s₀ | f ((t : ℂ) • (x : ι → ℂ)) = 0} :=
      isClosed_eq (hc.comp (continuous_subtype_val.const_smul (t : ℂ))) continuous_const
    have := (TopologicalSpace.denseRange_denseSeq (halfSphere s₀)).closure_range
    have h3 := hcl.closure_subset_iff.2 (Set.range_subset_iff.2 fun l => h1 l t)
    exact h3 (this ▸ Set.mem_univ (⟨x, hx⟩ : halfSphere s₀))
  have h3 : ∀ x : ι → ℂ, 0 < (x s₀).re → f x = 0 := by
    intro x hx
    have hr : 0 < ∑ s, ‖x s‖ ^ 2 := Finset.sum_pos' (fun _ _ => by positivity)
      ⟨s₀, Finset.mem_univ _, pow_pos (norm_pos_iff.2 fun h => by simp [h] at hx) 2⟩
    have hr' := Real.sqrt_pos.2 hr
    have := h2 (((√(∑ s, ‖x s‖ ^ 2))⁻¹ : ℂ) • x) ⟨?_, ?_⟩ √(∑ s, ‖x s‖ ^ 2)
    · rwa [smul_smul, mul_inv_cancel₀ (Complex.ofReal_ne_zero.2 hr'.ne'), one_smul] at this
    · simp only [Pi.smul_apply, smul_eq_mul, norm_mul, norm_inv, Complex.norm_real, mul_pow,
        ← Finset.mul_sum, inv_pow, Real.norm_eq_abs, sq_abs, Real.sq_sqrt hr.le]
      exact inv_mul_cancel₀ hr.ne'
    · rw [Pi.smul_apply, smul_eq_mul, ← Complex.ofReal_inv, Complex.re_ofReal_mul]
      positivity
  intro x
  have := (hp x (Pi.single s₀ 1)).eq_zero ((Set.Ioi_infinite (-(x s₀).re)).mono fun t ht => ?_) 0
  · simpa using this
  · have h4 := h3 (x + (t : ℂ) • Pi.single s₀ 1) (by
      simp only [Pi.add_apply, Pi.smul_apply, Pi.single_eq_same, smul_eq_mul, mul_one,
        Complex.add_re, Complex.ofReal_re]
      linarith [Set.mem_Ioi.1 ht])
    simpa only [Set.mem_ofPred_eq, Complex.ofReal_eq_zero] using h4

omit [DecidableEq ι] in
lemma siteWronskian_add (c : SiteCoeff ι) (x y : ι → ℂ) (d d' : SiteCoeff ι) :
    siteWronskian c x y (d + d') = siteWronskian c x y d + siteWronskian c x y d' := by
  have h : ∀ σ, siteDeriv c (d + d') x y σ = siteDeriv c d x y σ + siteDeriv c d' x y σ := by
    intro σ
    simp only [siteDeriv, ← Finset.sum_add_distrib, ← Complex.add_re, ← mul_add, evalCoeff,
      Pi.add_apply, add_mul]
  rw [siteWronskian, h, h, siteWronskian, siteWronskian]
  ring

omit [DecidableEq ι] in
lemma siteWronskian_smul (c : SiteCoeff ι) (x y : ι → ℂ) (r : ℝ) (d : SiteCoeff ι) :
    siteWronskian c x y (r • d) = r * siteWronskian c x y d := by
  have h : ∀ σ, siteDeriv c (r • d) x y σ = r * siteDeriv c d x y σ := by
    intro σ
    simp only [siteDeriv, Finset.mul_sum, ← Complex.re_ofReal_mul]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [mul_left_comm]
    simp only [evalCoeff, Finset.mul_sum, Pi.smul_apply, Complex.real_smul, mul_assoc]
  rw [siteWronskian, h, h, siteWronskian]
  ring

/-- `siteWronskian` as a linear function of the variation. -/
noncomputable def siteWronskianₗ (c : SiteCoeff ι) (x y : ι → ℂ) : SiteCoeff ι →ₗ[ℝ] ℝ where
  toFun := siteWronskian c x y
  map_add' := siteWronskian_add c x y
  map_smul' := siteWronskian_smul c x y

omit [DecidableEq ι] in
lemma siteWronskianₗ_apply (c d : SiteCoeff ι) (x y : ι → ℂ) :
    siteWronskianₗ c x y d = siteWronskian c x y d := rfl

omit [DecidableEq ι] in
/-- If the derivative vanishes for the inputs `w m / √m`, it vanishes for all inputs. -/
lemma siteWronskian_eq_zero {w : ℕ → ι → ℂ} (h : ∀ f : (ι → ℂ) → ℝ, Continuous f →
      (∀ x x', PolyFun fun t => (f (x + (t : ℂ) • x') : ℂ)) →
        (∀ m : ℕ, 0 < m → f (((√m)⁻¹ : ℂ) • w m) = 0) → ∀ x, f x = 0) {c d : SiteCoeff ι}
    (hall : ∀ m m' : ℕ, 0 < m → 0 < m' →
      siteWronskian c (((√m)⁻¹ : ℂ) • w m) (((√m')⁻¹ : ℂ) • w m') d = 0) (x y : ι → ℂ) :
    siteWronskian c x y d = 0 := by
  have hx : ∀ y x x', PolyFun fun t =>
      (siteWronskian c (x + (t : ℂ) • x') y d : ℂ) := fun y x x' => by
    have := polyFun_siteWronskian c d x x' y 0
    simpa only [smul_zero, add_zero] using this
  have hy : ∀ x y y', PolyFun fun t =>
      (siteWronskian c x (y + (t : ℂ) • y') d : ℂ) := fun x y y' => by
    have := polyFun_siteWronskian c d x 0 y y'
    simpa only [smul_zero, add_zero] using this
  exact h _ (continuous_siteWronskian c d continuous_const continuous_id) (hy x)
    (fun m' hm' => h (fun x => siteWronskian c x (((√m')⁻¹ : ℂ) • w m') d)
      (continuous_siteWronskian c d continuous_id continuous_const) (hx _)
      (fun m hm => hall m m' hm hm') x) y

/-- **Finitely many inputs determine the variation.** The inputs are the memories `w m / √m`. -/
theorem exists_inputs (s₀ : ι) : ∃ (w : ℕ → ι → ℂ) (k : ℕ), 0 < k ∧ (∀ m, w m ∈ halfSphere s₀) ∧
    ∀ u : Variation ι, (∀ m m' : ℕ, 0 < m → m ≤ k → 0 < m' → m' ≤ k →
      siteWronskian (baseCoeff s₀) (((√m)⁻¹ : ℂ) • w m) (((√m')⁻¹ : ℂ) • w m')
        (Variation.coeff u) = 0) → u = 0 := by
  obtain ⟨w, hw, h⟩ := exists_seq s₀
  let T : ℕ → Submodule ℝ (Variation ι) := fun k =>
    { carrier := {u | ∀ m m' : ℕ, 0 < m → m ≤ k → 0 < m' → m' ≤ k →
        siteWronskian (baseCoeff s₀) (((√m)⁻¹ : ℂ) • w m) (((√m')⁻¹ : ℂ) • w m')
          (Variation.coeff u) = 0}
      add_mem' := fun {u v} hu hv m m' h1 h2 h3 h4 => by
        rw [map_add, siteWronskian_add, hu m m' h1 h2 h3 h4, hv m m' h1 h2 h3 h4, add_zero]
      zero_mem' := fun m m' _ _ _ _ => by
        rw [map_zero, ← zero_smul ℝ (0 : SiteCoeff ι), siteWronskian_smul, zero_mul]
      smul_mem' := fun r u hu m m' h1 h2 h3 h4 => by
        rw [map_smul, siteWronskian_smul, hu m m' h1 h2 h3 h4, mul_zero] }
  have hT : ∀ k u, u ∈ T k ↔ ∀ m m' : ℕ, 0 < m → m ≤ k → 0 < m' → m' ≤ k →
      siteWronskian (baseCoeff s₀) (((√m)⁻¹ : ℂ) • w m) (((√m')⁻¹ : ℂ) • w m')
        (Variation.coeff u) = 0 := fun _ _ => Iff.rfl
  have hanti : Antitone T := fun i j hij u hu => (hT i u).2 fun m m' h1 h2 h3 h4 =>
    (hT j u).1 hu m m' h1 (h2.trans hij) h3 (h4.trans hij)
  obtain ⟨k, hk⟩ := IsArtinian.monotone_stabilizes
    (⟨fun k => OrderDual.toDual (T k), fun i j hij => hanti hij⟩ :
      ℕ →o (Submodule ℝ (Variation ι))ᵒᵈ)
  refine ⟨w, k + 1, Nat.succ_pos k, hw, fun u hu => variation_eq_zero s₀ u ?_⟩
  have hall : ∀ m m' : ℕ, 0 < m → 0 < m' → siteWronskian (baseCoeff s₀) (((√m)⁻¹ : ℂ) • w m)
      (((√m')⁻¹ : ℂ) • w m') (Variation.coeff u) = 0 := fun m m' hm hm' => by
    have h1 : u ∈ T k := hanti (Nat.le_succ k) ((hT _ u).2 hu)
    have h2 : T k = T (k + m + m') := congrArg OrderDual.ofDual (hk (k + m + m') (by omega))
    exact (hT _ u).1 (h2 ▸ h1) m m' hm (by omega) hm' (by omega)
  exact siteWronskian_eq_zero h hall

end RigorousNN.Autoregressive.TensorRNN
