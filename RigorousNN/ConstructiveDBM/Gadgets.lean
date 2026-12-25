/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Arcosh
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan
import RigorousNN.DBM.Defs
import RigorousNN.DBM.Gadgets

/-!
# Spin Decoupling Gadgets for Constructive Deep Boltzmann Machines

Following Carleo, Nomura & Imada (Nat. Commun. 2018, `arXiv:1802.09558`),
this file formalizes the exact spin-decoupling identities underlying
deterministic imaginary-time DBM propagators:

* `twoBodyDecoupling` — real Hubbard--Stratonovich decoupling of `e^{s₁ s₂ V}`
  via a single auxiliary Ising spin `s₃ ∈ {-1, +1}` with weights
  `hsWeight₁ V = (1/2) arcosh(e^{2|V|})` and `hsWeight₂ V = sgn(V) hsWeight₁ V`.
* `fourBodyDecoupling` — exact decoupling of `e^{s₁ s₂ s₃ s₄ V}` via three
  auxiliary Ising spins `s₅, s₆, s₇ ∈ {-1, +1}`.
* `nBodyIsingSpinRBM` / `nBodyIsingRBM` — exact 2-hidden-unit `SpinRBM`
  realizing `e^{V ∏_{i=1}^N s_i}` via Carleo--Nomura--Imada's `cos²` identity
  (alongside the general complex-coupling `RigorousNN.RBM.spinInteractionRBM`).
* `iPiOverSixConstraint` — the `iπ/6` single-hidden-unit constraint used in the
  1d-3h Heisenberg bond propagator.
* `exists_newDeepUnit` — a new deep spin can replace a visible spin: the step common to the
  transverse-field and the Heisenberg propagators.
-/

open scoped BigOperators

namespace RigorousNN
namespace ConstructiveDBM

open RigorousNN.RBM

/-- Flip a binary spin index `0 ↔ 1`. -/
def flipBit (x : Fin 2) : Fin 2 :=
  if x = 0 then 1 else 0

@[simp] lemma flipBit_zero : flipBit 0 = 1 := rfl
@[simp] lemma flipBit_one : flipBit 1 = 0 := rfl

@[simp] lemma flipBit_flipBit (x : Fin 2) : flipBit (flipBit x) = x := by
  fin_cases x <;> rfl

lemma flipBit_ne (x : Fin 2) : flipBit x ≠ x := by
  fin_cases x <;> decide

@[simp] lemma spinVal_flipBit (x : Fin 2) : spinVal (flipBit x) = -spinVal x := by
  fin_cases x <;> simp

/-- Summing `exp (a * s)` over an Ising spin `s ∈ {-1, +1}` gives `2 cosh a`. -/
lemma sum_spinVal_exp (a : ℂ) :
    (∑ s : Fin 2, Complex.exp (a * spinVal s)) = 2 * Complex.cosh a := by
  rw [Fin.sum_univ_two, Complex.cosh]
  simp only [spinVal_zero, spinVal_one, mul_neg_one, mul_one]
  ring

/-- Summing `exp (i * a * s)` over an Ising spin `s ∈ {-1, +1}` gives `2 cos a`. -/
lemma sum_spinVal_exp_I_mul (a : ℂ) :
    (∑ s : Fin 2, Complex.exp (Complex.I * a * spinVal s)) = 2 * Complex.cos a := by
  rw [Fin.sum_univ_two, Complex.cos]
  simp only [spinVal_zero, spinVal_one, mul_neg_one, mul_one]
  have h1 : Complex.I * a = a * Complex.I := by ring
  have h2 : -(a * Complex.I) = -a * Complex.I := by ring
  rw [h1, h2]
  ring

/-! ### Two-body Hubbard--Stratonovich decoupling -/

/-- Normalization prefactor `C(V) = (1/2) e^{-|V|} > 0` for real two-body decoupling. -/
noncomputable def hsConst (V : ℝ) : ℝ :=
  (1 / 2) * Real.exp (-|V|)

lemma hsConst_pos (V : ℝ) : 0 < hsConst V := by
  unfold hsConst
  positivity

/-- First Hubbard--Stratonovich weight `Ṽ₁(V) = (1/2) arcosh(e^{2|V|})`. -/
noncomputable def hsWeight₁ (V : ℝ) : ℝ :=
  (1 / 2) * Real.arcosh (Real.exp (2 * |V|))

/-- Second Hubbard--Stratonovich weight `Ṽ₂(V) = sgn(V) Ṽ₁(V)`. -/
noncomputable def hsWeight₂ (V : ℝ) : ℝ :=
  if 0 ≤ V then hsWeight₁ V else -hsWeight₁ V

lemma cosh_two_hsWeight₁ (V : ℝ) :
    Real.cosh (2 * hsWeight₁ V) = Real.exp (2 * |V|) := by
  have harg : 2 * hsWeight₁ V = Real.arcosh (Real.exp (2 * |V|)) := by
    unfold hsWeight₁; ring
  rw [harg]
  exact Real.cosh_arcosh (Real.one_le_exp (by positivity))

/-- Real two-body Hubbard--Stratonovich decoupling (Carleo, Nomura & Imada 2018,
Methods Eq. (W''1)): `2 C(V) cosh(s₁ Ṽ₁ + s₂ Ṽ₂) = e^{s₁ s₂ V}` for `s₁, s₂ ∈ {-1, +1}`. -/
theorem twoBodyDecoupling_real (V : ℝ) (s₁ s₂ : Fin 2) :
    2 * hsConst V *
      Real.cosh ((if s₁ = 0 then (-1 : ℝ) else 1) * hsWeight₁ V +
        (if s₂ = 0 then (-1 : ℝ) else 1) * hsWeight₂ V) =
      Real.exp ((if s₁ = 0 then (-1 : ℝ) else 1) * (if s₂ = 0 then (-1 : ℝ) else 1) * V) := by
  have hcosh := cosh_two_hsWeight₁ V
  by_cases hV : 0 ≤ V
  · have habs : |V| = V := abs_of_nonneg hV
    have hw2 : hsWeight₂ V = hsWeight₁ V := ite_eq_left hV
    rw [hw2]
    fin_cases s₁ <;> fin_cases s₂ <;> simp only [Fin.mk_zero, Fin.mk_one, Fin.reduceEq, ↓reduceIte]
    · have ha : (-1 : ℝ) * hsWeight₁ V + (-1) * hsWeight₁ V = -(2 * hsWeight₁ V) := by ring
      rw [ha, Real.cosh_neg, hcosh, habs]
      unfold hsConst
      rw [habs, show 2 * (1 / 2 * Real.exp (-V)) * Real.exp (2 * V) =
        Real.exp (-V) * Real.exp (2 * V) by ring, ← Real.exp_add]
      congr 1; ring
    · have ha : (-1 : ℝ) * hsWeight₁ V + 1 * hsWeight₁ V = 0 := by ring
      rw [ha, Real.cosh_zero]
      unfold hsConst
      rw [habs]; ring_nf
    · have ha : (1 : ℝ) * hsWeight₁ V + (-1) * hsWeight₁ V = 0 := by ring
      rw [ha, Real.cosh_zero]
      unfold hsConst
      rw [habs]; ring_nf
    · have ha : (1 : ℝ) * hsWeight₁ V + 1 * hsWeight₁ V = 2 * hsWeight₁ V := by ring
      rw [ha, hcosh, habs]
      unfold hsConst
      rw [habs, show 2 * (1 / 2 * Real.exp (-V)) * Real.exp (2 * V) =
        Real.exp (-V) * Real.exp (2 * V) by ring, ← Real.exp_add]
      congr 1; ring
  · have habs : |V| = -V := abs_of_neg (lt_of_not_ge hV)
    have hw2 : hsWeight₂ V = -hsWeight₁ V := ite_eq_right hV
    rw [hw2]
    fin_cases s₁ <;> fin_cases s₂ <;> simp only [Fin.mk_zero, Fin.mk_one, Fin.reduceEq, ↓reduceIte]
    · have ha : (-1 : ℝ) * hsWeight₁ V + (-1) * -hsWeight₁ V = 0 := by ring
      rw [ha, Real.cosh_zero]
      unfold hsConst
      rw [habs]; ring_nf
    · have ha : (-1 : ℝ) * hsWeight₁ V + 1 * -hsWeight₁ V = -(2 * hsWeight₁ V) := by ring
      rw [ha, Real.cosh_neg, hcosh, habs]
      unfold hsConst
      rw [habs, show 2 * (1 / 2 * Real.exp (- -V)) * Real.exp (2 * -V) =
        Real.exp (- -V) * Real.exp (2 * -V) by ring, ← Real.exp_add]
      congr 1; ring
    · have ha : (1 : ℝ) * hsWeight₁ V + (-1) * -hsWeight₁ V = 2 * hsWeight₁ V := by ring
      rw [ha, hcosh, habs]
      unfold hsConst
      rw [habs, show 2 * (1 / 2 * Real.exp (- -V)) * Real.exp (2 * -V) =
        Real.exp (- -V) * Real.exp (2 * -V) by ring, ← Real.exp_add]
      congr 1; ring
    · have ha : (1 : ℝ) * hsWeight₁ V + 1 * -hsWeight₁ V = 0 := by ring
      rw [ha, Real.cosh_zero]
      unfold hsConst
      rw [habs]; ring_nf

/-- Complex-valued two-body Hubbard--Stratonovich decoupling over an auxiliary
Ising spin `s₃ : Fin 2` (Carleo, Nomura & Imada 2018, Lemma 1). -/
theorem twoBodyDecoupling (V : ℝ) (s₁ s₂ : Fin 2) :
    (hsConst V : ℂ) *
      ∑ s₃ : Fin 2,
        Complex.exp (spinVal s₁ * spinVal s₃ * (hsWeight₁ V : ℂ) +
          spinVal s₂ * spinVal s₃ * (hsWeight₂ V : ℂ)) =
      Complex.exp (spinVal s₁ * spinVal s₂ * (V : ℂ)) := by
  have hsum :
      (∑ s₃ : Fin 2,
        Complex.exp (spinVal s₁ * spinVal s₃ * (hsWeight₁ V : ℂ) +
          spinVal s₂ * spinVal s₃ * (hsWeight₂ V : ℂ))) =
      2 * Complex.cosh (spinVal s₁ * (hsWeight₁ V : ℂ) + spinVal s₂ * (hsWeight₂ V : ℂ)) := by
    rw [← sum_spinVal_exp]
    refine Finset.sum_congr rfl fun s₃ _ => by congr 1; ring
  rw [hsum]
  have hreal := congrArg (fun x : ℝ => (x : ℂ)) (twoBodyDecoupling_real V s₁ s₂)
  have hs : ∀ x : Fin 2, ((if x = 0 then (-1 : ℝ) else 1 : ℝ) : ℂ) = spinVal x := by
    intro x; fin_cases x <;> simp
  push_cast [Complex.ofReal_cosh, Complex.ofReal_exp] at hreal
  rw [hs s₁, hs s₂] at hreal
  calc
    (hsConst V : ℂ) *
        (2 * Complex.cosh (spinVal s₁ * (hsWeight₁ V : ℂ) + spinVal s₂ * (hsWeight₂ V : ℂ)))
        = 2 * (hsConst V : ℂ) *
            Complex.cosh (spinVal s₁ * (hsWeight₁ V : ℂ) + spinVal s₂ * (hsWeight₂ V : ℂ)) := by
          ring
    _ = Complex.exp (spinVal s₁ * spinVal s₂ * (V : ℂ)) := hreal

/-! ### Four-body decoupling and `iπ/6` constraint -/

lemma twoBodyDecoupling_cosh (V : ℝ) (s₁ s₂ : Fin 2) :
    (hsConst V : ℂ) * (2 * Complex.cosh (spinVal s₁ * (hsWeight₁ V : ℂ) +
      spinVal s₂ * (hsWeight₂ V : ℂ))) = Complex.exp (spinVal s₁ * spinVal s₂ * (V : ℂ)) := by
  rw [← twoBodyDecoupling, ← sum_spinVal_exp]
  congr 1
  exact Finset.sum_congr rfl fun s _ => by congr 1; ring

/-- Exact four-body spin decoupling (Carleo, Nomura & Imada 2018, Eq. (DHS0)):
summing over `s₅, s₆, s₇ ∈ {-1, +1}` reproduces `e^{s₁ s₂ s₃ s₄ V}` for any `V : ℂ`. -/
theorem fourBodyDecoupling (V : ℂ) (s₁ s₂ s₃ s₄ : Fin 2) :
    (1 / 4 : ℂ) *
      ∑ s₅ : Fin 2, ∑ s₆ : Fin 2, ∑ s₇ : Fin 2,
        Complex.exp (((Real.pi / 4 : ℂ) * Complex.I) * (spinVal s₅ + spinVal s₆) *
          (spinVal s₁ + spinVal s₂ + spinVal s₃ + spinVal s₇) +
          spinVal s₄ * spinVal s₇ * V) =
      Complex.exp (spinVal s₁ * spinVal s₂ * spinVal s₃ * spinVal s₄ * V) := by
  have hswap :
      (∑ s₅ : Fin 2, ∑ s₆ : Fin 2, ∑ s₇ : Fin 2,
        Complex.exp (((Real.pi / 4 : ℂ) * Complex.I) * (spinVal s₅ + spinVal s₆) *
          (spinVal s₁ + spinVal s₂ + spinVal s₃ + spinVal s₇) +
          spinVal s₄ * spinVal s₇ * V)) =
      ∑ s₇ : Fin 2,
        (4 * Complex.cos ((Real.pi / 4 : ℂ) *
          (spinVal s₁ + spinVal s₂ + spinVal s₃ + spinVal s₇)) ^ 2) *
          Complex.exp (spinVal s₄ * spinVal s₇ * V) := by
    trans (∑ s₅ : Fin 2, ∑ s₇ : Fin 2, ∑ s₆ : Fin 2,
        Complex.exp (((Real.pi / 4 : ℂ) * Complex.I) * (spinVal s₅ + spinVal s₆) *
          (spinVal s₁ + spinVal s₂ + spinVal s₃ + spinVal s₇) +
          spinVal s₄ * spinVal s₇ * V))
    · refine Finset.sum_congr rfl fun s₅ _ => Finset.sum_comm
    · rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun s₇ _ => ?_
      set A : ℂ := (Real.pi / 4 : ℂ) * (spinVal s₁ + spinVal s₂ + spinVal s₃ + spinVal s₇)
      have hfac : ∀ s₅ s₆ : Fin 2,
          Complex.exp (((Real.pi / 4 : ℂ) * Complex.I) * (spinVal s₅ + spinVal s₆) *
            (spinVal s₁ + spinVal s₂ + spinVal s₃ + spinVal s₇) +
            spinVal s₄ * spinVal s₇ * V) =
          Complex.exp (Complex.I * A * spinVal s₅) *
            Complex.exp (Complex.I * A * spinVal s₆) *
            Complex.exp (spinVal s₄ * spinVal s₇ * V) := by
        intro s₅ s₆
        rw [← Complex.exp_add, ← Complex.exp_add]
        congr 1; dsimp [A]; ring
      simp_rw [hfac, ← Finset.sum_mul, ← Finset.mul_sum, sum_spinVal_exp_I_mul,
        ← Finset.sum_mul, sum_spinVal_exp_I_mul]
      ring
  rw [hswap, Finset.mul_sum]
  have hcancel : ∀ s₇ : Fin 2,
      (1 / 4 : ℂ) *
        ((4 * Complex.cos ((Real.pi / 4 : ℂ) *
          (spinVal s₁ + spinVal s₂ + spinVal s₃ + spinVal s₇)) ^ 2) *
          Complex.exp (spinVal s₄ * spinVal s₇ * V)) =
      Complex.cos ((Real.pi / 4 : ℂ) *
        (spinVal s₁ + spinVal s₂ + spinVal s₃ + spinVal s₇)) ^ 2 *
        Complex.exp (spinVal s₄ * spinVal s₇ * V) := fun _ => by ring
  simp_rw [hcancel]
  rw [Fin.sum_univ_two]
  have hcos_neg_pi : Complex.cos (-(Real.pi : ℂ)) = -1 := by
    rw [Complex.cos_neg, Complex.cos_pi]
  have hcos_neg_half : Complex.cos (-(Real.pi / 2 : ℂ)) = 0 := by
    rw [Complex.cos_neg, Complex.cos_pi_div_two]
  fin_cases s₁ <;> fin_cases s₂ <;> fin_cases s₃ <;>
    simp only [Fin.mk_zero, Fin.mk_one, spinVal_zero, spinVal_one]
  · -- (-1, -1, -1): product = -1
    have h0 : (Real.pi / 4 : ℂ) * (-1 + -1 + -1 + -1) = -(Real.pi : ℂ) := by ring
    have h1 : (Real.pi / 4 : ℂ) * (-1 + -1 + -1 + 1) = -(Real.pi / 2 : ℂ) := by ring
    rw [h0, h1, hcos_neg_pi, hcos_neg_half]; ring_nf
  · -- (-1, -1, +1): product = +1
    have h0 : (Real.pi / 4 : ℂ) * (-1 + -1 + 1 + -1) = -(Real.pi / 2 : ℂ) := by ring
    have h1 : (Real.pi / 4 : ℂ) * (-1 + -1 + 1 + 1) = 0 := by ring
    rw [h0, h1, hcos_neg_half, Complex.cos_zero]; ring_nf
  · -- (-1, +1, -1): product = +1
    have h0 : (Real.pi / 4 : ℂ) * (-1 + 1 + -1 + -1) = -(Real.pi / 2 : ℂ) := by ring
    have h1 : (Real.pi / 4 : ℂ) * (-1 + 1 + -1 + 1) = 0 := by ring
    rw [h0, h1, hcos_neg_half, Complex.cos_zero]; ring_nf
  · -- (-1, +1, +1): product = -1
    have h0 : (Real.pi / 4 : ℂ) * (-1 + 1 + 1 + -1) = 0 := by ring
    have h1 : (Real.pi / 4 : ℂ) * (-1 + 1 + 1 + 1) = (Real.pi / 2 : ℂ) := by ring
    rw [h0, h1, Complex.cos_zero, Complex.cos_pi_div_two]; ring_nf
  · -- (+1, -1, -1): product = +1
    have h0 : (Real.pi / 4 : ℂ) * (1 + -1 + -1 + -1) = -(Real.pi / 2 : ℂ) := by ring
    have h1 : (Real.pi / 4 : ℂ) * (1 + -1 + -1 + 1) = 0 := by ring
    rw [h0, h1, hcos_neg_half, Complex.cos_zero]; ring_nf
  · -- (+1, -1, +1): product = -1
    have h0 : (Real.pi / 4 : ℂ) * (1 + -1 + 1 + -1) = 0 := by ring
    have h1 : (Real.pi / 4 : ℂ) * (1 + -1 + 1 + 1) = (Real.pi / 2 : ℂ) := by ring
    rw [h0, h1, Complex.cos_zero, Complex.cos_pi_div_two]; ring_nf
  · -- (+1, +1, -1): product = -1
    have h0 : (Real.pi / 4 : ℂ) * (1 + 1 + -1 + -1) = 0 := by ring
    have h1 : (Real.pi / 4 : ℂ) * (1 + 1 + -1 + 1) = (Real.pi / 2 : ℂ) := by ring
    rw [h0, h1, Complex.cos_zero, Complex.cos_pi_div_two]; ring_nf
  · -- (+1, +1, +1): product = +1
    have h0 : (Real.pi / 4 : ℂ) * (1 + 1 + 1 + -1) = (Real.pi / 2 : ℂ) := by ring
    have h1 : (Real.pi / 4 : ℂ) * (1 + 1 + 1 + 1) = (Real.pi : ℂ) := by ring
    rw [h0, h1, Complex.cos_pi_div_two, Complex.cos_pi]; ring_nf

/-- The `iπ/6` constraint hidden unit (Carleo, Nomura & Imada 2018, 1d-3h
Heisenberg construction): summing over `h ∈ {-1, +1}` vanishes precisely when
`s₁ = s₂` and `d ≠ s₁`, and equals `√3` on the remaining six spin triples. -/
theorem iPiOverSixConstraint (s₁ s₂ d : Fin 2) :
    (∑ h : Fin 2,
      Complex.exp (((Real.pi / 6 : ℂ) * Complex.I) *
        (spinVal s₁ + spinVal s₂ - spinVal d) * spinVal h)) =
      if s₁ = s₂ ∧ d ≠ s₁ then 0 else (Real.sqrt 3 : ℂ) := by
  have hsum :
      (∑ h : Fin 2,
        Complex.exp (((Real.pi / 6 : ℂ) * Complex.I) *
          (spinVal s₁ + spinVal s₂ - spinVal d) * spinVal h)) =
      2 * Complex.cos ((Real.pi / 6 : ℂ) * (spinVal s₁ + spinVal s₂ - spinVal d)) := by
    rw [← sum_spinVal_exp_I_mul]
    refine Finset.sum_congr rfl fun h _ => by congr 1; ring
  rw [hsum]
  have hcos6 : Complex.cos (Real.pi / 6 : ℂ) = (Real.sqrt 3 : ℂ) / 2 := by
    have hr := Real.cos_pi_div_six
    have hc := congrArg (fun x : ℝ => (x : ℂ)) hr
    push_cast [Complex.ofReal_cos] at hc
    exact hc
  have hcos_n6 : Complex.cos (-(Real.pi / 6 : ℂ)) = (Real.sqrt 3 : ℂ) / 2 := by
    rw [Complex.cos_neg, hcos6]
  have hcos_n2 : Complex.cos (-(Real.pi / 2 : ℂ)) = 0 := by
    rw [Complex.cos_neg, Complex.cos_pi_div_two]
  fin_cases s₁ <;> fin_cases s₂ <;> fin_cases d <;>
    simp only [Fin.mk_zero, Fin.mk_one, spinVal_zero, spinVal_one]
  · rw [show (Real.pi / 6 : ℂ) * (-1 + -1 - -1) = -(Real.pi / 6 : ℂ) by ring, hcos_n6]; simp; ring
  · rw [show (Real.pi / 6 : ℂ) * (-1 + -1 - 1) = -(Real.pi / 2 : ℂ) by ring, hcos_n2]; simp
  · rw [show (Real.pi / 6 : ℂ) * (-1 + 1 - -1) = (Real.pi / 6 : ℂ) by ring, hcos6]; simp; ring
  · rw [show (Real.pi / 6 : ℂ) * (-1 + 1 - 1) = -(Real.pi / 6 : ℂ) by ring, hcos_n6]; simp; ring
  · rw [show (Real.pi / 6 : ℂ) * (1 + -1 - -1) = (Real.pi / 6 : ℂ) by ring, hcos6]; simp; ring
  · rw [show (Real.pi / 6 : ℂ) * (1 + -1 - 1) = -(Real.pi / 6 : ℂ) by ring, hcos_n6]; simp; ring
  · rw [show (Real.pi / 6 : ℂ) * (1 + 1 - -1) = (Real.pi / 2 : ℂ) by ring,
      Complex.cos_pi_div_two]; simp
  · rw [show (Real.pi / 6 : ℂ) * (1 + 1 - 1) = (Real.pi / 6 : ℂ) by ring, hcos6]; simp; ring

/-! ### Marginalization of the hidden layer -/

/-- The amplitude of a spin DBM at arbitrary complex values `x` of the visible spins, with the
hidden spins summed out. -/
noncomputable def amplitude {n M M' : ℕ} (dbm : RigorousNN.DBM.SpinDeepBM n M M')
    (x : Fin n → ℂ) : ℂ :=
  Complex.exp dbm.scale * ∑ d : Fin M' → Fin 2,
    Complex.exp ((∑ i, dbm.visBias i * x i) + ∑ k, dbm.deepBias k * spinVal (d k)) *
      ∏ j, (2 * Complex.cosh (dbm.hidBias j + (∑ i, dbm.visHid j i * x i) +
        ∑ k, dbm.hidDeep k j * spinVal (d k)))

lemma eval_eq_amplitude {n M M' : ℕ} (dbm : RigorousNN.DBM.SpinDeepBM n M M')
    (v : Fin n → Fin 2) : dbm.eval v = amplitude dbm fun i => spinVal (v i) := by
  unfold RigorousNN.DBM.SpinDeepBM.eval amplitude
  rw [Finset.sum_comm]
  congr 1
  refine Finset.sum_congr rfl fun d _ => ?_
  simp_rw [← sum_spinVal_exp, Finset.prod_univ_sum, Fintype.piFinset_univ, Finset.mul_sum,
    ← Complex.exp_sum, ← Complex.exp_add, RigorousNN.DBM.SpinDeepBM.P1,
    RigorousNN.DBM.SpinDeepBM.P2, ← Complex.exp_add]
  refine Finset.sum_congr rfl fun h _ => ?_
  rw [Finset.sum_comm (f := fun k j => dbm.hidDeep k j * spinVal (d k) * spinVal (h j))]
  congr 1
  simp only [add_mul, Finset.sum_mul, Finset.sum_add_distrib, mul_right_comm _ (spinVal (h _))]
  ring

/-- **A new deep unit.** Replace the visible spins `s` by `s + (d - s_l) u`, where `d` is a new deep
spin, multiply by the weights of `m` new hidden units that are coupled to `s` and `d`, and sum over
`d`. The result is a spin DBM: the shift is linear, so it only moves couplings from the site `l` to
the new unit. -/
lemma exists_newDeepUnit {n M M' m : ℕ} (dbm : RigorousNN.DBM.SpinDeepBM n M M') (l : Fin n)
    (u : Fin n → ℂ) (w : Fin m → Fin n → ℂ) (w' : Fin m → ℂ) {c : ℂ} (hc : c ≠ 0) :
    ∃ dbm' : RigorousNN.DBM.SpinDeepBM n (M + m) (M' + 1), ∀ v : Fin n → Fin 2,
      dbm'.eval v = ∑ d : Fin 2,
        c * (∏ r, (2 * Complex.cosh ((∑ i, w r i * spinVal (v i)) + w' r * spinVal d))) *
          amplitude dbm fun i => spinVal (v i) + (spinVal d - spinVal (v l)) * u i := by
  refine ⟨{
    scale := dbm.scale + Complex.log c
    visBias := fun i => dbm.visBias i - if i = l then ∑ a, dbm.visBias a * u a else 0
    hidBias := Fin.append dbm.hidBias 0
    deepBias := Fin.snoc dbm.deepBias (∑ a, dbm.visBias a * u a)
    visHid := Fin.append
      (fun j i => dbm.visHid j i - if i = l then ∑ a, dbm.visHid j a * u a else 0) w
    hidDeep := Fin.snoc (fun k => Fin.append (dbm.hidDeep k) 0)
      (Fin.append (fun j => ∑ a, dbm.visHid j a * u a) w') }, fun v => ?_⟩
  have hshift : ∀ (f : Fin n → ℂ) (t : ℂ),
      ∑ i, f i * (spinVal (v i) + (t - spinVal (v l)) * u i) =
        (∑ i, (f i - if i = l then ∑ a, f a * u a else 0) * spinVal (v i)) +
          (∑ a, f a * u a) * t := fun f t => by
    simp only [sub_mul, ite_mul, zero_mul, Finset.sum_sub_distrib, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true, mul_add, Finset.sum_add_distrib]
    rw [Finset.sum_mul, Finset.sum_mul, ← sub_eq_zero]
    simp only [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_eq_zero fun i _ => by ring
  rw [eval_eq_amplitude, amplitude, Complex.exp_add, Complex.exp_log hc,
    ← (Fin.snocEquiv fun _ : Fin (M' + 1) => Fin 2).sum_comp, Fintype.sum_prod_type,
    Finset.mul_sum]
  refine Finset.sum_congr rfl fun d _ => ?_
  rw [amplitude, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun d' _ => ?_
  simp only [hshift, Fin.snocEquiv_apply, Fin.prod_univ_add, Fin.sum_univ_castSucc,
    Fin.snoc_castSucc, Fin.snoc_last, Fin.append_left, Fin.append_right, Pi.zero_apply, zero_mul,
    Finset.sum_const_zero, zero_add]
  ring_nf

/-! ### `N`-body classical Ising interaction as a 2-hidden-unit spin RBM -/

private lemma prod_spinValReal_eq_pm_one {N : ℕ} (S : Finset (Fin N)) (v : Fin N → Fin 2) :
    (∏ i ∈ S, (if v i = 0 then (-1 : ℝ) else 1)) = 1 ∨
      (∏ i ∈ S, (if v i = 0 then (-1 : ℝ) else 1)) = -1 := by
  classical
  induction S using Finset.induction_on with
  | empty => exact Or.inl (by simp)
  | @insert b T hb ihT =>
    rw [Finset.prod_insert hb]
    rcases ihT with h1 | h1 <;> by_cases hvb : v b = 0 <;> simp [h1, hvb]

private lemma cos_sq_arctan_spinSum {N : ℕ} (α : ℝ) (S : Finset (Fin N)) (v : Fin N → Fin 2) :
    Real.cos (α + (Real.pi / 4) *
      ((∑ i ∈ S, (if v i = 0 then (-1 : ℝ) else 1)) - (S.card : ℝ))) ^ 2 =
      if (∏ i ∈ S, (if v i = 0 then (-1 : ℝ) else 1)) = 1 then
        Real.cos α ^ 2
      else Real.sin α ^ 2 := by
  classical
  induction S using Finset.induction_on with
  | empty => simp
  | @insert a S ha ih =>
    rw [Finset.sum_insert ha, Finset.card_insert_of_notMem ha, Finset.prod_insert ha,
      Nat.cast_add, Nat.cast_one]
    have hpm := prod_spinValReal_eq_pm_one S v
    by_cases hva : v a = 0
    · simp only [hva, ↓reduceIte, neg_one_mul]
      have harg : α + Real.pi / 4 *
          (-1 + (∑ i ∈ S, if v i = 0 then (-1 : ℝ) else 1) - ((S.card : ℝ) + 1)) =
          (α + Real.pi / 4 *
            ((∑ i ∈ S, if v i = 0 then (-1 : ℝ) else 1) - (S.card : ℝ))) - Real.pi / 2 := by
        ring
      rw [harg, Real.cos_sub_pi_div_two]
      have hpyth := Real.sin_sq_add_cos_sq
        (α + Real.pi / 4 * ((∑ i ∈ S, if v i = 0 then (-1 : ℝ) else 1) - (S.card : ℝ)))
      have hpythα := Real.sin_sq_add_cos_sq α
      rcases hpm with h1 | h1
      · rw [h1] at ih ⊢
        simp only [↓reduceIte, show (-1 : ℝ) ≠ 1 by norm_num] at ih ⊢
        linarith
      · rw [h1] at ih ⊢
        simp only [show (-1 : ℝ) ≠ 1 by norm_num, neg_neg, ↓reduceIte] at ih ⊢
        linarith
    · simp only [hva, ↓reduceIte, one_mul]
      have harg : α + Real.pi / 4 *
          (1 + (∑ i ∈ S, if v i = 0 then (-1 : ℝ) else 1) - ((S.card : ℝ) + 1)) =
          α + Real.pi / 4 *
            ((∑ i ∈ S, if v i = 0 then (-1 : ℝ) else 1) - (S.card : ℝ)) := by ring
      rw [harg, ih]

/-- Explicit Carleo--Nomura--Imada 2-hidden-unit spin RBM for the `N`-body
classical Ising interaction `e^{V ∏_{i=1}^N s_i}` (`V : ℝ`). Both hidden units
share the purely imaginary bias `i (arctan(e^{-V}) - (π/4) N)` and purely
imaginary couplings `i π/4`. -/
noncomputable def nBodyIsingSpinRBM (N : ℕ) (V : ℝ) : SpinRBM N 2 where
  scale := Complex.log ((Real.cosh V : ℂ) / 2)
  visBias := 0
  hidBias := fun _ =>
    Complex.I * ((Real.arctan (Real.exp (-V)) : ℂ) - (Real.pi / 4 : ℂ) * (N : ℂ))
  weights := fun _ _ => Complex.I * (Real.pi / 4 : ℂ)

/-- Exact evaluation of `nBodyIsingSpinRBM` (Carleo, Nomura & Imada 2018,
Methods `N`-body gadget): `(nBodyIsingSpinRBM N V).eval v = e^{V ∏_i s_i}`. -/
theorem nBodyIsingSpinRBM_eval (N : ℕ) (V : ℝ) (v : Fin N → Fin 2) :
    (nBodyIsingSpinRBM N V).eval v = Complex.exp ((V : ℂ) * ∏ i : Fin N, spinVal (v i)) := by
  have hcosh_pos : 0 < Real.cosh V := Real.cosh_pos V
  have hscale_ne : (Real.cosh V : ℂ) / 2 ≠ 0 :=
    div_ne_zero (Complex.ofReal_ne_zero.mpr (ne_of_gt hcosh_pos)) (by norm_num)
  set θ : ℝ := Real.arctan (Real.exp (-V)) +
    (Real.pi / 4) * ((∑ i : Fin N, if v i = 0 then (-1 : ℝ) else 1) - (N : ℝ))
  have htheta : ∀ j : Fin 2, (nBodyIsingSpinRBM N V).theta v j = Complex.I * (θ : ℂ) := by
    intro j
    simp only [SpinRBM.theta, nBodyIsingSpinRBM, θ]
    have hs : ∀ i : Fin N, spinVal (v i) = ((if v i = 0 then (-1 : ℝ) else 1 : ℝ) : ℂ) := by
      intro i; generalize h : v i = x; fin_cases x <;> simp
    simp_rw [hs]
    push_cast
    rw [← Finset.mul_sum]
    ring
  rw [SpinRBM.eval_eq_prod, Fin.prod_univ_two, htheta 0, htheta 1]
  simp only [nBodyIsingSpinRBM, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero,
    Complex.exp_log hscale_ne]
  have hcoshI : Complex.cosh (Complex.I * (θ : ℂ)) = (Real.cos θ : ℂ) := by
    rw [mul_comm, Complex.cosh_mul_I, Complex.ofReal_cos]
  rw [hcoshI]
  have hreal_id : 2 * Real.cosh V * Real.cos θ ^ 2 =
      Real.exp (V * ∏ i : Fin N, if v i = 0 then (-1 : ℝ) else 1) := by
    have hcos_sq := cos_sq_arctan_spinSum (Real.arctan (Real.exp (-V))) Finset.univ v
    simp only [Finset.card_univ, Fintype.card_fin] at hcos_sq
    rw [show θ = Real.arctan (Real.exp (-V)) +
        Real.pi / 4 * ((∑ i : Fin N, if v i = 0 then (-1 : ℝ) else 1) - (N : ℝ)) from rfl,
      hcos_sq]
    set y : ℝ := Real.exp (-V)
    have hden_pos : 0 < 1 + y ^ 2 := by positivity
    have hcos_at : Real.cos (Real.arctan y) ^ 2 = 1 / (1 + y ^ 2) := by
      rw [Real.cos_arctan, div_pow, one_pow, Real.sq_sqrt (le_of_lt hden_pos)]
    have hsin_at : Real.sin (Real.arctan y) ^ 2 = y ^ 2 / (1 + y ^ 2) := by
      rw [Real.sin_arctan, div_pow, Real.sq_sqrt (le_of_lt hden_pos)]
    have hpm := prod_spinValReal_eq_pm_one Finset.univ v
    have hy2 : y ^ 2 = Real.exp (-(2 * V)) := by
      dsimp [y]; rw [sq, ← Real.exp_add]; congr 1; ring
    have hexp_mul : Real.exp V * (1 + y ^ 2) = 2 * Real.cosh V := by
      rw [hy2, Real.cosh_eq, mul_add, mul_one, ← Real.exp_add]
      have : V + -(2 * V) = -V := by ring
      rw [this]; ring
    rcases hpm with h1 | h1
    · rw [h1, ite_eq_left rfl, hcos_at, mul_one]
      have : 2 * Real.cosh V * (1 / (1 + y ^ 2)) = (2 * Real.cosh V) / (1 + y ^ 2) := by ring
      rw [this, ← hexp_mul, mul_div_cancel_right₀ _ (ne_of_gt hden_pos)]
    · rw [h1, ite_eq_right (by norm_num), hsin_at, mul_neg_one]
      have hnum : 2 * Real.cosh V * (y ^ 2 / (1 + y ^ 2)) =
          ((2 * Real.cosh V) / (1 + y ^ 2)) * y ^ 2 := by ring
      rw [hnum, ← hexp_mul, mul_div_cancel_right₀ _ (ne_of_gt hden_pos), hy2, ← Real.exp_add]
      congr 1; ring
  have hcast := congrArg (fun x : ℝ => (x : ℂ)) hreal_id
  simp only [Complex.ofReal_mul, Complex.ofReal_ofNat, Complex.ofReal_pow,
    Complex.ofReal_exp] at hcast
  have hprod_cast : ((∏ i : Fin N, if v i = 0 then (-1 : ℝ) else 1 : ℝ) : ℂ) =
      ∏ i : Fin N, spinVal (v i) := by
    rw [Complex.ofReal_prod]
    refine Finset.prod_congr rfl fun i _ => ?_
    generalize h : v i = x; fin_cases x <;> simp
  rw [hprod_cast] at hcast
  calc
    (Real.cosh V : ℂ) / 2 * (2 * (Real.cos θ : ℂ) * (2 * (Real.cos θ : ℂ)))
        = 2 * (Real.cosh V : ℂ) * (Real.cos θ : ℂ) ^ 2 := by ring
    _ = Complex.exp ((V : ℂ) * ∏ i : Fin N, spinVal (v i)) := hcast

/-- Every `N`-body classical Ising interaction `e^{V ∏_{i=1}^N s_i}` (`V : ℝ`)
is realized identically by a 2-hidden-unit spin RBM. -/
theorem nBodyIsingRBM (N : ℕ) (V : ℝ) :
    ∃ rbm : SpinRBM N 2,
      ∀ v : Fin N → Fin 2, rbm.eval v = Complex.exp ((V : ℂ) * ∏ i : Fin N, spinVal (v i)) :=
  ⟨nBodyIsingSpinRBM N V, nBodyIsingSpinRBM_eval N V⟩

/-- The uniform product state `|+⟩^{⊗ n}` (unnormalized amplitude `1`) as a
`0`-hidden, `0`-deep spin DBM. -/
def plusStateSpinDBM (n : ℕ) : RigorousNN.DBM.SpinDeepBM n 0 0 where
  scale := 0
  visBias := 0
  hidBias := Fin.elim0
  deepBias := Fin.elim0
  visHid := Fin.elim0
  hidDeep := Fin.elim0

lemma plusStateSpinDBM_eval (n : ℕ) (v : Fin n → Fin 2) :
    (plusStateSpinDBM n).eval v = 1 := by
  simp [RigorousNN.DBM.SpinDeepBM.eval, RigorousNN.DBM.SpinDeepBM.P1,
    RigorousNN.DBM.SpinDeepBM.P2, plusStateSpinDBM]

/-- Multiplying any `SpinDeepBM n M M'` by a `SpinRBM n M₂` adds `M₂` hidden
units (uncoupled to the deep layer) and `0` deep units, realizing the pointwise
product of their wavefunctions. -/
def mulSpinRBM {n M M' M₂ : ℕ} (dbm : RigorousNN.DBM.SpinDeepBM n M M')
    (rbm : SpinRBM n M₂) : RigorousNN.DBM.SpinDeepBM n (M + M₂) M' where
  scale := dbm.scale + rbm.scale
  visBias := fun i => dbm.visBias i + rbm.visBias i
  hidBias := Fin.append dbm.hidBias rbm.hidBias
  deepBias := dbm.deepBias
  visHid := Fin.append dbm.visHid rbm.weights
  hidDeep := fun k => Fin.append (dbm.hidDeep k) (fun _ => 0)

theorem mulSpinRBM_eval {n M M' M₂ : ℕ} (dbm : RigorousNN.DBM.SpinDeepBM n M M')
    (rbm : SpinRBM n M₂) (v : Fin n → Fin 2) :
    (mulSpinRBM dbm rbm).eval v = dbm.eval v * rbm.eval v := by
  simp only [eval_eq_amplitude, amplitude, SpinRBM.eval_eq_prod, SpinRBM.theta, mulSpinRBM,
    Fin.prod_univ_add, Fin.append_left, Fin.append_right, zero_mul, Finset.sum_const_zero, add_zero,
    add_mul, Finset.sum_add_distrib, Complex.exp_add, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun d _ => by ring

/-- One hidden unit multiplies a spin DBM by `c e ^ (V s_l s_m)`. -/
lemma exists_mul_twoBody {n M M' : ℕ} (dbm : RigorousNN.DBM.SpinDeepBM n M M') (l m : Fin n)
    (V : ℝ) {c : ℂ} (hc : c ≠ 0) :
    ∃ dbm' : RigorousNN.DBM.SpinDeepBM n (M + 1) M', ∀ v : Fin n → Fin 2,
      dbm'.eval v = c * Complex.exp (spinVal (v l) * spinVal (v m) * V) * dbm.eval v := by
  refine ⟨mulSpinRBM dbm {
    scale := Complex.log c + Complex.log (hsConst V)
    visBias := 0
    hidBias := 0
    weights := fun _ i => (if i = l then (hsWeight₁ V : ℂ) else 0) +
      if i = m then (hsWeight₂ V : ℂ) else 0 }, fun v => ?_⟩
  have hV : (hsConst V : ℂ) ≠ 0 := Complex.ofReal_ne_zero.2 (hsConst_pos V).ne'
  rw [mulSpinRBM_eval, SpinRBM.eval_eq_prod, ← twoBodyDecoupling_cosh, mul_comm]
  simp only [SpinRBM.theta, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero, zero_add,
    add_mul, ite_mul, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true,
    Complex.exp_add, Complex.exp_log hc, Complex.exp_log hV, Finset.univ_unique,
    Finset.prod_singleton]
  ring_nf

/-- Two positive numbers have the form `c e ^ W` and `c e ^ (-W)`. -/
lemma exists_mul_exp_eq {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    ∃ (c : ℂ) (W : ℝ), c ≠ 0 ∧ c * Complex.exp W = a ∧ c * Complex.exp (-W) = b := by
  refine ⟨Complex.exp ((Real.log a + Real.log b) / 2 : ℝ), (Real.log a - Real.log b) / 2,
    Complex.exp_ne_zero _, ?_, ?_⟩
  · rw [← Complex.exp_add, ← Complex.ofReal_add, ← Complex.ofReal_exp]
    congr 1
    rw [show (Real.log a + Real.log b) / 2 + (Real.log a - Real.log b) / 2 = Real.log a by ring,
      Real.exp_log ha]
  · rw [← Complex.exp_add, ← Complex.ofReal_neg, ← Complex.ofReal_add, ← Complex.ofReal_exp]
    congr 1
    rw [show (Real.log a + Real.log b) / 2 + -((Real.log a - Real.log b) / 2) = Real.log b by ring,
      Real.exp_log hb]

/-- **Exact `N`-body diagonal Ising propagator DBM update** (Carleo, Nomura &
Imada 2018, Methods): multiplying any `SpinDeepBM n M M'` by an arbitrary real
`S`-body diagonal Ising propagator `e^{V ∏_{i ∈ S} s_i}` (such as a 4-body
toric-code plaquette propagator `e^{-δτ V σ_1^z σ_2^z σ_3^z σ_4^z}`) adds only
`2` hidden units and `0` deep units. -/
theorem nBodyDiagPropagator_dbm {n M M' : ℕ} (dbm : RigorousNN.DBM.SpinDeepBM n M M')
    (S : Finset (Fin n)) (V : ℝ) :
    ∃ dbm' : RigorousNN.DBM.SpinDeepBM n (M + 2) M',
      ∀ v : Fin n → Fin 2,
        dbm'.eval v = Complex.exp ((V : ℂ) * ∏ i ∈ S, spinVal (v i)) * dbm.eval v := by
  let rbmS : SpinRBM n 2 :=
    { scale := Complex.log ((Real.cosh V : ℂ) / 2)
      visBias := 0
      hidBias := fun _ =>
        Complex.I * ((Real.arctan (Real.exp (-V)) : ℂ) - (Real.pi / 4 : ℂ) * (S.card : ℂ))
      weights := fun _ i => if i ∈ S then Complex.I * (Real.pi / 4 : ℂ) else 0 }
  have hrbmS : ∀ v : Fin n → Fin 2,
      rbmS.eval v = Complex.exp ((V : ℂ) * ∏ i ∈ S, spinVal (v i)) := by
    intro v
    let eS : Fin S.card ≃ S := (Fintype.equivFinOfCardEq (Fintype.card_coe S)).symm
    have h1 := nBodyIsingSpinRBM_eval S.card V (fun r => v (eS r).1)
    have hprod : (∏ r : Fin S.card, spinVal (v (eS r).1)) = ∏ i ∈ S, spinVal (v i) := by
      rw [← Finset.prod_coe_sort S]
      exact Fintype.prod_equiv eS _ _ (fun _ => rfl)
    rw [hprod] at h1
    rw [← h1, SpinRBM.eval_eq_prod, SpinRBM.eval_eq_prod]
    simp only [rbmS, nBodyIsingSpinRBM, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero]
    congr 1
    refine Finset.prod_congr rfl fun j _ => ?_
    congr 2
    simp only [SpinRBM.theta]
    congr 1
    have hsum :
        (∑ i : Fin n, (if i ∈ S then Complex.I * (Real.pi / 4 : ℂ) else 0) * spinVal (v i)) =
        ∑ r : Fin S.card, (Complex.I * (Real.pi / 4 : ℂ)) * spinVal (v (eS r).1) := by
      simp only [ite_mul, zero_mul, Finset.sum_ite_mem, Finset.univ_inter]
      rw [← Finset.sum_coe_sort S]
      exact (Fintype.sum_equiv eS _ _ (fun _ => rfl)).symm
    exact hsum
  refine ⟨mulSpinRBM dbm rbmS, fun v => ?_⟩
  rw [mulSpinRBM_eval, hrbmS v, mul_comm]

end ConstructiveDBM
end RigorousNN
