/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedScalarInterpreter
import Mathlib.Data.Fin.Tuple.Sort
import Mathlib.Algebra.BigOperators.Field

/-!
# Sharp alphabet-size scaling for robust scalar neighborhood representations

Normalize each stored digit to [0,1]. The tied scalar block tolerates raw
attention-average perturbations of order `m⁻³` for an alphabet of size `m`.
Conversely, any fixed scalar encoder in [0,1] shared across all Boolean rules
on the ordered triples must have uniform collision-free radius strictly less
than `1/(2(m³−1))`, even when every rule gets an arbitrary readout.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape.Scalar

variable {A : Type*} {w m : ℕ}

/-- Rescale the scalar values to the unit interval. -/
noncomputable def normalize (m : ℕ) (X : Fin w → ℝ) : Fin w → ℝ := fun i => X i / m

theorem normalized_encode_range (e : A ↪ Fin m) (blank : A) (s : Fin w → A)
    (i : Fin (w + 2)) : normalize m (scalarEncode e blank s) i ∈ Set.Icc 0 1 := by
  have hl := (e (sample blank s ((i.val : ℤ) - 1))).isLt
  have hm : (0 : ℝ) < m := by exact_mod_cast (show 0 < m by omega)
  change 0 ≤ (_ : ℝ) / m ∧ (_ : ℝ) / m ≤ 1
  constructor
  · unfold scalarEncode
    positivity
  · rw [div_le_one hm]
    unfold scalarEncode paddedCode
    exact_mod_cast hl.le

private theorem read_normalize {B : ℕ} (hB : 0 < B) (i : Fin w) (X : Fin w → ℝ) :
    read B i (normalize m X) = read B i X / m := by
  rw [read_eq hB, read_eq hB]
  simp only [normalize, ← mul_div_assoc]
  rw [← Finset.sum_div]
  ring

/-- Actual normalized-value block, with the perturbation in the raw scalar
read before its alphabet-dependent rescaling. -/
noncomputable def normalizedBlock [Fintype A] (e : A ↪ Fin m) (rule : A → A → A → A)
    (noise X : Fin (w + 2) → ℝ) : Fin (w + 2) → ℝ :=
  fun i => table e rule ((scale (radix m) : ℝ) * m * (read (radix m) i X + noise i) +
    guardOffset w m i) / m

private theorem normalized_conjugacy [Fintype A] (e : A ↪ Fin m) (rule : A → A → A → A)
    (hm : 0 < m) (noise X : Fin (w + 2) → ℝ) :
    normalizedBlock e rule noise (normalize m X) =
      normalize m (scalarBlock e rule (fun i => (scale (radix m) : ℝ) * m * noise i) X) := by
  funext i
  have hh : (scale (radix m) : ℝ) * m * (read (radix m) i X / m + noise i) =
      (scale (radix m) : ℝ) * read (radix m) i X + (scale (radix m) : ℝ) * m * noise i := by
    field_simp [show (m : ℝ) ≠ 0 by exact_mod_cast hm.ne']
  unfold normalizedBlock
  rw [read_normalize (by unfold radix; omega), hh]
  rfl

private theorem scale_bound (hm : 0 < m) : scale (radix m) * m ≤ 32768 * m ^ 3 := by
  have hrad : radix m ≤ 128*m := by unfold radix; omega
  have hsq := Nat.pow_le_pow_left hrad 2
  have hb : 2 ≤ radix m := by unfold radix; omega
  have hscale : scale (radix m) ≤ 2*(radix m)^2 := by
    unfold scale
    nlinarith [Nat.mul_le_mul_left (radix m) hb]
  nlinarith [Nat.mul_le_mul_right m hscale, Nat.mul_le_mul_right m hsq]

private theorem scaled_noise (hm : 0 < m) {u : ℝ} (hu : |u| ≤ 1 / (262144 * m ^ 3 : ℝ)) :
    |(scale (radix m) : ℝ) * m * u| ≤ 1/8 := by
  have hmp : (0:ℝ) < m := by exact_mod_cast hm
  have hbound : (scale (radix m) : ℝ) * m ≤ 32768 * (m : ℝ)^3 := by
    exact_mod_cast scale_bound hm
  rw [abs_mul, abs_of_nonneg (by positivity)]
  calc
    _ ≤ 32768 * (m : ℝ)^3 * (1 / (262144 * (m : ℝ)^3)) :=
      mul_le_mul hbound hu (abs_nonneg _) (by positivity)
    _ = _ := by field_simp; ring

/-- An alphabet-independent constant times `m⁻³` additive error on the raw
unit-range scalar read leaves every output symbol exact. -/
theorem normalizedBlock_encode [Fintype A] (e : A ↪ Fin m) (rule : A → A → A → A)
    (blank : A) (hblank : (e blank).val = 0) (s : Fin w → A) (noise : Fin (w + 2) → ℝ)
    (hn : ∀ i, |noise i| ≤ 1 / (262144 * (m : ℝ) ^ 3)) :
    normalizedBlock e rule noise (normalize m (scalarEncode e blank s)) =
      normalize m (scalarEncode e blank (localStep rule blank s)) := by
  have hm : 0 < m := (Nat.zero_le (e blank).val).trans_lt (e blank).isLt
  rw [normalized_conjugacy e rule hm, scalarBlock_encode e rule blank hblank _ _
    (fun i => scaled_noise hm (hn i))]

/-- Every Boolean classification rule may choose an arbitrary deterministic
scalar readout, robust to all input perturbations in a closed ball. -/
def SupportsAllRules {D : Type*} (encoder : D → ℝ) (radius : ℝ) : Prop :=
  ∀ rule : D → Bool, ∃ decoder : ℝ → Bool,
    ∀ t u, |u - encoder t| ≤ radius → decoder u = rule t

private theorem short_gap {n : ℕ} (hn : 0 < n) (f : Fin (n + 1) → ℝ)
    (hf : ∀ i, f i ∈ Set.Icc 0 1) :
    ∃ i j, i ≠ j ∧ |f i - f j| ≤ 1/(n : ℝ) := by
  let p := Tuple.sort f
  have hmon : Monotone (f ∘ p) := Tuple.monotone_sort f
  by_contra! hgap
  let x (k : ℕ) : ℝ := if h : k < n+1 then f (p ⟨k,h⟩) else 0
  have hinc (k : ℕ) (hk : k < n) : x k + 1/n < x (k+1) := by
    let a : Fin (n+1) := ⟨k, by omega⟩
    let b : Fin (n+1) := ⟨k+1, by omega⟩
    have hne : p a ≠ p b := fun e => by have := congrArg Fin.val (p.injective e); simp [a,b] at this
    have h := hgap (p a) (p b) hne
    have hle : f (p a) ≤ f (p b) := hmon (show a ≤ b from Nat.le_succ k)
    rw [abs_of_nonpos (sub_nonpos.mpr hle)] at h
    simp only [x, dite_eq_left (show k < n+1 by omega), dite_eq_left (show k+1 < n+1 by omega)]
    change f (p a) + 1/n < f (p b)
    linarith
  have hgrow (k : ℕ) (hk : k ≤ n) : x 0 + k*(1/(n:ℝ)) ≤ x k := by
    induction k with
    | zero => simp
    | succ k ih =>
      have h := hinc k (by omega)
      have h' := ih (by omega)
      push_cast
      linarith
  have h := hinc (n-1) (by omega)
  rw [Nat.sub_add_cancel hn] at h
  have h' := hgrow (n-1) (by omega)
  have hz : 0 ≤ x 0 := by simpa [x] using (hf (p ⟨0,by omega⟩)).1
  have ho : x n ≤ 1 := by simpa [x] using (hf (p ⟨n,by omega⟩)).2
  have hnR : (n:ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hsum : ((n-1 : ℕ) : ℝ)*(1/n)+1/n = 1 := by
    rw [Nat.cast_sub hn, Nat.cast_one]
    field_simp
    ring
  linarith

/-- Any scalar unit-range encoding of `n+1` inputs that supports all Boolean
rules must separate the closed noise balls around a closest pair. -/
theorem unit_scalar_radius_bound {D : Type*} [Fintype D] {n : ℕ}
    (hn : 0 < n) (hc : Fintype.card D = n + 1) (encoder : D → ℝ)
    (range : ∀ t, encoder t ∈ Set.Icc 0 1) {δ : ℝ} (hall : SupportsAllRules encoder δ) :
    δ < 1 / (2 * n) := by
  classical
  let e := (Fintype.equivFinOfCardEq hc).symm
  obtain ⟨i,j,hij,hgap⟩ := short_gap hn (fun k => encoder (e k)) (fun k => range (e k))
  have hne : e i ≠ e j := fun h => hij (e.injective h)
  by_contra! hδ
  have he : 1/(n:ℝ) ≤ 2*δ := by
    have hz : (n:ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    have hh : 1/(n:ℝ) = 2*(1/(2*n)) := by field_simp
    linarith
  let mid := (encoder (e i) + encoder (e j)) / 2
  obtain ⟨decoder, hd⟩ := hall (fun t => decide (t = e i))
  obtain ⟨hl,hr⟩ := abs_le.mp hgap
  have h₁ := hd (e i) mid (abs_le.mpr (by dsimp [mid]; constructor <;> linarith))
  have h₂ := hd (e j) mid (abs_le.mpr (by dsimp [mid]; constructor <;> linarith))
  simp only [decide_true] at h₁
  simp [hne.symm] at h₂
  simp_all

/-- For `m ≥ 2` symbols the optimal uniform raw-noise order with a shared
scalar neighborhood representation is `m⁻³`. This upper bound permits
arbitrary encoders into the unit interval and arbitrary Boolean readouts. -/
theorem triple_radius_bound [Fintype A] (hm : 2 ≤ Fintype.card A)
    (encoder : A × A × A → ℝ) (range : ∀ t, encoder t ∈ Set.Icc 0 1)
    {δ : ℝ} (hall : SupportsAllRules encoder δ) :
    δ < 1 / (2 * (((Fintype.card A)^3 - 1 : ℕ) : ℝ)) := by
  have hp : 1 < (Fintype.card A)^3 := by
    have h := Nat.pow_le_pow_left hm 3
    omega
  apply unit_scalar_radius_bound (by omega : 0 < (Fintype.card A)^3 - 1) _ encoder range hall
  rw [Nat.sub_add_cancel (show 1 ≤ (Fintype.card A)^3 by omega)]
  simp [pow_succ, Nat.mul_assoc]

end RigorousNN.Autoregressive.LoopedTape.Scalar
