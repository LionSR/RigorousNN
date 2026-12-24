/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Basic.Sign.Basic
import RigorousNN.FNN.DepthSeparation
import RigorousNN.FNN.IndexedMLP

/-!
# Networks Whose Architecture Depends on the Function

Formalizes Theorem 2 of Yarotsky (2017, `arXiv:1610.01145`, [Yar17]): a function on `[0, 1]` that
is bounded by `1` and `1`-Lipschitz is within `ε` of a ReLU network with four hidden layers and
`O(1 / (ε log (1 / ε)))` weights and units.

The idea is Shannon's. Divide `[0, 1]` into `T` intervals and each of them into `m` pieces. The
function rounded to multiples of `1 / (T m)` changes by `-1`, `0`, or `1` units on a piece, so its
shape on an interval is one of `3 ^ m` patterns. Each pattern is built once. All intervals with the
same pattern feed the same subnetwork, and the wiring records which pattern belongs to which
interval. The size is of order `T + m 3 ^ m` for the resolution `1 / (T m)`; with
`m ≈ log₃ (1 / ε) / 2` this saves a logarithm.

1. **Staircases** (`stair`, `sum_stair`): a sum of increments times unit ramps is a piecewise
   linear interpolation.
2. **Patterns** (`bump`, `abs_bump_le`): the shape on an interval minus its chord, which vanishes
   at both ends.
3. **Local coordinates and the gate** (`sawTooth`, `plateau`, `gate_error`): the position in an
   interval is not continuous; it is computed correctly off a short interval, where a gate
   suppresses the result.
4. **The theorem** (`adaptive_lipschitz_approx`).
-/

open scoped BigOperators
open Finset

namespace RigorousNN
namespace FNN

open RigorousNN.NN

/-! ## Staircases -/

/-- The unit ramp: `0` up to `0`, then `z`, then `1` from `1` on. -/
noncomputable def stair (z : ℝ) : ℝ := relu z - relu (z - 1)

lemma stair_of_nonpos {z : ℝ} (h : z ≤ 0) : stair z = 0 := by
  rw [stair, relu_of_nonpos h, relu_of_nonpos (by linarith), sub_zero]

lemma stair_of_one_le {z : ℝ} (h : 1 ≤ z) : stair z = 1 := by
  rw [stair, relu_of_nonneg (by linarith), relu_of_nonneg (by linarith)]; ring

lemma stair_of_mem {z : ℝ} (h0 : 0 ≤ z) (h1 : z ≤ 1) : stair z = z := by
  rw [stair, relu_of_nonneg h0, relu_of_nonpos (by linarith), sub_zero]

lemma stair_mem (z : ℝ) : 0 ≤ stair z ∧ stair z ≤ 1 := by
  rcases le_total z 0 with h | h
  · rw [stair_of_nonpos h]; norm_num
  rcases le_total z 1 with h' | h'
  · rw [stair_of_mem h h']; exact ⟨h, h'⟩
  · rw [stair_of_one_le h']; norm_num

/-- Increments times unit ramps interpolate linearly between the partial sums. -/
lemma sum_stair (A : ℕ → ℝ) {n r : ℕ} (hr : r < n) {z : ℝ} (h0 : (r : ℝ) ≤ z) (h1 : z ≤ r + 1) :
    ∑ i ∈ range n, (A (i + 1) - A i) * stair (z - i) =
      A r - A 0 + (A (r + 1) - A r) * (z - r) := by
  have hle : ∀ k ≤ r, ∑ i ∈ range k, (A (i + 1) - A i) * stair (z - i) = A k - A 0 := by
    intro k hk
    rw [← sum_range_sub]
    refine sum_congr rfl fun i hi => ?_
    have : (i : ℝ) + 1 ≤ r := by exact_mod_cast (mem_range.mp hi).trans_le hk
    rw [stair_of_one_le (by linarith), mul_one]
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_lt hr
  induction k with
  | zero => rw [add_zero, sum_range_succ, hle r le_rfl, stair_of_mem (by linarith) (by linarith)]
  | succ k ih =>
    rw [show r + (k + 1) + 1 = (r + k + 1) + 1 by ring, sum_range_succ, ih (by omega),
      stair_of_nonpos (by push_cast; linarith [(Nat.cast_nonneg k : (0 : ℝ) ≤ k)]), mul_zero,
      add_zero]

/-- A point of `[0, n]` lies in one of the `n` unit intervals. -/
lemma exists_unit_interval {n : ℕ} (hn : 0 < n) {z : ℝ} (h0 : 0 ≤ z) (h1 : z ≤ n) :
    ∃ r < n, (r : ℝ) ≤ z ∧ z ≤ r + 1 := by
  rcases h1.lt_or_eq with h | rfl
  · exact ⟨⌊z⌋₊, (Nat.floor_lt h0).mpr h, Nat.floor_le h0, (Nat.lt_floor_add_one z).le⟩
  · refine ⟨n - 1, by omega, ?_, ?_⟩ <;> rw [Nat.cast_pred hn] <;> linarith

lemma sum_stair_one {m : ℕ} {w : ℝ} (h0 : 0 ≤ w) (h1 : w ≤ m) :
    ∑ i : Fin m, stair (w - (i : ℕ)) = w := by
  rcases Nat.eq_zero_or_pos m with rfl | hm
  · simp only [Nat.cast_zero] at h1
    simp [le_antisymm h1 h0]
  obtain ⟨r, hr, ha, hb⟩ := exists_unit_interval hm h0 h1
  have := sum_stair (fun i => (i : ℝ)) hr ha hb
  rw [Fin.sum_univ_eq_sum_range (fun i => stair (w - i))]
  simpa using this

/-! ## Patterns -/

/-- The shape `p` on an interval of length `m`, minus its chord. -/
noncomputable def bump {m : ℕ} (p : Fin m → ℝ) (w : ℝ) : ℝ :=
  ∑ i, p i * stair (w - (i : ℕ)) - (∑ i, p i) / m * relu w

/-- The weights of `bump p` on the units `relu (w - r)`, `r ≤ m`. -/
noncomputable def bumpCoeff {m : ℕ} (p : Fin m → ℝ) (r : Fin (m + 1)) : ℝ :=
  (Fin.snoc p 0 : Fin (m + 1) → ℝ) r - (Fin.cons 0 p : Fin (m + 1) → ℝ) r -
    (Fin.cons ((∑ i, p i) / m) 0 : Fin (m + 1) → ℝ) r

lemma sum_bumpCoeff {m : ℕ} (p : Fin m → ℝ) (w : ℝ) :
    ∑ r, bumpCoeff p r * relu (w - (r : ℕ)) = bump p w := by
  simp only [bumpCoeff, sub_mul, sum_sub_distrib]
  rw [Fin.sum_univ_castSucc, Fin.sum_univ_succ (fun r => (Fin.cons 0 p : Fin (m + 1) → ℝ) r * _),
    Fin.sum_univ_succ (fun r => (Fin.cons ((∑ i, p i) / m) 0 : Fin (m + 1) → ℝ) r * _)]
  simp only [bump, stair, mul_sub, sum_sub_distrib, Fin.snoc_castSucc, Fin.snoc_last,
    Fin.cons_zero, Fin.cons_succ, Fin.val_castSucc, Fin.val_succ, Fin.val_zero, Pi.zero_apply]
  simp [sub_sub]

lemma bump_of_nonpos {m : ℕ} (p : Fin m → ℝ) {w : ℝ} (hw : w ≤ 0) : bump p w = 0 := by
  rw [bump, relu_of_nonpos hw, mul_zero, sub_zero]
  exact sum_eq_zero fun i _ => by
    rw [stair_of_nonpos (by linarith [(Nat.cast_nonneg (i : ℕ) : (0 : ℝ) ≤ (i : ℕ))]), mul_zero]

/-- A pattern stays close to its chord near both ends of the interval. -/
lemma abs_bump_le {m : ℕ} (hm : 0 < m) {p : Fin m → ℝ} (hp : ∀ i, |p i| ≤ 1) {w : ℝ}
    (h0 : 0 ≤ w) (h1 : w ≤ m) : |bump p w| ≤ 2 * w ∧ |bump p w| ≤ 2 * (m - w) := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hS : |∑ i, p i| ≤ m := (abs_sum_le_sum_abs _ _).trans
    ((sum_le_sum fun i _ => hp i).trans (by simp))
  have hs : |(∑ i, p i) / m| ≤ 1 := by
    rw [abs_div, abs_of_pos hm']; exact (div_le_one hm').mpr hS
  have hsum : ∀ q : Fin m → ℝ, (∀ i, 0 ≤ q i) → |∑ i, p i * q i| ≤ ∑ i, q i := fun q hq =>
    (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => by
      rw [abs_mul, abs_of_nonneg (hq i)]; exact mul_le_of_le_one_left (hq i) (hp i))
  have hmul : ∀ y : ℝ, 0 ≤ y → |(∑ i, p i) / m * y| ≤ y := fun y hy => by
    rw [abs_mul, abs_of_nonneg hy]; exact mul_le_of_le_one_left hy hs
  constructor
  · rw [bump, relu_of_nonneg h0]
    have h := hsum (fun i => stair (w - (i : ℕ))) fun i => (stair_mem _).1
    rw [sum_stair_one h0 h1] at h
    linarith [abs_sub (∑ i, p i * stair (w - (i : ℕ))) ((∑ i, p i) / m * w), hmul w h0]
  · have h := hsum (fun i => 1 - stair (w - (i : ℕ))) fun i => sub_nonneg.mpr (stair_mem _).2
    rw [sum_sub_distrib, sum_stair_one h0 h1] at h
    have e : bump p w = (∑ i, p i) / m * (m - w) - ∑ i, p i * (1 - stair (w - (i : ℕ))) := by
      rw [bump, relu_of_nonneg h0]
      simp only [mul_sub, sum_sub_distrib, mul_one]
      field_simp
      ring
    rw [e]
    simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at h
    linarith [abs_sub ((∑ i, p i) / m * (m - w)) (∑ i, p i * (1 - stair (w - (i : ℕ)))),
      hmul (m - w) (by linarith)]

/-! ## Local coordinates and the gate -/

/-- The positions of the five units attached to an interval. -/
noncomputable def knot (δ : ℝ) : Fin 5 → ℝ := ![0, δ, 1 - 2 * δ, 1 - δ, 1]

/-- A combination of the five units attached to an interval. -/
noncomputable def comb (δ : ℝ) (α : Fin 5 → ℝ) (z : ℝ) : ℝ := ∑ j, α j * relu (z - knot δ j)

/-- Weights of the local coordinate: `z` on `[0, 1 - δ]`, then linear down to `0` at `1`. -/
noncomputable def sawWeight (δ : ℝ) : Fin 5 → ℝ := ![1, 0, 0, -(1 / δ), 1 / δ - 1]

/-- Weights of the gate: `1` on `[δ, 1 - 2 δ]` and `0` outside `[0, 1 - δ]`. -/
noncomputable def gateWeight (δ : ℝ) : Fin 5 → ℝ := ![1 / δ, -(1 / δ), -(1 / δ), 1 / δ, 0]

/-- Weights of the unit ramp. -/
def stairWeight : Fin 5 → ℝ := ![1, 0, 0, 0, -1]

lemma comb_stairWeight (δ z : ℝ) : comb δ stairWeight z = stair z := by
  simp [comb, stairWeight, knot, Fin.sum_univ_five, stair, sub_eq_add_neg]

lemma comb_of_nonpos {δ : ℝ} (hδ : 0 < δ) (hδ' : δ ≤ 1 / 4) (α : Fin 5 → ℝ) {z : ℝ} (hz : z ≤ 0) :
    comb δ α z = 0 := by
  refine sum_eq_zero fun j _ => ?_
  rw [relu_of_nonpos, mul_zero]
  fin_cases j <;> simp [knot] <;> linarith

section Comb

variable {δ : ℝ} (hδ : 0 < δ) (hδ' : δ ≤ 1 / 4) {z : ℝ}

include hδ hδ'

omit hδ' in
lemma sawTooth_eq (h0 : 0 ≤ z) (h1 : z ≤ 1 - δ) : comb δ (sawWeight δ) z = z := by
  simp only [comb, sawWeight, knot, Fin.sum_univ_five, Matrix.cons_val]
  rw [relu_of_nonneg (by linarith : 0 ≤ z - 0), relu_of_nonpos (by linarith : z - (1 - δ) ≤ 0),
    relu_of_nonpos (by linarith : z - 1 ≤ 0)]
  ring

lemma sawTooth_of_one_le (h : 1 ≤ z) : comb δ (sawWeight δ) z = 0 := by
  simp only [comb, sawWeight, knot, Fin.sum_univ_five, Matrix.cons_val]
  rw [relu_of_nonneg (by linarith : 0 ≤ z - 0), relu_of_nonneg (by linarith : 0 ≤ z - (1 - δ)),
    relu_of_nonneg (by linarith : 0 ≤ z - 1)]
  field_simp
  ring

lemma sawTooth_mem (h0 : 0 ≤ z) (h1 : z ≤ 1) :
    0 ≤ comb δ (sawWeight δ) z ∧ comb δ (sawWeight δ) z ≤ 1 := by
  rcases le_total z (1 - δ) with h | h
  · rw [sawTooth_eq hδ h0 h]; exact ⟨h0, h1⟩
  have e : comb δ (sawWeight δ) z = (1 - z) * ((1 - δ) / δ) := by
    simp only [comb, sawWeight, knot, Fin.sum_univ_five, Matrix.cons_val]
    rw [relu_of_nonneg (by linarith : 0 ≤ z - 0), relu_of_nonneg (by linarith : 0 ≤ z - (1 - δ)),
      relu_of_nonpos (by linarith : z - 1 ≤ 0)]
    field_simp
    ring
  rw [e]
  refine ⟨mul_nonneg (by linarith) (div_nonneg (by linarith) hδ.le), ?_⟩
  rw [mul_div_assoc', div_le_one hδ]
  nlinarith

lemma plateau_of_le (h : 1 - δ ≤ z) : comb δ (gateWeight δ) z = 0 := by
  simp only [comb, gateWeight, knot, Fin.sum_univ_five, Matrix.cons_val]
  rw [relu_of_nonneg (by linarith : 0 ≤ z - 0), relu_of_nonneg (by linarith : 0 ≤ z - δ),
    relu_of_nonneg (by linarith : 0 ≤ z - (1 - 2 * δ)),
    relu_of_nonneg (by linarith : 0 ≤ z - (1 - δ))]
  ring

omit hδ' in
lemma plateau_eq_one (h0 : δ ≤ z) (h1 : z ≤ 1 - 2 * δ) : comb δ (gateWeight δ) z = 1 := by
  simp only [comb, gateWeight, knot, Fin.sum_univ_five, Matrix.cons_val]
  rw [relu_of_nonneg (by linarith : 0 ≤ z - 0), relu_of_nonneg (by linarith : 0 ≤ z - δ),
    relu_of_nonpos (by linarith : z - (1 - 2 * δ) ≤ 0),
    relu_of_nonpos (by linarith : z - (1 - δ) ≤ 0)]
  field_simp
  ring

lemma plateau_nonneg (h0 : 0 ≤ z) : 0 ≤ comb δ (gateWeight δ) z := by
  rcases le_total (1 - δ) z with h | h
  · rw [plateau_of_le hδ hδ' h]
  rcases le_total z δ with h' | h'
  · have e : comb δ (gateWeight δ) z = z / δ := by
      simp only [comb, gateWeight, knot, Fin.sum_univ_five, Matrix.cons_val]
      rw [relu_of_nonneg (by linarith : 0 ≤ z - 0), relu_of_nonpos (by linarith : z - δ ≤ 0),
        relu_of_nonpos (by linarith : z - (1 - 2 * δ) ≤ 0),
        relu_of_nonpos (by linarith : z - (1 - δ) ≤ 0)]
      ring
    rw [e]; exact div_nonneg h0 hδ.le
  rcases le_total z (1 - 2 * δ) with h'' | h''
  · rw [plateau_eq_one hδ h' h'']; norm_num
  have e : comb δ (gateWeight δ) z = (1 - δ - z) / δ := by
    simp only [comb, gateWeight, knot, Fin.sum_univ_five, Matrix.cons_val]
    rw [relu_of_nonneg (by linarith : 0 ≤ z - 0), relu_of_nonneg (by linarith : 0 ≤ z - δ),
      relu_of_nonneg (by linarith : 0 ≤ z - (1 - 2 * δ)),
      relu_of_nonpos (by linarith : z - (1 - δ) ≤ 0)]
    field_simp
    ring
  rw [e]; exact div_nonneg (by linarith) hδ.le

end Comb

/-- The gated value lies between `0` and `a`. -/
lemma gate_error (a φ : ℝ) :
    |relu (a + 2 * φ - 1) - relu (2 * φ - 1) - a| ≤ |a| := by
  unfold relu
  rcases le_total 0 a with ha | ha
  · rw [abs_of_nonneg ha]
    rcases max_cases (a + 2 * φ - 1) 0 with h | h <;>
      rcases max_cases (2 * φ - 1) 0 with h' | h' <;>
      rw [abs_le] <;> constructor <;> linarith
  · rw [abs_of_nonpos ha]
    rcases max_cases (a + 2 * φ - 1) 0 with h | h <;>
      rcases max_cases (2 * φ - 1) 0 with h' | h' <;>
      rw [abs_le] <;> constructor <;> linarith

lemma gate_open {a : ℝ} (ha : |a| ≤ 1) : relu (a + 2 * 1 - 1) - relu (2 * 1 - 1) = a := by
  have := abs_le.mp ha
  rw [relu_of_nonneg (by linarith), relu_of_nonneg (by norm_num)]; ring

lemma gate_closed {a : ℝ} (ha : |a| ≤ 1) : relu (a + 2 * 0 - 1) - relu (2 * 0 - 1) = 0 := by
  have := abs_le.mp ha
  rw [relu_of_nonpos (by linarith), relu_of_nonpos (by norm_num), sub_zero]

/-! ## Sparse networks with arbitrary index types -/

section Sparse

variable {I J : Type*} [Fintype I] [Fintype J] {a b : ℕ}

/-- An affine layer whose inputs and outputs are indexed by finite types. -/
noncomputable def AffineParams.ofIndex (eI : I ≃ Fin a) (eJ : J ≃ Fin b) (w : J → I → ℝ)
    (β : J → ℝ) : AffineParams a b :=
  ⟨fun j i => w (eJ.symm j) (eI.symm i), fun j => β (eJ.symm j)⟩

omit [Fintype J] in
lemma AffineParams.eval_ofIndex (eI : I ≃ Fin a) (eJ : J ≃ Fin b) (w : J → I → ℝ) (β : J → ℝ)
    (x : I → ℝ) : (AffineParams.ofIndex eI eJ w β).eval (fun i => x (eI.symm i)) =
      fun j => (∑ i, w (eJ.symm j) i * x i) + β (eJ.symm j) := by
  rw [AffineParams.eval_eq]
  funext j
  exact congrArg (· + _) (eI.symm.sum_comp fun i => w (eJ.symm j) i * x i)

open Classical in
lemma AffineParams.nonzeroParameters_ofIndex (eI : I ≃ Fin a) (eJ : J ≃ Fin b) (w : J → I → ℝ)
    (β : J → ℝ) : (AffineParams.ofIndex eI eJ w β).nonzeroParameters =
      (∑ j, ∑ i, if w j i ≠ 0 then 1 else 0) + ∑ j, if β j ≠ 0 then 1 else 0 := by
  unfold AffineParams.nonzeroParameters AffineParams.ofIndex
  simp only [card_filter]
  rw [← eJ.symm.sum_comp, ← eJ.symm.sum_comp fun j => if β j ≠ 0 then 1 else 0]
  congr 1
  exact sum_congr rfl fun j _ => eI.symm.sum_comp fun i => if w (eJ.symm j) i ≠ 0 then 1 else 0

end Sparse

/-! ## The network -/

section Network

variable {T m : ℕ}

/-- The patterns of increments on an interval of `m` pieces. -/
abbrev Pattern (m : ℕ) : Type := Fin m → SignType

/-- The parameters of the construction: the pattern of each interval, the increments of the
coarse interpolation, its first value, and the size of the gates. -/
structure CacheData (T m : ℕ) where
  /-- The pattern of an interval. -/
  pattern : Fin T → Pattern m
  /-- The increment on an interval. -/
  incr : Fin T → ℝ
  /-- The value at `0`. -/
  init : ℝ
  /-- The relative length of the gated ends. -/
  δ : ℝ

variable (D : CacheData T m)

/-- The first hidden layer: five units for each interval. -/
noncomputable def CacheData.unit₁ (x : ℝ) (i : Fin T × Fin 5) : ℝ :=
  relu (T * x + -((i.1 : ℕ) + knot D.δ i.2))

/-- Weights of the second hidden layer: the local coordinate for each pattern, the gate, and the
coarse interpolation. -/
noncomputable def CacheData.weight₂ : Pattern m ⊕ Fin 2 → Fin T × Fin 5 → ℝ
  | .inl p, i => if D.pattern i.1 = p then sawWeight D.δ i.2 else 0
  | .inr 0, i => gateWeight D.δ i.2
  | .inr 1, i => D.incr i.1 * stairWeight i.2

/-- Biases of the second hidden layer. -/
def CacheData.bias₂ : Pattern m ⊕ Fin 2 → ℝ
  | .inl _ => 0
  | .inr 0 => 0
  | .inr 1 => D.init + 1

/-- Weights of the third hidden layer: the units of every pattern, and two copies. -/
def weight₃ (m : ℕ) : (Pattern m × Fin (m + 1)) ⊕ Fin 2 → Pattern m ⊕ Fin 2 → ℝ
  | .inl q, .inl p => if p = q.1 then (m : ℝ) else 0
  | .inl _, .inr _ => 0
  | .inr _, .inl _ => 0
  | .inr k, .inr l => if l = k then 1 else 0

/-- Biases of the third hidden layer. -/
def bias₃ (m : ℕ) : (Pattern m × Fin (m + 1)) ⊕ Fin 2 → ℝ
  | .inl q => -((q.2 : ℕ) : ℝ)
  | .inr _ => 0

/-- Weights of the fourth hidden layer: the gated sum over the patterns, the gate, and a copy. -/
noncomputable def weight₄ (T m : ℕ) : Fin 3 → (Pattern m × Fin (m + 1)) ⊕ Fin 2 → ℝ
  | 0, .inl q => 1 / (T * m : ℝ) * bumpCoeff (fun i => ((q.1 i : SignType) : ℝ)) q.2
  | 0, .inr l => if l = 0 then 2 else 0
  | 1, .inl _ => 0
  | 1, .inr l => if l = 0 then 2 else 0
  | 2, .inl _ => 0
  | 2, .inr l => if l = 1 then 1 else 0

/-- The network. -/
noncomputable def CacheData.net : IndexedMLP 1 1 4 :=
  .cons (.ofIndex (Equiv.refl _) (Fintype.equivFin (Fin T × Fin 5)) (fun _ _ => (T : ℝ))
      fun i => -((i.1 : ℕ) + knot D.δ i.2)) <|
  .cons (.ofIndex (Fintype.equivFin _) (Fintype.equivFin (Pattern m ⊕ Fin 2)) D.weight₂ D.bias₂) <|
  .cons (.ofIndex (Fintype.equivFin _) (Fintype.equivFin ((Pattern m × Fin (m + 1)) ⊕ Fin 2))
      (weight₃ m) (bias₃ m)) <|
  .cons (.ofIndex (Fintype.equivFin _) (Equiv.refl (Fin 3)) (weight₄ T m) ![-1, -1, 0]) <|
  .affine (.ofIndex (Equiv.refl _) (Equiv.refl (Fin 1)) (fun _ => ![1, -1, 1]) fun _ => -1)

/-- The local coordinate as seen by the pattern `p`. -/
noncomputable def CacheData.coord (x : ℝ) (p : Pattern m) : ℝ :=
  ∑ t : Fin T, (if D.pattern t = p then 1 else 0) * comb D.δ (sawWeight D.δ) (T * x - (t : ℕ))

/-- The gate. -/
noncomputable def CacheData.gate (x : ℝ) : ℝ :=
  ∑ t : Fin T, comb D.δ (gateWeight D.δ) (T * x - (t : ℕ))

/-- The coarse interpolation. -/
noncomputable def CacheData.coarse (x : ℝ) : ℝ :=
  ∑ t : Fin T, D.incr t * stair (T * x - (t : ℕ)) + D.init

/-- The sum over the patterns. -/
noncomputable def CacheData.fine (x : ℝ) : ℝ :=
  1 / (T * m : ℝ) * ∑ p : Pattern m, bump (fun i => ((p i : SignType) : ℝ)) (m * D.coord x p)

lemma CacheData.net_eval {x : ℝ} (hcoord : ∀ p, 0 ≤ D.coord x p) (hgate : 0 ≤ D.gate x)
    (hcoarse : 0 ≤ D.coarse x + 1) :
    D.net.eval relu (fun _ => x) 0 =
      relu (D.fine x + 2 * D.gate x - 1) - relu (2 * D.gate x - 1) + D.coarse x := by
  have hrow : ∀ (w : Fin T → ℝ) (α : Fin 5 → ℝ),
      ∑ i : Fin T × Fin 5, w i.1 * α i.2 * D.unit₁ x i =
        ∑ t, w t * comb D.δ α (T * x - (t : ℕ)) := by
    intro w α
    rw [Fintype.sum_prod_type]
    refine sum_congr rfl fun t _ => ?_
    simp only [comb, mul_sum, CacheData.unit₁]
    exact sum_congr rfl fun j _ => by
      rw [show (T : ℝ) * x + -((t : ℕ) + knot D.δ j) = T * x - (t : ℕ) - knot D.δ j by ring]; ring
  let u₂ : Pattern m ⊕ Fin 2 → ℝ := Sum.elim (D.coord x) ![D.gate x, D.coarse x + 1]
  let u₃ : (Pattern m × Fin (m + 1)) ⊕ Fin 2 → ℝ :=
    Sum.elim (fun q => relu (m * D.coord x q.1 - (q.2 : ℕ))) ![D.gate x, D.coarse x + 1]
  let u₄ : Fin 3 → ℝ :=
    ![relu (D.fine x + 2 * D.gate x - 1), relu (2 * D.gate x - 1), D.coarse x + 1]
  have h₁ : (fun j : Fin T × Fin 5 => relu ((∑ _i : Fin 1, (T : ℝ) * x) +
      -((j.1 : ℕ) + knot D.δ j.2))) = D.unit₁ x := by
    funext j; simp [CacheData.unit₁]
  have h₂ : (fun j => relu ((∑ i, D.weight₂ j i * D.unit₁ x i) + D.bias₂ j)) = u₂ := by
    funext j
    rcases j with p | k
    · have := hrow (fun t => if D.pattern t = p then 1 else 0) (sawWeight D.δ)
      simp only [ite_mul, one_mul, zero_mul] at this
      simp only [CacheData.weight₂, CacheData.bias₂, add_zero, u₂, Sum.elim_inl, ite_mul, zero_mul,
        this]
      have h := hcoord p
      simp only [CacheData.coord, ite_mul, one_mul, zero_mul] at h ⊢
      exact relu_of_nonneg h
    · fin_cases k
      · have := hrow (fun _ => 1) (gateWeight D.δ)
        simp only [one_mul] at this
        change relu ((∑ i, gateWeight D.δ i.2 * D.unit₁ x i) + 0) = D.gate x
        rw [this, add_zero]
        exact relu_of_nonneg hgate
      · change relu ((∑ i, D.incr i.1 * stairWeight i.2 * D.unit₁ x i) + (D.init + 1)) =
          D.coarse x + 1
        rw [hrow, ← add_assoc]
        simp only [comb_stairWeight]
        exact relu_of_nonneg hcoarse
  have h₃ : (fun j => relu ((∑ i, weight₃ m j i * u₂ i) + bias₃ m j)) = u₃ := by
    funext j
    rw [Fintype.sum_sum_type]
    rcases j with q | k
    · simp [weight₃, bias₃, u₂, u₃, sub_eq_add_neg]
    · fin_cases k
      · simpa [weight₃, bias₃, u₂, u₃] using relu_of_nonneg hgate
      · simpa [weight₃, bias₃, u₂, u₃] using relu_of_nonneg hcoarse
  have h₄ : (fun j => relu ((∑ i, weight₄ T m j i * u₃ i) + (![-1, -1, 0] : Fin 3 → ℝ) j)) =
      u₄ := by
    funext j
    rw [Fintype.sum_sum_type]
    fin_cases j
    · have : ∑ q : Pattern m × Fin (m + 1),
          1 / (T * m : ℝ) * bumpCoeff (fun i => ((q.1 i : SignType) : ℝ)) q.2 *
            relu (m * D.coord x q.1 - (q.2 : ℕ)) = D.fine x := by
        rw [Fintype.sum_prod_type, CacheData.fine, mul_sum]
        refine sum_congr rfl fun p _ => ?_
        rw [← sum_bumpCoeff, mul_sum]
        exact sum_congr rfl fun r _ => by ring
      change relu ((∑ q : Pattern m × Fin (m + 1),
          1 / (T * m : ℝ) * bumpCoeff (fun i => ((q.1 i : SignType) : ℝ)) q.2 *
            relu (m * D.coord x q.1 - (q.2 : ℕ)) +
        ∑ l : Fin 2, (if l = 0 then 2 else 0) * (![D.gate x, D.coarse x + 1] : Fin 2 → ℝ) l) +
          -1) = _
      rw [this]
      simp [u₄, sub_eq_add_neg]
    · simp [weight₄, u₃, u₄, sub_eq_add_neg]
    · simpa [weight₄, u₃, u₄] using relu_of_nonneg hcoarse
  have e₁ := AffineParams.eval_ofIndex (Equiv.refl (Fin 1)) (Fintype.equivFin (Fin T × Fin 5))
    (fun _ _ => (T : ℝ)) (fun i => -((i.1 : ℕ) + knot D.δ i.2)) fun _ => x
  have e₂ := AffineParams.eval_ofIndex (Fintype.equivFin (Fin T × Fin 5))
    (Fintype.equivFin (Pattern m ⊕ Fin 2)) D.weight₂ D.bias₂ (D.unit₁ x)
  have e₃ := AffineParams.eval_ofIndex (Fintype.equivFin (Pattern m ⊕ Fin 2))
    (Fintype.equivFin ((Pattern m × Fin (m + 1)) ⊕ Fin 2)) (weight₃ m) (bias₃ m) u₂
  have e₄ := AffineParams.eval_ofIndex (Fintype.equivFin ((Pattern m × Fin (m + 1)) ⊕ Fin 2))
    (Equiv.refl (Fin 3)) (weight₄ T m) ![-1, -1, 0] u₃
  have e₅ := AffineParams.eval_ofIndex (Equiv.refl (Fin 3)) (Equiv.refl (Fin 1))
    (fun _ => ![1, -1, 1]) (fun _ => -1) u₄
  have r₁ : (fun j => relu ((AffineParams.ofIndex (Equiv.refl (Fin 1))
      (Fintype.equivFin (Fin T × Fin 5)) (fun _ _ => (T : ℝ))
      fun i => -((i.1 : ℕ) + knot D.δ i.2)).eval (fun _ => x) j)) =
      fun j => D.unit₁ x ((Fintype.equivFin _).symm j) := by
    funext j; rw [e₁]; exact congrFun h₁ _
  have r₂ : (fun j => relu ((AffineParams.ofIndex (Fintype.equivFin (Fin T × Fin 5))
      (Fintype.equivFin (Pattern m ⊕ Fin 2)) D.weight₂ D.bias₂).eval
        (fun i => D.unit₁ x ((Fintype.equivFin _).symm i)) j)) =
      fun j => u₂ ((Fintype.equivFin _).symm j) := by
    funext j; rw [e₂]; exact congrFun h₂ _
  have r₃ : (fun j => relu ((AffineParams.ofIndex (Fintype.equivFin (Pattern m ⊕ Fin 2))
      (Fintype.equivFin ((Pattern m × Fin (m + 1)) ⊕ Fin 2)) (weight₃ m) (bias₃ m)).eval
        (fun i => u₂ ((Fintype.equivFin _).symm i)) j)) =
      fun j => u₃ ((Fintype.equivFin _).symm j) := by
    funext j; rw [e₃]; exact congrFun h₃ _
  have r₄ : (fun j => relu ((AffineParams.ofIndex
      (Fintype.equivFin ((Pattern m × Fin (m + 1)) ⊕ Fin 2)) (Equiv.refl (Fin 3)) (weight₄ T m)
        ![-1, -1, 0]).eval (fun i => u₃ ((Fintype.equivFin _).symm i)) j)) =
      fun j => u₄ ((Equiv.refl (Fin 3)).symm j) := by
    funext j; rw [e₄]; exact congrFun h₄ _
  rw [CacheData.net]
  simp only [IndexedMLP.eval_cons, IndexedMLP.eval_affine]
  rw [r₁, r₂, r₃, r₄, e₅]
  simp [u₄, Fin.sum_univ_three]
  ring

lemma CacheData.net_hiddenUnits :
    D.net.hiddenUnits = 5 * T + (3 ^ m + 2) + (3 ^ m * (m + 1) + 2) + 3 := by
  have : Fintype.card SignType = 3 := rfl
  simp [CacheData.net, IndexedMLP.hiddenUnits, this]
  ring

open Classical in
lemma CacheData.net_nonzeroParameters :
    D.net.nonzeroParameters ≤ 25 * T + 3 * (3 ^ m * (m + 1)) + 3 ^ m + 17 := by
  have hS : Fintype.card SignType = 3 := rfl
  have hle : ∀ {ι : Type} [Fintype ι] (P : ι → Prop) [DecidablePred P],
      (∑ i, if P i then 1 else 0) ≤ Fintype.card ι := fun P _ => by
    rw [← card_filter]; exact card_le_univ _
  have hT : Fintype.card (Fin T × Fin 5) = 5 * T := by simp [mul_comm]
  have hK : Fintype.card (Pattern m × Fin (m + 1)) = 3 ^ m * (m + 1) := by simp [hS]
  have hP : Fintype.card (Pattern m) = 3 ^ m := by simp [hS]
  simp only [CacheData.net, IndexedMLP.nonzeroParameters, AffineParams.nonzeroParameters_ofIndex]
  have w₁ : (∑ _j : Fin T × Fin 5, ∑ _i : Fin 1, if (T : ℝ) ≠ 0 then 1 else 0) ≤ 5 * T := by
    simpa [hT, mul_comm] using hle fun _ : Fin T × Fin 5 => (T : ℝ) ≠ 0
  have b₁ := hle fun j : Fin T × Fin 5 => -(((j.1 : ℕ) : ℝ) + knot D.δ j.2) ≠ 0
  have w₂ : (∑ j, ∑ i, if D.weight₂ j i ≠ 0 then 1 else 0) ≤ 5 * T + (5 * T + 5 * T) := by
    rw [Fintype.sum_sum_type, Fin.sum_univ_two]
    refine Nat.add_le_add ?_ (Nat.add_le_add ((hle _).trans hT.le) ((hle _).trans hT.le))
    rw [sum_comm]
    refine (sum_le_sum (g := fun _ => 1) fun i _ => ?_).trans (by simp [mul_comm])
    rw [← card_filter]
    refine (card_le_card (t := {D.pattern i.1}) fun p hp => ?_).trans (card_singleton _).le
    by_contra h
    exact (mem_filter.mp hp).2 (ite_eq_right fun e => h (mem_singleton.mpr e.symm))
  have b₂ : (∑ j, if D.bias₂ j ≠ 0 then 1 else 0) ≤ 3 ^ m + 2 := (hle _).trans (by simp [hS])
  have w₃ : (∑ j, ∑ i, if weight₃ m j i ≠ 0 then 1 else 0) ≤ 3 ^ m * (m + 1) + 2 := by
    refine (sum_le_sum (g := fun _ => 1) fun j _ => ?_).trans (by simp [hS])
    rw [← card_filter]
    rcases j with q | k
    · refine (card_le_card (t := {Sum.inl q.1}) fun i hi => ?_).trans (card_singleton _).le
      have := (mem_filter.mp hi).2
      rcases i with p | l
      · by_contra h
        exact this (ite_eq_right fun e => h (by simp [e]))
      · exact absurd rfl this
    · refine (card_le_card (t := {Sum.inr k}) fun i hi => ?_).trans (card_singleton _).le
      have := (mem_filter.mp hi).2
      rcases i with p | l
      · exact absurd rfl this
      · by_contra h
        exact this (ite_eq_right fun e => h (by simp [e]))
  have b₃ : (∑ j, if bias₃ m j ≠ 0 then 1 else 0) ≤ 3 ^ m * (m + 1) := by
    rw [Fintype.sum_sum_type]
    simpa [bias₃, hK] using hle fun q : Pattern m × Fin (m + 1) => bias₃ m (.inl q) ≠ 0
  have w₄ : (∑ j, ∑ i, if weight₄ T m j i ≠ 0 then 1 else 0) ≤ 3 ^ m * (m + 1) + 3 := by
    simp only [Fin.sum_univ_three, Fintype.sum_sum_type, Fin.sum_univ_two]
    have := hle fun q : Pattern m × Fin (m + 1) => weight₄ T m 0 (.inl q) ≠ 0
    rw [hK] at this
    simp only [weight₄] at this ⊢
    norm_num
    simpa using this
  have b₄ := hle fun j : Fin 3 => (![-1, -1, 0] : Fin 3 → ℝ) j ≠ 0
  have w₅ : (∑ _j : Fin 1, ∑ i : Fin 3, if (![1, -1, 1] : Fin 3 → ℝ) i ≠ 0 then 1 else 0) ≤ 3 := by
    simpa using hle fun j : Fin 3 => (![1, -1, 1] : Fin 3 → ℝ) j ≠ 0
  have b₅ : (∑ _j : Fin 1, if (-1 : ℝ) ≠ 0 then 1 else 0) ≤ 1 := by simp
  rw [hT] at b₁
  rw [Fintype.card_fin] at b₄
  omega

end Network

/-! ## The approximation -/

section Approximation

variable {f : ℝ → ℝ}

/-- The values of `f` on the grid of `N` pieces, rounded down to multiples of `1 / N`, in units
of `1 / N`. -/
noncomputable def gridFloor (f : ℝ → ℝ) (N k : ℕ) : ℤ := ⌊(N : ℝ) * f (k / N)⌋

/-- The hypotheses on `f`: the unit ball of `W^{1,∞}([0, 1])`. -/
def IsUnitLipschitz (f : ℝ → ℝ) : Prop :=
  (∀ x ∈ Set.Icc (0 : ℝ) 1, |f x| ≤ 1) ∧
    ∀ x ∈ Set.Icc (0 : ℝ) 1, ∀ y ∈ Set.Icc (0 : ℝ) 1, |f x - f y| ≤ |x - y|

lemma grid_mem {N k : ℕ} (hk : k ≤ N) : (k / N : ℝ) ∈ Set.Icc (0 : ℝ) 1 :=
  ⟨by positivity, div_le_one_of_le₀ (by exact_mod_cast hk) (Nat.cast_nonneg N)⟩

lemma IsUnitLipschitz.scaled (hf : IsUnitLipschitz f) {N : ℕ} (hN : 0 < N) {u v : ℝ}
    (hu : u ∈ Set.Icc (0 : ℝ) N) (hv : v ∈ Set.Icc (0 : ℝ) N) :
    |(N : ℝ) * f (u / N) - N * f (v / N)| ≤ |u - v| := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.mpr hN
  have hm : ∀ {w : ℝ}, w ∈ Set.Icc (0 : ℝ) N → w / N ∈ Set.Icc (0 : ℝ) 1 := fun hw =>
    ⟨div_nonneg hw.1 hN'.le, (div_le_one hN').mpr hw.2⟩
  have h := mul_le_mul_of_nonneg_left (hf.2 _ (hm hu) _ (hm hv)) hN'.le
  rwa [← sub_div, abs_div, abs_of_pos hN', mul_div_cancel₀ _ hN'.ne', ← abs_of_pos hN',
    ← abs_mul, abs_of_pos hN', mul_sub] at h

/-- The increments of the rounded values are signs. -/
lemma sign_gridFloor (hf : IsUnitLipschitz f) {N k : ℕ} (hk : k < N) :
    ((SignType.sign (gridFloor f N (k + 1) - gridFloor f N k) : SignType) : ℝ) =
      gridFloor f N (k + 1) - gridFloor f N k := by
  have hN : 0 < N := by omega
  have hkN : (k : ℝ) + 1 ≤ N := by exact_mod_cast hk
  have h := abs_le.mp (hf.scaled hN (u := ((k + 1 : ℕ) : ℝ)) (v := k)
    ⟨by positivity, by push_cast; exact hkN⟩ ⟨by positivity, by linarith⟩)
  have e : |((k + 1 : ℕ) : ℝ) - k| = 1 := by push_cast; simp
  rw [e] at h
  have a₁ := Int.floor_le ((N : ℝ) * f ((k + 1 : ℕ) / N))
  have a₂ := Int.lt_floor_add_one ((N : ℝ) * f ((k + 1 : ℕ) / N))
  have b₁ := Int.floor_le ((N : ℝ) * f (k / N))
  have b₂ := Int.lt_floor_add_one ((N : ℝ) * f (k / N))
  have hlt : gridFloor f N (k + 1) - gridFloor f N k < 2 := by
    have : ((gridFloor f N (k + 1) - gridFloor f N k : ℤ) : ℝ) < 2 := by
      push_cast [gridFloor] at *; linarith
    exact_mod_cast this
  have hgt : -2 < gridFloor f N (k + 1) - gridFloor f N k := by
    have : (-2 : ℝ) < ((gridFloor f N (k + 1) - gridFloor f N k : ℤ) : ℝ) := by
      push_cast [gridFloor] at *; linarith
    exact_mod_cast this
  rw [← Int.cast_sub]
  generalize gridFloor f N (k + 1) - gridFloor f N k = d at hlt hgt ⊢
  have : d = -1 ∨ d = 0 ∨ d = 1 := by omega
  rcases this with rfl | rfl | rfl <;> simp

/-- Linear interpolation of the rounded values has error at most `3 / (2 N)`. -/
lemma gridFloor_interpolation (hf : IsUnitLipschitz f) {N k : ℕ} (hk : k < N) {x : ℝ}
    (h0 : (k : ℝ) ≤ N * x) (h1 : N * x ≤ k + 1) :
    |N * f x - (gridFloor f N k +
      ((gridFloor f N (k + 1) : ℝ) - gridFloor f N k) * (N * x - k))| ≤ 3 / 2 := by
  have hN : 0 < N := by omega
  have hN' : (0 : ℝ) < N := Nat.cast_pos.mpr hN
  have hkN : (k : ℝ) + 1 ≤ N := by exact_mod_cast hk
  have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  have hx : N * x ∈ Set.Icc (0 : ℝ) N := ⟨by linarith, by linarith⟩
  have ha := hf.scaled hN hx (v := k) ⟨hk0, by linarith⟩
  have hb := hf.scaled hN hx (v := ((k + 1 : ℕ) : ℝ))
    ⟨by positivity, by push_cast; exact hkN⟩
  rw [mul_div_cancel_left₀ _ hN'.ne'] at ha hb
  rw [abs_of_nonneg (by linarith : 0 ≤ N * x - k)] at ha
  rw [abs_of_nonpos (by push_cast; linarith : N * x - ((k + 1 : ℕ) : ℝ) ≤ 0)] at hb
  have a₁ := Int.floor_le ((N : ℝ) * f ((k + 1 : ℕ) / N))
  have a₂ := Int.lt_floor_add_one ((N : ℝ) * f ((k + 1 : ℕ) / N))
  have b₁ := Int.floor_le ((N : ℝ) * f (k / N))
  have b₂ := Int.lt_floor_add_one ((N : ℝ) * f (k / N))
  rw [show ⌊(N : ℝ) * f ((k + 1 : ℕ) / N)⌋ = gridFloor f N (k + 1) from rfl] at a₁ a₂
  rw [show ⌊(N : ℝ) * f (k / N)⌋ = gridFloor f N k from rfl] at b₁ b₂
  generalize (gridFloor f N (k + 1) : ℝ) = A' at *
  generalize (gridFloor f N k : ℝ) = A at *
  generalize (N : ℝ) * f ((k + 1 : ℕ) / N) = g' at *
  generalize (N : ℝ) * f (k / N) = g₀ at *
  generalize (N : ℝ) * f x = g at *
  push_cast at hb
  generalize hθ : (N : ℝ) * x - k = θ at *
  have hθ0 : 0 ≤ θ := by linarith
  have hθ1 : 0 ≤ 1 - θ := by linarith
  have hb' : |g - g'| ≤ 1 - θ := by linarith
  have ha := abs_le.mp ha
  have hb := abs_le.mp hb'
  have u₁ := mul_le_mul_of_nonneg_left (by linarith : g - A ≤ θ + 1) hθ1
  have u₂ := mul_le_mul_of_nonneg_left (by linarith : g - A' ≤ (1 - θ) + 1) hθ0
  have l₁ := mul_le_mul_of_nonneg_left (by linarith : -θ ≤ g - A) hθ1
  have l₂ := mul_le_mul_of_nonneg_left (by linarith : -(1 - θ) ≤ g - A') hθ0
  rw [abs_le]
  constructor <;> nlinarith [sq_nonneg (θ - 1 / 2)]

lemma abs_signType_le_one (s : SignType) : |(s : ℝ)| ≤ 1 := by
  rcases s with _ | _ | _ <;> simp

/-- The parameters of the network for `f`. -/
noncomputable def cacheData (f : ℝ → ℝ) (T m : ℕ) : CacheData T m where
  pattern t i := SignType.sign (gridFloor f (T * m) ((t : ℕ) * m + i + 1) -
    gridFloor f (T * m) ((t : ℕ) * m + i))
  incr t := (gridFloor f (T * m) (((t : ℕ) + 1) * m) : ℝ) / (T * m) -
    gridFloor f (T * m) ((t : ℕ) * m) / (T * m)
  init := gridFloor f (T * m) (0 * m) / (T * m)
  δ := 1 / (8 * m)

/-- Only the interval that contains `x` contributes to a sum of local terms. -/
private lemma sum_local {T t : ℕ} (ht : t < T) {h : ℝ → ℝ} (h0 : ∀ z ≤ 0, h z = 0)
    (h1 : ∀ z, 1 ≤ z → h z = 0) {z : ℝ} (ha : (t : ℝ) ≤ z) (hb : z ≤ t + 1) (w : Fin T → ℝ) :
    ∑ s : Fin T, w s * h (z - (s : ℕ)) = w ⟨t, ht⟩ * h (z - t) := by
  refine sum_eq_single (⟨t, ht⟩ : Fin T) (fun s _ hs => ?_) (fun h => absurd (mem_univ _) h)
  have hne : (s : ℕ) ≠ t := fun e => hs (Fin.ext e)
  rcases lt_or_gt_of_ne hne with hlt | hlt
  · have : ((s : ℕ) : ℝ) + 1 ≤ t := by exact_mod_cast hlt
    rw [h1 _ (by linarith), mul_zero]
  · have : (t : ℝ) + 1 ≤ (s : ℕ) := by exact_mod_cast hlt
    rw [h0 _ (by linarith), mul_zero]

/-- With `T` intervals of `m` pieces the network has error at most `2 / (T m)`. -/
theorem cacheData_net_error (hf : IsUnitLipschitz f) {T m : ℕ} (hT : 0 < T) (hm : 0 < m) {x : ℝ}
    (hx : x ∈ Set.Icc (0 : ℝ) 1) :
    |f x - (cacheData f T m).net.eval relu (fun _ => x) 0| ≤ 2 / (T * m) := by
  have hT' : (0 : ℝ) < T := Nat.cast_pos.mpr hT
  have hm' : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hT1 : (1 : ℝ) ≤ T := by exact_mod_cast hT
  have hN' : (0 : ℝ) < T * m := mul_pos hT' hm'
  set D := cacheData f T m with hD
  set A : ℕ → ℝ := fun k => (gridFloor f (T * m) k : ℝ) with hA
  have hδe : D.δ = 1 / (8 * m) := rfl
  have hδ : 0 < D.δ := by rw [hδe]; positivity
  have hmδ : m * D.δ = 1 / 8 := by rw [hδe]; field_simp
  have hδ' : D.δ ≤ 1 / 4 := by nlinarith
  obtain ⟨t, ht, ha, hb⟩ := exists_unit_interval hT (mul_nonneg hT'.le hx.1)
    (mul_le_of_le_one_right hT'.le hx.2)
  set y : ℝ := T * x - t with hy
  have hy0 : 0 ≤ y := by linarith
  have hy1 : y ≤ 1 := by linarith
  set P : Fin m → ℝ := fun i => ((D.pattern ⟨t, ht⟩ i : SignType) : ℝ) with hP
  have hPA : ∀ i : Fin m, P i = A (t * m + (i + 1)) - A (t * m + i) := fun i =>
    sign_gridFloor hf (by
      calc t * m + i < t * m + m := by omega
        _ = (t + 1) * m := by ring
        _ ≤ T * m := Nat.mul_le_mul_right m ht)
  have hP1 : ∀ i, |P i| ≤ 1 := fun i => abs_signType_le_one _
  set u : ℝ := comb D.δ (sawWeight D.δ) y with hu
  have hu01 := sawTooth_mem hδ hδ' hy0 hy1
  -- the values in the network
  have hcoord : ∀ p, D.coord x p = (if D.pattern ⟨t, ht⟩ = p then 1 else 0) * u := fun p =>
    sum_local ht (fun z hz => comb_of_nonpos hδ hδ' _ hz) (fun z hz => sawTooth_of_one_le hδ hδ' hz)
      ha hb _
  have hgate : D.gate x = comb D.δ (gateWeight D.δ) y := by
    have h := sum_local ht (fun z hz => comb_of_nonpos hδ hδ' (gateWeight D.δ) hz)
      (fun z hz => plateau_of_le hδ hδ' (by linarith)) ha hb fun _ => 1
    simp only [one_mul] at h
    exact h
  have hcoarse : D.coarse x = (A (t * m) + (A ((t + 1) * m) - A (t * m)) * y) / (T * m) := by
    have h := sum_stair (fun k => A (k * m) / (T * m)) ht ha hb
    rw [← Fin.sum_univ_eq_sum_range (fun k => (A ((k + 1) * m) / (T * m) - A (k * m) / (T * m)) *
      stair (T * x - k))] at h
    change (∑ s : Fin T, (A (((s : ℕ) + 1) * m) / (T * m) - A ((s : ℕ) * m) / (T * m)) *
      stair (T * x - (s : ℕ))) + A (0 * m) / (T * m) = _
    rw [h]
    ring
  have hfine : D.fine x = 1 / (T * m : ℝ) * bump P (m * u) := by
    rw [CacheData.fine]
    congr 1
    rw [sum_eq_single (D.pattern ⟨t, ht⟩) (fun p _ hp => ?_) fun h => absurd (mem_univ _) h]
    · rw [hcoord, ite_eq_left rfl, one_mul]
    · rw [hcoord, ite_eq_right (Ne.symm hp), zero_mul, mul_zero, bump_of_nonpos _ le_rfl]
  have hbump : ∀ w : ℝ, 0 ≤ w → w ≤ m → |1 / (T * m : ℝ) * bump P w| ≤ 2 * w / (T * m) ∧
      |1 / (T * m : ℝ) * bump P w| ≤ 2 * (m - w) / (T * m) := fun w h0 h1 => by
    obtain ⟨h, h'⟩ := abs_bump_le hm hP1 h0 h1
    rw [abs_mul, abs_of_pos (one_div_pos.mpr hN'), one_div_mul_eq_div]
    exact ⟨div_le_div_of_nonneg_right h hN'.le, div_le_div_of_nonneg_right h' hN'.le⟩
  have hfine1 : |D.fine x| ≤ 1 := by
    have h0 : 0 ≤ m * u := mul_nonneg hm'.le hu01.1
    have h1 : m * u ≤ m := mul_le_of_le_one_right hm'.le hu01.2
    obtain ⟨h, h'⟩ := hbump _ h0 h1
    rw [← hfine] at h h'
    rw [le_div_iff₀ hN'] at h h'
    have : |D.fine x| * (T * m) ≤ 1 * (T * m) := by nlinarith
    exact le_of_mul_le_mul_right this hN'
  -- the coarse value is at least `-1`
  have hAge : ∀ k ≤ T * m, -(T * m : ℝ) ≤ A k := fun k hk => by
    have h := (abs_le.mp (hf.1 _ (grid_mem hk))).1
    have : (-((T * m : ℕ) : ℤ)) ≤ gridFloor f (T * m) k := Int.le_floor.mpr (by
      push_cast
      push_cast at h
      nlinarith)
    have : ((-((T * m : ℕ) : ℤ) : ℤ) : ℝ) ≤ A k := Int.cast_le.mpr this
    push_cast at this
    exact this
  have hcoarse1 : 0 ≤ D.coarse x + 1 := by
    have h₁ := hAge (t * m) (Nat.mul_le_mul_right m ht.le)
    have h₂ := hAge ((t + 1) * m) (Nat.mul_le_mul_right m ht)
    rw [hcoarse, ← sub_neg_eq_add, sub_nonneg, le_div_iff₀ hN']
    nlinarith [mul_le_mul_of_nonneg_left h₁ (sub_nonneg.mpr hy1), mul_le_mul_of_nonneg_left h₂ hy0]
  have hnet := D.net_eval (x := x) (fun p => by
      rw [hcoord]; split_ifs
      · rw [one_mul]; exact hu01.1
      · rw [zero_mul])
    (by rw [hgate]; exact plateau_nonneg hδ hδ' hy0) hcoarse1
  -- the interpolation of the rounded values
  have hw0 : 0 ≤ m * y := mul_nonneg hm'.le hy0
  have hw1 : m * y ≤ m := mul_le_of_le_one_right hm'.le hy1
  have hinterp : |f x - (1 / (T * m : ℝ) * bump P (m * y) + D.coarse x)| ≤ 3 / 2 / (T * m) := by
    obtain ⟨r, hr, hra, hrb⟩ := exists_unit_interval hm hw0 hw1
    have hsum := sum_stair (fun i => A (t * m + i)) hr hra hrb
    rw [← Fin.sum_univ_eq_sum_range (fun i => (A (t * m + (i + 1)) - A (t * m + i)) *
      stair (m * y - i))] at hsum
    have hPsum : ∑ i, P i = A ((t + 1) * m) - A (t * m) := by
      simp only [hPA]
      rw [Fin.sum_univ_eq_sum_range (fun i => A (t * m + (i + 1)) - A (t * m + i)),
        sum_range_sub (fun i => A (t * m + i))]
      rw [add_zero, add_one_mul]
    have hk : t * m + r < T * m := by
      calc t * m + r < t * m + m := by omega
        _ = (t + 1) * m := by ring
        _ ≤ T * m := Nat.mul_le_mul_right m ht
    have hmy : (m : ℝ) * y = ((T * m : ℕ) : ℝ) * x - ((t * m : ℕ) : ℝ) := by
      rw [hy]; push_cast; ring
    have hi := gridFloor_interpolation hf hk (x := x)
      (by push_cast at hmy ⊢; linarith) (by push_cast at hmy ⊢; linarith)
    have e : f x - (1 / (T * m : ℝ) * bump P (m * y) + D.coarse x) =
        (((T * m : ℕ) : ℝ) * f x - (A (t * m + r) + (A (t * m + r + 1) - A (t * m + r)) *
          (((T * m : ℕ) : ℝ) * x - ((t * m + r : ℕ) : ℝ)))) / (T * m) := by
      have hb : bump P (m * y) = A (t * m + r) - A (t * m) +
          (A (t * m + r + 1) - A (t * m + r)) * (m * y - r) -
          (A ((t + 1) * m) - A (t * m)) * y := by
        rw [bump, hPsum, relu_of_nonneg hw0]
        simp only [hPA]
        rw [hsum]
        simp only [add_zero, ← add_assoc]
        field_simp
      rw [hb, hcoarse, hmy]
      push_cast
      field_simp
      ring
    rw [e, abs_div, abs_of_pos hN']
    exact div_le_div_of_nonneg_right hi hN'.le
  -- the error of the gate
  have hgated : |relu (D.fine x + 2 * D.gate x - 1) - relu (2 * D.gate x - 1) -
      1 / (T * m : ℝ) * bump P (m * y)| ≤ 1 / 2 / (T * m) := by
    obtain ⟨h, h'⟩ := hbump _ hw0 hw1
    rcases le_total y (1 - D.δ) with hc | hc
    · have huy : u = y := sawTooth_eq hδ hy0 hc
      rw [huy] at hfine
      rw [← hfine] at h h' ⊢
      by_cases hmid : D.δ ≤ y ∧ y ≤ 1 - 2 * D.δ
      · rw [hgate, plateau_eq_one hδ hmid.1 hmid.2, gate_open hfine1, sub_self, abs_zero]
        positivity
      · refine (gate_error _ _).trans ?_
        rcases not_and_or.mp hmid with hc' | hc'
        · exact h.trans (div_le_div_of_nonneg_right (by nlinarith) hN'.le)
        · exact h'.trans (div_le_div_of_nonneg_right (by nlinarith) hN'.le)
    · rw [hgate, plateau_of_le hδ hδ' hc, gate_closed hfine1, zero_sub, abs_neg]
      exact h'.trans (div_le_div_of_nonneg_right (by nlinarith) hN'.le)
  rw [hnet]
  calc _ = |(f x - (1 / (T * m : ℝ) * bump P (m * y) + D.coarse x)) -
        (relu (D.fine x + 2 * D.gate x - 1) - relu (2 * D.gate x - 1) -
          1 / (T * m : ℝ) * bump P (m * y))| := by congr 1; ring
    _ ≤ 3 / 2 / (T * m) + 1 / 2 / (T * m) := (abs_sub _ _).trans (add_le_add hinterp hgated)
    _ = 2 / (T * m) := by ring

end Approximation

/-- **Networks adapted to the function save a logarithm** ([Yar17], Theorem 2). There is a constant
`C` such that for every `ε ∈ (0, 1/2)` every function on `[0, 1]` that is bounded by `1` and
`1`-Lipschitz is within `ε` of a ReLU network with four hidden layers, at most
`C / (ε log (1 / ε))` hidden units, and at most as many nonzero weights and biases. Consecutive
layers only are connected; which weights are nonzero depends on the function. -/
theorem adaptive_lipschitz_approx :
    ∃ C : ℝ, 0 < C ∧ ∀ ε : ℝ, 0 < ε → ε < 1 / 2 → ∀ f : ℝ → ℝ, IsUnitLipschitz f →
      ∃ net : IndexedMLP 1 1 4,
        (net.hiddenUnits : ℝ) ≤ C / (ε * Real.log (1 / ε)) ∧
        (net.nonzeroParameters : ℝ) ≤ C / (ε * Real.log (1 / ε)) ∧
        ∀ x ∈ Set.Icc (0 : ℝ) 1, |f x - net.eval relu (fun _ => x) 0| ≤ ε := by
  refine ⟨1000, by norm_num, fun ε hε hε2 f hf => ?_⟩
  set L := Real.log (1 / ε) with hL
  have hlog3 : 1 < Real.log 3 := by
    rw [Real.lt_log_iff_exp_lt (by norm_num)]; exact Real.exp_one_lt_three
  have hlog3' : Real.log 3 ≤ 2 := by
    linarith [Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 3)]
  have hL0 : 0 < L := Real.log_pos (by rw [lt_div_iff₀ hε]; linarith)
  have hexp : Real.exp (L / 2) * Real.exp (L / 2) = 1 / ε := by
    rw [← Real.exp_add, add_halves, hL, Real.exp_log (by positivity)]
  set E := Real.exp (L / 2) with hE
  have hE1 : 1 + L / 2 + (L / 2) ^ 2 / 2 ≤ E := Real.quadratic_le_exp_of_nonneg (by positivity)
  let m : ℕ := ⌈L / (2 * Real.log 3)⌉₊
  have hm : 0 < m := Nat.ceil_pos.mpr (by positivity)
  have hm' : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hml : L / (2 * Real.log 3) ≤ m := Nat.le_ceil _
  have hmu : (m : ℝ) < L / (2 * Real.log 3) + 1 := Nat.ceil_lt_add_one (by positivity)
  have hm4 : L ≤ 4 * m := by
    rw [div_le_iff₀ (by positivity)] at hml; nlinarith
  have hmL : (m : ℝ) ≤ L / 2 + 1 := by
    refine hmu.le.trans (add_le_add (div_le_div_of_nonneg_left hL0.le (by norm_num) ?_) le_rfl)
    linarith
  have h3m : (3 : ℝ) ^ m ≤ 3 * E := by
    rw [← Real.rpow_natCast, Real.rpow_def_of_pos (by norm_num), hE,
      ← Real.exp_log (by norm_num : (0 : ℝ) < 3), ← Real.exp_add, Real.log_exp]
    refine Real.exp_le_exp.mpr ?_
    have := mul_le_mul_of_nonneg_left hmu.le (by linarith : (0 : ℝ) ≤ Real.log 3)
    have e : Real.log 3 * (L / (2 * Real.log 3) + 1) = Real.log 3 + L / 2 := by field_simp; ring
    linarith
  let T : ℕ := ⌈2 / (m * ε)⌉₊
  have hT : 0 < T := Nat.ceil_pos.mpr (by positivity)
  have hTl : 2 / (m * ε) ≤ T := Nat.le_ceil _
  have hTu : (T : ℝ) < 2 / (m * ε) + 1 := Nat.ceil_lt_add_one (by positivity)
  have hT' : (0 : ℝ) < T := Nat.cast_pos.mpr hT
  -- all counts in units of `B = 1 / (ε L)`
  set B := 1 / (ε * L) with hB
  have hB0 : 0 < B := by positivity
  have hBE : B * L = E * E := by rw [hexp, hB]; field_simp
  have hL2 : L ≤ 2 * E := by nlinarith [sq_nonneg L]
  have hLL : L * L ≤ 8 * E := by nlinarith
  have hB1 : 1 ≤ B := by
    have h1 : 1 + L / 2 ≤ E := by nlinarith [sq_nonneg L]
    have : 1 * L ≤ B * L := by rw [hBE]; nlinarith
    exact le_of_mul_le_mul_right this hL0
  have hTB : (T : ℝ) ≤ 9 * B := by
    have : 2 / (m * ε) ≤ 8 * B := by
      rw [hB, mul_one_div, div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith [mul_le_mul_of_nonneg_left hm4 hε.le]
    linarith
  have hmB : (3 : ℝ) ^ m * (m + 1) ≤ 24 * B := by
    have h1 : (3 : ℝ) ^ m * (m + 1) ≤ 3 * E * (L / 2 + 2) :=
      mul_le_mul h3m (by linarith) (by positivity) (by positivity)
    refine h1.trans (le_of_mul_le_mul_right ?_ hL0)
    have : 24 * B * L = 24 * (E * E) := by rw [mul_assoc, hBE]
    rw [this]
    have h2 : (L / 2 + 2) * L ≤ 8 * E := by nlinarith
    have hE0 : 0 < E := Real.exp_pos _
    nlinarith [mul_le_mul_of_nonneg_left h2 hE0.le]
  have h3B : (3 : ℝ) ^ m ≤ 24 * B := by
    refine le_trans ?_ hmB
    nlinarith [pow_pos (by norm_num : (0 : ℝ) < 3) m]
  have hC : 1000 / (ε * L) = 1000 * B := by rw [hB]; ring
  rw [hC]
  refine ⟨(cacheData f T m).net, ?_, ?_, fun x hx => ?_⟩
  · rw [CacheData.net_hiddenUnits]
    push_cast
    linarith
  · have h : ((cacheData f T m).net.nonzeroParameters : ℝ) ≤
        25 * T + 3 * (3 ^ m * (m + 1)) + 3 ^ m + 17 := by
      exact_mod_cast (cacheData f T m).net_nonzeroParameters
    linarith
  · refine (cacheData_net_error hf hT hm hx).trans ?_
    rw [div_le_iff₀ (by positivity)] at hTl ⊢
    linarith

end FNN
end RigorousNN
