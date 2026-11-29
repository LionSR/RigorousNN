/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SoftmaxMargin
public import Mathlib.Analysis.Asymptotics.SpecificAsymptotics
public import Mathlib.Algebra.BigOperators.Option
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Data.Fintype.Option
public import Mathlib.RingTheory.Localization.FractionRing
public import Mathlib.RingTheory.Algebraic.LinearIndependent
public import Mathlib.NumberTheory.Transcendental.Liouville.LiouvilleNumber
public import Mathlib.RingTheory.Algebraic.Integral
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-!
# A scalar position-free causal representation of all finite binary words

Give the beginning token a fixed positive transcendental mass and every ordinary
token unit mass. The first head reads the beginning-token indicator on each
causal prefix. A shared ReLU gate multiplies the resulting value by one or two
according to the visible bit. The second head averages uniformly. The scalar
output determines both the input length and every bit, under exact arithmetic.
Codes of long constant words tend to the empty-word code, ruling out a continuous
readout for arbitrary all-length tasks.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.PositionFreeEncoding

open Finset

/-- A single position-free attention layer at the last token. The latest
symbol determines a query per head, hence a weight for each source symbol.
The dimensions, BOS embedding and final pointwise readout are arbitrary. -/
noncomputable def oneLayer {H V : Type*}
    (mass : H → Option Bool → Option Bool → ℝ) (value : H → Option Bool → V → ℝ)
    (out : Option Bool → (H → V → ℝ) → ℝ) (w : List Bool) : ℝ :=
  let q := w.getLast?
  out q fun h v =>
    (mass h q none * value h none v +
      (w.map fun b => mass h q (some b) * value h (some b) v).sum) /
    (mass h q none + (w.map fun b => mass h q (some b)).sum)

/-- Even an unrestricted number of features and an arbitrary final readout
cannot recover the order of the past in one position-free attention layer. -/
theorem one_layer_not_injective {H V : Type*}
    (mass : H → Option Bool → Option Bool → ℝ) (value : H → Option Bool → V → ℝ)
    (out : Option Bool → (H → V → ℝ) → ℝ) :
    ¬ Function.Injective (oneLayer mass value out) := by
  intro h
  have he : oneLayer mass value out [false,true,false] =
      oneLayer mass value out [true,false,false] := by
    simp only [oneLayer, List.getLast?_cons_cons, List.getLast?_singleton, List.map_cons,
      List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    congr 1
    funext h v
    ring
  exact Bool.noConfusion (List.cons.inj (h he)).1

/-- BOS has logit `log α` and value one. The `j` ordinary tokens in the
visible prefix all have zero logit and value zero. -/
noncomputable def firstSoftmax (α : ℝ) (j : ℕ) : ℝ :=
  softmaxAverage (fun i : Option (Fin j) => if i.isNone then Real.log α else 0)
    fun i => if i.isNone then 1 else 0

/-- The same head as a scalar normalized linear kernel with query one, BOS
key `α`, all ordinary keys one, and the same value embeddings. -/
noncomputable def firstLinear (α : ℝ) (j : ℕ) : ℝ :=
  let K (i : Option (Fin j)) : ℝ := if i.isNone then α else 1
  (∑ i, K i * (if i.isNone then 1 else 0)) / ∑ i, K i

theorem firstSoftmax_eq (α : ℝ) (hα : 0 < α) (j : ℕ) :
    firstSoftmax α j = α / (α + j) := by
  simp [firstSoftmax, softmaxAverage, Fintype.sum_option, Real.exp_log hα]

theorem firstLinear_eq (α : ℝ) (j : ℕ) : firstLinear α j = α / (α + j) := by
  simp [firstLinear, Fintype.sum_option]

/-- One ReLU with the bit and BOS indicators as residual token features. -/
noncomputable def gate (token : Option Bool) (u : ℝ) : ℝ :=
  u + max (u + (if token == some true then 1 else 0) - 1) 0 -
    (if token.isNone then 1 else 0)

/-- Final scalar read from two position-free causal heads. At the ordinary
symbol indexed by `i`, the mask exposes BOS and `i+1` ordinary tokens. -/
noncomputable def read (first : ℕ → ℝ) (w : List Bool) : ℝ :=
  softmaxAverage (fun _ : Option (Fin w.length) => 0) fun i =>
    match i with
    | none => gate none (first 0)
    | some j => gate (some w[j]) (first (j.val + 1))

/-- A normalized linear second layer with scalar query and all keys one. -/
noncomputable def linearRead (first : ℕ → ℝ) (w : List Bool) : ℝ :=
  (∑ i : Option (Fin w.length), match i with
    | none => gate none (first 0)
    | some j => gate (some w[j]) (first (j.val + 1))) /
    (∑ _ : Option (Fin w.length), (1 : ℝ))

theorem linearRead_eq (first : ℕ → ℝ) : linearRead first = read first := by
  funext w
  simp [read, linearRead, softmaxAverage]

private theorem gate_some (b : Bool) (u : ℝ) (h₀ : 0 ≤ u) (h₁ : u ≤ 1) :
    gate (some b) u = (1 + b.toNat) * u := by
  cases b <;> simp [gate, max_eq_right (by linarith : u - 1 ≤ 0), max_eq_left h₀]
  ring

/-- Rational residue of each occupied position. Its nonzero support records
the word length, and its coefficient at that position records the bit. -/
noncomputable def residues (w : List Bool) : ℕ →₀ ℚ :=
  ∑ i : Fin w.length, Finsupp.single i.val
    ((1 + (w[i].toNat : ℚ)) / (w.length + 1))

private theorem residues_get (w : List Bool) (i : ℕ) :
    residues w i = if hi : i < w.length then
      (1 + (w[i].toNat : ℚ)) / (w.length + 1) else 0 := by
  classical
  simp only [residues, Finsupp.finsetSum_apply, Finsupp.single_apply]
  by_cases hi : i < w.length
  · rw [dite_eq_left hi, sum_eq_single (⟨i,hi⟩ : Fin w.length)]
    · simp
    · intro j _ hj
      simp [show j.val ≠ i from fun he => hj (Fin.ext he)]
    · simp
  · rw [dite_eq_right hi]
    apply sum_eq_zero
    intro j _
    simp [show j.val ≠ i by omega]

private theorem residues_ne_zero_iff (w : List Bool) (i : ℕ) :
    residues w i ≠ 0 ↔ i < w.length := by
  rw [residues_get]
  split_ifs with hi
  · simp only [hi, iff_true]
    positivity
  · simp [hi]

private theorem residues_injective : Function.Injective residues := by
  intro v w he
  have hs (i : ℕ) : i < v.length ↔ i < w.length := by
    rw [← residues_ne_zero_iff, ← residues_ne_zero_iff, he]
  have hlen : v.length = w.length := by
    have := hs v.length
    have := hs w.length
    omega
  apply List.ext_getElem hlen
  intro i hv hw
  have h := DFunLike.congr_fun he i
  rw [residues_get, residues_get, dite_eq_left hv, dite_eq_left hw, hlen,
    div_left_inj' (by positivity)] at h
  have hb : v[i].toNat = w[i].toNat := by exact_mod_cast (add_left_cancel h)
  cases h₁ : v[i] <;> cases h₂ : w[i] <;> simp_all

private noncomputable def basisFn (α : ℝ) (i : ℕ) : ℝ := (α + (i + 1 : ℕ))⁻¹

private theorem independent_basis {α : ℝ} (hα : Transcendental ℚ α) :
    LinearIndependent ℚ (basisFn α) := by
  let f (i : ℕ) : ℚ := -(i+1 : ℕ)
  have hf : Function.Injective f := by
    intro i j h
    simpa [f] using h
  have he : (fun a : ℚ => (α - algebraMap ℚ ℝ a)⁻¹) ∘ f = basisFn α := by
    funext i
    simp [f, basisFn]
    ring
  rw [← he]
  exact hα.linearIndependent_sub_inv.comp f hf

private theorem read_eq (α : ℝ) (hα : 0 < α) (w : List Bool) :
    read (fun j => α / (α+j)) w =
      α * Finsupp.linearCombination ℚ (basisFn α) (residues w) := by
  have hg (i : Fin w.length) : gate (some w[i]) (α / (α+(i.val+1 : ℕ))) =
      (1+(w[i].toNat : ℝ)) * (α / (α+(i.val+1 : ℕ))) := by
    apply gate_some
    · positivity
    · apply (div_le_one (by positivity)).mpr
      push_cast
      linarith [i.val.cast_nonneg (α := ℝ)]
  simp only [read, softmaxAverage, Fintype.sum_option, Real.exp_zero, one_mul, hg,
    Finset.sum_const, Finset.card_univ, Fintype.card_option, Fintype.card_fin, nsmul_eq_mul,
    mul_one,
    Nat.cast_zero, add_zero, div_self hα.ne', residues, map_sum, Finsupp.linearCombination_single]
  simp only [gate, Option.isNone, beq_iff_eq, reduceCtorEq, ↓reduceIte,
    sub_self, max_self, add_zero, zero_add]
  rw [Finset.sum_div, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  simp [basisFn, Algebra.smul_def]
  ring

/-- Closed form after the two heads and gate. -/
theorem read_sum (α : ℝ) (hα : 0 < α) (w : List Bool) :
    read (firstSoftmax α) w =
      (∑ i : Fin w.length, (1 + (w[i].toNat : ℝ)) * (α / (α + (i.val + 1 : ℕ)))) /
        (w.length + 1) := by
  rw [funext (firstSoftmax_eq α hα), read_eq α hα]
  simp only [residues, map_sum, Finsupp.linearCombination_single]
  rw [Finset.sum_div, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp [basisFn, Algebra.smul_def]
  ring

/-- An exact scalar final read identifies every finite word at once. Since
the uniform second head is also normalized linear attention with unit keys and
queries, either attention choice implements this same representation. -/
theorem read_injective {α : ℝ} (hpos : 0 < α) (ht : Transcendental ℚ α) :
    Function.Injective (read (firstSoftmax α)) ∧
      Function.Injective (linearRead (firstLinear α)) := by
  have h : Function.Injective (read (fun j => α / (α+j))) := by
    intro v w he
    rw [read_eq α hpos v, read_eq α hpos w, mul_right_inj' hpos.ne'] at he
    apply residues_injective
    exact (linearIndependent_iff_injective_finsuppLinearCombination.mp (independent_basis ht)) he
  constructor
  · simpa only [funext (firstSoftmax_eq α hpos)] using h
  · simpa only [linearRead_eq, funext (firstLinear_eq α)] using h

/-- A single explicitly defined BOS mass works simultaneously for all word
lengths. This real has a finite description by a convergent factorial series. -/
theorem liouville_read_injective :
    Function.Injective (read (firstSoftmax (liouvilleNumber 2))) ∧
      Function.Injective (linearRead (firstLinear (liouvilleNumber 2))) := by
  apply read_injective
  · rw [← LiouvilleNumber.partialSum_add_remainder (by norm_num : (1:ℝ) < 2) 0]
    have := LiouvilleNumber.remainder_pos (by norm_num : (1:ℝ) < 2) 0
    simp [LiouvilleNumber.partialSum]
    linarith
  · let : Algebra.IsAlgebraic ℤ ℚ := IsLocalization.isAlgebraic ℚ (nonZeroDivisors ℤ)
    exact (transcendental_liouvilleNumber (by decide : 2 ≤ 2)).extendScalars ℚ

open Filter Topology

/-- Even on a fixed repeated symbol, positive position information in the
BOS fraction vanishes in the long-context limit. -/
theorem repeated_false_tends_zero {α : ℝ} (hα : 0 < α) :
    Tendsto (fun n => read (firstSoftmax α) (List.replicate n false)) atTop (𝓝 0) := by
  let a (j : ℕ) : ℝ := α / (α+(j+1 : ℕ))
  have ha : Tendsto a atTop (𝓝 0) := by
    apply tendsto_const_nhds.div_atTop
    apply tendsto_atTop_add_const_left
    exact (tendsto_natCast_atTop_atTop (R := ℝ)).comp (tendsto_add_atTop_nat 1)
  have hmean := ha.cesaro
  apply squeeze_zero (g := fun n : ℕ => (n : ℝ)⁻¹ * ∑ j ∈ range n, a j)
  · intro n
    rw [read_sum α hα]
    positivity
  · intro n
    have hsum : (∑ i : Fin (List.replicate n false).length,
        (1 + ((List.replicate n false)[i].toNat : ℝ)) * (α / (α + (i.val + 1 : ℕ)))) =
          ∑ i : Fin n, a i.val := by
      calc
        _ = ∑ i : Fin (List.replicate n false).length, a i.val := by
          apply sum_congr rfl
          intro i _
          have hv : (List.replicate n false)[i] = false := List.getElem_replicate ..
          simp [hv, a]
        _ = _ := by rw [Fin.sum_univ_eq_sum_range a, Fin.sum_univ_eq_sum_range a]; simp
    rw [read_sum α hα, hsum, List.length_replicate, ← Fin.sum_univ_eq_sum_range]
    by_cases hn : n = 0
    · simp [hn]
    · have hp : (0 : ℝ) < n := by exact_mod_cast Nat.pos_of_ne_zero hn
      change (∑ j : Fin n, a j) / (n+1) ≤ (n : ℝ)⁻¹ * ∑ j : Fin n, a j
      rw [mul_comm (n : ℝ)⁻¹, ← div_eq_mul_inv]
      apply div_le_div_of_nonneg_left _ hp (by linarith)
      exact sum_nonneg fun j _ => by dsimp [a]; positivity
  · exact hmean

/-- The exact all-length injective representation admits no continuous scalar
readout that is one on the empty word and zero on all nonempty words. -/
theorem no_continuous_empty_readout {α : ℝ} (hα : 0 < α) (D : ℝ → ℝ) (hD : Continuous D) :
    ¬ ∀ w : List Bool, D (read (firstSoftmax α) w) = if w.isEmpty then 1 else 0 := by
  intro hd
  have he : D 0 = 1 := by simpa [read_sum α hα] using hd []
  have ht := (hD.continuousAt.tendsto.comp (repeated_false_tends_zero hα))
  have ht' : Tendsto (D ∘ fun n => read (firstSoftmax α) (List.replicate n false))
      atTop (𝓝 0) := by
    apply tendsto_const_nhds.congr'
    filter_upwards [eventually_gt_atTop 0] with n hn
    simp [Function.comp_apply, hd, hn.ne']
  exact zero_ne_one ((tendsto_nhds_unique ht' ht).trans he)

end RigorousNN.Autoregressive.PositionFreeEncoding
