/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Artanh
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Data.Fintype.BigOperators

/-!
# Decimation of the Ising chain as hidden-layer marginalization

This file formalizes the exactly solvable instance of the correspondence between deep
learning and the renormalization group of Mehta and Schwab, *An exact mapping between the
variational renormalization group and deep learning* (arXiv:1410.3831): real-space
decimation of the one-dimensional Ising model is the marginalization of the hidden layer of
a restricted Boltzmann machine, and stacking layers iterates the renormalization-group flow.

Spins take the values `±1` and are encoded as `Bool` through `spin` (`true ↦ 1`,
`false ↦ -1`). A hidden spin `h` coupled with weight `K` to two visible spins `s, s'`
contributes the Boltzmann factor `exp (K h (s + s'))`, and

`∑_{h = ±1} exp (K h (s + s')) = 2 cosh (K (s + s')) = A(K) exp (K'(K) s s')`,

with `K'(K) = (1/2) log cosh (2K)` (`renormCoupling`) and `A(K) = 2 √(cosh (2K))`
(`renormAmplitude`). This is the decimation step of the real-space renormalization group
for the Ising chain. In the variable `tanh K` the flow is the squaring map
`tanh K' = (tanh K)²`, so that `L` stacked layers give `tanh K_L = (tanh K) ^ (2 ^ L)`:
every finite coupling flows to the disordered fixed point `K = 0`, and the correlation
length `ξ(K) = -1 / log (tanh K)` is halved by each layer.

## Main definitions

* `spin`, `renormCoupling`, `renormAmplitude` — the spin encoding and the decimation map.
* `corrLength` — the correlation length `ξ(K) = -1 / log (tanh K)`.
* `ringNext`, `ringPartition` — the periodic ring and its zero-field partition function.
* `renormCouplingField`, `renormFieldShift`, `renormAmplitudeField` — the decimation map
  when the decimated spins carry a magnetic field (a bias on the hidden units).

## Main results

* `sum_hidden_eq_renorm` — the single-bond identity above.
* `tanh_renormCoupling`, `renormCoupling_nonneg`, `renormCoupling_lt_abs` — the flow
  `tanh K' = (tanh K)²`, with `0 ≤ K' < |K|` for `K ≠ 0`.
* `tanh_iterate_renormCoupling`, `tendsto_iterate_renormCoupling` — the depth-`L` flow
  `tanh K_L = (tanh K) ^ (2 ^ L)` and its limit `K_L → 0`.
* `corrLength_renormCoupling`, `corrLength_iterate_renormCoupling` — `ξ(K') = ξ(K) / 2`
  and `ξ(K_L) = ξ(K) / 2 ^ L`.
* `sum_hidden_layer`, `sum_hidden_layer_inhomogeneous` — the visible marginal of a spin
  RBM in which every hidden unit is coupled to two visible spins is an Ising model with
  one bond per hidden unit, at the renormalized coupling (the decoration transformation).
* `chain_decimation`, `ring_decimation` — the open chain with `2n + 1` sites and the
  periodic ring with `2n` sites.
* `ringPartition_two_mul`, `ringPartition_two_pow_mul` — the partition-function recursion
  `Z_{2n}(K) = A(K) ^ n Z_n(K'(K))` and its `L`-fold iterate.
* `sum_hidden_field_eq_renorm`, `sum_hidden_layer_field`, `chain_decimation_field` — the
  same statements with a magnetic field on the decimated spins.

## References

* P. Mehta, D. J. Schwab, *An exact mapping between the variational renormalization group
  and deep learning*, arXiv:1410.3831 (2014).
* D. R. Nelson, M. E. Fisher, *Soluble renormalization groups and scaling fields for
  low-dimensional Ising systems*, Ann. Phys. 91 (1975), 226–274, for the decimation of
  the Ising chain.
-/

open Finset Filter Topology

namespace RigorousNN.RBM.Renormalization

/-! ### Spins and the decimation map -/

/-- The sign of a spin: `true ↦ 1`, `false ↦ -1`. -/
def spin (b : Bool) : ℝ := if b then 1 else -1

/-- The spin `true` has sign `1`. -/
@[simp] lemma spin_true : spin true = 1 := rfl

/-- The spin `false` has sign `-1`. -/
@[simp] lemma spin_false : spin false = -1 := rfl

/-- A spin squares to one. -/
lemma spin_mul_self (b : Bool) : spin b * spin b = 1 := by
  cases b <;> simp

/-- The renormalized coupling `K' = (1/2) log cosh (2K)` produced by summing over one
spin coupled with strength `K` to two neighbours. -/
noncomputable def renormCoupling (K : ℝ) : ℝ := 1 / 2 * Real.log (Real.cosh (2 * K))

/-- The amplitude `A = 2 √(cosh (2K))` produced by summing over one spin coupled with
strength `K` to two neighbours. -/
noncomputable def renormAmplitude (K : ℝ) : ℝ := 2 * Real.sqrt (Real.cosh (2 * K))

/-- `exp K' = √(cosh (2K))`. -/
lemma exp_renormCoupling (K : ℝ) :
    Real.exp (renormCoupling K) = Real.sqrt (Real.cosh (2 * K)) := by
  rw [renormCoupling, show 1 / 2 * Real.log (Real.cosh (2 * K)) =
    Real.log (Real.cosh (2 * K)) / 2 by ring, Real.exp_half,
    Real.exp_log (Real.cosh_pos _)]

/-- The amplitude is positive. -/
lemma renormAmplitude_pos (K : ℝ) : 0 < renormAmplitude K :=
  mul_pos two_pos (Real.sqrt_pos.2 (Real.cosh_pos _))

/-! ### One hidden unit between two visible spins -/

/-- Summing over a hidden spin `h` coupled with weight `K` to two visible spins gives
`2 cosh (K (s + s'))`. -/
theorem sum_hidden_eq_two_cosh (K : ℝ) (s s' : Bool) :
    ∑ h : Bool, Real.exp (K * spin h * (spin s + spin s')) =
      2 * Real.cosh (K * (spin s + spin s')) := by
  rw [Fintype.sum_bool, Real.cosh_eq]
  simp only [spin_true, spin_false]
  ring_nf

/-- **Single-bond decimation.** `2 cosh (K (s + s')) = A(K) exp (K'(K) s s')` for spins
`s, s' = ±1`. -/
theorem two_cosh_eq_renorm (K : ℝ) (s s' : Bool) :
    2 * Real.cosh (K * (spin s + spin s')) =
      renormAmplitude K * Real.exp (renormCoupling K * spin s * spin s') := by
  have hc : 0 < Real.cosh (2 * K) := Real.cosh_pos _
  have hsq : Real.sqrt (Real.cosh (2 * K)) * Real.sqrt (Real.cosh (2 * K)) =
      Real.cosh (2 * K) := Real.mul_self_sqrt hc.le
  have hne : Real.sqrt (Real.cosh (2 * K)) ≠ 0 := (Real.sqrt_pos.2 hc).ne'
  cases s <;> cases s' <;>
    simp only [spin_true, spin_false, renormAmplitude, mul_neg, mul_one, neg_neg,
      Real.exp_neg, exp_renormCoupling]
  · rw [show K * (-1 + -1) = -(2 * K) by ring, Real.cosh_neg, mul_assoc, hsq]
  · rw [show K * (-1 + 1) = 0 by ring, Real.cosh_zero]
    field_simp
  · rw [show K * (1 + -1) = 0 by ring, Real.cosh_zero]
    field_simp
  · rw [show K * (1 + 1) = 2 * K by ring, mul_assoc, hsq]

/-- **Hidden-unit marginalization equals decimation.** A hidden spin `h` coupled with
weight `K` to two visible spins `s, s'` induces, after summation over `h`, the Ising
bond `A(K) exp (K'(K) s s')`. -/
theorem sum_hidden_eq_renorm (K : ℝ) (s s' : Bool) :
    ∑ h : Bool, Real.exp (K * spin h * (spin s + spin s')) =
      renormAmplitude K * Real.exp (renormCoupling K * spin s * spin s') :=
  (sum_hidden_eq_two_cosh K s s').trans (two_cosh_eq_renorm K s s')

/-! ### The flow of the coupling -/

/-- The renormalized coupling is nonnegative. -/
theorem renormCoupling_nonneg (K : ℝ) : 0 ≤ renormCoupling K :=
  mul_nonneg (by norm_num) (Real.log_nonneg (Real.one_le_cosh _))

/-- The zero coupling is a fixed point of the flow. -/
@[simp] theorem renormCoupling_zero : renormCoupling 0 = 0 := by
  simp [renormCoupling]

/-- The flow is even in the coupling. -/
theorem renormCoupling_neg (K : ℝ) : renormCoupling (-K) = renormCoupling K := by
  simp [renormCoupling]

/-- **Flow in the `tanh` variable.** `tanh K' = (tanh K)²`. -/
theorem tanh_renormCoupling (K : ℝ) :
    Real.tanh (renormCoupling K) = Real.tanh K ^ 2 := by
  have hc : 0 < Real.cosh (2 * K) := Real.cosh_pos _
  have hK : 0 < Real.cosh K := Real.cosh_pos K
  have hs : 0 < Real.sqrt (Real.cosh (2 * K)) := Real.sqrt_pos.2 hc
  have hsq : Real.sqrt (Real.cosh (2 * K)) ^ 2 = Real.cosh (2 * K) := Real.sq_sqrt hc.le
  rw [Real.tanh_eq_sinh_div_cosh, Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq,
    Real.exp_neg, exp_renormCoupling, div_pow]
  have h2 : Real.cosh (2 * K) = Real.cosh K ^ 2 + Real.sinh K ^ 2 := by
    rw [Real.cosh_two_mul]
  have h1 : Real.cosh K ^ 2 - Real.sinh K ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq K
  rw [div_eq_div_iff (by positivity) (by positivity)]
  field_simp
  rw [hsq, h2]
  linear_combination (Real.sinh K ^ 2 + Real.cosh K ^ 2) * h1

/-- For a nonzero coupling the renormalized coupling is strictly smaller in absolute
value: the flow moves towards the trivial fixed point `K = 0`. -/
theorem renormCoupling_lt_abs {K : ℝ} (hK : K ≠ 0) : renormCoupling K < |K| := by
  have hpos : 0 < |K| := abs_pos.2 hK
  have hcosh : Real.cosh (2 * K) < Real.exp (2 * |K|) := by
    rw [← Real.cosh_abs, abs_mul, abs_two, Real.cosh_eq]
    have : Real.exp (-(2 * |K|)) < Real.exp (2 * |K|) := Real.exp_lt_exp.2 (by linarith)
    linarith
  have hlog : Real.log (Real.cosh (2 * K)) < 2 * |K| := by
    rw [Real.log_lt_iff_lt_exp (Real.cosh_pos _)]
    exact hcosh
  rw [renormCoupling]
  linarith

/-- For a nonzero coupling, `|K'| < |K|`. -/
theorem abs_renormCoupling_lt_abs {K : ℝ} (hK : K ≠ 0) : |renormCoupling K| < |K| := by
  rw [abs_of_nonneg (renormCoupling_nonneg K)]
  exact renormCoupling_lt_abs hK

/-- The renormalized coupling never exceeds the absolute value of the coupling. -/
theorem renormCoupling_le_abs (K : ℝ) : renormCoupling K ≤ |K| := by
  rcases eq_or_ne K 0 with rfl | hK
  · simp
  · exact (renormCoupling_lt_abs hK).le

/-- A nonzero coupling renormalizes to a strictly positive coupling. -/
theorem renormCoupling_pos {K : ℝ} (hK : K ≠ 0) : 0 < renormCoupling K :=
  mul_pos (by norm_num) (Real.log_pos (Real.one_lt_cosh.2 (mul_ne_zero two_ne_zero hK)))

/-! ### Deep stacks: the iterated flow -/

/-- **Depth-`L` flow.** After `L` decimation steps, `tanh K_L = (tanh K) ^ (2 ^ L)`. -/
theorem tanh_iterate_renormCoupling (L : ℕ) (K : ℝ) :
    Real.tanh (renormCoupling^[L] K) = Real.tanh K ^ 2 ^ L := by
  induction L with
  | zero => simp
  | succ L ih =>
    rw [Function.iterate_succ_apply', tanh_renormCoupling, ih, ← pow_mul, pow_succ]

/-- After at least one decimation step the coupling is nonnegative. -/
theorem iterate_renormCoupling_nonneg {L : ℕ} (hL : L ≠ 0) (K : ℝ) :
    0 ≤ renormCoupling^[L] K := by
  obtain ⟨L, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hL
  rw [Function.iterate_succ_apply']
  exact renormCoupling_nonneg _

/-- A nonzero coupling stays nonzero along the flow: the fixed point `K = 0` is not
reached in finitely many steps. -/
theorem iterate_renormCoupling_ne_zero {K : ℝ} (hK : K ≠ 0) (L : ℕ) :
    renormCoupling^[L] K ≠ 0 := by
  induction L with
  | zero => simpa using hK
  | succ L ih =>
    rw [Function.iterate_succ_apply']
    exact (renormCoupling_pos ih).ne'

/-- After at least one decimation step a nonzero coupling is strictly positive. -/
theorem iterate_renormCoupling_pos {K : ℝ} (hK : K ≠ 0) {L : ℕ} (hL : L ≠ 0) :
    0 < renormCoupling^[L] K :=
  lt_of_le_of_ne (iterate_renormCoupling_nonneg hL K) (iterate_renormCoupling_ne_zero hK L).symm

/-- Each decimation step strictly decreases the absolute value of a nonzero coupling. -/
theorem iterate_renormCoupling_succ_lt {K : ℝ} (hK : K ≠ 0) (L : ℕ) :
    renormCoupling^[L + 1] K < |renormCoupling^[L] K| := by
  rw [Function.iterate_succ_apply']
  exact renormCoupling_lt_abs (iterate_renormCoupling_ne_zero hK L)

/-- The iterated coupling never exceeds the absolute value of the initial coupling. -/
theorem iterate_renormCoupling_le_abs (L : ℕ) (K : ℝ) : renormCoupling^[L] K ≤ |K| := by
  induction L with
  | zero => simpa using le_abs_self K
  | succ L ih =>
    rw [Function.iterate_succ_apply']
    rcases Nat.eq_zero_or_pos L with rfl | hL
    · simpa using renormCoupling_le_abs K
    · exact (renormCoupling_le_abs _).trans
        ((abs_of_nonneg (iterate_renormCoupling_nonneg hL.ne' K)).le.trans ih)

/-- Along the flow, `tanh K_L → 0` for every finite coupling `K`. -/
theorem tendsto_tanh_iterate_renormCoupling (K : ℝ) :
    Tendsto (fun L : ℕ => Real.tanh (renormCoupling^[L] K)) atTop (𝓝 0) := by
  simp only [tanh_iterate_renormCoupling]
  exact (tendsto_pow_atTop_nhds_zero_of_abs_lt_one (Real.abs_tanh_lt_one K)).comp
    (tendsto_pow_atTop_atTop_of_one_lt one_lt_two)

/-- **Every finite coupling flows to the disordered fixed point.** `K_L → 0` as the
number `L` of decimation steps tends to infinity. -/
theorem tendsto_iterate_renormCoupling (K : ℝ) :
    Tendsto (fun L : ℕ => renormCoupling^[L] K) atTop (𝓝 0) := by
  have hcont : ContinuousAt Real.artanh 0 := by
    unfold Real.artanh
    fun_prop (disch := norm_num)
  have h := hcont.tendsto.comp (tendsto_tanh_iterate_renormCoupling K)
  simpa [Function.comp_def, Real.artanh_tanh, Real.artanh_zero] using h

/-! ### Correlation length -/

/-- The correlation length `ξ(K) = -1 / log (tanh K)` of the Ising chain at coupling
`K > 0`, in units of the lattice spacing. -/
noncomputable def corrLength (K : ℝ) : ℝ := -1 / Real.log (Real.tanh K)

/-- For a ferromagnetic coupling `K > 0`, `0 < tanh K < 1`. -/
lemma tanh_mem_Ioo {K : ℝ} (hK : 0 < K) : Real.tanh K ∈ Set.Ioo (0 : ℝ) 1 := by
  refine ⟨?_, Real.tanh_lt_one K⟩
  rw [Real.tanh_eq_sinh_div_cosh]
  exact div_pos (Real.sinh_pos_iff.2 hK) (Real.cosh_pos K)

/-- The correlation length of a ferromagnetic chain is positive. -/
theorem corrLength_pos {K : ℝ} (hK : 0 < K) : 0 < corrLength K := by
  obtain ⟨h0, h1⟩ := tanh_mem_Ioo hK
  rw [corrLength, neg_div, neg_pos]
  exact div_neg_of_pos_of_neg one_pos (Real.log_neg h0 h1)

/-- The correlation length is the decay length of `(tanh K) ^ r`, the two-point function
of the infinite chain at distance `r`: `(tanh K) ^ r = exp (-r / ξ(K))`. -/
theorem tanh_pow_eq_exp_neg_div_corrLength {K : ℝ} (hK : 0 < K) (r : ℕ) :
    Real.tanh K ^ r = Real.exp (-(r : ℝ) / corrLength K) := by
  obtain ⟨h0, h1⟩ := tanh_mem_Ioo hK
  have hlog : Real.log (Real.tanh K) ≠ 0 := (Real.log_neg h0 h1).ne
  rw [corrLength, show -(r : ℝ) / (-1 / Real.log (Real.tanh K)) =
    r * Real.log (Real.tanh K) by field_simp, ← Real.log_pow, Real.exp_log (pow_pos h0 r)]

/-- **The correlation length halves under decimation.** `ξ(K') = ξ(K) / 2`. The identity
holds for every real `K` with the convention `x / 0 = 0`. -/
theorem corrLength_renormCoupling (K : ℝ) :
    corrLength (renormCoupling K) = corrLength K / 2 := by
  rw [corrLength, corrLength, tanh_renormCoupling, Real.log_pow]
  push_cast
  rw [div_div, mul_comm]

/-- After `L` decimation steps the correlation length is divided by `2 ^ L`. -/
theorem corrLength_iterate_renormCoupling (L : ℕ) (K : ℝ) :
    corrLength (renormCoupling^[L] K) = corrLength K / 2 ^ L := by
  induction L with
  | zero => simp
  | succ L ih =>
    rw [Function.iterate_succ_apply', corrLength_renormCoupling, ih, div_div, pow_succ]

/-! ### Marginalizing a layer of hidden units -/

section Decoration

variable {V ι : Type*} [Fintype ι] [DecidableEq ι]

/-- **Marginal of a nearest-neighbour spin RBM, inhomogeneous couplings.** Hidden unit
`i` is coupled with weight `K i` to the two visible spins `s (a i)` and `s (b i)`.
Summing over all hidden configurations gives the Ising model on the graph with one bond
`{a i, b i}` of strength `K'(K i)` for each hidden unit. -/
theorem sum_hidden_layer_inhomogeneous (K : ι → ℝ) (a b : ι → V) (s : V → Bool) :
    ∑ h : ι → Bool, Real.exp (∑ i, K i * spin (h i) * (spin (s (a i)) + spin (s (b i)))) =
      (∏ i, renormAmplitude (K i)) *
        Real.exp (∑ i, renormCoupling (K i) * spin (s (a i)) * spin (s (b i))) := by
  calc ∑ h : ι → Bool, Real.exp (∑ i, K i * spin (h i) * (spin (s (a i)) + spin (s (b i))))
      = ∑ h : ι → Bool, ∏ i,
          Real.exp (K i * spin (h i) * (spin (s (a i)) + spin (s (b i)))) := by
        simp only [Real.exp_sum]
    _ = ∏ i, ∑ x : Bool, Real.exp (K i * spin x * (spin (s (a i)) + spin (s (b i)))) :=
        (Fintype.prod_sum fun i (x : Bool) =>
          Real.exp (K i * spin x * (spin (s (a i)) + spin (s (b i))))).symm
    _ = ∏ i, renormAmplitude (K i) *
          Real.exp (renormCoupling (K i) * spin (s (a i)) * spin (s (b i))) := by
        simp only [sum_hidden_eq_renorm]
    _ = _ := by rw [Finset.prod_mul_distrib, Real.exp_sum]

/-- **Marginal of a nearest-neighbour spin RBM.** Hidden unit `i` is coupled with weight
`K` to the two visible spins `s (a i)` and `s (b i)`. Summing over all hidden
configurations gives `A(K) ^ #ι` times the Ising weight at the renormalized coupling
`K'(K)` on the graph with one bond `{a i, b i}` for each hidden unit. -/
theorem sum_hidden_layer (K : ℝ) (a b : ι → V) (s : V → Bool) :
    ∑ h : ι → Bool, Real.exp (K * ∑ i, spin (h i) * (spin (s (a i)) + spin (s (b i)))) =
      renormAmplitude K ^ Fintype.card ι *
        Real.exp (renormCoupling K * ∑ i, spin (s (a i)) * spin (s (b i))) := by
  have h := sum_hidden_layer_inhomogeneous (fun _ : ι => K) a b s
  simp only [Finset.prod_const, Finset.card_univ] at h
  simpa only [Finset.mul_sum, mul_assoc] using h

end Decoration

/-! ### The open chain -/

/-- **Chain decimation equals the RBM marginal.** For the open chain
`s₀, h₁, s₁, …, hₙ, sₙ` with nearest-neighbour coupling `K`, summing over the `n` spins
`h` on the odd sites gives the Ising chain on `s₀, …, sₙ` at coupling `K'(K)`, with
prefactor `A(K) ^ n`. -/
theorem chain_decimation (n : ℕ) (K : ℝ) (s : Fin (n + 1) → Bool) :
    ∑ h : Fin n → Bool,
        Real.exp (K * ∑ i : Fin n, spin (h i) * (spin (s i.castSucc) + spin (s i.succ))) =
      renormAmplitude K ^ n *
        Real.exp (renormCoupling K * ∑ i : Fin n, spin (s i.castSucc) * spin (s i.succ)) := by
  simpa using sum_hidden_layer K Fin.castSucc Fin.succ s

/-! ### The periodic ring -/

/-- The cyclic successor `i ↦ i + 1 mod n` on `Fin n`. -/
def ringNext {n : ℕ} (i : Fin n) : Fin n := ⟨(i + 1) % n, Nat.mod_lt _ i.pos⟩

/-- The underlying natural number of the cyclic successor. -/
@[simp] lemma ringNext_val {n : ℕ} (i : Fin n) : (ringNext i : ℕ) = (i + 1) % n := rfl

/-- On a nonempty ring the cyclic successor is addition of `1` in `Fin n`. -/
lemma ringNext_eq_add_one {n : ℕ} [NeZero n] (i : Fin n) : ringNext i = i + 1 := by
  ext
  simp [Fin.val_add]

/-- **Ring decimation equals the RBM marginal.** On the periodic ring with `2n` sites and
nearest-neighbour coupling `K`, the hidden spin `h i` sits between the visible spins
`s i` and `s (i + 1 mod n)`. Summing over the hidden spins gives the Ising ring on `n`
sites at coupling `K'(K)`, with prefactor `A(K) ^ n`. -/
theorem ring_decimation (n : ℕ) (K : ℝ) (s : Fin n → Bool) :
    ∑ h : Fin n → Bool,
        Real.exp (K * ∑ i : Fin n, spin (h i) * (spin (s i) + spin (s (ringNext i)))) =
      renormAmplitude K ^ n *
        Real.exp (renormCoupling K * ∑ i : Fin n, spin (s i) * spin (s (ringNext i))) := by
  simpa using sum_hidden_layer K id ringNext s

/-- The partition function of the Ising ring with `n` sites and nearest-neighbour
coupling `K` (zero field). -/
noncomputable def ringPartition (n : ℕ) (K : ℝ) : ℝ :=
  ∑ s : Fin n → Bool, Real.exp (K * ∑ i : Fin n, spin (s i) * spin (s (ringNext i)))

/-- The even site `2i` of the ring with `2n` sites. -/
def evenSite {n : ℕ} (i : Fin n) : Fin (2 * n) := ⟨2 * i, by omega⟩

/-- The odd site `2i + 1` of the ring with `2n` sites. -/
def oddSite {n : ℕ} (i : Fin n) : Fin (2 * n) := ⟨2 * i + 1, by omega⟩

/-- On the ring with `2n` sites, the successor of the even site `2i` is the odd site
`2i + 1`. -/
lemma ringNext_evenSite {n : ℕ} (i : Fin n) : ringNext (evenSite i) = oddSite i := by
  ext
  simp only [ringNext_val, evenSite, oddSite]
  exact Nat.mod_eq_of_lt (by omega)

/-- On the ring with `2n` sites, the successor of the odd site `2i + 1` is the even site
`2 (i + 1 mod n)`. -/
lemma ringNext_oddSite {n : ℕ} (i : Fin n) :
    ringNext (oddSite i) = evenSite (ringNext i) := by
  ext
  simp only [ringNext_val, evenSite, oddSite]
  rw [show 2 * (i : ℕ) + 1 + 1 = 2 * (i + 1) by ring, Nat.mul_mod_mul_left]

/-- The sites of the ring with `2n` sites, split into even and odd sites. -/
def evenOddEquiv (n : ℕ) : Fin n ⊕ Fin n ≃ Fin (2 * n) where
  toFun := Sum.elim evenSite oddSite
  invFun j := if (j : ℕ) % 2 = 0 then Sum.inl ⟨j / 2, by omega⟩ else Sum.inr ⟨j / 2, by omega⟩
  left_inv x := by
    rcases x with i | i
    · have h : (2 * (i : ℕ)) % 2 = 0 := by omega
      simp [evenSite, h]
    · have h' : (2 * (i : ℕ) + 1) / 2 = i := by omega
      simp [oddSite, h']
  right_inv j := by
    by_cases h : (j : ℕ) % 2 = 0
    · simp only [h, ↓reduceIte, Sum.elim_inl, evenSite]
      ext
      simp only
      omega
    · simp only [h, ↓reduceIte, Sum.elim_inr, oddSite]
      ext
      simp only
      omega

/-- The left summand of `evenOddEquiv` is the even sites. -/
@[simp] lemma evenOddEquiv_inl {n : ℕ} (i : Fin n) :
    evenOddEquiv n (Sum.inl i) = evenSite i := rfl

/-- The right summand of `evenOddEquiv` is the odd sites. -/
@[simp] lemma evenOddEquiv_inr {n : ℕ} (i : Fin n) :
    evenOddEquiv n (Sum.inr i) = oddSite i := rfl

/-- The Boltzmann weight of the ring with `2n` sites, written in terms of the spins `s`
on the even sites and `h` on the odd sites, is the weight of a nearest-neighbour spin RBM
with visible layer `s` and hidden layer `h`. -/
lemma ring_bonds_evenOdd {n : ℕ} (s h : Fin n → Bool) :
    ∑ j : Fin (2 * n), spin (Sum.elim s h ((evenOddEquiv n).symm j)) *
        spin (Sum.elim s h ((evenOddEquiv n).symm (ringNext j))) =
      ∑ i : Fin n, spin (h i) * (spin (s i) + spin (s (ringNext i))) := by
  rw [← Equiv.sum_comp (evenOddEquiv n), Fintype.sum_sum_type, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Equiv.symm_apply_apply, Equiv.symm_apply_apply, evenOddEquiv_inl, evenOddEquiv_inr,
    ringNext_evenSite, ringNext_oddSite, ← evenOddEquiv_inr, ← evenOddEquiv_inl,
    Equiv.symm_apply_apply, Equiv.symm_apply_apply]
  simp only [Sum.elim_inl, Sum.elim_inr]
  ring

/-- **Partition-function recursion.** `Z_{2n}(K) = A(K) ^ n Z_n(K'(K))` for the Ising
ring: decimating every other spin maps the ring with `2n` sites at coupling `K` to the
ring with `n` sites at coupling `K'(K)`. -/
theorem ringPartition_two_mul (n : ℕ) (K : ℝ) :
    ringPartition (2 * n) K = renormAmplitude K ^ n * ringPartition n (renormCoupling K) := by
  unfold ringPartition
  rw [← Equiv.sum_comp ((evenOddEquiv n).arrowCongr (Equiv.refl Bool)),
    ← Equiv.sum_comp (Equiv.sumArrowEquivProdArrow (Fin n) (Fin n) Bool).symm,
    Fintype.sum_prod_type, Finset.mul_sum]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [← ring_decimation]
  refine Finset.sum_congr rfl fun h _ => ?_
  rw [← ring_bonds_evenOdd]
  rfl

/-- **Deep stack.** `L` successive decimations map the Ising ring with `2 ^ L * n` sites
at coupling `K` to the ring with `n` sites at coupling `K_L`, the `L`-fold iterate of the
flow; the prefactor collects the amplitudes of the `L` layers. -/
theorem ringPartition_two_pow_mul (L n : ℕ) (K : ℝ) :
    ringPartition (2 ^ L * n) K =
      (∏ l ∈ Finset.range L, renormAmplitude (renormCoupling^[l] K) ^ (2 ^ (L - 1 - l) * n)) *
        ringPartition n (renormCoupling^[L] K) := by
  induction L generalizing K with
  | zero => simp
  | succ L ih =>
    have hprod : ∏ l ∈ Finset.range L,
        renormAmplitude (renormCoupling^[l + 1] K) ^ (2 ^ (L + 1 - 1 - (l + 1)) * n) =
        ∏ l ∈ Finset.range L,
          renormAmplitude (renormCoupling^[l] (renormCoupling K)) ^ (2 ^ (L - 1 - l) * n) :=
      Finset.prod_congr rfl fun l _ => by
        rw [Function.iterate_succ_apply, show L + 1 - 1 - (l + 1) = L - 1 - l by omega]
    rw [pow_succ', mul_assoc, ringPartition_two_mul, ih, Finset.prod_range_succ', hprod,
      Function.iterate_succ_apply, Function.iterate_zero, id_eq,
      show L + 1 - 1 - 0 = L by omega]
    ring

/-! ### A bias on the hidden units: decimation in a magnetic field -/

/-- The renormalized coupling when the decimated spin carries a field `B`:
`K'(K, B) = (1/4) log (cosh (2K + B) cosh (2K - B) / cosh² B)`. -/
noncomputable def renormCouplingField (K B : ℝ) : ℝ :=
  1 / 4 * (Real.log (Real.cosh (2 * K + B)) + Real.log (Real.cosh (2 * K - B)) -
    2 * Real.log (Real.cosh B))

/-- The field induced on each of the two neighbours of a decimated spin carrying a field
`B`: `δ(K, B) = (1/4) log (cosh (2K + B) / cosh (2K - B))`. -/
noncomputable def renormFieldShift (K B : ℝ) : ℝ :=
  1 / 4 * (Real.log (Real.cosh (2 * K + B)) - Real.log (Real.cosh (2 * K - B)))

/-- The amplitude when the decimated spin carries a field `B`:
`A(K, B) = 2 (cosh (2K + B) cosh (2K - B) cosh² B) ^ (1/4)`. -/
noncomputable def renormAmplitudeField (K B : ℝ) : ℝ :=
  2 * Real.exp (1 / 4 * (Real.log (Real.cosh (2 * K + B)) +
    Real.log (Real.cosh (2 * K - B)) + 2 * Real.log (Real.cosh B)))

/-- At zero field the coupling reduces to `K'(K)`. -/
@[simp] theorem renormCouplingField_zero (K : ℝ) :
    renormCouplingField K 0 = renormCoupling K := by
  simp only [renormCouplingField, renormCoupling, add_zero, sub_zero, Real.cosh_zero,
    Real.log_one, mul_zero]
  ring

/-- At zero field no field is induced on the neighbours. -/
@[simp] theorem renormFieldShift_zero (K : ℝ) : renormFieldShift K 0 = 0 := by
  simp [renormFieldShift]

/-- At zero field the amplitude reduces to `A(K)`. -/
@[simp] theorem renormAmplitudeField_zero (K : ℝ) :
    renormAmplitudeField K 0 = renormAmplitude K := by
  rw [renormAmplitudeField, renormAmplitude, ← exp_renormCoupling, renormCoupling]
  simp only [add_zero, sub_zero, Real.cosh_zero, Real.log_one, mul_zero]
  ring_nf

/-- **Single-bond decimation in a field.** A hidden spin `h` with bias `B`, coupled with
weight `K` to two visible spins `s, s'`, induces after summation over `h` the bond
`A(K, B) exp (K'(K, B) s s' + δ(K, B) (s + s'))`. -/
theorem sum_hidden_field_eq_renorm (K B : ℝ) (s s' : Bool) :
    ∑ h : Bool, Real.exp (spin h * (K * (spin s + spin s') + B)) =
      renormAmplitudeField K B *
        Real.exp (renormCouplingField K B * spin s * spin s' +
          renormFieldShift K B * (spin s + spin s')) := by
  have key : ∀ x : ℝ, Real.exp x + Real.exp (-x) = 2 * Real.exp (Real.log (Real.cosh x)) :=
    fun x => by rw [Real.exp_log (Real.cosh_pos x), Real.cosh_eq]; ring
  rw [Fintype.sum_bool, renormAmplitudeField, mul_assoc, ← Real.exp_add]
  cases s <;> cases s' <;>
    simp only [spin_true, spin_false, renormCouplingField, renormFieldShift]
  · trans 2 * Real.exp (Real.log (Real.cosh (2 * K - B)))
    · rw [← key]
      ring_nf
    · congr 2
      ring
  · trans 2 * Real.exp (Real.log (Real.cosh B))
    · rw [← key]
      ring_nf
    · congr 2
      ring
  · trans 2 * Real.exp (Real.log (Real.cosh B))
    · rw [← key]
      ring_nf
    · congr 2
      ring
  · trans 2 * Real.exp (Real.log (Real.cosh (2 * K + B)))
    · rw [← key]
      ring_nf
    · congr 2
      ring

section DecorationField

variable {V ι : Type*} [Fintype ι] [DecidableEq ι]

/-- **Marginal of a nearest-neighbour spin RBM with hidden biases.** Hidden unit `i` has
bias `B` and is coupled with weight `K` to the visible spins `s (a i)` and `s (b i)`.
Summing over all hidden configurations gives an Ising model with coupling `K'(K, B)` on
each bond `{a i, b i}` and an induced field `δ(K, B)` on both endpoints of each bond. -/
theorem sum_hidden_layer_field (K B : ℝ) (a b : ι → V) (s : V → Bool) :
    ∑ h : ι → Bool,
        Real.exp (∑ i, spin (h i) * (K * (spin (s (a i)) + spin (s (b i))) + B)) =
      renormAmplitudeField K B ^ Fintype.card ι *
        Real.exp (∑ i, (renormCouplingField K B * spin (s (a i)) * spin (s (b i)) +
          renormFieldShift K B * (spin (s (a i)) + spin (s (b i))))) := by
  calc ∑ h : ι → Bool,
        Real.exp (∑ i, spin (h i) * (K * (spin (s (a i)) + spin (s (b i))) + B))
      = ∑ h : ι → Bool, ∏ i,
          Real.exp (spin (h i) * (K * (spin (s (a i)) + spin (s (b i))) + B)) := by
        simp only [Real.exp_sum]
    _ = ∏ i, ∑ x : Bool, Real.exp (spin x * (K * (spin (s (a i)) + spin (s (b i))) + B)) :=
        (Fintype.prod_sum fun i (x : Bool) =>
          Real.exp (spin x * (K * (spin (s (a i)) + spin (s (b i))) + B))).symm
    _ = ∏ i, renormAmplitudeField K B *
          Real.exp (renormCouplingField K B * spin (s (a i)) * spin (s (b i)) +
            renormFieldShift K B * (spin (s (a i)) + spin (s (b i)))) := by
        simp only [sum_hidden_field_eq_renorm]
    _ = _ := by
        rw [Finset.prod_mul_distrib, Real.exp_sum, Finset.prod_const, Finset.card_univ]

end DecorationField

/-- **Chain decimation in a field.** For the open chain `s₀, h₁, s₁, …, hₙ, sₙ` with
coupling `K` and a field `B` on the odd sites, summing over the spins on the odd sites
gives the Ising chain at coupling `K'(K, B)` with an induced field `δ(K, B)` from each
of the two decimated neighbours. -/
theorem chain_decimation_field (n : ℕ) (K B : ℝ) (s : Fin (n + 1) → Bool) :
    ∑ h : Fin n → Bool,
        Real.exp (∑ i : Fin n, spin (h i) * (K * (spin (s i.castSucc) + spin (s i.succ)) + B)) =
      renormAmplitudeField K B ^ n *
        Real.exp (∑ i : Fin n, (renormCouplingField K B * spin (s i.castSucc) * spin (s i.succ) +
          renormFieldShift K B * (spin (s i.castSucc) + spin (s i.succ)))) := by
  simpa using sum_hidden_layer_field K B Fin.castSucc Fin.succ s

end RigorousNN.RBM.Renormalization
