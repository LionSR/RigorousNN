/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Convex.Jensen
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Finset.CastCard
import Mathlib.InformationTheory.Hamming
import Mathlib.Topology.Algebra.InfiniteSum.Real

/-!
# Modern Hopfield networks: softmax attention is one step of energy minimization

This file formalizes the core deterministic theory of *modern Hopfield networks* (dense
associative memories with exponential interaction), following

* H. Ramsauer et al., *Hopfield Networks is All You Need*, ICLR 2021 (arXiv:2008.02217);
* M. Demircigil, J. Heusel, M. Löwe, S. Upgang, F. Vermet, *On a model of associative memory
  with huge storage capacity*, J. Stat. Phys. 168 (2017);
* D. Krotov, J. J. Hopfield, *Dense associative memory for pattern recognition*, NeurIPS 2016.

Let `E` be a real inner product space, `x : ι → E` a finite family of stored patterns and
`β > 0` an inverse temperature. For a query (state) `ξ : E` put

* `partition β x ξ = ∑ i, exp (β ⟪x i, ξ⟫)`,
* `gibbs β x ξ i = exp (β ⟪x i, ξ⟫) / partition β x ξ` (softmax attention weights),
* `lse β x ξ = β⁻¹ log (partition β x ξ)` (log-sum-exp),
* `energy β x ξ = - lse β x ξ + ‖ξ‖² / 2` (the modern Hopfield energy, up to an additive
  constant),
* `update β x ξ = ∑ i, gibbs β x ξ i • x i`.

The map `update β x` is exactly a softmax attention read with query `ξ` whose keys and values
are the stored patterns; Ramsauer et al. observed that it is the concave–convex (CCCP) update
for `energy β x`. All statements below are deterministic and fully explicit.

## Main results

* `gibbs_pos`, `sum_gibbs` — the attention weights form a probability vector.
* `lse_add_inner_le` — **Gibbs variational inequality**:
  `lse β x ξ + ⟪update β x ξ, η - ξ⟫ ≤ lse β x η`, i.e. `update β x ξ` is a (sub)gradient of
  the convex function `lse β x` at `ξ`. The proof is Jensen's inequality for `exp`.
* `energy_update_le` — **energy descent with explicit decrement**:
  `energy β x (update β x ξ) ≤ energy β x ξ - ‖update β x ξ - ξ‖² / 2`.
  Consequences: `energy_iterate_antitone` (monotone descent along the orbit),
  `energy_update_eq_iff` (the energy is stationary exactly at fixed points),
  `energy_ge` (`energy β x ξ ≥ - β⁻¹ log N - M² / 2` if `‖x i‖ ≤ M`),
  `sum_sq_step_le` (`∑ k < K, ‖ξ_{k+1} - ξ_k‖² ≤ 2 (energy β x ξ + β⁻¹ log N + M² / 2)`),
  `summable_sq_step` and `tendsto_step_zero` (the steps are square-summable and tend to `0`).
* `one_sub_gibbs_le`, `norm_update_sub_le` — **one-step retrieval**: if
  `⟪x ν, ξ⟫ + Δ ≤ ⟪x μ, ξ⟫` for all `ν ≠ μ`, then `1 - gibbs β x ξ μ ≤ (N - 1) exp (-β Δ)` and
  `‖update β x ξ - x μ‖ ≤ R (N - 1) exp (-β Δ)` when `‖x ν - x μ‖ ≤ R`.
  `norm_map_update_sub_le` is the same bound seen through an arbitrary linear map.
* `abs_update_apply_sub_lt_one`, `update_apply_mul_pos`, `sign_update_apply` — **exact one-step
  error correction for `±1` patterns** in `EuclideanSpace ℝ (Fin d)`: if the other patterns are
  at Hamming distance at least `D` from `x μ`, the `±1` query has at most `ρ` errors with respect
  to `x μ`, and `(N - 1) exp (-2 β (D - 2ρ)) < 1 / 2`, then the sign pattern of `update β x ξ` is
  exactly `x μ`. The similarity gap `2 (D - 2ρ)` is `inner_add_gap_le`.
* `card_hammingBall`, `exists_code` — **Gilbert–Varshamov**: there is a binary code of length
  `d` and minimum distance at least `D` with `2 ^ d ≤ |C| * ∑ j < D, d.choose j`.
* `update_signVec_pos_iff`, `exists_code_retrieval` — **exponential storage capacity**: the
  Gilbert–Varshamov code, stored as `±1` patterns, is recalled exactly by one attention step
  from any query with at most `ρ` flipped bits as soon as
  `(|C| - 1) exp (-2 β (D - 2ρ)) < 1 / 2`; by `capacity_of_log_le` this holds when
  `log (2 |C|) ≤ 2 β (D - 2ρ)`.
* `half_lt_gibbs`, `update_apply_mul_pos_of_half_lt_gibbs`, `update_apply_mul_pos_of_lt_one`,
  `sign_update_apply_of_lt_one` — **sharp sufficiency**: sign retrieval of a `±1` pattern only
  needs attention weight `> 1 / 2` on the target, which holds as soon as
  `(N - 1) exp (-2 β (D - 2ρ)) < 1`, i.e. `N - 1 < exp (2 β (D - 2ρ))`.
* `update_sharpFamily_apply_mul_nonpos`, `sharpFamily_retrieval_iff`, `exists_sharp_patterns` —
  **matching converse**: for the error-free query (`ρ = 0`) and the extremal family
  `sharpFamily` (target all-ones, every competitor at Hamming distance exactly `D` from the
  target and flipping a common coordinate), one-step sign retrieval holds *if and only if*
  `(N - 1) exp (-2 β D) < 1`. Such families of `n + 1` distinct patterns exist whenever
  `1 ≤ D ≤ d` and `n ≤ (d - 1).choose (D - 1)`. The competitors may be closer than `D` to each
  other, so the threshold is sharp for separation from the target only, which is the hypothesis
  the sufficiency theorems use.
-/

open Finset Real
open scoped RealInnerProductSpace

namespace RigorousNN.NN.Hopfield

section General

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι]

/-- The partition function `Z_β(ξ) = ∑ i, exp (β ⟪x i, ξ⟫)` of the query `ξ` against the stored
patterns `x`. -/
noncomputable def partition (β : ℝ) (x : ι → E) (ξ : E) : ℝ :=
  ∑ i, exp (β * ⟪x i, ξ⟫)

/-- The Gibbs (softmax attention) weights
`gibbs β x ξ i = exp (β ⟪x i, ξ⟫) / ∑ j, exp (β ⟪x j, ξ⟫)` of the query `ξ` against the keys
`x`. -/
noncomputable def gibbs (β : ℝ) (x : ι → E) (ξ : E) (i : ι) : ℝ :=
  exp (β * ⟪x i, ξ⟫) / partition β x ξ

/-- The log-sum-exp function `lse β x ξ = β⁻¹ log ∑ i, exp (β ⟪x i, ξ⟫)`. -/
noncomputable def lse (β : ℝ) (x : ι → E) (ξ : E) : ℝ :=
  β⁻¹ * log (partition β x ξ)

/-- The modern Hopfield energy `E(ξ) = - lse β x ξ + ‖ξ‖² / 2`. -/
noncomputable def energy (β : ℝ) (x : ι → E) (ξ : E) : ℝ :=
  -lse β x ξ + ‖ξ‖ ^ 2 / 2

/-- The modern Hopfield update `ξ ↦ ∑ i, softmax (β ⟪x ·, ξ⟫) i • x i`: a softmax attention
read with query `ξ` whose keys and values are both the stored patterns. -/
noncomputable def update (β : ℝ) (x : ι → E) (ξ : E) : E :=
  ∑ i, gibbs β x ξ i • x i

variable {β : ℝ} {x : ι → E} {ξ η : E}

/-! ### Basic facts on the Gibbs weights -/

/-- The partition function is positive as soon as there is at least one pattern. -/
theorem partition_pos [Nonempty ι] (β : ℝ) (x : ι → E) (ξ : E) : 0 < partition β x ξ :=
  sum_pos (fun _ _ => exp_pos _) univ_nonempty

/-- Each Boltzmann factor is at most the partition function. -/
theorem exp_le_partition (β : ℝ) (x : ι → E) (ξ : E) (i : ι) :
    exp (β * ⟪x i, ξ⟫) ≤ partition β x ξ :=
  single_le_sum (f := fun i => exp (β * ⟪x i, ξ⟫)) (fun _ _ => (exp_pos _).le) (mem_univ i)

/-- The Gibbs weights are positive. -/
theorem gibbs_pos (β : ℝ) (x : ι → E) (ξ : E) (i : ι) : 0 < gibbs β x ξ i :=
  have : Nonempty ι := ⟨i⟩
  div_pos (exp_pos _) (partition_pos β x ξ)

/-- The Gibbs weights sum to one. -/
theorem sum_gibbs [Nonempty ι] (β : ℝ) (x : ι → E) (ξ : E) : ∑ i, gibbs β x ξ i = 1 := by
  simp only [gibbs, ← sum_div]
  exact div_self (partition_pos β x ξ).ne'

/-- Each Gibbs weight is at most one. -/
theorem gibbs_le_one (β : ℝ) (x : ι → E) (ξ : E) (i : ι) : gibbs β x ξ i ≤ 1 :=
  have : Nonempty ι := ⟨i⟩
  (div_le_one (partition_pos β x ξ)).2 (exp_le_partition β x ξ i)

/-- The total weight off a pattern `μ` is the complement of the weight on `μ`. -/
theorem one_sub_gibbs [DecidableEq ι] (β : ℝ) (x : ι → E) (ξ : E) (μ : ι) :
    1 - gibbs β x ξ μ = ∑ ν ∈ univ.erase μ, gibbs β x ξ ν := by
  have : Nonempty ι := ⟨μ⟩
  rw [← sum_gibbs β x ξ, ← add_sum_erase univ _ (mem_univ μ)]
  ring

/-- The update is a convex combination of the stored patterns, hence stays in any ball
containing them. -/
theorem norm_update_le [Nonempty ι] {M : ℝ} (hM : ∀ i, ‖x i‖ ≤ M) (β : ℝ) (ξ : E) :
    ‖update β x ξ‖ ≤ M := by
  calc ‖update β x ξ‖ ≤ ∑ i, ‖gibbs β x ξ i • x i‖ := norm_sum_le _ _
    _ ≤ ∑ i, gibbs β x ξ i * M := by
        refine sum_le_sum fun i _ => ?_
        rw [norm_smul, Real.norm_of_nonneg (gibbs_pos β x ξ i).le]
        exact mul_le_mul_of_nonneg_left (hM i) (gibbs_pos β x ξ i).le
    _ = M := by rw [← sum_mul, sum_gibbs, one_mul]

/-! ### The Gibbs variational inequality -/

/-- **Gibbs variational inequality** (first-order convexity of log-sum-exp): the affine function
with slope `update β x ξ`, the softmax-weighted mean of the patterns, supports `lse β x` at
`ξ` from below. -/
theorem lse_add_inner_le [Nonempty ι] (hβ : 0 < β) (x : ι → E) (ξ η : E) :
    lse β x ξ + ⟪update β x ξ, η - ξ⟫ ≤ lse β x η := by
  have hZξ := partition_pos β x ξ
  have hZη := partition_pos β x η
  have hJ := convexOn_exp.map_sum_le (t := univ) (w := gibbs β x ξ)
    (p := fun i => β * ⟪x i, η - ξ⟫) (fun i _ => (gibbs_pos β x ξ i).le) (sum_gibbs β x ξ)
    (fun _ _ => Set.mem_univ _)
  have h1 : ∑ i, gibbs β x ξ i • (β * ⟪x i, η - ξ⟫) = β * ⟪update β x ξ, η - ξ⟫ := by
    simp only [update, sum_inner, inner_smul_left, mul_sum, smul_eq_mul]
    refine sum_congr rfl fun i _ => ?_
    simp
    ring
  have h2 : ∑ i, gibbs β x ξ i • exp (β * ⟪x i, η - ξ⟫) = partition β x η / partition β x ξ := by
    simp only [gibbs, partition, sum_div, smul_eq_mul]
    refine sum_congr rfl fun i _ => ?_
    rw [div_mul_eq_mul_div, ← exp_add, inner_sub_right]
    congr 2
    ring
  rw [h1, h2, le_div_iff₀ hZξ] at hJ
  have hlog : log (partition β x ξ) + β * ⟪update β x ξ, η - ξ⟫ ≤ log (partition β x η) := by
    rw [← log_exp (β * ⟪update β x ξ, η - ξ⟫), ← log_mul hZξ.ne' (exp_pos _).ne', mul_comm]
    exact log_le_log (mul_pos (exp_pos _) hZξ) hJ
  have := mul_le_mul_of_nonneg_left hlog (inv_pos.2 hβ).le
  simp only [lse]
  rw [mul_add, ← mul_assoc, inv_mul_cancel₀ hβ.ne', one_mul] at this
  exact this

/-! ### Energy descent -/

/-- **Energy descent with explicit decrement**: one attention step lowers the Hopfield energy
by at least half the squared step length. -/
theorem energy_update_le [Nonempty ι] (hβ : 0 < β) (x : ι → E) (ξ : E) :
    energy β x (update β x ξ) ≤ energy β x ξ - ‖update β x ξ - ξ‖ ^ 2 / 2 := by
  have h := lse_add_inner_le hβ x ξ (update β x ξ)
  have h1 : ‖update β x ξ - ξ‖ ^ 2 =
      ‖update β x ξ‖ ^ 2 - 2 * ⟪update β x ξ, ξ⟫ + ‖ξ‖ ^ 2 := norm_sub_sq_real _ _
  have h2 : ⟪update β x ξ, update β x ξ - ξ⟫ = ‖update β x ξ‖ ^ 2 - ⟪update β x ξ, ξ⟫ := by
    rw [inner_sub_right, real_inner_self_eq_norm_sq]
  simp only [energy]
  linarith

/-- The energy does not increase under an attention step. -/
theorem energy_update_le_energy [Nonempty ι] (hβ : 0 < β) (x : ι → E) (ξ : E) :
    energy β x (update β x ξ) ≤ energy β x ξ :=
  (energy_update_le hβ x ξ).trans (sub_le_self _ (by positivity))

/-- The energy strictly decreases unless the query is a fixed point of the attention step. -/
theorem energy_update_lt [Nonempty ι] (hβ : 0 < β) (x : ι → E) {ξ : E}
    (h : update β x ξ ≠ ξ) : energy β x (update β x ξ) < energy β x ξ := by
  have h0 : 0 < ‖update β x ξ - ξ‖ := norm_pos_iff.2 (sub_ne_zero.2 h)
  have := energy_update_le hβ x ξ
  nlinarith [pow_pos h0 2]

/-- The energy is stationary under an attention step exactly at fixed points. -/
theorem energy_update_eq_iff [Nonempty ι] (hβ : 0 < β) (x : ι → E) (ξ : E) :
    energy β x (update β x ξ) = energy β x ξ ↔ update β x ξ = ξ := by
  refine ⟨fun h => ?_, fun h => by rw [h]⟩
  by_contra hne
  exact (energy_update_lt hβ x hne).ne h

/-- The energy is nonincreasing along the iterates of the attention step. -/
theorem energy_iterate_antitone [Nonempty ι] (hβ : 0 < β) (x : ι → E) (ξ : E) :
    Antitone fun k : ℕ => energy β x ((update β x)^[k] ξ) :=
  antitone_nat_of_succ_le fun k => by
    rw [Function.iterate_succ_apply']
    exact energy_update_le_energy hβ x _

/-- Upper bound on log-sum-exp: `lse β x ξ ≤ β⁻¹ log N + M ‖ξ‖` when all patterns have norm
at most `M`. -/
theorem lse_le [Nonempty ι] (hβ : 0 < β) {M : ℝ} (hM : ∀ i, ‖x i‖ ≤ M) (ξ : E) :
    lse β x ξ ≤ β⁻¹ * log (Fintype.card ι) + M * ‖ξ‖ := by
  have hN : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hZ : partition β x ξ ≤ Fintype.card ι * exp (β * (M * ‖ξ‖)) := by
    calc partition β x ξ ≤ ∑ _i : ι, exp (β * (M * ‖ξ‖)) := by
          refine sum_le_sum fun i _ => exp_le_exp.2 (mul_le_mul_of_nonneg_left ?_ hβ.le)
          exact (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right (hM i) (norm_nonneg _))
      _ = Fintype.card ι * exp (β * (M * ‖ξ‖)) := by simp
  have hlog := log_le_log (partition_pos β x ξ) hZ
  rw [log_mul hN.ne' (exp_pos _).ne', log_exp] at hlog
  have := mul_le_mul_of_nonneg_left hlog (inv_pos.2 hβ).le
  rw [mul_add, ← mul_assoc, inv_mul_cancel₀ hβ.ne', one_mul] at this
  exact this

/-- **The energy is bounded below**: `E(ξ) ≥ - β⁻¹ log N - M² / 2` when all patterns have norm
at most `M`. -/
theorem energy_ge [Nonempty ι] (hβ : 0 < β) {M : ℝ} (hM : ∀ i, ‖x i‖ ≤ M) (ξ : E) :
    -(β⁻¹ * log (Fintype.card ι)) - M ^ 2 / 2 ≤ energy β x ξ := by
  have h := lse_le hβ hM ξ
  simp only [energy]
  nlinarith [sq_nonneg (‖ξ‖ - M)]

/-- Telescoped energy descent: the squared step lengths of the first `K` attention steps sum to
at most twice the total energy decrease. -/
theorem sum_sq_step_le_energy_sub [Nonempty ι] (hβ : 0 < β) (x : ι → E) (ξ : E) (K : ℕ) :
    ∑ k ∈ range K, ‖(update β x)^[k + 1] ξ - (update β x)^[k] ξ‖ ^ 2 ≤
      2 * (energy β x ξ - energy β x ((update β x)^[K] ξ)) := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [sum_range_succ]
    have h := energy_update_le hβ x ((update β x)^[K] ξ)
    rw [← Function.iterate_succ_apply' (update β x) K ξ] at h
    linarith

/-- **Square-summability of the steps**: the squared step lengths of the attention iteration
have partial sums bounded by `2 (E(ξ) + β⁻¹ log N + M² / 2)`, uniformly in the number of
steps. -/
theorem sum_sq_step_le [Nonempty ι] (hβ : 0 < β) {M : ℝ} (hM : ∀ i, ‖x i‖ ≤ M) (ξ : E)
    (K : ℕ) :
    ∑ k ∈ range K, ‖(update β x)^[k + 1] ξ - (update β x)^[k] ξ‖ ^ 2 ≤
      2 * (energy β x ξ + β⁻¹ * log (Fintype.card ι) + M ^ 2 / 2) := by
  have h1 := sum_sq_step_le_energy_sub hβ x ξ K
  have h2 := energy_ge hβ hM ((update β x)^[K] ξ)
  linarith

/-- The squared step lengths of the attention iteration are summable. -/
theorem summable_sq_step [Nonempty ι] (hβ : 0 < β) {M : ℝ} (hM : ∀ i, ‖x i‖ ≤ M) (ξ : E) :
    Summable fun k : ℕ => ‖(update β x)^[k + 1] ξ - (update β x)^[k] ξ‖ ^ 2 :=
  summable_of_sum_range_le (fun _ => by positivity) (sum_sq_step_le hβ hM ξ)

/-- **Asymptotic regularity**: the step lengths of the attention iteration tend to zero. -/
theorem tendsto_step_zero [Nonempty ι] (hβ : 0 < β) {M : ℝ} (hM : ∀ i, ‖x i‖ ≤ M) (ξ : E) :
    Filter.Tendsto (fun k : ℕ => ‖(update β x)^[k + 1] ξ - (update β x)^[k] ξ‖)
      Filter.atTop (nhds 0) := by
  have h := (summable_sq_step hβ hM ξ).tendsto_atTop_zero
  have h' := (Real.continuous_sqrt.tendsto 0).comp h
  simpa [Function.comp_def, Real.sqrt_sq (norm_nonneg _)] using h'

/-! ### One-step retrieval -/

/-- A Gibbs weight is bounded by the Boltzmann factor of its similarity gap to any reference
pattern. -/
theorem gibbs_le_exp (β : ℝ) (x : ι → E) (ξ : E) (μ ν : ι) :
    gibbs β x ξ ν ≤ exp (β * (⟪x ν, ξ⟫ - ⟪x μ, ξ⟫)) := by
  rw [mul_sub, exp_sub, gibbs]
  exact div_le_div_of_nonneg_left (exp_pos _).le (exp_pos _) (exp_le_partition β x ξ μ)

/-- **Attention concentrates on a separated pattern**: if the query is at least `Δ` more similar
to `x μ` than to every other pattern, all but an exponentially small fraction of the attention
weight is on `μ`. -/
theorem one_sub_gibbs_le (hβ : 0 ≤ β) {μ : ι} {Δ : ℝ}
    (hΔ : ∀ ν, ν ≠ μ → ⟪x ν, ξ⟫ + Δ ≤ ⟪x μ, ξ⟫) :
    1 - gibbs β x ξ μ ≤ (Fintype.card ι - 1) * exp (-β * Δ) := by
  classical
  rw [one_sub_gibbs]
  calc ∑ ν ∈ univ.erase μ, gibbs β x ξ ν ≤ ∑ _ν ∈ univ.erase μ, exp (-β * Δ) := by
        refine sum_le_sum fun ν hν => (gibbs_le_exp β x ξ μ ν).trans (exp_le_exp.2 ?_)
        have := hΔ ν (ne_of_mem_erase hν)
        nlinarith
    _ = (Fintype.card ι - 1) * exp (-β * Δ) := by
        rw [sum_const, nsmul_eq_mul, cast_card_erase_of_mem (mem_univ μ), card_univ]

/-- The displacement of the update from a pattern `x μ` is the Gibbs average of the
displacements of all patterns from `x μ`. -/
theorem update_sub [Nonempty ι] (β : ℝ) (x : ι → E) (ξ : E) (μ : ι) :
    update β x ξ - x μ = ∑ ν, gibbs β x ξ ν • (x ν - x μ) := by
  simp only [update, smul_sub, sum_sub_distrib, ← sum_smul, sum_gibbs, one_smul]

/-- **One-step retrieval, observed through a linear map**: if the query is at least `Δ` more
similar to `x μ` than to every other pattern, then any linear observable `f` of the attention
output is exponentially close to its value on `x μ`. -/
theorem norm_map_update_sub_le {F : Type*} [SeminormedAddCommGroup F] [NormedSpace ℝ F]
    (f : E →ₗ[ℝ] F) (hβ : 0 ≤ β) {μ : ι} {Δ R : ℝ}
    (hΔ : ∀ ν, ν ≠ μ → ⟪x ν, ξ⟫ + Δ ≤ ⟪x μ, ξ⟫) (hR : ∀ ν, ‖f (x ν - x μ)‖ ≤ R) :
    ‖f (update β x ξ) - f (x μ)‖ ≤ R * (Fintype.card ι - 1) * exp (-β * Δ) := by
  classical
  have : Nonempty ι := ⟨μ⟩
  have hR0 : 0 ≤ R := (norm_nonneg _).trans (hR μ)
  rw [← map_sub, update_sub, map_sum]
  calc ‖∑ ν, f (gibbs β x ξ ν • (x ν - x μ))‖ ≤ ∑ ν, ‖f (gibbs β x ξ ν • (x ν - x μ))‖ :=
        norm_sum_le _ _
    _ = ∑ ν ∈ univ.erase μ, ‖f (gibbs β x ξ ν • (x ν - x μ))‖ := by
        rw [← add_sum_erase univ _ (mem_univ μ)]
        simp
    _ ≤ ∑ ν ∈ univ.erase μ, gibbs β x ξ ν * R := by
        refine sum_le_sum fun ν _ => ?_
        rw [map_smul, norm_smul, Real.norm_of_nonneg (gibbs_pos β x ξ ν).le]
        exact mul_le_mul_of_nonneg_left (hR ν) (gibbs_pos β x ξ ν).le
    _ = R * (1 - gibbs β x ξ μ) := by rw [one_sub_gibbs, ← sum_mul, mul_comm]
    _ ≤ R * ((Fintype.card ι - 1) * exp (-β * Δ)) :=
        mul_le_mul_of_nonneg_left (one_sub_gibbs_le hβ hΔ) hR0
    _ = R * (Fintype.card ι - 1) * exp (-β * Δ) := by ring

/-- **One-step retrieval with exponentially small error**: if the query is at least `Δ` more
similar to `x μ` than to every other pattern, and all patterns are within distance `R` of
`x μ`, then a single attention step lands within `R (N - 1) exp (-β Δ)` of `x μ`. -/
theorem norm_update_sub_le (hβ : 0 ≤ β) {μ : ι} {Δ R : ℝ}
    (hΔ : ∀ ν, ν ≠ μ → ⟪x ν, ξ⟫ + Δ ≤ ⟪x μ, ξ⟫) (hR : ∀ ν, ‖x ν - x μ‖ ≤ R) :
    ‖update β x ξ - x μ‖ ≤ R * (Fintype.card ι - 1) * exp (-β * Δ) :=
  norm_map_update_sub_le LinearMap.id hβ hΔ hR

end General

section Binary

variable {d : ℕ} {ι : Type*} {β : ℝ}

/-! ### Exact error correction for `±1` patterns -/

/-- The inner product of two `±1` vectors in dimension `d` is `d - 2 * (Hamming distance)`. -/
theorem inner_eq_sub_hammingDist {u v : EuclideanSpace ℝ (Fin d)}
    (hu : ∀ k, u k = 1 ∨ u k = -1) (hv : ∀ k, v k = 1 ∨ v k = -1) :
    ⟪u, v⟫ = d - 2 * hammingDist u.ofLp v.ofLp := by
  have h : ∀ k, v k * u k = 1 - 2 * (if u k ≠ v k then 1 else 0) := by
    intro k
    rcases hu k with h | h <;> rcases hv k with h' | h' <;> simp [h, h'] <;> norm_num
  simp only [PiLp.inner_apply, RCLike.inner_apply, conj_trivial, h, hammingDist,
    natCast_card_filter, sum_sub_distrib, ← mul_sum]
  simp

/-- **Similarity gap from Hamming separation**: if the `±1` pattern `x ν` is at Hamming distance
at least `D` from `x μ` and the `±1` query `ξ` is within Hamming distance `ρ` of `x μ`, then `ξ`
is more similar to `x μ` than to `x ν` by at least `2 (D - 2ρ)`. -/
theorem inner_add_gap_le {x : ι → EuclideanSpace ℝ (Fin d)} {ξ : EuclideanSpace ℝ (Fin d)}
    (hx : ∀ i k, x i k = 1 ∨ x i k = -1) (hξ : ∀ k, ξ k = 1 ∨ ξ k = -1) {μ ν : ι} {D ρ : ℕ}
    (hsep : D ≤ hammingDist (x ν).ofLp (x μ).ofLp) (herr : hammingDist (x μ).ofLp ξ.ofLp ≤ ρ) :
    ⟪x ν, ξ⟫ + 2 * ((D : ℝ) - 2 * ρ) ≤ ⟪x μ, ξ⟫ := by
  rw [inner_eq_sub_hammingDist (hx ν) hξ, inner_eq_sub_hammingDist (hx μ) hξ]
  have h1 : D ≤ hammingDist (x ν).ofLp ξ.ofLp + ρ := by
    have := hammingDist_triangle (x ν).ofLp ξ.ofLp (x μ).ofLp
    rw [hammingDist_comm ξ.ofLp] at this
    omega
  have h1' : (D : ℝ) ≤ hammingDist (x ν).ofLp ξ.ofLp + ρ := by exact_mod_cast h1
  have h2' : (hammingDist (x μ).ofLp ξ.ofLp : ℝ) ≤ ρ := by exact_mod_cast herr
  linarith

/-- **Exact one-step error correction, quantitative form**: for `±1` patterns at pairwise
Hamming distance at least `D` from `x μ` and a `±1` query within Hamming distance `ρ` of `x μ`,
if `(N - 1) exp (-2 β (D - 2ρ)) < 1 / 2` then every coordinate of the attention output is within
distance `< 1` of the corresponding coordinate of `x μ`. -/
theorem abs_update_apply_sub_lt_one [Fintype ι] (hβ : 0 ≤ β) {x : ι → EuclideanSpace ℝ (Fin d)}
    {ξ : EuclideanSpace ℝ (Fin d)} (hx : ∀ i k, x i k = 1 ∨ x i k = -1)
    (hξ : ∀ k, ξ k = 1 ∨ ξ k = -1) {μ : ι} {D ρ : ℕ}
    (hsep : ∀ ν, ν ≠ μ → D ≤ hammingDist (x ν).ofLp (x μ).ofLp)
    (herr : hammingDist (x μ).ofLp ξ.ofLp ≤ ρ)
    (hcap : (Fintype.card ι - 1 : ℝ) * exp (-(2 * β * (D - 2 * ρ))) < 1 / 2) (k : Fin d) :
    |update β x ξ k - x μ k| < 1 := by
  have hR : ∀ ν, ‖(EuclideanSpace.proj k : EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ).toLinearMap
      (x ν - x μ)‖ ≤ 2 := by
    intro ν
    rcases hx ν k with h | h <;> rcases hx μ k with h' | h' <;> simp [h, h'] <;> norm_num
  have h := norm_map_update_sub_le (EuclideanSpace.proj k).toLinearMap hβ
    (fun ν hν => inner_add_gap_le hx hξ (hsep ν hν) herr) hR
  have he : -β * (2 * ((D : ℝ) - 2 * ρ)) = -(2 * β * (D - 2 * ρ)) := by ring
  rw [he] at h
  calc |update β x ξ k - x μ k| ≤ 2 * (Fintype.card ι - 1) * exp (-(2 * β * (D - 2 * ρ))) := by
        simpa using h
    _ < 1 := by linarith

/-- **Exact one-step error correction**: under the hypotheses of
`abs_update_apply_sub_lt_one`, every coordinate of the attention output has the sign of the
corresponding coordinate of the stored pattern `x μ`. -/
theorem update_apply_mul_pos [Fintype ι] (hβ : 0 ≤ β) {x : ι → EuclideanSpace ℝ (Fin d)}
    {ξ : EuclideanSpace ℝ (Fin d)} (hx : ∀ i k, x i k = 1 ∨ x i k = -1)
    (hξ : ∀ k, ξ k = 1 ∨ ξ k = -1) {μ : ι} {D ρ : ℕ}
    (hsep : ∀ ν, ν ≠ μ → D ≤ hammingDist (x ν).ofLp (x μ).ofLp)
    (herr : hammingDist (x μ).ofLp ξ.ofLp ≤ ρ)
    (hcap : (Fintype.card ι - 1 : ℝ) * exp (-(2 * β * (D - 2 * ρ))) < 1 / 2) (k : Fin d) :
    0 < update β x ξ k * x μ k := by
  have h := abs_lt.1 (abs_update_apply_sub_lt_one hβ hx hξ hsep herr hcap k)
  rcases hx μ k with h' | h' <;> rw [h'] at h ⊢ <;> linarith

/-- **Exact one-step error correction, sign form**: under the hypotheses of
`abs_update_apply_sub_lt_one`, taking coordinatewise signs of the attention output returns the
stored pattern `x μ` exactly. -/
theorem sign_update_apply [Fintype ι] (hβ : 0 ≤ β) {x : ι → EuclideanSpace ℝ (Fin d)}
    {ξ : EuclideanSpace ℝ (Fin d)} (hx : ∀ i k, x i k = 1 ∨ x i k = -1)
    (hξ : ∀ k, ξ k = 1 ∨ ξ k = -1) {μ : ι} {D ρ : ℕ}
    (hsep : ∀ ν, ν ≠ μ → D ≤ hammingDist (x ν).ofLp (x μ).ofLp)
    (herr : hammingDist (x μ).ofLp ξ.ofLp ≤ ρ)
    (hcap : (Fintype.card ι - 1 : ℝ) * exp (-(2 * β * (D - 2 * ρ))) < 1 / 2) (k : Fin d) :
    (SignType.sign (update β x ξ k) : ℝ) = x μ k := by
  have h := abs_lt.1 (abs_update_apply_sub_lt_one hβ hx hξ hsep herr hcap k)
  rcases hx μ k with h' | h' <;> rw [h'] at h ⊢
  · rw [sign_pos (by linarith)]
    simp
  · rw [sign_neg (by linarith)]
    simp

/-! ### Exponentially many well-separated patterns (Gilbert–Varshamov) -/

/-- A Hamming ball of radius `D - 1` in `{0,1}^d` has exactly `∑ j < D, d.choose j` points. -/
theorem card_hammingBall (u : Fin d → Bool) (D : ℕ) :
    #{v : Fin d → Bool | hammingDist u v < D} = ∑ j ∈ range D, d.choose j := by
  classical
  calc #{v : Fin d → Bool | hammingDist u v < D}
      = #((range D).biUnion fun j => powersetCard j (univ : Finset (Fin d))) := by
        refine card_nbij' (fun v => ({k | u k ≠ v k} : Finset (Fin d)))
          (fun s k => xor (u k) (decide (k ∈ s))) (fun v hv => ?_) (fun s hs => ?_)
          (fun v _ => ?_) (fun s _ => ?_)
        · have hv' : hammingDist u v < D := by simpa using hv
          simpa [hammingDist] using hv'
        · have hs' : #s < D := by simpa using hs
          have : ({k | ¬u k = xor (u k) (decide (k ∈ s))} : Finset (Fin d)) = s := by
            ext k
            cases hu : u k <;> simp [hu]
          simpa [hammingDist, this] using hs'
        · funext k
          cases hu : u k <;> cases hv : v k <;> simp [hu, hv]
        · ext k
          cases hu : u k <;> simp [hu]
    _ = ∑ j ∈ range D, #(powersetCard j (univ : Finset (Fin d))) :=
        card_biUnion fun _ _ _ _ h => pairwise_disjoint_powersetCard _ h
    _ = ∑ j ∈ range D, d.choose j := by simp

/-- **Gilbert–Varshamov bound**: there is a binary code of length `d` and minimum Hamming
distance at least `D` with at least `2 ^ d / ∑ j < D, d.choose j` codewords. -/
theorem exists_code (d : ℕ) {D : ℕ} (hD : 0 < D) :
    ∃ C : Finset (Fin d → Bool), (∀ u ∈ C, ∀ v ∈ C, u ≠ v → D ≤ hammingDist u v) ∧
      2 ^ d ≤ #C * ∑ j ∈ range D, d.choose j := by
  classical
  let P : Finset (Fin d → Bool) → Prop :=
    fun C => ∀ u ∈ C, ∀ v ∈ C, u ≠ v → D ≤ hammingDist u v
  obtain ⟨C, hC, hmax⟩ := exists_max_image (univ.filter P) card ⟨∅, by simp [P]⟩
  have hP : P C := (mem_filter.1 hC).2
  refine ⟨C, hP, ?_⟩
  have hcover : ∀ v, ∃ u ∈ C, hammingDist u v < D := by
    intro v
    by_contra hv
    push Not at hv
    have hvC : v ∉ C := fun h => by
      have := hv v h
      simp at this
      omega
    have hP' : P (insert v C) := by
      intro a ha b hb hab
      rcases mem_insert.1 ha with ha | ha <;> rcases mem_insert.1 hb with hb | hb
      · exact absurd (ha.trans hb.symm) hab
      · rw [ha, hammingDist_comm]
        exact hv b hb
      · rw [hb]
        exact hv a ha
      · exact hP a ha b hb hab
    have := hmax (insert v C) (mem_filter.2 ⟨mem_univ _, hP'⟩)
    rw [card_insert_of_notMem hvC] at this
    omega
  calc 2 ^ d = #(univ : Finset (Fin d → Bool)) := by simp
    _ ≤ #(C.biUnion fun u => {v | hammingDist u v < D}) :=
        card_le_card fun v _ => by simpa using hcover v
    _ ≤ ∑ u ∈ C, #{v | hammingDist u v < D} := card_biUnion_le
    _ ≤ ∑ u ∈ C, ∑ j ∈ range D, d.choose j := sum_le_sum fun u _ => (card_hammingBall u D).le
    _ = #C * ∑ j ∈ range D, d.choose j := by simp

/-! ### Exponential storage capacity -/

/-- The `±1` encoding of a binary word as a vector of `EuclideanSpace ℝ (Fin d)`. -/
noncomputable def signVec (b : Fin d → Bool) : EuclideanSpace ℝ (Fin d) :=
  WithLp.toLp 2 fun k => if b k then 1 else -1

/-- Coordinates of the `±1` encoding. -/
theorem signVec_apply (b : Fin d → Bool) (k : Fin d) :
    signVec b k = if b k then 1 else -1 := rfl

/-- The `±1` encoding has entries `±1`. -/
theorem signVec_apply_eq (b : Fin d → Bool) (k : Fin d) :
    signVec b k = 1 ∨ signVec b k = -1 := by
  cases h : b k <;> simp [signVec_apply, h]

/-- The `±1` encoding preserves Hamming distances. -/
theorem hammingDist_signVec (u v : Fin d → Bool) :
    hammingDist (signVec u).ofLp (signVec v).ofLp = hammingDist u v :=
  hammingDist_comp (fun _ (b : Bool) => if b then (1 : ℝ) else -1) fun _ a b h => by
    cases a <;> cases b <;> simp_all <;> norm_num at h

/-- The capacity condition `(N - 1) exp (-2 β (D - 2ρ)) < 1 / 2` holds as soon as
`log (2 N) ≤ 2 β (D - 2ρ)`: an inverse temperature (or a margin `D - 2ρ`) logarithmic in the
number of stored patterns suffices. -/
theorem capacity_of_log_le {N t : ℝ} (hN : 0 < N) (ht : log (2 * N) ≤ t) :
    (N - 1) * exp (-t) < 1 / 2 := by
  have h1 : exp (-t) ≤ (2 * N)⁻¹ := by
    rw [← exp_log (by positivity : (0 : ℝ) < 2 * N), ← exp_neg]
    exact exp_le_exp.2 (by linarith)
  calc (N - 1) * exp (-t) < N * exp (-t) := by nlinarith [exp_pos (-t)]
    _ ≤ N * (2 * N)⁻¹ := mul_le_mul_of_nonneg_left h1 hN.le
    _ = 1 / 2 := by field_simp

/-- **Associative recall on a code**: storing the `±1` encodings of a binary code `C` of minimum
distance at least `D`, a single attention step followed by thresholding at `0` maps every binary
query within Hamming distance `ρ` of a codeword `u` exactly back to `u`, provided
`(|C| - 1) exp (-2 β (D - 2ρ)) < 1 / 2`. -/
theorem update_signVec_pos_iff (hβ : 0 ≤ β) {C : Finset (Fin d → Bool)} {D ρ : ℕ}
    (hC : ∀ u ∈ C, ∀ v ∈ C, u ≠ v → D ≤ hammingDist u v)
    (hcap : ((#C : ℝ) - 1) * exp (-(2 * β * (D - 2 * ρ))) < 1 / 2)
    {u : Fin d → Bool} (hu : u ∈ C) {q : Fin d → Bool} (hq : hammingDist u q ≤ ρ) (k : Fin d) :
    0 < update β (fun c : C => signVec c.1) (signVec q) k ↔ u k = true := by
  have h := update_apply_mul_pos (x := fun c : C => signVec c.1) (ξ := signVec q) (μ := ⟨u, hu⟩)
    (D := D) (ρ := ρ) hβ (fun c k => signVec_apply_eq c.1 k) (signVec_apply_eq q)
    (fun ν hν => by
      rw [hammingDist_signVec]
      exact hC ν.1 ν.2 u hu fun h => hν (Subtype.ext h))
    (by rwa [hammingDist_signVec]) (by rwa [Fintype.card_coe]) k
  cases hk : u k <;> simp only [signVec_apply, hk] at h ⊢
  · simp only [Bool.false_eq_true, ↓reduceIte, iff_false, not_lt] at h ⊢
    linarith
  · simpa using h

/-- **Exponential storage capacity of one attention step**: for every length `d` and distance
`D ≥ 1` there is a set `C` of at least `2 ^ d / ∑ j < D, d.choose j` binary patterns
(Gilbert–Varshamov) such that, whenever `(|C| - 1) exp (-2 β (D - 2ρ)) < 1 / 2`, one softmax
attention step over the stored `±1` patterns followed by thresholding recovers every stored
pattern exactly from any query with at most `ρ` flipped bits. -/
theorem exists_code_retrieval (d : ℕ) {D : ℕ} (hD : 0 < D) :
    ∃ C : Finset (Fin d → Bool), 2 ^ d ≤ #C * ∑ j ∈ range D, d.choose j ∧
      ∀ (β : ℝ) (ρ : ℕ), 0 ≤ β → ((#C : ℝ) - 1) * exp (-(2 * β * (D - 2 * ρ))) < 1 / 2 →
        ∀ u ∈ C, ∀ q : Fin d → Bool, hammingDist u q ≤ ρ → ∀ k : Fin d,
          (0 < update β (fun c : C => signVec c.1) (signVec q) k ↔ u k = true) := by
  obtain ⟨C, hC, hcard⟩ := exists_code d hD
  exact ⟨C, hcard, fun β ρ hβ hcap u hu q hq k => update_signVec_pos_iff hβ hC hcap hu hq k⟩

end Binary

/-! ### Sharp capacity threshold

The condition `(N - 1) exp (-β Δ) < 1 / 2` used above is not optimal. Sign retrieval of a `±1`
pattern only needs the attention weight on the target to exceed `1 / 2`, and this already
follows from `(N - 1) exp (-β Δ) < 1`. Conversely the constant `1` cannot be improved: for the
error-free query there are `±1` families, separated by Hamming distance exactly `D` from the
target, for which retrieval fails as soon as `(N - 1) exp (-2 β D) ≥ 1`. -/

section SharpGeneral

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι] {β : ℝ} {x : ι → E} {ξ : E}

/-- Any two Gibbs weights differ exactly by the Boltzmann factor of their similarity gap. -/
theorem gibbs_eq_gibbs_mul_exp (β : ℝ) (x : ι → E) (ξ : E) (μ ν : ι) :
    gibbs β x ξ ν = gibbs β x ξ μ * exp (β * (⟪x ν, ξ⟫ - ⟪x μ, ξ⟫)) := by
  rw [gibbs, gibbs, div_mul_eq_mul_div, ← exp_add]
  congr 2
  ring

/-- **Self-improving concentration bound**: under a similarity margin `Δ`, the attention weight
off the target is at most `(N - 1) exp (-β Δ)` times the weight *on* the target. -/
theorem one_sub_gibbs_le_mul (hβ : 0 ≤ β) {μ : ι} {Δ : ℝ}
    (hΔ : ∀ ν, ν ≠ μ → ⟪x ν, ξ⟫ + Δ ≤ ⟪x μ, ξ⟫) :
    1 - gibbs β x ξ μ ≤ (Fintype.card ι - 1) * exp (-β * Δ) * gibbs β x ξ μ := by
  classical
  rw [one_sub_gibbs]
  calc ∑ ν ∈ univ.erase μ, gibbs β x ξ ν
      ≤ ∑ _ν ∈ univ.erase μ, exp (-β * Δ) * gibbs β x ξ μ := by
        refine sum_le_sum fun ν hν => ?_
        rw [gibbs_eq_gibbs_mul_exp β x ξ μ ν, mul_comm]
        refine mul_le_mul_of_nonneg_right (exp_le_exp.2 ?_) (gibbs_pos β x ξ μ).le
        have := hΔ ν (ne_of_mem_erase hν)
        nlinarith
    _ = (Fintype.card ι - 1) * exp (-β * Δ) * gibbs β x ξ μ := by
        rw [sum_const, nsmul_eq_mul, cast_card_erase_of_mem (mem_univ μ), card_univ, mul_assoc]

/-- Under a similarity margin `Δ`, the attention weight on the target is at least
`1 / (1 + (N - 1) exp (-β Δ))`. -/
theorem inv_le_gibbs (hβ : 0 ≤ β) {μ : ι} {Δ : ℝ}
    (hΔ : ∀ ν, ν ≠ μ → ⟪x ν, ξ⟫ + Δ ≤ ⟪x μ, ξ⟫) :
    (1 + (Fintype.card ι - 1) * exp (-β * Δ))⁻¹ ≤ gibbs β x ξ μ := by
  have h := one_sub_gibbs_le_mul hβ hΔ
  have hN : (1 : ℝ) ≤ Fintype.card ι := by
    exact_mod_cast Fintype.card_pos_iff.2 ⟨μ⟩
  have hpos : 0 < 1 + (Fintype.card ι - 1 : ℝ) * exp (-β * Δ) :=
    add_pos_of_pos_of_nonneg one_pos (mul_nonneg (sub_nonneg.2 hN) (exp_pos _).le)
  rw [inv_eq_one_div, div_le_iff₀ hpos]
  linarith

/-- **Majority attention from the sharp margin condition**: if `(N - 1) exp (-β Δ) < 1`, the
target pattern receives more than half of the attention weight. -/
theorem half_lt_gibbs (hβ : 0 ≤ β) {μ : ι} {Δ : ℝ}
    (hΔ : ∀ ν, ν ≠ μ → ⟪x ν, ξ⟫ + Δ ≤ ⟪x μ, ξ⟫)
    (hcap : (Fintype.card ι - 1 : ℝ) * exp (-β * Δ) < 1) : 1 / 2 < gibbs β x ξ μ := by
  have h := one_sub_gibbs_le_mul hβ hΔ
  have hp := gibbs_pos β x ξ μ
  nlinarith [mul_pos (sub_pos.2 hcap) hp]

end SharpGeneral

section SharpBinary

variable {d : ℕ} {ι : Type*} [Fintype ι] {β : ℝ}

/-- Coordinates of the attention output in `EuclideanSpace ℝ (Fin d)`. -/
theorem update_apply (β : ℝ) (x : ι → EuclideanSpace ℝ (Fin d)) (ξ : EuclideanSpace ℝ (Fin d))
    (k : Fin d) : update β x ξ k = ∑ ν, gibbs β x ξ ν * x ν k := by
  simp [update]

/-- For `±1` patterns (and an arbitrary query), each coordinate of the attention output agrees
in sign with the target `x μ` up to the margin `2 p_μ - 1`, where `p_μ` is the attention weight
on `μ`. -/
theorem two_mul_gibbs_sub_one_le (β : ℝ) {x : ι → EuclideanSpace ℝ (Fin d)}
    (ξ : EuclideanSpace ℝ (Fin d)) (hx : ∀ i k, x i k = 1 ∨ x i k = -1) (μ : ι) (k : Fin d) :
    2 * gibbs β x ξ μ - 1 ≤ update β x ξ k * x μ k := by
  have : Nonempty ι := ⟨μ⟩
  have hsum : update β x ξ k * x μ k + 1 = ∑ ν, gibbs β x ξ ν * (x ν k * x μ k + 1) := by
    rw [update_apply, sum_mul]
    simp only [mul_add, mul_one, sum_add_distrib, sum_gibbs, mul_assoc]
  have hle := single_le_sum (f := fun ν => gibbs β x ξ ν * (x ν k * x μ k + 1))
    (fun ν _ => mul_nonneg (gibbs_pos β x ξ ν).le (by
      rcases hx ν k with h | h <;> rcases hx μ k with h' | h' <;> rw [h, h'] <;> norm_num))
    (mem_univ μ)
  have hμ : x μ k * x μ k = 1 := by
    rcases hx μ k with h | h <;> rw [h] <;> norm_num
  simp only [hμ] at hle
  linarith

/-- **Sharp sufficiency, attention form**: for `±1` patterns, if the target `x μ` receives more
than half of the attention weight, then every coordinate of the attention output has the sign
of the corresponding coordinate of `x μ`. -/
theorem update_apply_mul_pos_of_half_lt_gibbs {x : ι → EuclideanSpace ℝ (Fin d)}
    {ξ : EuclideanSpace ℝ (Fin d)} (hx : ∀ i k, x i k = 1 ∨ x i k = -1) {μ : ι}
    (h : 1 / 2 < gibbs β x ξ μ) (k : Fin d) : 0 < update β x ξ k * x μ k := by
  have := two_mul_gibbs_sub_one_le β ξ hx μ k
  linarith

/-- **Sharp sufficiency, Hamming form**: for `±1` patterns at Hamming distance at least `D`
from `x μ` and a `±1` query within Hamming distance `ρ` of `x μ`, if
`(N - 1) exp (-2 β (D - 2ρ)) < 1`, i.e. `N - 1 < exp (2 β (D - 2ρ))`, then every coordinate of
the attention output has the sign of the corresponding coordinate of `x μ`. The constant `1` is
optimal: see `sharpFamily_retrieval_iff`. -/
theorem update_apply_mul_pos_of_lt_one (hβ : 0 ≤ β) {x : ι → EuclideanSpace ℝ (Fin d)}
    {ξ : EuclideanSpace ℝ (Fin d)} (hx : ∀ i k, x i k = 1 ∨ x i k = -1)
    (hξ : ∀ k, ξ k = 1 ∨ ξ k = -1) {μ : ι} {D ρ : ℕ}
    (hsep : ∀ ν, ν ≠ μ → D ≤ hammingDist (x ν).ofLp (x μ).ofLp)
    (herr : hammingDist (x μ).ofLp ξ.ofLp ≤ ρ)
    (hcap : (Fintype.card ι - 1 : ℝ) * exp (-(2 * β * (D - 2 * ρ))) < 1) (k : Fin d) :
    0 < update β x ξ k * x μ k := by
  have he : -β * (2 * ((D : ℝ) - 2 * ρ)) = -(2 * β * (D - 2 * ρ)) := by ring
  refine update_apply_mul_pos_of_half_lt_gibbs hx (half_lt_gibbs hβ
    (fun ν hν => inner_add_gap_le hx hξ (hsep ν hν) herr) ?_) k
  rwa [he]

/-- **Sharp sufficiency, sign form**: under the hypotheses of `update_apply_mul_pos_of_lt_one`,
taking coordinatewise signs of the attention output returns the stored pattern `x μ` exactly. -/
theorem sign_update_apply_of_lt_one (hβ : 0 ≤ β) {x : ι → EuclideanSpace ℝ (Fin d)}
    {ξ : EuclideanSpace ℝ (Fin d)} (hx : ∀ i k, x i k = 1 ∨ x i k = -1)
    (hξ : ∀ k, ξ k = 1 ∨ ξ k = -1) {μ : ι} {D ρ : ℕ}
    (hsep : ∀ ν, ν ≠ μ → D ≤ hammingDist (x ν).ofLp (x μ).ofLp)
    (herr : hammingDist (x μ).ofLp ξ.ofLp ≤ ρ)
    (hcap : (Fintype.card ι - 1 : ℝ) * exp (-(2 * β * (D - 2 * ρ))) < 1) (k : Fin d) :
    (SignType.sign (update β x ξ k) : ℝ) = x μ k := by
  have h := update_apply_mul_pos_of_lt_one hβ hx hξ hsep herr hcap k
  rcases hx μ k with h' | h' <;> rw [h'] at h ⊢
  · rw [sign_pos (by linarith)]
    simp
  · rw [sign_neg (by linarith)]
    simp

end SharpBinary

section SharpConverse

variable {d : ℕ} {κ : Type*} {β : ℝ}

/-- The `±1` vector with entries `-1` exactly on the coordinates in `S`; `flipPattern ∅` is the
all-ones vector. -/
noncomputable def flipPattern (S : Finset (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  WithLp.toLp 2 fun k => if k ∈ S then -1 else 1

/-- Coordinates of `flipPattern`. -/
theorem flipPattern_apply (S : Finset (Fin d)) (k : Fin d) :
    flipPattern S k = if k ∈ S then -1 else 1 := rfl

/-- `flipPattern S` has entries `±1`. -/
theorem flipPattern_apply_eq (S : Finset (Fin d)) (k : Fin d) :
    flipPattern S k = 1 ∨ flipPattern S k = -1 := by
  by_cases h : k ∈ S <;> simp [flipPattern_apply, h]

/-- Distinct sets of flipped coordinates give distinct patterns. -/
theorem flipPattern_injective : Function.Injective (flipPattern (d := d)) := by
  intro S T h
  ext k
  have hk := congrArg (fun v : EuclideanSpace ℝ (Fin d) => v k) h
  simp only [flipPattern_apply] at hk
  by_cases hS : k ∈ S <;> by_cases hT : k ∈ T <;> simp_all <;> norm_num at hk

/-- `flipPattern S` is at Hamming distance `|S|` from the all-ones vector. -/
theorem hammingDist_flipPattern_empty (S : Finset (Fin d)) :
    hammingDist (flipPattern S).ofLp (flipPattern ∅).ofLp = #S := by
  have : ({k | (flipPattern S).ofLp k ≠ (flipPattern ∅).ofLp k} : Finset (Fin d)) = S := by
    ext k
    by_cases h : k ∈ S
    · simp only [flipPattern, h, mem_filter, mem_univ, true_and, iff_true]
      norm_num
    · simp [flipPattern, h]
  rw [hammingDist, this]

/-- The extremal family for the sharp threshold: the target `none ↦` all-ones, and one
competitor `some j ↦ flipPattern (S j)` for each `j : κ`. -/
noncomputable def sharpFamily (S : κ → Finset (Fin d)) : Option κ → EuclideanSpace ℝ (Fin d) :=
  fun o => flipPattern (o.elim ∅ S)

/-- The patterns of `sharpFamily` have entries `±1`. -/
theorem sharpFamily_apply_eq (S : κ → Finset (Fin d)) (o : Option κ) (k : Fin d) :
    sharpFamily S o k = 1 ∨ sharpFamily S o k = -1 :=
  flipPattern_apply_eq _ k

/-- The patterns of `sharpFamily` are pairwise distinct when the sets `S j` are pairwise
distinct and nonempty. -/
theorem sharpFamily_injective {S : κ → Finset (Fin d)} (hS : Function.Injective S)
    (hne : ∀ j, (S j).Nonempty) : Function.Injective (sharpFamily S) := by
  intro a b h
  have h' := flipPattern_injective h
  cases a <;> cases b
  · rfl
  · exact absurd h'.symm (hne _).ne_empty
  · exact absurd h' (hne _).ne_empty
  · exact congrArg some (hS h')

/-- Every competitor of `sharpFamily` is at Hamming distance exactly `|S j|` from the target. -/
theorem hammingDist_sharpFamily (S : κ → Finset (Fin d)) (j : κ) :
    hammingDist (sharpFamily S (some j)).ofLp (sharpFamily S none).ofLp = #(S j) :=
  hammingDist_flipPattern_empty (S j)

variable [Fintype κ]

/-- For the error-free query, every competitor of `sharpFamily` at distance `D` receives
exactly `exp (-2 β D)` times the attention weight of the target. -/
theorem gibbs_sharpFamily_some (β : ℝ) {S : κ → Finset (Fin d)} {D : ℕ}
    (hS : ∀ j, #(S j) = D) (j : κ) :
    gibbs β (sharpFamily S) (sharpFamily S none) (some j) =
      gibbs β (sharpFamily S) (sharpFamily S none) none * exp (-(2 * β * D)) := by
  rw [gibbs_eq_gibbs_mul_exp β _ _ none (some j),
    inner_eq_sub_hammingDist (sharpFamily_apply_eq S _) (sharpFamily_apply_eq S _),
    inner_eq_sub_hammingDist (sharpFamily_apply_eq S _) (sharpFamily_apply_eq S _),
    hammingDist_sharpFamily, hammingDist_self, hS]
  congr 2
  push_cast
  ring

/-- **Exact attention weight on the target** for the extremal family and the error-free query:
`p = 1 / (1 + (N - 1) exp (-2 β D))` where `N - 1 = Fintype.card κ` is the number of
competitors. -/
theorem gibbs_sharpFamily_none (β : ℝ) {S : κ → Finset (Fin d)} {D : ℕ}
    (hS : ∀ j, #(S j) = D) :
    gibbs β (sharpFamily S) (sharpFamily S none) none =
      (1 + Fintype.card κ * exp (-(2 * β * D)))⁻¹ := by
  have h := sum_gibbs β (sharpFamily S) (sharpFamily S none)
  rw [Fintype.sum_option] at h
  simp only [gibbs_sharpFamily_some β hS, sum_const, card_univ, nsmul_eq_mul] at h
  exact eq_inv_of_mul_eq_one_left (by linarith)

/-- **Exact attention output at a commonly flipped coordinate** for the extremal family and the
error-free query: if every competitor flips coordinate `k₀`, then
`update k₀ = (1 - (N - 1) exp (-2 β D)) / (1 + (N - 1) exp (-2 β D))`. -/
theorem update_sharpFamily_apply (β : ℝ) {S : κ → Finset (Fin d)} {D : ℕ} {k₀ : Fin d}
    (hS : ∀ j, #(S j) = D) (hk : ∀ j, k₀ ∈ S j) :
    update β (sharpFamily S) (sharpFamily S none) k₀ =
      (1 - Fintype.card κ * exp (-(2 * β * D))) / (1 + Fintype.card κ * exp (-(2 * β * D))) := by
  have h1 : sharpFamily S none k₀ = 1 := by simp [sharpFamily, flipPattern_apply]
  have h2 : ∀ j, sharpFamily S (some j) k₀ = -1 := fun j => by
    simp [sharpFamily, flipPattern_apply, hk j]
  rw [update_apply, Fintype.sum_option]
  simp only [h1, h2, gibbs_sharpFamily_some β hS, gibbs_sharpFamily_none β hS, sum_const,
    card_univ, nsmul_eq_mul]
  rw [div_eq_mul_inv]
  ring

/-- **Converse (failure above the threshold)**: for the extremal family — target all-ones, every
competitor at Hamming distance exactly `D` from the target and flipping coordinate `k₀` — and
the error-free query `ξ = x μ`, if `(N - 1) exp (-2 β D) ≥ 1` then the attention output at `k₀`
does *not* have the sign of the target. -/
theorem update_sharpFamily_apply_mul_nonpos (β : ℝ) {S : κ → Finset (Fin d)} {D : ℕ}
    {k₀ : Fin d} (hS : ∀ j, #(S j) = D) (hk : ∀ j, k₀ ∈ S j)
    (hcap : 1 ≤ (Fintype.card (Option κ) - 1 : ℝ) * exp (-(2 * β * D))) :
    update β (sharpFamily S) (sharpFamily S none) k₀ * sharpFamily S none k₀ ≤ 0 := by
  have h1 : sharpFamily S none k₀ = 1 := by simp [sharpFamily, flipPattern_apply]
  have hcard : (Fintype.card (Option κ) - 1 : ℝ) = Fintype.card κ := by
    rw [Fintype.card_option]
    push_cast
    ring
  rw [hcard] at hcap
  rw [update_sharpFamily_apply β hS hk, h1, mul_one]
  exact div_nonpos_of_nonpos_of_nonneg (by linarith) (by positivity)

/-- **Sharp capacity threshold.** For the extremal family (`N = card κ + 1` patterns with `±1`
entries, every competitor at Hamming distance exactly `D` from the target and flipping a common
coordinate `k₀`) and the error-free query (`ρ = 0`), one attention step recovers the sign
pattern of the target *if and only if* `(N - 1) exp (-2 β D) < 1`, i.e.
`N - 1 < exp (2 β D)`.

Together with `update_apply_mul_pos_of_lt_one` this shows: under Hamming separation `D` from
the target and at most `ρ` query errors, one-step sign retrieval is guaranteed whenever
`N - 1 < exp (2 β (D - 2ρ))`, and at `ρ = 0` no weaker condition of this form suffices. The
competitors of the extremal family may be closer than `D` to each other: the threshold is sharp
for the hypothesis actually used in the sufficiency theorem, separation from the target only. -/
theorem sharpFamily_retrieval_iff (hβ : 0 ≤ β) {S : κ → Finset (Fin d)} {D : ℕ} {k₀ : Fin d}
    (hS : ∀ j, #(S j) = D) (hk : ∀ j, k₀ ∈ S j) :
    (∀ k, 0 < update β (sharpFamily S) (sharpFamily S none) k * sharpFamily S none k) ↔
      (Fintype.card (Option κ) - 1 : ℝ) * exp (-(2 * β * D)) < 1 := by
  refine ⟨fun h => ?_, fun h k => ?_⟩
  · by_contra hcap
    exact absurd (h k₀) (not_lt.2 (update_sharpFamily_apply_mul_nonpos β hS hk (not_lt.1 hcap)))
  · refine update_apply_mul_pos_of_lt_one (D := D) (ρ := 0) hβ (sharpFamily_apply_eq S)
      (sharpFamily_apply_eq S none) (fun ν hν => ?_) (by simp) (by simpa using h) k
    cases ν with
    | none => exact absurd rfl hν
    | some j => rw [hammingDist_sharpFamily, hS]

/-- **Existence of extremal families**: for `1 ≤ D ≤ d` and any number
`n ≤ (d - 1).choose (D - 1)` of competitors there are `n + 1` pairwise distinct `±1` patterns in
dimension `d`, all competitors at Hamming distance exactly `D` from the target `x none`, for
which one-step sign retrieval from the error-free query holds if and only if
`n exp (-2 β D) < 1`. -/
theorem exists_sharp_patterns {d D n : ℕ} (hD : 0 < D) (hDd : D ≤ d)
    (hn : n ≤ (d - 1).choose (D - 1)) :
    ∃ x : Option (Fin n) → EuclideanSpace ℝ (Fin d), Function.Injective x ∧
      (∀ i k, x i k = 1 ∨ x i k = -1) ∧
      (∀ ν, ν ≠ none → hammingDist (x ν).ofLp (x none).ofLp = D) ∧
      ∀ β : ℝ, 0 ≤ β →
        ((∀ k, 0 < update β x (x none) k * x none k) ↔ (n : ℝ) * exp (-(2 * β * D)) < 1) := by
  classical
  let k₀ : Fin d := ⟨0, by omega⟩
  let T : Finset (Finset (Fin d)) := (powersetCard (D - 1) (univ.erase k₀)).image (insert k₀)
  have hT : ∀ s ∈ T, #s = D ∧ k₀ ∈ s := by
    intro s hs
    obtain ⟨a, ha, rfl⟩ := mem_image.1 hs
    obtain ⟨ha1, ha2⟩ := mem_powersetCard.1 ha
    have hk₀ : k₀ ∉ a := fun h => notMem_erase k₀ univ (ha1 h)
    exact ⟨by rw [card_insert_of_notMem hk₀, ha2]; omega, mem_insert_self _ _⟩
  have hcardT : #T = (d - 1).choose (D - 1) := by
    rw [card_image_of_injOn, card_powersetCard, card_erase_of_mem (mem_univ _), card_univ,
      Fintype.card_fin]
    intro a ha b hb hab
    have ha' : k₀ ∉ a := fun h => notMem_erase k₀ univ ((mem_powersetCard.1 ha).1 h)
    have hb' : k₀ ∉ b := fun h => notMem_erase k₀ univ ((mem_powersetCard.1 hb).1 h)
    have := congrArg (fun s => s.erase k₀) hab
    simpa [erase_insert ha', erase_insert hb'] using this
  obtain ⟨e⟩ : Nonempty (Fin n ↪ T) :=
    Function.Embedding.nonempty_of_card_le (by simpa [hcardT] using hn)
  let S : Fin n → Finset (Fin d) := fun j => (e j).1
  have hS : ∀ j, #(S j) = D := fun j => (hT _ (e j).2).1
  have hk : ∀ j, k₀ ∈ S j := fun j => (hT _ (e j).2).2
  refine ⟨sharpFamily S, sharpFamily_injective (Subtype.val_injective.comp e.injective)
    (fun j => ⟨k₀, hk j⟩), sharpFamily_apply_eq S, fun ν hν => ?_, fun β hβ => ?_⟩
  · cases ν with
    | none => exact absurd rfl hν
    | some j => rw [hammingDist_sharpFamily, hS]
  · rw [sharpFamily_retrieval_iff hβ hS hk, Fintype.card_option, Fintype.card_fin]
    push_cast
    rw [add_sub_cancel_right]

end SharpConverse

end RigorousNN.NN.Hopfield
