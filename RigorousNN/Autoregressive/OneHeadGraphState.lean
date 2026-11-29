/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.SparseGraphAttention
import RigorousNN.Autoregressive.SparseSubsetRead
import RigorousNN.Autoregressive.SparseSubsetHead

/-!
# One standard softmax head for bounded-degree graph phases

Relative to a shared row shift, the head assigns score zero to precisely the
earlier neighbors and a negative upper bound to all other positions, including BOS.
At fixed gain log 17, multiplying its scalar average by the number of targets
gives the neighbor-bit count to within one eighth. A shared finite ReLU staircase
recovers this integer exactly. The final phase map is normalized on every real
hidden value. The positional powers and query coefficients may grow with the
site indices.
-/

namespace RigorousNN.Autoregressive

private def earlierAddress {n : ℕ} (Q : Fin n → Fin n → ZMod 2) (i : Fin n) :
    earlierNeighbors Q i ↪ Fin (i.val + 1) where
  toFun j := (⟨j.val.val, (Finset.mem_filter.mp j.property).2.1⟩ : Fin i).succ
  inj' := by
    intro x y h
    exact Subtype.ext (Fin.ext (Fin.mk.inj (Fin.succ_injective _ h)))

/-- The target set contains one address per earlier graph neighbor. The
constant zero element is a sentinel and never belongs to this set. -/
def graphTargetSet {n : ℕ} (Q : Fin n → Fin n → ZMod 2) (i : Fin n) :
    Finset (Fin (i.val + 1)) :=
  Finset.univ.map (earlierAddress Q i)

theorem graphTargetSet_card {n : ℕ} (Q : Fin n → Fin n → ZMod 2) (i : Fin n) :
    (graphTargetSet Q i).card = (earlierNeighbors Q i).card := by
  rw [graphTargetSet, Finset.card_map, Finset.card_univ, Fintype.card_coe]

private theorem graphTargetSet_sum {n : ℕ} (Q : Fin n → Fin n → ZMod 2) (v : Fin n → Fin 2)
    (i : Fin n) :
    (∑ j ∈ graphTargetSet Q i,
      (addressedBit (fun j : Fin i => v ⟨j.val, j.isLt.trans i.isLt⟩) j).val) =
      ∑ j ∈ earlierNeighbors Q i, (v j).val := by
  rw [graphTargetSet, Finset.sum_map]
  have he (j : earlierNeighbors Q i) :
      addressedBit (fun j : Fin i => v ⟨j.val, j.isLt.trans i.isLt⟩) (earlierAddress Q i j) =
        v j.val := addressedBit_succ _ _
  simp_rw [he]
  exact Finset.sum_coe_sort (earlierNeighbors Q i) (fun j => (v j).val)

/-- A single positive gain controls all lengths and all finite degree bounds. -/
noncomputable def graphSubsetGain : ℝ := Real.log 17

theorem graphSubsetGain_nonneg : 0 ≤ graphSubsetGain := Real.log_nonneg (by norm_num)

/-- With a target as an anchor, every other target contributes a squared factor
at least one to an off-target distance product. Summing the two-sided geometric
tail around this anchor bounds the total error independent of length and degree. -/
private theorem graphSubsetGain_mass {m : ℕ} (S : Finset (Fin m)) (hS : S.Nonempty) :
    ∑ j ∈ Sᶜ, Real.exp (sparseSubsetScore S graphSubsetGain j) ≤ 1 / 8 := by
  obtain ⟨a, ha⟩ := hS
  let q : ℝ := 1 / 17
  have heq : Real.exp (-graphSubsetGain) = q := by
    simp [graphSubsetGain, Real.exp_neg, Real.exp_log (by norm_num : (0 : ℝ) < 17), q, one_div]
  have hweight (j : Fin m) (hj : j ∈ Sᶜ) :
      Real.exp (sparseSubsetScore S graphSubsetGain j) ≤ q ^ Nat.dist a.val j.val := by
    calc
      _ ≤ Real.exp (-graphSubsetGain * (Nat.dist j.val a.val : ℝ)) :=
        Real.exp_le_exp.mpr (sparseSubsetScore_le_anchor S graphSubsetGain graphSubsetGain_nonneg ha
          (Finset.mem_compl.mp hj))
      _ = _ := by rw [Nat.dist_comm, ← heq, ← Real.exp_nat_mul]; congr 1; ring
  have hsub : Sᶜ ⊆ Finset.univ.erase a := by
    intro j hj
    exact Finset.mem_erase.mpr ⟨fun he => Finset.mem_compl.mp hj (he ▸ ha), Finset.mem_univ _⟩
  have hfull := Attention.radial_mass_le q (by norm_num [q]) (by norm_num [q]) a
  have hratio : 2 * (q / (1 - q)) = 1 / 8 := by norm_num [q]
  rw [hratio] at hfull
  calc
    _ ≤ ∑ j ∈ Sᶜ, q ^ Nat.dist a.val j.val := Finset.sum_le_sum hweight
    _ ≤ ∑ j ∈ Finset.univ.erase a, q ^ Nat.dist a.val j.val :=
      Finset.sum_le_sum_of_subset_of_nonneg hsub (fun j _ _ => pow_nonneg (by norm_num [q]) _)
    _ ≤ _ := by
      rw [Finset.sum_erase_eq_sub (Finset.mem_univ a), Nat.dist_self, pow_zero]
      linarith only [hfull]

/-- The only position-dependent coefficient in the phase readout is the known
number of selected addresses. Two scalar ReLU hinges per possible count recover
the integer under the proved error budget. -/
noncomputable def oneHeadGraphReadout (H targets : ℕ) (y : Fin 1 → ℝ) (s : Fin 2) : ℂ :=
  Complex.invSqrtTwo * Complex.exp
    (((s.val : ℝ) * subsetCountRound H ((targets : ℝ) * y 0) : ℝ) * (Real.pi * Complex.I))

private theorem oneHeadGraphReadout_norm (H targets : ℕ) (y : Fin 1 → ℝ) :
    ∑ s, ‖oneHeadGraphReadout H targets y s‖ ^ 2 = 1 := by
  have hθ (θ : ℝ) : ‖Complex.exp ((θ : ℂ) * (Real.pi * Complex.I))‖ = 1 := by
    simp [Complex.norm_exp, Complex.mul_re]
  have hr : ‖Complex.invSqrtTwo‖ ^ 2 = 1 / 2 := by
    simpa [Complex.invSqrtTwo] using Complex.norm_invSqrt_sq (by norm_num : (0 : ℝ) ≤ 2)
  rw [Fin.sum_univ_two]
  simp only [oneHeadGraphReadout, norm_mul, hθ, mul_one, hr]
  norm_num

/-- Single standard-softmax head with a scalar value and a fixed-width ReLU
counting circuit. At degree H the query/key dimension is 2H. -/
noncomputable def oneHeadGraphAttention {n H : ℕ} (Q : Fin n → Fin n → ZMod 2) :
    CausalTransformerQS n 1 (2 * H) 1 where
  heads _ := (centeredSubsetHead H (graphTargetSet Q) graphSubsetGain).toHead
  outWeight _ _ := 1
  readout i := oneHeadGraphReadout H (graphTargetSet Q i).card
  readout_norm_sq _ := oneHeadGraphReadout_norm _ _

private theorem headCount_estimate {n H : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (hdeg : ∀ i, (earlierNeighbors Q i).card ≤ H) (v : Fin n → Fin 2) (i : Fin n) :
    |((graphTargetSet Q i).card : ℝ) *
      (oneHeadGraphAttention (H := H) Q).prefixContext i (prefixOf v i) 0 -
        ((∑ j ∈ earlierNeighbors Q i, (v j).val : ℕ) : ℝ)| ≤ 1 / 8 := by
  let S := graphTargetSet Q i
  let p (j : Fin i) := v ⟨j.val, j.isLt.trans i.isLt⟩
  let x (j : Fin (i.val + 1)) : ℝ := (addressedBit p j).val
  have hsize : S.card ≤ H := by simpa [S, graphTargetSet_card] using hdeg i
  have hh (j : Fin (i.val + 1)) (hj : j ∈ S) := sparseSubsetScore_hit S graphSubsetGain hj
  have hx (j : Fin (i.val + 1)) : 0 ≤ x j ∧ x j ≤ 1 :=
    ⟨Nat.cast_nonneg _, by dsimp [x]; exact_mod_cast Nat.le_of_lt_succ (addressedBit p j).isLt⟩
  have hs : ∑ j ∈ S, x j = ((∑ j ∈ earlierNeighbors Q i, (v j).val : ℕ) : ℝ) := by
    dsimp only [x, p, S]
    exact_mod_cast graphTargetSet_sum Q v i
  have hctx : (oneHeadGraphAttention (H := H) Q).prefixContext i p 0 =
      softmaxAverage (sparseSubsetScore S graphSubsetGain) x := by
    simp only [CausalTransformerQS.prefixContext, CausalTransformerQS.context_apply,
      oneHeadGraphAttention, SoftmaxHeadTable.toHead_attend, prefixOf_padPrefix,
      one_mul, Fin.sum_univ_one]
    exact centeredSubsetHead_eval_eq H (graphTargetSet Q) graphSubsetGain i p hsize
  change |(S.card : ℝ) * (oneHeadGraphAttention (H := H) Q).prefixContext i p 0 - _| ≤ _
  rw [hctx, ← hs]
  by_cases hS : S.Nonempty
  · exact (subset_scaled_average_error_of_mass S _ x hh hx).trans (graphSubsetGain_mass S hS)
  · rw [Finset.not_nonempty_iff_eq_empty.mp hS]
    norm_num

private theorem neighbor_count_le {n H : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (hdeg : ∀ i, (earlierNeighbors Q i).card ≤ H) (v : Fin n → Fin 2) (i : Fin n) :
    (∑ j ∈ earlierNeighbors Q i, (v j).val) ≤ H := by
  calc
    _ ≤ ∑ _j ∈ earlierNeighbors Q i, 1 :=
      Finset.sum_le_sum fun j _ => Nat.le_of_lt_succ (v j).isLt
    _ = (earlierNeighbors Q i).card := by simp
    _ ≤ _ := hdeg i

private theorem phase_from_count {n H : ℕ} (Q : Fin n → Fin n → ZMod 2) (v : Fin n → Fin 2)
    (i : Fin n) (y : Fin 1 → ℝ)
    (hy : subsetCountRound H ((graphTargetSet Q i).card * y 0) =
      ((∑ j ∈ earlierNeighbors Q i, (v j).val : ℕ) : ℝ)) :
    oneHeadGraphReadout H (graphTargetSet Q i).card y (v i) =
      Complex.invSqrtTwo * ∏ j ∈ earlierNeighbors Q i, (-1 : ℂ) ^ ((v j).val * (v i).val) := by
  rw [oneHeadGraphReadout, hy, ← Nat.cast_mul, Complex.ofReal_natCast, Stabilizer.exp_nat_mul_pi_I]
  congr 1
  rw [Finset.mul_sum, ← Finset.prod_pow_eq_pow_sum]
  exact Finset.prod_congr rfl fun j _ => by rw [Nat.mul_comm]

/-- One scalar-valued head and a 2H-ReLU count readout exactly represent every
graph of backward degree at most H. -/
theorem oneHeadGraphAttention_eval {n H : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (hdeg : ∀ i, (earlierNeighbors Q i).card ≤ H) (v : Fin n → Fin 2) :
    (oneHeadGraphAttention (H := H) Q).eval v = (quadraticPhaseTransformer Q).eval v := by
  rw [← sparseGraphAttention_eval Q hdeg]
  simp only [CausalTransformerQS.eval_eq_prod_condAmp]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [sparseGraphAttention_conditional]
  apply phase_from_count
  exact subsetCountRound_exact H _ (neighbor_count_le Q hdeg v i) _
    (headCount_estimate Q hdeg v i)


/-- Supply an approximate scalar head output at each causal prefix and apply
the fixed count readout and the globally normalized product. -/
noncomputable def computedOneHeadState {n H : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (y : (i : Fin n) → (Fin i → Fin 2) → ℝ) (v : Fin n → Fin 2) : ℂ :=
  ∏ i, oneHeadGraphReadout H (graphTargetSet Q i).card
    (fun _ => y i (fun j => v ⟨j.val, j.isLt.trans i.isLt⟩)) (v i)

/-- Additive errors of one eighth of a count, after multiplying the scalar
average by the number of target neighbors, preserve the whole state exactly.
An empty neighbor set has zero multiplier and permits arbitrary head error. -/
theorem oneHeadGraphAttention_robust_scaled {n H : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (hdeg : ∀ i, (earlierNeighbors Q i).card ≤ H) (y : (i : Fin n) → (Fin i → Fin 2) → ℝ)
    (hy : ∀ i p, ((graphTargetSet Q i).card : ℝ) *
      |y i p - (oneHeadGraphAttention (H := H) Q).prefixContext i p 0| ≤ 1 / 8)
    (v : Fin n → Fin 2) :
    computedOneHeadState (H := H) Q y v = (quadraticPhaseTransformer Q).eval v := by
  rw [← sparseGraphAttention_eval Q hdeg]
  rw [CausalTransformerQS.eval_eq_prod_condAmp]
  unfold computedOneHeadState
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [sparseGraphAttention_conditional]
  apply phase_from_count
  apply subsetCountRound_exact_quarter H _ (neighbor_count_le Q hdeg v i)
  let c : ℝ := (graphTargetSet Q i).card
  let p (j : Fin i) := v ⟨j.val, j.isLt.trans i.isLt⟩
  let z := (oneHeadGraphAttention (H := H) Q).prefixContext i p 0
  let target : ℝ := (∑ j ∈ earlierNeighbors Q i, (v j).val : ℕ)
  change |c * y i p - target| ≤ _
  have hnoise : |c * y i p - c * z| ≤ 1 / 8 := by
    rw [← mul_sub, abs_mul, abs_of_nonneg (show 0 ≤ c by dsimp [c]; positivity)]
    exact hy i p
  have hbase : |c * z - target| ≤ 1 / 8 := headCount_estimate Q hdeg v i
  linarith only [abs_sub_le (c * y i p) (c * z) target, hnoise, hbase]

/-- At positive degree bound H, error of 1/(8H) in the single head output,
simultaneously at every prefix, preserves every normalized graph amplitude. -/
theorem oneHeadGraphAttention_robust {n H : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (hdeg : ∀ i, (earlierNeighbors Q i).card ≤ H) (hH : 0 < H)
    (y : (i : Fin n) → (Fin i → Fin 2) → ℝ)
    (hy : ∀ i p, |y i p - (oneHeadGraphAttention (H := H) Q).prefixContext i p 0| ≤
      1 / (8 * (H : ℝ))) (v : Fin n → Fin 2) :
    computedOneHeadState (H := H) Q y v = (quadraticPhaseTransformer Q).eval v := by
  refine oneHeadGraphAttention_robust_scaled Q hdeg y ?_ v
  intro i p
  have hc : ((graphTargetSet Q i).card : ℝ) ≤ H := by
    rw [graphTargetSet_card]
    exact_mod_cast hdeg i
  have hpos : (0 : ℝ) < H := by exact_mod_cast hH
  calc
    _ ≤ (H : ℝ) * (1 / (8 * (H : ℝ))) :=
      mul_le_mul hc (hy i p) (abs_nonneg _) hpos.le
    _ = _ := by field_simp [hpos.ne']

end RigorousNN.Autoregressive
