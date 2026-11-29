/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Scaling.ComputeComparison

/-!
# The DeepSeek papers against the scaling and compute models

Theorems about the numbers of *DeepSeek LLM* (arXiv:2401.02954), *DeepSeek-V2*
(arXiv:2405.04434), *DeepSeek-V3* (arXiv:2412.19437) and *DeepSeek-R1* (arXiv:2501.12948)
recorded in `RigorousNN.Scaling.Data`.

## The operation count

*DeepSeek LLM* measures the model scale by the operations per token
`M = 72 · L · d ^ 2 + 12 · L · d · T`, which is the count `6 · N + 12 · L · H · Q · T` of
`RigorousNN.Scaling.Arch` for the standard shape
(`Arch.trainFlopsPerToken_bodyParams_of_isStandard`).

* `deepseek_scaleTable` — `12 · L · d ^ 2`, `12 · L · d ^ 2 + vocab · d` and `M` reproduce the
  seven rows of the printed table within 0.5%.
* `deepseek_scaleTable_ratios` — the ratios `6N₁/M` and `6N₂/M` computed from these formulas
  are within `0.01` of the printed ones.
* `deepseek_ratio_formula` — `6N₁/M = 1 / (1 + T / (6 · d))`.

## The laws

* `deepseek_allocation` — the exponents sum to one and `M_base · D_base` is within `0.001`
  of one, as `M_opt · D_opt = C` requires; every row of the table of exponents sums to one.
* `deepseek_lr_7B`, `deepseek_lr_67B` — the learning-rate law at the compute of the two
  models gives values in `[4.2, 4.3] · 10⁻⁴` and `[3.1, 3.15] · 10⁻⁴`; the models use
  `4.2 · 10⁻⁴` and `3.2 · 10⁻⁴`.
* `deepseek_batch_7B`, `deepseek_batch_67B` — the batch-size law gives between 96% and 100%
  of the batch of the 7B model, and between 108% and 113% of the batch of the 67B model.
* `deepseek_tokens_7B`, `deepseek_tokens_67B` — the 7B model is trained on at least four
  times, and the 67B model on between 1.25 and 1.4 times, the number of tokens that the
  allocation law assigns to its compute.

## Clusters and costs

* `deepseekV3_gpuHours`, `deepseekV3_costs`, `deepseekV3_duration` — the cluster size and
  days per trillion tokens give the stated GPU-hours within 2%; the stages, totals and
  dollar costs are consistent; pre-training takes less than 61 days.
* `deepseekV3_throughput`, `deepseekV3_utilization` — between 1543 and 1544 tokens per second
  and GPU; with six operations per activated parameter and the peak rate quoted for the H100
  this is a utilization between 34% and 35%.
* `deepseekV3_vs_llama` — per GPU, the run performs between 2.30 and 2.31 times the
  `6 · N · D` operations of the LLaMA-65B run.
* `deepseek_tokensPerParam` — DeepSeek-V3 has 400 tokens per activated parameter and between
  20 and 22.5 tokens per parameter in total.
* `deepseekR1_costs` — GPUs times hours give the tabulated GPU-hours of DeepSeek-R1 within
  1%, and the totals and dollar costs are consistent.
-/

namespace RigorousNN
namespace Scaling
namespace Comparison

open Data

/-! ## The operation count -/

/-- Non-embedding operations per token of *DeepSeek LLM*:
`M = 72 · L · d ^ 2 + 12 · L · d · T`. -/
def deepseekM (L d T : ℕ) : ℕ := 72 * L * d ^ 2 + 12 * L * d * T

/-- **The table of model-scale representations.** `N₁ = 12 · L · d ^ 2`,
`N₂ = N₁ + vocab · d` and `M` reproduce the printed values within 0.5%. -/
theorem deepseek_scaleTable : ∀ r ∈ DeepSeek.scaleTable,
    |(12 * r.layers * r.dModel ^ 2 : ℚ) - r.n1| ≤ r.n1 / 200 ∧
      |(12 * r.layers * r.dModel ^ 2 + DeepSeek.tableVocab * r.dModel : ℚ) - r.n2| ≤
        r.n2 / 200 ∧
      |(deepseekM r.layers r.dModel DeepSeek.tableSeqLen : ℚ) - r.m| ≤ r.m / 200 := by
  simp only [DeepSeek.scaleTable, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    norm_num [deepseekM, DeepSeek.tableVocab, DeepSeek.tableSeqLen, abs_le]

/-- The ratios `6N₁/M` and `6N₂/M` computed from the formulas are within `0.01` of the printed
ones. -/
theorem deepseek_scaleTable_ratios : ∀ r ∈ DeepSeek.scaleTable,
    |(6 * (12 * r.layers * r.dModel ^ 2) : ℚ) / deepseekM r.layers r.dModel DeepSeek.tableSeqLen
        - r.ratio1| < 0.01 ∧
      |(6 * (12 * r.layers * r.dModel ^ 2 + DeepSeek.tableVocab * r.dModel) : ℚ) /
          deepseekM r.layers r.dModel DeepSeek.tableSeqLen - r.ratio2| < 0.01 := by
  simp only [DeepSeek.scaleTable, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    norm_num [deepseekM, DeepSeek.tableVocab, DeepSeek.tableSeqLen, abs_lt]

/-- The ratio `6N₁/M` is `1 / (1 + T / (6 · d))`. -/
theorem deepseek_ratio_formula {L d T : ℕ} (hL : 0 < L) (hd : 0 < d) :
    (6 * (12 * L * d ^ 2) : ℚ) / deepseekM L d T = 1 / (1 + (T : ℚ) / (6 * d)) := by
  have hL' : (0 : ℚ) < L := Nat.cast_pos.mpr hL
  have hd' : (0 : ℚ) < d := Nat.cast_pos.mpr hd
  have hT : (0 : ℚ) ≤ T := Nat.cast_nonneg T
  unfold deepseekM
  push_cast
  have h1 : (0 : ℚ) < 72 * L * d ^ 2 + 12 * L * d * T := by positivity
  have h2 : (0 : ℚ) < 1 + (T : ℚ) / (6 * d) := by positivity
  rw [div_eq_div_iff h1.ne' h2.ne']
  field_simp
  ring

/-! ## The laws -/

/-- The allocation law is consistent with `M_opt · D_opt = C`: the exponents sum to one, the
product of the coefficients is within `0.001` of one, and every row of the table of
exponents sums to one. -/
theorem deepseek_allocation :
    DeepSeek.allocA + DeepSeek.allocB = 1 ∧ |DeepSeek.mBase * DeepSeek.dBase - 1| ≤ 0.001 ∧
      ∀ r ∈ DeepSeek.allocationTable, r.2.1 + r.2.2 = 1 := by
  refine ⟨by norm_num [DeepSeek.allocA, DeepSeek.allocB],
    by norm_num [DeepSeek.mBase, DeepSeek.dBase, abs_le], ?_⟩
  simp only [DeepSeek.allocationTable, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> norm_num

/-- Training compute `C = M · D` of a *DeepSeek LLM* model. -/
def deepseekCompute (s : DeepSeek.LLMSpec) : ℚ := deepseekM s.layers s.dModel s.ctx * s.tokens

theorem deepseekCompute_7B :
    ((deepseekCompute DeepSeek.llm7B : ℚ) : ℝ) = 84557168640000000000000 := by
  norm_num [deepseekCompute, deepseekM, DeepSeek.llm7B]

theorem deepseekCompute_67B :
    ((deepseekCompute DeepSeek.llm67B : ℚ) : ℝ) = 994553364480000000000000 := by
  norm_num [deepseekCompute, deepseekM, DeepSeek.llm67B]

/-- The learning-rate law `η = 0.3118 · C ^ (-0.1250)`. -/
noncomputable def deepseekLr (C : ℝ) : ℝ :=
  (DeepSeek.lrCoeff : ℝ) * C ^ (-(DeepSeek.lrExponent : ℝ))

theorem deepseekLr_eq (C : ℝ) :
    deepseekLr C = 0.3118 * C ^ (-(((1 : ℕ) : ℝ) / ((8 : ℕ) : ℝ))) := by
  unfold deepseekLr
  norm_num [DeepSeek.lrCoeff, DeepSeek.lrExponent]

/-- **Learning rate of the 7B model.** The law gives a value between `4.2 · 10⁻⁴` and
`4.3 · 10⁻⁴`; the model uses `4.2 · 10⁻⁴`. -/
theorem deepseek_lr_7B :
    4.2e-4 ≤ deepseekLr (deepseekCompute DeepSeek.llm7B) ∧
      deepseekLr (deepseekCompute DeepSeek.llm7B) ≤ 4.3e-4 ∧ DeepSeek.llm7B.lr = 4.2e-4 := by
  rw [deepseekLr_eq, deepseekCompute_7B]
  have hhi : (84557168640000000000000 : ℝ) ^ (-(((1 : ℕ) : ℝ) / ((8 : ℕ) : ℝ))) ≤
      (726 : ℝ)⁻¹ := rpow_neg_natDiv_le (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hlo : (742 : ℝ)⁻¹ ≤
      (84557168640000000000000 : ℝ) ^ (-(((1 : ℕ) : ℝ) / ((8 : ℕ) : ℝ))) :=
    le_rpow_neg_natDiv (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have e1 : (4.2e-4 : ℝ) ≤ 0.3118 * (742 : ℝ)⁻¹ := by norm_num
  have e2 : (0.3118 : ℝ) * (726 : ℝ)⁻¹ ≤ 4.3e-4 := by norm_num
  refine ⟨by linarith, by linarith, by norm_num [DeepSeek.llm7B]⟩

/-- **Learning rate of the 67B model.** The law gives a value between `3.1 · 10⁻⁴` and
`3.15 · 10⁻⁴`; the model uses `3.2 · 10⁻⁴`. -/
theorem deepseek_lr_67B :
    3.1e-4 ≤ deepseekLr (deepseekCompute DeepSeek.llm67B) ∧
      deepseekLr (deepseekCompute DeepSeek.llm67B) ≤ 3.15e-4 ∧
      DeepSeek.llm67B.lr = 3.2e-4 := by
  rw [deepseekLr_eq, deepseekCompute_67B]
  have hhi : (994553364480000000000000 : ℝ) ^ (-(((1 : ℕ) : ℝ) / ((8 : ℕ) : ℝ))) ≤
      (990 : ℝ)⁻¹ := rpow_neg_natDiv_le (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hlo : (1001 : ℝ)⁻¹ ≤
      (994553364480000000000000 : ℝ) ^ (-(((1 : ℕ) : ℝ) / ((8 : ℕ) : ℝ))) :=
    le_rpow_neg_natDiv (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have e1 : (3.1e-4 : ℝ) ≤ 0.3118 * (1001 : ℝ)⁻¹ := by norm_num
  have e2 : (0.3118 : ℝ) * (990 : ℝ)⁻¹ ≤ 3.15e-4 := by norm_num
  refine ⟨by linarith, by linarith, by norm_num [DeepSeek.llm67B]⟩

/-- The batch-size law `B = 0.2920 · C ^ 0.3271`, in tokens. -/
noncomputable def deepseekBatch (C : ℝ) : ℝ :=
  (DeepSeek.batchCoeff : ℝ) * C ^ (DeepSeek.batchExponent : ℝ)

/-- The batch-size law lies between `0.292 · C ^ (327/1000)` and `0.292 · C ^ (131/400)`
for `C ≥ 1`. -/
theorem deepseekBatch_bounds {C : ℝ} (hC : 1 ≤ C) :
    0.292 * C ^ (((327 : ℕ) : ℝ) / ((1000 : ℕ) : ℝ)) ≤ deepseekBatch C ∧
      deepseekBatch C ≤ 0.292 * C ^ (((131 : ℕ) : ℝ) / ((400 : ℕ) : ℝ)) := by
  unfold deepseekBatch
  have hc : ((DeepSeek.batchCoeff : ℚ) : ℝ) = 0.292 := by norm_num [DeepSeek.batchCoeff]
  have h1 : C ^ (((327 : ℕ) : ℝ) / ((1000 : ℕ) : ℝ)) ≤ C ^ ((DeepSeek.batchExponent : ℚ) : ℝ) :=
    Real.rpow_le_rpow_of_exponent_le hC (by norm_num [DeepSeek.batchExponent])
  have h2 : C ^ ((DeepSeek.batchExponent : ℚ) : ℝ) ≤ C ^ (((131 : ℕ) : ℝ) / ((400 : ℕ) : ℝ)) :=
    Real.rpow_le_rpow_of_exponent_le hC (by norm_num [DeepSeek.batchExponent])
  rw [hc]
  constructor <;> linarith

/-- Tokens per batch of a *DeepSeek LLM* model. -/
def deepseekBatchTokens (s : DeepSeek.LLMSpec) : ℚ := s.batchSeqs * s.ctx

/-- **Batch size of the 7B model.** The law gives between 96% and 100% of the batch used. -/
theorem deepseek_batch_7B :
    0.96 * (deepseekBatchTokens DeepSeek.llm7B : ℝ) ≤
        deepseekBatch (deepseekCompute DeepSeek.llm7B) ∧
      deepseekBatch (deepseekCompute DeepSeek.llm7B) ≤
        (deepseekBatchTokens DeepSeek.llm7B : ℝ) := by
  rw [deepseekCompute_7B]
  have hb := deepseekBatch_bounds (C := 84557168640000000000000) (by norm_num)
  have hlo : (31200000 : ℝ) ≤
      (84557168640000000000000 : ℝ) ^ (((327 : ℕ) : ℝ) / ((1000 : ℕ) : ℝ)) := by
    refine le_rpow_natDiv (by norm_num) (by norm_num) ?_
    rw [show (1000 : ℕ) = 10 * 10 * 10 by norm_num, show (327 : ℕ) = 109 * 3 by norm_num,
      pow_mul, pow_mul, pow_mul]
    norm_num
  have hhi : (84557168640000000000000 : ℝ) ^ (((131 : ℕ) : ℝ) / ((400 : ℕ) : ℝ)) ≤
      32300000 := by
    refine rpow_natDiv_le (by norm_num) (by norm_num) (by norm_num) ?_
    rw [show (400 : ℕ) = 20 * 20 by norm_num, pow_mul]
    norm_num
  have ht : ((deepseekBatchTokens DeepSeek.llm7B : ℚ) : ℝ) = 9437184 := by
    norm_num [deepseekBatchTokens, DeepSeek.llm7B]
  rw [ht]
  constructor <;> linarith [hb.1, hb.2]

/-- **Batch size of the 67B model.** The law gives between 108% and 113% of the batch
used. -/
theorem deepseek_batch_67B :
    1.08 * (deepseekBatchTokens DeepSeek.llm67B : ℝ) ≤
        deepseekBatch (deepseekCompute DeepSeek.llm67B) ∧
      deepseekBatch (deepseekCompute DeepSeek.llm67B) ≤
        1.13 * (deepseekBatchTokens DeepSeek.llm67B : ℝ) := by
  rw [deepseekCompute_67B]
  have hb := deepseekBatch_bounds (C := 994553364480000000000000) (by norm_num)
  have hlo : (70000000 : ℝ) ≤
      (994553364480000000000000 : ℝ) ^ (((327 : ℕ) : ℝ) / ((1000 : ℕ) : ℝ)) := by
    refine le_rpow_natDiv (by norm_num) (by norm_num) ?_
    rw [show (1000 : ℕ) = 10 * 10 * 10 by norm_num, show (327 : ℕ) = 109 * 3 by norm_num,
      pow_mul, pow_mul, pow_mul]
    norm_num
  have hhi : (994553364480000000000000 : ℝ) ^ (((131 : ℕ) : ℝ) / ((400 : ℕ) : ℝ)) ≤
      72500000 := by
    refine rpow_natDiv_le (by norm_num) (by norm_num) (by norm_num) ?_
    rw [show (400 : ℕ) = 20 * 20 by norm_num, pow_mul]
    norm_num
  have ht : ((deepseekBatchTokens DeepSeek.llm67B : ℚ) : ℝ) = 18874368 := by
    norm_num [deepseekBatchTokens, DeepSeek.llm67B]
  rw [ht]
  constructor <;> linarith [hb.1, hb.2]

/-- The allocation law for the tokens, `D_opt = 5.8316 · C ^ 0.4757`. -/
noncomputable def deepseekOptTokens (C : ℝ) : ℝ :=
  (DeepSeek.dBase : ℝ) * C ^ (DeepSeek.allocB : ℝ)

/-- The allocation law lies between `5.8316 · C ^ (19/40)` and `5.8316 · C ^ (119/250)` for
`C ≥ 1`. -/
theorem deepseekOptTokens_bounds {C : ℝ} (hC : 1 ≤ C) :
    5.8316 * C ^ (((19 : ℕ) : ℝ) / ((40 : ℕ) : ℝ)) ≤ deepseekOptTokens C ∧
      deepseekOptTokens C ≤ 5.8316 * C ^ (((119 : ℕ) : ℝ) / ((250 : ℕ) : ℝ)) := by
  unfold deepseekOptTokens
  have hc : ((DeepSeek.dBase : ℚ) : ℝ) = 5.8316 := by norm_num [DeepSeek.dBase]
  have h1 : C ^ (((19 : ℕ) : ℝ) / ((40 : ℕ) : ℝ)) ≤ C ^ ((DeepSeek.allocB : ℚ) : ℝ) :=
    Real.rpow_le_rpow_of_exponent_le hC (by norm_num [DeepSeek.allocB])
  have h2 : C ^ ((DeepSeek.allocB : ℚ) : ℝ) ≤ C ^ (((119 : ℕ) : ℝ) / ((250 : ℕ) : ℝ)) :=
    Real.rpow_le_rpow_of_exponent_le hC (by norm_num [DeepSeek.allocB])
  rw [hc]
  constructor <;> linarith

/-- **The 7B model against the allocation law.** The model is trained on at least four times
the number of tokens that the law assigns to its compute. -/
theorem deepseek_tokens_7B :
    4 * deepseekOptTokens (deepseekCompute DeepSeek.llm7B) ≤ (DeepSeek.llm7B.tokens : ℝ) := by
  rw [deepseekCompute_7B]
  have hb := deepseekOptTokens_bounds (C := 84557168640000000000000) (by norm_num)
  have hhi : (84557168640000000000000 : ℝ) ^ (((119 : ℕ) : ℝ) / ((250 : ℕ) : ℝ)) ≤
      85000000000 := by
    refine rpow_natDiv_le (by norm_num) (by norm_num) (by norm_num) ?_
    norm_num
  have ht : ((DeepSeek.llm7B.tokens : ℚ) : ℝ) = 2000000000000 := by norm_num [DeepSeek.llm7B]
  rw [ht]
  linarith [hb.2]

/-- **The 67B model against the allocation law.** The model is trained on between 1.25 and
1.4 times the number of tokens that the law assigns to its compute. -/
theorem deepseek_tokens_67B :
    1.25 * deepseekOptTokens (deepseekCompute DeepSeek.llm67B) ≤
        (DeepSeek.llm67B.tokens : ℝ) ∧
      (DeepSeek.llm67B.tokens : ℝ) ≤
        1.4 * deepseekOptTokens (deepseekCompute DeepSeek.llm67B) := by
  rw [deepseekCompute_67B]
  have hb := deepseekOptTokens_bounds (C := 994553364480000000000000) (by norm_num)
  have hlo : (248000000000 : ℝ) ≤
      (994553364480000000000000 : ℝ) ^ (((19 : ℕ) : ℝ) / ((40 : ℕ) : ℝ)) :=
    le_rpow_natDiv (by norm_num) (by norm_num) (by norm_num)
  have hhi : (994553364480000000000000 : ℝ) ^ (((119 : ℕ) : ℝ) / ((250 : ℕ) : ℝ)) ≤
      267000000000 := by
    refine rpow_natDiv_le (by norm_num) (by norm_num) (by norm_num) ?_
    norm_num
  have ht : ((DeepSeek.llm67B.tokens : ℚ) : ℝ) = 2000000000000 := by
    norm_num [DeepSeek.llm67B]
  rw [ht]
  constructor <;> linarith [hb.1, hb.2]

/-! ## Clusters and costs -/

/-- A cost table is consistent: the stages sum to the totals, and the dollar amounts are the
GPU-hours at the stated price. -/
def CostTable.Consistent (t : DeepSeek.CostTable) (price : ℚ) : Prop :=
  t.gpuHours.sum = t.totalGpuHours ∧ t.usd.sum = t.totalUsd ∧
    t.usd = t.gpuHours.map (· * price) ∧ t.totalUsd = t.totalGpuHours * price

/-- **DeepSeek-V3: GPU-hours.** The cluster size and the days per trillion tokens give the
stated 180 thousand GPU-hours per trillion tokens within 2%, and that figure times the 14.8
trillion tokens is exactly the tabulated pre-training cost. -/
theorem deepseekV3_gpuHours :
    |DeepSeek.v3Gpus * (DeepSeek.v3DaysPerTrillion * 24) - DeepSeek.v3GpuHoursPerTrillion| ≤
        DeepSeek.v3GpuHoursPerTrillion / 50 ∧
      DeepSeek.v3Tokens / 1e12 * DeepSeek.v3GpuHoursPerTrillion = 2664e3 ∧
      DeepSeek.v3Costs.gpuHours.head? = some 2664e3 := by
  norm_num [DeepSeek.v3Gpus, DeepSeek.v3DaysPerTrillion, DeepSeek.v3GpuHoursPerTrillion,
    DeepSeek.v3Tokens, DeepSeek.v3Costs, abs_le]

/-- **DeepSeek-V3: costs.** The stages sum to the totals and the dollar amounts are the
GPU-hours at two dollars. -/
theorem deepseekV3_costs : CostTable.Consistent DeepSeek.v3Costs DeepSeek.gpuHourPrice := by
  norm_num [CostTable.Consistent, DeepSeek.v3Costs, DeepSeek.gpuHourPrice]

/-- **DeepSeek-V3: duration.** At 3.7 days per trillion tokens, pre-training on 14.8 trillion
tokens takes less than 61 days. -/
theorem deepseekV3_duration : DeepSeek.v3Tokens / 1e12 * DeepSeek.v3DaysPerTrillion < 61 := by
  norm_num [DeepSeek.v3Tokens, DeepSeek.v3DaysPerTrillion]

/-- Pre-training throughput of DeepSeek-V3, in tokens per second and GPU. -/
def deepseekV3Throughput : ℚ := 1e12 / (DeepSeek.v3GpuHoursPerTrillion * 3600)

theorem deepseekV3_throughput : 1543 ≤ deepseekV3Throughput ∧ deepseekV3Throughput ≤ 1544 := by
  norm_num [deepseekV3Throughput, DeepSeek.v3GpuHoursPerTrillion]

/-- Peak matrix-product rate quoted for the H100, in operations per second. The DeepSeek
papers do not state a peak rate for the H800; this value is used in its place. -/
def h100Peak : ℚ := Benchmarks.FlashAttention.h100MatmulRate * 1e12

/-- **DeepSeek-V3: utilization.** With six operations per activated parameter and token, and
the peak rate quoted for the H100 in place of the unstated rate of the H800, the model FLOPs
utilization is between 34% and 35%. -/
theorem deepseekV3_utilization :
    0.34 ≤ mfu deepseekV3Throughput (6 * DeepSeek.v3ActiveParams) h100Peak ∧
      mfu deepseekV3Throughput (6 * DeepSeek.v3ActiveParams) h100Peak ≤ 0.35 := by
  norm_num [mfu, deepseekV3Throughput, DeepSeek.v3GpuHoursPerTrillion, DeepSeek.v3ActiveParams,
    h100Peak, Benchmarks.FlashAttention.h100MatmulRate]

/-- **DeepSeek-V3 against LLaMA-65B.** Per GPU, the DeepSeek-V3 run performs between 2.30 and
2.31 times the `6 · N · D` operations per second of the LLaMA-65B run. -/
theorem deepseekV3_vs_llama :
    2.30 * (LLaMA.run65.tokens / (LLaMA.run65.gpuHours * 3600) * LLaMA.run65.params) ≤
        deepseekV3Throughput * DeepSeek.v3ActiveParams ∧
      deepseekV3Throughput * DeepSeek.v3ActiveParams ≤
        2.31 * (LLaMA.run65.tokens / (LLaMA.run65.gpuHours * 3600) * LLaMA.run65.params) := by
  norm_num [deepseekV3Throughput, DeepSeek.v3GpuHoursPerTrillion, DeepSeek.v3ActiveParams,
    LLaMA.run65]

/-- **Tokens per parameter.** DeepSeek-V3 is trained on 400 tokens per activated parameter and
between 20 and 22.5 tokens per parameter in total; DeepSeek-V2 on more than 385 and 34. -/
theorem deepseek_tokensPerParam :
    DeepSeek.v3Tokens / DeepSeek.v3ActiveParams = 400 ∧
      20 ≤ DeepSeek.v3Tokens / DeepSeek.v3TotalParams ∧
      DeepSeek.v3Tokens / DeepSeek.v3TotalParams ≤ 22.5 ∧
      385 < DeepSeek.v2Tokens / DeepSeek.v2ActiveParams ∧
      34 < DeepSeek.v2Tokens / DeepSeek.v2TotalParams := by
  norm_num [DeepSeek.v3Tokens, DeepSeek.v3ActiveParams, DeepSeek.v3TotalParams,
    DeepSeek.v2Tokens, DeepSeek.v2ActiveParams, DeepSeek.v2TotalParams]

/-- **DeepSeek-R1: costs.** The 512 GPUs for 198 and 80 hours give the tabulated GPU-hours of
the two training runs within 1%; the stages sum to the totals and the dollar amounts are the
GPU-hours at two dollars. -/
theorem deepseekR1_costs :
    |DeepSeek.r1Gpus * DeepSeek.r1ZeroHours - 101e3| ≤ 101e3 / 100 ∧
      |DeepSeek.r1Gpus * DeepSeek.r1Hours - 41e3| ≤ 41e3 / 100 ∧
      CostTable.Consistent DeepSeek.r1Costs DeepSeek.gpuHourPrice := by
  norm_num [CostTable.Consistent, DeepSeek.r1Gpus, DeepSeek.r1ZeroHours, DeepSeek.r1Hours,
    DeepSeek.r1Costs, DeepSeek.gpuHourPrice, abs_le]

end Comparison
end Scaling
end RigorousNN
