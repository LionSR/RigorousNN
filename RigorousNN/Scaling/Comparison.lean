/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Benchmarks.FlashAttention
import RigorousNN.Scaling.Compute
import RigorousNN.Scaling.ComputeFrontier
import RigorousNN.Scaling.Data

/-!
# Scaling laws and the cluster model against published numbers

Every statement is a theorem about the numbers recorded in `RigorousNN.Scaling.Data`; no
constant is fitted here.

## Compute accounting

* `gpt3_flops`, `gpt3_pfDays` — in the training-compute table of GPT-3, the operations agree
  with `(operations per parameter and token) · N · D`, and with the PF-days, within 1%.
* `chinchilla_frontier1_flops`, `chinchilla_frontier2_flops`, `chinchilla_frontier3_flops` —
  the frontier tables agree with `6 · N · D` within 5%, except the 175 billion row of
  Approach 3, where `6 · N · D` is exactly ten times the printed compute
  (`chinchilla_frontier3_row175`).
* `chinchilla_text175` — the sentence about a 175 billion parameter model satisfies
  `6 · N · D` exactly and exceeds the row of the table it refers to by more than 14%.

## Exponents

* `chinchilla_paramExponent`, `chinchilla_paramExponent_lt_interval`,
  `chinchillaSource_paramExponent_gt_interval`, `chinchilla_approach3_point_outside` — the
  printed fit gives `a = β / (α + β) = 14/31`, below the printed interval of Approach 3; the
  constants in the TeX source give a value above it; the printed point estimate is itself
  outside the interval.
* `replication_paramExponent` — the refit gives an exponent inside the interval of Approach 2.
* `kaplan_exponents_sum`, `kaplanPredictedAlphaCMin`, `kaplan_predicted_alphaCMin`,
  `kaplan_predicted_paramExponent`, `kaplan_dataExponent`, `kaplan_dataLimitedExponent` — the
  empirical exponents of model size, batch size and steps sum to one; the formula for the
  compute exponent gives `0.0520` with the printed constants, where the paper states `0.054`
  in the text and `0.052` in the appendix.
* `kaplan_alphaC_eq`, `kaplan_alphaCMin_rounding` — that formula is the exponent of the frontier
  derived in `RigorousNN.Scaling.StepLaw`, and no exponents that round to the printed ones give a
  value that rounds to `0.054`.
* `chinchilla_interval_rounding` — exponents that round to the printed `0.34` and `0.28` can give
  a value in the printed interval of Approach 3.

## Predictions

* `kaplan_prefactor`, `kaplan_at_gpt3`, `gpt3_fit_at_gpt3`, `kaplan_predicts_gpt3` — the
  compute law of Kaplan et al., evaluated at the training compute of GPT-3 175B, exceeds the
  power law fitted in the GPT-3 paper by between 0.02 and 0.04 nats.
* `kaplan_special_loss` — the loss at the stated intersection point is between 1.67 and 1.68.
* `chinchilla_law_prefers_chinchilla` — the printed law assigns Chinchilla a loss lower than
  Gopher by at least 0.05 nats.
* `chinchilla_halving_cost`, `kaplan_halving_cost` — halving the reducible loss costs between
  91 and 92 times the compute under the printed law of Hoffmann et al., and `2 ^ 20` times
  under the compute law of Kaplan et al.

## Clusters

* `llama_tokens`, `llama_gpuHours`, `llama_throughput`, `opt_gpuHours`, `llama_energy` — the
  reported throughput, cluster size, duration, GPU-hours and energy of LLaMA are mutually
  consistent.
* `llama_utilization` — every LLaMA run achieves between 43% and 52% of the peak
  matrix-product rate of the A100 under the `6 · N · D` accounting.
* `frontier1_tokensPerParam`, `models_tokensPerParam`, `llama65_on_frontier`,
  `gpt3_tokens_below_frontier` — the frontier of Approach 1 has between 20 and 22.5 tokens
  per parameter; the large models of the table have fewer than 2; LLaMA-65B lies in the band
  and its compute is within 5% of the 67 billion row.
-/

namespace RigorousNN
namespace Scaling
namespace Comparison

open Data

/-! ## Compute accounting -/

/-- GPT-3 compute table: operations equal `(operations per parameter and token) · N · D`
within 1%. For the rows with six operations this is `trainFlops`. -/
theorem gpt3_flops : ∀ r ∈ GPT3.computeTable,
    |r.flopsPerParamToken / 6 * trainFlops (r.paramsM * 1e6) (r.tokensB * 1e9) - r.flops| ≤
      r.flops / 100 := by
  simp only [GPT3.computeTable, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    norm_num [trainFlops, abs_le]

/-- GPT-3 compute table: PF-days and operations agree within 1%. -/
theorem gpt3_pfDays : ∀ r ∈ GPT3.computeTable, |r.pfDays * pfDay - r.flops| ≤ r.flops / 100 := by
  simp only [GPT3.computeTable, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    norm_num [pfDay, abs_le]

/-- Frontier of Approach 1: the printed compute is `6 · N · D` within 5%. -/
theorem chinchilla_frontier1_flops : ∀ r ∈ Chinchilla.frontier1,
    |trainFlops r.params r.tokens - r.flops| ≤ r.flops / 20 := by
  simp only [Chinchilla.frontier1, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> norm_num [trainFlops, abs_le]

/-- Frontier of Approach 2: the printed compute is `6 · N · D` within 5%. -/
theorem chinchilla_frontier2_flops : ∀ r ∈ Chinchilla.frontier2,
    |trainFlops r.params r.tokens - r.flops| ≤ r.flops / 20 := by
  simp only [Chinchilla.frontier2, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> norm_num [trainFlops, abs_le]

/-- Frontier of Approach 3: the printed compute is `6 · N · D` within 5% in every row other
than the 175 billion one. -/
theorem chinchilla_frontier3_flops : ∀ r ∈ Chinchilla.frontier3, r.params ≠ 175e9 →
    |trainFlops r.params r.tokens - r.flops| ≤ r.flops / 20 := by
  simp only [Chinchilla.frontier3, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> norm_num [trainFlops, abs_le]

/-- In the 175 billion row of Approach 3, `6 · N · D` is exactly ten times the printed
compute. -/
theorem chinchilla_frontier3_row175 :
    Chinchilla.frontier3Row175 ∈ Chinchilla.frontier3 ∧
      trainFlops Chinchilla.frontier3Row175.params Chinchilla.frontier3Row175.tokens =
        10 * Chinchilla.frontier3Row175.flops := by
  refine ⟨by simp [Chinchilla.frontier3, Chinchilla.frontier3Row175], ?_⟩
  norm_num [trainFlops, Chinchilla.frontier3Row175]

/-- The sentence about a 175 billion parameter model: its compute is exactly `6 · N · D`, it
exceeds the compute of the 175 billion row of Approach 1 by more than 14%, and it is within
3% of the row of Approach 2. -/
theorem chinchilla_text175 :
    trainFlops Chinchilla.text175.params Chinchilla.text175.tokens = Chinchilla.text175.flops ∧
      (1.14 : ℚ) * 3.85e24 < Chinchilla.text175.flops ∧
      |Chinchilla.text175.flops - 4.54e24| ≤ 3 / 100 * 4.54e24 := by
  norm_num [trainFlops, Chinchilla.text175, abs_le]

/-! ## Exponents -/

/-- A law with rational constants. -/
noncomputable def lawOfRat (E A B α β : ℚ) : LossLaw := ⟨E, A, B, α, β⟩

/-- The fit of Hoffmann et al. as printed. -/
noncomputable def chinchillaLaw : LossLaw :=
  lawOfRat Chinchilla.fitE Chinchilla.fitA Chinchilla.fitB Chinchilla.fitAlpha Chinchilla.fitBeta

/-- The fit of Hoffmann et al. with the exponents of the TeX source. -/
noncomputable def chinchillaSourceLaw : LossLaw :=
  lawOfRat Chinchilla.fitE Chinchilla.fitA Chinchilla.fitB Chinchilla.sourceAlpha
    Chinchilla.sourceBeta

/-- The refit of Besiroglu et al. -/
noncomputable def replicationLaw : LossLaw :=
  lawOfRat Replication.fitE Replication.fitA Replication.fitB Replication.fitAlpha
    Replication.fitBeta

theorem chinchillaLaw_pos : chinchillaLaw.Pos := by
  constructor <;>
    norm_num [chinchillaLaw, lawOfRat, Chinchilla.fitA, Chinchilla.fitB, Chinchilla.fitAlpha,
      Chinchilla.fitBeta]

/-- The printed fit gives `N_opt ∝ C ^ (14/31)`. -/
theorem chinchilla_paramExponent : chinchillaLaw.paramExponent = 14 / 31 := by
  norm_num [LossLaw.paramExponent, chinchillaLaw, lawOfRat, Chinchilla.fitAlpha,
    Chinchilla.fitBeta]

/-- The printed fit gives a reducible loss on the frontier proportional to
`C ^ (-119/775)`. -/
theorem chinchilla_lossExponent : chinchillaLaw.lossExponent = 119 / 775 := by
  norm_num [LossLaw.lossExponent, chinchillaLaw, lawOfRat, Chinchilla.fitAlpha,
    Chinchilla.fitBeta]

/-- The exponent implied by the printed fit is below the printed interval of Approach 3. -/
theorem chinchilla_paramExponent_lt_interval :
    chinchillaLaw.paramExponent < (Chinchilla.approach3.aLow : ℝ) := by
  rw [chinchilla_paramExponent]
  norm_num [Chinchilla.approach3]

/-- The exponent implied by the constants of the TeX source is above the printed interval of
Approach 3, and rounds to the printed `0.46`. -/
theorem chinchillaSource_paramExponent_gt_interval :
    (Chinchilla.approach3.aHigh : ℝ) < chinchillaSourceLaw.paramExponent ∧
      chinchillaSourceLaw.paramExponent < 0.465 := by
  norm_num [LossLaw.paramExponent, chinchillaSourceLaw, lawOfRat, Chinchilla.sourceAlpha,
    Chinchilla.sourceBeta, Chinchilla.approach3]

/-- The printed point estimates of Approach 3 are outside their printed intervals. -/
theorem chinchilla_approach3_point_outside :
    Chinchilla.approach3.aHigh < Chinchilla.approach3.a ∧
      Chinchilla.approach3.b < Chinchilla.approach3.bLow := by
  norm_num [Chinchilla.approach3]

/-- The printed interval of Approach 3 is compatible with the printed `α = 0.34` and `β = 0.28`
once their rounding is allowed for: for `α = 0.34`, `β = 0.283` the exponent is in the interval. -/
theorem chinchilla_interval_rounding : ∃ α β : ℚ, |α - Chinchilla.fitAlpha| < 0.005 ∧
    |β - Chinchilla.fitBeta| < 0.005 ∧ Chinchilla.approach3.aLow < β / (α + β) ∧
      β / (α + β) < Chinchilla.approach3.aHigh :=
  ⟨0.34, 0.283, by norm_num [Chinchilla.fitAlpha, Chinchilla.fitBeta, Chinchilla.approach3]⟩

/-- The refit gives an exponent inside the printed interval of Approach 2. -/
theorem replication_paramExponent :
    (Chinchilla.approach2.aLow : ℝ) < replicationLaw.paramExponent ∧
      replicationLaw.paramExponent < (Chinchilla.approach2.aHigh : ℝ) := by
  norm_num [LossLaw.paramExponent, replicationLaw, lawOfRat, Replication.fitAlpha,
    Replication.fitBeta, Chinchilla.approach2]

/-- The empirical exponents of model size, batch size and number of steps in compute sum to
one, as `C = 6 · N · B · S` requires. -/
theorem kaplan_exponents_sum :
    Kaplan.optParamExponent + Kaplan.optBatchExponent + Kaplan.optStepExponent = 1 := by
  norm_num [Kaplan.optParamExponent, Kaplan.optBatchExponent, Kaplan.optStepExponent]

/-- The formula of Kaplan et al. for the compute exponent:
`1 / (1/α_S + 1/α_B + 1/α_N)`. -/
def kaplanPredictedAlphaCMin (αS αB αN : ℚ) : ℚ := 1 / (1 / αS + 1 / αB + 1 / αN)

/-- The three exponents `α_C / α_N`, `α_C / α_B`, `α_C / α_S` derived from the formula sum to
one. -/
theorem kaplanPredictedAlphaCMin_sum {αS αB αN : ℚ} (hS : 0 < αS) (hB : 0 < αB)
    (hN : 0 < αN) :
    kaplanPredictedAlphaCMin αS αB αN / αN + kaplanPredictedAlphaCMin αS αB αN / αB +
      kaplanPredictedAlphaCMin αS αB αN / αS = 1 := by
  unfold kaplanPredictedAlphaCMin
  have : 0 < 1 / αS + 1 / αB + 1 / αN := by positivity
  field_simp
  ring

/-- With the printed exponents the formula gives a value between `0.0519` and `0.0520`; the
paper states `0.054` in the text, `0.052` in the appendix, and measures `0.050`. -/
theorem kaplan_predicted_alphaCMin :
    0.0519 < kaplanPredictedAlphaCMin Kaplan.alphaS Kaplan.alphaB Kaplan.alphaN ∧
      kaplanPredictedAlphaCMin Kaplan.alphaS Kaplan.alphaB Kaplan.alphaN < 0.0520 ∧
      Kaplan.statedPredictedAlphaCMin = 0.054 ∧ Kaplan.appendixPredictedAlphaCMin = 0.052 ∧
      Kaplan.alphaCMin = 0.050 := by
  norm_num [kaplanPredictedAlphaCMin, Kaplan.alphaS, Kaplan.alphaB, Kaplan.alphaN,
    Kaplan.statedPredictedAlphaCMin, Kaplan.appendixPredictedAlphaCMin, Kaplan.alphaCMin]

/-- The formula is the exponent of the compute-efficient frontier `StepLaw.powerLaw_le_loss`. -/
theorem kaplan_alphaC_eq (Nc Sc Bs : ℝ) (αS αB αN : ℚ) :
    (StepLaw.mk Nc Sc Bs αN αS αB).αC = kaplanPredictedAlphaCMin αS αB αN := by
  simp [StepLaw.αC, kaplanPredictedAlphaCMin]

/-- **The stated `0.054` is not a rounding effect.** If the exponents round to the printed
`α_S = 0.76`, `α_B = 0.21` and to `α_N = 0.076` or `0.077`, the two printed values, then the formula
gives less than `0.0531`, and so does not round to `0.054`. -/
theorem kaplan_alphaCMin_rounding {αS αB αN : ℚ} (hS : 0 < αS) (hS' : αS ≤ 0.765) (hB : 0 < αB)
    (hB' : αB ≤ 0.215) (hN : 0 < αN) (hN' : αN ≤ 0.0775) :
    kaplanPredictedAlphaCMin αS αB αN < 0.0531 := by
  have h1 : 1 / 0.765 ≤ 1 / αS := one_div_le_one_div_of_le hS hS'
  have h2 : 1 / 0.215 ≤ 1 / αB := one_div_le_one_div_of_le hB hB'
  have h3 : 1 / 0.0775 ≤ 1 / αN := one_div_le_one_div_of_le hN hN'
  unfold kaplanPredictedAlphaCMin
  rw [div_lt_iff₀ (by positivity)]
  norm_num at h1 h2 h3 ⊢
  linarith

/-- The exponent of the optimal model size: the formula with the printed exponents gives a
value between `0.68` and `0.69`; the stated `0.71` is the stated `0.054` divided by `α_N`,
rounded; the measured exponent is `0.73`. -/
theorem kaplan_predicted_paramExponent :
    0.68 < kaplanPredictedAlphaCMin Kaplan.alphaS Kaplan.alphaB Kaplan.alphaN / Kaplan.alphaN ∧
      kaplanPredictedAlphaCMin Kaplan.alphaS Kaplan.alphaB Kaplan.alphaN / Kaplan.alphaN <
        0.69 ∧
      |Kaplan.statedPredictedAlphaCMin / Kaplan.alphaN - Kaplan.statedPredictedParamExponent| <
        0.005 ∧
      Kaplan.optParamExponent = 0.73 := by
  norm_num [kaplanPredictedAlphaCMin, Kaplan.alphaS, Kaplan.alphaB, Kaplan.alphaN,
    Kaplan.statedPredictedAlphaCMin, Kaplan.statedPredictedParamExponent,
    Kaplan.optParamExponent, abs_lt]

/-- The exponent of `D ∝ N ^ (α_N / α_D)`: `4/5` with the exponents of the separate fits, and
the stated `0.74` with those of the joint fit. -/
theorem kaplan_dataExponent :
    Kaplan.alphaN / Kaplan.alphaD = 4 / 5 ∧
      |Kaplan.jointAlphaN / Kaplan.jointAlphaD - Kaplan.statedDataExponent| < 0.005 := by
  norm_num [Kaplan.alphaN, Kaplan.alphaD, Kaplan.jointAlphaN, Kaplan.jointAlphaD,
    Kaplan.statedDataExponent, abs_lt]

/-- The data-limited exponent: `α_D` times the exponent `1 - 0.73` of the data in compute
rounds to the stated `0.03`. -/
theorem kaplan_dataLimitedExponent :
    |Kaplan.alphaD * (1 - Kaplan.optParamExponent) - Kaplan.statedDataLimitedExponent| <
      0.005 := by
  norm_num [Kaplan.alphaD, Kaplan.optParamExponent, Kaplan.statedDataLimitedExponent, abs_lt]

/-! ## Predictions -/

/-- The compute law of Kaplan et al., `C` in PF-days. -/
noncomputable def kaplanComputeLaw (C : ℝ) : ℝ :=
  powerLaw (Kaplan.critCMin : ℝ) (Kaplan.alphaCMin : ℝ) C

theorem kaplanComputeLaw_eq (C : ℝ) :
    kaplanComputeLaw C = (310000000 / C) ^ (((1 : ℕ) : ℝ) / ((20 : ℕ) : ℝ)) := by
  unfold kaplanComputeLaw powerLaw
  norm_num [Kaplan.critCMin, Kaplan.alphaCMin]

/-- The power law fitted in the GPT-3 paper, `C` in PF-days. -/
noncomputable def gpt3Fit (C : ℝ) : ℝ :=
  (GPT3.fitPrefactor : ℝ) * C ^ (-(GPT3.fitExponent : ℝ))

theorem gpt3Fit_eq (C : ℝ) :
    gpt3Fit C = 2.57 * C ^ (-(((6 : ℕ) : ℝ) / ((125 : ℕ) : ℝ))) := by
  unfold gpt3Fit
  norm_num [GPT3.fitPrefactor, GPT3.fitExponent]

/-- The prefactor of the law of Kaplan et al. (its value at one PF-day) is between `2.65` and
`2.67`; the fit of the GPT-3 paper has prefactor `2.57`. -/
theorem kaplan_prefactor :
    2.65 ≤ kaplanComputeLaw 1 ∧ kaplanComputeLaw 1 ≤ 2.67 ∧ GPT3.fitPrefactor = 2.57 := by
  rw [kaplanComputeLaw_eq]
  refine ⟨?_, ?_, by norm_num [GPT3.fitPrefactor]⟩
  · exact le_rpow_natDiv (by norm_num) (by norm_num) (by norm_num)
  · exact rpow_natDiv_le (by norm_num) (by norm_num) (by norm_num) (by norm_num)

/-- The law of Kaplan et al. at the training compute of GPT-3 175B. -/
theorem kaplan_at_gpt3 :
    1.76 ≤ kaplanComputeLaw GPT3.pfDays175 ∧ kaplanComputeLaw GPT3.pfDays175 ≤ 1.77 := by
  rw [kaplanComputeLaw_eq]
  have h : ((GPT3.pfDays175 : ℚ) : ℝ) = 3640 := by norm_num [GPT3.pfDays175]
  rw [h]
  constructor
  · exact le_rpow_natDiv (by norm_num) (by norm_num) (by norm_num)
  · exact rpow_natDiv_le (by norm_num) (by norm_num) (by norm_num) (by norm_num)

/-- The fit of the GPT-3 paper at the training compute of GPT-3 175B. -/
theorem gpt3_fit_at_gpt3 :
    1.73 ≤ gpt3Fit GPT3.pfDays175 ∧ gpt3Fit GPT3.pfDays175 ≤ 1.74 := by
  rw [gpt3Fit_eq]
  have h : ((GPT3.pfDays175 : ℚ) : ℝ) = 3640 := by norm_num [GPT3.pfDays175]
  rw [h]
  have hhi : (3640 : ℝ) ^ (-(((6 : ℕ) : ℝ) / ((125 : ℕ) : ℝ))) ≤ (1.478 : ℝ)⁻¹ :=
    rpow_neg_natDiv_le (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hlo : (1.485 : ℝ)⁻¹ ≤ (3640 : ℝ) ^ (-(((6 : ℕ) : ℝ) / ((125 : ℕ) : ℝ))) :=
    le_rpow_neg_natDiv (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have e1 : (1.73 : ℝ) ≤ 2.57 * (1.485 : ℝ)⁻¹ := by norm_num
  have e2 : (2.57 : ℝ) * (1.478 : ℝ)⁻¹ ≤ 1.74 := by norm_num
  constructor <;> linarith

/-- **Prediction against measurement.** At the training compute of GPT-3 175B, the law of
Kaplan et al. exceeds the power law fitted in the GPT-3 paper by between `0.02` and `0.04`
nats per token. -/
theorem kaplan_predicts_gpt3 :
    0.02 ≤ kaplanComputeLaw GPT3.pfDays175 - gpt3Fit GPT3.pfDays175 ∧
      kaplanComputeLaw GPT3.pfDays175 - gpt3Fit GPT3.pfDays175 ≤ 0.04 := by
  have h1 := kaplan_at_gpt3
  have h2 := gpt3_fit_at_gpt3
  constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]

/-- The loss of the law of Kaplan et al. at the stated intersection point `10 ^ 4` PF-days is
between `1.67` and `1.68`; the paper states about `1.7`. -/
theorem kaplan_special_loss :
    1.67 ≤ kaplanComputeLaw Kaplan.specialCompute ∧
      kaplanComputeLaw Kaplan.specialCompute ≤ 1.68 := by
  rw [kaplanComputeLaw_eq]
  have h : ((Kaplan.specialCompute : ℚ) : ℝ) = 10000 := by norm_num [Kaplan.specialCompute]
  rw [h]
  constructor
  · exact le_rpow_natDiv (by norm_num) (by norm_num) (by norm_num)
  · exact rpow_natDiv_le (by norm_num) (by norm_num) (by norm_num) (by norm_num)

/-- Under the compute law of Kaplan et al., halving the loss costs `2 ^ 20` times the
compute. -/
theorem kaplan_halving_cost {C : ℝ} (hC : 0 < C) :
    kaplanComputeLaw ((2 : ℝ) ^ 20 * C) = kaplanComputeLaw C / 2 := by
  have h : ((Kaplan.alphaCMin : ℚ) : ℝ) = 1 / ((20 : ℕ) : ℝ) := by norm_num [Kaplan.alphaCMin]
  unfold kaplanComputeLaw
  rw [h]
  exact powerLaw_halve (by norm_num [Kaplan.critCMin]) hC (by norm_num)

theorem chinchillaLaw_loss (N D : ℝ) :
    chinchillaLaw.loss N D =
      1.69 + 406.4 * N ^ (-(((17 : ℕ) : ℝ) / ((50 : ℕ) : ℝ))) +
        410.7 * D ^ (-(((7 : ℕ) : ℝ) / ((25 : ℕ) : ℝ))) := by
  unfold LossLaw.loss LossLaw.paramTerm LossLaw.dataTerm
  norm_num [chinchillaLaw, lawOfRat, Chinchilla.fitE, Chinchilla.fitA, Chinchilla.fitB,
    Chinchilla.fitAlpha, Chinchilla.fitBeta]

/-- **The printed law prefers Chinchilla to Gopher.** It assigns the 70 billion parameter
model trained on 1.4 trillion tokens a loss lower by at least `0.05` nats per token than the
280 billion parameter model trained on 300 billion tokens. -/
theorem chinchilla_law_prefers_chinchilla :
    chinchillaLaw.loss Chinchilla.chinchilla.params Chinchilla.chinchilla.tokens + 0.05 ≤
      chinchillaLaw.loss Chinchilla.gopher.params Chinchilla.gopher.tokens := by
  have hc : ((Chinchilla.chinchilla.params : ℚ) : ℝ) = 70000000000 := by
    norm_num [Chinchilla.chinchilla]
  have hct : ((Chinchilla.chinchilla.tokens : ℚ) : ℝ) = 1400000000000 := by
    norm_num [Chinchilla.chinchilla]
  have hg : ((Chinchilla.gopher.params : ℚ) : ℝ) = 280000000000 := by
    norm_num [Chinchilla.gopher]
  have hgt : ((Chinchilla.gopher.tokens : ℚ) : ℝ) = 300000000000 := by
    norm_num [Chinchilla.gopher]
  rw [chinchillaLaw_loss, chinchillaLaw_loss, hc, hct, hg, hgt]
  have h1 : (70000000000 : ℝ) ^ (-(((17 : ℕ) : ℝ) / ((50 : ℕ) : ℝ))) ≤ (4800 : ℝ)⁻¹ :=
    rpow_neg_natDiv_le (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h2 : (1400000000000 : ℝ) ^ (-(((7 : ℕ) : ℝ) / ((25 : ℕ) : ℝ))) ≤ (2500 : ℝ)⁻¹ :=
    rpow_neg_natDiv_le (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h3 : (7900 : ℝ)⁻¹ ≤ (280000000000 : ℝ) ^ (-(((17 : ℕ) : ℝ) / ((50 : ℕ) : ℝ))) :=
    le_rpow_neg_natDiv (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h4 : (1650 : ℝ)⁻¹ ≤ (300000000000 : ℝ) ^ (-(((7 : ℕ) : ℝ) / ((25 : ℕ) : ℝ))) :=
    le_rpow_neg_natDiv (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have e : (1.69 : ℝ) + 406.4 * (4800 : ℝ)⁻¹ + 410.7 * (2500 : ℝ)⁻¹ + 0.05 ≤
      1.69 + 406.4 * (7900 : ℝ)⁻¹ + 410.7 * (1650 : ℝ)⁻¹ := by norm_num
  linarith

/-- Under the printed law of Hoffmann et al., halving the reducible loss on the frontier
costs a factor between `91` and `92` in compute. -/
theorem chinchilla_halving_cost :
    (91 : ℝ) ≤ 2 ^ (1 / chinchillaLaw.lossExponent) ∧
      (2 : ℝ) ^ (1 / chinchillaLaw.lossExponent) ≤ 92 ∧
      ∀ K : ℝ, 0 ≤ K → chinchillaLaw.reducibleFrontier
        ((2 : ℝ) ^ (1 / chinchillaLaw.lossExponent) * K) =
          chinchillaLaw.reducibleFrontier K / 2 := by
  have h : (1 : ℝ) / (119 / 775) = ((775 : ℕ) : ℝ) / ((119 : ℕ) : ℝ) := by norm_num
  have e : (2 : ℝ) ^ 775 = ((2 : ℝ) ^ 155) ^ 5 := by rw [← pow_mul]
  refine ⟨?_, ?_, fun K hK => LossLaw.reducibleFrontier_halve chinchillaLaw_pos hK⟩
  · rw [chinchilla_lossExponent, h]
    refine le_rpow_natDiv (by norm_num) (by norm_num) ?_
    rw [e]
    norm_num
  · rw [chinchilla_lossExponent, h]
    refine rpow_natDiv_le (by norm_num) (by norm_num) (by norm_num) ?_
    rw [e]
    norm_num

/-! ## Clusters -/

/-- The reported throughput, number of GPUs and duration of the LLaMA-65B run give its
training tokens within 1%. -/
theorem llama_tokens :
    |LLaMA.tokensPerSecondPerGpu * LLaMA.gpus * (LLaMA.days * 86400) - LLaMA.run65.tokens| ≤
      LLaMA.run65.tokens / 100 := by
  norm_num [LLaMA.tokensPerSecondPerGpu, LLaMA.gpus, LLaMA.days, LLaMA.run65, abs_le]

/-- The reported number of GPUs and duration give the tabulated GPU-hours within 1%. -/
theorem llama_gpuHours :
    |LLaMA.gpus * (LLaMA.days * 24) - LLaMA.run65.gpuHours| ≤ LLaMA.run65.gpuHours / 100 := by
  norm_num [LLaMA.gpus, LLaMA.days, LLaMA.run65, abs_le]

/-- Tokens divided by GPU-seconds reproduce the reported 380 tokens per second and GPU. -/
theorem llama_throughput :
    380 ≤ LLaMA.run65.tokens / (LLaMA.run65.gpuHours * 3600) ∧
      LLaMA.run65.tokens / (LLaMA.run65.gpuHours * 3600) ≤ 381 := by
  norm_num [LLaMA.run65]

/-- The cluster assumed for OPT-175B gives exactly the tabulated GPU-hours. -/
theorem opt_gpuHours :
    ("OPT-175B", LLaMA.optGpus * (LLaMA.optDays * 24), (356 : ℚ)) ∈ LLaMA.otherRuns := by
  norm_num [LLaMA.optGpus, LLaMA.optDays, LLaMA.otherRuns]

/-- The tabulated energies follow from the GPU-hours, the power per GPU and the power usage
effectiveness, within one megawatt-hour. -/
theorem llama_energy : ∀ r ∈ LLaMA.runs,
    |energy r.gpuHours LLaMA.gpuPower LLaMA.pue / 1e6 - r.energyMWh| ≤ 1 := by
  simp only [LLaMA.runs, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num [energy, LLaMA.gpuPower, LLaMA.pue, abs_le]

/-- Peak matrix-product rate of the A100, in operations per second. -/
def a100Peak : ℚ := Benchmarks.FlashAttention.a100MatmulRate * 1e12

/-- Fraction of the peak matrix-product rate of the A100 that a run achieves under the
`6 · N · D` accounting. -/
def impliedUtilization (r : LLaMA.Run) : ℚ :=
  trainFlops r.params r.tokens / (r.gpuHours * 3600 * a100Peak)

/-- With the implied utilization, the cluster model reproduces the training compute of the
run. -/
theorem flops_impliedUtilization (r : LLaMA.Run) (h : r.gpuHours ≠ 0) :
    (⟨r.gpuHours, a100Peak, impliedUtilization r⟩ : Cluster ℚ).flops 3600 =
      trainFlops r.params r.tokens := by
  have hp : a100Peak ≠ 0 := by
    norm_num [a100Peak, Benchmarks.FlashAttention.a100MatmulRate]
  unfold Cluster.flops Cluster.rate impliedUtilization
  field_simp

/-- **Utilization of the LLaMA cluster.** Every run achieves between 43% and 52% of the peak
matrix-product rate of the A100. -/
theorem llama_utilization : ∀ r ∈ LLaMA.runs,
    0.43 ≤ impliedUtilization r ∧ impliedUtilization r ≤ 0.52 := by
  simp only [LLaMA.runs, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    norm_num [impliedUtilization, trainFlops, a100Peak,
      Benchmarks.FlashAttention.a100MatmulRate]

/-- The frontier of Approach 1 has between 20 and 22.5 tokens per parameter. -/
theorem frontier1_tokensPerParam : ∀ r ∈ Chinchilla.frontier1,
    20 ≤ r.tokens / r.params ∧ r.tokens / r.params ≤ 22.5 := by
  simp only [Chinchilla.frontier1, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> norm_num

/-- The large models of the table were trained on fewer than 2 tokens per parameter. -/
theorem models_tokensPerParam : ∀ m ∈ Chinchilla.models, m.tokens / m.params < 2 := by
  simp only [Chinchilla.models, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> norm_num

/-- LLaMA-65B has a number of tokens per parameter in the band of the frontier of Approach 1,
and its training compute is within 5% of the 67 billion row of that frontier. -/
theorem llama65_on_frontier :
    20 ≤ LLaMA.run65.tokens / LLaMA.run65.params ∧
      LLaMA.run65.tokens / LLaMA.run65.params ≤ 22.5 ∧
      |trainFlops LLaMA.run65.params LLaMA.run65.tokens - Chinchilla.gopherFlops| ≤
        Chinchilla.gopherFlops / 20 := by
  norm_num [LLaMA.run65, trainFlops, Chinchilla.gopherFlops, abs_le]

/-- The frontier of Approach 1 assigns a 175 billion parameter model more than twelve times
the 300 billion tokens on which GPT-3 was trained. -/
theorem gpt3_tokens_below_frontier : ∀ r ∈ Chinchilla.frontier1, r.params = 175e9 →
    12 * (300e9 : ℚ) < r.tokens := by
  simp only [Chinchilla.frontier1, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> norm_num

end Comparison
end Scaling
end RigorousNN
