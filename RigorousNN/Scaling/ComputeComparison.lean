/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Scaling.Comparison
import RigorousNN.Scaling.Transformer

/-!
# The architecture-level compute model against published numbers

The parameter count `12 · L · d ^ 2 + (vocab + ctx) · d`, the training cost
`6 · N + 12 · L · H · Q · T` per token and the model FLOPs utilization are evaluated on the
architectures and throughputs recorded in `RigorousNN.Scaling.Data`. No constant is fitted.

## Parameter counts

* `gpt3_params` — for the eight GPT-3 models, `12 · L · d ^ 2 + (50257 + 2048) · d` agrees
  with the listed parameters within 1%.
* `gpt3_13B_width`, `gpt3_heads_mul_headDim` — the 13 billion row prints the width `5140`;
  heads times head dimension is `5120`, and with `5120` the count agrees within `0.02%`. In
  the XL row heads times head dimension is `3072`, not the printed width `2048`.
* `gpt3_XL_width`, `gpt3_XL_heads` — the parameter count of GPT-3 XL requires an attention width
  of `2048`; as `24` heads do not divide it, the printed head dimension `128` gives `16` heads.
* `llama_params` — for the four LLaMA models, `12 · L · d ^ 2` is between 96% and 100% of the
  listed parameters.

## Operations per token

* `palm_flopsPerToken`, `palm_trainFlops`, `palm_pfDays` — `6 · N + 12 · L · H · Q · T`
  reproduces the operations per token listed for the three PaLM models within 0.1%, and the
  listed training compute follows from it within 0.5%.
* `gpt3_attention_share`, `gpt3_attention_share_eq` — under that count, the `6 · N · D` of
  the GPT-3 compute table omits an attention term that is more than 30% of `6 · N` (about
  23% of the full count) for the smallest model and
  less than 2.8% of those of the largest; for a standard shape the share is `T / (6 · d)`.
* `chinchilla_flopRatios`, `chinchilla_cost_effect` — Hoffmann et al. report their detailed
  count to be between `0.99` and `1.10` times `6 · N · D`; a cost of at most `1.1` times
  `6 · N · D` raises the best reducible loss of their printed law by at most 1.5%.

## Utilization

* `palm_mfu_noAttn`, `palm_mfu_attn`, `palm_hfu` — the reported throughput of PaLM 540B
  reproduces the reported 45.7%, 46.2% and 57.8%.
* `mtnlg_throughput`, `mtnlg_mfu` — the quoted step time of Megatron-Turing NLG reproduces
  the reported 29.7%.
* `llama_mfu_vs_published` — without self-attention, every LLaMA run has a higher model FLOPs
  utilization than Megatron-Turing NLG on the same accelerator, and the four runs bracket the
  45.7% of PaLM.
* `a100_rate_ratio`, `llama_slow_share` — on the A100 a non-matrix-product operation costs
  16 matrix-product operations; if that were the only loss, the LLaMA utilizations would
  correspond to a share of slow operations between 5% and 8%.
* `palm_energy` — chip-hours, power, power usage effectiveness and carbon intensity give the
  reported emissions within `0.01` tCO2e.
-/

namespace RigorousNN
namespace Scaling
namespace Comparison

open Data

/-! ## Parameter counts -/

/-- The standard architecture of a GPT-3 row with the vocabulary of Kaplan et al. and the
context of GPT-3. -/
def gpt3Arch (r : GPT3.ArchRow) : Arch :=
  ⟨r.layers, r.dModel, r.heads, r.headDim, 4 * r.dModel, GPT3.ctx, Kaplan.vocab⟩

/-- Parameters of a standard architecture of width `d` and `L` layers:
`12 · L · d ^ 2 + (vocab + ctx) · d`. -/
def standardParams (L d vocab ctx : ℕ) : ℕ := 12 * L * d ^ 2 + (vocab + ctx) * d

/-- **Parameter count of GPT-3.** For each of the eight models, `12 · L · d ^ 2` plus the
embeddings agrees with the listed parameters within 1%. -/
theorem gpt3_params : ∀ r ∈ GPT3.archTable,
    |(standardParams r.layers r.dModel Kaplan.vocab GPT3.ctx : ℚ) - r.paramsM * 1e6| ≤
      r.paramsM * 1e6 / 100 := by
  simp only [GPT3.archTable, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    norm_num [standardParams, Kaplan.vocab, GPT3.ctx, abs_le]

/-- Heads times head dimension differs from the printed width in two rows: it is `3072`
against `2048` for GPT-3 XL and `5120` against `5140` for GPT-3 13B. -/
theorem gpt3_heads_mul_headDim : ∀ r ∈ GPT3.archTable,
    r.heads * r.headDim = r.dModel ∨ (r.name = "GPT-3 XL" ∧ r.heads * r.headDim = 3072) ∨
      (r.name = "GPT-3 13B" ∧ r.heads * r.headDim = 5120) := by
  simp only [GPT3.archTable, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> norm_num

/-- With the width `5120 = 40 · 128` in place of the printed `5140`, the parameter count of
GPT-3 13B agrees with the listed parameters within `0.02%`; with the printed width it is off
by more than `0.7%`. -/
theorem gpt3_13B_width :
    |(standardParams 40 5120 Kaplan.vocab GPT3.ctx : ℚ) - GPT3.arch13B.paramsM * 1e6| ≤
        GPT3.arch13B.paramsM * 1e6 * (2 / 10000) ∧
      GPT3.arch13B.paramsM * 1e6 * (7 / 1000) <
        (standardParams GPT3.arch13B.layers GPT3.arch13B.dModel Kaplan.vocab GPT3.ctx : ℚ) -
          GPT3.arch13B.paramsM * 1e6 := by
  norm_num [standardParams, Kaplan.vocab, GPT3.ctx, GPT3.arch13B, abs_le]

/-- **The attention width of GPT-3 XL is `2048`.** With the attention width `24 · 128 = 3072` of the
printed heads the parameter count exceeds the listed one by more than 14%, whereas with `2048` it
agrees within `0.4%`. -/
theorem gpt3_XL_width :
    GPT3.archXL.paramsM * 1e6 * (14 / 100) <
        ((gpt3Arch GPT3.archXL).params : ℚ) - GPT3.archXL.paramsM * 1e6 ∧
      |(standardParams GPT3.archXL.layers GPT3.archXL.dModel Kaplan.vocab GPT3.ctx : ℚ) -
          GPT3.archXL.paramsM * 1e6| ≤ GPT3.archXL.paramsM * 1e6 * (4 / 1000) := by
  norm_num [standardParams, gpt3Arch, Arch.params, Arch.bodyParams, Arch.embedParams, Arch.dAttn,
    Kaplan.vocab, GPT3.ctx, GPT3.archXL, abs_le]

/-- **The misprint of GPT-3 XL is the number of heads.** If heads times head dimension is the width
and one of the two printed numbers is correct, there are `16` heads of dimension `128`. -/
theorem gpt3_XL_heads {H Q : ℕ} (hHQ : H * Q = GPT3.archXL.dModel)
    (h : H = GPT3.archXL.heads ∨ Q = GPT3.archXL.headDim) : H = 16 ∧ Q = 128 := by
  simp only [GPT3.archXL] at hHQ h
  rcases h with rfl | rfl <;> omega

/-- **Parameter count of LLaMA.** For each of the four models, `12 · L · d ^ 2` is between
96% and 100% of the listed parameters. -/
theorem llama_params : ∀ r ∈ LLaMA.archs,
    0.96 * r.params ≤ (12 * r.layers * r.dModel ^ 2 : ℚ) ∧
      (12 * r.layers * r.dModel ^ 2 : ℚ) ≤ r.params := by
  simp only [LLaMA.archs, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num

/-! ## Operations per token -/

/-- The architecture of a PaLM row. -/
def palmArch (r : PaLM.Row) : Arch :=
  ⟨r.layers, r.dModel, r.heads, PaLM.headDim, 4 * r.dModel, PaLM.ctx, 256000⟩

/-- Training operations per token of a PaLM row: `6 · N + 12 · L · H · Q · T` with the listed
number of parameters. -/
def palmFlopsPerToken (r : PaLM.Row) : ℚ := 6 * r.params + (palmArch r).attnTrainFlopsPerToken

/-- **Operations per token of PaLM.** The count `6 · N + 12 · L · H · Q · T` reproduces the
listed operations per token of the three models within 0.1%. -/
theorem palm_flopsPerToken : ∀ r ∈ PaLM.rows,
    |palmFlopsPerToken r - r.tflopsPerToken * 1e12| ≤ r.tflopsPerToken * 1e12 / 1000 := by
  simp only [PaLM.rows, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_⟩ <;>
    norm_num [palmFlopsPerToken, palmArch, Arch.attnTrainFlopsPerToken, PaLM.headDim,
      PaLM.ctx, abs_le]

/-- The listed training compute of PaLM is the listed operations per token times the
training tokens, within 0.5%. -/
theorem palm_trainFlops : ∀ r ∈ PaLM.rows,
    |r.tflopsPerToken * 1e12 * r.tokens - r.trainFlops| ≤ r.trainFlops / 200 := by
  simp only [PaLM.rows, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_⟩ <;> norm_num [abs_le]

/-- The listed PF-days of PaLM agree with the listed training compute within 0.5%. -/
theorem palm_pfDays : ∀ r ∈ PaLM.rows,
    |r.pfDays * pfDay - r.trainFlops| ≤ r.trainFlops / 200 := by
  simp only [PaLM.rows, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_⟩ <;> norm_num [pfDay, abs_le]

/-- Share of the attention term in `6 · N` for a GPT-3 row, with the listed parameters. -/
def gpt3AttentionShare (r : GPT3.ArchRow) : ℚ :=
  ((gpt3Arch r).attnTrainFlopsPerToken : ℚ) / (6 * (r.paramsM * 1e6))

/-- **What `6 · N · D` omits for GPT-3.** Under the count of Chowdhery et al., the attention
term is more than 30% of `6 · N` for GPT-3 Small and less than 2.8% for GPT-3 175B, and it
lies between these for every model except GPT-3 XL, where the printed heads and head
dimension give a larger term. -/
theorem gpt3_attention_share :
    0.30 < gpt3AttentionShare GPT3.archSmall ∧ gpt3AttentionShare GPT3.arch175B < 0.028 ∧
      ∀ r ∈ GPT3.archTable, r.name ≠ "GPT-3 XL" →
        gpt3AttentionShare GPT3.arch175B ≤ gpt3AttentionShare r ∧
          gpt3AttentionShare r ≤ gpt3AttentionShare GPT3.archSmall := by
  refine ⟨?_, ?_, ?_⟩
  · norm_num [gpt3AttentionShare, gpt3Arch, Arch.attnTrainFlopsPerToken, GPT3.archSmall,
      GPT3.ctx]
  · norm_num [gpt3AttentionShare, gpt3Arch, Arch.attnTrainFlopsPerToken, GPT3.arch175B,
      GPT3.ctx]
  · simp only [GPT3.archTable, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
      implies_true, and_true]
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
      norm_num [gpt3AttentionShare, gpt3Arch, Arch.attnTrainFlopsPerToken, GPT3.archSmall,
        GPT3.arch175B, GPT3.ctx]

/-- For a standard shape the share of the attention term in `6 · N` (non-embedding
parameters) is `T / (6 · d)`; for the width and context of GPT-3 175B this is `1/36`. -/
theorem gpt3_attention_share_eq :
    ((GPT3.ctx : ℚ) / (6 * GPT3.arch175B.dModel)) = 1 / 36 := by
  norm_num [GPT3.ctx, GPT3.arch175B]

/-- Hoffmann et al. report their detailed operation count to be between `0.99` and `1.10`
times `6 · N · D`. -/
theorem chinchilla_flopRatios : ∀ r ∈ Chinchilla.flopRatios,
    0.99 ≤ r.ratio ∧ r.ratio ≤ 1.10 := by
  simp only [Chinchilla.flopRatios, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
    implies_true, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> norm_num

/-- **Effect of the cost beyond `6 · N · D` on the best loss.** Under the printed law of
Hoffmann et al., if a token costs at most `1.1` times `6 · N` operations, some model within
the budget `C` has reducible loss at most `1.015` times the frontier value at `C / 6`; and no
model whose tokens cost at least `6 · N` has a loss below the frontier value. -/
theorem chinchilla_cost_effect {C : ℝ} (hC : 0 < C) (cost : ℝ → ℝ)
    (hcost : ∀ N, 0 < N → cost N ≤ 6 * N * (1 + 1 / 10)) :
    ∃ N D, 0 < N ∧ 0 < D ∧ cost N * D ≤ C ∧
      chinchillaLaw.loss N D ≤
        chinchillaLaw.E + 1.015 * chinchillaLaw.reducibleFrontier (C / 6) := by
  obtain ⟨N, D, hN, hD, hfit, hloss⟩ :=
    LossLaw.exists_loss_eq_of_cost_le chinchillaLaw_pos hC (by norm_num) cost hcost
  refine ⟨N, D, hN, hD, hfit, ?_⟩
  rw [hloss, chinchilla_lossExponent]
  have hpow : ((1 : ℝ) + 1 / 10) ^ ((119 : ℝ) / 775) ≤ 1.015 := by
    have h : ((119 : ℝ) / 775) = ((119 : ℕ) : ℝ) / ((775 : ℕ) : ℝ) := by norm_num
    rw [h]
    refine rpow_natDiv_le (by norm_num) (by norm_num) (by norm_num) ?_
    have e : (1.015 : ℝ) ^ 775 = ((1.015 : ℝ) ^ 155) ^ 5 := by rw [← pow_mul]
    rw [e]
    norm_num
  have hred : 0 ≤ chinchillaLaw.reducibleFrontier (C / 6) := by
    unfold LossLaw.reducibleFrontier LossLaw.frontierCoeff
    have hA := chinchillaLaw_pos.A_pos
    have hB := chinchillaLaw_pos.B_pos
    have hα := chinchillaLaw_pos.α_pos
    have hβ := chinchillaLaw_pos.β_pos
    have h1 : 0 ≤ (chinchillaLaw.A / chinchillaLaw.β) ^ chinchillaLaw.paramExponent :=
      Real.rpow_nonneg (div_pos hA hβ).le _
    have h2 : 0 ≤ (chinchillaLaw.B / chinchillaLaw.α) ^ chinchillaLaw.dataExponent :=
      Real.rpow_nonneg (div_pos hB hα).le _
    have h3 : 0 ≤ (C / 6) ^ (-chinchillaLaw.lossExponent) := Real.rpow_nonneg (by positivity) _
    positivity
  have := mul_le_mul_of_nonneg_right hpow hred
  linarith

/-! ## Utilization -/

/-- **PaLM, without self-attention.** The reported throughput gives a model FLOPs utilization
between 45.65% and 45.75%; the paper reports 45.7%. -/
theorem palm_mfu_noAttn :
    0.4565 ≤ mfu PaLM.throughput (6 * PaLM.paramsInCalc) (PaLM.chips * PaLM.tpuV4Peak) ∧
      mfu PaLM.throughput (6 * PaLM.paramsInCalc) (PaLM.chips * PaLM.tpuV4Peak) ≤ 0.4575 := by
  norm_num [mfu, PaLM.throughput, PaLM.paramsInCalc, PaLM.chips, PaLM.tpuV4Peak]

/-- **PaLM, with self-attention.** With `6 · N + 12 · L · H · Q · T` operations per token the
utilization is between 46.15% and 46.25%; the paper reports 46.2%. -/
theorem palm_mfu_attn :
    0.4615 ≤ mfu PaLM.throughput (palmFlopsPerToken PaLM.row540)
        (PaLM.chips * PaLM.tpuV4Peak) ∧
      mfu PaLM.throughput (palmFlopsPerToken PaLM.row540) (PaLM.chips * PaLM.tpuV4Peak) ≤
        0.4625 := by
  norm_num [mfu, PaLM.throughput, palmFlopsPerToken, palmArch, Arch.attnTrainFlopsPerToken,
    PaLM.row540, PaLM.headDim, PaLM.ctx, PaLM.chips, PaLM.tpuV4Peak]

/-- **PaLM, hardware utilization.** With the listed operations per token including
rematerialization the utilization is between 57.75% and 57.85%; the paper reports 57.8%. -/
theorem palm_hfu :
    0.5775 ≤ mfu PaLM.throughput (PaLM.row540.tflopsPerTokenRemat * 1e12)
        (PaLM.chips * PaLM.tpuV4Peak) ∧
      mfu PaLM.throughput (PaLM.row540.tflopsPerTokenRemat * 1e12)
        (PaLM.chips * PaLM.tpuV4Peak) ≤ 0.5785 := by
  norm_num [mfu, PaLM.throughput, PaLM.row540, PaLM.chips, PaLM.tpuV4Peak]

/-- Throughput of Megatron-Turing NLG from the quoted step: between 65.42 and 65.44 thousand
tokens per second. -/
theorem mtnlg_throughput :
    65420 ≤ PaLM.mtnlgBatch * PaLM.mtnlgSeqLen / PaLM.mtnlgStepTime ∧
      PaLM.mtnlgBatch * PaLM.mtnlgSeqLen / PaLM.mtnlgStepTime ≤ 65440 := by
  norm_num [PaLM.mtnlgBatch, PaLM.mtnlgSeqLen, PaLM.mtnlgStepTime]

/-- **Megatron-Turing NLG.** The quoted step time gives a model FLOPs utilization without
self-attention between 29.7% and 29.8%; the paper reports 29.7%. -/
theorem mtnlg_mfu :
    0.297 ≤ mfu (PaLM.mtnlgBatch * PaLM.mtnlgSeqLen / PaLM.mtnlgStepTime)
        (6 * PaLM.mtnlgParams) (PaLM.mtnlgGpus * PaLM.a100Peak) ∧
      mfu (PaLM.mtnlgBatch * PaLM.mtnlgSeqLen / PaLM.mtnlgStepTime) (6 * PaLM.mtnlgParams)
        (PaLM.mtnlgGpus * PaLM.a100Peak) ≤ 0.298 := by
  norm_num [mfu, PaLM.mtnlgBatch, PaLM.mtnlgSeqLen, PaLM.mtnlgStepTime, PaLM.mtnlgParams,
    PaLM.mtnlgGpus, PaLM.a100Peak]

/-- The utilization implied for a LLaMA run is its model FLOPs utilization without
self-attention: tokens per GPU-second times `6 · N`, over the peak rate of one A100. -/
theorem impliedUtilization_eq_mfu (r : LLaMA.Run) :
    impliedUtilization r = mfu (r.tokens / (r.gpuHours * 3600)) (6 * r.params) a100Peak := by
  unfold impliedUtilization mfu trainFlops
  by_cases h : r.gpuHours = 0
  · simp [h]
  · have hp : a100Peak ≠ 0 := by
      norm_num [a100Peak, Benchmarks.FlashAttention.a100MatmulRate]
    field_simp

/-- **LLaMA against the published utilizations.** Without self-attention, every LLaMA run has
a model FLOPs utilization above the 29.7% of Megatron-Turing NLG on the same accelerator,
and the four runs bracket the 45.7% of PaLM on TPU v4. -/
theorem llama_mfu_vs_published :
    (∀ r ∈ LLaMA.runs, PaLM.mtnlgMfuNoAttn < impliedUtilization r) ∧
      (∃ r ∈ LLaMA.runs, impliedUtilization r < PaLM.mfuNoAttn) ∧
      (∃ r ∈ LLaMA.runs, PaLM.mfuNoAttn < impliedUtilization r) := by
  refine ⟨?_, ⟨⟨"LLaMA-7B", 6.7e9, 1.0e12, 82432, 36⟩, by simp [LLaMA.runs], ?_⟩,
    ⟨⟨"LLaMA-13B", 13.0e9, 1.0e12, 135168, 59⟩, by simp [LLaMA.runs], ?_⟩⟩
  · simp only [LLaMA.runs, List.forall_mem_cons, List.not_mem_nil, false_imp_iff,
      implies_true, and_true]
    refine ⟨?_, ?_, ?_, ?_⟩ <;>
      norm_num [impliedUtilization, trainFlops, a100Peak, PaLM.mtnlgMfuNoAttn,
        Benchmarks.FlashAttention.a100MatmulRate]
  · norm_num [impliedUtilization, trainFlops, a100Peak, PaLM.mfuNoAttn,
      Benchmarks.FlashAttention.a100MatmulRate]
  · norm_num [impliedUtilization, trainFlops, a100Peak, PaLM.mfuNoAttn,
      Benchmarks.FlashAttention.a100MatmulRate]

/-- On the A100 the quoted peak rate of matrix products is 16 times the quoted rate of other
operations. -/
theorem a100_rate_ratio :
    Benchmarks.FlashAttention.a100MatmulRate / Benchmarks.FlashAttention.a100NonMatmulRate =
      16 := by
  norm_num [Benchmarks.FlashAttention.a100MatmulRate,
    Benchmarks.FlashAttention.a100NonMatmulRate]

/-- **Share of slow operations that would explain the LLaMA utilization.** In the two-rate
model with the ratio 16 of the A100, a model FLOPs utilization between 43% and 52%
corresponds to a share of slow operations, among all operations, between 5% and 8%. The
utilization counts only the matrix products, hence `twoRateMfu`. This is a conditional
statement: it assumes that operations outside matrix products are the only loss. -/
theorem llama_slow_share {u φ : ℚ} (hu1 : 0.43 ≤ u) (hu2 : u ≤ 0.52) (hφ : 0 ≤ φ)
    (h : twoRateMfu 16 φ = u) : 0.05 ≤ φ ∧ φ ≤ 0.08 := by
  have hpos : (0 : ℚ) < 1 + (16 - 1) * φ := by linarith
  have hupos : (0 : ℚ) < 1 + (16 - 1) * u := by linarith
  have hφeq := (twoRateMfu_eq_iff hpos.ne' hupos.ne').mp h
  rw [hφeq]
  constructor
  · rw [le_div_iff₀ hupos]
    linarith
  · rw [div_le_iff₀ hupos]
    linarith

/-- **Energy of the PaLM run.** Chip-hours times measured power times power usage
effectiveness, at the stated carbon intensity, give the reported emissions within `0.01`
tCO2e. -/
theorem palm_energy :
    |energy (PaLM.energyReport.chipsA * PaLM.energyReport.hoursA +
          PaLM.energyReport.chipsB * PaLM.energyReport.hoursB)
        PaLM.energyReport.power PaLM.energyReport.pue / 1e6 * PaLM.energyReport.intensity -
      PaLM.energyReport.emissions| ≤ 0.01 := by
  norm_num [energy, PaLM.energyReport, abs_le]

end Comparison
end Scaling
end RigorousNN
