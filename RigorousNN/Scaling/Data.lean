/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Data.Rat.Init
import Mathlib.Tactic.NormNum

/-!
# Published scaling-law constants, compute tables and cluster reports

Numbers printed in ten papers, recorded as rational data. Nothing here is measured or fitted
by this project. Each entry names the place in the arXiv source it was read from, by the
section title or the LaTeX label used there.

* `Kaplan` — Kaplan et al., *Scaling Laws for Neural Language Models* (arXiv:2001.08361):
  exponents and scales of the power laws, the exponents the paper derives from them, and the
  empirical exponents of compute-efficient training.
* `Chinchilla` — Hoffmann et al., *Training Compute-Optimal Large Language Models*
  (arXiv:2203.15556): the parametric fit, the exponents of the three approaches with their
  printed intervals, the frontier tables, and the table of large models.
* `Replication` — Besiroglu et al., *Chinchilla Scaling: A replication attempt*
  (arXiv:2404.10102): the refitted constants.
* `GPT3` — Brown et al., *Language Models are Few-Shot Learners* (arXiv:2005.14165): the
  training-compute table, the power-law fit printed in the compute figure, and the Penn Tree
  Bank perplexity.
* `LLaMA` — Touvron et al., *LLaMA: Open and Efficient Foundation Language Models*
  (arXiv:2302.13971): model sizes, architectures, training tokens, the reported throughput
  and cluster, and the table of GPU-hours and energy.
* `PaLM` — Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways*
  (arXiv:2204.02311): architectures, operations per token, training compute, throughput,
  the table of model FLOPs utilization of four large models, and the energy accounting.
* `DeepSeek` — *DeepSeek LLM* (arXiv:2401.02954): the operation count per token and its
  table, the allocation and hyperparameter laws, and the two models; *DeepSeek-V2*
  (arXiv:2405.04434), *DeepSeek-V3* (arXiv:2412.19437) and *DeepSeek-R1* (arXiv:2501.12948):
  model sizes, training tokens, clusters, GPU-hours and costs.

Losses are cross-entropies in nats per token. Compute is in floating-point operations unless
a name says PF-days.
-/

namespace RigorousNN
namespace Scaling
namespace Data

/-! ## Kaplan et al. (arXiv:2001.08361) -/

namespace Kaplan

/-- Exponent of `L(N) = (N_c / N) ^ α_N` (Section *Summary of Scaling Laws*; table of Appendix
*Summary of Power Laws*). -/
def alphaN : ℚ := 0.076

/-- Scale `N_c`, in non-embedding parameters. -/
def critN : ℚ := 8.8e13

/-- Exponent of `L(D) = (D_c / D) ^ α_D` (same places). -/
def alphaD : ℚ := 0.095

/-- Scale `D_c`, in tokens. -/
def critD : ℚ := 5.4e13

/-- Exponent of the loss in compute at fixed batch size (table of Appendix
*Summary of Power Laws*). -/
def alphaC : ℚ := 0.057

/-- Scale `C_c`, in PF-days. -/
def critC : ℚ := 1.6e7

/-- Exponent of `L(C_min) = (C_c^min / C_min) ^ α_C^min`, measured (same places). -/
def alphaCMin : ℚ := 0.050

/-- Scale `C_c^min`, in PF-days. -/
def critCMin : ℚ := 3.1e8

/-- Exponent of the critical batch size `B_crit = B_* / L ^ (1 / α_B)`. -/
def alphaB : ℚ := 0.21

/-- Scale `B_*`, in tokens (table of Appendix *Summary of Power Laws*). -/
def critB : ℚ := 2.1e8

/-- Exponent of the step term of `L(N, S)`. -/
def alphaS : ℚ := 0.76

/-- Scale `S_c`, in steps. -/
def critS : ℚ := 2.1e3

/-- Joint fit of `L(N, D)` (table of Section *Charting the Infinite Data Limit and
Overfitting*): `α_N`. -/
def jointAlphaN : ℚ := 0.076

/-- Joint fit of `L(N, D)`: `α_D`. -/
def jointAlphaD : ℚ := 0.103

/-- Joint fit of `L(N, D)`: `N_c`. -/
def jointCritN : ℚ := 6.4e13

/-- Joint fit of `L(N, D)`: `D_c`. -/
def jointCritD : ℚ := 1.8e13

/-- Joint fit of `L(N, S)` (table of Section *Results for `L(N, S_min)`*): `α_N`. -/
def stepsAlphaN : ℚ := 0.077

/-- Stated exponent of `D ∝ N ^ (α_N / α_D)` (Section *Summary of Scaling Laws*). -/
def statedDataExponent : ℚ := 0.74

/-- Stated value of the predicted `α_C^min = 1 / (1/α_S + 1/α_B + 1/α_N)` (Section
*Predictions from `L(N, S_min)`*). -/
def statedPredictedAlphaCMin : ℚ := 0.054

/-- Stated value of the same formula in the appendix *Empirical Model of Compute-Efficient
Frontier*. -/
def appendixPredictedAlphaCMin : ℚ := 0.052

/-- Stated value of the predicted exponent `α_C^min / α_N` of the optimal model size. -/
def statedPredictedParamExponent : ℚ := 0.71

/-- Empirical exponent of the optimal model size in compute (Appendix *Summary of Power Laws*). -/
def optParamExponent : ℚ := 0.73

/-- Empirical exponent of the batch size in compute (same table). -/
def optBatchExponent : ℚ := 0.24

/-- Empirical exponent of the number of steps in compute (same table). -/
def optStepExponent : ℚ := 0.03

/-- Stated exponent of the loss in compute once training is data-limited (Section
*Contradictions and a Conjecture*). -/
def statedDataLimitedExponent : ℚ := 0.03

/-- Vocabulary size of the byte-pair encoding (Section *Background and Methods*). -/
def vocab : ℕ := 50257

/-- Compute, in PF-days, at which the two trends are stated to intersect (label
`eq:SpecialPoint`). -/
def specialCompute : ℚ := 1e4

/-- Loss stated at that point, in nats per token. -/
def specialLoss : ℚ := 1.7

end Kaplan

/-! ## Hoffmann et al. (arXiv:2203.15556) -/

namespace Chinchilla

/-- Irreducible loss of the fit `E + A / N ^ α + B / D ^ β` (Appendix *Approach 3: Parametric
fitting of the loss*). -/
def fitE : ℚ := 1.69

/-- Coefficient `A` of the fit. -/
def fitA : ℚ := 406.4

/-- Coefficient `B` of the fit. -/
def fitB : ℚ := 410.7

/-- Exponent `α` as printed. -/
def fitAlpha : ℚ := 0.34

/-- Exponent `β` as printed. -/
def fitBeta : ℚ := 0.28

/-- Exponent `α` in a comment of the TeX source (`param_slope`). -/
def sourceAlpha : ℚ := 0.33917084

/-- Exponent `β` in a comment of the TeX source (`token_slope`). -/
def sourceBeta : ℚ := 0.2849083

/-- Exponents `a`, `b` of `N_opt ∝ C ^ a`, `D_opt ∝ C ^ b` with the printed 10th and 90th
percentiles. -/
structure Exponents where
  a : ℚ
  aLow : ℚ
  aHigh : ℚ
  b : ℚ
  bLow : ℚ
  bHigh : ℚ

/-- Approach 1, minimum over training curves (`tab:comparison`). -/
def approach1 : Exponents := ⟨0.50, 0.488, 0.502, 0.50, 0.501, 0.512⟩

/-- Approach 2, IsoFLOP profiles (`tab:comparison`). -/
def approach2 : Exponents := ⟨0.49, 0.462, 0.534, 0.51, 0.483, 0.529⟩

/-- Approach 3, parametric modelling of the loss (`tab:comparison`). -/
def approach3 : Exponents := ⟨0.46, 0.454, 0.455, 0.54, 0.542, 0.543⟩

/-- One row of a frontier table: a model size with the compute and the tokens that put it on
the compute-optimal frontier. -/
structure FrontierRow where
  params : ℚ
  flops : ℚ
  tokens : ℚ

/-- Frontier projected by Approach 1 (`tab:compute`). -/
def frontier1 : List FrontierRow :=
  [⟨400e6, 1.92e19, 8.0e9⟩, ⟨1e9, 1.21e20, 20.2e9⟩, ⟨10e9, 1.23e22, 205.1e9⟩,
   ⟨67e9, 5.76e23, 1.5e12⟩, ⟨175e9, 3.85e24, 3.7e12⟩, ⟨280e9, 9.90e24, 5.9e12⟩,
   ⟨520e9, 3.43e25, 11.0e12⟩, ⟨1e12, 1.27e26, 21.2e12⟩, ⟨10e12, 1.30e28, 216.2e12⟩]

/-- Frontier projected by Approach 2 (`tab:compute23`). -/
def frontier2 : List FrontierRow :=
  [⟨400e6, 1.84e19, 7.7e9⟩, ⟨1e9, 1.20e20, 20.0e9⟩, ⟨10e9, 1.32e22, 219.5e9⟩,
   ⟨67e9, 6.88e23, 1.7e12⟩, ⟨175e9, 4.54e24, 4.3e12⟩, ⟨280e9, 1.18e25, 7.1e12⟩,
   ⟨520e9, 4.19e25, 13.4e12⟩, ⟨1e12, 1.59e26, 26.5e12⟩, ⟨10e12, 1.75e28, 292.0e12⟩]

/-- Frontier projected by Approach 3 (`tab:compute23`), as printed. The compute of the 175 billion
row is printed as `1.26e+24`. -/
def frontier3 : List FrontierRow :=
  [⟨400e6, 2.21e19, 9.2e9⟩, ⟨1e9, 1.62e20, 27.1e9⟩, ⟨10e9, 2.46e22, 410.1e9⟩,
   ⟨67e9, 1.71e24, 4.1e12⟩, ⟨175e9, 1.26e24, 12.0e12⟩, ⟨280e9, 3.52e25, 20.1e12⟩,
   ⟨520e9, 1.36e26, 43.5e12⟩, ⟨1e12, 5.65e26, 94.1e12⟩, ⟨10e12, 8.55e28, 1425.5e12⟩]

/-- The 175 billion row of `tab:compute23`, Approach 3. -/
def frontier3Row175 : FrontierRow := ⟨175e9, 1.26e24, 12.0e12⟩

/-- Statement of Section *Optimal model scaling* about a 175 billion parameter model:
compute and tokens. -/
def text175 : FrontierRow := ⟨175e9, 4.41e24, 4.2e12⟩

/-- Compute used to train Gopher (caption of the figure `fig:approach1`). -/
def gopherFlops : ℚ := 5.76e23

/-- A trained model: name, parameters, training tokens. -/
structure Model where
  name : String
  params : ℚ
  tokens : ℚ

/-- Large dense models and their training tokens (`tab:llms`). -/
def models : List Model :=
  [⟨"LaMDA", 137e9, 168e9⟩, ⟨"GPT-3", 175e9, 300e9⟩, ⟨"Jurassic", 178e9, 300e9⟩,
   ⟨"Gopher", 280e9, 300e9⟩, ⟨"MT-NLG 530B", 530e9, 270e9⟩]

/-- One row of the comparison of the detailed operation count with `6 · N · D`
(`tab:flops`): parameters, layers, width, feed-forward width, heads, key size, and the ratio
of the detailed count to `6 · N · D`. -/
structure FlopRatioRow where
  params : ℚ
  layers : ℕ
  dModel : ℕ
  dFF : ℕ
  heads : ℕ
  keySize : ℕ
  ratio : ℚ

/-- The table `tab:flops`. -/
def flopRatios : List FlopRatioRow :=
  [⟨73e6, 10, 640, 2560, 10, 64, 1.03⟩, ⟨305e6, 20, 1024, 4096, 16, 64, 1.10⟩,
   ⟨552e6, 24, 1280, 5120, 10, 128, 1.08⟩, ⟨1.1e9, 26, 1792, 7168, 14, 128, 1.04⟩,
   ⟨1.6e9, 28, 2048, 8192, 16, 128, 1.03⟩, ⟨6.8e9, 40, 3584, 14336, 28, 128, 0.99⟩]

/-- Chinchilla (`tab:llms`). -/
def chinchilla : Model := ⟨"Chinchilla", 70e9, 1.4e12⟩

/-- Gopher (`tab:llms`). -/
def gopher : Model := ⟨"Gopher", 280e9, 300e9⟩

end Chinchilla

/-! ## Besiroglu et al. (arXiv:2404.10102) -/

namespace Replication

/-- Refitted irreducible loss (the box *Our estimated model*). -/
def fitE : ℚ := 1.8172

/-- Refitted coefficient `A`. -/
def fitA : ℚ := 482.01

/-- Refitted coefficient `B`. -/
def fitB : ℚ := 2085.43

/-- Refitted exponent `α`. -/
def fitAlpha : ℚ := 0.3478

/-- Refitted exponent `β`. -/
def fitBeta : ℚ := 0.3658

end Replication

/-! ## Brown et al. (arXiv:2005.14165) -/

namespace GPT3

/-- One row of the training-compute table
(`table:total_compute_calculations`): compute in PF-days and in operations,
parameters in millions, training tokens in billions, operations per parameter and token. -/
structure ComputeRow where
  name : String
  pfDays : ℚ
  flops : ℚ
  paramsM : ℚ
  tokensB : ℚ
  flopsPerParamToken : ℚ

/-- The table `tables/total_compute_calculations.tex`. -/
def computeTable : List ComputeRow :=
  [⟨"T5-Small", 2.08, 1.80e20, 60, 1000, 3⟩,
   ⟨"T5-Base", 7.64, 6.60e20, 220, 1000, 3⟩,
   ⟨"T5-Large", 26.7, 2.31e21, 770, 1000, 3⟩,
   ⟨"T5-3B", 104, 9.00e21, 3000, 1000, 3⟩,
   ⟨"T5-11B", 382, 3.30e22, 11000, 1000, 3⟩,
   ⟨"BERT-Base", 1.89, 1.64e20, 109, 250, 6⟩,
   ⟨"BERT-Large", 6.16, 5.33e20, 355, 250, 6⟩,
   ⟨"RoBERTa-Base", 17.4, 1.50e21, 125, 2000, 6⟩,
   ⟨"RoBERTa-Large", 49.3, 4.26e21, 355, 2000, 6⟩,
   ⟨"GPT-3 Small", 2.60, 2.25e20, 125, 300, 6⟩,
   ⟨"GPT-3 Medium", 7.42, 6.41e20, 356, 300, 6⟩,
   ⟨"GPT-3 Large", 15.8, 1.37e21, 760, 300, 6⟩,
   ⟨"GPT-3 XL", 27.5, 2.38e21, 1320, 300, 6⟩,
   ⟨"GPT-3 2.7B", 55.2, 4.77e21, 2650, 300, 6⟩,
   ⟨"GPT-3 6.7B", 139, 1.20e22, 6660, 300, 6⟩,
   ⟨"GPT-3 13B", 268, 2.31e22, 12850, 300, 6⟩,
   ⟨"GPT-3 175B", 3640, 3.14e23, 174600, 300, 6⟩]

/-- One row of the architecture table (`table:param`), with the parameters in millions as
listed in the training-compute table. -/
structure ArchRow where
  name : String
  layers : ℕ
  dModel : ℕ
  heads : ℕ
  headDim : ℕ
  paramsM : ℚ

/-- The table `tables/param.tex`, as printed. -/
def archTable : List ArchRow :=
  [⟨"GPT-3 Small", 12, 768, 12, 64, 125⟩, ⟨"GPT-3 Medium", 24, 1024, 16, 64, 356⟩,
   ⟨"GPT-3 Large", 24, 1536, 16, 96, 760⟩, ⟨"GPT-3 XL", 24, 2048, 24, 128, 1320⟩,
   ⟨"GPT-3 2.7B", 32, 2560, 32, 80, 2650⟩, ⟨"GPT-3 6.7B", 32, 4096, 32, 128, 6660⟩,
   ⟨"GPT-3 13B", 40, 5140, 40, 128, 12850⟩, ⟨"GPT-3 175B", 96, 12288, 96, 128, 174600⟩]

/-- The smallest model of the architecture table. -/
def archSmall : ArchRow := ⟨"GPT-3 Small", 12, 768, 12, 64, 125⟩

/-- The row of GPT-3 XL. -/
def archXL : ArchRow := ⟨"GPT-3 XL", 24, 2048, 24, 128, 1320⟩

/-- The 13 billion parameter model of the architecture table, as printed. -/
def arch13B : ArchRow := ⟨"GPT-3 13B", 40, 5140, 40, 128, 12850⟩

/-- The largest model of the architecture table. -/
def arch175B : ArchRow := ⟨"GPT-3 175B", 96, 12288, 96, 128, 174600⟩

/-- Context length of all models (`content/appendices/model_training.tex`). -/
def ctx : ℕ := 2048

/-- Training compute of GPT-3 175B, in PF-days (same table). -/
def pfDays175 : ℚ := 3640

/-- Prefactor of the fit `L = 2.57 · C ^ (-0.048)` printed in the legend of the compute
figure (`graphs/img/LanguageModelingComputePareto.png`), `C` in PF-days. -/
def fitPrefactor : ℚ := 2.57

/-- Exponent of that fit. -/
def fitExponent : ℚ := 0.048

/-- Zero-shot perplexity of GPT-3 on the Penn Tree Bank (`table:language`). -/
def ptbPerplexity : ℚ := 20.5

/-- Previous zero-shot state of the art on the Penn Tree Bank quoted there. -/
def ptbPerplexityPrevious : ℚ := 35.8

end GPT3

/-! ## Touvron et al. (arXiv:2302.13971) -/

namespace LLaMA

/-- One training run: parameters, training tokens (`tab:architecture`), GPU-hours and energy in
MWh (`tab:cf`). -/
structure Run where
  name : String
  params : ℚ
  tokens : ℚ
  gpuHours : ℚ
  energyMWh : ℚ

/-- Architecture of one model (`tab:architecture`): parameters, width, heads, layers. -/
structure ArchRow where
  params : ℚ
  dModel : ℕ
  heads : ℕ
  layers : ℕ

/-- The table `tab:architecture`. -/
def archs : List ArchRow :=
  [⟨6.7e9, 4096, 32, 32⟩, ⟨13.0e9, 5120, 40, 40⟩, ⟨32.5e9, 6656, 52, 60⟩,
   ⟨65.2e9, 8192, 64, 80⟩]

/-- The four models. -/
def runs : List Run :=
  [⟨"LLaMA-7B", 6.7e9, 1.0e12, 82432, 36⟩, ⟨"LLaMA-13B", 13.0e9, 1.0e12, 135168, 59⟩,
   ⟨"LLaMA-33B", 32.5e9, 1.4e12, 530432, 233⟩, ⟨"LLaMA-65B", 65.2e9, 1.4e12, 1022362, 449⟩]

/-- The largest model. -/
def run65 : Run := ⟨"LLaMA-65B", 65.2e9, 1.4e12, 1022362, 449⟩

/-- GPU-hours and energy in MWh quoted for OPT-175B and BLOOM-175B (`tab:cf`). -/
def otherRuns : List (String × ℚ × ℚ) :=
  [("OPT-175B", 809472, 356), ("BLOOM-175B", 1082880, 475)]

/-- Reported throughput of the 65B model, in tokens per second and GPU (Section *Efficient
implementation*). -/
def tokensPerSecondPerGpu : ℚ := 380

/-- Number of A100 GPUs (same place). -/
def gpus : ℚ := 2048

/-- Reported duration of the 65B run, in days (same place). -/
def days : ℚ := 21

/-- Power per GPU assumed in `tab:cf`, in watts. -/
def gpuPower : ℚ := 400

/-- Power usage effectiveness assumed in `tab:cf`. -/
def pue : ℚ := 1.1

/-- Cluster assumed for OPT-175B in the caption of `tab:cf`: number of GPUs. -/
def optGpus : ℚ := 992

/-- Cluster assumed for OPT-175B in the caption of `tab:cf`: days. -/
def optDays : ℚ := 34

end LLaMA

/-! ## Chowdhery et al. (arXiv:2204.02311) -/

namespace PaLM

/-- One model: architecture (`table:model-hyperparams`) and compute usage
(`table:compute-usage`). Operations per token are in units of `10 ^ 12`; `tflopsPerToken`
counts the non-attention and attention operations, `tflopsPerTokenRemat` also the
rematerialization. -/
structure Row where
  name : String
  layers : ℕ
  heads : ℕ
  dModel : ℕ
  params : ℚ
  tflopsPerToken : ℚ
  tflopsPerTokenRemat : ℚ
  trainFlops : ℚ
  pfDays : ℚ
  tokens : ℚ

/-- The three models. The training tokens are those of the caption of
`table:compute-usage`. -/
def rows : List Row :=
  [⟨"PaLM 8B", 32, 16, 4096, 8.63e9, 0.0550, 0.0561, 4.29e22, 497, 780e9⟩,
   ⟨"PaLM 62B", 64, 32, 8192, 62.50e9, 0.388, 0.392, 3.08e23, 3570, 795e9⟩,
   ⟨"PaLM 540B", 118, 48, 18432, 540.35e9, 3.28, 4.10, 2.56e24, 29600, 780e9⟩]

/-- The largest model. -/
def row540 : Row := ⟨"PaLM 540B", 118, 48, 18432, 540.35e9, 3.28, 4.10, 2.56e24, 29600, 780e9⟩

/-- Attention head size of all models (caption of `table:model-hyperparams`). -/
def headDim : ℕ := 256

/-- Sequence length of all models (Section *Training Setup*). -/
def ctx : ℕ := 2048

/-- Average training throughput of the 540B model, in tokens per second
(appendix `sec:compute-usage`). -/
def throughput : ℚ := 238.3e3

/-- Number of TPU v4 chips. -/
def chips : ℚ := 6144

/-- Peak rate of one TPU v4 chip used in the utilization calculation, in operations per
second. -/
def tpuV4Peak : ℚ := 275e12

/-- Parameters used in the printed utilization calculation. -/
def paramsInCalc : ℚ := 540e9

/-- Reported model FLOPs utilization without self-attention. -/
def mfuNoAttn : ℚ := 0.457

/-- Reported model FLOPs utilization with self-attention. -/
def mfuAttn : ℚ := 0.462

/-- Reported hardware FLOPs utilization, which includes rematerialization. -/
def hfu : ℚ := 0.578

/-- Model FLOPs utilization of four large models (`table:training-efficiency`). -/
def mfuTable : List (String × ℚ) :=
  [("GPT-3", 0.213), ("Gopher", 0.325), ("Megatron-Turing NLG", 0.302), ("PaLM", 0.462)]

/-- Megatron-Turing NLG 530B, as quoted in the appendix: sequences per step. -/
def mtnlgBatch : ℚ := 1920

/-- Megatron-Turing NLG 530B: tokens per sequence. -/
def mtnlgSeqLen : ℚ := 2048

/-- Megatron-Turing NLG 530B: seconds per step. -/
def mtnlgStepTime : ℚ := 60.1

/-- Megatron-Turing NLG 530B: number of A100 GPUs. -/
def mtnlgGpus : ℚ := 2240

/-- Megatron-Turing NLG 530B: parameters. -/
def mtnlgParams : ℚ := 530e9

/-- Peak matrix-product rate of the A100 used in that calculation, in operations per
second. -/
def a100Peak : ℚ := 312e12

/-- Megatron-Turing NLG 530B: reported model FLOPs utilization without self-attention. -/
def mtnlgMfuNoAttn : ℚ := 0.297

/-- Energy accounting of the 540B run (appendix `sec:compute-usage`): chips and hours of the
two phases, measured power per chip in watts, power usage effectiveness, carbon intensity in
tCO2e per MWh, and the reported emissions in tCO2e. -/
structure EnergyReport where
  chipsA : ℚ
  hoursA : ℚ
  chipsB : ℚ
  hoursB : ℚ
  power : ℚ
  pue : ℚ
  intensity : ℚ
  emissions : ℚ

/-- The energy accounting as printed. -/
def energyReport : EnergyReport := ⟨6144, 1200, 3072, 336, 378.5, 1.08, 0.079, 271.43⟩

end PaLM

/-! ## DeepSeek (arXiv:2401.02954, 2405.04434, 2412.19437, 2501.12948) -/

namespace DeepSeek

/-- One row of the comparison of model-scale representations of *DeepSeek LLM*
(`tab:6nd_approximation_error`): layers, width, non-embedding parameters `N₁`, complete
parameters `N₂`, non-embedding operations per token `M`, and the printed ratios `6N₁/M` and
`6N₂/M`. -/
structure ScaleRow where
  layers : ℕ
  dModel : ℕ
  n1 : ℚ
  n2 : ℚ
  m : ℚ
  ratio1 : ℚ
  ratio2 : ℚ

/-- The table `tab:6nd_approximation_error`. -/
def scaleTable : List ScaleRow :=
  [⟨8, 512, 25.2e6, 77.6e6, 352e6, 0.43, 1.32⟩, ⟨12, 768, 84.9e6, 164e6, 963e6, 0.53, 1.02⟩,
   ⟨24, 1024, 302e6, 407e6, 3.02e9, 0.60, 0.81⟩, ⟨24, 2048, 1.21e9, 1.42e9, 9.66e9, 0.75, 0.88⟩,
   ⟨32, 4096, 6.44e9, 6.86e9, 45.1e9, 0.85, 0.91⟩,
   ⟨40, 5120, 12.6e9, 13.1e9, 85.6e9, 0.88, 0.92⟩,
   ⟨80, 8192, 64.4e9, 65.3e9, 419e9, 0.92, 0.94⟩]

/-- Vocabulary size used in that table. -/
def tableVocab : ℕ := 102400

/-- Sequence length used in that table. -/
def tableSeqLen : ℕ := 4096

/-- Coefficient of `M_opt = M_base · C ^ a` (`eqa:m_d_formulae`). -/
def mBase : ℚ := 0.1715

/-- Exponent `a` of the optimal model scale. -/
def allocA : ℚ := 0.5243

/-- Coefficient of `D_opt = D_base · C ^ b`. -/
def dBase : ℚ := 5.8316

/-- Exponent `b` of the optimal number of tokens. -/
def allocB : ℚ := 0.4757

/-- Coefficient of the learning-rate law `η_opt = 0.3118 · C ^ (-0.1250)`
(`eqa:bsz_lr_formulae`). -/
def lrCoeff : ℚ := 0.3118

/-- Exponent of the learning-rate law. -/
def lrExponent : ℚ := 0.1250

/-- Coefficient of the batch-size law `B_opt = 0.2920 · C ^ 0.3271`, in tokens. -/
def batchCoeff : ℚ := 0.2920

/-- Exponent of the batch-size law. -/
def batchExponent : ℚ := 0.3271

/-- Allocation exponents `(a, b)` for different training data (`tab:scaling_allocate_coeff`). -/
def allocationTable : List (String × ℚ × ℚ) :=
  [("OpenAI (OpenWebText2)", 0.73, 0.27), ("Chinchilla (MassiveText)", 0.49, 0.51),
   ("Ours (Early Data)", 0.450, 0.550), ("Ours (Current Data)", 0.524, 0.476),
   ("Ours (OpenWebText2)", 0.578, 0.422)]

/-- A model of the *DeepSeek LLM* family (`tab:architecture`): layers, width, heads, context
length, sequences per batch, learning rate, training tokens. -/
structure LLMSpec where
  name : String
  layers : ℕ
  dModel : ℕ
  heads : ℕ
  ctx : ℕ
  batchSeqs : ℕ
  lr : ℚ
  tokens : ℚ

/-- DeepSeek LLM 7B. -/
def llm7B : LLMSpec := ⟨"DeepSeek LLM 7B", 30, 4096, 32, 4096, 2304, 4.2e-4, 2.0e12⟩

/-- DeepSeek LLM 67B. -/
def llm67B : LLMSpec := ⟨"DeepSeek LLM 67B", 95, 8192, 64, 4096, 4608, 3.2e-4, 2.0e12⟩

/-- DeepSeek-V2: total parameters. -/
def v2TotalParams : ℚ := 236e9

/-- DeepSeek-V2: parameters activated for each token. -/
def v2ActiveParams : ℚ := 21e9

/-- DeepSeek-V2: pre-training tokens. -/
def v2Tokens : ℚ := 8.1e12

/-- DeepSeek-V3: total parameters. -/
def v3TotalParams : ℚ := 671e9

/-- DeepSeek-V3: parameters activated for each token. -/
def v3ActiveParams : ℚ := 37e9

/-- DeepSeek-V3: pre-training tokens. -/
def v3Tokens : ℚ := 14.8e12

/-- DeepSeek-V3: number of H800 GPUs of the cluster. -/
def v3Gpus : ℚ := 2048

/-- DeepSeek-V3: GPU-hours per trillion pre-training tokens. -/
def v3GpuHoursPerTrillion : ℚ := 180e3

/-- DeepSeek-V3: days on the cluster per trillion pre-training tokens. -/
def v3DaysPerTrillion : ℚ := 3.7

/-- A cost table: GPU-hours and US dollars of the stages, and the printed totals. -/
structure CostTable where
  gpuHours : List ℚ
  totalGpuHours : ℚ
  usd : List ℚ
  totalUsd : ℚ

/-- Training costs of DeepSeek-V3 (pre-training, context extension, post-training). -/
def v3Costs : CostTable :=
  ⟨[2664e3, 119e3, 5e3], 2788e3, [5.328e6, 0.238e6, 0.01e6], 5.576e6⟩

/-- Assumed rental price of an H800, in US dollars per GPU-hour. -/
def gpuHourPrice : ℚ := 2

/-- Training costs of DeepSeek-R1 (R1-Zero, data creation, R1), table `tab:cost`. -/
def r1Costs : CostTable := ⟨[101e3, 5e3, 41e3], 147e3, [202e3, 10e3, 82e3], 294e3⟩

/-- DeepSeek-R1: number of H800 GPUs (`64*8`). -/
def r1Gpus : ℚ := 64 * 8

/-- DeepSeek-R1: hours of the R1-Zero run. -/
def r1ZeroHours : ℚ := 198

/-- DeepSeek-R1: hours of the R1 run. -/
def r1Hours : ℚ := 80

end DeepSeek

end Data
end Scaling
end RigorousNN
