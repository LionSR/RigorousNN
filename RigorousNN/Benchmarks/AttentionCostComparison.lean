/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Algebra.Order.AbsoluteValue.Basic
import Mathlib.Data.Rat.Cast.Order
import RigorousNN.Benchmarks.FlashAttention
import RigorousNN.NN.AttentionCost

/-!
# The communication-versus-computation model against published throughput

The model of `RigorousNN.NN.AttentionCost` is evaluated with the constants quoted for the
A100 and compared, with no fitted parameter, with the forward-pass figures of
FlashAttention-2 recorded in `RigorousNN.Benchmarks.FlashAttention`. Every comparison is a
theorem about the recorded numbers.

* `overhead R v` — the overhead `R / v - 1` implied by a measured throughput `v` on a machine
  with peak matrix-product rate `R`: total time divided by matrix-product time, minus one.
* `standardRatio`, `blockedRatio` — the model's ratio of communication time to
  matrix-product time, in the units of the data (TFLOPs/s and TB/s); `standardRatio_eq` and
  `blockedRatio_eq` identify them with the ratios proved in `RigorousNN.NN.AttentionCost`.

## Results

* `standard_model_le_overhead_hd64`, `standard_model_le_overhead_hd128` — for standard
  attention, even the largest predicted communication ratio is below every measured overhead:
  the model explains part of the overhead and does not overshoot.
* `standard_overhead_inverse_headDim` — the model predicts an overhead inversely proportional
  to the head dimension; at the longest measured sequence the measured overheads for head
  dimensions 64 and 128 have ratio within 4% of 2.
* `blocked_model_gt_overhead_hd64`, `blocked_model_gt_overhead_hd128` — for the blocked
  pass, even the smallest predicted communication ratio exceeds every measured overhead of
  FlashAttention-2: charging every block load to slow memory, with no overlap, is refuted by
  the data.
* `flash_memory_doubles`, `flash_runtime_quadruples` — in the tables of FlashAttention the
  memory doubles and the runtime quadruples when the sequence length doubles.
* `fa3Ablation_consistent` — the reported throughputs of the FlashAttention-3 ablation agree
  with `4 · seqlen² · headDim · heads · batch / time`.
-/

namespace RigorousNN
namespace Benchmarks
namespace FlashAttention

open RigorousNN.NN

/-- Overhead implied by a measured throughput `v` (same unit as `R`): total time divided by
matrix-product time at the peak rate, minus one. -/
def overhead (R v : ℚ) : ℚ := R / v - 1

/-- Model: communication time over matrix-product time for standard attention, with `b`
bytes per element, peak rate `R` in TFLOPs/s, head dimension `d`, bandwidth `B` in TB/s. -/
def standardRatio (b R d B : ℚ) : ℚ := b * R / (d * B)

/-- Model: communication time over matrix-product time for the blocked pass with query
blocks of `Br` rows. -/
def blockedRatio (b R Br B : ℚ) : ℚ := b * R / (2 * Br * B)

/-- The machine of the model with peak rate `R` TFLOPs/s and bandwidth `B` TB/s. -/
noncomputable def machine (R B : ℚ) (hR : 0 < R) (hB : 0 < B) : Hardware where
  hbmBandwidth := (B : ℝ) * 10 ^ 12
  matmulRate := (R : ℝ) * 10 ^ 12
  hbmBandwidth_pos := mul_pos (Rat.cast_pos.mpr hB) (by positivity)
  matmulRate_pos := mul_pos (Rat.cast_pos.mpr hR) (by positivity)

/-- `standardRatio` is the ratio proved in `standard_comm_div_matmul`. -/
theorem standardRatio_eq (fmt : FloatFormat) (R B : ℚ) (hR : 0 < R) (hB : 0 < B) {N d : ℕ}
    (hN : 0 < N) (hd : 0 < d) :
    (machine R B hR hB).commTime fmt (4 * N ^ 2) /
        (machine R B hR hB).matmulTime (matmulFlops N d) =
      ((standardRatio fmt.bytes R d B : ℚ) : ℝ) := by
  have hB' : (B : ℝ) ≠ 0 := (Rat.cast_pos.mpr hB).ne'
  have hd' : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd.ne'
  rw [standard_comm_div_matmul _ fmt hN hd]
  simp only [machine, standardRatio]
  push_cast
  field_simp

/-- `blockedRatio` is the ratio proved in `flash2_comm_div_matmul`. -/
theorem blockedRatio_eq (fmt : FloatFormat) (R B : ℚ) (hR : 0 < R) (hB : 0 < B) {Tr Br d : ℕ}
    (hTr : 0 < Tr) (hBr : 0 < Br) (hd : 0 < d) :
    (machine R B hR hB).commTime fmt (2 * Tr * (Tr * Br) * d) /
        (machine R B hR hB).matmulTime (matmulFlops (Tr * Br) d) =
      ((blockedRatio fmt.bytes R Br B : ℚ) : ℝ) := by
  have hB' : (B : ℝ) ≠ 0 := (Rat.cast_pos.mpr hB).ne'
  have hBr' : (Br : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hBr.ne'
  rw [flash2_comm_div_matmul _ fmt hTr hBr hd]
  simp only [machine, blockedRatio]
  push_cast
  field_simp

/-! ## Standard attention -/

/-- **Standard attention, head dimension 64.** With 16-bit storage and the lower end of the
quoted bandwidth, the predicted communication ratio is `13 / 2`, and it is at most the
overhead implied by every measured throughput of the PyTorch implementation. -/
theorem standard_model_le_overhead_hd64 :
    standardRatio 2 a100MatmulRate 64 a100BandwidthLow = 13 / 2 ∧
      ∀ v ∈ flash2_causal_False_hdim_64_fwd.measured .pytorch,
        standardRatio 2 a100MatmulRate 64 a100BandwidthLow ≤ overhead a100MatmulRate v := by
  refine ⟨by norm_num [standardRatio, a100MatmulRate, a100BandwidthLow], fun v hv => ?_⟩
  have hmem : flash2_causal_False_hdim_64_fwd.measured .pytorch = [29, 34, 35, 37, 37] := rfl
  rw [hmem] at hv
  simp only [List.mem_cons, List.mem_nil_iff, or_false] at hv
  rcases hv with rfl | rfl | rfl | rfl | rfl <;>
    norm_num [standardRatio, overhead, a100MatmulRate, a100BandwidthLow]

/-- **Standard attention, head dimension 128.** The predicted communication ratio is
`13 / 4`, again at most every measured overhead. -/
theorem standard_model_le_overhead_hd128 :
    standardRatio 2 a100MatmulRate 128 a100BandwidthLow = 13 / 4 ∧
      ∀ v ∈ flash2_causal_False_hdim_128_fwd.measured .pytorch,
        standardRatio 2 a100MatmulRate 128 a100BandwidthLow ≤ overhead a100MatmulRate v := by
  refine ⟨by norm_num [standardRatio, a100MatmulRate, a100BandwidthLow], fun v hv => ?_⟩
  have hmem : flash2_causal_False_hdim_128_fwd.measured .pytorch = [42, 56, 60, 63, 67] := rfl
  rw [hmem] at hv
  simp only [List.mem_cons, List.mem_nil_iff, or_false] at hv
  rcases hv with rfl | rfl | rfl | rfl | rfl <;>
    norm_num [standardRatio, overhead, a100MatmulRate, a100BandwidthLow]

/-- **The `1 / d` law.** The model predicts that doubling the head dimension halves the
overhead of standard attention. At the longest sequence for which the PyTorch implementation
runs, the measured throughputs are `37` and `67` TFLOPs/s for head dimensions 64 and 128,
and the ratio of the implied overheads is within `1 / 25` of `2`. -/
theorem standard_overhead_inverse_headDim :
    (flash2_causal_False_hdim_64_fwd.measured .pytorch).getLast? = some 37 ∧
      (flash2_causal_False_hdim_128_fwd.measured .pytorch).getLast? = some 67 ∧
      standardRatio 2 a100MatmulRate 64 a100BandwidthLow =
        2 * standardRatio 2 a100MatmulRate 128 a100BandwidthLow ∧
      |overhead a100MatmulRate 37 / overhead a100MatmulRate 67 - 2| < 1 / 25 := by
  refine ⟨rfl, rfl, ?_, ?_⟩
  · norm_num [standardRatio, a100MatmulRate, a100BandwidthLow]
  · rw [abs_lt]
    constructor <;> norm_num [overhead, a100MatmulRate]

/-! ## The blocked pass -/

/-- **The blocked pass, head dimension 64.** With query blocks of 128 rows and the upper end
of the quoted bandwidth, the predicted communication ratio is `39 / 32`, and it exceeds the
overhead implied by every measured throughput of FlashAttention-2: the measured kernel is
faster than the model allows. -/
theorem blocked_model_gt_overhead_hd64 :
    blockedRatio 2 a100MatmulRate 128 a100BandwidthHigh = 39 / 32 ∧
      ∀ v ∈ flash2_causal_False_hdim_64_fwd.measured .flashAttention2,
        overhead a100MatmulRate v < blockedRatio 2 a100MatmulRate 128 a100BandwidthHigh := by
  refine ⟨by norm_num [blockedRatio, a100MatmulRate, a100BandwidthHigh], fun v hv => ?_⟩
  have hmem : flash2_causal_False_hdim_64_fwd.measured .flashAttention2 =
      [178, 191, 193, 192, 192, 192] := rfl
  rw [hmem] at hv
  simp only [List.mem_cons, List.mem_nil_iff, or_false] at hv
  rcases hv with rfl | rfl | rfl | rfl | rfl | rfl <;>
    norm_num [blockedRatio, overhead, a100MatmulRate, a100BandwidthHigh]

/-- **The blocked pass, head dimension 128.** The same holds for head dimension 128. -/
theorem blocked_model_gt_overhead_hd128 :
    ∀ v ∈ flash2_causal_False_hdim_128_fwd.measured .flashAttention2,
      overhead a100MatmulRate v < blockedRatio 2 a100MatmulRate 128 a100BandwidthHigh := by
  intro v hv
  have hmem : flash2_causal_False_hdim_128_fwd.measured .flashAttention2 =
      [209, 224, 227, 222, 224, 223] := rfl
  rw [hmem] at hv
  simp only [List.mem_cons, List.mem_nil_iff, or_false] at hv
  rcases hv with rfl | rfl | rfl | rfl | rfl | rfl <;>
    norm_num [blockedRatio, overhead, a100MatmulRate, a100BandwidthHigh]

/-! ## Scaling in the tables of FlashAttention -/

/-- **Linear memory.** From sequence length 1024 on, the recorded memory of FlashAttention
doubles exactly whenever the sequence length doubles. -/
theorem flash_memory_doubles :
    (memory_use.row "FlashAttention").drop 3 =
      [209, 2 * 209, 4 * 209, 8 * 209, 16 * 209, 32 * 209, 64 * 209] := by
  have h : memory_use.row "FlashAttention" =
      [22, 44, 104, 209, 418, 836, 1672, 3344, 6688, 13376] := rfl
  rw [h]
  norm_num

/-- **Quadratic runtime.** From sequence length 8192 on, the recorded forward runtime of
FlashAttention grows by a factor between `3.99` and `4.01` whenever the sequence length
doubles. -/
theorem flash_runtime_quadruples :
    (forward_pass.row "FlashAttention").drop 6 = [33.54, 134.03, 535.95, 2147.05] ∧
      (3.99 : ℚ) * 33.54 < 134.03 ∧ (134.03 : ℚ) < 4.01 * 33.54 ∧
      (3.99 : ℚ) * 134.03 < 535.95 ∧ (535.95 : ℚ) < 4.01 * 134.03 ∧
      (3.99 : ℚ) * 535.95 < 2147.05 ∧ (2147.05 : ℚ) < 4.01 * 535.95 := by
  refine ⟨rfl, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> norm_num

/-! ## Consistency of the reported throughput -/

/-- The throughput convention `4 · seqlen² · headDim · heads · batch / time` reproduces the
three reported values of the FlashAttention-3 ablation to within half a TFLOP/s. -/
theorem fa3Ablation_consistent :
    ∀ row ∈ fa3Ablation,
      |4 * 8448 ^ 2 * 128 * 16 * 4 / (row.timeMs / 1000) / 10 ^ 12 - row.tflops| < 1 / 2 := by
  intro row hrow
  simp only [fa3Ablation, List.mem_cons, List.mem_nil_iff, or_false] at hrow
  rcases hrow with rfl | rfl | rfl <;> (rw [abs_lt]; constructor <;> norm_num)

end FlashAttention
end Benchmarks
end RigorousNN
