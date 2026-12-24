/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Communication versus computation in attention

A two-term cost model for one attention head on a sequence of length `N` with head dimension
`d`: the number of matrix elements moved between slow memory and the chip (*communication*),
and the number of floating-point operations spent in the two matrix products (*computation*).

The communication counts are written as the loop nests of the algorithms and then evaluated
in closed form.

* `standardTraffic` — standard attention (Algorithm 0 of Dao et al., 2022), which writes the
  `N × N` score and probability matrices to slow memory.
* `flash1Traffic` — FlashAttention (Algorithm 1 of the same paper): outer loop over key
  blocks, inner loop over query blocks, with the partial output and the two row statistics
  read and written in every inner step.
* `flash2Traffic` — the loop order of the FlashAttention-2 kernel: one pass per query block
  over all key blocks, the output written once.
* `blockMatmulFlops` — the matrix-product work of a blocked pass; it does not depend on the
  blocking (`blockMatmulFlops_eq`).

## Main results

* `flash2Traffic_lt_flash1Traffic` — with at most as many query blocks as key blocks, the
  FlashAttention-2 loop order moves strictly fewer elements.
* `flash2Traffic_le_standardTraffic_iff` — exact criterion for the blocked pass to move no
  more elements than standard attention; `d ≤ 2 * Br` suffices.
* `standard_comm_div_matmul`, `flash2_comm_div_matmul` — in a machine with memory bandwidth
  `B` and matrix-product rate `R`, the ratio of communication time to computation time is
  `bytes * R / (d * B)` for standard attention and `bytes * R / (2 * Br * B)` for the blocked
  pass, independently of the sequence length; for the blocked pass it is also independent of
  the head dimension.
* `flash2_comm_le_matmul_iff` — loading the key and value blocks takes no longer than the
  matrix products exactly when `bytes * R ≤ 2 * Br * B`. This concerns the key and value
  loads only; `flash2Traffic_le_keyValue` bounds the whole traffic of the blocked pass by
  `1 + 3 / (2 * Tr)` times the key and value traffic.

The model charges every load of a block to slow memory. It has no cache between the two
memory levels, does not let communication overlap with computation, and does not count the
non-matrix-product operations of the softmax. The size of the fast memory does not enter; for
programs with a bounded number of registers see `RigorousNN.NN.ExternalMemory`.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

/-! ## Floating-point formats -/

/-- A binary floating-point format: total width, exponent width and fraction width. -/
structure FloatFormat where
  /-- Total number of bits. -/
  bits : ℕ
  /-- Number of exponent bits. -/
  exponentBits : ℕ
  /-- Number of fraction (mantissa) bits. -/
  fractionBits : ℕ

namespace FloatFormat

/-- IEEE 754 binary32. -/
def fp32 : FloatFormat := ⟨32, 8, 23⟩

/-- IEEE 754 binary16. -/
def fp16 : FloatFormat := ⟨16, 5, 10⟩

/-- bfloat16: the width of binary16 with the exponent range of binary32. -/
def bf16 : FloatFormat := ⟨16, 8, 7⟩

/-- Storage size in bytes. -/
def bytes (f : FloatFormat) : ℕ := f.bits / 8

@[simp] lemma bytes_fp32 : fp32.bytes = 4 := rfl

@[simp] lemma bytes_fp16 : fp16.bytes = 2 := rfl

@[simp] lemma bytes_bf16 : bf16.bytes = 2 := rfl

/-- `fp16` and `bf16` cost the same to store and move, but `bf16` keeps fewer fraction
bits: a cost model cannot tell them apart, an accuracy model must. -/
lemma bf16_same_size_less_precision :
    bf16.bytes = fp16.bytes ∧ bf16.fractionBits < fp16.fractionBits := ⟨rfl, by decide⟩

end FloatFormat

/-! ## Communication: elements moved between slow memory and the chip -/

/-- Standard attention: load `Q`, `K`; write `S`; read `S`, write `P`; load `P`, `V`;
write `O`. -/
def standardTraffic (N d : ℕ) : ℕ :=
  (N * d + N * d) + N * N + (N * N + N * N) + (N * N + N * d) + N * d

theorem standardTraffic_eq (N d : ℕ) : standardTraffic N d = 4 * N * d + 4 * N ^ 2 := by
  unfold standardTraffic
  ring

/-- FlashAttention, Algorithm 1: for each of the `Tc` key blocks (of `Bc` rows) load `K_j`
and `V_j`; then for each of the `Tr` query blocks (of `Br` rows) load `Q_i`, `O_i`, `ℓ_i`,
`m_i` and write back `O_i`, `ℓ_i`, `m_i`. -/
def flash1Traffic (Tr Br Tc Bc d : ℕ) : ℕ :=
  ∑ _j ∈ Finset.range Tc, ((Bc * d + Bc * d) +
    ∑ _i ∈ Finset.range Tr, ((Br * d + Br * d + Br + Br) + (Br * d + Br + Br)))

theorem flash1Traffic_eq (Tr Br Tc Bc d : ℕ) :
    flash1Traffic Tr Br Tc Bc d = 2 * (Tc * Bc) * d + Tc * (Tr * Br) * (3 * d + 4) := by
  unfold flash1Traffic
  simp only [Finset.sum_const, Finset.card_range, smul_eq_mul]
  ring

/-- The loop order of the FlashAttention-2 kernel: for each of the `Tr` query blocks load
`Q_i`, then load `K_j` and `V_j` for each of the `Tc` key blocks, and finally write `O_i`
and one row statistic. -/
def flash2Traffic (Tr Br Tc Bc d : ℕ) : ℕ :=
  ∑ _i ∈ Finset.range Tr, (Br * d + ∑ _j ∈ Finset.range Tc, (Bc * d + Bc * d) + (Br * d + Br))

theorem flash2Traffic_eq (Tr Br Tc Bc d : ℕ) :
    flash2Traffic Tr Br Tc Bc d = 2 * Tr * (Tc * Bc) * d + (Tr * Br) * (2 * d + 1) := by
  unfold flash2Traffic
  simp only [Finset.sum_const, Finset.card_range, smul_eq_mul]
  ring

/-- For a common sequence length `Tr * Br = Tc * Bc` and at most as many query blocks as key
blocks, the FlashAttention-2 loop order moves strictly fewer elements than Algorithm 1: it
does not read and write the partial output in every inner step. -/
theorem flash2Traffic_lt_flash1Traffic {Tr Br Tc Bc : ℕ} (d : ℕ) (hN : Tr * Br = Tc * Bc)
    (hle : Tr ≤ Tc) (hTc : 0 < Tc) (hpos : 0 < Tr * Br) :
    flash2Traffic Tr Br Tc Bc d < flash1Traffic Tr Br Tc Bc d := by
  rw [flash2Traffic_eq, flash1Traffic_eq, ← hN]
  generalize Tr * Br = N at hpos ⊢
  have h1 : Tr * (N * d) ≤ Tc * (N * d) := Nat.mul_le_mul_right _ hle
  have h2 : N ≤ Tc * N := Nat.le_mul_of_pos_left N hTc
  nlinarith [h1, h2, Nat.zero_le (Tc * (N * d))]

/-- **Blocked attention versus standard attention.** For sequence length `N = Tr * Br`, the
blocked pass moves no more elements than standard attention exactly when
`2 * Tr * d + 1 ≤ 2 * d + 4 * N`. -/
theorem flash2Traffic_le_standardTraffic_iff {Tr Br Tc Bc : ℕ} (d : ℕ)
    (hN : Tr * Br = Tc * Bc) (hpos : 0 < Tr * Br) :
    flash2Traffic Tr Br Tc Bc d ≤ standardTraffic (Tr * Br) d ↔
      2 * Tr * d + 1 ≤ 2 * d + 4 * (Tr * Br) := by
  have e1 : flash2Traffic Tr Br Tc Bc d = Tr * Br * (2 * Tr * d + 2 * d + 1) := by
    rw [flash2Traffic_eq, ← hN]
    ring
  have e2 : standardTraffic (Tr * Br) d = Tr * Br * (4 * d + 4 * (Tr * Br)) := by
    rw [standardTraffic_eq]
    ring
  rw [e1, e2, Nat.mul_le_mul_left_iff hpos]
  constructor <;> intro h <;> linarith

/-- If a query block has at least `d / 2` rows, the blocked pass moves no more elements than
standard attention. -/
theorem flash2Traffic_le_standardTraffic {Tr Br Tc Bc d : ℕ} (hN : Tr * Br = Tc * Bc)
    (hpos : 0 < Tr * Br) (hd : d ≤ 2 * Br) (hd0 : 0 < d) :
    flash2Traffic Tr Br Tc Bc d ≤ standardTraffic (Tr * Br) d := by
  rw [flash2Traffic_le_standardTraffic_iff d hN hpos]
  have h : Tr * d ≤ Tr * (2 * Br) := Nat.mul_le_mul_left _ hd
  nlinarith [h]

/-- The whole traffic of the blocked pass is at most `(2 * Tr + 3) * N * d`: the queries,
the output and the row statistic add at most a fraction `3 / (2 * Tr)` to the `2 * Tr * N * d`
key and value elements. -/
theorem flash2Traffic_le_keyValue {Tr Br Tc Bc d : ℕ} (hN : Tr * Br = Tc * Bc) (hd : 0 < d) :
    flash2Traffic Tr Br Tc Bc d ≤ (2 * Tr + 3) * (Tr * Br) * d := by
  rw [flash2Traffic_eq, ← hN]
  generalize Tr * Br = N
  have h : N ≤ N * d := Nat.le_mul_of_pos_right N hd
  nlinarith [h, Nat.zero_le (Tr * N * d)]

/-! ## Computation: matrix-product work -/

/-- Floating-point operations of the two matrix products `Q Kᵀ` and `P V` of one head,
counting a multiply-add as two operations. -/
def matmulFlops (N d : ℕ) : ℕ := 4 * N ^ 2 * d

/-- Matrix-product work of a blocked pass: for each pair of a query block and a key block,
one `Br × Bc` score block and its product with the value block. -/
def blockMatmulFlops (Tr Br Tc Bc d : ℕ) : ℕ :=
  ∑ _i ∈ Finset.range Tr, ∑ _j ∈ Finset.range Tc, (2 * Br * Bc * d + 2 * Br * Bc * d)

/-- Blocking does not change the matrix-product work. -/
theorem blockMatmulFlops_eq {Tr Br Tc Bc : ℕ} (d : ℕ) (hN : Tr * Br = Tc * Bc) :
    blockMatmulFlops Tr Br Tc Bc d = matmulFlops (Tr * Br) d := by
  unfold blockMatmulFlops matmulFlops
  simp only [Finset.sum_const, Finset.card_range, smul_eq_mul]
  have h : Tr * (Tc * (2 * Br * Bc * d + 2 * Br * Bc * d)) = 4 * (Tr * Br) * (Tc * Bc) * d := by
    ring
  rw [h, ← hN]
  ring

/-! ## Time: bandwidth and matrix-product rate -/

/-- The two machine parameters of the model. -/
structure Hardware where
  /-- Bandwidth of slow memory, in bytes per second. -/
  hbmBandwidth : ℝ
  /-- Peak rate of matrix products, in floating-point operations per second. -/
  matmulRate : ℝ
  hbmBandwidth_pos : 0 < hbmBandwidth
  matmulRate_pos : 0 < matmulRate

namespace Hardware

/-- Time to move `elements` matrix elements stored in the format `fmt`. -/
noncomputable def commTime (hw : Hardware) (fmt : FloatFormat) (elements : ℕ) : ℝ :=
  (elements : ℝ) * (fmt.bytes : ℝ) / hw.hbmBandwidth

/-- Time for `flops` matrix-product operations at the peak rate. -/
noncomputable def matmulTime (hw : Hardware) (flops : ℕ) : ℝ := (flops : ℝ) / hw.matmulRate

end Hardware

/-- **Standard attention is communication-bound for small head dimension.** The time to
move the `4 N²` elements of the score and probability matrices, relative to the
matrix-product time, is `bytes · R / (d · B)`. -/
theorem standard_comm_div_matmul (hw : Hardware) (fmt : FloatFormat) {N d : ℕ} (hN : 0 < N)
    (hd : 0 < d) :
    hw.commTime fmt (4 * N ^ 2) / hw.matmulTime (matmulFlops N d) =
      (fmt.bytes : ℝ) * hw.matmulRate / ((d : ℝ) * hw.hbmBandwidth) := by
  have hB := hw.hbmBandwidth_pos.ne'
  have hR := hw.matmulRate_pos.ne'
  have hN' : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN.ne'
  have hd' : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd.ne'
  unfold Hardware.commTime Hardware.matmulTime matmulFlops
  push_cast
  field_simp

/-- **The blocked pass.** The time to load the key and value blocks (`2 · Tr · N · d`
elements for `N = Tr · Br`), relative to the matrix-product time, is
`bytes · R / (2 · Br · B)`: it depends on the block size, not on the sequence length or
the head dimension. -/
theorem flash2_comm_div_matmul (hw : Hardware) (fmt : FloatFormat) {Tr Br d : ℕ}
    (hTr : 0 < Tr) (hBr : 0 < Br) (hd : 0 < d) :
    hw.commTime fmt (2 * Tr * (Tr * Br) * d) / hw.matmulTime (matmulFlops (Tr * Br) d) =
      (fmt.bytes : ℝ) * hw.matmulRate / (2 * (Br : ℝ) * hw.hbmBandwidth) := by
  have hB := hw.hbmBandwidth_pos.ne'
  have hR := hw.matmulRate_pos.ne'
  have hTr' : (Tr : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hTr.ne'
  have hBr' : (Br : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hBr.ne'
  have hd' : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd.ne'
  unfold Hardware.commTime Hardware.matmulTime matmulFlops
  push_cast
  field_simp
  ring

/-- **Criterion for the key and value loads.** Loading the key and value blocks takes no
longer than the matrix products exactly when `bytes · R ≤ 2 · Br · B`. The remaining traffic
of the blocked pass (queries, output, row statistic) is not included; by
`flash2Traffic_le_keyValue` it adds at most a fraction `3 / (2 · Tr)`. -/
theorem flash2_comm_le_matmul_iff (hw : Hardware) (fmt : FloatFormat) {Tr Br d : ℕ}
    (hTr : 0 < Tr) (hBr : 0 < Br) (hd : 0 < d) :
    hw.commTime fmt (2 * Tr * (Tr * Br) * d) ≤ hw.matmulTime (matmulFlops (Tr * Br) d) ↔
      (fmt.bytes : ℝ) * hw.matmulRate ≤ 2 * (Br : ℝ) * hw.hbmBandwidth := by
  have hmat : 0 < hw.matmulTime (matmulFlops (Tr * Br) d) := by
    unfold Hardware.matmulTime matmulFlops
    have : (0 : ℝ) < ((4 * (Tr * Br) ^ 2 * d : ℕ) : ℝ) := by
      exact_mod_cast Nat.mul_pos (Nat.mul_pos (by norm_num) (pow_pos (Nat.mul_pos hTr hBr) 2)) hd
    exact div_pos this hw.matmulRate_pos
  have hden : (0 : ℝ) < 2 * (Br : ℝ) * hw.hbmBandwidth :=
    mul_pos (mul_pos two_pos (Nat.cast_pos.mpr hBr)) hw.hbmBandwidth_pos
  rw [← div_le_one hmat, flash2_comm_div_matmul hw fmt hTr hBr hd, div_le_one hden]

/-! ## The published constants of one machine -/

/-- With the constants quoted for the A100 (peak matrix-product rate `312 · 10¹²` operations
per second, memory bandwidth `1.5 · 10¹²` bytes per second) and 16-bit storage, standard
attention with head dimension `64` spends `6.5` times as long moving the score and
probability matrices as multiplying. -/
theorem standard_ratio_a100_fp16 :
    ((FloatFormat.fp16.bytes : ℝ) * (312 * 10 ^ 12)) / ((64 : ℝ) * (1.5 * 10 ^ 12)) = 13 / 2 := by
  norm_num

/-- With the same constants and query blocks of `128` rows, the blocked pass spends
`1.625` times as long loading key and value blocks as multiplying, if every load goes to
slow memory. -/
theorem flash2_ratio_a100_fp16 :
    ((FloatFormat.fp16.bytes : ℝ) * (312 * 10 ^ 12)) / (2 * (128 : ℝ) * (1.5 * 10 ^ 12)) =
      13 / 8 := by
  norm_num

end NN
end RigorousNN
