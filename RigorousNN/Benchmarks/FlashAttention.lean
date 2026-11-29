/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Data.Rat.Defs

/-!
# Published FlashAttention benchmark numbers

Numbers published in the three FlashAttention papers, recorded as prediction targets for
cost models. Nothing here is a measurement made by this project.

* `SeqTable` values: appendix tables of FlashAttention (arXiv:2205.14135), runtime in
  milliseconds or memory in megabytes by sequence length, on one A100 with 40 GB, with
  dropout and a padding mask. They are copied from the LaTeX source of the paper.
* `SpeedFigure` values: the numbers printed above the bars of the speed figures of
  FlashAttention-2 (arXiv:2307.08691) and FlashAttention-3 (arXiv:2407.08608), in TFLOPs/s.
  `none` means that the figure shows no bar or an out-of-memory mark. Each definition names
  the figure file of the arXiv source it was read from.
* Constants and two small tables quoted in the text of the papers, each with a pointer to
  its passage.
-/

namespace RigorousNN
namespace Benchmarks
namespace FlashAttention

/-- The GPU of a benchmark. -/
inductive Gpu
  | a100
  | h100
  deriving DecidableEq, Repr

/-- Storage format of the inputs of a benchmark. -/
inductive Format
  | fp16
  | fp8
  deriving DecidableEq, Repr

/-- Which pass is timed. -/
inductive Pass
  | forward
  | backward
  | forwardBackward
  deriving DecidableEq, Repr

/-- The attention implementations compared in the figures. -/
inductive Method
  | pytorch
  | standardAttention
  | flashAttention
  | xformers
  | flashAttentionTriton
  | triton
  | cudnn
  | flashAttention2
  | flashAttention3
  deriving DecidableEq, Repr

/-- One speed figure: throughput in TFLOPs/s by method and sequence length. -/
structure SpeedFigure where
  gpu : Gpu
  format : Format
  causal : Bool
  headDim : ℕ
  pass : Pass
  /-- Sequence lengths as labelled on the axis. -/
  seqLabels : List String
  /-- Throughput in TFLOPs/s, one entry per sequence length. -/
  tflops : Method → List (Option ℚ)

/-- The values of a method that are present in the figure. -/
def SpeedFigure.measured (f : SpeedFigure) (m : Method) : List ℚ := (f.tflops m).filterMap id

/-- One table by sequence length. -/
structure SeqTable where
  seqLens : List ℕ
  rows : List (String × List (Option ℚ))

/-- The row of a method, with missing entries dropped. -/
def SeqTable.row (t : SeqTable) (name : String) : List ℚ :=
  ((t.rows.lookup name).getD []).filterMap id

/-! ## Constants and small tables quoted in the text of the papers -/

/-- A100: peak rate of FP16/BF16 matrix products, in TFLOPs/s (arXiv:2307.08691, Section 3.1). -/
def a100MatmulRate : ℚ := 312

/-- A100: peak rate of FP32 operations outside matrix products, in TFLOPs/s (same passage). -/
def a100NonMatmulRate : ℚ := 19.5

/-- A100: lower end of the quoted memory bandwidth, in TB/s (arXiv:2205.14135, Section 2.1). -/
def a100BandwidthLow : ℚ := 1.5

/-- A100: upper end of the quoted memory bandwidth, in TB/s (same passage). -/
def a100BandwidthHigh : ℚ := 2

/-- A100: number of streaming multiprocessors (arXiv:2307.08691, Section 3.2). -/
def a100StreamingMultiprocessors : ℕ := 108

/-- A100: on-chip memory per streaming multiprocessor, in kilobytes (arXiv:2205.14135,
Section 2.1). -/
def a100SramKilobytes : ℕ := 192

/-- H100: peak rate of FP16 matrix products, in TFLOPs/s, at the clock speed used in the
benchmarks (arXiv:2407.08608, appendix on system and libraries). -/
def h100MatmulRate : ℚ := 989

/-- H100: number of streaming multiprocessors (arXiv:2407.08608, FP8 benchmark description). -/
def h100StreamingMultiprocessors : ℕ := 132

/-- One row of the FlashAttention-3 ablation table: time in milliseconds and reported
throughput in TFLOPs/s. -/
structure AblationRow where
  configuration : String
  timeMs : ℚ
  tflops : ℚ

/-- Ablation of pipelining and warp specialization (arXiv:2407.08608): H100, FP16, no
causal mask, batch 4, sequence length 8448, 16 heads, head dimension 128, forward pass. -/
def fa3Ablation : List AblationRow :=
  [⟨"FlashAttention-3", 3.538, 661⟩,
   ⟨"no GEMM-softmax pipelining, warp specialization", 4.021, 582⟩,
   ⟨"GEMM-softmax pipelining, no warp specialization", 4.105, 570⟩]

/-- Sequence length, heads, head dimension and batch size of `fa3Ablation`. -/
def fa3AblationShape : ℕ × ℕ × ℕ × ℕ := (8448, 16, 128, 4)

/-- Root-mean-square error against an FP64 reference (arXiv:2407.08608), FP16 inputs:
baseline, FlashAttention-2, FlashAttention-3. -/
def fa3RmseFp16 : ℚ × ℚ × ℚ := (3.2e-4, 1.9e-4, 1.9e-4)

/-- Root-mean-square error against an FP64 reference (arXiv:2407.08608), FP8 inputs:
baseline, FlashAttention-3, without block quantization, without incoherent processing. -/
def fa3RmseFp8 : ℚ × ℚ × ℚ × ℚ := (2.4e-2, 9.1e-3, 9.3e-3, 2.4e-2)

/-! ## Tables of FlashAttention -/

/-- arXiv:2205.14135, table file `backward_pass.tex`. -/
def backward_pass : SeqTable where
  seqLens := [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
  rows := [
    ("PyTorch Attention",
      [some 0.26, some 0.29, some 0.78, some 2.44, some 8.82,
       some 33.87, none, none, none, none]),
    ("Megatron",
      [some 0.29, some 0.30, some 0.80, some 2.59, some 8.86,
       none, none, none, none, none]),
    ("Reformer",
      [some 2.18, some 4.21, some 8.14, some 16.12, some 32.02,
       some 63.84, some 127.60, none, none, none]),
    ("Local Attention",
      [some 0.51, some 0.64, some 1.28, some 3.60, some 12.52,
       some 25.08, some 50.22, some 100.23, some 200.66, none]),
    ("Linformer",
      [some 0.69, some 0.76, some 0.69, some 0.80, some 2.04,
       some 3.88, some 7.67, some 15.04, some 30.11, some 63.15]),
    ("Smyrf",
      [some 1.24, some 2.49, some 4.77, some 9.42, some 18.65,
       some 37.12, some 74.15, some 148.35, none, none]),
    ("LSformer",
      [some 1.68, some 1.61, some 3.02, some 7.40, some 19.72,
       some 38.27, some 74.89, some 147.99, none, none]),
    ("Block Sparse",
      [some 1.24, some 1.25, some 2.04, some 2.91, some 6.78,
       some 19.67, none, none, none, none]),
    ("Longformer",
      [some 1.27, some 1.23, some 1.24, some 1.85, some 4.99,
       some 10.21, some 24.89, none, none, none]),
    ("BigBird",
      [some 1.43, some 1.50, some 1.44, some 1.69, some 5.25,
       some 10.86, some 26.26, none, none, none]),
    ("FlashAttention",
      [some 0.11, some 0.16, some 0.52, some 1.62, some 5.45,
       some 21.57, some 84.75, some 336.00, some 1338.56, some 5343.19]),
    ("Block-Sparse FlashAttention",
      [some 0.11, some 0.12, some 0.16, some 0.38, some 1.20,
       some 2.34, some 4.69, some 9.10, some 18.74, some 37.04])
  ]

/-- arXiv:2205.14135, table file `combined.tex`. -/
def combined : SeqTable where
  seqLens := [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
  rows := [
    ("PyTorch Attention",
      [some 0.67, some 0.70, some 1.18, some 3.67, some 13.22,
       some 50.44, none, none, none, none]),
    ("Megatron",
      [some 0.74, some 0.65, some 1.23, some 3.80, some 13.21,
       none, none, none, none, none]),
    ("Reformer",
      [some 3.93, some 7.01, some 13.15, some 25.89, some 52.09,
       some 105.00, some 215.13, none, none, none]),
    ("Local Attention",
      [some 1.09, some 1.27, some 1.99, some 5.38, some 18.32,
       some 36.77, some 73.67, some 147.29, some 296.35, none]),
    ("Linformer",
      [some 1.31, some 1.25, some 1.30, some 1.29, some 3.20,
       some 6.10, some 11.93, some 23.39, some 46.72, some 100.52]),
    ("Smyrf",
      [some 2.98, some 4.23, some 7.78, some 15.12, some 29.96,
       some 59.45, some 118.60, some 237.02, none, none]),
    ("LSformer",
      [some 3.03, some 3.05, some 4.26, some 10.70, some 30.77,
       some 60.15, some 118.33, some 234.94, none, none]),
    ("Block Sparse",
      [some 2.39, some 2.40, some 3.31, some 5.02, some 12.25,
       some 35.94, none, none, none, none]),
    ("Longformer",
      [some 2.36, some 2.34, some 2.38, some 2.94, some 9.83,
       some 21.35, some 58.12, none, none, none]),
    ("BigBird",
      [some 2.35, some 2.35, some 2.37, some 3.25, some 10.36,
       some 22.57, some 60.63, none, none, none]),
    ("FlashAttention",
      [some 0.31, some 0.31, some 0.73, some 2.29, some 7.64,
       some 30.09, some 118.50, some 470.51, some 1876.08, some 7492.85]),
    ("Block-Sparse FlashAttention",
      [some 0.74, some 0.77, some 0.82, some 0.88, some 1.71,
       some 3.21, some 6.56, some 12.60, some 24.93, some 50.39])
  ]

/-- arXiv:2205.14135, table file `dropout_backward.tex`. -/
def dropout_backward : SeqTable where
  seqLens := [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
  rows := [
    ("PyTorch Attention",
      [some 0.44, some 0.35, some 0.90, some 2.94, some 10.77,
       some 41.67, none, none, none, none]),
    ("Megatron",
      [some 0.28, some 0.33, some 0.92, some 2.94, some 10.80,
       none, none, none, none, none]),
    ("Reformer",
      [some 2.24, some 4.34, some 8.39, some 16.62, some 33.02,
       some 65.77, some 131.52, none, none, none]),
    ("Local Attention",
      [some 0.51, some 0.58, some 1.41, some 3.71, some 12.96,
       some 25.98, some 51.94, some 103.72, some 207.78, none]),
    ("Linformer",
      [some 0.84, some 0.74, some 0.79, some 0.85, some 2.28,
       some 4.37, some 8.66, some 17.02, some 33.78, none]),
    ("Smyrf",
      [some 1.27, some 2.56, some 4.90, some 9.66, some 19.16,
       some 38.13, some 76.17, some 152.39, none, none]),
    ("LSformer",
      [some 1.67, some 1.77, some 3.03, some 7.52, some 20.10,
       some 39.13, some 76.35, some 150.83, none, none]),
    ("Block Sparse",
      [some 1.27, some 1.36, some 2.15, some 3.04, some 7.27,
       some 21.18, none, none, none, none]),
    ("Longformer",
      [some 1.28, some 1.34, some 1.38, some 1.98, some 5.24,
       some 10.74, some 25.95, none, none, none]),
    ("BigBird",
      [some 1.48, some 1.47, some 1.50, some 1.81, some 5.57,
       some 11.38, some 27.43, none, none, none]),
    ("FlashAttention",
      [some 0.15, some 0.18, some 0.58, some 1.86, some 6.50,
       some 26.21, some 104.27, some 416.10, some 1661.92, some 6643.01]),
    ("Block-Sparse FlashAttention",
      [some 0.17, some 0.17, some 0.17, some 0.40, some 1.10,
       some 2.04, some 4.43, some 9.33, some 18.28, some 37.31])
  ]

/-- arXiv:2205.14135, table file `dropout_combined.tex`. -/
def dropout_combined : SeqTable where
  seqLens := [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
  rows := [
    ("PyTorch Attention",
      [some 0.66, some 0.67, some 1.43, some 4.82, some 17.47,
       some 67.29, none, none, none, none]),
    ("Megatron",
      [some 0.88, some 0.90, some 1.49, some 4.73, some 17.41,
       none, none, none, none, none]),
    ("Reformer",
      [some 4.06, some 7.28, some 13.68, some 26.98, some 54.27,
       some 109.39, some 223.80, none, none, none]),
    ("Local Attention",
      [some 1.09, some 1.40, some 1.99, some 5.61, some 19.23,
       some 38.62, some 77.30, some 154.63, some 311.12, none]),
    ("Linformer",
      [some 1.31, some 1.21, some 1.30, some 1.39, some 3.73,
       some 7.15, some 14.05, some 27.69, some 55.00, none]),
    ("Smyrf",
      [some 3.00, some 4.37, some 8.05, some 15.66, some 31.04,
       some 61.64, some 123.04, some 245.65, none, none]),
    ("LSformer",
      [some 3.07, some 3.17, some 4.31, some 10.89, some 31.54,
       some 61.78, some 121.56, some 240.94, none, none]),
    ("Block Sparse",
      [some 2.54, some 2.52, some 3.71, some 5.44, some 13.29,
       some 39.19, none, none, none, none]),
    ("Longformer",
      [some 2.47, some 2.49, some 2.51, some 3.10, some 10.39,
       some 22.49, some 60.44, none, none, none]),
    ("BigBird",
      [some 2.51, some 2.49, some 2.52, some 3.40, some 10.97,
       some 23.89, some 63.28, none, none, none]),
    ("FlashAttention",
      [some 0.35, some 0.36, some 0.80, some 2.52, some 9.16,
       some 36.70, some 146.13, some 583.45, some 2332.01, some 9323.63]),
    ("Block-Sparse FlashAttention",
      [some 0.91, some 0.83, some 0.94, some 0.92, some 1.83,
       some 3.50, some 7.02, some 13.56, some 26.71, some 53.92])
  ]

/-- arXiv:2205.14135, table file `dropout_forward.tex`. -/
def dropout_forward : SeqTable where
  seqLens := [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
  rows := [
    ("PyTorch Attention",
      [some 0.26, some 0.24, some 0.57, some 1.80, some 6.56,
       some 25.34, none, none, none, none]),
    ("Megatron",
      [some 0.27, some 0.27, some 0.56, some 1.88, some 6.56,
       none, none, none, none, none]),
    ("Reformer",
      [some 1.83, some 2.96, some 5.31, some 10.33, some 21.19,
       some 43.42, some 91.96, some 201.34, none, none]),
    ("Local Attention",
      [some 0.51, some 0.60, some 0.78, some 2.01, some 6.23,
       some 12.52, some 25.07, some 50.50, some 102.18, none]),
    ("Linformer",
      [some 0.47, some 0.37, some 0.49, some 0.52, some 1.37,
       some 2.65, some 5.12, some 10.13, some 20.25, some 44.16]),
    ("Smyrf",
      [some 2.12, some 2.01, some 3.15, some 5.97, some 11.83,
       some 23.36, some 46.48, some 92.72, none, none]),
    ("LSformer",
      [some 1.28, some 1.33, some 1.51, some 3.39, some 11.40,
       some 22.54, some 44.96, some 89.85, some 179.73, none]),
    ("Block Sparse",
      [some 1.03, some 1.00, some 1.72, some 2.39, some 5.96,
       some 17.88, none, none, none, none]),
    ("Longformer",
      [some 1.02, some 1.03, some 1.03, some 1.73, some 5.10,
       some 11.63, some 34.22, none, none, none]),
    ("BigBird",
      [some 0.99, some 1.03, some 1.01, some 1.58, some 5.36,
       some 12.27, some 35.56, none, none, none]),
    ("FlashAttention",
      [some 0.10, some 0.10, some 0.22, some 0.83, some 2.81,
       some 10.38, some 41.63, some 167.01, some 668.74, some 2678.11]),
    ("Block-Sparse FlashAttention",
      [some 0.54, some 0.51, some 0.68, some 0.61, some 0.67,
       some 1.10, some 1.89, some 3.71, some 7.18, some 14.41])
  ]

/-- arXiv:2205.14135, table file `dropout_masking_backward.tex`. -/
def dropout_masking_backward : SeqTable where
  seqLens := [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
  rows := [
    ("PyTorch Attention",
      [some 0.37, some 0.49, some 1.66, some 5.81, some 22.32,
       some 87.67, none, none, none, none]),
    ("Megatron",
      [some 0.35, some 0.32, some 0.77, some 2.42, some 8.43,
       none, none, none, none, none]),
    ("Reformer",
      [some 2.37, some 4.59, some 8.91, some 17.68, some 35.13,
       some 70.05, some 140.01, none, none, none]),
    ("Local Attention",
      [some 0.55, some 0.62, some 1.49, some 4.03, some 13.78,
       some 27.61, some 55.20, some 110.27, some 221.40, none]),
    ("Linformer",
      [some 0.89, some 0.80, some 0.81, some 0.93, some 2.48,
       some 4.75, some 9.29, some 18.27, some 36.53, none]),
    ("Smyrf",
      [some 1.41, some 2.83, some 5.43, some 10.72, some 21.25,
       some 42.31, some 84.48, some 168.95, none, none]),
    ("LSformer",
      [some 1.75, some 1.76, some 3.01, some 7.50, some 20.07,
       some 39.08, some 76.39, some 150.82, none, none]),
    ("Block Sparse",
      [some 1.29, some 1.28, some 2.18, some 3.04, some 7.27,
       some 21.16, none, none, none, none]),
    ("Longformer",
      [some 1.27, some 1.31, some 1.29, some 2.04, some 5.24,
       some 10.74, some 25.95, none, none, none]),
    ("BigBird",
      [some 1.33, some 1.28, some 1.32, some 1.81, some 5.55,
       some 11.44, some 27.45, none, none, none]),
    ("FlashAttention",
      [some 0.30, some 0.26, some 0.68, some 2.02, some 6.84,
       some 26.89, some 105.70, some 418.96, some 1666.89, some 6660.44]),
    ("Block-Sparse FlashAttention",
      [some 0.30, some 0.27, some 0.29, some 0.59, some 1.50,
       some 2.94, some 5.82, some 11.85, some 23.98, some 47.61])
  ]

/-- arXiv:2205.14135, table file `dropout_masking_combined.tex`. -/
def dropout_masking_combined : SeqTable where
  seqLens := [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
  rows := [
    ("PyTorch Attention",
      [some 0.84, some 0.86, some 2.35, some 8.29, some 31.75,
       some 124.19, none, none, none, none]),
    ("Megatron",
      [some 0.87, some 0.89, some 1.33, some 4.21, some 16.50,
       none, none, none, none, none]),
    ("Reformer",
      [some 4.30, some 7.76, some 14.60, some 28.74, some 57.79,
       some 116.34, some 237.57, none, none, none]),
    ("Local Attention",
      [some 1.40, some 1.60, some 2.06, some 6.06, some 20.94,
       some 42.01, some 84.08, some 168.48, some 339.45, none]),
    ("Linformer",
      [some 1.57, some 1.49, some 1.55, some 1.60, some 4.19,
       some 8.04, some 15.71, some 30.92, some 61.47, none]),
    ("Smyrf",
      [some 3.41, some 5.08, some 9.35, some 18.18, some 36.03,
       some 71.68, some 143.04, some 285.87, none, none]),
    ("LSformer",
      [some 3.08, some 3.10, some 4.26, some 10.90, some 31.59,
       some 61.72, some 121.51, some 241.18, none, none]),
    ("Block Sparse",
      [some 2.54, some 2.52, some 3.71, some 5.44, some 13.29,
       some 39.19, none, none, none, none]),
    ("Longformer",
      [some 2.47, some 2.49, some 2.51, some 3.10, some 10.39,
       some 22.49, some 60.44, none, none, none]),
    ("BigBird",
      [some 2.51, some 2.49, some 2.52, some 3.40, some 10.97,
       some 23.89, some 63.28, none, none, none]),
    ("FlashAttention",
      [some 0.43, some 0.41, some 0.95, some 2.55, some 9.56,
       some 37.49, some 147.75, some 586.61, some 2339.11, some 9341.30]),
    ("Block-Sparse FlashAttention",
      [some 0.44, some 0.44, some 0.45, some 0.89, some 1.95,
       some 4.12, some 7.64, some 16.60, some 32.73, some 64.11])
  ]

/-- arXiv:2205.14135, table file `dropout_masking_forward.tex`. -/
def dropout_masking_forward : SeqTable where
  seqLens := [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
  rows := [
    ("PyTorch Attention",
      [some 0.36, some 0.34, some 0.78, some 2.54, some 9.33,
       some 36.33, none, none, none, none]),
    ("Megatron",
      [some 0.40, some 0.40, some 1.10, some 3.65, some 16.19,
       none, none, none, none, none]),
    ("Reformer",
      [some 2.03, some 3.15, some 5.67, some 11.02, some 22.59,
       some 46.14, some 97.38, some 212.13, none, none]),
    ("Local Attention",
      [some 0.83, some 0.86, some 1.01, some 2.20, some 7.13,
       some 14.32, some 28.60, some 57.79, some 117.67, none]),
    ("Linformer",
      [some 0.67, some 0.52, some 0.69, some 0.71, some 1.65,
       some 3.18, some 6.15, some 12.16, some 24.17, some 52.39]),
    ("Smyrf",
      [some 2.27, some 2.34, some 3.91, some 7.44, some 14.71,
       some 29.22, some 58.27, some 116.41, none, none]),
    ("LSformer",
      [some 1.18, some 1.27, some 1.34, some 3.38, some 11.40,
       some 22.55, some 44.95, some 89.76, some 179.66, none]),
    ("Block Sparse",
      [some 1.12, some 1.11, some 2.13, some 2.77, some 6.95,
       some 20.91, none, none, none, none]),
    ("Longformer",
      [some 1.22, some 1.14, some 1.08, some 1.95, some 5.72,
       some 12.98, none, none, none, none]),
    ("BigBird",
      [some 1.13, some 1.12, some 1.12, some 1.77, some 6.03,
       some 13.68, none, none, none, none]),
    ("FlashAttention",
      [some 0.04, some 0.06, some 0.21, some 0.82, some 2.85,
       some 10.41, some 41.74, some 167.19, some 670.76, some 2682.35]),
    ("Block-Sparse FlashAttention",
      [some 0.06, some 0.06, some 0.06, some 0.12, some 0.44,
       some 0.86, some 1.70, some 3.29, some 6.55, some 13.34])
  ]

/-- arXiv:2205.14135, table file `forward_pass.tex`. -/
def forward_pass : SeqTable where
  seqLens := [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
  rows := [
    ("PyTorch Attention",
      [some 0.21, some 0.22, some 0.43, some 1.27, some 4.32,
       some 16.47, some 67.77, none, none, none]),
    ("Megatron",
      [some 0.24, some 0.26, some 0.42, some 1.33, some 4.28,
       none, none, none, none, none]),
    ("Reformer",
      [some 1.77, some 2.82, some 5.01, some 9.74, some 20.03,
       some 41.11, some 87.39, some 192.40, none, none]),
    ("Local Attention",
      [some 0.48, some 0.57, some 0.80, some 1.90, some 5.76,
       some 11.56, some 23.13, some 46.65, some 94.74, none]),
    ("Linformer",
      [some 0.46, some 0.36, some 0.45, some 0.50, some 1.09,
       some 2.09, some 4.01, some 7.90, some 15.70, some 35.40]),
    ("Smyrf",
      [some 1.94, some 1.96, some 3.01, some 5.69, some 11.26,
       some 22.23, some 44.21, some 88.22, none, none]),
    ("LSformer",
      [some 1.21, some 1.34, some 1.34, some 3.31, some 11.01,
       some 21.71, some 43.27, some 86.32, some 172.85, none]),
    ("Block Sparse",
      [some 0.96, some 1.04, some 1.66, some 2.16, some 5.41,
       some 16.15, none, none, none, none]),
    ("Longformer",
      [some 0.99, some 0.98, some 0.99, some 1.56, some 4.79,
       some 11.07, some 32.98, none, none, none]),
    ("BigBird",
      [some 0.96, some 1.02, some 1.02, some 1.48, some 5.05,
       some 11.59, some 34.16, none, none, none]),
    ("FlashAttention",
      [some 0.08, some 0.09, some 0.18, some 0.68, some 2.40,
       some 8.42, some 33.54, some 134.03, some 535.95, some 2147.05]),
    ("Block-Sparse FlashAttention",
      [some 0.56, some 0.52, some 0.63, some 0.65, some 0.61,
       some 0.96, some 1.69, some 3.02, some 5.69, some 11.77])
  ]

/-- arXiv:2205.14135, table file `masking_backward.tex`. -/
def masking_backward : SeqTable where
  seqLens := [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
  rows := [
    ("PyTorch Attention",
      [some 0.44, some 0.46, some 1.53, some 5.33, some 20.34,
       some 79.87, none, none, none, none]),
    ("Megatron",
      [some 0.29, some 0.31, some 0.65, some 1.95, some 6.49,
       none, none, none, none, none]),
    ("Reformer",
      [some 2.31, some 4.47, some 8.68, some 17.20, some 34.14,
       some 68.09, some 136.02, none, none, none]),
    ("Local Attention",
      [some 0.51, some 0.62, some 1.30, some 3.81, some 13.33,
       some 26.72, some 53.41, some 106.82, some 214.15, none]),
    ("Linformer",
      [some 0.76, some 0.81, some 0.94, some 0.87, some 2.24,
       some 4.25, some 8.35, some 16.38, some 32.67, some 72.11]),
    ("Smyrf",
      [some 1.34, some 2.77, some 5.30, some 10.46, some 20.73,
       some 41.27, some 82.41, some 164.86, none, none]),
    ("LSformer",
      [some 1.66, some 1.61, some 3.09, some 7.42, some 19.68,
       some 38.35, some 74.92, some 147.86, none, none]),
    ("Block Sparse",
      [some 1.24, some 1.25, some 2.04, some 2.91, some 6.78,
       some 19.67, none, none, none, none]),
    ("Longformer",
      [some 1.27, some 1.23, some 1.24, some 1.85, some 4.99,
       some 10.21, some 24.89, none, none, none]),
    ("BigBird",
      [some 1.43, some 1.50, some 1.44, some 1.69, some 5.25,
       some 10.86, some 26.26, none, none, none]),
    ("FlashAttention",
      [some 0.21, some 0.22, some 0.62, some 1.84, some 5.77,
       some 22.25, some 86.21, some 338.91, some 1343.91, some 5361.09]),
    ("Block-Sparse FlashAttention",
      [some 0.22, some 0.22, some 0.26, some 0.57, some 1.55,
       some 3.13, some 5.98, some 12.21, some 23.49, some 47.85])
  ]

/-- arXiv:2205.14135, table file `masking_combined.tex`. -/
def masking_combined : SeqTable where
  seqLens := [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
  rows := [
    ("PyTorch Attention",
      [some 0.80, some 0.81, some 2.08, some 7.23, some 27.51,
       some 107.58, none, none, none, none]),
    ("Megatron",
      [some 0.81, some 0.83, some 1.09, some 3.36, some 12.39,
       none, none, none, none, none]),
    ("Reformer",
      [some 4.16, some 7.46, some 14.06, some 27.68, some 55.66,
       some 112.15, some 229.37, none, none, none]),
    ("Local Attention",
      [some 1.39, some 1.68, some 2.08, some 5.83, some 20.04,
       some 40.16, some 80.44, some 161.35, some 325.11, none]),
    ("Linformer",
      [some 1.51, some 1.42, some 1.56, some 1.67, some 3.67,
       some 6.99, some 13.63, some 26.77, some 53.36, some 117.56]),
    ("Smyrf",
      [some 3.38, some 4.93, some 9.07, some 17.66, some 34.94,
       some 69.55, some 138.72, some 277.41, none, none]),
    ("LSformer",
      [some 3.08, some 3.10, some 4.26, some 10.90, some 31.59,
       some 61.72, some 121.51, some 241.18, none, none]),
    ("Block Sparse",
      [some 2.39, some 2.40, some 3.31, some 5.02, some 12.25,
       some 35.94, none, none, none, none]),
    ("Longformer",
      [some 2.36, some 2.34, some 2.38, some 2.94, some 9.83,
       some 21.35, some 58.12, none, none, none]),
    ("BigBird",
      [some 2.35, some 2.35, some 2.37, some 3.25, some 10.36,
       some 22.57, some 60.63, none, none, none]),
    ("FlashAttention",
      [some 0.32, some 0.30, some 0.83, some 2.37, some 7.95,
       some 30.77, some 119.98, some 473.65, some 1883.43, some 7513.01]),
    ("Block-Sparse FlashAttention",
      [some 0.34, some 0.34, some 0.36, some 0.69, some 1.85,
       some 3.89, some 7.16, some 14.85, some 30.46, some 60.03])
  ]

/-- arXiv:2205.14135, table file `masking_forward.tex`. -/
def masking_forward : SeqTable where
  seqLens := [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
  rows := [
    ("PyTorch Attention",
      [some 0.30, some 0.30, some 0.63, some 1.93, some 7.08,
       some 27.45, some 112.90, none, none, none]),
    ("Megatron",
      [some 0.45, some 0.41, some 0.43, some 1.52, some 5.80,
       none, none, none, none, none]),
    ("Reformer",
      [some 1.87, some 3.00, some 5.37, some 10.43, some 21.40,
       some 43.83, some 92.80, some 203.24, none, none]),
    ("Local Attention",
      [some 0.70, some 0.81, some 1.02, some 2.09, some 6.64,
       some 13.34, some 26.77, some 54.02, some 110.11, none]),
    ("Linformer",
      [some 0.63, some 0.50, some 0.67, some 0.65, some 1.36,
       some 2.60, some 5.04, some 9.92, some 19.69, some 43.47]),
    ("Smyrf",
      [some 2.38, some 2.32, some 3.76, some 7.16, some 14.14,
       some 28.09, some 55.98, some 111.73, none, none]),
    ("LSformer",
      [some 1.22, some 1.29, some 1.44, some 3.28, some 10.99,
       some 21.72, some 43.29, some 86.32, some 172.76, none]),
    ("Block Sparse",
      [some 0.96, some 1.04, some 1.66, some 2.16, some 5.41,
       some 16.15, none, none, none, none]),
    ("Longformer",
      [some 0.99, some 0.98, some 0.99, some 1.56, some 4.79,
       some 11.07, some 32.98, none, none, none]),
    ("BigBird",
      [some 0.96, some 1.02, some 1.02, some 1.48, some 5.05,
       some 11.59, some 34.16, none, none, none]),
    ("FlashAttention",
      [some 0.03, some 0.04, some 0.17, some 0.68, some 2.28,
       some 8.40, some 33.55, some 134.14, some 537.50, some 2150.88]),
    ("Block-Sparse FlashAttention",
      [some 0.05, some 0.04, some 0.05, some 0.11, some 0.35,
       some 0.68, some 1.33, some 2.54, some 5.34, some 10.73])
  ]

/-- arXiv:2205.14135, table file `memory_use.tex`. -/
def memory_use : SeqTable where
  seqLens := [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
  rows := [
    ("PyTorch Attention",
      [some 36, some 104, some 336, some 1184, some 4416,
       some 17024, none, none, none, none]),
    ("Megatron",
      [some 36, some 104, some 336, some 1184, some 4416,
       none, none, none, none, none]),
    ("Reformer",
      [some 377, some 754, some 1508, some 3016, some 6033,
       some 12067, some 24134, none, none, none]),
    ("Local Attention",
      [some 53, some 110, some 232, some 592, some 1696,
       some 3392, some 6784, some 13568, some 27136, none]),
    ("Linformer",
      [some 25, some 52, some 114, some 287, some 832,
       some 1652, some 3292, some 6572, some 13132, some 26252]),
    ("Smyrf",
      [some 217, some 434, some 868, some 1737, some 3474,
       some 6947, some 13894, some 27788, none, none]),
    ("LSformer",
      [some 72, some 152, some 333, some 796, some 2540,
       some 5068, some 10125, some 20240, none, none]),
    ("Block Sparse",
      [some 33, some 82, some 228, some 408, some 910,
       some 2401, none, none, none, none]),
    ("Longformer",
      [some 30, some 61, some 124, some 277, some 681,
       some 1370, some 2748, none, none, none]),
    ("BigBird",
      [some 33, some 66, some 131, some 294, some 708,
       some 1431, some 2872, none, none, none]),
    ("FlashAttention",
      [some 22, some 44, some 104, some 209, some 418,
       some 836, some 1672, some 3344, some 6688, some 13376]),
    ("Block-Sparse FlashAttention",
      [some 22, some 44, some 104, some 209, some 418,
       some 836, some 1672, some 3344, some 6690, some 13384])
  ]

/-! ## Speed figures of FlashAttention-2 and FlashAttention-3 -/

/-- arXiv:2307.08691, figure file `flash2_causal_False_hdim_128_bwd_speed.pdf`. -/
def flash2_causal_False_hdim_128_bwd : SpeedFigure where
  gpu := .a100
  format := .fp16
  causal := false
  headDim := 128
  pass := .backward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 59, some 73, some 86, some 88, some 97, none]
    | .flashAttention => [some 78, some 75, some 79, some 84, some 86, some 88]
    | .xformers => [some 76, some 84, some 88, some 89, some 90, some 91]
    | .flashAttentionTriton => [some 68, some 74, some 77, some 80, some 82, some 81]
    | .flashAttention2 => [some 136, some 159, some 175, some 187, some 193, some 196]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_causal_False_hdim_128_fwd_bwd_speed.pdf`. -/
def flash2_causal_False_hdim_128_fwd_bwd : SpeedFigure where
  gpu := .a100
  format := .fp16
  causal := false
  headDim := 128
  pass := .forwardBackward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 53, some 67, some 76, some 79, some 86, none]
    | .flashAttention => [some 76, some 72, some 76, some 80, some 82, some 83]
    | .xformers => [some 83, some 91, some 95, some 96, some 97, some 98]
    | .flashAttentionTriton => [some 78, some 85, some 90, some 93, some 95, some 95]
    | .flashAttention2 => [some 151, some 173, some 187, some 196, some 201, some 203]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_causal_False_hdim_128_fwd_speed.pdf`. -/
def flash2_causal_False_hdim_128_fwd : SpeedFigure where
  gpu := .a100
  format := .fp16
  causal := false
  headDim := 128
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 42, some 56, some 60, some 63, some 67, none]
    | .flashAttention => [some 69, some 66, some 71, some 71, some 72, some 73]
    | .xformers => [some 107, some 115, some 120, some 122, some 122, some 122]
    | .flashAttentionTriton => [some 127, some 140, some 152, some 157, some 160, some 163]
    | .flashAttention2 => [some 209, some 224, some 227, some 222, some 224, some 223]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_causal_False_hdim_64_bwd_speed.pdf`. -/
def flash2_causal_False_hdim_64_bwd : SpeedFigure where
  gpu := .a100
  format := .fp16
  causal := false
  headDim := 64
  pass := .backward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 39, some 43, some 48, some 49, some 51, none]
    | .flashAttention => [some 91, some 90, some 106, some 109, some 112, some 113]
    | .xformers => [some 62, some 67, some 70, some 70, some 69, some 68]
    | .flashAttentionTriton => [some 81, some 92, some 87, some 86, some 87, some 88]
    | .flashAttention2 => [some 120, some 141, some 152, some 163, some 169, some 170]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_causal_False_hdim_64_fwd_bwd_speed.pdf`. -/
def flash2_causal_False_hdim_64_fwd_bwd : SpeedFigure where
  gpu := .a100
  format := .fp16
  causal := false
  headDim := 64
  pass := .forwardBackward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 36, some 40, some 43, some 45, some 46, none]
    | .flashAttention => [some 91, some 92, some 104, some 108, some 110, some 110]
    | .xformers => [some 68, some 73, some 76, some 77, some 75, some 75]
    | .flashAttentionTriton => [some 90, some 102, some 98, some 98, some 100, some 100]
    | .flashAttention2 => [some 132, some 153, some 162, some 171, some 175, some 176]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_causal_False_hdim_64_fwd_speed.pdf`. -/
def flash2_causal_False_hdim_64_fwd : SpeedFigure where
  gpu := .a100
  format := .fp16
  causal := false
  headDim := 64
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 29, some 34, some 35, some 37, some 37, none]
    | .flashAttention => [some 91, some 96, some 99, some 104, some 104, some 104]
    | .xformers => [some 89, some 94, some 97, some 99, some 98, some 98]
    | .flashAttentionTriton => [some 128, some 141, some 149, some 152, some 152, some 155]
    | .flashAttention2 => [some 178, some 191, some 193, some 192, some 192, some 192]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_causal_True_hdim_128_bwd_speed.pdf`. -/
def flash2_causal_True_hdim_128_bwd : SpeedFigure where
  gpu := .a100
  format := .fp16
  causal := true
  headDim := 128
  pass := .backward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 30, some 37, some 43, some 45, some 49, none]
    | .flashAttention => [some 59, some 63, some 71, some 80, some 86, some 89]
    | .xformers => [some 53, some 65, some 75, some 80, some 84, some 84]
    | .flashAttentionTriton => [some 43, some 52, some 58, some 63, some 66, some 67]
    | .flashAttention2 => [some 90, some 122, some 145, some 165, some 176, some 186]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_causal_True_hdim_128_fwd_bwd_speed.pdf`. -/
def flash2_causal_True_hdim_128_fwd_bwd : SpeedFigure where
  gpu := .a100
  format := .fp16
  causal := true
  headDim := 128
  pass := .forwardBackward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 23, some 28, some 32, some 32, some 34, none]
    | .flashAttention => [some 55, some 62, some 69, some 76, some 80, some 83]
    | .xformers => [some 58, some 72, some 82, some 87, some 91, some 92]
    | .flashAttentionTriton => [some 50, some 61, some 68, some 74, some 78, some 80]
    | .flashAttention2 => [some 99, some 133, some 155, some 173, some 182, some 189]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_causal_True_hdim_128_fwd_speed.pdf`. -/
def flash2_causal_True_hdim_128_fwd : SpeedFigure where
  gpu := .a100
  format := .fp16
  causal := true
  headDim := 128
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 15, some 18, some 19, some 19, some 19, none]
    | .flashAttention => [some 49, some 59, some 65, some 68, some 70, some 71]
    | .xformers => [some 79, some 95, some 107, some 112, some 115, some 117]
    | .flashAttentionTriton => [some 89, some 108, some 126, some 133, some 141, some 148]
    | .flashAttention2 => [some 132, some 168, some 187, some 198, some 200, some 197]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_causal_True_hdim_64_bwd_speed.pdf`. -/
def flash2_causal_True_hdim_64_bwd : SpeedFigure where
  gpu := .a100
  format := .fp16
  causal := true
  headDim := 64
  pass := .backward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 19, some 21, some 24, some 25, some 26, none]
    | .flashAttention => [some 58, some 70, some 76, some 85, some 93, some 98]
    | .xformers => [some 46, some 54, some 60, some 62, some 62, some 60]
    | .flashAttentionTriton => [some 53, some 68, some 71, some 65, some 67, some 68]
    | .flashAttention2 => [some 81, some 111, some 131, some 149, some 160, some 166]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_causal_True_hdim_64_fwd_bwd_speed.pdf`. -/
def flash2_causal_True_hdim_64_fwd_bwd : SpeedFigure where
  gpu := .a100
  format := .fp16
  causal := true
  headDim := 64
  pass := .forwardBackward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 15, some 16, some 17, some 18, some 18, none]
    | .flashAttention => [some 58, some 70, some 77, some 87, some 92, some 97]
    | .xformers => [some 51, some 60, some 66, some 68, some 69, some 67]
    | .flashAttentionTriton => [some 59, some 75, some 79, some 76, some 79, some 80]
    | .flashAttention2 => [some 88, some 119, some 140, some 156, some 165, some 171]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_causal_True_hdim_64_fwd_speed.pdf`. -/
def flash2_causal_True_hdim_64_fwd : SpeedFigure where
  gpu := .a100
  format := .fp16
  causal := true
  headDim := 64
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 10, some 10, some 10, some 10, some 10, none]
    | .flashAttention => [some 56, some 70, some 81, some 89, some 91, some 94]
    | .xformers => [some 71, some 82, some 89, some 92, some 94, some 95]
    | .flashAttentionTriton => [some 78, some 99, some 112, some 131, some 137, some 143]
    | .flashAttention2 => [some 115, some 146, some 167, some 177, some 181, some 183]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_h100_causal_False_hdim_128_bwd_speed.pdf`. -/
def flash2_h100_causal_False_hdim_128_bwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := false
  headDim := 128
  pass := .backward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 104, some 131, some 159, some 174, some 181, none]
    | .flashAttention => [some 132, some 131, some 132, some 138, some 147, some 150]
    | .flashAttention2 => [some 227, some 275, some 305, some 314, some 324, some 330]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_h100_causal_False_hdim_128_fwd_bwd_speed.pdf`. -/
def flash2_h100_causal_False_hdim_128_fwd_bwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := false
  headDim := 128
  pass := .forwardBackward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 93, some 120, some 145, some 160, some 167, none]
    | .flashAttention => [some 127, some 127, some 128, some 131, some 137, some 139]
    | .flashAttention2 => [some 248, some 294, some 320, some 326, some 335, some 338]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_h100_causal_False_hdim_128_fwd_speed.pdf`. -/
def flash2_h100_causal_False_hdim_128_fwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := false
  headDim := 128
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 74, some 100, some 119, some 133, some 139, none]
    | .flashAttention => [some 117, some 119, some 118, some 118, some 117, some 118]
    | .flashAttention2 => [some 322, some 353, some 366, some 361, some 366, some 358]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_h100_causal_False_hdim_64_bwd_speed.pdf`. -/
def flash2_h100_causal_False_hdim_64_bwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := false
  headDim := 64
  pass := .backward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 68, some 76, some 88, some 92, some 95, none]
    | .flashAttention => [some 156, some 161, some 163, some 164, some 173, some 176]
    | .flashAttention2 => [some 197, some 238, some 261, some 277, some 285, some 289]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_h100_causal_False_hdim_64_fwd_bwd_speed.pdf`. -/
def flash2_h100_causal_False_hdim_64_fwd_bwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := false
  headDim := 64
  pass := .forwardBackward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 62, some 72, some 81, some 86, some 87, none]
    | .flashAttention => [some 157, some 159, some 161, some 161, some 166, some 168]
    | .flashAttention2 => [some 215, some 254, some 274, some 288, some 294, some 296]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_h100_causal_False_hdim_64_fwd_speed.pdf`. -/
def flash2_h100_causal_False_hdim_64_fwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := false
  headDim := 64
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 52, some 63, some 67, some 72, some 73, none]
    | .flashAttention => [some 159, some 156, some 154, some 153, some 153, some 152]
    | .flashAttention2 => [some 278, some 303, some 315, some 319, some 318, some 316]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_h100_causal_True_hdim_128_bwd_speed.pdf`. -/
def flash2_h100_causal_True_hdim_128_bwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := true
  headDim := 128
  pass := .backward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 52, some 65, some 80, some 87, some 91, none]
    | .flashAttention => [some 102, some 112, some 108, some 134, some 147, some 150]
    | .flashAttention2 => [some 150, some 207, some 253, some 283, some 302, some 325]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_h100_causal_True_hdim_128_fwd_bwd_speed.pdf`. -/
def flash2_h100_causal_True_hdim_128_fwd_bwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := true
  headDim := 128
  pass := .forwardBackward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 40, some 50, some 57, some 61, some 63, none]
    | .flashAttention => [some 98, some 109, some 108, some 126, some 135, some 137]
    | .flashAttention2 => [some 163, some 221, some 265, some 294, some 308, some 328]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_h100_causal_True_hdim_128_fwd_speed.pdf`. -/
def flash2_h100_causal_True_hdim_128_fwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := true
  headDim := 128
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 26, some 31, some 34, some 35, some 35, none]
    | .flashAttention => [some 91, some 102, some 107, some 110, some 112, some 112]
    | .flashAttention2 => [some 211, some 267, some 300, some 324, some 326, some 335]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_h100_causal_True_hdim_64_bwd_speed.pdf`. -/
def flash2_h100_causal_True_hdim_64_bwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := true
  headDim := 64
  pass := .backward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 34, some 38, some 44, some 46, some 47, none]
    | .flashAttention => [some 105, some 126, some 142, some 142, some 157, some 167]
    | .flashAttention2 => [some 130, some 179, some 220, some 246, some 263, some 277]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_h100_causal_True_hdim_64_fwd_bwd_speed.pdf`. -/
def flash2_h100_causal_True_hdim_64_fwd_bwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := true
  headDim := 64
  pass := .forwardBackward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 26, some 29, some 31, some 32, some 32, none]
    | .flashAttention => [some 104, some 123, some 136, some 138, some 149, some 156]
    | .flashAttention2 => [some 141, some 192, some 232, some 257, some 273, some 284]
    | _ => []

/-- arXiv:2307.08691, figure file `flash2_h100_causal_True_hdim_64_fwd_speed.pdf`. -/
def flash2_h100_causal_True_hdim_64_fwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := true
  headDim := 64
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .pytorch => [some 16, some 18, some 18, some 18, some 18, none]
    | .flashAttention => [some 101, some 115, some 124, some 129, some 132, some 133]
    | .flashAttention2 => [some 179, some 232, some 268, some 291, some 302, some 303]
    | _ => []

/-- arXiv:2407.08608, figure file `flash3_h100_causal_False_hdim_128_bwd_speed.pdf`. -/
def flash3_h100_causal_False_hdim_128_bwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := false
  headDim := 128
  pass := .backward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .standardAttention => [some 104, some 131, some 159, some 174, some 181, none]
    | .flashAttention2 => [some 214, some 260, some 291, some 310, some 318, some 322]
    | .cudnn => [some 305, some 408, some 465, some 499, some 518, some 516]
    | .flashAttention3 => [some 316, some 424, some 501, some 542, some 559, some 561]
    | _ => []

/-- arXiv:2407.08608, figure file `flash3_h100_causal_False_hdim_128_fwd_speed.pdf`. -/
def flash3_h100_causal_False_hdim_128_fwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := false
  headDim := 128
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .standardAttention => [some 74, some 100, some 119, some 133, some 139, none]
    | .flashAttention2 => [some 309, some 350, some 362, some 368, some 370, some 370]
    | .triton => [some 323, some 372, some 389, some 389, some 392, some 395]
    | .cudnn => [some 497, some 574, some 617, some 609, some 600, some 595]
    | .flashAttention3 => [some 467, some 565, some 625, some 638, some 646, some 648]
    | _ => []

/-- arXiv:2407.08608, figure file `flash3_h100_causal_False_hdim_256_fwd_speed.pdf`. -/
def flash3_h100_causal_False_hdim_256_fwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := false
  headDim := 256
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .flashAttention2 => [some 275, some 313, some 321, some 323, some 324, some 326]
    | .cudnn => [some 470, some 546, some 580, some 581, some 580, some 581]
    | .flashAttention3 => [some 482, some 627, some 707, some 736, some 746, some 756]
    | _ => []

/-- arXiv:2407.08608, figure file `flash3_h100_causal_False_hdim_64_bwd_speed.pdf`. -/
def flash3_h100_causal_False_hdim_64_bwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := false
  headDim := 64
  pass := .backward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .standardAttention => [some 68, some 76, some 88, some 92, some 95, none]
    | .flashAttention2 => [some 198, some 238, some 264, some 279, some 287, some 291]
    | .cudnn => [some 266, some 348, some 395, some 417, some 432, some 433]
    | .flashAttention3 => [some 272, some 363, some 422, some 453, some 472, some 474]
    | _ => []

/-- arXiv:2407.08608, figure file `flash3_h100_causal_False_hdim_64_fwd_speed.pdf`. -/
def flash3_h100_causal_False_hdim_64_fwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := false
  headDim := 64
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .standardAttention => [some 52, some 63, some 67, some 72, some 73, none]
    | .flashAttention2 => [some 282, some 306, some 318, some 321, some 322, some 324]
    | .triton => [some 340, some 382, some 396, some 400, some 401, some 403]
    | .cudnn => [some 335, some 373, some 395, some 408, some 412, some 413]
    | .flashAttention3 => [some 333, some 392, some 460, some 476, some 496, some 497]
    | _ => []

/-- arXiv:2407.08608, figure file `flash3_h100_causal_True_hdim_128_fwd_speed.pdf`. -/
def flash3_h100_causal_True_hdim_128_fwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := true
  headDim := 128
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .standardAttention => [some 26, some 31, some 34, some 35, some 35, none]
    | .flashAttention2 => [some 191, some 260, some 298, some 319, some 333, some 335]
    | .triton => [some 146, some 273, some 323, some 353, some 369, some 378]
    | .cudnn => [some 315, some 410, some 484, some 518, some 529, some 539]
    | .flashAttention3 => [some 292, some 423, some 521, some 579, some 602, some 616]
    | _ => []

/-- arXiv:2407.08608, figure file `flash3_h100_causal_True_hdim_256_fwd_speed.pdf`. -/
def flash3_h100_causal_True_hdim_256_fwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := true
  headDim := 256
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .flashAttention2 => [some 208, some 251, some 278, some 293, some 297, some 298]
    | .cudnn => [some 308, some 391, some 450, some 483, some 497, some 509]
    | .flashAttention3 => [some 286, some 427, some 537, some 612, some 628, some 642]
    | _ => []

/-- arXiv:2407.08608, figure file `flash3_h100_causal_True_hdim_64_fwd_speed.pdf`. -/
def flash3_h100_causal_True_hdim_64_fwd : SpeedFigure where
  gpu := .h100
  format := .fp16
  causal := true
  headDim := 64
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .standardAttention => [some 16, some 18, some 18, some 18, some 18, none]
    | .flashAttention2 => [some 180, some 229, some 262, some 284, some 295, some 299]
    | .triton => [some 152, some 291, some 342, some 363, some 376, some 363]
    | .cudnn => [some 225, some 288, some 334, some 363, some 379, some 388]
    | .flashAttention3 => [some 197, some 265, some 371, some 420, some 460, some 473]
    | _ => []

/-- arXiv:2407.08608, figure file `flash3_h100_fp8_causal_False_hdim_128_fwd_speed.pdf`. -/
def flash3_h100_fp8_causal_False_hdim_128_fwd : SpeedFigure where
  gpu := .h100
  format := .fp8
  causal := false
  headDim := 128
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .triton => [some 408, some 502, some 563, some 605, some 630, some 635]
    | .cudnn => [some 617, some 751, some 886, some 864, some 971, some 1003]
    | .flashAttention3 => [some 348, some 596, some 733, some 918, some 974, some 1008]
    | _ => []

/-- arXiv:2407.08608, figure file `flash3_h100_fp8_causal_False_hdim_256_fwd_speed.pdf`. -/
def flash3_h100_fp8_causal_False_hdim_256_fwd : SpeedFigure where
  gpu := .h100
  format := .fp8
  causal := false
  headDim := 256
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .triton => [some 529, some 664, some 766, some 854, some 897, some 903]
    | .cudnn => [some 686, some 878, some 1001, some 1087, some 1122, some 1139]
    | .flashAttention3 => [some 510, some 744, some 931, some 966, some 1151, some 1171]
    | _ => []

/-- arXiv:2407.08608, figure file `flash3_h100_fp8_causal_False_hdim_64_fwd_speed.pdf`. -/
def flash3_h100_fp8_causal_False_hdim_64_fwd : SpeedFigure where
  gpu := .h100
  format := .fp8
  causal := false
  headDim := 64
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .triton => [some 392, some 444, some 473, some 499, some 506, some 511]
    | .cudnn => [some 344, some 398, some 447, some 413, some 431, some 438]
    | .flashAttention3 => [some 240, some 396, some 462, some 568, some 596, some 613]
    | _ => []

/-- arXiv:2407.08608, figure file `flash3_h100_fp8_causal_True_hdim_128_fwd_speed.pdf`. -/
def flash3_h100_fp8_causal_True_hdim_128_fwd : SpeedFigure where
  gpu := .h100
  format := .fp8
  causal := true
  headDim := 128
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .triton => [some 241, some 340, some 413, some 464, some 483, some 510]
    | .cudnn => [some 253, some 384, some 528, some 719, some 883, some 922]
    | .flashAttention3 => [some 241, some 367, some 553, some 716, some 815, some 881]
    | _ => []

/-- arXiv:2407.08608, figure file `flash3_h100_fp8_causal_True_hdim_256_fwd_speed.pdf`. -/
def flash3_h100_fp8_causal_True_hdim_256_fwd : SpeedFigure where
  gpu := .h100
  format := .fp8
  causal := true
  headDim := 256
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .triton => [some 299, some 425, some 520, some 591, some 628, some 663]
    | .cudnn => [some 304, some 449, some 768, some 1015, some 1056, some 1099]
    | .flashAttention3 => [some 329, some 521, some 703, some 856, some 960, some 1024]
    | _ => []

/-- arXiv:2407.08608, figure file `flash3_h100_fp8_causal_True_hdim_64_fwd_speed.pdf`. -/
def flash3_h100_fp8_causal_True_hdim_64_fwd : SpeedFigure where
  gpu := .h100
  format := .fp8
  causal := true
  headDim := 64
  pass := .forward
  seqLabels := ["512", "1k", "2k", "4k", "8k", "16k"]
  tflops
    | .triton => [some 234, some 325, some 393, some 440, some 459, some 481]
    | .cudnn => [some 194, some 258, some 317, some 324, some 464, some 483]
    | .flashAttention3 => [some 164, some 244, some 369, some 475, some 533, some 572]
    | _ => []

/-- All speed figures. -/
def speedFigures : List SpeedFigure :=
  [flash2_causal_False_hdim_128_bwd,
   flash2_causal_False_hdim_128_fwd_bwd,
   flash2_causal_False_hdim_128_fwd,
   flash2_causal_False_hdim_64_bwd,
   flash2_causal_False_hdim_64_fwd_bwd,
   flash2_causal_False_hdim_64_fwd,
   flash2_causal_True_hdim_128_bwd,
   flash2_causal_True_hdim_128_fwd_bwd,
   flash2_causal_True_hdim_128_fwd,
   flash2_causal_True_hdim_64_bwd,
   flash2_causal_True_hdim_64_fwd_bwd,
   flash2_causal_True_hdim_64_fwd,
   flash2_h100_causal_False_hdim_128_bwd,
   flash2_h100_causal_False_hdim_128_fwd_bwd,
   flash2_h100_causal_False_hdim_128_fwd,
   flash2_h100_causal_False_hdim_64_bwd,
   flash2_h100_causal_False_hdim_64_fwd_bwd,
   flash2_h100_causal_False_hdim_64_fwd,
   flash2_h100_causal_True_hdim_128_bwd,
   flash2_h100_causal_True_hdim_128_fwd_bwd,
   flash2_h100_causal_True_hdim_128_fwd,
   flash2_h100_causal_True_hdim_64_bwd,
   flash2_h100_causal_True_hdim_64_fwd_bwd,
   flash2_h100_causal_True_hdim_64_fwd,
   flash3_h100_causal_False_hdim_128_bwd,
   flash3_h100_causal_False_hdim_128_fwd,
   flash3_h100_causal_False_hdim_256_fwd,
   flash3_h100_causal_False_hdim_64_bwd,
   flash3_h100_causal_False_hdim_64_fwd,
   flash3_h100_causal_True_hdim_128_fwd,
   flash3_h100_causal_True_hdim_256_fwd,
   flash3_h100_causal_True_hdim_64_fwd,
   flash3_h100_fp8_causal_False_hdim_128_fwd,
   flash3_h100_fp8_causal_False_hdim_256_fwd,
   flash3_h100_fp8_causal_False_hdim_64_fwd,
   flash3_h100_fp8_causal_True_hdim_128_fwd,
   flash3_h100_fp8_causal_True_hdim_256_fwd,
   flash3_h100_fp8_causal_True_hdim_64_fwd]

end FlashAttention
end Benchmarks
end RigorousNN
