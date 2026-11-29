/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/

/-!
# Extract published FlashAttention benchmark numbers

A stand-alone Lean program that reads the unpacked arXiv sources of the three FlashAttention
papers and prints the Lean module `RigorousNN/Benchmarks/FlashAttention.lean`:

* the runtime and memory tables of FlashAttention (arXiv:2205.14135) are parsed from LaTeX;
* the bar labels of the speed figures of FlashAttention-2 (arXiv:2307.08691) and
  FlashAttention-3 (arXiv:2407.08608) are recovered from the PDF figures by position, using
  `pdftotext -bbox`.

Usage:

    lake env lean --run scripts/ExtractFlashAttentionBenchmarks.lean FA1_SRC FA2_SRC FA3_SRC \
      > RigorousNN/Benchmarks/FlashAttention.lean
-/

structure Word where
  x0 : Float
  y0 : Float
  x1 : Float
  text : String

def Word.cx (w : Word) : Float := (w.x0 + w.x1) / 2

def dropRight (s : String) (n : Nat) : String := String.ofList (s.toList.take (s.length - n))

def trimSpaces (s : String) : String :=
  String.ofList ((s.toList.dropWhile Char.isWhitespace).reverse.dropWhile Char.isWhitespace).reverse

def isDigits (s : String) : Bool := !s.isEmpty && s.all Char.isDigit

/-- A decimal numeral `123` or `123.45`. -/
def isDecimal (s : String) : Bool :=
  match s.splitOn "." with
  | [a] => isDigits a
  | [a, b] => isDigits a && isDigits b
  | _ => false

def parseFloat? (s : String) : Option Float :=
  if !isDecimal s then none else
    match s.splitOn "." with
    | [a] => some a.toNat!.toFloat
    | [a, b] => some (a.toNat!.toFloat + b.toNat!.toFloat / (10 : Float) ^ b.length.toFloat)
    | _ => none

/-- Tick labels of the horizontal axis: `512`, `1k`, `16k`. -/
def isTickLike (s : String) : Bool := isDigits s || (s.endsWith "k" && isDigits (dropRight s 1))

def startsAlpha (s : String) : Bool := match s.toList with
  | c :: _ => c.isAlpha
  | [] => false

def attr? (chunk key : String) : Option String :=
  match chunk.splitOn (key ++ "=\"") with
  | _ :: rest :: _ => (rest.splitOn "\"").head?
  | _ => none

def parseWords (xml : String) : Array Word := Id.run do
  let mut out : Array Word := #[]
  for chunk in (xml.splitOn "<word ").drop 1 do
    let fields := do
      let x0 ← attr? chunk "xMin" >>= parseFloat?
      let y0 ← attr? chunk "yMin" >>= parseFloat?
      let x1 ← attr? chunk "xMax" >>= parseFloat?
      let body ← (chunk.splitOn ">")[1]?
      let text ← (body.splitOn "<").head?
      pure (Word.mk x0 y0 x1 text)
    if let some w := fields then out := out.push w
  return out

def sortFloats (xs : Array Float) : Array Float := xs.qsort (· < ·)

def median (xs : Array Float) : Float :=
  let s := sortFloats xs
  if s.size % 2 == 1 then s[s.size / 2]! else (s[s.size / 2 - 1]! + s[s.size / 2]!) / 2

/-- The most frequent value. -/
def mode (xs : Array Float) : Float := Id.run do
  let mut best := xs[0]!
  let mut bestCount := 0
  for x in xs do
    let c := (xs.filter (· == x)).size
    if c > bestCount then
      best := x
      bestCount := c
  return best

def minBy (xs : Array Float) : Float := xs.foldl min xs[0]!
def maxBy (xs : Array Float) : Float := xs.foldl max xs[0]!

structure Figure where
  ticks : Array String
  legend : Array String
  /-- `cells[m][t]`: value of method `m` at tick `t`. -/
  cells : Array (Array (Option String))

def placeBars (legend : Array String) (ticks : Array (Float × String))
    (placed : Array (Float × Nat × String)) (shift : Float) :
    Option (Array (Array (Option String))) :=
  Id.run do
    let n := legend.size
    let mut cells : Array (Array (Option String)) :=
      Array.replicate n (Array.replicate ticks.size none)
    let mut seen : Array (Nat × Nat) := #[]
    for (offset, t, label) in placed do
      let kf := Float.round (offset + shift)
      if kf < 0 || kf ≥ n.toFloat then return none
      let k := kf.toUInt64.toNat
      if seen.contains (k, t) then return none
      seen := seen.push (k, t)
      cells := cells.set! k (cells[k]!.set! t (some label))
    return some cells

def parseFigure (name xml : String) : Except String Figure := do
  let words := parseWords xml
  let tickLike := words.filter (isTickLike ·.text)
  if tickLike.isEmpty then throw s!"{name}: no tick labels"
  let yAxis := maxBy (tickLike.map (·.y0))
  let ticks := (tickLike.filter fun w => Float.abs (w.y0 - yAxis) < 2).map (fun w => (w.cx, w.text))
    |>.qsort (fun a b => a.1 < b.1)
  let xAxis := minBy ((words.filter (isDigits ·.text)).map (·.x0))
  let skip := ["OOM", "Sequence", "length", "Speed", "Attention"]
  let alpha := words.filter fun w => startsAlpha w.text && !skip.contains w.text
  if alpha.isEmpty then throw s!"{name}: no legend"
  let legendX := mode (alpha.map fun w => Float.round w.x0)
  let legendWords := words.filter fun w =>
    startsAlpha w.text && w.y0 < yAxis - 20 && w.text != "OOM" && w.x0 ≥ legendX - 1
  let rowKeys := sortFloats ((legendWords.map fun w => Float.round w.y0).foldl
    (fun acc y => if acc.contains y then acc else acc.push y) #[])
  let mut legend : Array String := #[]
  for y in rowKeys do
    let row := (legendWords.filter fun w => Float.round w.y0 == y).qsort (fun a b => a.x0 < b.x0)
    if minBy (row.map (·.x0)) < legendX + 1.5 then
      legend := legend.push (" ".intercalate (row.toList.map (·.text)))
  let bars := words.filter fun w =>
    (isDecimal w.text || w.text == "OOM") && w.y0 < yAxis - 5 && w.x0 > xAxis + 20
  let centers := sortFloats (bars.map (·.cx))
  let mut diffs : Array Float := #[]
  for i in [1:centers.size] do
    let dlt := centers[i]! - centers[i - 1]!
    if 4 < dlt && dlt < 20 then diffs := diffs.push dlt
  if diffs.isEmpty then throw s!"{name}: cannot estimate the bar pitch"
  let pitch := median diffs
  let mut placed : Array (Float × Nat × String) := #[]
  for w in bars do
    let mut best := 0
    for i in [0:ticks.size] do
      if Float.abs (ticks[i]!.1 - w.cx) < Float.abs (ticks[best]!.1 - w.cx) then best := i
    placed := placed.push ((w.cx - ticks[best]!.1) / pitch, best, w.text)
  -- The group of bars is either centred on its tick label or starts at it.
  for shift in [(legend.size.toFloat - 1) / 2, 0] do
    if let some cells := placeBars legend ticks placed shift then
      return { ticks := ticks.map (·.2), legend, cells }
  throw s!"{name}: cannot place the bar labels"

def methodConstructor (legend : String) : Except String String :=
  match legend with
  | "Pytorch" => pure "pytorch"
  | "Standard attention" => pure "standardAttention"
  | "FlashAttention" => pure "flashAttention"
  | "xformers" => pure "xformers"
  | "FlashAttention Triton" => pure "flashAttentionTriton"
  | "Triton" => pure "triton"
  | "cuDNN" => pure "cudnn"
  | "FlashAttention-2" => pure "flashAttention2"
  | "FlashAttention-3" => pure "flashAttention3"
  | other => throw s!"unknown method {other}"

def optList (xs : Array (Option String)) : String :=
  "[" ++ ", ".intercalate (xs.toList.map fun
    | some "OOM" => "none"
    | some v => s!"some {v}"
    | none => "none") ++ "]"

def between (s start stop : String) : Option String :=
  match s.splitOn start with
  | _ :: rest :: _ => (rest.splitOn stop).head?
  | _ => none

def emitFigure (paper fileName : String) (fig : Figure) : Except String String := do
  let stem := dropRight fileName "_speed.pdf".length
  let causal ← (between fileName "causal_" "_hdim").elim (throw s!"{fileName}: causal?") pure
  let headDim ← (between fileName "hdim_" "_").elim (throw s!"{fileName}: head dim?") pure
  let pass :=
    if fileName.endsWith "_fwd_bwd_speed.pdf" then "forwardBackward"
    else if fileName.endsWith "_bwd_speed.pdf" then "backward" else "forward"
  let gpu := if (fileName.splitOn "h100").length > 1 then "h100" else "a100"
  let format := if (fileName.splitOn "fp8").length > 1 then "fp8" else "fp16"
  let mut rows := ""
  for i in [0:fig.legend.size] do
    let ctor ← methodConstructor fig.legend[i]!
    rows := rows ++ s!"    | .{ctor} => {optList fig.cells[i]!}\n"
  let labels := "[" ++ ", ".intercalate (fig.ticks.toList.map fun t => s!"\"{t}\"") ++ "]"
  return s!"/-- {paper}, figure file `{fileName}`. -/\ndef {stem} : SpeedFigure where\n" ++
    s!"  gpu := .{gpu}\n  format := .{format}\n" ++
    s!"  causal := {if causal == "True" then "true" else "false"}\n" ++
    s!"  headDim := {headDim}\n  pass := .{pass}\n  seqLabels := {labels}\n  tflops\n" ++
    rows ++ "    | _ => []\n"

def cleanCell (c : String) : String :=
  let c := (c.replace "\\\\" "").replace "\\textbf{" ""
  let c := (c.replace "\\underline{" "").replace "}" ""
  trimSpaces (c.replace "\\sysname" "FlashAttention")

def emitTable (stem tex : String) : Except String String := do
  let lines := (tex.splitOn "\n").filter fun l => (l.splitOn "&").length > 1
  match lines with
  | [] => throw s!"{stem}: no rows"
  | header :: body =>
    let lens := ((header.splitOn "&").drop 1).map cleanCell
    let mut rows := ""
    for line in body do
      let cells := (line.splitOn "&").map cleanCell
      let name := cells.head!
      let vals := (cells.drop 1).map fun c => if c == "-" || c == "" then "none" else s!"some {c}"
      for v in (cells.drop 1) do
        unless v == "-" || v == "" || isDecimal v do throw s!"{stem}: bad cell {v}"
      let firstHalf := ", ".intercalate (vals.take 5)
      let secondHalf := ", ".intercalate (vals.drop 5)
      let sep := if vals.length > 5 then ",\n       " else ""
      rows := rows ++ s!"    (\"{name}\",\n      [{firstHalf}{sep}{secondHalf}]),\n"
    let body := dropRight rows 2 ++ "\n"
    return s!"/-- arXiv:2205.14135, table file `{stem}.tex`. -/\ndef {stem} : SeqTable where\n" ++
      s!"  seqLens := [{", ".intercalate lens}]\n  rows := [\n{body}  ]\n"

def header : String := "/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Data.Rat.Defs

/-!
# Published FlashAttention benchmark numbers

This file is generated by `scripts/ExtractFlashAttentionBenchmarks.lean`; do not edit it by
hand. It records numbers published in the three FlashAttention papers, as prediction targets
for cost models. Nothing here is a measurement made by this project.

* `SeqTable` values: appendix tables of FlashAttention (arXiv:2205.14135), runtime in
  milliseconds or memory in megabytes by sequence length, on one A100 with 40 GB, with
  dropout and a padding mask.
* Constants and two small tables quoted in the text of the papers, entered by hand in the
  generator with a pointer to their passage.
* `SpeedFigure` values: bar labels of the speed figures of FlashAttention-2
  (arXiv:2307.08691) and FlashAttention-3 (arXiv:2407.08608), in TFLOPs/s. `none` means
  that the figure shows no bar or an out-of-memory mark. The labels are assigned to methods
  by their horizontal offset from the tick label.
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
  [⟨\"FlashAttention-3\", 3.538, 661⟩,
   ⟨\"no GEMM-softmax pipelining, warp specialization\", 4.021, 582⟩,
   ⟨\"GEMM-softmax pipelining, no warp specialization\", 4.105, 570⟩]

/-- Sequence length, heads, head dimension and batch size of `fa3Ablation`. -/
def fa3AblationShape : ℕ × ℕ × ℕ × ℕ := (8448, 16, 128, 4)

/-- Root-mean-square error against an FP64 reference (arXiv:2407.08608), FP16 inputs:
baseline, FlashAttention-2, FlashAttention-3. -/
def fa3RmseFp16 : ℚ × ℚ × ℚ := (3.2e-4, 1.9e-4, 1.9e-4)

/-- Root-mean-square error against an FP64 reference (arXiv:2407.08608), FP8 inputs:
baseline, FlashAttention-3, without block quantization, without incoherent processing. -/
def fa3RmseFp8 : ℚ × ℚ × ℚ × ℚ := (2.4e-2, 9.1e-3, 9.3e-3, 2.4e-2)

"

def footer : String := "end FlashAttention
end Benchmarks
end RigorousNN
"

def sortedFiles (dir : System.FilePath) (suffix : String) : IO (Array System.FilePath) := do
  let entries ← dir.readDir
  let files := (entries.map (·.path)).filter fun p => p.toString.endsWith suffix
  return files.qsort (fun a b => a.toString < b.toString)

def main (args : List String) : IO UInt32 := do
  match args with
  | [fa1, fa2, fa3] =>
    let mut out := header
    let mut names : Array String := #[]
    out := out ++ "/-! ## Tables of FlashAttention -/\n\n"
    for path in ← sortedFiles (System.FilePath.mk fa1 / "tables") ".tex" do
      let stem := path.fileStem.getD ""
      if stem == "long_documents" || stem == "pathx" then continue  -- accuracy tables
      match emitTable stem (← IO.FS.readFile path) with
      | .ok text => out := out ++ text ++ "\n"
      | .error e => IO.eprintln s!"skipped {e}"
    out := out ++ "/-! ## Speed figures of FlashAttention-2 and FlashAttention-3 -/\n\n"
    for (paper, root) in [("arXiv:2307.08691", fa2), ("arXiv:2407.08608", fa3)] do
      for path in ← sortedFiles (System.FilePath.mk root / "figs") "_speed.pdf" do
        let fileName := path.fileName.getD ""
        let xml ← IO.Process.output { cmd := "pdftotext", args := #["-bbox", path.toString, "-"] }
        match parseFigure fileName xml.stdout >>= emitFigure paper fileName with
        | .ok text =>
          out := out ++ text ++ "\n"
          names := names.push (dropRight fileName "_speed.pdf".length)
        | .error e => IO.eprintln s!"skipped {e}"
    out := out ++ "/-- All speed figures. -/\ndef speedFigures : List SpeedFigure :=\n  [" ++
      ",\n   ".intercalate names.toList ++ "]\n\n" ++ footer
    IO.print out
    IO.eprintln s!"{names.size} figures"
    return 0
  | _ =>
    IO.eprintln "usage: ExtractFlashAttentionBenchmarks FA1_SRC FA2_SRC FA3_SRC"
    return 1
