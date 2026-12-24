/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Complex.Log
import Mathlib.Data.Nat.Log
import RigorousNN.Autoregressive.TensorialRNN
import RigorousNN.NTC.ComplexSplit
import RigorousNN.NTC.Fidelity
import RigorousNN.NTC.LogPolarReadout
import RigorousNN.RBM.Entanglement

/-!
# Neural Tensor Contractions: Theorem 1 and Corollaries 1, 2, and 4

This file formalizes **Theorem 1**, **Corollary 1**, **Corollary 2** (both sequential and
logarithmic-depth parallel Matrix Product State contractions), and **Corollary 4** (strict
expressive separation between softplus neural quantum states and MPS) of Sharir, Shashua &
Carleo (2022), *Neural tensor contractions and the expressive power of deep neural quantum
states* (`arXiv:2103.10293`, Phys. Rev. B 106, 205136), natively over `RigorousNN.NN.Layer`.

## Main definitions and results

1. **Pure softplus log-polar readout** (`logPolarReadoutNet_isReLUOrSoftplus`,
   `exists_softplus_logPolarReadoutNet`): certifies that `logPolarReadoutNet` is a mixed
   ReLU/softplus `Layer` and upgrades it via `Layer.exists_softplus_approx_of_isReLUOrSoftplus`
   to a pure `Layer.IsSoftplus` readout with the same depth and neuron count, and with
   `O(log²(log(B / fMin) / ε) + log(1 / ε) √(1 / ε))` edges (`logPolarReadoutNet_numEdges_le`).
2. **Theorem 1 and Corollary 1** (`complexAC_to_softplus_nqs_of_bound`,
   `complexAC_to_softplus_nqs`, `complexAC_to_softplus_nqs_fidelity_of_bound`,
   `complexAC_to_softplus_nqs_fidelity`): end-to-end compilation of any complex arithmetic
   circuit `c : ArithCircuit ℂ a 1` (with nonempty sum inputs and lower-bounded real/imaginary
   parts) into a pure `Layer.IsSoftplus` network approximating `Complex.log (c.eval z 0)`
   uniformly within `ε`, with neurons and edges linear in the edges of `c` up to the additive
   readout cost, achieving quantum state fidelity `≥ 1 - ε ^ 2` by Claim 1.
3. **Corollary 2 — Sequential and logarithmic-depth parallel MPS contractions**
   (`mpsSeqCircuit`, `mps_sequential_softplus_nqs`, `mpsParCircuit`,
   `mps_parallel_log_depth_softplus_nqs`): exact arithmetic circuits for open-boundary MPS
   contraction compiled into pure `Layer.IsSoftplus` networks, giving:
   - Sequential contraction: depth `O(N log χ + log²(log(B / fMin) / ε))` and
     `O(N χ² + log²(log(B / fMin) / ε) + log(1 / ε) √(1 / ε))` neurons and edges;
   - Parallel binary-tree contraction: **logarithmic depth**
     `O(log N · log χ + log²(log(B / fMin) / ε))` and
     `O(N χ³ + log²(log(B / fMin) / ε) + log(1 / ε) √(1 / ε))` neurons and edges.
4. **Corollary 4 — Strict expressive separation** (`volumeLawReLULogAmp`,
   `softplus_nqs_volumeLaw_beats_mps`): a depth-`1`, `L`-neuron native `Layer.IsSoftplus` NQS
   approximates `volumeLawRBM L` to arbitrary fidelity `≥ 1 - ε ^ 2`, whereas no periodic MPS
   with `D ^ 2 < 2 ^ L` and no open-boundary MPS with `D < 2 ^ L` can represent `volumeLawRBM L`
   even up to an arbitrary global scalar.
-/

open scoped BigOperators Matrix RigorousNN.NN.Layer

namespace RigorousNN
namespace NTC

open RigorousNN.NN RigorousNN.FNN RigorousNN.Autoregressive RigorousNN.RBM

/-! ## Part 1: Certifying `logPolarReadoutNet` as `Layer.IsReLUOrSoftplus` → `Layer.IsSoftplus` -/

/-- `bisectHeavisideLayer δ` uses only dense layers, identities, ReLU, and softplus. -/
lemma bisectHeavisideLayer_isReLUOrSoftplus (δ : ℝ) :
    (bisectHeavisideLayer δ).IsReLUOrSoftplus :=
  ⟨⟨⟨trivial, Or.inr rfl⟩, trivial⟩,
    ⟨⟨trivial, (heavisideLayer_isReLU δ).isReLUOrSoftplus⟩, trivial⟩⟩

/-- `bisectStepLayer δ k B` is a mixed ReLU/softplus architecture. -/
lemma bisectStepLayer_isReLUOrSoftplus (δ : ℝ) (k : ℕ) (B : ℝ) :
    (bisectStepLayer δ k B).IsReLUOrSoftplus :=
  ⟨⟨⟨bisectHeavisideLayer_isReLUOrSoftplus δ, trivial⟩,
    ⟨(signedProductNet_isReLU k B).isReLUOrSoftplus,
      ⟨(signedProductNet_isReLU k B).isReLUOrSoftplus, trivial⟩⟩⟩, trivial⟩

/-- Every iterate `bisectIterLayer δ k B T` is a mixed ReLU/softplus architecture. -/
lemma bisectIterLayer_isReLUOrSoftplus (δ : ℝ) (k : ℕ) (B : ℝ) (T : ℕ) :
    (bisectIterLayer δ k B T).IsReLUOrSoftplus := by
  induction T with
  | zero => trivial
  | succ t ih => exact ⟨ih, bisectStepLayer_isReLUOrSoftplus δ k B⟩

/-- `softplusInvBisectNet` is a mixed ReLU/softplus architecture. -/
lemma softplusInvBisectNet_isReLUOrSoftplus (yMin yMax δ : ℝ) (k T : ℕ) (B : ℝ) :
    (softplusInvBisectNet yMin yMax δ k T B).IsReLUOrSoftplus :=
  ⟨⟨trivial, bisectIterLayer_isReLUOrSoftplus δ k B T⟩, trivial⟩

/-- `softplusInvCoreNet` is a mixed ReLU/softplus architecture. -/
lemma softplusInvCoreNet_isReLUOrSoftplus (xMin ε : ℝ) :
    (softplusInvCoreNet xMin ε).IsReLUOrSoftplus :=
  softplusInvBisectNet_isReLUOrSoftplus _ _ _ _ _ _

/-- `logAbsDiffNet` is a mixed ReLU/softplus architecture. -/
lemma logAbsDiffNet_isReLUOrSoftplus (xMin ε : ℝ) :
    (logAbsDiffNet xMin ε).IsReLUOrSoftplus :=
  ⟨⟨⟨⟨⟨⟨⟨trivial, Or.inl rfl⟩, trivial⟩, trivial⟩,
    ⟨⟨trivial, Or.inl rfl⟩, trivial⟩⟩, trivial⟩,
    ⟨softplusInvCoreNet_isReLUOrSoftplus xMin ε, trivial⟩⟩, trivial⟩

/-- `readoutStageA` is a mixed ReLU/softplus architecture. -/
lemma readoutStageA_isReLUOrSoftplus (xMin εMag : ℝ) :
    (readoutStageA xMin εMag).IsReLUOrSoftplus :=
  ⟨⟨logAbsDiffNet_isReLUOrSoftplus xMin εMag, logAbsDiffNet_isReLUOrSoftplus xMin εMag⟩,
    ⟨trivial, ⟨(heavisideLayer_isReLU _).isReLUOrSoftplus,
      (heavisideLayer_isReLU _).isReLUOrSoftplus⟩⟩⟩

/-- `readoutModulusTower` is a pure softplus architecture. -/
lemma readoutModulusTower_isSoftplus : readoutModulusTower.IsSoftplus :=
  ⟨⟨⟨trivial, rfl⟩, trivial⟩, trivial⟩

/-- `readoutPhaseTower` is a pure ReLU architecture. -/
lemma readoutPhaseTower_isReLU (εAtan : ℝ) : (readoutPhaseTower εAtan).IsReLU :=
  ⟨⟨⟨⟨⟨trivial, atanExpNet_isReLU εAtan⟩, ⟨trivial, signGadgetNet_isReLU⟩⟩, trivial⟩,
    ⟨signedBitMulNet_isReLU _, trivial⟩⟩, trivial⟩

/-- The combined log-polar readout `logPolarReadoutNet fMin B ε` is a mixed ReLU/softplus
architecture. -/
theorem logPolarReadoutNet_isReLUOrSoftplus (fMin B ε : ℝ) :
    (logPolarReadoutNet fMin B ε).IsReLUOrSoftplus :=
  ⟨readoutStageA_isReLUOrSoftplus _ _,
    ⟨readoutModulusTower_isSoftplus.isReLUOrSoftplus,
      (readoutPhaseTower_isReLU _).isReLUOrSoftplus⟩⟩

/-- Polar decomposition of Mathlib's `Complex.log`:
`Complex.log w = Real.log ‖w‖ + I * Complex.arg w`. -/
lemma complex_log_eq_log_norm_add_I_arg (w : ℂ) :
    Complex.log w = (Real.log ‖w‖ : ℂ) + Complex.I * (Complex.arg w : ℂ) := by
  apply Complex.ext
  · simp [Complex.log_re]
  · simp [Complex.log_im]

private lemma complex_pair_norm_sub_le (a b : Fin 2 → ℝ) :
    ‖((a 0 : ℂ) + Complex.I * (a 1 : ℂ)) - ((b 0 : ℂ) + Complex.I * (b 1 : ℂ))‖ ≤
      2 * ‖a - b‖ := by
  have hsplit :
      ((a 0 : ℂ) + Complex.I * (a 1 : ℂ)) - ((b 0 : ℂ) + Complex.I * (b 1 : ℂ)) =
        ((a 0 - b 0 : ℝ) : ℂ) + Complex.I * ((a 1 - b 1 : ℝ) : ℂ) := by
    push_cast
    ring
  rw [hsplit]
  have h0 : |a 0 - b 0| ≤ ‖a - b‖ := by
    simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (a - b) 0
  have h1 : |a 1 - b 1| ≤ ‖a - b‖ := by
    simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (a - b) 1
  calc ‖((a 0 - b 0 : ℝ) : ℂ) + Complex.I * ((a 1 - b 1 : ℝ) : ℂ)‖
      ≤ ‖((a 0 - b 0 : ℝ) : ℂ)‖ + ‖Complex.I * ((a 1 - b 1 : ℝ) : ℂ)‖ := norm_add_le _ _
    _ = |a 0 - b 0| + |a 1 - b 1| := by
          rw [norm_mul, Complex.norm_I, one_mul, Complex.norm_real, Complex.norm_real,
            Real.norm_eq_abs, Real.norm_eq_abs]
    _ ≤ 2 * ‖a - b‖ := by linarith

/-- Explicit `O(log²(log(B / fMin) / ε) + log(1 / ε) √(1 / ε))` edge-count bound for
`logPolarReadoutNet fMin B ε`. -/
theorem logPolarReadoutNet_numEdges_le {fMin B ε : ℝ} (hfMin : 0 < fMin) (hfB : fMin ≤ B)
    (hε : 0 < ε) (hε1 : ε ≤ 1) :
    let Q := 6 * (1 + Real.log (B / fMin)) / ε
    let L := Real.log (12 * Q) / Real.log 2 + 1
    ((logPolarReadoutNet fMin B ε).numEdges : ℝ) ≤
      1800 * L ^ 2 + 860 * L + 8 * (Real.log (24 / ε) / Real.sqrt (ε / 6)) + 244 := by
  intro Q L
  obtain ⟨hL, hT, hk⟩ := readout_params_le hfMin hfB hε hε1
  have harg_nn : 0 ≤ Real.log (24 / ε) / Real.sqrt (ε / 6) :=
    div_nonneg (Real.log_nonneg (by rw [one_le_div hε]; linarith)) (Real.sqrt_nonneg _)
  have hceil : (Nat.ceil (Real.log (24 / ε) / Real.sqrt (ε / 6)) : ℝ) ≤
      Real.log (24 / ε) / Real.sqrt (ε / 6) + 1 :=
    (Nat.ceil_lt_add_one harg_nn).le
  have hE : ((logPolarReadoutNet fMin B ε).numEdges : ℝ) ≤ _ :=
    Nat.cast_le.mpr (logPolarReadoutNet_isReLUOrSoftplus fMin B ε).numEdges_le
  rw [logPolarReadoutNet_numParams, logPolarReadoutNet_numNeurons] at hE
  push_cast at hE
  have hT_nn : 0 ≤ (softplusInvBisectSteps (fMin / B) (ε / 6) : ℝ) := Nat.cast_nonneg _
  have hk_nn : 0 ≤ (softplusInvProdDepth (fMin / B) (ε / 6) : ℝ) := Nat.cast_nonneg _
  nlinarith only [hE, hT, hk, hT_nn, hk_nn, hL, hceil]

/-- **Pure softplus log-polar readout.** For any `0 < fMin ≤ B` and `0 < ε ≤ 1`, there exists a
pure `Layer.IsSoftplus` network `readout : Layer 4 2` with the exact depth and neuron count of
`logPolarReadoutNet fMin B (ε / 2)`, and at most three times its edges, that approximates `Complex.log (signedLogComplex o)` within
`ε` whenever `fMin ≤ |(signedLogComplex o).re|, |(signedLogComplex o).im|` and `exp (o i) ≤ B`. -/
theorem exists_softplus_logPolarReadoutNet {fMin B ε : ℝ} (hfMin : 0 < fMin) (hfB : fMin ≤ B)
    (hε : 0 < ε) (hε1 : ε ≤ 1) :
    ∃ readout : Layer 4 2,
      readout.IsSoftplus ∧
      readout.depth = (logPolarReadoutNet fMin B (ε / 2)).depth ∧
      readout.numNeurons = (logPolarReadoutNet fMin B (ε / 2)).numNeurons ∧
      readout.numEdges ≤ 3 * (logPolarReadoutNet fMin B (ε / 2)).numEdges ∧
      ∀ o : Fin 4 → ℝ,
        fMin ≤ |(signedLogComplex o).re| →
        fMin ≤ |(signedLogComplex o).im| →
        (∀ i : Fin 4, Real.exp (o i) ≤ B) →
        ‖(readout.eval o 0 : ℂ) + Complex.I * (readout.eval o 1 : ℂ) -
          Complex.log (signedLogComplex o)‖ ≤ ε := by
  obtain ⟨readout, hsp, hdepth, hneurons, hedges, hunif⟩ :=
    Layer.exists_softplus_approx_of_isReLUOrSoftplus
      (logPolarReadoutNet_isReLUOrSoftplus fMin B (ε / 2)) (by linarith : 0 < ε / 4)
  refine ⟨readout, hsp, hdepth, hneurons, hedges, fun o hre him hbound => ?_⟩
  have hlog := (logPolarReadoutNet_approx hfMin hfB (by linarith : 0 < ε / 2)
    (by linarith : ε / 2 ≤ 1) hre him hbound).2.2
  rw [← complex_log_eq_log_norm_add_I_arg] at hlog
  have hdiff :
      ‖((readout.eval o 0 : ℂ) + Complex.I * (readout.eval o 1 : ℂ)) -
        (((logPolarReadoutNet fMin B (ε / 2)).eval o 0 : ℂ) +
          Complex.I * ((logPolarReadoutNet fMin B (ε / 2)).eval o 1 : ℂ))‖ ≤ ε / 2 :=
    (complex_pair_norm_sub_le (readout.eval o) ((logPolarReadoutNet fMin B (ε / 2)).eval o)).trans
      (by linarith [hunif o])
  calc ‖(readout.eval o 0 : ℂ) + Complex.I * (readout.eval o 1 : ℂ) -
          Complex.log (signedLogComplex o)‖
      ≤ ‖((readout.eval o 0 : ℂ) + Complex.I * (readout.eval o 1 : ℂ)) -
          (((logPolarReadoutNet fMin B (ε / 2)).eval o 0 : ℂ) +
            Complex.I * ((logPolarReadoutNet fMin B (ε / 2)).eval o 1 : ℂ))‖ +
        ‖((logPolarReadoutNet fMin B (ε / 2)).eval o 0 : ℂ) +
          Complex.I * ((logPolarReadoutNet fMin B (ε / 2)).eval o 1 : ℂ) -
          Complex.log (signedLogComplex o)‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ ε / 2 + ε / 2 := add_le_add hdiff hlog
    _ = ε := by ring

/-! ## Part 2: Theorem 1 & Corollary 1 of Sharir–Shashua–Carleo (2022) -/

/-- Canonical upper bound on the four nonnegative output components of `c.splitComplex` over a
finite input domain `S`, floored at `fMin`. -/
noncomputable def splitComplexOutBound {a : ℕ} (c : ArithCircuit ℂ a 1) (fMin : ℝ)
    (S : Finset (Fin a → ℂ)) : ℝ :=
  if hS : S.Nonempty then
    max fMin (S.sup' hS fun z =>
      Finset.univ.sup' Finset.univ_nonempty fun r : Fin 4 =>
        c.splitComplex.eval (encodeComplex z) (quadIdx 0 r))
  else fMin

lemma le_splitComplexOutBound {a : ℕ} (c : ArithCircuit ℂ a 1) (fMin : ℝ)
    (S : Finset (Fin a → ℂ)) :
    fMin ≤ splitComplexOutBound c fMin S := by
  unfold splitComplexOutBound
  split_ifs
  · exact le_max_left _ _
  · exact le_rfl

lemma splitComplex_eval_le_outBound {a : ℕ} (c : ArithCircuit ℂ a 1) (fMin : ℝ)
    (S : Finset (Fin a → ℂ)) {z : Fin a → ℂ} (hz : z ∈ S) (r : Fin 4) :
    c.splitComplex.eval (encodeComplex z) (quadIdx 0 r) ≤ splitComplexOutBound c fMin S := by
  have hS : S.Nonempty := ⟨z, hz⟩
  simp only [splitComplexOutBound, hS, ↓reduceDIte]
  refine le_trans ?_ (le_max_right _ _)
  refine le_trans ?_ (Finset.le_sup' (f := fun z' =>
    Finset.univ.sup' Finset.univ_nonempty fun r' : Fin 4 =>
      c.splitComplex.eval (encodeComplex z') (quadIdx 0 r')) hz)
  exact Finset.le_sup' (f := fun r' : Fin 4 =>
    c.splitComplex.eval (encodeComplex z) (quadIdx 0 r')) (Finset.mem_univ r)

private lemma exists_clog_margin {a : ℕ} (c : ArithCircuit ℂ a 1) (S : Finset (Fin a → ℂ))
    {fMin B ε : ℝ} (hfMin : 0 < fMin) (hfB : fMin ≤ B) (hε : 0 < ε)
    (hgap : ∀ z ∈ S, fMin ≤ |(c.eval z 0).re| ∧ fMin ≤ |(c.eval z 0).im|) :
    ∃ δ : ℝ,
      0 < δ ∧
      δ ≤ fMin / (B + fMin + 1) ∧
      δ ≤ fMin / 2 ∧
      δ ≤ 1 ∧
      ∀ z ∈ S, ∀ w : ℂ, ‖w - c.eval z 0‖ ≤ δ →
        ‖Complex.log w - Complex.log (c.eval z 0)‖ ≤ ε / 2 := by
  classical
  have hden_pos : 0 < B + fMin + 1 := by linarith
  let δ₀ : ℝ := min (fMin / (B + fMin + 1)) (min (fMin / 2) 1)
  have hδ₀_pos : 0 < δ₀ := lt_min (div_pos hfMin hden_pos) (lt_min (half_pos hfMin) one_pos)
  by_cases hS : S.Nonempty
  · have hrad : ∀ z : Fin a → ℂ, ∃ r : ℝ, 0 < r ∧
        (z ∈ S → ∀ w : ℂ, dist w (c.eval z 0) < r →
          dist (Complex.log w) (Complex.log (c.eval z 0)) < ε / 2) := by
      intro z
      by_cases hz : z ∈ S
      · have him_ne : (c.eval z 0).im ≠ 0 := by
          intro h0
          have h := (hgap z hz).2
          rw [h0, abs_zero] at h
          linarith
        have hslit : c.eval z 0 ∈ Complex.slitPlane :=
          Complex.mem_slitPlane_iff.mpr (Or.inr him_ne)
        obtain ⟨r, hr, hball⟩ :=
          Metric.continuousAt_iff.mp (continuousAt_clog hslit) (ε / 2) (half_pos hε)
        exact ⟨r, hr, fun _ w hw => hball hw⟩
      · exact ⟨1, one_pos, fun h => absurd h hz⟩
    choose r hr_pos hr_ball using hrad
    let rMin : ℝ := S.inf' hS r
    have hrMin_pos : 0 < rMin := (Finset.lt_inf'_iff hS).mpr fun z _ => hr_pos z
    let δ : ℝ := min (rMin / 2) δ₀
    have hδ_pos : 0 < δ := lt_min (half_pos hrMin_pos) hδ₀_pos
    have hδ_le_δ₀ : δ ≤ δ₀ := min_le_right _ _
    refine ⟨δ, hδ_pos, hδ_le_δ₀.trans (min_le_left _ _),
      hδ_le_δ₀.trans ((min_le_right _ _).trans (min_le_left _ _)),
      hδ_le_δ₀.trans ((min_le_right _ _).trans (min_le_right _ _)), fun z hz w hw => ?_⟩
    have hdist : dist w (c.eval z 0) < r z := by
      rw [dist_eq_norm]
      have hle : rMin ≤ r z := Finset.inf'_le r hz
      have h1 : δ ≤ rMin / 2 := min_le_left _ _
      linarith
    have hclog := hr_ball z hz w hdist
    rw [dist_eq_norm] at hclog
    exact hclog.le
  · refine ⟨δ₀, hδ₀_pos, min_le_left _ _,
      (min_le_right _ _).trans (min_le_left _ _),
      (min_le_right _ _).trans (min_le_right _ _), fun z hz => ?_⟩
    exact False.elim (hS ⟨z, hz⟩)

/-- **Theorem 1 of Sharir–Shashua–Carleo (2022) (explicit component bound).**
Any complex arithmetic circuit `c : ArithCircuit ℂ a 1` with nonempty sum inputs whose output on
a finite set `S` satisfies `fMin ≤ |(c.eval z 0).re|, |(c.eval z 0).im|` and split-component
bound `B` is approximated in complex log-space within `ε` by a native pure `Layer.IsSoftplus`
network `net : Layer (4 * a) 2`, with additive `O(log²(log(B / fMin) / ε))` depth overhead and
`O(log²(log(B / fMin) / ε) + log(1 / ε) √(1 / ε))` overhead in the numbers of neurons
and edges. -/
theorem complexAC_to_softplus_nqs_of_bound {a : ℕ} (c : ArithCircuit ℂ a 1)
    (hne : c.HasNonemptySumInputs) (S : Finset (Fin a → ℂ)) {fMin B ε : ℝ}
    (hfMin : 0 < fMin) (hfB : fMin ≤ B) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hgap : ∀ z ∈ S, fMin ≤ |(c.eval z 0).re| ∧ fMin ≤ |(c.eval z 0).im|)
    (hB : ∀ z ∈ S, ∀ r : Fin 4, c.splitComplex.eval (encodeComplex z) (quadIdx 0 r) ≤ B) :
    let Q := 24 * (1 + Real.log ((B + 1) / fMin)) / ε
    let L := Real.log (12 * Q) / Real.log 2 + 1
    ∃ (η : ℝ) (net : Layer (4 * a) 2),
      0 < η ∧
      net.IsSoftplus ∧
      (net.depth : ℝ) ≤
        ((3 * c.depth * Nat.clog 2 (4 * c.maxFanIn) : ℕ) : ℝ) +
          (10 * L ^ 2 + 6 * L + 5) ∧
      (net.numNeurons : ℝ) ≤
        ((116 * c.numEdges + 4 * c.numSumRows + 5 * c.numGates : ℕ) : ℝ) +
          (360 * L ^ 2 + 84 * L + 2 * (Real.log (96 / ε) / Real.sqrt (ε / 24)) + 24) ∧
      (net.numEdges : ℝ) ≤
        ((696 * c.numEdges + 24 * c.numSumRows + 30 * c.numGates : ℕ) : ℝ) +
          (5400 * L ^ 2 + 2580 * L + 24 * (Real.log (96 / ε) / Real.sqrt (ε / 24)) + 732) ∧
      ∀ z ∈ S,
        let g := net.eval (fun q => Real.log (encodeComplex z q + η))
        ‖(g 0 : ℂ) + Complex.I * (g 1 : ℂ) - Complex.log (c.eval z 0)‖ ≤ ε := by
  classical
  intro Q L
  obtain ⟨δ, hδ_pos, hδ_rat, hδ_half, _hδ_one, hδ_log⟩ :=
    exists_clog_margin c S hfMin hfB hε hgap
  set fMin' : ℝ := fMin - δ
  set B' : ℝ := B + δ
  have hfMin'_pos : 0 < fMin' := by dsimp [fMin']; linarith
  have hfB' : fMin' ≤ B' := by dsimp [fMin', B']; linarith
  have hratio : B' / fMin' ≤ (B + 1) / fMin := by
    rw [div_le_div_iff₀ hfMin'_pos hfMin]
    have hmul : δ * (B + fMin + 1) ≤ fMin := (le_div_iff₀ (by linarith)).mp hδ_rat
    dsimp [B', fMin']
    linarith
  obtain ⟨readout, hread_sp, hread_depth, hread_neurons, hread_edges, hread_approx⟩ :=
    exists_softplus_logPolarReadoutNet hfMin'_pos hfB' (by linarith : 0 < ε / 2)
      (by linarith : ε / 2 ≤ 1)
  have hε4_eq : ε / 2 / 2 = ε / 4 := by ring
  rw [hε4_eq] at hread_depth hread_neurons hread_edges
  let cR := c.splitComplex
  have hcR_nn : cR.IsNonneg := c.splitComplex_isNonneg
  have hcR_ne : cR.HasNonemptySumInputs := c.splitComplex_hasNonemptySumInputs hne
  let S_R : Finset (Fin (4 * a) → ℝ) := S.image encodeComplex
  obtain ⟨η, hη_pos, hcP_pos, happrox⟩ :=
    ArithCircuit.exists_perturbPos_approx_finset hcR_nn hcR_ne S_R (by linarith : 0 < δ / 4)
  let body : Layer (4 * a) (4 * 1) := (cR.perturbPos η).toSoftplusLayer hcP_pos
  let reindex4 : Layer (4 * 1) 4 := reindexLayer fun r : Fin 4 => quadIdx (0 : Fin 1) r
  let net : Layer (4 * a) 2 := body ⨟ reindex4 ⨟ readout
  have hr' : 1 ≤ B' / fMin' := (one_le_div hfMin'_pos).mpr hfB'
  have hQ'_le : 6 * (1 + Real.log (B' / fMin')) / (ε / 4) ≤ Q := by
    rw [show 6 * (1 + Real.log (B' / fMin')) / (ε / 4) =
      24 * (1 + Real.log (B' / fMin')) / ε by field_simp; ring]
    have hlog := Real.log_le_log (by linarith) hratio
    exact div_le_div_of_nonneg_right (by linarith) hε.le
  have hQ'_ge : 1 ≤ 6 * (1 + Real.log (B' / fMin')) / (ε / 4) := by
    rw [one_le_div (by linarith)]
    linarith [Real.log_nonneg hr']
  set Q' : ℝ := 6 * (1 + Real.log (B' / fMin')) / (ε / 4)
  set L' : ℝ := Real.log (12 * Q') / Real.log 2 + 1
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hL'_ge : 1 ≤ L' := by
    have hlog_nn : 0 ≤ Real.log (12 * Q') := Real.log_nonneg (by linarith)
    dsimp [L']
    linarith [div_nonneg hlog_nn hlog2_pos.le]
  have hL'_le : L' ≤ L := by
    dsimp [L', L]
    have hlog_le : Real.log (12 * Q') ≤ Real.log (12 * Q) :=
      Real.log_le_log (by linarith) (by linarith)
    linarith [div_le_div_of_nonneg_right hlog_le hlog2_pos.le]
  refine ⟨η, net, hη_pos,
    (((cR.perturbPos η).toSoftplusLayer_isSoftplus hcP_pos).seq
      (reindexLayer_isSoftplus _)).seq hread_sp, ?_, ?_, ?_, ?_⟩
  · -- Depth bound
    have hbody_depth :
        body.depth ≤ 3 * c.depth * Nat.clog 2 (4 * c.maxFanIn) :=
      ((cR.perturbPos η).toSoftplusLayer_depth_le_logDepth hcP_pos).trans
        ((ArithCircuit.perturbPos_logDepth_le hcR_nn η).trans c.splitComplex_logDepth_le)
    have hread_d : (_ : ℝ) ≤ 10 * L' ^ 2 + 6 * L' + 5 :=
      logPolarReadoutNet_depth_le hfMin'_pos hfB' (by linarith) (by linarith)
    have hnet_depth : net.depth = body.depth + (logPolarReadoutNet fMin' B' (ε / 4)).depth := by
      change body.depth + 0 + readout.depth = _
      omega
    rw [hnet_depth, Nat.cast_add]
    have hbody_cast : (body.depth : ℝ) ≤
        ((3 * c.depth * Nat.clog 2 (4 * c.maxFanIn) : ℕ) : ℝ) :=
      Nat.cast_le.mpr hbody_depth
    have hL_poly : 10 * L' ^ 2 + 6 * L' + 5 ≤ 10 * L ^ 2 + 6 * L + 5 := by nlinarith
    linarith
  · -- Neuron bound
    have hbody_neurons :
        body.numNeurons ≤ 116 * c.numEdges + 4 * c.numSumRows + 5 * c.numGates := by
      have hN := (cR.perturbPos η).toSoftplusLayer_numNeurons_le hcP_pos
      have hE1 := ArithCircuit.perturbPos_numEdges_le hcR_nn η
      have hE2 := c.splitComplex_numEdges_le
      have hR := c.splitComplex_numSumRows_le
      dsimp only [body, cR] at hN hE1 ⊢
      omega
    have hread_n : (_ : ℝ) ≤ 360 * L' ^ 2 + 84 * L' +
        2 * (Real.log (24 / (ε / 4)) / Real.sqrt (ε / 4 / 6)) + 24 :=
      logPolarReadoutNet_numNeurons_le hfMin'_pos hfB' (by linarith) (by linarith)
    have h24 : (24 : ℝ) / (ε / 4) = 96 / ε := by ring
    have h6 : (ε / 4) / 6 = ε / 24 := by ring
    rw [h24, h6] at hread_n
    have hnet_neurons :
        net.numNeurons = body.numNeurons + (logPolarReadoutNet fMin' B' (ε / 4)).numNeurons := by
      change body.numNeurons + 0 + readout.numNeurons = _
      omega
    rw [hnet_neurons, Nat.cast_add]
    have hbody_cast : (body.numNeurons : ℝ) ≤
        ((116 * c.numEdges + 4 * c.numSumRows + 5 * c.numGates : ℕ) : ℝ) :=
      Nat.cast_le.mpr hbody_neurons
    have hL_poly : 360 * L' ^ 2 + 84 * L' ≤ 360 * L ^ 2 + 84 * L := by nlinarith
    linarith
  · -- Edge bound
    have hbody_edges :
        body.numEdges ≤ 696 * c.numEdges + 24 * c.numSumRows + 30 * c.numGates := by
      have hN := (cR.perturbPos η).toSoftplusLayer_numEdges_le hcP_pos
      have hE1 := ArithCircuit.perturbPos_numEdges_le hcR_nn η
      have hE2 := c.splitComplex_numEdges_le
      have hR := c.splitComplex_numSumRows_le
      dsimp only [body, cR] at hN hE1 ⊢
      omega
    have hread_e : (_ : ℝ) ≤ 1800 * L' ^ 2 + 860 * L' +
        8 * (Real.log (24 / (ε / 4)) / Real.sqrt (ε / 4 / 6)) + 244 :=
      logPolarReadoutNet_numEdges_le hfMin'_pos hfB' (by linarith) (by linarith)
    rw [show (24 : ℝ) / (ε / 4) = 96 / ε by ring, show ε / 4 / 6 = ε / 24 by ring] at hread_e
    have hnet_edges : net.numEdges ≤
        (696 * c.numEdges + 24 * c.numSumRows + 30 * c.numGates) +
          3 * (logPolarReadoutNet fMin' B' (ε / 4)).numEdges := by
      have hre4 : reindex4.numEdges = 0 := reindexLayer_numEdges _
      simp only [net, Layer.numEdges_seq]
      omega
    have hnet_cast : (net.numEdges : ℝ) ≤ _ := Nat.cast_le.mpr hnet_edges
    rw [Nat.cast_add, Nat.cast_mul, Nat.cast_ofNat] at hnet_cast
    have hL_poly : 1800 * L' ^ 2 + 860 * L' ≤ 1800 * L ^ 2 + 860 * L := by nlinarith
    linarith
  · -- Complex log approximation bound
    intro z hz
    let xIn : Fin (4 * a) → ℝ := fun q => Real.log (encodeComplex z q + η)
    let o : Fin 4 → ℝ := (body ⨟ reindex4).eval xIn
    have hpos_in : ∀ q : Fin (4 * a), 0 < encodeComplex z q + η := fun q =>
      add_pos_of_nonneg_of_pos (encodeComplex_nonneg z q) hη_pos
    have hexp_o : ∀ r : Fin 4,
        Real.exp (o r) =
          (cR.perturbPos η).eval (fun q => encodeComplex z q + η) (quadIdx 0 r) := fun r => by
      have ho_eq : o r = body.eval xIn (quadIdx (0 : Fin 1) r) := by
        simp [o, reindex4]
      rw [ho_eq, ArithCircuit.toSoftplusLayer_eval_log _ hcP_pos hpos_in (quadIdx 0 r),
        Real.exp_log (ArithCircuit.eval_pos_of_isPositive hcP_pos hpos_in _)]
    have hzR : encodeComplex z ∈ S_R := Finset.mem_image_of_mem encodeComplex hz
    have hcoord : ∀ r : Fin 4,
        |Real.exp (o r) - cR.eval (encodeComplex z) (quadIdx 0 r)| ≤ δ / 4 := fun r => by
      rw [hexp_o r]
      exact happrox (encodeComplex z) hzR (quadIdx 0 r)
    have ho_bound : ∀ r : Fin 4, Real.exp (o r) ≤ B' := fun r => by
      have h1 := (abs_le.mp (hcoord r)).2
      have h2 := hB z hz r
      dsimp [B']
      linarith
    let w : ℂ := signedLogComplex o
    have hrec : c.eval z 0 = decodeQuad fun r => cR.eval (encodeComplex z) (quadIdx 0 r) := by
      have h := congrFun (c.splitComplex_eval (encodeComplex z)) 0
      rw [decodeComplex_encodeComplex] at h
      exact h.symm
    have hw_re : |(w - c.eval z 0).re| ≤ δ / 2 := by
      have hsub : (w - c.eval z 0).re =
          (Real.exp (o 0) - cR.eval (encodeComplex z) (quadIdx 0 0)) -
            (Real.exp (o 1) - cR.eval (encodeComplex z) (quadIdx 0 1)) := by
        rw [hrec]
        simp only [w, signedLogComplex, decodeQuad, Complex.sub_re]
        ring
      rw [hsub]
      calc |(Real.exp (o 0) - cR.eval (encodeComplex z) (quadIdx 0 0)) -
              (Real.exp (o 1) - cR.eval (encodeComplex z) (quadIdx 0 1))|
          ≤ |Real.exp (o 0) - cR.eval (encodeComplex z) (quadIdx 0 0)| +
              |Real.exp (o 1) - cR.eval (encodeComplex z) (quadIdx 0 1)| := abs_sub _ _
        _ ≤ δ / 4 + δ / 4 := add_le_add (hcoord 0) (hcoord 1)
        _ = δ / 2 := by ring
    have hw_im : |(w - c.eval z 0).im| ≤ δ / 2 := by
      have hsub : (w - c.eval z 0).im =
          (Real.exp (o 2) - cR.eval (encodeComplex z) (quadIdx 0 2)) -
            (Real.exp (o 3) - cR.eval (encodeComplex z) (quadIdx 0 3)) := by
        rw [hrec]
        simp only [w, signedLogComplex, decodeQuad, Complex.sub_im]
        ring
      rw [hsub]
      calc |(Real.exp (o 2) - cR.eval (encodeComplex z) (quadIdx 0 2)) -
              (Real.exp (o 3) - cR.eval (encodeComplex z) (quadIdx 0 3))|
          ≤ |Real.exp (o 2) - cR.eval (encodeComplex z) (quadIdx 0 2)| +
              |Real.exp (o 3) - cR.eval (encodeComplex z) (quadIdx 0 3)| := abs_sub _ _
        _ ≤ δ / 4 + δ / 4 := add_le_add (hcoord 2) (hcoord 3)
        _ = δ / 2 := by ring
    have hw_norm : ‖w - c.eval z 0‖ ≤ δ := by
      calc ‖w - c.eval z 0‖
          ≤ |(w - c.eval z 0).re| + |(w - c.eval z 0).im| := Complex.norm_le_abs_re_add_abs_im _
        _ ≤ δ / 2 + δ / 2 := add_le_add hw_re hw_im
        _ = δ := by ring
    have hw_re_ge : fMin' ≤ |w.re| := by
      have h1 : |(c.eval z 0).re| - |w.re| ≤ |w.re - (c.eval z 0).re| := by
        rw [abs_sub_comm]
        exact abs_sub_abs_le_abs_sub _ _
      have h2 : |w.re - (c.eval z 0).re| ≤ δ / 2 := by simpa only [Complex.sub_re] using hw_re
      have h3 := (hgap z hz).1
      dsimp [fMin']
      linarith
    have hw_im_ge : fMin' ≤ |w.im| := by
      have h1 : |(c.eval z 0).im| - |w.im| ≤ |w.im - (c.eval z 0).im| := by
        rw [abs_sub_comm]
        exact abs_sub_abs_le_abs_sub _ _
      have h2 : |w.im - (c.eval z 0).im| ≤ δ / 2 := by simpa only [Complex.sub_im] using hw_im
      have h3 := (hgap z hz).2
      dsimp [fMin']
      linarith
    have hread_err :
        ‖(net.eval xIn 0 : ℂ) + Complex.I * (net.eval xIn 1 : ℂ) - Complex.log w‖ ≤ ε / 2 := by
      change ‖(readout.eval o 0 : ℂ) + Complex.I * (readout.eval o 1 : ℂ) -
        Complex.log (signedLogComplex o)‖ ≤ ε / 2
      exact hread_approx o hw_re_ge hw_im_ge ho_bound
    have hlog_err : ‖Complex.log w - Complex.log (c.eval z 0)‖ ≤ ε / 2 :=
      hδ_log z hz w hw_norm
    calc ‖(net.eval xIn 0 : ℂ) + Complex.I * (net.eval xIn 1 : ℂ) - Complex.log (c.eval z 0)‖
        ≤ ‖(net.eval xIn 0 : ℂ) + Complex.I * (net.eval xIn 1 : ℂ) - Complex.log w‖ +
            ‖Complex.log w - Complex.log (c.eval z 0)‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ ε / 2 + ε / 2 := add_le_add hread_err hlog_err
      _ = ε := by ring

/-- **Theorem 1 of Sharir–Shashua–Carleo (2022) (self-contained form).**
Instantiates `complexAC_to_softplus_nqs_of_bound` with the canonical output bound
`B := splitComplexOutBound c fMin S`. -/
theorem complexAC_to_softplus_nqs {a : ℕ} (c : ArithCircuit ℂ a 1)
    (hne : c.HasNonemptySumInputs) (S : Finset (Fin a → ℂ)) {fMin ε : ℝ}
    (hfMin : 0 < fMin) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hgap : ∀ z ∈ S, fMin ≤ |(c.eval z 0).re| ∧ fMin ≤ |(c.eval z 0).im|) :
    let B := splitComplexOutBound c fMin S
    let Q := 24 * (1 + Real.log ((B + 1) / fMin)) / ε
    let L := Real.log (12 * Q) / Real.log 2 + 1
    ∃ (η : ℝ) (net : Layer (4 * a) 2),
      0 < η ∧
      net.IsSoftplus ∧
      (net.depth : ℝ) ≤
        ((3 * c.depth * Nat.clog 2 (4 * c.maxFanIn) : ℕ) : ℝ) +
          (10 * L ^ 2 + 6 * L + 5) ∧
      (net.numNeurons : ℝ) ≤
        ((116 * c.numEdges + 4 * c.numSumRows + 5 * c.numGates : ℕ) : ℝ) +
          (360 * L ^ 2 + 84 * L + 2 * (Real.log (96 / ε) / Real.sqrt (ε / 24)) + 24) ∧
      (net.numEdges : ℝ) ≤
        ((696 * c.numEdges + 24 * c.numSumRows + 30 * c.numGates : ℕ) : ℝ) +
          (5400 * L ^ 2 + 2580 * L + 24 * (Real.log (96 / ε) / Real.sqrt (ε / 24)) + 732) ∧
      ∀ z ∈ S,
        let g := net.eval (fun q => Real.log (encodeComplex z q + η))
        ‖(g 0 : ℂ) + Complex.I * (g 1 : ℂ) - Complex.log (c.eval z 0)‖ ≤ ε :=
  complexAC_to_softplus_nqs_of_bound c hne S hfMin (le_splitComplexOutBound c fMin S) hε hε1 hgap
    (fun _ hz r => splitComplex_eval_le_outBound c fMin S hz r)

/-- **Corollary 1 of Sharir–Shashua–Carleo (2022) (explicit component bound, with fidelity).**
Combines Theorem 1 with Claim 1 (`exp_log_inf_norm_fidelity_ge`) on any finite configuration
space `α`: the compiled pure softplus NQS achieves both uniform `ℓ∞` complex log-error `≤ ε`
and quantum state fidelity `≥ 1 - ε ^ 2`. -/
theorem complexAC_to_softplus_nqs_fidelity_of_bound {α : Type*} [Fintype α] [Nonempty α] {a : ℕ}
    (enc : α → (Fin a → ℂ)) (c : ArithCircuit ℂ a 1) (hne : c.HasNonemptySumInputs)
    {fMin B ε : ℝ} (hfMin : 0 < fMin) (hfB : fMin ≤ B) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hgap : ∀ s : α, fMin ≤ |(c.eval (enc s) 0).re| ∧ fMin ≤ |(c.eval (enc s) 0).im|)
    (hB : ∀ s : α, ∀ r : Fin 4,
      c.splitComplex.eval (encodeComplex (enc s)) (quadIdx 0 r) ≤ B) :
    let Q := 24 * (1 + Real.log ((B + 1) / fMin)) / ε
    let L := Real.log (12 * Q) / Real.log 2 + 1
    ∃ (η : ℝ) (net : Layer (4 * a) 2),
      0 < η ∧
      net.IsSoftplus ∧
      (net.depth : ℝ) ≤
        ((3 * c.depth * Nat.clog 2 (4 * c.maxFanIn) : ℕ) : ℝ) +
          (10 * L ^ 2 + 6 * L + 5) ∧
      (net.numNeurons : ℝ) ≤
        ((116 * c.numEdges + 4 * c.numSumRows + 5 * c.numGates : ℕ) : ℝ) +
          (360 * L ^ 2 + 84 * L + 2 * (Real.log (96 / ε) / Real.sqrt (ε / 24)) + 24) ∧
      (net.numEdges : ℝ) ≤
        ((696 * c.numEdges + 24 * c.numSumRows + 30 * c.numGates : ℕ) : ℝ) +
          (5400 * L ^ 2 + 2580 * L + 24 * (Real.log (96 / ε) / Real.sqrt (ε / 24)) + 732) ∧
      (∀ s : α,
        let g := net.eval (fun q => Real.log (encodeComplex (enc s) q + η))
        ‖(g 0 : ℂ) + Complex.I * (g 1 : ℂ) - Complex.log (c.eval (enc s) 0)‖ ≤ ε) ∧
      1 - ε ^ 2 ≤
        fidelity (fun s => c.eval (enc s) 0) (fun s =>
          let g := net.eval (fun q => Real.log (encodeComplex (enc s) q + η))
          Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))) := by
  classical
  let S : Finset (Fin a → ℂ) := Finset.univ.image enc
  have hgapS : ∀ z ∈ S, fMin ≤ |(c.eval z 0).re| ∧ fMin ≤ |(c.eval z 0).im| := by
    intro z hz
    rcases Finset.mem_image.mp hz with ⟨s, _, rfl⟩
    exact hgap s
  have hBS : ∀ z ∈ S, ∀ r : Fin 4,
      c.splitComplex.eval (encodeComplex z) (quadIdx 0 r) ≤ B := by
    intro z hz r
    rcases Finset.mem_image.mp hz with ⟨s, _, rfl⟩
    exact hB s r
  obtain ⟨η, net, hη, hsp, hdepth, hneurons, hedges, herr⟩ :=
    complexAC_to_softplus_nqs_of_bound c hne S hfMin hfB hε hε1 hgapS hBS
  have hs_err : ∀ s : α,
      ‖((net.eval (fun q => Real.log (encodeComplex (enc s) q + η)) 0 : ℂ) +
          Complex.I * (net.eval (fun q => Real.log (encodeComplex (enc s) q + η)) 1 : ℂ)) -
        Complex.log (c.eval (enc s) 0)‖ ≤ ε := fun s =>
    herr (enc s) (Finset.mem_image_of_mem enc (Finset.mem_univ s))
  refine ⟨η, net, hη, hsp, hdepth, hneurons, hedges, hs_err, ?_⟩
  have hψ_eq : (fun s : α => Complex.exp (Complex.log (c.eval (enc s) 0))) =
      fun s => c.eval (enc s) 0 := by
    funext s
    refine Complex.exp_log ?_
    intro h0
    have hre := (hgap s).1
    rw [h0, Complex.zero_re, abs_zero] at hre
    linarith
  simpa only [hψ_eq] using exp_log_inf_norm_fidelity_ge hε.le hs_err

/-- **Corollary 1 of Sharir–Shashua–Carleo (2022) (self-contained form with fidelity).**
Instantiates `complexAC_to_softplus_nqs_fidelity_of_bound` using the canonical component bound
`splitComplexOutBound c fMin (Finset.univ.image enc)`. -/
theorem complexAC_to_softplus_nqs_fidelity {α : Type*} [Fintype α] [Nonempty α] {a : ℕ}
    (enc : α → (Fin a → ℂ)) (c : ArithCircuit ℂ a 1) (hne : c.HasNonemptySumInputs)
    {fMin ε : ℝ} (hfMin : 0 < fMin) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hgap : ∀ s : α, fMin ≤ |(c.eval (enc s) 0).re| ∧ fMin ≤ |(c.eval (enc s) 0).im|) :
    let B := open Classical in splitComplexOutBound c fMin (Finset.univ.image enc)
    let Q := 24 * (1 + Real.log ((B + 1) / fMin)) / ε
    let L := Real.log (12 * Q) / Real.log 2 + 1
    ∃ (η : ℝ) (net : Layer (4 * a) 2),
      0 < η ∧
      net.IsSoftplus ∧
      (net.depth : ℝ) ≤
        ((3 * c.depth * Nat.clog 2 (4 * c.maxFanIn) : ℕ) : ℝ) +
          (10 * L ^ 2 + 6 * L + 5) ∧
      (net.numNeurons : ℝ) ≤
        ((116 * c.numEdges + 4 * c.numSumRows + 5 * c.numGates : ℕ) : ℝ) +
          (360 * L ^ 2 + 84 * L + 2 * (Real.log (96 / ε) / Real.sqrt (ε / 24)) + 24) ∧
      (net.numEdges : ℝ) ≤
        ((696 * c.numEdges + 24 * c.numSumRows + 30 * c.numGates : ℕ) : ℝ) +
          (5400 * L ^ 2 + 2580 * L + 24 * (Real.log (96 / ε) / Real.sqrt (ε / 24)) + 732) ∧
      (∀ s : α,
        let g := net.eval (fun q => Real.log (encodeComplex (enc s) q + η))
        ‖(g 0 : ℂ) + Complex.I * (g 1 : ℂ) - Complex.log (c.eval (enc s) 0)‖ ≤ ε) ∧
      1 - ε ^ 2 ≤
        fidelity (fun s => c.eval (enc s) 0) (fun s =>
          let g := net.eval (fun q => Real.log (encodeComplex (enc s) q + η))
          Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))) := by
  classical
  exact complexAC_to_softplus_nqs_fidelity_of_bound enc c hne hfMin
    (le_splitComplexOutBound c fMin (Finset.univ.image enc)) hε hε1 hgap
    (fun s r => splitComplex_eval_le_outBound c fMin (Finset.univ.image enc)
      (Finset.mem_image_of_mem enc (Finset.mem_univ s)) r)

/-! ## Part 3: Corollary 2 — Sequential & Logarithmic-Depth Parallel MPS Contractions -/

@[simp] private lemma castCircuit_numGates {K : Type} {a a' b b' : ℕ}
    (ha : a = a') (hb : b = b') (c : ArithCircuit K a b) :
    (ArithCircuit.castCircuit ha hb c).numGates = c.numGates := by
  subst ha; subst hb; rfl

/-- One-hot qubit indicator encoding of `v : Fin N → Fin 2` into `Fin (N * 2) → ℂ`:
wire `finProdFinEquiv (k, s)` receives `1` if `v k = s` and `0` otherwise. -/
def mpsOneHot {N : ℕ} (v : Fin N → Fin 2) : Fin (N * 2) → ℂ :=
  fun idx => if v (finProdFinEquiv.symm idx).1 = (finProdFinEquiv.symm idx).2 then 1 else 0

/-- Flatten a `χ × χ` complex matrix into `Fin (χ * χ) → ℂ` via `finProdFinEquiv`. -/
def matFlat {χ : ℕ} (M : Matrix (Fin χ) (Fin χ) ℂ) : Fin (χ * χ) → ℂ :=
  fun p => M (finProdFinEquiv.symm p).1 (finProdFinEquiv.symm p).2

/-- Ordered matrix chain product `A 0 (v 0) * A 1 (v 1) * ⋯ * A (m - 1) (v (m - 1))`. -/
def matChainProd {m χ : ℕ} (A : Fin m → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ)
    (v : Fin m → Fin 2) : Matrix (Fin χ) (Fin χ) ℂ :=
  (List.ofFn fun k : Fin m => A k (v k)).prod

private lemma matChainProd_zero {χ : ℕ} (A : Fin 0 → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ)
    (v : Fin 0 → Fin 2) :
    matChainProd A v = 1 := by
  simp [matChainProd]

private lemma matChainProd_one {χ : ℕ} (A : Fin 1 → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ)
    (v : Fin 1 → Fin 2) :
    matChainProd A v = A 0 (v 0) := by
  simp [matChainProd]

private lemma ofFn_add_split {α : Type*} {l r : ℕ} (f : Fin (l + r) → α) :
    List.ofFn f =
      List.ofFn (fun i : Fin l => f (Fin.castAdd r i)) ++
      List.ofFn (fun j : Fin r => f (Fin.natAdd l j)) := by
  refine List.ext_getElem (by simp) fun k hk1 hk2 => ?_
  have hklr : k < l + r := by simpa using hk1
  rw [List.getElem_ofFn, List.getElem_append]
  simp only [List.length_ofFn, List.getElem_ofFn]
  split_ifs with hkl
  · rfl
  · congr 1
    ext
    simp only [Fin.val_natAdd]
    omega

private lemma matChainProd_succ {m χ : ℕ}
    (A : Fin (m + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) (v : Fin (m + 1) → Fin 2) :
    matChainProd A v =
      matChainProd (fun i : Fin m => A i.castSucc) (fun i : Fin m => v i.castSucc) *
        A (Fin.last m) (v (Fin.last m)) := by
  unfold matChainProd
  rw [ofFn_add_split (l := m) (r := 1) (fun k : Fin (m + 1) => A k (v k)), List.prod_append]
  have hlast : Fin.natAdd m (0 : Fin 1) = Fin.last m := by ext; simp
  simp [hlast]
  rfl

private lemma matChainProd_cast {m n χ : ℕ} (h : m = n)
    (A : Fin n → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) (v : Fin n → Fin 2) :
    matChainProd (fun i : Fin m => A (Fin.cast h i)) (fun i : Fin m => v (Fin.cast h i)) =
      matChainProd A v := by
  subst h; rfl

private lemma matChainProd_split {l r χ : ℕ}
    (A : Fin (l + r) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) (v : Fin (l + r) → Fin 2) :
    matChainProd A v =
      matChainProd (fun i : Fin l => A (Fin.castAdd r i)) (fun i : Fin l => v (Fin.castAdd r i)) *
      matChainProd (fun j : Fin r => A (Fin.natAdd l j)) (fun j : Fin r => v (Fin.natAdd l j)) := by
  unfold matChainProd
  rw [ofFn_add_split (l := l) (r := r) (fun k : Fin (l + r) => A k (v k)), List.prod_append]

private lemma openMPS_prefixVec_eq_matChainProd {N χ : ℕ} (mps : OpenMPS N χ)
    (v : Fin N → Fin 2) :
    ∀ (k : ℕ) (hk : k ≤ N),
      mps.prefixVec v k hk =
        mps.leftVec ᵥ*
          matChainProd (fun i : Fin k => mps.tensors ⟨i.1, lt_of_lt_of_le i.2 hk⟩)
            (fun i : Fin k => v ⟨i.1, lt_of_lt_of_le i.2 hk⟩)
  | 0, _ => by
      simp [OpenMPS.prefixVec, matChainProd_zero]
  | k + 1, hk => by
      simp only [OpenMPS.prefixVec]
      rw [openMPS_prefixVec_eq_matChainProd mps v k (Nat.le_of_succ_le hk),
        matChainProd_succ, Matrix.vecMul_vecMul]
      rfl

private lemma openMPS_eval_eq_matChainProd {N χ : ℕ} (mps : OpenMPS N χ) (v : Fin N → Fin 2) :
    mps.eval v = dotProduct (mps.leftVec ᵥ* matChainProd mps.tensors v) mps.rightVec := by
  unfold OpenMPS.eval
  rw [openMPS_prefixVec_eq_matChainProd mps v N le_rfl]

/-! ### Reusable Matrix-Arithmetic Circuit Primitives -/

/-- Pure wire-routing weighted-sum circuit `x ↦ x ∘ f`. -/
def routeCircuit {a b : ℕ} (f : Fin b → Fin a) : ArithCircuit ℂ a b :=
  .wsum fun j i => if f j = i then 1 else 0

@[simp] private lemma routeCircuit_eval {a b : ℕ} (f : Fin b → Fin a)
    (x : Fin a → ℂ) (j : Fin b) :
    (routeCircuit f).eval x j = x (f j) := by
  simp [routeCircuit]

private lemma routeCircuit_row_card {a b : ℕ} (f : Fin b → Fin a) (j : Fin b) :
    (Finset.univ.filter fun i : Fin a => (if f j = i then (1 : ℂ) else 0) ≠ 0).card = 1 := by
  have hset : (Finset.univ.filter fun i : Fin a => (if f j = i then (1 : ℂ) else 0) ≠ 0) =
      {f j} := by
    ext i
    simp [eq_comm]
  rw [hset, Finset.card_singleton]

private lemma routeCircuit_depth {a b : ℕ} (f : Fin b → Fin a) : (routeCircuit f).depth = 1 := rfl

private lemma routeCircuit_numEdges {a b : ℕ} (f : Fin b → Fin a) :
    (routeCircuit f).numEdges = b := by
  classical
  change ∑ j : Fin b,
      (Finset.univ.filter fun i : Fin a => (if f j = i then (1 : ℂ) else 0) ≠ 0).card = b
  simp_rw [routeCircuit_row_card]
  simp

private lemma routeCircuit_maxFanIn {a b : ℕ} (f : Fin b → Fin a) :
    (routeCircuit f).maxFanIn = 1 := by
  classical
  change max 1 (Finset.univ.sup fun j : Fin b =>
    (Finset.univ.filter fun i : Fin a => (if f j = i then (1 : ℂ) else 0) ≠ 0).card) = 1
  have hle : (Finset.univ.sup fun j : Fin b =>
      (Finset.univ.filter fun i : Fin a => (if f j = i then (1 : ℂ) else 0) ≠ 0).card) ≤ 1 :=
    Finset.sup_le fun j _ => by rw [routeCircuit_row_card]
  exact max_eq_left hle

private lemma routeCircuit_numSumRows {a b : ℕ} (f : Fin b → Fin a) :
    (routeCircuit f).numSumRows = b := rfl

private lemma routeCircuit_numGates {a b : ℕ} (f : Fin b → Fin a) :
    (routeCircuit f).numGates = 1 := rfl

private lemma routeCircuit_hasNonemptySumInputs {a b : ℕ} (f : Fin b → Fin a) :
    (routeCircuit f).HasNonemptySumInputs := by
  rcases Nat.eq_zero_or_pos b with rfl | hb
  · exact Or.inl rfl
  · exact Or.inr (Nat.zero_lt_of_lt (f ⟨0, hb⟩).isLt)

/-- Parallel layer of `n` binary product gates computing
`j ↦ x (finProdFinEquiv (j, 0)) * x (finProdFinEquiv (j, 1))`. -/
def pairProdLayer : (n : ℕ) → ArithCircuit ℂ (n * 2) n
  | 0 => .identity
  | n + 1 =>
      ArithCircuit.castCircuit (by omega : n * 2 + 2 = (n + 1) * 2) rfl
        (.par (pairProdLayer n) (.prod (a := 2)))

private lemma pairProdLayer_eval :
    (n : ℕ) → (x : Fin (n * 2) → ℂ) → (j : Fin n) →
      (pairProdLayer n).eval x j =
        x (finProdFinEquiv (j, 0)) * x (finProdFinEquiv (j, 1))
  | 0, _, j => j.elim0
  | n + 1, x, j => by
      refine Fin.lastCases ?_ (fun i => ?_) j
      · change (ArithCircuit.castCircuit (by omega : n * 2 + 2 = (n + 1) * 2) rfl
          (.par (pairProdLayer n) (.prod (a := 2)))).eval x (Fin.natAdd n 0) = _
        rw [ArithCircuit.castCircuit_eval, ArithCircuit.eval_par, Fin.cast_refl, id_eq,
          Fin.append_right, ArithCircuit.eval_prod, Fin.prod_univ_two]
        congr 1 <;> (congr 1; ext; simp [finProdFinEquiv]; omega)
      · change (ArithCircuit.castCircuit (by omega : n * 2 + 2 = (n + 1) * 2) rfl
          (.par (pairProdLayer n) (.prod (a := 2)))).eval x (Fin.castAdd 1 i) = _
        rw [ArithCircuit.castCircuit_eval, ArithCircuit.eval_par, Fin.cast_refl, id_eq,
          Fin.append_left, pairProdLayer_eval n]
        rfl

private lemma pairProdLayer_depth_le (n : ℕ) : (pairProdLayer n).depth ≤ 1 := by
  induction n with
  | zero => exact Nat.zero_le _
  | succ n ih =>
    rw [pairProdLayer, ArithCircuit.castCircuit_depth]
    exact max_le ih le_rfl

private lemma pairProdLayer_numEdges (n : ℕ) : (pairProdLayer n).numEdges = 2 * n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [pairProdLayer, ArithCircuit.castCircuit_numEdges]
    change (pairProdLayer n).numEdges + 2 = 2 * (n + 1)
    omega

private lemma pairProdLayer_maxFanIn_le (n : ℕ) : (pairProdLayer n).maxFanIn ≤ 2 := by
  induction n with
  | zero => decide
  | succ n ih =>
    rw [pairProdLayer, ArithCircuit.castCircuit_maxFanIn]
    exact max_le ih (by decide)

private lemma pairProdLayer_numSumRows (n : ℕ) : (pairProdLayer n).numSumRows = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [pairProdLayer, ArithCircuit.castCircuit_numSumRows]
    change (pairProdLayer n).numSumRows + 0 = 0
    omega

private lemma pairProdLayer_numGates (n : ℕ) : (pairProdLayer n).numGates = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [pairProdLayer, castCircuit_numGates]
    change (pairProdLayer n).numGates + 1 = n + 1
    omega

private lemma pairProdLayer_hasNonemptySumInputs (n : ℕ) :
    (pairProdLayer n).HasNonemptySumInputs := by
  induction n with
  | zero => trivial
  | succ n ih =>
    rw [pairProdLayer, ArithCircuit.castCircuit_hasNonemptySumInputs]
    exact ⟨ih, trivial⟩

/-- Site-tensor lookup circuit `ArithCircuit ℂ 2 (χ * χ)` mapping the one-hot indicator of spin
`s : Fin 2` to the flattened transfer matrix `matFlat (A s)`. -/
def siteMatCircuit {χ : ℕ} (A : Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) :
    ArithCircuit ℂ 2 (χ * χ) :=
  .wsum fun idx s => A s (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm idx).2

lemma siteMatCircuit_eval {χ : ℕ} (A : Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) (s : Fin 2) :
    (siteMatCircuit A).eval (fun t => if s = t then 1 else 0) = matFlat (A s) := by
  funext idx
  simp [siteMatCircuit, matFlat]

lemma siteMatCircuit_depth {χ : ℕ} (A : Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) :
    (siteMatCircuit A).depth = 1 := rfl

lemma siteMatCircuit_numEdges_le {χ : ℕ} (A : Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) :
    (siteMatCircuit A).numEdges ≤ 2 * χ ^ 2 := by
  classical
  change ∑ idx : Fin (χ * χ), (Finset.univ.filter fun s : Fin 2 =>
      A s (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm idx).2 ≠ 0).card ≤ 2 * χ ^ 2
  calc ∑ idx : Fin (χ * χ), (Finset.univ.filter fun s : Fin 2 =>
          A s (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm idx).2 ≠ 0).card
      ≤ ∑ _idx : Fin (χ * χ), 2 :=
        Finset.sum_le_sum fun _ _ => (Finset.card_le_univ _).trans (by simp)
    _ = 2 * χ ^ 2 := by simp [sq, mul_comm]

lemma siteMatCircuit_maxFanIn_le {χ : ℕ} (A : Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) :
    (siteMatCircuit A).maxFanIn ≤ 2 := by
  classical
  change max 1 (Finset.univ.sup fun idx : Fin (χ * χ) =>
    (Finset.univ.filter fun s : Fin 2 =>
      A s (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm idx).2 ≠ 0).card) ≤ 2
  refine max_le (by omega) (Finset.sup_le fun _ _ => ?_)
  exact (Finset.card_le_univ _).trans (by simp)

lemma siteMatCircuit_numSumRows {χ : ℕ} (A : Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) :
    (siteMatCircuit A).numSumRows = χ ^ 2 := by
  change χ * χ = χ ^ 2
  ring

lemma siteMatCircuit_numGates {χ : ℕ} (A : Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) :
    (siteMatCircuit A).numGates = 1 := rfl

lemma siteMatCircuit_hasNonemptySumInputs {χ : ℕ} (A : Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) :
    (siteMatCircuit A).HasNonemptySumInputs :=
  Or.inr (by omega)

/-- Vector-matrix multiplication circuit `ArithCircuit ℂ (χ + χ * χ) χ` mapping
`Fin.append u (matFlat M)` to `u ᵥ* M` in depth `≤ 3`, `5 * χ ^ 2` edges, and fan-in
`≤ max 2 χ`. -/
def vecMatMulCircuit (χ : ℕ) : ArithCircuit ℂ (χ + χ * χ) χ :=
  .seq
    (.seq
      (routeCircuit fun p : Fin ((χ * χ) * 2) =>
        let ij := (finProdFinEquiv.symm p).1
        if (finProdFinEquiv.symm p).2 = 0 then
          Fin.castAdd (χ * χ) (finProdFinEquiv.symm ij).1
        else
          Fin.natAdd χ ij)
      (pairProdLayer (χ * χ)))
    (.wsum fun (j : Fin χ) (ij : Fin (χ * χ)) =>
      if (finProdFinEquiv.symm ij).2 = j then 1 else 0)

theorem vecMatMulCircuit_eval (χ : ℕ) (u : Fin χ → ℂ) (M : Matrix (Fin χ) (Fin χ) ℂ) :
    (vecMatMulCircuit χ).eval (Fin.append u (matFlat M)) = u ᵥ* M := by
  funext j
  simp only [vecMatMulCircuit, ArithCircuit.eval_seq, ArithCircuit.eval_wsum]
  have hprod : ∀ ij : Fin (χ * χ),
      (pairProdLayer (χ * χ)).eval
        ((routeCircuit fun p : Fin ((χ * χ) * 2) =>
          let ij' := (finProdFinEquiv.symm p).1
          if (finProdFinEquiv.symm p).2 = 0 then
            Fin.castAdd (χ * χ) (finProdFinEquiv.symm ij').1
          else Fin.natAdd χ ij').eval (Fin.append u (matFlat M))) ij =
        u (finProdFinEquiv.symm ij).1 *
          M (finProdFinEquiv.symm ij).1 (finProdFinEquiv.symm ij).2 := by
    intro ij
    rw [pairProdLayer_eval, routeCircuit_eval, routeCircuit_eval]
    simp [matFlat]
  simp_rw [hprod]
  rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
  simp only [Equiv.symm_apply_apply]
  change ∑ i : Fin χ, ∑ j' : Fin χ, (if j' = j then (1 : ℂ) else 0) * (u i * M i j') =
    (u ᵥ* M) j
  simp only [Matrix.vecMul, dotProduct]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp

private lemma vecMatMulCircuit_sum_row_card (χ : ℕ) (j : Fin χ) :
    (Finset.univ.filter fun ij : Fin (χ * χ) =>
      (if (finProdFinEquiv.symm ij).2 = j then (1 : ℂ) else 0) ≠ 0).card = χ := by
  have hset : (Finset.univ.filter fun ij : Fin (χ * χ) =>
      (if (finProdFinEquiv.symm ij).2 = j then (1 : ℂ) else 0) ≠ 0) =
      Finset.univ.image (fun i : Fin χ => finProdFinEquiv (i, j)) := by
    ext ij
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, ne_eq, ite_eq_right_iff,
      one_ne_zero, imp_false, not_not, Finset.mem_image]
    constructor
    · intro h
      refine ⟨(finProdFinEquiv.symm ij).1, ?_⟩
      rw [← h, Prod.mk.eta, Equiv.apply_symm_apply]
    · rintro ⟨i, rfl⟩
      simp
  rw [hset, Finset.card_image_of_injective]
  · simp
  · intro i₁ i₂ h
    exact congrArg Prod.fst (finProdFinEquiv.injective h)

lemma vecMatMulCircuit_depth_le (χ : ℕ) : (vecMatMulCircuit χ).depth ≤ 3 := by
  change (1 + (pairProdLayer (χ * χ)).depth) + 1 ≤ 3
  have h := pairProdLayer_depth_le (χ * χ)
  omega

lemma vecMatMulCircuit_numEdges (χ : ℕ) : (vecMatMulCircuit χ).numEdges = 5 * χ ^ 2 := by
  classical
  change (routeCircuit _).numEdges + (pairProdLayer (χ * χ)).numEdges +
    ∑ j : Fin χ, (Finset.univ.filter fun ij : Fin (χ * χ) =>
      (if (finProdFinEquiv.symm ij).2 = j then (1 : ℂ) else 0) ≠ 0).card = 5 * χ ^ 2
  rw [routeCircuit_numEdges, pairProdLayer_numEdges]
  simp only [vecMatMulCircuit_sum_row_card, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    smul_eq_mul]
  ring

lemma vecMatMulCircuit_maxFanIn_le (χ : ℕ) : (vecMatMulCircuit χ).maxFanIn ≤ max 2 χ := by
  classical
  refine max_le (max_le ?_ ?_) ?_
  · rw [routeCircuit_maxFanIn]
    exact le_trans (by decide) (le_max_left 2 χ)
  · exact (pairProdLayer_maxFanIn_le _).trans (le_max_left 2 χ)
  · change max 1 (Finset.univ.sup fun j : Fin χ =>
      (Finset.univ.filter fun ij : Fin (χ * χ) =>
        (if (finProdFinEquiv.symm ij).2 = j then (1 : ℂ) else 0) ≠ 0).card) ≤ max 2 χ
    refine max_le (le_trans (by omega) (le_max_left 2 χ)) (Finset.sup_le fun j _ => ?_)
    rw [vecMatMulCircuit_sum_row_card]
    exact le_max_right 2 χ

lemma vecMatMulCircuit_numSumRows (χ : ℕ) :
    (vecMatMulCircuit χ).numSumRows = 2 * χ ^ 2 + χ := by
  change (χ * χ) * 2 + (pairProdLayer (χ * χ)).numSumRows + χ = 2 * χ ^ 2 + χ
  rw [pairProdLayer_numSumRows]
  ring

lemma vecMatMulCircuit_numGates (χ : ℕ) : (vecMatMulCircuit χ).numGates = χ ^ 2 + 2 := by
  change 1 + (pairProdLayer (χ * χ)).numGates + 1 = χ ^ 2 + 2
  rw [pairProdLayer_numGates]
  ring

lemma vecMatMulCircuit_hasNonemptySumInputs (χ : ℕ) :
    (vecMatMulCircuit χ).HasNonemptySumInputs := by
  refine ⟨⟨routeCircuit_hasNonemptySumInputs _, pairProdLayer_hasNonemptySumInputs _⟩, ?_⟩
  rcases Nat.eq_zero_or_pos χ with rfl | hχ
  · exact Or.inl rfl
  · exact Or.inr (Nat.mul_pos hχ hχ)

/-- Matrix-matrix multiplication circuit `ArithCircuit ℂ (χ * χ + χ * χ) (χ * χ)` mapping
`Fin.append (matFlat A) (matFlat B)` to `matFlat (A * B)` in depth `≤ 3`, `5 * χ ^ 3` edges,
and fan-in `≤ max 2 χ`. -/
def matMatMulCircuit (χ : ℕ) : ArithCircuit ℂ (χ * χ + χ * χ) (χ * χ) :=
  .seq
    (.seq
      (routeCircuit fun p : Fin ((χ * χ * χ) * 2) =>
        let ijk := (finProdFinEquiv.symm p).1
        let ij := (finProdFinEquiv.symm ijk).1
        let k := (finProdFinEquiv.symm ijk).2
        let i := (finProdFinEquiv.symm ij).1
        let j := (finProdFinEquiv.symm ij).2
        if (finProdFinEquiv.symm p).2 = 0 then
          Fin.castAdd (χ * χ) (finProdFinEquiv (i, k))
        else
          Fin.natAdd (χ * χ) (finProdFinEquiv (k, j)))
      (pairProdLayer (χ * χ * χ)))
    (.wsum fun (ij : Fin (χ * χ)) (ijk : Fin (χ * χ * χ)) =>
      if (finProdFinEquiv.symm ijk).1 = ij then 1 else 0)

theorem matMatMulCircuit_eval (χ : ℕ) (A B : Matrix (Fin χ) (Fin χ) ℂ) :
    (matMatMulCircuit χ).eval (Fin.append (matFlat A) (matFlat B)) = matFlat (A * B) := by
  funext ij
  simp only [matMatMulCircuit, ArithCircuit.eval_seq, ArithCircuit.eval_wsum]
  have hprod : ∀ ijk : Fin (χ * χ * χ),
      (pairProdLayer (χ * χ * χ)).eval
        ((routeCircuit fun p : Fin ((χ * χ * χ) * 2) =>
          let ijk' := (finProdFinEquiv.symm p).1
          let ij' := (finProdFinEquiv.symm ijk').1
          let k' := (finProdFinEquiv.symm ijk').2
          let i' := (finProdFinEquiv.symm ij').1
          let j' := (finProdFinEquiv.symm ij').2
          if (finProdFinEquiv.symm p).2 = 0 then
            Fin.castAdd (χ * χ) (finProdFinEquiv (i', k'))
          else Fin.natAdd (χ * χ) (finProdFinEquiv (k', j'))).eval
            (Fin.append (matFlat A) (matFlat B))) ijk =
        A (finProdFinEquiv.symm (finProdFinEquiv.symm ijk).1).1 (finProdFinEquiv.symm ijk).2 *
        B (finProdFinEquiv.symm ijk).2 (finProdFinEquiv.symm (finProdFinEquiv.symm ijk).1).2 := by
    intro ijk
    rw [pairProdLayer_eval, routeCircuit_eval, routeCircuit_eval]
    simp only [Equiv.symm_apply_apply, ↓reduceIte, Fin.one_eq_zero_iff, Nat.reduceEqDiff,
      Fin.append_left, Fin.append_right, matFlat]
  simp_rw [hprod]
  rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
  simp only [Equiv.symm_apply_apply]
  rw [Finset.sum_eq_single ij]
  · simp [matFlat, Matrix.mul_apply]
  · intro ij' _ hij'
    simp [hij']
  · intro h
    exact absurd (Finset.mem_univ ij) h

private lemma matMatMulCircuit_sum_row_card (χ : ℕ) (ij : Fin (χ * χ)) :
    (Finset.univ.filter fun ijk : Fin (χ * χ * χ) =>
      (if (finProdFinEquiv.symm ijk).1 = ij then (1 : ℂ) else 0) ≠ 0).card = χ := by
  have hset : (Finset.univ.filter fun ijk : Fin (χ * χ * χ) =>
      (if (finProdFinEquiv.symm ijk).1 = ij then (1 : ℂ) else 0) ≠ 0) =
      Finset.univ.image (fun k : Fin χ => finProdFinEquiv (ij, k)) := by
    ext ijk
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, ne_eq, ite_eq_right_iff,
      one_ne_zero, imp_false, not_not, Finset.mem_image]
    constructor
    · intro h
      refine ⟨(finProdFinEquiv.symm ijk).2, ?_⟩
      rw [← h, Prod.mk.eta, Equiv.apply_symm_apply]
    · rintro ⟨k, rfl⟩
      simp
  rw [hset, Finset.card_image_of_injective]
  · simp
  · intro k₁ k₂ h
    exact congrArg Prod.snd (finProdFinEquiv.injective h)

lemma matMatMulCircuit_depth_le (χ : ℕ) : (matMatMulCircuit χ).depth ≤ 3 := by
  change (1 + (pairProdLayer (χ * χ * χ)).depth) + 1 ≤ 3
  have h := pairProdLayer_depth_le (χ * χ * χ)
  omega

lemma matMatMulCircuit_numEdges (χ : ℕ) : (matMatMulCircuit χ).numEdges = 5 * χ ^ 3 := by
  classical
  change (routeCircuit _).numEdges + (pairProdLayer (χ * χ * χ)).numEdges +
    ∑ ij : Fin (χ * χ), (Finset.univ.filter fun ijk : Fin (χ * χ * χ) =>
      (if (finProdFinEquiv.symm ijk).1 = ij then (1 : ℂ) else 0) ≠ 0).card = 5 * χ ^ 3
  rw [routeCircuit_numEdges, pairProdLayer_numEdges]
  simp only [matMatMulCircuit_sum_row_card, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    smul_eq_mul]
  ring

lemma matMatMulCircuit_maxFanIn_le (χ : ℕ) : (matMatMulCircuit χ).maxFanIn ≤ max 2 χ := by
  classical
  refine max_le (max_le ?_ ?_) ?_
  · rw [routeCircuit_maxFanIn]
    exact le_trans (by decide) (le_max_left 2 χ)
  · exact (pairProdLayer_maxFanIn_le _).trans (le_max_left 2 χ)
  · change max 1 (Finset.univ.sup fun ij : Fin (χ * χ) =>
      (Finset.univ.filter fun ijk : Fin (χ * χ * χ) =>
        (if (finProdFinEquiv.symm ijk).1 = ij then (1 : ℂ) else 0) ≠ 0).card) ≤ max 2 χ
    refine max_le (le_trans (by omega) (le_max_left 2 χ)) (Finset.sup_le fun ij _ => ?_)
    rw [matMatMulCircuit_sum_row_card]
    exact le_max_right 2 χ

lemma matMatMulCircuit_numSumRows (χ : ℕ) :
    (matMatMulCircuit χ).numSumRows = 2 * χ ^ 3 + χ ^ 2 := by
  change (χ * χ * χ) * 2 + (pairProdLayer (χ * χ * χ)).numSumRows + χ * χ = 2 * χ ^ 3 + χ ^ 2
  rw [pairProdLayer_numSumRows]
  ring

lemma matMatMulCircuit_numGates (χ : ℕ) : (matMatMulCircuit χ).numGates = χ ^ 3 + 2 := by
  change 1 + (pairProdLayer (χ * χ * χ)).numGates + 1 = χ ^ 3 + 2
  rw [pairProdLayer_numGates]
  ring

lemma matMatMulCircuit_hasNonemptySumInputs (χ : ℕ) :
    (matMatMulCircuit χ).HasNonemptySumInputs := by
  refine ⟨⟨routeCircuit_hasNonemptySumInputs _, pairProdLayer_hasNonemptySumInputs _⟩, ?_⟩
  rcases Nat.eq_zero_or_pos χ with rfl | hχ
  · exact Or.inl rfl
  · exact Or.inr (Nat.mul_pos (Nat.mul_pos hχ hχ) hχ)

/-! ### Sequential MPS Contraction Circuit -/

/-- Recursive sequential left-to-right MPS prefix contraction over `k + 1` sites. -/
def mpsSeqPrefixCircuit {χ : ℕ} (leftVec : Fin χ → ℂ) :
    {k : ℕ} → (Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) →
      ArithCircuit ℂ ((k + 1) * 2) χ
  | 0, A =>
      .wsum fun j p => (leftVec ᵥ* A 0 (finProdFinEquiv.symm p).2) j
  | k + 1, A =>
      ArithCircuit.castCircuit (by omega : (k + 1) * 2 + 2 = (k + 2) * 2) rfl
        (.seq
          (.par (mpsSeqPrefixCircuit leftVec fun i : Fin (k + 1) => A i.castSucc)
            (siteMatCircuit (A (Fin.last (k + 1)))))
          (vecMatMulCircuit χ))

private lemma mpsOneHot_split_left {l r : ℕ} (v : Fin (l + r) → Fin 2)
    (h : l * 2 + r * 2 = (l + r) * 2) (p : Fin (l * 2)) :
    mpsOneHot v (Fin.cast h (Fin.castAdd (r * 2) p)) =
      mpsOneHot (fun i : Fin l => v (Fin.castAdd r i)) p := by
  unfold mpsOneHot
  have h1 : (finProdFinEquiv.symm (Fin.cast h (Fin.castAdd (r * 2) p))).1 =
      Fin.castAdd r (finProdFinEquiv.symm p).1 := by
    ext
    simp [finProdFinEquiv]
  have h2 : (finProdFinEquiv.symm (Fin.cast h (Fin.castAdd (r * 2) p))).2 =
      (finProdFinEquiv.symm p).2 := by
    ext
    simp [finProdFinEquiv]
  rw [h1, h2]

private lemma mpsOneHot_split_right {l r : ℕ} (v : Fin (l + r) → Fin 2)
    (h : l * 2 + r * 2 = (l + r) * 2) (p : Fin (r * 2)) :
    mpsOneHot v (Fin.cast h (Fin.natAdd (l * 2) p)) =
      mpsOneHot (fun j : Fin r => v (Fin.natAdd l j)) p := by
  unfold mpsOneHot
  have h1 : (finProdFinEquiv.symm (Fin.cast h (Fin.natAdd (l * 2) p))).1 =
      Fin.natAdd l (finProdFinEquiv.symm p).1 := by
    ext
    simp only [finProdFinEquiv, Equiv.coe_fn_symm_mk, Fin.divNat, Fin.val_cast, Fin.val_natAdd]
    omega
  have h2 : (finProdFinEquiv.symm (Fin.cast h (Fin.natAdd (l * 2) p))).2 =
      (finProdFinEquiv.symm p).2 := by
    ext
    simp only [finProdFinEquiv, Equiv.coe_fn_symm_mk, Fin.modNat, Fin.val_cast, Fin.val_natAdd]
    omega
  rw [h1, h2]

private lemma mpsSeqPrefixCircuit_eval {χ : ℕ} (leftVec : Fin χ → ℂ) :
    {k : ℕ} → (A : Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) → (v : Fin (k + 1) → Fin 2) →
      (mpsSeqPrefixCircuit leftVec A).eval (mpsOneHot v) = leftVec ᵥ* matChainProd A v
  | 0, A, v => by
      funext j
      rw [matChainProd_one]
      simp only [mpsSeqPrefixCircuit, ArithCircuit.eval_wsum, mpsOneHot]
      rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
      simp only [Equiv.symm_apply_apply]
      simp
  | k + 1, A, v => by
      have h2 : (k + 1) * 2 + 2 = (k + 2) * 2 := by omega
      have hL : (fun p : Fin ((k + 1) * 2) => mpsOneHot v (Fin.cast h2 (Fin.castAdd 2 p))) =
          mpsOneHot (fun i : Fin (k + 1) => v i.castSucc) := by
        funext p
        exact mpsOneHot_split_left (l := k + 1) (r := 1) v h2 p
      have hR : (fun s : Fin 2 => mpsOneHot v (Fin.cast h2 (Fin.natAdd ((k + 1) * 2) s))) =
          fun s : Fin 2 => if v (Fin.last (k + 1)) = s then 1 else 0 := by
        funext s
        unfold mpsOneHot
        have h1 : (finProdFinEquiv.symm (Fin.cast h2 (Fin.natAdd ((k + 1) * 2) s))).1 =
            Fin.last (k + 1) := by
          ext
          simp only [finProdFinEquiv, Equiv.coe_fn_symm_mk, Fin.divNat, Fin.val_cast,
            Fin.val_natAdd, Fin.val_last]
          omega
        have h2s : (finProdFinEquiv.symm (Fin.cast h2 (Fin.natAdd ((k + 1) * 2) s))).2 = s := by
          ext
          simp only [finProdFinEquiv, Equiv.coe_fn_symm_mk, Fin.modNat, Fin.val_cast,
            Fin.val_natAdd]
          omega
        rw [h1, h2s]
      have hstep : (mpsSeqPrefixCircuit leftVec A).eval (mpsOneHot v) =
          (vecMatMulCircuit χ).eval
            (Fin.append
              ((mpsSeqPrefixCircuit leftVec fun i : Fin (k + 1) => A i.castSucc).eval
                (mpsOneHot fun i : Fin (k + 1) => v i.castSucc))
              ((siteMatCircuit (A (Fin.last (k + 1)))).eval
                fun s : Fin 2 => if v (Fin.last (k + 1)) = s then 1 else 0)) := by
        funext j
        rw [mpsSeqPrefixCircuit, ArithCircuit.castCircuit_eval, ArithCircuit.eval_seq,
          ArithCircuit.eval_par, Fin.cast_refl, id_eq, hL, hR]
      rw [hstep,
        mpsSeqPrefixCircuit_eval leftVec (fun i : Fin (k + 1) => A i.castSucc)
          (fun i : Fin (k + 1) => v i.castSucc),
        siteMatCircuit_eval, vecMatMulCircuit_eval, Matrix.vecMul_vecMul, ← matChainProd_succ]

private lemma mpsSeqPrefixCircuit_depth_le {χ : ℕ} (leftVec : Fin χ → ℂ) :
    {k : ℕ} → (A : Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) →
      (mpsSeqPrefixCircuit leftVec A).depth ≤ 3 * k + 1
  | 0, _ => le_rfl
  | k + 1, A => by
      rw [mpsSeqPrefixCircuit, ArithCircuit.castCircuit_depth]
      have ih := mpsSeqPrefixCircuit_depth_le leftVec (fun i : Fin (k + 1) => A i.castSucc)
      have hv := vecMatMulCircuit_depth_le χ
      change max _ (siteMatCircuit _).depth + (vecMatMulCircuit χ).depth ≤ 3 * (k + 1) + 1
      rw [siteMatCircuit_depth]
      omega

private lemma mpsSeqPrefixCircuit_numEdges_le {χ : ℕ} (leftVec : Fin χ → ℂ) :
    {k : ℕ} → (A : Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) →
      (mpsSeqPrefixCircuit leftVec A).numEdges ≤ 7 * k * χ ^ 2 + 2 * χ
  | 0, A => by
      classical
      change ∑ j : Fin χ, (Finset.univ.filter fun p : Fin (1 * 2) =>
          (leftVec ᵥ* A 0 (finProdFinEquiv.symm p).2) j ≠ 0).card ≤ 7 * 0 * χ ^ 2 + 2 * χ
      calc ∑ j : Fin χ, (Finset.univ.filter fun p : Fin (1 * 2) =>
              (leftVec ᵥ* A 0 (finProdFinEquiv.symm p).2) j ≠ 0).card
          ≤ ∑ _j : Fin χ, 2 :=
            Finset.sum_le_sum fun _ _ => (Finset.card_le_univ _).trans (by simp)
        _ = 7 * 0 * χ ^ 2 + 2 * χ := by simp [mul_comm]
  | k + 1, A => by
      rw [mpsSeqPrefixCircuit, ArithCircuit.castCircuit_numEdges]
      have ih := mpsSeqPrefixCircuit_numEdges_le leftVec (fun i : Fin (k + 1) => A i.castSucc)
      have hs := siteMatCircuit_numEdges_le (A (Fin.last (k + 1)))
      have hv := vecMatMulCircuit_numEdges χ
      change ((mpsSeqPrefixCircuit leftVec _).numEdges + (siteMatCircuit _).numEdges) +
        (vecMatMulCircuit χ).numEdges ≤ 7 * (k + 1) * χ ^ 2 + 2 * χ
      nlinarith

private lemma mpsSeqPrefixCircuit_maxFanIn_le {χ : ℕ} (leftVec : Fin χ → ℂ) :
    {k : ℕ} → (A : Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) →
      (mpsSeqPrefixCircuit leftVec A).maxFanIn ≤ max 2 χ
  | 0, A => by
      classical
      change max 1 (Finset.univ.sup fun j : Fin χ =>
        (Finset.univ.filter fun p : Fin (1 * 2) =>
          (leftVec ᵥ* A 0 (finProdFinEquiv.symm p).2) j ≠ 0).card) ≤ max 2 χ
      refine max_le (le_trans (by omega) (le_max_left 2 χ)) (Finset.sup_le fun _ _ => ?_)
      exact ((Finset.card_le_univ _).trans (by simp)).trans (le_max_left 2 χ)
  | k + 1, A => by
      rw [mpsSeqPrefixCircuit, ArithCircuit.castCircuit_maxFanIn]
      refine max_le (max_le (mpsSeqPrefixCircuit_maxFanIn_le leftVec _)
        ((siteMatCircuit_maxFanIn_le _).trans (le_max_left 2 χ)))
        (vecMatMulCircuit_maxFanIn_le χ)

private lemma mpsSeqPrefixCircuit_numSumRows {χ : ℕ} (leftVec : Fin χ → ℂ) :
    {k : ℕ} → (A : Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) →
      (mpsSeqPrefixCircuit leftVec A).numSumRows = 3 * k * χ ^ 2 + (k + 1) * χ
  | 0, _ => by simp [mpsSeqPrefixCircuit, ArithCircuit.numSumRows]
  | k + 1, A => by
      rw [mpsSeqPrefixCircuit, ArithCircuit.castCircuit_numSumRows]
      change ((mpsSeqPrefixCircuit leftVec _).numSumRows + (siteMatCircuit _).numSumRows) +
        (vecMatMulCircuit χ).numSumRows = _
      rw [mpsSeqPrefixCircuit_numSumRows leftVec, siteMatCircuit_numSumRows,
        vecMatMulCircuit_numSumRows]
      ring

private lemma mpsSeqPrefixCircuit_numGates {χ : ℕ} (leftVec : Fin χ → ℂ) :
    {k : ℕ} → (A : Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) →
      (mpsSeqPrefixCircuit leftVec A).numGates = k * (χ ^ 2 + 3) + 1
  | 0, _ => by simp [mpsSeqPrefixCircuit, ArithCircuit.numGates]
  | k + 1, A => by
      rw [mpsSeqPrefixCircuit, castCircuit_numGates]
      change ((mpsSeqPrefixCircuit leftVec _).numGates + (siteMatCircuit _).numGates) +
        (vecMatMulCircuit χ).numGates = _
      rw [mpsSeqPrefixCircuit_numGates leftVec, siteMatCircuit_numGates, vecMatMulCircuit_numGates]
      ring

private lemma mpsSeqPrefixCircuit_hasNonemptySumInputs {χ : ℕ} (leftVec : Fin χ → ℂ) :
    {k : ℕ} → (A : Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) →
      (mpsSeqPrefixCircuit leftVec A).HasNonemptySumInputs
  | 0, _ => Or.inr (by omega)
  | k + 1, _ => by
      rw [mpsSeqPrefixCircuit, ArithCircuit.castCircuit_hasNonemptySumInputs]
      exact ⟨⟨mpsSeqPrefixCircuit_hasNonemptySumInputs leftVec _,
        siteMatCircuit_hasNonemptySumInputs _⟩, vecMatMulCircuit_hasNonemptySumInputs χ⟩

/-- Right-boundary inner-product layer `u ↦ dotProduct u rightVec`. -/
def rightContractCircuit {χ : ℕ} (rightVec : Fin χ → ℂ) : ArithCircuit ℂ χ 1 :=
  .wsum fun _ j => rightVec j

private lemma rightContractCircuit_eval {χ : ℕ} (rightVec u : Fin χ → ℂ) :
    (rightContractCircuit rightVec).eval u 0 = dotProduct u rightVec := by
  simp only [rightContractCircuit, ArithCircuit.eval_wsum, dotProduct]
  refine Finset.sum_congr rfl fun j _ => mul_comm _ _

private lemma rightContractCircuit_numEdges_le {χ : ℕ} (rightVec : Fin χ → ℂ) :
    (rightContractCircuit rightVec).numEdges ≤ χ := by
  classical
  change ∑ _ : Fin 1, (Finset.univ.filter fun j : Fin χ => rightVec j ≠ 0).card ≤ χ
  simp only [Fin.sum_univ_one]
  exact (Finset.card_le_univ _).trans (by simp)

private lemma rightContractCircuit_maxFanIn_le {χ : ℕ} (rightVec : Fin χ → ℂ) :
    (rightContractCircuit rightVec).maxFanIn ≤ max 2 χ := by
  classical
  change max 1 (Finset.univ.sup fun _ : Fin 1 =>
    (Finset.univ.filter fun j : Fin χ => rightVec j ≠ 0).card) ≤ max 2 χ
  refine max_le (le_trans (by omega) (le_max_left 2 χ)) (Finset.sup_le fun _ _ => ?_)
  exact ((Finset.card_le_univ _).trans (by simp)).trans (le_max_right 2 χ)

/-- **Sequential MPS contraction arithmetic circuit** for an open-boundary MPS on `N ≥ 1`
qubits of bond dimension `χ ≥ 1`: evaluates `mps.eval v` identically on `mpsOneHot v`, with
depth `≤ 3 * N`, at most `7 * N * χ ^ 2` edges, and fan-in `≤ max 2 χ`. -/
def mpsSeqCircuit {N χ : ℕ} (hN : 1 ≤ N) (mps : OpenMPS N χ) : ArithCircuit ℂ (N * 2) 1 :=
  have hpred : (N - 1 + 1) * 2 = N * 2 := by omega
  .seq
    (ArithCircuit.castCircuit hpred rfl
      (mpsSeqPrefixCircuit mps.leftVec fun i : Fin (N - 1 + 1) =>
        mps.tensors (Fin.cast (Nat.sub_add_cancel hN) i)))
    (rightContractCircuit mps.rightVec)

theorem mpsSeqCircuit_eval {N χ : ℕ} (hN : 1 ≤ N) (mps : OpenMPS N χ) (v : Fin N → Fin 2) :
    (mpsSeqCircuit hN mps).eval (mpsOneHot v) 0 = mps.eval v := by
  have hpred : (N - 1 + 1) * 2 = N * 2 := by omega
  let v' : Fin (N - 1 + 1) → Fin 2 := fun i => v (Fin.cast (Nat.sub_add_cancel hN) i)
  have hhot : (fun p : Fin ((N - 1 + 1) * 2) => mpsOneHot v (Fin.cast hpred p)) =
      mpsOneHot v' := by
    funext p
    unfold mpsOneHot v'
    have h1 : (finProdFinEquiv.symm (Fin.cast hpred p)).1 =
        Fin.cast (Nat.sub_add_cancel hN) (finProdFinEquiv.symm p).1 := by
      ext
      simp [finProdFinEquiv]
    have h2 : (finProdFinEquiv.symm (Fin.cast hpred p)).2 = (finProdFinEquiv.symm p).2 := by
      ext
      simp [finProdFinEquiv]
    rw [h1, h2]
  have hprod :
      matChainProd (fun i : Fin (N - 1 + 1) => mps.tensors (Fin.cast (Nat.sub_add_cancel hN) i))
        v' = matChainProd mps.tensors v :=
    matChainProd_cast (Nat.sub_add_cancel hN) mps.tensors v
  have hstep :
      (ArithCircuit.castCircuit hpred rfl
        (mpsSeqPrefixCircuit mps.leftVec fun i : Fin (N - 1 + 1) =>
          mps.tensors (Fin.cast (Nat.sub_add_cancel hN) i))).eval (mpsOneHot v) =
        mps.leftVec ᵥ* matChainProd mps.tensors v := by
    funext j
    rw [ArithCircuit.castCircuit_eval, Fin.cast_refl, id_eq, hhot,
      mpsSeqPrefixCircuit_eval, hprod]
  rw [mpsSeqCircuit, ArithCircuit.eval_seq, hstep, rightContractCircuit_eval,
    openMPS_eval_eq_matChainProd]

lemma mpsSeqCircuit_hasNonemptySumInputs {N χ : ℕ} (hN : 1 ≤ N) (hχ : 1 ≤ χ)
    (mps : OpenMPS N χ) :
    (mpsSeqCircuit hN mps).HasNonemptySumInputs := by
  refine ⟨?_, Or.inr hχ⟩
  rw [ArithCircuit.castCircuit_hasNonemptySumInputs]
  exact mpsSeqPrefixCircuit_hasNonemptySumInputs _ _

lemma mpsSeqCircuit_depth_le {N χ : ℕ} (hN : 1 ≤ N) (mps : OpenMPS N χ) :
    (mpsSeqCircuit hN mps).depth ≤ 3 * N := by
  change (ArithCircuit.castCircuit _ rfl _).depth + 1 ≤ 3 * N
  rw [ArithCircuit.castCircuit_depth]
  have h := mpsSeqPrefixCircuit_depth_le mps.leftVec
    (fun i : Fin (N - 1 + 1) => mps.tensors (Fin.cast (Nat.sub_add_cancel hN) i))
  omega

lemma mpsSeqCircuit_numEdges_le {N χ : ℕ} (hN : 1 ≤ N) (hχ : 1 ≤ χ) (mps : OpenMPS N χ) :
    (mpsSeqCircuit hN mps).numEdges ≤ 7 * N * χ ^ 2 := by
  change (ArithCircuit.castCircuit _ rfl _).numEdges + (rightContractCircuit _).numEdges ≤ _
  rw [ArithCircuit.castCircuit_numEdges]
  have h1 := mpsSeqPrefixCircuit_numEdges_le mps.leftVec
    (fun i : Fin (N - 1 + 1) => mps.tensors (Fin.cast (Nat.sub_add_cancel hN) i))
  have h2 := rightContractCircuit_numEdges_le mps.rightVec
  have hχ2 : χ ≤ χ ^ 2 := by nlinarith
  have hNsub : (N - 1) * χ ^ 2 + χ ^ 2 = N * χ ^ 2 := by
    have : N - 1 + 1 = N := Nat.sub_add_cancel hN
    calc (N - 1) * χ ^ 2 + χ ^ 2 = (N - 1 + 1) * χ ^ 2 := by ring
      _ = N * χ ^ 2 := by rw [this]
  nlinarith

lemma mpsSeqCircuit_maxFanIn_le {N χ : ℕ} (hN : 1 ≤ N) (mps : OpenMPS N χ) :
    (mpsSeqCircuit hN mps).maxFanIn ≤ max 2 χ := by
  refine max_le ?_ (rightContractCircuit_maxFanIn_le mps.rightVec)
  rw [ArithCircuit.castCircuit_maxFanIn]
  exact mpsSeqPrefixCircuit_maxFanIn_le _ _

lemma mpsSeqCircuit_numSumRows_le {N χ : ℕ} (hN : 1 ≤ N) (hχ : 1 ≤ χ) (mps : OpenMPS N χ) :
    (mpsSeqCircuit hN mps).numSumRows ≤ 4 * N * χ ^ 2 + 1 := by
  change (ArithCircuit.castCircuit _ rfl _).numSumRows + 1 ≤ _
  rw [ArithCircuit.castCircuit_numSumRows, mpsSeqPrefixCircuit_numSumRows]
  have hχ2 : χ ≤ χ ^ 2 := by nlinarith
  have hNsub : N - 1 + 1 = N := Nat.sub_add_cancel hN
  rw [hNsub]
  have hle : N - 1 ≤ N := Nat.sub_le N 1
  nlinarith

lemma mpsSeqCircuit_numGates_le {N χ : ℕ} (hN : 1 ≤ N) (hχ : 1 ≤ χ) (mps : OpenMPS N χ) :
    (mpsSeqCircuit hN mps).numGates ≤ 4 * N * χ ^ 2 := by
  change (ArithCircuit.castCircuit _ rfl _).numGates + 1 ≤ _
  rw [castCircuit_numGates, mpsSeqPrefixCircuit_numGates]
  have h1 : 1 ≤ χ ^ 2 := by nlinarith
  have hNsub : (N - 1) * (χ ^ 2 + 3) + 2 ≤ 4 * N * χ ^ 2 := by
    have hle : N - 1 + 1 = N := Nat.sub_add_cancel hN
    nlinarith
  exact hNsub

/-- **Corollary 2 (Part 1 — Sequential MPS contraction).**
Every open-boundary MPS on `N ≥ 1` qubits of bond dimension `χ ≥ 1` whose real and imaginary
parts are bounded away from `0` by `fMin` is approximated in log-space within `ε` (and fidelity
`≥ 1 - ε ^ 2`) by a pure `Layer.IsSoftplus` network of depth
`O(N log χ + log²(log(B / fMin) / ε))` and
`O(N χ² + log²(log(B / fMin) / ε) + log(1 / ε) √(1 / ε))`
neurons and edges. -/
theorem mps_sequential_softplus_nqs {N χ : ℕ} (hN : 1 ≤ N) (hχ : 1 ≤ χ) (mps : OpenMPS N χ)
    {fMin ε : ℝ} (hfMin : 0 < fMin) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hgap : ∀ v : Fin N → Fin 2, fMin ≤ |(mps.eval v).re| ∧ fMin ≤ |(mps.eval v).im|) :
    let B := open Classical in
      splitComplexOutBound (mpsSeqCircuit hN mps) fMin (Finset.univ.image mpsOneHot)
    let Q := 24 * (1 + Real.log ((B + 1) / fMin)) / ε
    let L := Real.log (12 * Q) / Real.log 2 + 1
    ∃ (η : ℝ) (net : Layer (4 * (N * 2)) 2),
      0 < η ∧
      net.IsSoftplus ∧
      (net.depth : ℝ) ≤
        ((9 * N * Nat.clog 2 (4 * max 2 χ) : ℕ) : ℝ) +
          (10 * L ^ 2 + 6 * L + 5) ∧
      (net.numNeurons : ℝ) ≤
        ((852 * N * χ ^ 2 : ℕ) : ℝ) +
          (360 * L ^ 2 + 84 * L + 2 * (Real.log (96 / ε) / Real.sqrt (ε / 24)) + 24) ∧
      (net.numEdges : ℝ) ≤
        ((5112 * N * χ ^ 2 : ℕ) : ℝ) +
          (5400 * L ^ 2 + 2580 * L + 24 * (Real.log (96 / ε) / Real.sqrt (ε / 24)) + 732) ∧
      (∀ v : Fin N → Fin 2,
        let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
        ‖(g 0 : ℂ) + Complex.I * (g 1 : ℂ) - Complex.log (mps.eval v)‖ ≤ ε) ∧
      1 - ε ^ 2 ≤
        fidelity mps.eval (fun v =>
          let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
          Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))) := by
  classical
  let c := mpsSeqCircuit hN mps
  have hev : (fun v => c.eval (mpsOneHot v) 0) = mps.eval :=
    funext fun v => mpsSeqCircuit_eval hN mps v
  have hgapC : ∀ v : Fin N → Fin 2,
      fMin ≤ |(c.eval (mpsOneHot v) 0).re| ∧ fMin ≤ |(c.eval (mpsOneHot v) 0).im| := fun v => by
    rw [mpsSeqCircuit_eval]
    exact hgap v
  obtain ⟨η, net, hη, hsp, hdepth, hneurons, hedges, herr, hfid⟩ :=
    complexAC_to_softplus_nqs_fidelity mpsOneHot c
      (mpsSeqCircuit_hasNonemptySumInputs hN hχ mps) hfMin hε hε1 hgapC
  have hcd : c.depth ≤ 3 * N := mpsSeqCircuit_depth_le hN mps
  have hcf : c.maxFanIn ≤ max 2 χ := mpsSeqCircuit_maxFanIn_le hN mps
  have hce : c.numEdges ≤ 7 * N * χ ^ 2 := mpsSeqCircuit_numEdges_le hN hχ mps
  have hcr : c.numSumRows ≤ 4 * N * χ ^ 2 + 1 := mpsSeqCircuit_numSumRows_le hN hχ mps
  have hcg : c.numGates ≤ 4 * N * χ ^ 2 := mpsSeqCircuit_numGates_le hN hχ mps
  have hdepth_nat :
      3 * c.depth * Nat.clog 2 (4 * c.maxFanIn) ≤
        9 * N * Nat.clog 2 (4 * max 2 χ) := by
    have h1 : 3 * c.depth ≤ 9 * N := by omega
    have h3 : Nat.clog 2 (4 * c.maxFanIn) ≤ Nat.clog 2 (4 * max 2 χ) :=
      Nat.clog_mono_right 2 (Nat.mul_le_mul_left 4 hcf)
    exact Nat.mul_le_mul h1 h3
  have hneurons_nat :
      116 * c.numEdges + 4 * c.numSumRows + 5 * c.numGates ≤ 852 * N * χ ^ 2 := by
    have h1 : 1 ≤ N * χ ^ 2 := Nat.mul_pos hN (Nat.pow_pos hχ)
    nlinarith
  refine ⟨η, net, hη, hsp, ?_, ?_, ?_, ?_, ?_⟩
  · have hcast : ((3 * c.depth * Nat.clog 2 (4 * c.maxFanIn) : ℕ) : ℝ) ≤
        ((9 * N * Nat.clog 2 (4 * max 2 χ) : ℕ) : ℝ) :=
      Nat.cast_le.mpr hdepth_nat
    linarith
  · have hcast : ((116 * c.numEdges + 4 * c.numSumRows + 5 * c.numGates : ℕ) : ℝ) ≤
        ((852 * N * χ ^ 2 : ℕ) : ℝ) :=
      Nat.cast_le.mpr hneurons_nat
    linarith
  · have hcast : ((696 * c.numEdges + 24 * c.numSumRows + 30 * c.numGates : ℕ) : ℝ) ≤
        ((5112 * N * χ ^ 2 : ℕ) : ℝ) :=
      Nat.cast_le.mpr (by linarith [hneurons_nat])
    linarith
  · intro v
    have hv := herr v
    rwa [mpsSeqCircuit_eval] at hv
  · simpa only [hev] using hfid

/-! ### Parallel Binary-Tree MPS Contraction Circuit -/

/-- Balanced binary-tree matrix-chain contraction circuit `ArithCircuit ℂ ((k + 1) * 2) (χ * χ)`
multiplying `k + 1` site matrices in logarithmic depth `≤ 3 * Nat.clog 2 (k + 1) + 1`. -/
def matChainParCircuit {χ : ℕ} :
    (k : ℕ) → (Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) →
      ArithCircuit ℂ ((k + 1) * 2) (χ * χ)
  | 0, A =>
      ArithCircuit.castCircuit (by omega : 2 = (0 + 1) * 2) rfl (siteMatCircuit (A 0))
  | m + 1, A =>
      let l := (m + 2) / 2 - 1
      let r := (m + 2) - (m + 2) / 2 - 1
      have hlr : (l + 1) + (r + 1) = m + 2 := by omega
      let AL : Fin (l + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ :=
        fun i => A (Fin.cast hlr (Fin.castAdd (r + 1) i))
      let AR : Fin (r + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ :=
        fun j => A (Fin.cast hlr (Fin.natAdd (l + 1) j))
      ArithCircuit.castCircuit (by omega : (l + 1) * 2 + (r + 1) * 2 = (m + 2) * 2) rfl
        (.seq (.par (matChainParCircuit l AL) (matChainParCircuit r AR)) (matMatMulCircuit χ))
termination_by k => k
decreasing_by all_goals omega

private lemma matChainParCircuit_hasNonemptySumInputs {χ : ℕ} (k : ℕ)
    (A : Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) :
    (matChainParCircuit k A).HasNonemptySumInputs := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [matChainParCircuit, ArithCircuit.castCircuit_hasNonemptySumInputs]
      exact siteMatCircuit_hasNonemptySumInputs _
    | succ m =>
      rw [matChainParCircuit, ArithCircuit.castCircuit_hasNonemptySumInputs]
      exact ⟨⟨ih _ (by omega) _, ih _ (by omega) _⟩, matMatMulCircuit_hasNonemptySumInputs χ⟩

private lemma matChainParCircuit_depth_le {χ : ℕ} (k : ℕ)
    (A : Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) :
    (matChainParCircuit k A).depth ≤ 3 * Nat.clog 2 (k + 1) + 1 := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [matChainParCircuit, ArithCircuit.castCircuit_depth, siteMatCircuit_depth]
      omega
    | succ m =>
      rw [matChainParCircuit, ArithCircuit.castCircuit_depth]
      set l := (m + 2) / 2 - 1
      set r := (m + 2) - (m + 2) / 2 - 1
      set d := Nat.clog 2 (m + 2)
      have hd_pos : 0 < d := by
        by_contra h0
        have hd0 : d = 0 := by omega
        have hle := Nat.le_pow_clog (by norm_num : 1 < 2) (m + 2)
        rw [show Nat.clog 2 (m + 2) = 0 from hd0, pow_zero] at hle
        omega
      have hpow : m + 2 ≤ 2 * 2 ^ (d - 1) := by
        have hle := Nat.le_pow_clog (by norm_num : 1 < 2) (m + 2)
        have hdeq : d = (d - 1) + 1 := by omega
        rw [show Nat.clog 2 (m + 2) = d from rfl, hdeq, pow_succ'] at hle
        exact hle
      have hl_clog : Nat.clog 2 (l + 1) ≤ d - 1 :=
        (Nat.clog_le_iff_le_pow (by norm_num : 1 < 2)).mpr (by omega)
      have hr_clog : Nat.clog 2 (r + 1) ≤ d - 1 :=
        (Nat.clog_le_iff_le_pow (by norm_num : 1 < 2)).mpr (by omega)
      have hlr : (l + 1) + (r + 1) = m + 2 := by omega
      let AL : Fin (l + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ :=
        fun i => A (Fin.cast hlr (Fin.castAdd (r + 1) i))
      let AR : Fin (r + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ :=
        fun j => A (Fin.cast hlr (Fin.natAdd (l + 1) j))
      have h1 : (matChainParCircuit l AL).depth ≤ 3 * (d - 1) + 1 :=
        (ih l (by omega) AL).trans (Nat.add_le_add_right (Nat.mul_le_mul_left 3 hl_clog) 1)
      have h2 : (matChainParCircuit r AR).depth ≤ 3 * (d - 1) + 1 :=
        (ih r (by omega) AR).trans (Nat.add_le_add_right (Nat.mul_le_mul_left 3 hr_clog) 1)
      have h3 := matMatMulCircuit_depth_le χ
      change max (matChainParCircuit l AL).depth (matChainParCircuit r AR).depth +
        (matMatMulCircuit χ).depth ≤ 3 * d + 1
      omega

private lemma matChainParCircuit_numEdges_le {χ : ℕ} (k : ℕ)
    (A : Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) :
    (matChainParCircuit k A).numEdges ≤ (k + 1) * (2 * χ ^ 2) + k * (5 * χ ^ 3) := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [matChainParCircuit, ArithCircuit.castCircuit_numEdges]
      simpa using siteMatCircuit_numEdges_le (A 0)
    | succ m =>
      rw [matChainParCircuit, ArithCircuit.castCircuit_numEdges]
      set l := (m + 2) / 2 - 1
      set r := (m + 2) - (m + 2) / 2 - 1
      have h1 := ih l (by omega)
        (fun i => A (Fin.cast (by omega : (l + 1) + (r + 1) = m + 2) (Fin.castAdd (r + 1) i)))
      have h2 := ih r (by omega)
        (fun j => A (Fin.cast (by omega : (l + 1) + (r + 1) = m + 2) (Fin.natAdd (l + 1) j)))
      have h3 := matMatMulCircuit_numEdges χ
      have hlr : (l + 1) + (r + 1) = m + 2 := by omega
      have hlr' : l + r + 1 = m + 1 := by omega
      change ((matChainParCircuit l _).numEdges + (matChainParCircuit r _).numEdges) +
        (matMatMulCircuit χ).numEdges ≤ _
      nlinarith

private lemma matChainParCircuit_maxFanIn_le {χ : ℕ} (k : ℕ)
    (A : Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) :
    (matChainParCircuit k A).maxFanIn ≤ max 2 χ := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [matChainParCircuit, ArithCircuit.castCircuit_maxFanIn]
      exact (siteMatCircuit_maxFanIn_le _).trans (le_max_left 2 χ)
    | succ m =>
      rw [matChainParCircuit, ArithCircuit.castCircuit_maxFanIn]
      exact max_le (max_le (ih _ (by omega) _) (ih _ (by omega) _))
        (matMatMulCircuit_maxFanIn_le χ)

private lemma matChainParCircuit_numSumRows {χ : ℕ} (k : ℕ)
    (A : Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) :
    (matChainParCircuit k A).numSumRows = 2 * k * χ ^ 3 + (2 * k + 1) * χ ^ 2 := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [matChainParCircuit, ArithCircuit.castCircuit_numSumRows, siteMatCircuit_numSumRows]
      ring
    | succ m =>
      rw [matChainParCircuit, ArithCircuit.castCircuit_numSumRows]
      set l := (m + 2) / 2 - 1
      set r := (m + 2) - (m + 2) / 2 - 1
      have h1 := ih l (by omega)
        (fun i => A (Fin.cast (by omega : (l + 1) + (r + 1) = m + 2) (Fin.castAdd (r + 1) i)))
      have h2 := ih r (by omega)
        (fun j => A (Fin.cast (by omega : (l + 1) + (r + 1) = m + 2) (Fin.natAdd (l + 1) j)))
      have h3 := matMatMulCircuit_numSumRows χ
      have hlr : l + r + 1 = m + 1 := by omega
      change ((matChainParCircuit l _).numSumRows + (matChainParCircuit r _).numSumRows) +
        (matMatMulCircuit χ).numSumRows = _
      rw [h1, h2, h3]
      nlinarith

private lemma matChainParCircuit_numGates {χ : ℕ} (k : ℕ)
    (A : Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) :
    (matChainParCircuit k A).numGates = k * χ ^ 3 + 3 * k + 1 := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [matChainParCircuit, castCircuit_numGates, siteMatCircuit_numGates]
      ring
    | succ m =>
      rw [matChainParCircuit, castCircuit_numGates]
      set l := (m + 2) / 2 - 1
      set r := (m + 2) - (m + 2) / 2 - 1
      have h1 := ih l (by omega)
        (fun i => A (Fin.cast (by omega : (l + 1) + (r + 1) = m + 2) (Fin.castAdd (r + 1) i)))
      have h2 := ih r (by omega)
        (fun j => A (Fin.cast (by omega : (l + 1) + (r + 1) = m + 2) (Fin.natAdd (l + 1) j)))
      have h3 := matMatMulCircuit_numGates χ
      have hlr : l + r + 1 = m + 1 := by omega
      change ((matChainParCircuit l _).numGates + (matChainParCircuit r _).numGates) +
        (matMatMulCircuit χ).numGates = _
      rw [h1, h2, h3]
      nlinarith

private lemma matChainParCircuit_eval {χ : ℕ} (k : ℕ)
    (A : Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) (v : Fin (k + 1) → Fin 2) :
    (matChainParCircuit k A).eval (mpsOneHot v) = matFlat (matChainProd A v) := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [matChainParCircuit, matChainProd_one]
      have hhot : (fun s : Fin 2 =>
          mpsOneHot v (Fin.cast (by omega : 2 = (0 + 1) * 2) s)) =
          fun s : Fin 2 => if v 0 = s then 1 else 0 := by
        funext s
        unfold mpsOneHot
        have h1 : (finProdFinEquiv.symm (Fin.cast (by omega : 2 = (0 + 1) * 2) s)).1 = 0 := by
          ext
          have hlt := (finProdFinEquiv.symm (Fin.cast (by omega : 2 = (0 + 1) * 2) s)).1.isLt
          simp only [Fin.val_zero]
          omega
        have h2 : (finProdFinEquiv.symm (Fin.cast (by omega : 2 = (0 + 1) * 2) s)).2 = s := by
          ext
          simp only [finProdFinEquiv, Equiv.coe_fn_symm_mk, Fin.modNat, Fin.val_cast]
          exact Nat.mod_eq_of_lt s.isLt
        rw [h1, h2]
      funext idx
      rw [ArithCircuit.castCircuit_eval, hhot, siteMatCircuit_eval, Fin.cast_refl, id_eq]
    | succ m =>
      rw [matChainParCircuit]
      set l := (m + 2) / 2 - 1
      set r := (m + 2) - (m + 2) / 2 - 1
      have hlr : (l + 1) + (r + 1) = m + 2 := by omega
      have h2 : (l + 1) * 2 + (r + 1) * 2 = (m + 2) * 2 := by omega
      let AL : Fin (l + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ :=
        fun i => A (Fin.cast hlr (Fin.castAdd (r + 1) i))
      let AR : Fin (r + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ :=
        fun j => A (Fin.cast hlr (Fin.natAdd (l + 1) j))
      let vL : Fin (l + 1) → Fin 2 := fun i => v (Fin.cast hlr (Fin.castAdd (r + 1) i))
      let vR : Fin (r + 1) → Fin 2 := fun j => v (Fin.cast hlr (Fin.natAdd (l + 1) j))
      let vC : Fin ((l + 1) + (r + 1)) → Fin 2 := fun i => v (Fin.cast hlr i)
      let AC : Fin ((l + 1) + (r + 1)) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ :=
        fun i => A (Fin.cast hlr i)
      have hhotL : (fun p : Fin ((l + 1) * 2) =>
          mpsOneHot v (Fin.cast h2 (Fin.castAdd ((r + 1) * 2) p))) = mpsOneHot vL := by
        funext p
        unfold mpsOneHot vL
        have h1 : (finProdFinEquiv.symm (Fin.cast h2 (Fin.castAdd ((r + 1) * 2) p))).1 =
            Fin.cast hlr (Fin.castAdd (r + 1) (finProdFinEquiv.symm p).1) := by
          ext; simp [finProdFinEquiv]
        have h2p : (finProdFinEquiv.symm (Fin.cast h2 (Fin.castAdd ((r + 1) * 2) p))).2 =
            (finProdFinEquiv.symm p).2 := by
          ext; simp [finProdFinEquiv]
        rw [h1, h2p]
      have hhotR : (fun p : Fin ((r + 1) * 2) =>
          mpsOneHot v (Fin.cast h2 (Fin.natAdd ((l + 1) * 2) p))) = mpsOneHot vR := by
        funext p
        unfold mpsOneHot vR
        have h1 : (finProdFinEquiv.symm (Fin.cast h2 (Fin.natAdd ((l + 1) * 2) p))).1 =
            Fin.cast hlr (Fin.natAdd (l + 1) (finProdFinEquiv.symm p).1) := by
          ext
          simp only [finProdFinEquiv, Equiv.coe_fn_symm_mk, Fin.divNat, Fin.val_cast,
            Fin.val_natAdd]
          omega
        have h2p : (finProdFinEquiv.symm (Fin.cast h2 (Fin.natAdd ((l + 1) * 2) p))).2 =
            (finProdFinEquiv.symm p).2 := by
          ext
          simp only [finProdFinEquiv, Equiv.coe_fn_symm_mk, Fin.modNat, Fin.val_cast,
            Fin.val_natAdd]
          omega
        rw [h1, h2p]
      have hstep :
          (ArithCircuit.castCircuit h2 rfl
            (.seq (.par (matChainParCircuit l AL) (matChainParCircuit r AR))
              (matMatMulCircuit χ))).eval (mpsOneHot v) =
          (matMatMulCircuit χ).eval
            (Fin.append ((matChainParCircuit l AL).eval (mpsOneHot vL))
              ((matChainParCircuit r AR).eval (mpsOneHot vR))) := by
        funext idx
        rw [ArithCircuit.castCircuit_eval, ArithCircuit.eval_seq, ArithCircuit.eval_par,
          Fin.cast_refl, id_eq, hhotL, hhotR]
      have hprod_eq : matChainProd AL vL * matChainProd AR vR = matChainProd A v := by
        have hsplit := matChainProd_split AC vC
        have heq : matChainProd AC vC = matChainProd A v := matChainProd_cast hlr A v
        rw [← heq, hsplit]
      rw [hstep, ih l (by omega) AL vL, ih r (by omega) AR vR, matMatMulCircuit_eval, hprod_eq]

/-- Left-boundary contraction layer `matFlat M ↦ leftVec ᵥ* M` of fan-in `≤ max 2 χ`. -/
def leftContractCircuit {χ : ℕ} (leftVec : Fin χ → ℂ) : ArithCircuit ℂ (χ * χ) χ :=
  .wsum fun j p => if (finProdFinEquiv.symm p).2 = j then leftVec (finProdFinEquiv.symm p).1 else 0

private lemma leftContractCircuit_eval {χ : ℕ} (leftVec : Fin χ → ℂ)
    (M : Matrix (Fin χ) (Fin χ) ℂ) :
    (leftContractCircuit leftVec).eval (matFlat M) = leftVec ᵥ* M := by
  funext j
  simp only [leftContractCircuit, ArithCircuit.eval_wsum, matFlat]
  rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
  simp only [Equiv.symm_apply_apply, Matrix.vecMul, dotProduct]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp

private lemma leftContractCircuit_row_card_le {χ : ℕ} (leftVec : Fin χ → ℂ) (j : Fin χ) :
    (Finset.univ.filter fun p : Fin (χ * χ) =>
      (if (finProdFinEquiv.symm p).2 = j then leftVec (finProdFinEquiv.symm p).1 else 0) ≠ 0).card ≤
      χ := by
  have hsub : (Finset.univ.filter fun p : Fin (χ * χ) =>
      (if (finProdFinEquiv.symm p).2 = j then leftVec (finProdFinEquiv.symm p).1 else 0) ≠ 0) ⊆
      Finset.univ.image (fun i : Fin χ => finProdFinEquiv (i, j)) := by
    intro p hp
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, ne_eq, ite_eq_right_iff,
      not_forall] at hp
    have hj : (finProdFinEquiv.symm p).2 = j := hp.1
    refine Finset.mem_image.mpr ⟨(finProdFinEquiv.symm p).1, Finset.mem_univ _, ?_⟩
    rw [← hj, Prod.mk.eta, Equiv.apply_symm_apply]
  refine (Finset.card_le_card hsub).trans ?_
  rw [Finset.card_image_of_injective]
  · simp
  · intro i₁ i₂ h
    exact congrArg Prod.fst (finProdFinEquiv.injective h)

private lemma leftContractCircuit_numEdges_le {χ : ℕ} (leftVec : Fin χ → ℂ) :
    (leftContractCircuit leftVec).numEdges ≤ χ ^ 2 := by
  classical
  change ∑ j : Fin χ, (Finset.univ.filter fun p : Fin (χ * χ) =>
      (if (finProdFinEquiv.symm p).2 = j then leftVec (finProdFinEquiv.symm p).1 else 0) ≠ 0).card ≤
    χ ^ 2
  calc ∑ j : Fin χ, _ ≤ ∑ _j : Fin χ, χ :=
        Finset.sum_le_sum fun j _ => leftContractCircuit_row_card_le leftVec j
    _ = χ ^ 2 := by simp [sq]

private lemma leftContractCircuit_maxFanIn_le {χ : ℕ} (leftVec : Fin χ → ℂ) :
    (leftContractCircuit leftVec).maxFanIn ≤ max 2 χ := by
  classical
  change max 1 (Finset.univ.sup fun j : Fin χ =>
    (Finset.univ.filter fun p : Fin (χ * χ) =>
      (if (finProdFinEquiv.symm p).2 = j then leftVec (finProdFinEquiv.symm p).1 else 0) ≠ 0).card)
    ≤ max 2 χ
  refine max_le (le_trans (by omega) (le_max_left 2 χ)) (Finset.sup_le fun j _ => ?_)
  exact (leftContractCircuit_row_card_le leftVec j).trans (le_max_right 2 χ)

/-- **Parallel binary-tree MPS contraction arithmetic circuit** for an open-boundary MPS on
`N ≥ 1` qubits of bond dimension `χ ≥ 1`: evaluates `mps.eval v` identically on `mpsOneHot v`,
with **logarithmic depth** `≤ 3 * Nat.clog 2 N + 3`, at most `7 * N * χ ^ 3` edges, and fan-in
`≤ max 2 χ`. -/
def mpsParCircuit {N χ : ℕ} (hN : 1 ≤ N) (mps : OpenMPS N χ) : ArithCircuit ℂ (N * 2) 1 :=
  have hpred : (N - 1 + 1) * 2 = N * 2 := by omega
  .seq
    (.seq
      (ArithCircuit.castCircuit hpred rfl
        (matChainParCircuit (N - 1) fun i : Fin (N - 1 + 1) =>
          mps.tensors (Fin.cast (Nat.sub_add_cancel hN) i)))
      (leftContractCircuit mps.leftVec))
    (rightContractCircuit mps.rightVec)

theorem mpsParCircuit_eval {N χ : ℕ} (hN : 1 ≤ N) (mps : OpenMPS N χ) (v : Fin N → Fin 2) :
    (mpsParCircuit hN mps).eval (mpsOneHot v) 0 = mps.eval v := by
  have hpred : (N - 1 + 1) * 2 = N * 2 := by omega
  let v' : Fin (N - 1 + 1) → Fin 2 := fun i => v (Fin.cast (Nat.sub_add_cancel hN) i)
  have hhot : (fun p : Fin ((N - 1 + 1) * 2) => mpsOneHot v (Fin.cast hpred p)) =
      mpsOneHot v' := by
    funext p
    unfold mpsOneHot v'
    have h1 : (finProdFinEquiv.symm (Fin.cast hpred p)).1 =
        Fin.cast (Nat.sub_add_cancel hN) (finProdFinEquiv.symm p).1 := by
      ext; simp [finProdFinEquiv]
    have h2 : (finProdFinEquiv.symm (Fin.cast hpred p)).2 = (finProdFinEquiv.symm p).2 := by
      ext; simp [finProdFinEquiv]
    rw [h1, h2]
  have hprod :
      matChainProd (fun i : Fin (N - 1 + 1) => mps.tensors (Fin.cast (Nat.sub_add_cancel hN) i))
        v' = matChainProd mps.tensors v :=
    matChainProd_cast (Nat.sub_add_cancel hN) mps.tensors v
  have hstep :
      (ArithCircuit.castCircuit hpred rfl
        (matChainParCircuit (N - 1) fun i : Fin (N - 1 + 1) =>
          mps.tensors (Fin.cast (Nat.sub_add_cancel hN) i))).eval (mpsOneHot v) =
        matFlat (matChainProd mps.tensors v) := by
    funext idx
    rw [ArithCircuit.castCircuit_eval, Fin.cast_refl, id_eq, hhot,
      matChainParCircuit_eval, hprod]
  rw [mpsParCircuit, ArithCircuit.eval_seq, ArithCircuit.eval_seq, hstep,
    leftContractCircuit_eval, rightContractCircuit_eval, openMPS_eval_eq_matChainProd]

lemma mpsParCircuit_hasNonemptySumInputs {N χ : ℕ} (hN : 1 ≤ N) (hχ : 1 ≤ χ)
    (mps : OpenMPS N χ) :
    (mpsParCircuit hN mps).HasNonemptySumInputs := by
  refine ⟨⟨?_, Or.inr (Nat.mul_pos hχ hχ)⟩, Or.inr hχ⟩
  rw [ArithCircuit.castCircuit_hasNonemptySumInputs]
  exact matChainParCircuit_hasNonemptySumInputs _ _

lemma mpsParCircuit_depth_le {N χ : ℕ} (hN : 1 ≤ N) (mps : OpenMPS N χ) :
    (mpsParCircuit hN mps).depth ≤ 3 * Nat.clog 2 N + 3 := by
  change ((ArithCircuit.castCircuit _ rfl _).depth + 1) + 1 ≤ _
  rw [ArithCircuit.castCircuit_depth]
  have h := matChainParCircuit_depth_le (N - 1)
    (fun i : Fin (N - 1 + 1) => mps.tensors (Fin.cast (Nat.sub_add_cancel hN) i))
  have hclog : Nat.clog 2 (N - 1 + 1) = Nat.clog 2 N :=
    congrArg (Nat.clog 2) (Nat.sub_add_cancel hN)
  omega

lemma mpsParCircuit_numEdges_le {N χ : ℕ} (hN : 1 ≤ N) (hχ : 1 ≤ χ) (mps : OpenMPS N χ) :
    (mpsParCircuit hN mps).numEdges ≤ 7 * N * χ ^ 3 := by
  change ((ArithCircuit.castCircuit _ rfl _).numEdges + (leftContractCircuit _).numEdges) +
    (rightContractCircuit _).numEdges ≤ _
  rw [ArithCircuit.castCircuit_numEdges]
  have h1 := matChainParCircuit_numEdges_le (N - 1)
    (fun i : Fin (N - 1 + 1) => mps.tensors (Fin.cast (Nat.sub_add_cancel hN) i))
  have h2 := leftContractCircuit_numEdges_le mps.leftVec
  have h3 := rightContractCircuit_numEdges_le mps.rightVec
  have hχ13 : χ ≤ χ ^ 3 := by
    calc χ = χ ^ 1 := (pow_one χ).symm
      _ ≤ χ ^ 3 := Nat.pow_le_pow_right hχ (by omega)
  have hχ23 : χ ^ 2 ≤ χ ^ 3 := Nat.pow_le_pow_right hχ (by omega)
  have hNsub : N - 1 + 1 = N := Nat.sub_add_cancel hN
  have hmul : (N - 1 + 1) * (2 * χ ^ 2) = N * (2 * χ ^ 2) := by rw [hNsub]
  have hN3 : (N - 1) * χ ^ 3 + χ ^ 3 = N * χ ^ 3 := by
    calc (N - 1) * χ ^ 3 + χ ^ 3 = (N - 1 + 1) * χ ^ 3 := by ring
      _ = N * χ ^ 3 := by rw [hNsub]
  nlinarith

lemma mpsParCircuit_maxFanIn_le {N χ : ℕ} (hN : 1 ≤ N) (mps : OpenMPS N χ) :
    (mpsParCircuit hN mps).maxFanIn ≤ max 2 χ := by
  refine max_le (max_le ?_ (leftContractCircuit_maxFanIn_le mps.leftVec))
    (rightContractCircuit_maxFanIn_le mps.rightVec)
  rw [ArithCircuit.castCircuit_maxFanIn]
  exact matChainParCircuit_maxFanIn_le _ _

lemma mpsParCircuit_numSumRows_le {N χ : ℕ} (hN : 1 ≤ N) (hχ : 1 ≤ χ) (mps : OpenMPS N χ) :
    (mpsParCircuit hN mps).numSumRows ≤ 4 * N * χ ^ 3 + 1 := by
  change ((ArithCircuit.castCircuit _ rfl _).numSumRows + χ) + 1 ≤ _
  rw [ArithCircuit.castCircuit_numSumRows, matChainParCircuit_numSumRows]
  have hχ13 : χ ≤ χ ^ 3 := by
    calc χ = χ ^ 1 := (pow_one χ).symm
      _ ≤ χ ^ 3 := Nat.pow_le_pow_right hχ (by omega)
  have hχ23 : χ ^ 2 ≤ χ ^ 3 := Nat.pow_le_pow_right hχ (by omega)
  have hNsub : N - 1 + 1 = N := Nat.sub_add_cancel hN
  nlinarith

lemma mpsParCircuit_numGates_le {N χ : ℕ} (hN : 1 ≤ N) (hχ : 1 ≤ χ) (mps : OpenMPS N χ) :
    (mpsParCircuit hN mps).numGates ≤ 4 * N * χ ^ 3 := by
  change ((ArithCircuit.castCircuit _ rfl _).numGates + 1) + 1 ≤ _
  rw [castCircuit_numGates, matChainParCircuit_numGates]
  have h1 : 1 ≤ χ ^ 3 := Nat.one_le_pow 3 χ hχ
  have hNsub : N - 1 + 1 = N := Nat.sub_add_cancel hN
  nlinarith

/-- **Corollary 2 (Part 2 — Logarithmic-depth parallel MPS contraction).**
Every open-boundary MPS on `N ≥ 1` qubits of bond dimension `χ ≥ 1` whose real and imaginary
parts are bounded away from `0` by `fMin` is approximated in log-space within `ε` (and fidelity
`≥ 1 - ε ^ 2`) by a pure `Layer.IsSoftplus` network of **logarithmic depth**
`O(log N · log χ + log²(log(B / fMin) / ε))` and
`O(N χ³ + log²(log(B / fMin) / ε) + log(1 / ε) √(1 / ε))` neurons and edges. -/
theorem mps_parallel_log_depth_softplus_nqs {N χ : ℕ} (hN : 1 ≤ N) (hχ : 1 ≤ χ)
    (mps : OpenMPS N χ) {fMin ε : ℝ} (hfMin : 0 < fMin) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hgap : ∀ v : Fin N → Fin 2, fMin ≤ |(mps.eval v).re| ∧ fMin ≤ |(mps.eval v).im|) :
    let B := open Classical in
      splitComplexOutBound (mpsParCircuit hN mps) fMin (Finset.univ.image mpsOneHot)
    let Q := 24 * (1 + Real.log ((B + 1) / fMin)) / ε
    let L := Real.log (12 * Q) / Real.log 2 + 1
    ∃ (η : ℝ) (net : Layer (4 * (N * 2)) 2),
      0 < η ∧
      net.IsSoftplus ∧
      (net.depth : ℝ) ≤
        ((9 * (Nat.clog 2 N + 1) * Nat.clog 2 (4 * max 2 χ) : ℕ) : ℝ) +
          (10 * L ^ 2 + 6 * L + 5) ∧
      (net.numNeurons : ℝ) ≤
        ((852 * N * χ ^ 3 : ℕ) : ℝ) +
          (360 * L ^ 2 + 84 * L + 2 * (Real.log (96 / ε) / Real.sqrt (ε / 24)) + 24) ∧
      (net.numEdges : ℝ) ≤
        ((5112 * N * χ ^ 3 : ℕ) : ℝ) +
          (5400 * L ^ 2 + 2580 * L + 24 * (Real.log (96 / ε) / Real.sqrt (ε / 24)) + 732) ∧
      (∀ v : Fin N → Fin 2,
        let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
        ‖(g 0 : ℂ) + Complex.I * (g 1 : ℂ) - Complex.log (mps.eval v)‖ ≤ ε) ∧
      1 - ε ^ 2 ≤
        fidelity mps.eval (fun v =>
          let g := net.eval (fun q => Real.log (encodeComplex (mpsOneHot v) q + η))
          Complex.exp ((g 0 : ℂ) + Complex.I * (g 1 : ℂ))) := by
  classical
  let c := mpsParCircuit hN mps
  have hev : (fun v => c.eval (mpsOneHot v) 0) = mps.eval :=
    funext fun v => mpsParCircuit_eval hN mps v
  have hgapC : ∀ v : Fin N → Fin 2,
      fMin ≤ |(c.eval (mpsOneHot v) 0).re| ∧ fMin ≤ |(c.eval (mpsOneHot v) 0).im| := fun v => by
    rw [mpsParCircuit_eval]
    exact hgap v
  obtain ⟨η, net, hη, hsp, hdepth, hneurons, hedges, herr, hfid⟩ :=
    complexAC_to_softplus_nqs_fidelity mpsOneHot c
      (mpsParCircuit_hasNonemptySumInputs hN hχ mps) hfMin hε hε1 hgapC
  have hcd : c.depth ≤ 3 * Nat.clog 2 N + 3 := mpsParCircuit_depth_le hN mps
  have hcf : c.maxFanIn ≤ max 2 χ := mpsParCircuit_maxFanIn_le hN mps
  have hce : c.numEdges ≤ 7 * N * χ ^ 3 := mpsParCircuit_numEdges_le hN hχ mps
  have hcr : c.numSumRows ≤ 4 * N * χ ^ 3 + 1 := mpsParCircuit_numSumRows_le hN hχ mps
  have hcg : c.numGates ≤ 4 * N * χ ^ 3 := mpsParCircuit_numGates_le hN hχ mps
  have hdepth_nat :
      3 * c.depth * Nat.clog 2 (4 * c.maxFanIn) ≤
        9 * (Nat.clog 2 N + 1) * Nat.clog 2 (4 * max 2 χ) := by
    have h1 : 3 * c.depth ≤ 9 * (Nat.clog 2 N + 1) := by omega
    have h3 : Nat.clog 2 (4 * c.maxFanIn) ≤ Nat.clog 2 (4 * max 2 χ) :=
      Nat.clog_mono_right 2 (Nat.mul_le_mul_left 4 hcf)
    exact Nat.mul_le_mul h1 h3
  have hneurons_nat :
      116 * c.numEdges + 4 * c.numSumRows + 5 * c.numGates ≤ 852 * N * χ ^ 3 := by
    have h1 : 1 ≤ N * χ ^ 3 := Nat.mul_pos hN (Nat.pow_pos hχ)
    nlinarith
  refine ⟨η, net, hη, hsp, ?_, ?_, ?_, ?_, ?_⟩
  · have hcast : ((3 * c.depth * Nat.clog 2 (4 * c.maxFanIn) : ℕ) : ℝ) ≤
        ((9 * (Nat.clog 2 N + 1) * Nat.clog 2 (4 * max 2 χ) : ℕ) : ℝ) :=
      Nat.cast_le.mpr hdepth_nat
    linarith
  · have hcast : ((116 * c.numEdges + 4 * c.numSumRows + 5 * c.numGates : ℕ) : ℝ) ≤
        ((852 * N * χ ^ 3 : ℕ) : ℝ) :=
      Nat.cast_le.mpr hneurons_nat
    linarith
  · have hcast : ((696 * c.numEdges + 24 * c.numSumRows + 30 * c.numGates : ℕ) : ℝ) ≤
        ((5112 * N * χ ^ 3 : ℕ) : ℝ) :=
      Nat.cast_le.mpr (by linarith [hneurons_nat])
    linarith
  · intro v
    have hv := herr v
    rwa [mpsParCircuit_eval] at hv
  · simpa only [hev] using hfid

/-! ### Explicit Split-Circuit Component Bounds for Entry-Bounded Open MPS -/

section SplitBounds

private lemma complexQuad_one (r : Fin 4) :
    complexQuad (1 : ℂ) r = if r = 0 then 1 else 0 := by
  fin_cases r <;> simp [complexQuad, NN.relu]

private lemma quadDiv_eq_zero_iff (q s : Fin 4) : quadDiv q s = 0 ↔ q = s := by
  fin_cases q <;> fin_cases s <;> decide

private lemma complexQuad_sum_quadDiv_le (z : ℂ) (q : Fin 4) :
    (∑ s : Fin 4, complexQuad z (quadDiv q s)) ≤ 2 * ‖z‖ := by
  have hre : NN.relu z.re + NN.relu (-z.re) = |z.re| := by
    unfold NN.relu
    rcases le_total 0 z.re with h | h
    · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h), abs_of_nonneg h, add_zero]
    · rw [max_eq_right h, max_eq_left (neg_nonneg.mpr h), abs_of_nonpos h, zero_add]
  have him : NN.relu z.im + NN.relu (-z.im) = |z.im| := by
    unfold NN.relu
    rcases le_total 0 z.im with h | h
    · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h), abs_of_nonneg h, add_zero]
    · rw [max_eq_right h, max_eq_left (neg_nonneg.mpr h), abs_of_nonpos h, zero_add]
  have h1 := Complex.abs_re_le_norm z
  have h2 := Complex.abs_im_le_norm z
  fin_cases q <;>
    simp only [Fin.sum_univ_four, Fin.val_zero, Fin.val_one, Fin.val_two,
      show ((3 : Fin 4) : ℕ) = 3 from rfl, quadDiv, complexQuad] <;>
    linarith

private lemma splitComplex_castCircuit_eval {a a' b b' : ℕ}
    (ha : a = a') (hb : b = b') (c : ArithCircuit ℂ a b)
    (x : Fin (4 * a') → ℝ) (p : Fin (4 * b')) :
    (ArithCircuit.castCircuit ha hb c).splitComplex.eval x p =
      c.splitComplex.eval (fun q => x (Fin.cast (congrArg (4 * ·) ha) q))
        (Fin.cast (congrArg (4 * ·) hb).symm p) := by
  subst ha; subst hb; rfl

private lemma splitComplex_wsum_eval_le {a b : ℕ} (W : Fin b → Fin a → ℂ)
    {x : Fin (4 * a) → ℝ} {M R : ℝ}
    (_hx0 : ∀ p, 0 ≤ x p) (hxM : ∀ p, x p ≤ M) (hM : 0 ≤ M)
    (hR : ∀ j : Fin b, (∑ i : Fin a, ‖W j i‖) ≤ R) (p : Fin (4 * b)) :
    (ArithCircuit.wsum W).splitComplex.eval x p ≤ 2 * R * M := by
  set j := ((quadEquiv b).symm p).1
  set q := ((quadEquiv b).symm p).2
  change (∑ p_in : Fin (4 * a),
      complexQuad (W j ((quadEquiv a).symm p_in).1)
        (quadDiv q ((quadEquiv a).symm p_in).2) * x p_in) ≤ 2 * R * M
  rw [← (quadEquiv a).sum_comp, Fintype.sum_prod_type]
  simp only [Equiv.symm_apply_apply]
  calc ∑ i : Fin a, ∑ s : Fin 4,
          complexQuad (W j i) (quadDiv q s) * x (quadEquiv a (i, s))
      ≤ ∑ i : Fin a, ∑ s : Fin 4,
          complexQuad (W j i) (quadDiv q s) * M := by
        refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun s _ => ?_
        exact mul_le_mul_of_nonneg_left (hxM _) (complexQuad_nonneg _ _)
    _ = (∑ i : Fin a, ∑ s : Fin 4, complexQuad (W j i) (quadDiv q s)) * M := by
        simp_rw [← Finset.sum_mul]
    _ ≤ (∑ i : Fin a, 2 * ‖W j i‖) * M := by
        refine mul_le_mul_of_nonneg_right ?_ hM
        exact Finset.sum_le_sum fun i _ => complexQuad_sum_quadDiv_le (W j i) q
    _ = 2 * (∑ i : Fin a, ‖W j i‖) * M := by rw [← Finset.mul_sum]
    _ ≤ 2 * R * M := by
        have h1 : 2 * (∑ i : Fin a, ‖W j i‖) ≤ 2 * R := by linarith [hR j]
        exact mul_le_mul_of_nonneg_right h1 hM

private lemma splitComplex_wsum_zeroOne_eval_le {a b : ℕ} (P : Fin b → Fin a → Prop)
    [DecidableRel P] {x : Fin (4 * a) → ℝ} {M : ℝ} {K : ℕ}
    (hxM : ∀ p, x p ≤ M) (hM : 0 ≤ M)
    (hK : ∀ j : Fin b, (Finset.univ.filter fun i : Fin a => P j i).card ≤ K)
    (p : Fin (4 * b)) :
    (ArithCircuit.wsum fun j i => if P j i then (1 : ℂ) else 0).splitComplex.eval x p ≤
      (K : ℝ) * M := by
  set j := ((quadEquiv b).symm p).1
  set q := ((quadEquiv b).symm p).2
  change (∑ p_in : Fin (4 * a),
      complexQuad (if P j ((quadEquiv a).symm p_in).1 then (1 : ℂ) else 0)
        (quadDiv q ((quadEquiv a).symm p_in).2) * x p_in) ≤ (K : ℝ) * M
  rw [← (quadEquiv a).sum_comp, Fintype.sum_prod_type]
  simp only [Equiv.symm_apply_apply]
  have hinner : ∀ i : Fin a,
      (∑ s : Fin 4,
          complexQuad (if P j i then (1 : ℂ) else 0) (quadDiv q s) *
            x (quadEquiv a (i, s))) =
        if P j i then x (quadEquiv a (i, q)) else 0 := fun i => by
    by_cases hP : P j i
    · simp only [hP, ↓reduceIte, complexQuad_one, quadDiv_eq_zero_iff]
      rw [Finset.sum_eq_single q]
      · simp
      · intro s _ hs; simp [Ne.symm hs]
      · intro hm; exact absurd (Finset.mem_univ q) hm
    · simp [hP, complexQuad_zero]
  simp_rw [hinner]
  rw [← Finset.sum_filter]
  calc ∑ i ∈ Finset.univ.filter (fun i : Fin a => P j i), x (quadEquiv a (i, q))
      ≤ ∑ _i ∈ Finset.univ.filter (fun i : Fin a => P j i), M :=
        Finset.sum_le_sum fun _ _ => hxM _
    _ = ((Finset.univ.filter fun i : Fin a => P j i).card : ℝ) * M := by
        simp [nsmul_eq_mul]
    _ ≤ (K : ℝ) * M :=
        mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (hK j)) hM

private lemma splitComplex_routeCircuit_eval_apply {a b : ℕ} (f : Fin b → Fin a)
    (x : Fin (4 * a) → ℝ) (j : Fin b) (q : Fin 4) :
    (routeCircuit f).splitComplex.eval x (quadIdx j q) = x (quadIdx (f j) q) := by
  change (∑ p_in : Fin (4 * a),
      complexQuad (if f ((quadEquiv b).symm (quadEquiv b (j, q))).1 = ((quadEquiv a).symm p_in).1
        then (1 : ℂ) else 0)
        (quadDiv ((quadEquiv b).symm (quadEquiv b (j, q))).2 ((quadEquiv a).symm p_in).2) *
        x p_in) = x (quadIdx (f j) q)
  rw [← (quadEquiv a).sum_comp, Fintype.sum_prod_type]
  simp only [Equiv.symm_apply_apply]
  rw [Finset.sum_eq_single (f j)]
  · simp only [↓reduceIte, complexQuad_one, quadDiv_eq_zero_iff]
    rw [Finset.sum_eq_single q]
    · simp [quadEquiv]
    · intro s _ hs; simp [Ne.symm hs]
    · intro hm; exact absurd (Finset.mem_univ q) hm
  · intro i _ hi
    simp [Ne.symm hi, complexQuad_zero]
  · intro hm; exact absurd (Finset.mem_univ _) hm

private lemma complexMul2_eval_le {u v : Fin 4 → ℝ} {M₁ M₂ : ℝ}
    (hu0 : ∀ r, 0 ≤ u r) (hu : ∀ r, u r ≤ M₁)
    (hv0 : ∀ s, 0 ≤ v s) (hv : ∀ s, v s ≤ M₂) (q : Fin 4) :
    ArithCircuit.complexMul2.eval (Fin.append u v) q ≤ 4 * M₁ * M₂ := by
  have hM₂ : 0 ≤ M₂ := (hv0 0).trans (hv 0)
  have hcoord : ArithCircuit.complexMul2.eval (Fin.append u v) q =
      ∑ s : Fin 4, u (quadDiv q s) * v s := by
    simp only [ArithCircuit.complexMul2, ArithCircuit.complexMulPair, ArithCircuit.eval_seq,
      ArithCircuit.eval_wsum, ArithCircuit.eval_prod, ArithCircuit.stackCircuits_eval,
      Fin.prod_univ_two, ↓reduceIte, Fin.one_eq_zero_iff, Nat.reduceEqDiff, ite_mul, one_mul,
      zero_mul, Finset.sum_ite_eq', Finset.mem_univ, Fin.append_left, Fin.append_right]
    rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
    simp only [Equiv.symm_apply_apply]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun s _ => ?_
    simp [Finset.sum_ite_eq']
  rw [hcoord]
  calc ∑ s : Fin 4, u (quadDiv q s) * v s
      ≤ ∑ _s : Fin 4, M₁ * M₂ := by
        refine Finset.sum_le_sum fun s _ => ?_
        exact mul_le_mul (hu _) (hv _) (hv0 _) ((hu0 0).trans (hu 0))
    _ = 4 * M₁ * M₂ := by simp [mul_assoc]

private lemma splitComplex_prod2_eval_le {x : Fin (4 * 2) → ℝ} {M₁ M₂ : ℝ}
    (hx0 : ∀ p, 0 ≤ x p)
    (h1 : ∀ r : Fin 4, x (quadIdx 0 r) ≤ M₁)
    (h2 : ∀ s : Fin 4, x (quadIdx 1 s) ≤ M₂) (p : Fin (4 * 1)) :
    (ArithCircuit.prod (a := 2)).splitComplex.eval x p ≤ 4 * M₁ * M₂ := by
  change (ArithCircuit.complexProdTree 1).eval x p ≤ 4 * M₁ * M₂
  rw [ArithCircuit.complexProdTree]
  rw [ArithCircuit.castCircuit_eval, ArithCircuit.eval_seq, ArithCircuit.eval_par]
  have hp : ArithCircuit.complexProdTree 0 = .identity := by rw [ArithCircuit.complexProdTree]
  simp only [hp, ArithCircuit.eval_identity]
  refine complexMul2_eval_le (fun _ => hx0 _) (fun r => ?_) (fun _ => hx0 _) (fun s => ?_) _
  · convert h1 r using 2
    ext; dsimp [quadIdx]; omega
  · convert h2 s using 2
    ext; dsimp [quadIdx]

private lemma splitComplex_pairProdLayer_eval_le :
    (n : ℕ) → {x : Fin (4 * (n * 2)) → ℝ} → {M₁ M₂ : ℝ} →
      (∀ p, 0 ≤ x p) →
      (∀ (j : Fin n) (r : Fin 4), x (quadIdx (finProdFinEquiv (j, 0)) r) ≤ M₁) →
      (∀ (j : Fin n) (s : Fin 4), x (quadIdx (finProdFinEquiv (j, 1)) s) ≤ M₂) →
      ∀ p : Fin (4 * n), (pairProdLayer n).splitComplex.eval x p ≤ 4 * M₁ * M₂
  | 0, _, _, _, _, _, _, p => (Fin.elim0 (by simpa using p))
  | n + 1, x, M₁, M₂, hx0, h1, h2, p => by
      rw [pairProdLayer, splitComplex_castCircuit_eval]
      simp only [ArithCircuit.splitComplex, ArithCircuit.castCircuit_eval, ArithCircuit.eval_par]
      set q := Fin.cast (by omega : 4 * (n + 1) = 4 * n + 4 * 1)
        (Fin.cast (congrArg (4 * ·) (rfl : n + 1 = n + 1)).symm p)
      refine Fin.addCases (motive := fun idx => Fin.append _ _ idx ≤ 4 * M₁ * M₂)
        (fun pL => ?_) (fun pR => ?_) q
      · rw [Fin.append_left]
        refine splitComplex_pairProdLayer_eval_le n (fun _ => hx0 _) (fun j r => ?_)
          (fun j s => ?_) pL
        · convert h1 j.castSucc r using 2
          ext; dsimp [quadIdx, finProdFinEquiv]
        · convert h2 j.castSucc s using 2
          ext; dsimp [quadIdx, finProdFinEquiv]
      · rw [Fin.append_right]
        refine splitComplex_prod2_eval_le (fun _ => hx0 _) (fun r => ?_) (fun s => ?_) pR
        · convert h1 (Fin.last n) r using 2
          ext; dsimp [quadIdx, finProdFinEquiv]; omega
        · convert h2 (Fin.last n) s using 2
          ext; dsimp [quadIdx, finProdFinEquiv]; omega

private lemma splitComplex_vecMatMulCircuit_eval_le {χ : ℕ}
    {x : Fin (4 * (χ + χ * χ)) → ℝ} {M₁ M₂ : ℝ}
    (hx0 : ∀ p, 0 ≤ x p) (hM₁ : 0 ≤ M₁) (hM₂ : 0 ≤ M₂)
    (hL : ∀ (i : Fin χ) (r : Fin 4), x (quadIdx (Fin.castAdd (χ * χ) i) r) ≤ M₁)
    (hR : ∀ (idx : Fin (χ * χ)) (s : Fin 4), x (quadIdx (Fin.natAdd χ idx) s) ≤ M₂)
    (p : Fin (4 * χ)) :
    (vecMatMulCircuit χ).splitComplex.eval x p ≤ 4 * (χ : ℝ) * M₁ * M₂ := by
  simp only [vecMatMulCircuit, ArithCircuit.splitComplex, ArithCircuit.eval_seq]
  set f : Fin ((χ * χ) * 2) → Fin (χ + χ * χ) := fun idx =>
    let ij := (finProdFinEquiv.symm idx).1
    if (finProdFinEquiv.symm idx).2 = 0 then Fin.castAdd (χ * χ) (finProdFinEquiv.symm ij).1
    else Fin.natAdd χ ij
  set y := (routeCircuit f).splitComplex.eval x
  have hy0 : ∀ q, 0 ≤ y q :=
    ArithCircuit.eval_nonneg_of_isNonneg (ArithCircuit.splitComplex_isNonneg _) hx0
  have hy1 : ∀ (ij : Fin (χ * χ)) (r : Fin 4),
      y (quadIdx (finProdFinEquiv (ij, 0)) r) ≤ M₁ := fun ij r => by
    dsimp only [y]
    rw [splitComplex_routeCircuit_eval_apply]
    simpa only [f, Equiv.symm_apply_apply, ↓reduceIte] using
      hL (finProdFinEquiv.symm ij).1 r
  have hy2 : ∀ (ij : Fin (χ * χ)) (s : Fin 4),
      y (quadIdx (finProdFinEquiv (ij, 1)) s) ≤ M₂ := fun ij s => by
    dsimp only [y]
    rw [splitComplex_routeCircuit_eval_apply]
    simpa only [f, Equiv.symm_apply_apply, Fin.one_eq_zero_iff, Nat.reduceEqDiff,
      ↓reduceIte] using hR ij s
  have hz : ∀ q, (pairProdLayer (χ * χ)).splitComplex.eval y q ≤ 4 * M₁ * M₂ :=
    splitComplex_pairProdLayer_eval_le (χ * χ) hy0 hy1 hy2
  have hK : ∀ j : Fin χ,
      (Finset.univ.filter fun ij : Fin (χ * χ) => (finProdFinEquiv.symm ij).2 = j).card ≤ χ :=
    fun j => by
      have hcard := vecMatMulCircuit_sum_row_card χ j
      have heq : (Finset.univ.filter fun ij : Fin (χ * χ) =>
            (if (finProdFinEquiv.symm ij).2 = j then (1 : ℂ) else 0) ≠ 0) =
          Finset.univ.filter fun ij : Fin (χ * χ) => (finProdFinEquiv.symm ij).2 = j := by
        ext ij; simp
      rw [← heq, hcard]
  have hres := splitComplex_wsum_zeroOne_eval_le
    (P := fun (j : Fin χ) (ij : Fin (χ * χ)) => (finProdFinEquiv.symm ij).2 = j)
    hz (by positivity) hK p
  exact hres.trans_eq (by ring)

private lemma splitComplex_matMatMulCircuit_eval_le {χ : ℕ}
    {x : Fin (4 * (χ * χ + χ * χ)) → ℝ} {M₁ M₂ : ℝ}
    (hx0 : ∀ p, 0 ≤ x p) (hM₁ : 0 ≤ M₁) (hM₂ : 0 ≤ M₂)
    (hL : ∀ (idx : Fin (χ * χ)) (r : Fin 4), x (quadIdx (Fin.castAdd (χ * χ) idx) r) ≤ M₁)
    (hR : ∀ (idx : Fin (χ * χ)) (s : Fin 4), x (quadIdx (Fin.natAdd (χ * χ) idx) s) ≤ M₂)
    (p : Fin (4 * (χ * χ))) :
    (matMatMulCircuit χ).splitComplex.eval x p ≤ 4 * (χ : ℝ) * M₁ * M₂ := by
  simp only [matMatMulCircuit, ArithCircuit.splitComplex, ArithCircuit.eval_seq]
  set f : Fin ((χ * χ * χ) * 2) → Fin (χ * χ + χ * χ) := fun idx =>
    let ijk := (finProdFinEquiv.symm idx).1
    let ij := (finProdFinEquiv.symm ijk).1
    let k := (finProdFinEquiv.symm ijk).2
    let i := (finProdFinEquiv.symm ij).1
    let j := (finProdFinEquiv.symm ij).2
    if (finProdFinEquiv.symm idx).2 = 0 then Fin.castAdd (χ * χ) (finProdFinEquiv (i, k))
    else Fin.natAdd (χ * χ) (finProdFinEquiv (k, j))
  set y := (routeCircuit f).splitComplex.eval x
  have hy0 : ∀ q, 0 ≤ y q :=
    ArithCircuit.eval_nonneg_of_isNonneg (ArithCircuit.splitComplex_isNonneg _) hx0
  have hy1 : ∀ (ijk : Fin (χ * χ * χ)) (r : Fin 4),
      y (quadIdx (finProdFinEquiv (ijk, 0)) r) ≤ M₁ := fun ijk r => by
    dsimp only [y]
    rw [splitComplex_routeCircuit_eval_apply]
    simpa only [f, Equiv.symm_apply_apply, ↓reduceIte] using
      hL (finProdFinEquiv ((finProdFinEquiv.symm (finProdFinEquiv.symm ijk).1).1,
        (finProdFinEquiv.symm ijk).2)) r
  have hy2 : ∀ (ijk : Fin (χ * χ * χ)) (s : Fin 4),
      y (quadIdx (finProdFinEquiv (ijk, 1)) s) ≤ M₂ := fun ijk s => by
    dsimp only [y]
    rw [splitComplex_routeCircuit_eval_apply]
    simpa only [f, Equiv.symm_apply_apply, Fin.one_eq_zero_iff, Nat.reduceEqDiff,
      ↓reduceIte] using
      hR (finProdFinEquiv ((finProdFinEquiv.symm ijk).2,
        (finProdFinEquiv.symm (finProdFinEquiv.symm ijk).1).2)) s
  have hz : ∀ q, (pairProdLayer (χ * χ * χ)).splitComplex.eval y q ≤ 4 * M₁ * M₂ :=
    splitComplex_pairProdLayer_eval_le (χ * χ * χ) hy0 hy1 hy2
  have hK : ∀ ij : Fin (χ * χ),
      (Finset.univ.filter fun ijk : Fin (χ * χ * χ) =>
        (finProdFinEquiv.symm ijk).1 = ij).card ≤ χ := fun ij => by
    have hcard := matMatMulCircuit_sum_row_card χ ij
    have heq : (Finset.univ.filter fun ijk : Fin (χ * χ * χ) =>
          (if (finProdFinEquiv.symm ijk).1 = ij then (1 : ℂ) else 0) ≠ 0) =
        Finset.univ.filter fun ijk : Fin (χ * χ * χ) => (finProdFinEquiv.symm ijk).1 = ij := by
      ext ijk; simp
    rw [← heq, hcard]
  have hres := splitComplex_wsum_zeroOne_eval_le
    (P := fun (ij : Fin (χ * χ)) (ijk : Fin (χ * χ * χ)) => (finProdFinEquiv.symm ijk).1 = ij)
    hz (by positivity) hK p
  exact hres.trans_eq (by ring)

private lemma splitComplex_siteMatCircuit_eval_le {χ : ℕ}
    (A : Fin 2 → Matrix (Fin χ) (Fin χ) ℂ)
    (hA : ∀ s i j, ‖A s i j‖ ≤ 1)
    {x : Fin (4 * 2) → ℝ} (hx0 : ∀ p, 0 ≤ x p) (hx1 : ∀ p, x p ≤ 1)
    (p : Fin (4 * (χ * χ))) :
    (siteMatCircuit A).splitComplex.eval x p ≤ 4 := by
  have hR : ∀ idx : Fin (χ * χ),
      (∑ s : Fin 2, ‖A s (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm idx).2‖) ≤ 2 :=
    fun idx => by
      calc ∑ s : Fin 2, ‖A s (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm idx).2‖
          ≤ ∑ _s : Fin 2, (1 : ℝ) := Finset.sum_le_sum fun s _ => hA s _ _
        _ = 2 := by simp
  have h := splitComplex_wsum_eval_le
    (fun idx s => A s (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm idx).2)
    hx0 hx1 zero_le_one hR p
  exact h.trans_eq (by norm_num)

private lemma splitComplex_mpsSeqPrefixCircuit_eval_le {χ : ℕ} (hχ : 1 ≤ χ)
    (leftVec : Fin χ → ℂ) (hL : ∀ i, ‖leftVec i‖ ≤ 1) :
    {k : ℕ} → (A : Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) →
      (∀ t s i j, ‖A t s i j‖ ≤ 1) →
      {x : Fin (4 * ((k + 1) * 2)) → ℝ} →
      (∀ p, 0 ≤ x p) → (∀ p, x p ≤ 1) →
      ∀ p : Fin (4 * χ),
        (mpsSeqPrefixCircuit leftVec A).splitComplex.eval x p ≤ (16 * (χ : ℝ)) ^ (k + 1)
  | 0, A, hA, x, hx0, hx1, p => by
      have hR : ∀ j : Fin χ,
          (∑ q : Fin (1 * 2), ‖(leftVec ᵥ* A 0 (finProdFinEquiv.symm q).2) j‖) ≤ 2 * (χ : ℝ) := by
        intro j
        have hent : ∀ s : Fin 2, ‖(leftVec ᵥ* A 0 s) j‖ ≤ (χ : ℝ) := fun s => by
          rw [Matrix.vecMul, dotProduct]
          calc ‖∑ i : Fin χ, leftVec i * A 0 s i j‖
              ≤ ∑ i : Fin χ, ‖leftVec i * A 0 s i j‖ := norm_sum_le _ _
            _ ≤ ∑ _i : Fin χ, (1 : ℝ) := by
                refine Finset.sum_le_sum fun i _ => ?_
                rw [norm_mul]
                nlinarith [norm_nonneg (leftVec i), norm_nonneg (A 0 s i j), hL i, hA 0 s i j]
            _ = (χ : ℝ) := by simp
        calc ∑ q : Fin (1 * 2), ‖(leftVec ᵥ* A 0 (finProdFinEquiv.symm q).2) j‖
            ≤ ∑ _q : Fin (1 * 2), (χ : ℝ) := Finset.sum_le_sum fun q _ => hent _
          _ = 2 * (χ : ℝ) := by simp [mul_comm]
      have h := splitComplex_wsum_eval_le
        (fun j q => (leftVec ᵥ* A 0 (finProdFinEquiv.symm q).2) j)
        hx0 hx1 zero_le_one hR p
      have hχ0 : (0 : ℝ) ≤ (χ : ℝ) := Nat.cast_nonneg χ
      rw [pow_one]
      exact h.trans (by linarith)
  | k + 1, A, hA, x, hx0, hx1, p => by
      rw [mpsSeqPrefixCircuit, splitComplex_castCircuit_eval]
      simp only [ArithCircuit.splitComplex, ArithCircuit.eval_seq]
      set x' : Fin (4 * ((k + 1) * 2 + 2)) → ℝ :=
        fun q => x (Fin.cast (congrArg (4 * ·) (by omega : (k + 1) * 2 + 2 = (k + 2) * 2)) q)
      set y := (ArithCircuit.castCircuit (Nat.mul_add 4 ((k + 1) * 2) 2).symm
        (Nat.mul_add 4 χ (χ * χ)).symm
        (ArithCircuit.par
          (mpsSeqPrefixCircuit leftVec fun i : Fin (k + 1) => A i.castSucc).splitComplex
          (siteMatCircuit (A (Fin.last (k + 1)))).splitComplex)).eval x'
      have hy0 : ∀ q, 0 ≤ y q :=
        ArithCircuit.eval_nonneg_of_isNonneg
          (by rw [ArithCircuit.castCircuit_isNonneg]
              exact ⟨ArithCircuit.splitComplex_isNonneg _, ArithCircuit.splitComplex_isNonneg _⟩)
          (fun _ => hx0 _)
      have hyL : ∀ (i : Fin χ) (r : Fin 4),
          y (quadIdx (Fin.castAdd (χ * χ) i) r) ≤ (16 * (χ : ℝ)) ^ (k + 1) := fun i r => by
        dsimp only [y]
        rw [ArithCircuit.castCircuit_eval, ArithCircuit.eval_par]
        have hidx : Fin.cast (Nat.mul_add 4 χ (χ * χ)).symm.symm
            (quadIdx (Fin.castAdd (χ * χ) i) r) =
            Fin.castAdd (4 * (χ * χ)) (quadIdx i r) := by
          ext; dsimp [quadIdx]
        rw [hidx, Fin.append_left]
        exact splitComplex_mpsSeqPrefixCircuit_eval_le hχ leftVec hL
          (fun t => A t.castSucc) (fun t s i' j' => hA t.castSucc s i' j')
          (fun _ => hx0 _) (fun _ => hx1 _) _
      have hyR : ∀ (idx : Fin (χ * χ)) (s : Fin 4),
          y (quadIdx (Fin.natAdd χ idx) s) ≤ 4 := fun idx s => by
        dsimp only [y]
        rw [ArithCircuit.castCircuit_eval, ArithCircuit.eval_par]
        have hidx : Fin.cast (Nat.mul_add 4 χ (χ * χ)).symm.symm
            (quadIdx (Fin.natAdd χ idx) s) =
            Fin.natAdd (4 * χ) (quadIdx idx s) := by
          ext; dsimp [quadIdx]; omega
        rw [hidx, Fin.append_right]
        exact splitComplex_siteMatCircuit_eval_le (A (Fin.last (k + 1)))
          (fun s' i' j' => hA (Fin.last (k + 1)) s' i' j')
          (fun _ => hx0 _) (fun _ => hx1 _) _
      have hres := splitComplex_vecMatMulCircuit_eval_le hy0 (by positivity) (by norm_num)
        hyL hyR (Fin.cast (congrArg (4 * ·) (rfl : χ = χ)).symm p)
      calc (vecMatMulCircuit χ).splitComplex.eval y
              (Fin.cast (congrArg (4 * ·) (rfl : χ = χ)).symm p)
          ≤ 4 * (χ : ℝ) * (16 * (χ : ℝ)) ^ (k + 1) * 4 := hres
        _ = (16 * (χ : ℝ)) ^ (k + 2) := by rw [pow_succ]; ring

private lemma splitComplex_matChainParCircuit_eval_le {χ : ℕ} (hχ : 1 ≤ χ) :
    (k : ℕ) → (A : Fin (k + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ) →
      (∀ t s i j, ‖A t s i j‖ ≤ 1) →
      {x : Fin (4 * ((k + 1) * 2)) → ℝ} →
      (∀ p, 0 ≤ x p) → (∀ p, x p ≤ 1) →
      ∀ p : Fin (4 * (χ * χ)),
        (matChainParCircuit k A).splitComplex.eval x p ≤ 4 * (16 * (χ : ℝ)) ^ k := by
  intro k
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      intro A hA x hx0 hx1 p
      rw [matChainParCircuit, splitComplex_castCircuit_eval, pow_zero, mul_one]
      exact splitComplex_siteMatCircuit_eval_le (A 0) (fun s i j => hA 0 s i j)
        (fun _ => hx0 _) (fun _ => hx1 _) _
    | succ m =>
      intro A hA x hx0 hx1 p
      rw [matChainParCircuit, splitComplex_castCircuit_eval]
      simp only [ArithCircuit.splitComplex, ArithCircuit.eval_seq]
      set l := (m + 2) / 2 - 1
      set r := (m + 2) - (m + 2) / 2 - 1
      have hlr : (l + 1) + (r + 1) = m + 2 := by omega
      have hlr' : l + r + 1 = m + 1 := by omega
      set AL : Fin (l + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ :=
        fun i => A (Fin.cast hlr (Fin.castAdd (r + 1) i))
      set AR : Fin (r + 1) → Fin 2 → Matrix (Fin χ) (Fin χ) ℂ :=
        fun j => A (Fin.cast hlr (Fin.natAdd (l + 1) j))
      set x' : Fin (4 * ((l + 1) * 2 + (r + 1) * 2)) → ℝ :=
        fun q => x (Fin.cast (congrArg (4 * ·) (by omega :
          (l + 1) * 2 + (r + 1) * 2 = (m + 2) * 2)) q)
      set y := (ArithCircuit.castCircuit (Nat.mul_add 4 ((l + 1) * 2) ((r + 1) * 2)).symm
        (Nat.mul_add 4 (χ * χ) (χ * χ)).symm
        (ArithCircuit.par (matChainParCircuit l AL).splitComplex
          (matChainParCircuit r AR).splitComplex)).eval x'
      have hy0 : ∀ q, 0 ≤ y q :=
        ArithCircuit.eval_nonneg_of_isNonneg
          (by rw [ArithCircuit.castCircuit_isNonneg]
              exact ⟨ArithCircuit.splitComplex_isNonneg _, ArithCircuit.splitComplex_isNonneg _⟩)
          (fun _ => hx0 _)
      have hyL : ∀ (idx : Fin (χ * χ)) (q : Fin 4),
          y (quadIdx (Fin.castAdd (χ * χ) idx) q) ≤ 4 * (16 * (χ : ℝ)) ^ l := fun idx q => by
        dsimp only [y]
        rw [ArithCircuit.castCircuit_eval, ArithCircuit.eval_par]
        have hidx : Fin.cast (Nat.mul_add 4 (χ * χ) (χ * χ)).symm.symm
            (quadIdx (Fin.castAdd (χ * χ) idx) q) =
            Fin.castAdd (4 * (χ * χ)) (quadIdx idx q) := by
          ext; dsimp [quadIdx]
        rw [hidx, Fin.append_left]
        exact ih l (by omega) AL (fun t s i j => hA _ s i j) (fun _ => hx0 _) (fun _ => hx1 _) _
      have hyR : ∀ (idx : Fin (χ * χ)) (q : Fin 4),
          y (quadIdx (Fin.natAdd (χ * χ) idx) q) ≤ 4 * (16 * (χ : ℝ)) ^ r := fun idx q => by
        dsimp only [y]
        rw [ArithCircuit.castCircuit_eval, ArithCircuit.eval_par]
        have hidx : Fin.cast (Nat.mul_add 4 (χ * χ) (χ * χ)).symm.symm
            (quadIdx (Fin.natAdd (χ * χ) idx) q) =
            Fin.natAdd (4 * (χ * χ)) (quadIdx idx q) := by
          ext; dsimp [quadIdx]; omega
        rw [hidx, Fin.append_right]
        exact ih r (by omega) AR (fun t s i j => hA _ s i j) (fun _ => hx0 _) (fun _ => hx1 _) _
      have hres := splitComplex_matMatMulCircuit_eval_le hy0 (by positivity) (by positivity)
        hyL hyR (Fin.cast (congrArg (4 * ·) (rfl : χ * χ = χ * χ)).symm p)
      calc (matMatMulCircuit χ).splitComplex.eval y
              (Fin.cast (congrArg (4 * ·) (rfl : χ * χ = χ * χ)).symm p)
          ≤ 4 * (χ : ℝ) * (4 * (16 * (χ : ℝ)) ^ l) * (4 * (16 * (χ : ℝ)) ^ r) := hres
        _ = 4 * ((16 * (χ : ℝ)) ^ (l + r + 1)) := by
            rw [pow_succ, pow_add]; ring
        _ = 4 * (16 * (χ : ℝ)) ^ (m + 1) := by rw [hlr']

private lemma splitComplex_leftContractCircuit_eval_le {χ : ℕ}
    (leftVec : Fin χ → ℂ) (hL : ∀ i, ‖leftVec i‖ ≤ 1)
    {x : Fin (4 * (χ * χ)) → ℝ} {M : ℝ}
    (hx0 : ∀ p, 0 ≤ x p) (hxM : ∀ p, x p ≤ M) (hM : 0 ≤ M) (p : Fin (4 * χ)) :
    (leftContractCircuit leftVec).splitComplex.eval x p ≤ 2 * (χ : ℝ) * M := by
  have hR : ∀ j : Fin χ,
      (∑ q : Fin (χ * χ),
        ‖if (finProdFinEquiv.symm q).2 = j then leftVec (finProdFinEquiv.symm q).1 else 0‖) ≤
        (χ : ℝ) := by
    intro j
    rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
    simp only [Equiv.symm_apply_apply]
    calc ∑ i : Fin χ, ∑ j' : Fin χ, ‖if j' = j then leftVec i else 0‖
        = ∑ i : Fin χ, ‖leftVec i‖ := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.sum_eq_single j]
          · simp
          · intro j' _ hj'; simp [hj']
          · intro hm; exact absurd (Finset.mem_univ j) hm
      _ ≤ ∑ _i : Fin χ, (1 : ℝ) := Finset.sum_le_sum fun i _ => hL i
      _ = (χ : ℝ) := by simp
  exact splitComplex_wsum_eval_le _ hx0 hxM hM hR p

private lemma splitComplex_rightContractCircuit_eval_le {χ : ℕ}
    (rightVec : Fin χ → ℂ) (hR : ∀ j, ‖rightVec j‖ ≤ 1)
    {x : Fin (4 * χ) → ℝ} {M : ℝ}
    (hx0 : ∀ p, 0 ≤ x p) (hxM : ∀ p, x p ≤ M) (hM : 0 ≤ M) (p : Fin (4 * 1)) :
    (rightContractCircuit rightVec).splitComplex.eval x p ≤ 2 * (χ : ℝ) * M := by
  have hrow : ∀ _ : Fin 1, (∑ j : Fin χ, ‖rightVec j‖) ≤ (χ : ℝ) := fun _ => by
    calc ∑ j : Fin χ, ‖rightVec j‖ ≤ ∑ _j : Fin χ, (1 : ℝ) := Finset.sum_le_sum fun j _ => hR j
      _ = (χ : ℝ) := by simp
  exact splitComplex_wsum_eval_le _ hx0 hxM hM hrow p

private lemma encodeComplex_mpsOneHot_le_one {N : ℕ} (v : Fin N → Fin 2) (p : Fin (4 * (N * 2))) :
    encodeComplex (mpsOneHot v) p ≤ 1 := by
  unfold encodeComplex mpsOneHot
  split_ifs
  · rw [complexQuad_one]; split_ifs <;> norm_num
  · rw [complexQuad_zero]; exact zero_le_one

/-- Explicit split-circuit bound for `mpsSeqCircuit` when every MPS entry has modulus `≤ 1`. -/
theorem mpsSeqCircuit_splitComplex_le {N χ : ℕ} (hN : 1 ≤ N) (hχ : 1 ≤ χ) (mps : OpenMPS N χ)
    (hL : ∀ i : Fin χ, ‖mps.leftVec i‖ ≤ 1)
    (hT : ∀ (k : Fin N) (s : Fin 2) (i j : Fin χ), ‖mps.tensors k s i j‖ ≤ 1)
    (hR : ∀ j : Fin χ, ‖mps.rightVec j‖ ≤ 1)
    (v : Fin N → Fin 2) (r : Fin 4) :
    (mpsSeqCircuit hN mps).splitComplex.eval (encodeComplex (mpsOneHot v)) (quadIdx 0 r) ≤
      (16 * (χ : ℝ)) ^ (N + 1) := by
  simp only [mpsSeqCircuit, ArithCircuit.splitComplex, ArithCircuit.eval_seq]
  set mid := (ArithCircuit.castCircuit (by omega : (N - 1 + 1) * 2 = N * 2) rfl
    (mpsSeqPrefixCircuit mps.leftVec fun i : Fin (N - 1 + 1) =>
      mps.tensors (Fin.cast (Nat.sub_add_cancel hN) i))).splitComplex.eval
    (encodeComplex (mpsOneHot v))
  have hmid0 : ∀ p, 0 ≤ mid p :=
    ArithCircuit.eval_nonneg_of_isNonneg (ArithCircuit.splitComplex_isNonneg _)
      (encodeComplex_nonneg _)
  have hmid_le : ∀ p, mid p ≤ (16 * (χ : ℝ)) ^ N := fun p => by
    dsimp only [mid]
    rw [splitComplex_castCircuit_eval]
    refine (splitComplex_mpsSeqPrefixCircuit_eval_le hχ mps.leftVec hL
      (fun i : Fin (N - 1 + 1) => mps.tensors (Fin.cast (Nat.sub_add_cancel hN) i))
      (fun t s i j => hT _ s i j)
      (fun _ => encodeComplex_nonneg _ _)
      (fun _ => encodeComplex_mpsOneHot_le_one v _) _).trans_eq ?_
    rw [Nat.sub_add_cancel hN]
  have hres := splitComplex_rightContractCircuit_eval_le mps.rightVec hR hmid0 hmid_le
    (by positivity) (quadIdx 0 r)
  have hχ0 : (0 : ℝ) ≤ (χ : ℝ) := Nat.cast_nonneg χ
  have hpow0 : (0 : ℝ) ≤ (16 * (χ : ℝ)) ^ N := by positivity
  calc (rightContractCircuit mps.rightVec).splitComplex.eval mid (quadIdx 0 r)
      ≤ 2 * (χ : ℝ) * (16 * (χ : ℝ)) ^ N := hres
    _ ≤ 16 * (χ : ℝ) * (16 * (χ : ℝ)) ^ N := by nlinarith
    _ = (16 * (χ : ℝ)) ^ (N + 1) := by rw [pow_succ']

/-- Explicit split-circuit bound for `mpsParCircuit` when every MPS entry has modulus `≤ 1`. -/
theorem mpsParCircuit_splitComplex_le {N χ : ℕ} (hN : 1 ≤ N) (hχ : 1 ≤ χ) (mps : OpenMPS N χ)
    (hL : ∀ i : Fin χ, ‖mps.leftVec i‖ ≤ 1)
    (hT : ∀ (k : Fin N) (s : Fin 2) (i j : Fin χ), ‖mps.tensors k s i j‖ ≤ 1)
    (hR : ∀ j : Fin χ, ‖mps.rightVec j‖ ≤ 1)
    (v : Fin N → Fin 2) (r : Fin 4) :
    (mpsParCircuit hN mps).splitComplex.eval (encodeComplex (mpsOneHot v)) (quadIdx 0 r) ≤
      (16 * (χ : ℝ)) ^ (N + 1) := by
  simp only [mpsParCircuit, ArithCircuit.splitComplex, ArithCircuit.eval_seq]
  set mat := (ArithCircuit.castCircuit (by omega : (N - 1 + 1) * 2 = N * 2) rfl
    (matChainParCircuit (N - 1) fun i : Fin (N - 1 + 1) =>
      mps.tensors (Fin.cast (Nat.sub_add_cancel hN) i))).splitComplex.eval
    (encodeComplex (mpsOneHot v))
  have hmat0 : ∀ p, 0 ≤ mat p :=
    ArithCircuit.eval_nonneg_of_isNonneg (ArithCircuit.splitComplex_isNonneg _)
      (encodeComplex_nonneg _)
  have hmat_le : ∀ p, mat p ≤ 4 * (16 * (χ : ℝ)) ^ (N - 1) := fun p => by
    dsimp only [mat]
    rw [splitComplex_castCircuit_eval]
    exact splitComplex_matChainParCircuit_eval_le hχ (N - 1)
      (fun i : Fin (N - 1 + 1) => mps.tensors (Fin.cast (Nat.sub_add_cancel hN) i))
      (fun t s i j => hT _ s i j)
      (fun _ => encodeComplex_nonneg _ _) (fun _ => encodeComplex_mpsOneHot_le_one v _) _
  set vec := (leftContractCircuit mps.leftVec).splitComplex.eval mat
  have hvec0 : ∀ p, 0 ≤ vec p :=
    ArithCircuit.eval_nonneg_of_isNonneg (ArithCircuit.splitComplex_isNonneg _) hmat0
  have hvec_le : ∀ p, vec p ≤ (16 * (χ : ℝ)) ^ N := fun p => by
    have h1 := splitComplex_leftContractCircuit_eval_le mps.leftVec hL hmat0 hmat_le
      (by positivity) p
    have hχ0 : (0 : ℝ) ≤ (χ : ℝ) := Nat.cast_nonneg χ
    have hpow0 : (0 : ℝ) ≤ (16 * (χ : ℝ)) ^ (N - 1) := by positivity
    calc vec p ≤ 2 * (χ : ℝ) * (4 * (16 * (χ : ℝ)) ^ (N - 1)) := h1
      _ ≤ 16 * (χ : ℝ) * (16 * (χ : ℝ)) ^ (N - 1) := by nlinarith
      _ = (16 * (χ : ℝ)) ^ (N - 1 + 1) := by rw [pow_succ']
      _ = (16 * (χ : ℝ)) ^ N := by rw [Nat.sub_add_cancel hN]
  have hres := splitComplex_rightContractCircuit_eval_le mps.rightVec hR hvec0 hvec_le
    (by positivity) (quadIdx 0 r)
  have hχ0 : (0 : ℝ) ≤ (χ : ℝ) := Nat.cast_nonneg χ
  have hpow0 : (0 : ℝ) ≤ (16 * (χ : ℝ)) ^ N := by positivity
  calc (rightContractCircuit mps.rightVec).splitComplex.eval vec (quadIdx 0 r)
      ≤ 2 * (χ : ℝ) * (16 * (χ : ℝ)) ^ N := hres
    _ ≤ 16 * (χ : ℝ) * (16 * (χ : ℝ)) ^ N := by nlinarith
    _ = (16 * (χ : ℝ)) ^ (N + 1) := by rw [pow_succ']

/-- `splitComplexOutBound` for `mpsSeqCircuit` is explicitly bounded by `(16 * χ) ^ (N + 1)`
whenever every MPS entry has modulus `≤ 1` and `fMin ≤ (16 * χ) ^ (N + 1)`. -/
theorem splitComplexOutBound_mpsSeqCircuit_le {N χ : ℕ} (hN : 1 ≤ N) (hχ : 1 ≤ χ)
    (mps : OpenMPS N χ) (hL : ∀ i, ‖mps.leftVec i‖ ≤ 1)
    (hT : ∀ k s i j, ‖mps.tensors k s i j‖ ≤ 1) (hR : ∀ j, ‖mps.rightVec j‖ ≤ 1)
    {fMin : ℝ} (hfMin : fMin ≤ (16 * (χ : ℝ)) ^ (N + 1)) :
    (open Classical in
      splitComplexOutBound (mpsSeqCircuit hN mps) fMin (Finset.univ.image mpsOneHot)) ≤
      (16 * (χ : ℝ)) ^ (N + 1) := by
  classical
  unfold splitComplexOutBound
  split_ifs with hne
  · refine max_le hfMin (Finset.sup'_le _ _ fun z hz => ?_)
    obtain ⟨v, _, rfl⟩ := Finset.mem_image.mp hz
    exact Finset.sup'_le _ _ fun r _ => mpsSeqCircuit_splitComplex_le hN hχ mps hL hT hR v r
  · exact hfMin

/-- `splitComplexOutBound` for `mpsParCircuit` is explicitly bounded by `(16 * χ) ^ (N + 1)`
whenever every MPS entry has modulus `≤ 1` and `fMin ≤ (16 * χ) ^ (N + 1)`. -/
theorem splitComplexOutBound_mpsParCircuit_le {N χ : ℕ} (hN : 1 ≤ N) (hχ : 1 ≤ χ)
    (mps : OpenMPS N χ) (hL : ∀ i, ‖mps.leftVec i‖ ≤ 1)
    (hT : ∀ k s i j, ‖mps.tensors k s i j‖ ≤ 1) (hR : ∀ j, ‖mps.rightVec j‖ ≤ 1)
    {fMin : ℝ} (hfMin : fMin ≤ (16 * (χ : ℝ)) ^ (N + 1)) :
    (open Classical in
      splitComplexOutBound (mpsParCircuit hN mps) fMin (Finset.univ.image mpsOneHot)) ≤
      (16 * (χ : ℝ)) ^ (N + 1) := by
  classical
  unfold splitComplexOutBound
  split_ifs with hne
  · refine max_le hfMin (Finset.sup'_le _ _ fun z hz => ?_)
    obtain ⟨v, _, rfl⟩ := Finset.mem_image.mp hz
    exact Finset.sup'_le _ _ fun r _ => mpsParCircuit_splitComplex_le hN hχ mps hL hT hR v r
  · exact hfMin

end SplitBounds

/-! ## Part 4: Corollary 4 — Strict Expressive Separation (`Layer.IsSoftplus` NQS vs. MPS) -/

/-- Explicit depth-`1`, `L`-neuron ReLU MLP computing the exact log-amplitude
`(0, π ∑ r : Fin L, v_r · v_{L + r})` of `volumeLawRBM L` on `{0, 1}^{2L}`. -/
noncomputable def volumeLawReLULogAmp (L : ℕ) : Layer (2 * L) 2 :=
  Layer.shallow NN.relu
    (fun (r : Fin L) (i : Fin (2 * L)) => if i.val = r.val ∨ i.val = L + r.val then 1 else 0)
    (fun _ => -1)
    (fun (k : Fin 2) (_ : Fin L) => if k = 0 then 0 else Real.pi)

lemma volumeLawReLULogAmp_isReLUMLP (L : ℕ) : (volumeLawReLULogAmp L).IsReLUMLP :=
  Layer.shallow_isReLUMLP _ _ _

lemma volumeLawReLULogAmp_isReLU (L : ℕ) : (volumeLawReLULogAmp L).IsReLU :=
  (volumeLawReLULogAmp_isReLUMLP L).isReLU

lemma volumeLawReLULogAmp_depth (L : ℕ) : (volumeLawReLULogAmp L).depth = 1 :=
  Layer.shallow_depth _ _ _ _

lemma volumeLawReLULogAmp_numNeurons (L : ℕ) : (volumeLawReLULogAmp L).numNeurons = L := by
  simp [volumeLawReLULogAmp, Layer.shallow, Layer.linear, Layer.numNeurons]

private lemma sum_fin_two_mul_real {L : ℕ} (f : Fin (2 * L) → ℝ) :
    (∑ i : Fin (2 * L), f i) =
      ∑ r : Fin L, (f ⟨r.val, by omega⟩ + f ⟨L + r.val, by omega⟩) := by
  rw [← Finset.sum_add_sum_compl (leftHalf L), Finset.sum_add_distrib]
  congr 1
  · rw [← Finset.sum_coe_sort (leftHalf L)]
    exact (Fintype.sum_equiv (leftHalfEquiv L) _ _ fun _ => rfl).symm
  · rw [← Finset.sum_coe_sort (leftHalf L)ᶜ]
    exact (Fintype.sum_equiv (rightHalfEquiv L) _ _ fun _ => rfl).symm

private lemma relu_bit_and (a b : Fin 2) :
    NN.relu ((a : ℕ) + (b : ℕ) + (-1 : ℝ)) = (((a : ℕ) * (b : ℕ) : ℕ) : ℝ) := by
  fin_cases a <;> fin_cases b <;> norm_num [NN.relu]

/-- Exact evaluation of `volumeLawReLULogAmp L`: exponentiating its two-component output reproduces
`(volumeLawRBM L).eval v` identically for every configuration `v : Fin (2 * L) → Fin 2`. -/
theorem volumeLawReLULogAmp_eval_exp (L : ℕ) (v : Fin (2 * L) → Fin 2) :
    Complex.exp
      (((volumeLawReLULogAmp L).eval (bitEmbed v) 0 : ℂ) +
        Complex.I * ((volumeLawReLULogAmp L).eval (bitEmbed v) 1 : ℂ)) =
      (volumeLawRBM L).eval v := by
  have h0 : (volumeLawReLULogAmp L).eval (bitEmbed v) 0 = 0 := by
    simp [volumeLawReLULogAmp]
  have h1 : (volumeLawReLULogAmp L).eval (bitEmbed v) 1 =
      Real.pi * ((∑ r : Fin L,
        (v ⟨r.val, by omega⟩ : ℕ) * (v ⟨L + r.val, by omega⟩ : ℕ) : ℕ) : ℝ) := by
    simp only [volumeLawReLULogAmp, Layer.shallow_eval, Fin.one_eq_zero_iff, Nat.reduceEqDiff,
      ↓reduceIte, ← Finset.mul_sum, Nat.cast_sum]
    congr 1
    refine Finset.sum_congr rfl fun r _ => ?_
    have hinner :
        (∑ i : Fin (2 * L),
          (if i.val = r.val ∨ i.val = L + r.val then (1 : ℝ) else 0) * bitEmbed v i) =
        ((v ⟨r.val, by omega⟩ : ℕ) : ℝ) + ((v ⟨L + r.val, by omega⟩ : ℕ) : ℝ) := by
      rw [sum_fin_two_mul_real]
      rw [Finset.sum_eq_single r]
      · simp [bitEmbed]
      · intro k _ hkr
        have hk : k.val ≠ r.val := fun h => hkr (Fin.ext h)
        have h1' : k.val ≠ L + r.val := by omega
        have h2' : L + k.val ≠ r.val := by omega
        simp [hk, h1', h2']
      · intro h
        exact absurd (Finset.mem_univ r) h
    rw [hinner]
    exact relu_bit_and (v ⟨r.val, by omega⟩) (v ⟨L + r.val, by omega⟩)
  rw [h0, h1, volumeLawRBM_eval]
  set n : ℕ := ∑ r : Fin L, (v ⟨r.val, by omega⟩ : ℕ) * (v ⟨L + r.val, by omega⟩ : ℕ)
  have harg :
      ((0 : ℝ) : ℂ) + Complex.I * ((Real.pi * (n : ℝ) : ℝ) : ℂ) =
        (n : ℂ) * (Real.pi * Complex.I) := by
    push_cast
    ring
  rw [harg, Complex.exp_nat_mul, Complex.exp_pi_mul_I]

/-- **Corollary 4 of Sharir–Shashua–Carleo (2022) — Strict Expressive Separation between Softplus
NQS and MPS.**
For every chain half-length `L : ℕ` and every target precision `ε > 0`:
1. There exists a pure `Layer.IsSoftplus` network `net : Layer (2 * L) 2` of **depth `1`** and
   **`L` neurons** whose log-amplitude approximates `volumeLawRBM L` with fidelity
   `1 - ε ^ 2 ≤ fidelity (volumeLawRBM L).eval (fun v => exp (g_0 + i g_1))`;
2. No periodic MPS `T : MPSTensor 2 D` with `D ^ 2 < 2 ^ L` can represent `volumeLawRBM L` even
   up to an arbitrary global scalar `c : ℂ`;
3. No open-boundary MPS `mps : OpenMPS (2 * L) D` with `D < 2 ^ L` can represent `volumeLawRBM L`
   even up to an arbitrary global scalar `c : ℂ`. -/
theorem softplus_nqs_volumeLaw_beats_mps (L : ℕ) {ε : ℝ} (hε : 0 < ε) :
    (∃ net : Layer (2 * L) 2,
      net.IsSoftplus ∧
      net.depth = 1 ∧
      net.numNeurons = L ∧
      1 - ε ^ 2 ≤
        fidelity (volumeLawRBM L).eval (fun v =>
          Complex.exp ((net.eval (bitEmbed v) 0 : ℂ) +
            Complex.I * (net.eval (bitEmbed v) 1 : ℂ)))) ∧
    (∀ (D : ℕ), D ^ 2 < 2 ^ L → ∀ (T : MPSTensor 2 D) (c : ℂ),
      ∃ v : Fin (2 * L) → Fin 2, (volumeLawRBM L).eval v ≠ c * T.mpv v) ∧
    (∀ (D : ℕ), D < 2 ^ L → ∀ (mps : OpenMPS (2 * L) D) (c : ℂ),
      ∃ v : Fin (2 * L) → Fin 2, (volumeLawRBM L).eval v ≠ c * mps.eval v) := by
  refine ⟨?_, fun D hD T c => volumeLawRBM_not_mps hD T c, fun D hD mps c => ?_⟩
  · obtain ⟨net, hsp, hdepth, hneurons, _, hunif⟩ :=
      Layer.exists_softplus_approx_of_isReLU (volumeLawReLULogAmp_isReLU L)
        (by linarith : 0 < ε / 2)
    rw [volumeLawReLULogAmp_depth] at hdepth
    rw [volumeLawReLULogAmp_numNeurons] at hneurons
    refine ⟨net, hsp, hdepth, hneurons, ?_⟩
    let u : (Fin (2 * L) → Fin 2) → ℂ := fun v =>
      ((volumeLawReLULogAmp L).eval (bitEmbed v) 0 : ℂ) +
        Complex.I * ((volumeLawReLULogAmp L).eval (bitEmbed v) 1 : ℂ)
    let w : (Fin (2 * L) → Fin 2) → ℂ := fun v =>
      (net.eval (bitEmbed v) 0 : ℂ) + Complex.I * (net.eval (bitEmbed v) 1 : ℂ)
    have hdiff : ∀ v : Fin (2 * L) → Fin 2, ‖w v - u v‖ ≤ ε := fun v =>
      (complex_pair_norm_sub_le (net.eval (bitEmbed v))
        ((volumeLawReLULogAmp L).eval (bitEmbed v))).trans (by linarith [hunif (bitEmbed v)])
    have hψ_eq : (fun v : Fin (2 * L) → Fin 2 => Complex.exp (u v)) = (volumeLawRBM L).eval :=
      funext fun v => volumeLawReLULogAmp_eval_exp L v
    simpa only [hψ_eq, w] using exp_log_inf_norm_fidelity_ge hε.le hdiff
  · obtain ⟨v, hv⟩ := rbm_volumeLaw_exceeds_linearRNN hD (openMPSLinearRNNEquiv (2 * L) D mps) c
    exact ⟨v, by simpa only [openMPSLinearRNNEquiv_eval] using hv⟩

end NTC
end RigorousNN
