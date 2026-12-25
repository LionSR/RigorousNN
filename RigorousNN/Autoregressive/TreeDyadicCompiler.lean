/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TreeCanonicalCompiler
import RigorousNN.Autoregressive.ReLUCompiler
import RigorousNN.FNN.DyadicProductApproximation

/-!
# Logarithmic accuracy cost for general binary tensor trees

Binary tensor trees of any gauge admit ordinary ReLU approximants with a
uniform amplitude error decreasing geometrically in the refinement count.
-/

namespace RigorousNN.Autoregressive.TreeTensor

open RigorousNN.FNN
noncomputable section

/-- Refining the multiplication gates in depth reduces the uniform amplitude
error geometrically at linear cost in the refinement count. -/
theorem exists_relu_deep_approx {n D : ℕ} {S : Finset (Fin n)} (k : ℕ)
    (t : TreeTensor n D S) (ht : t.Contractive) (b : Fin D → ℂ) :
    ∃ F : IndexedMLP n 2 (t.height * k),
      F.hiddenUnits ≤ 24 * t.branchCount * D ^ 2 * k + 4 * D * k * t.branchCount ^ 2 ∧
      ∀ v, let out := F.eval relu (bitEmbed v)
           ‖(⟨out 0, out 1⟩ : ℂ) - t.eval b v‖ ≤
             bondNorm b * (16 * t.branchCount * D * (1 / 4 : ℝ) ^ k) := by
  obtain ⟨U, hU, hu⟩ := exists_deep_relu_outer_product (D + D) (D + D) k
  obtain ⟨F, hs, he⟩ := exists_relu_from_outer_product U _ (by positivity) hu t ht b
  refine ⟨F, hs.trans_eq (by rw [hU]; ring), fun v => (he v).trans_eq ?_⟩
  ring

/-- A depth-accuracy tradeoff for every binary TTN, with no local coefficient
bounds. Increasing k by one divides the error bound by four and adds one
copy of each vertex's ReLU multiplication circuitry. -/
theorem exists_relu_tree_exponential_accuracy {n D : ℕ} (k : ℕ) (t : TreeTensor n D Finset.univ)
    (b : Fin D → ℂ) :
    ∃ F : IndexedMLP n 2 (t.height * k),
      F.hiddenUnits ≤ 24 * (n - 1) * D ^ 2 * k + 4 * D * k * (n - 1) ^ 2 ∧
      ∀ v, let out := F.eval relu (bitEmbed v)
           ‖(⟨out 0, out 1⟩ : ℂ) - t.eval b v‖ ≤
             bondNorm (t.eval b) * (16 * ((n - 1 : ℕ) : ℝ) * D * (1 / 4 : ℝ) ^ k) := by
  obtain ⟨s, c, hs, _, hh, he, hn⟩ := exists_contractive_gauge t b
  have h := s.branchCount_add_one
  simp only [Finset.card_univ, Fintype.card_fin] at h
  have hcount : s.branchCount = n - 1 := by omega
  have hx := exists_relu_deep_approx k s hs c
  rw [hh, hn, hcount, he] at hx
  exact hx

/-- A sufficient number of tent-map refinements for a unit target. -/
def precisionDepth (B D : ℕ) (ε : ℝ) : ℕ :=
  Nat.clog 4 ⌈16 * (B : ℝ) * D / ε⌉₊

private lemma precisionDepth_spec (B D : ℕ) (ε : ℝ) (hε : 0 < ε) :
    16 * (B : ℝ) * D * (1 / 4 : ℝ) ^ (precisionDepth B D ε) ≤ ε := by
  let a := 16 * (B : ℝ) * D
  let k := precisionDepth B D ε
  change a * (1 / 4 : ℝ) ^ k ≤ ε
  have hpow : (⌈a / ε⌉₊ : ℝ) ≤ (4 : ℝ) ^ k := by
    exact_mod_cast Nat.le_pow_clog (b := 4) (by decide) ⌈a / ε⌉₊
  have ha := (div_le_iff₀ hε).mp ((Nat.le_ceil (a / ε)).trans hpow)
  rw [div_pow, one_pow, ← mul_div_assoc, mul_one]
  exact (div_le_iff₀ (by positivity)).mpr (by linarith)

/-- At unit physical norm, the hidden depth and total neuron count depend
logarithmically on inverse uniform amplitude accuracy. -/
theorem exists_relu_unit_tree_logarithmic {n D : ℕ} (t : TreeTensor n D Finset.univ)
    (b : Fin D → ℂ) (hunit : bondNorm (t.eval b) = 1) (ε : ℝ) (hε : 0 < ε) :
    let k := precisionDepth (n - 1) D ε
    ∃ F : IndexedMLP n 2 (t.height * k),
      F.hiddenUnits ≤ 24 * (n - 1) * D ^ 2 * k + 4 * D * k * (n - 1) ^ 2 ∧
      ∀ v, let out := F.eval relu (bitEmbed v)
           ‖(⟨out 0, out 1⟩ : ℂ) - t.eval b v‖ ≤ ε := by
  let a := 16 * ((n - 1 : ℕ) : ℝ) * D
  let k := precisionDepth (n - 1) D ε
  obtain ⟨F, hs, he⟩ := exists_relu_tree_exponential_accuracy k t b
  refine ⟨F, hs, fun v => (he v).trans ?_⟩
  rw [hunit, one_mul]
  change a * (1 / 4 : ℝ) ^ k ≤ ε
  exact precisionDepth_spec _ _ _ hε

private lemma cube_norm_le {n : ℕ} (z : (Fin n → Fin 2) → ℂ) (a : ℝ)
    (hz : ∀ v, ‖z v‖ ≤ a) : bondNorm z ≤ (4 : ℝ) ^ ((n + 3) / 4) * a := by
  have ha : 0 ≤ a := (norm_nonneg _).trans (hz 0)
  let j := (n + 3) / 4
  have hcard : (2 : ℝ) ^ n ≤ (4 ^ j) ^ 2 := by
    calc (2 : ℝ) ^ n ≤ 2 ^ (4 * j) := pow_le_pow_right₀ (by norm_num) (by dsimp [j]; omega)
         _ = 16 ^ j := by rw [pow_mul]; norm_num
         _ = _ := by rw [← pow_mul, Nat.mul_comm j 2, pow_mul]; norm_num
  apply (sq_le_sq₀ (norm_nonneg _) (by positivity)).mp
  rw [EuclideanSpace.norm_sq_eq, mul_pow]
  calc ∑ v, ‖z v‖ ^ 2 ≤ ∑ _v : Fin n → Fin 2, a ^ 2 :=
           Finset.sum_le_sum fun v _ => (sq_le_sq₀ (norm_nonneg _) ha).mpr (hz v)
       _ = (2 : ℝ) ^ n * a ^ 2 := by simp [nsmul_eq_mul]
       _ ≤ _ := mul_le_mul_of_nonneg_right hcard (sq_nonneg _)

/-- Relative global Euclidean approximation of any TTN wavefunction.
Adding ceil(n/4) refinements compensates for the square root of the binary
cube size. The bound includes the zero state. -/
theorem exists_relu_tree_relative_l2 {n D : ℕ} (t : TreeTensor n D Finset.univ)
    (b : Fin D → ℂ) (ε : ℝ) (hε : 0 < ε) :
    let k := (n + 3) / 4 + precisionDepth (n - 1) D ε
    ∃ F : IndexedMLP n 2 (t.height * k),
      F.hiddenUnits ≤ 24 * (n - 1) * D ^ 2 * k + 4 * D * k * (n - 1) ^ 2 ∧
      bondNorm (reluAmplitude F - t.eval b) ≤ bondNorm (t.eval b) * ε := by
  let j := (n + 3) / 4
  let p := precisionDepth (n - 1) D ε
  let r := bondNorm (t.eval b)
  let a := 16 * ((n - 1 : ℕ) : ℝ) * D
  have hr : 0 ≤ r := norm_nonneg _
  have ha : 0 ≤ a := by dsimp [a]; positivity
  obtain ⟨F, hs, hF⟩ := exists_relu_tree_exponential_accuracy (j + p) t b
  refine ⟨F, hs, (cube_norm_le _ (r * (a * (1 / 4 : ℝ) ^ (j + p))) hF).trans ?_⟩
  have hbase := precisionDepth_spec (n - 1) D ε hε
  change a * (1 / 4 : ℝ) ^ p ≤ ε at hbase
  calc (4 : ℝ) ^ j * (r * (a * (1 / 4 : ℝ) ^ (j + p))) = r * (a * (1 / 4 : ℝ) ^ p) := by
         rw [pow_add, div_pow, one_pow]
         field_simp
       _ ≤ _ := mul_le_mul_of_nonneg_left hbase hr

/-- A native ReLU MLP approximates a tree tensor in relative Euclidean error
with explicit activation depth and total neuron count. -/
theorem exists_layer_tree_relative_l2 {n D : ℕ} (t : TreeTensor n D Finset.univ)
    (b : Fin D → ℂ) (ε : ℝ) (hε : 0 < ε) :
    let k := (n + 3) / 4 + precisionDepth (n - 1) D ε
    ∃ P : NN.Layer n 2, P.IsReLUMLP ∧ P.depth = t.height * k ∧
      P.numNeurons ≤ 24 * (n - 1) * D ^ 2 * k + 4 * D * k * (n - 1) ^ 2 ∧
      bondNorm ((fun v => (⟨P.eval (bitEmbed v) 0, P.eval (bitEmbed v) 1⟩ : ℂ)) - t.eval b)
        ≤ bondNorm (t.eval b) * ε := by
  obtain ⟨P, hs, he⟩ := exists_relu_tree_relative_l2 t b ε hε
  refine ⟨P.toLayer NN.relu, P.toLayer_isReLUMLP, P.toLayer_depth NN.relu, ?_, he⟩
  simpa only [IndexedMLP.toLayer_numNeurons] using hs

end
end RigorousNN.Autoregressive.TreeTensor
