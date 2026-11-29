/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.LLPS

/-!
# A common feature basis for exact finite interpolation

For a continuous non-polynomial activation, one hidden layer can be chosen
once for a fixed set of distinct inputs. Varying just the linear readout
interpolates every labeling. The width equals the number of inputs, which is
the least possible width for a fixed linear dictionary.
-/

namespace RigorousNN.FNN

open scoped BigOperators
open Set Submodule

/-- The evaluated dictionary of single neurons spans all label vectors on any
finite sample set, including the empty set and dimension zero. -/
theorem span_sampled_ridges {ι : Type*} [Finite ι] {d : ℕ}
    {σ : ℝ → ℝ} (hσ : Continuous σ)
    (hnp : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t)
    (x : ι ↪ (Fin d → ℝ)) :
    span ℝ (range (fun p : (Fin d → ℝ) × ℝ => fun i : ι =>
      σ ((∑ j, p.1 j * x i j) + p.2))) = ⊤ := by
  classical
  let _ := Fintype.ofFinite ι
  let ridge := fun p : (Fin d → ℝ) × ℝ => fun i : ι => σ ((∑ j, p.1 j * x i j) + p.2)
  let S := span ℝ (range ridge)
  change S = ⊤
  apply top_unique
  intro y _
  change y ∈ (S : Set (ι → ℝ))
  rw [← S.closed_of_finiteDimensional.closure_eq, Metric.mem_closure_iff]
  intro ε hε
  let target := Function.extend x y (fun _ => 0)
  have hfinite := Set.finite_range x
  obtain ⟨u, ⟨m, net, hnet⟩, hu⟩ := uat_of_oneDim
    (fun a b g hg _ hδ => llps_oneDim_uat hσ hnp a b g hg hδ)
    hfinite.isCompact target (hfinite.continuousOn _) hε
  refine ⟨fun i => u (x i), ?_, (dist_pi_lt_iff hε).2 (fun i => ?_)⟩
  · have hsum : (fun i => u (x i)) =
        ∑ k, net.outWeights k • ridge (net.weights k, net.biases k) := by
      ext i
      rw [← hnet]
      simp [SingleHiddenLayer.eval, ridge, Finset.sum_apply]
    rw [hsum]
    exact S.sum_mem fun k _ => S.smul_mem _ (subset_span ⟨_, rfl⟩)
  · simpa [Real.dist_eq, target, x.injective.extend_apply] using hu (x i) (mem_range_self i)

/-- Extract a minimal feature dictionary from a sampled ridge family that
spans the full label space. -/
theorem exact_interpolation_of_span {ι : Type*} [Fintype ι] {d : ℕ}
    (σ : ℝ → ℝ) (x : ι ↪ (Fin d → ℝ))
    (hspan : span ℝ (range (fun p : (Fin d → ℝ) × ℝ => fun i : ι =>
      σ ((∑ j, p.1 j * x i j) + p.2))) = ⊤) :
    ∃ (w : Fin (Fintype.card ι) → Fin d → ℝ) (b : Fin (Fintype.card ι) → ℝ),
      ∀ y : ι → ℝ, ∃! c : Fin (Fintype.card ι) → ℝ, ∀ i,
        (SingleHiddenLayer.mk w b c).eval σ (x i) = y i := by
  classical
  let ridge := fun p : (Fin d → ℝ) × ℝ => fun i : ι => σ ((∑ j, p.1 j * x i j) + p.2)
  change span ℝ (range ridge) = ⊤ at hspan
  have hb := Submodule.exists_fun_fin_finrank_span_eq ℝ (range ridge)
  rw [hspan, finrank_top, Module.finrank_pi] at hb
  obtain ⟨F, hF, htop, hind⟩ := hb
  choose p hp using hF
  refine ⟨fun k => (p k).1, fun k => (p k).2, fun y => ?_⟩
  obtain ⟨c, hc⟩ := (LinearMap.range_eq_top.mp
    ((Fintype.range_linearCombination ℝ F).trans htop)) y
  refine ⟨c, fun i => ?_, fun other hother => ?_⟩
  · simpa [SingleHiddenLayer.eval, Fintype.linearCombination_apply, Finset.sum_apply,
      ← hp, ridge] using congrFun hc i
  · apply linearIndependent_iff_injective_fintypeLinearCombination.mp hind
    rw [hc]
    ext i
    simpa [SingleHiddenLayer.eval, Fintype.linearCombination_apply, Finset.sum_apply,
      ← hp, ridge] using hother i

/-- One fixed hidden layer of exactly `card ι` neurons admits a readout for
every labeling. The weights and biases are selected before the labels. -/
theorem exact_interpolation_fixed_features {ι : Type*} [Fintype ι] {d : ℕ}
    {σ : ℝ → ℝ} (hσ : Continuous σ)
    (hnp : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t)
    (x : ι ↪ (Fin d → ℝ)) :
    ∃ (w : Fin (Fintype.card ι) → Fin d → ℝ) (b : Fin (Fintype.card ι) → ℝ),
      ∀ y : ι → ℝ, ∃! c : Fin (Fintype.card ι) → ℝ, ∀ i,
        (SingleHiddenLayer.mk w b c).eval σ (x i) = y i :=
  exact_interpolation_of_span σ x (span_sampled_ridges hσ hnp x)

/-- Any fixed width-`m` feature map with a linear readout needs `m ≥ card ι`
to realize all scalar label vectors, irrespective of the activation. -/
theorem width_least_for_fixed_features {ι : Type*} [Fintype ι] {m : ℕ}
    (features : Fin m → ι → ℝ)
    (h : ∀ y : ι → ℝ, ∃ c : Fin m → ℝ, ∀ i, ∑ k, c k * features k i = y i) :
    Fintype.card ι ≤ m := by
  classical
  have hsurj : Function.Surjective (Fintype.linearCombination ℝ features) := by
    intro y
    obtain ⟨c, hc⟩ := h y
    refine ⟨c, funext fun i => ?_⟩
    simpa [Fintype.linearCombination_apply, Finset.sum_apply] using hc i
  simpa using LinearMap.finrank_le_finrank_of_surjective hsurj

end RigorousNN.FNN
