/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.FeatureInterpolation
import RigorousNN.FNN.PolynomialRidges
import RigorousNN.FNN.PolynomialObstruction
import RigorousNN.FNN.SeparatingProjection

/-! # Sharp activation threshold for finite interpolation

At N positive distinct sample sites one common width-N hidden layer permits
arbitrary scalar labels precisely when the continuous activation is either
nonpolynomial or a nonzero polynomial of degree at least N-1. The quantifiers
cover every set of N distinct sites in every finite real input dimension.
-/

namespace RigorousNN.FNN

open Set Submodule

/-- Hidden parameters may depend on the sample locations. They are fixed before
the labels are chosen, and the linear readout is uniquely determined. -/
def FixedSampleUniversal (σ : ℝ → ℝ) (N : ℕ) : Prop :=
  ∀ (d : ℕ) (x : Fin N ↪ (Fin d → ℝ)),
    ∃ (w : Fin N → Fin d → ℝ) (b : Fin N → ℝ), ∀ y : Fin N → ℝ,
      ∃! c : Fin N → ℝ, ∀ i, (NN.Layer.shallowScalar σ w b c).eval (x i) 0 = y i

/-- Polynomial ridge functions supply a basis of finite label space up to
the degree threshold, in any input dimension. -/
theorem polynomial_ridge_span {N d : ℕ} (p : Polynomial ℝ) (hp : p ≠ 0)
    (hN : N ≤ p.natDegree + 1) (x : Fin N ↪ (Fin d → ℝ)) :
    span ℝ (range (fun z : (Fin d → ℝ) × ℝ => fun i : Fin N =>
      p.eval ((∑ j, z.1 j * x i j) + z.2))) = ⊤ := by
  classical
  let ridge := fun z : (Fin d → ℝ) × ℝ => fun i : Fin N => p.eval ((∑ j, z.1 j * x i j) + z.2)
  let S := span ℝ (range ridge)
  change S = ⊤
  apply Submodule.dualAnnihilator_eq_bot_iff.mp
  apply (Submodule.eq_bot_iff _).mpr
  intro φ hφ
  let c (i : Fin N) := φ (Pi.single i 1)
  have expansion (v : Fin N → ℝ) : φ v = ∑ i, c i * v i := by
    have hv : ∑ i, v i • (Pi.single i 1 : Fin N → ℝ) = v := by
      funext j
      simp [Finset.sum_apply, Pi.single_apply, mul_ite]
    conv_lhs => rw [← hv, map_sum]
    simp [c, mul_comm]
  obtain ⟨w, hw⟩ := exists_separating_projection x
  let t (i : Fin N) := ∑ j, w j * x i j
  have annih (a b : ℝ) : ∑ i, c i * p.eval (a * t i + b) = 0 := by
    let z : (Fin d → ℝ) × ℝ := (fun j => a * w j, b)
    have h := (Submodule.mem_dualAnnihilator φ).mp hφ (ridge z) (subset_span ⟨z, rfl⟩)
    simpa only [expansion, ridge, z, t, Finset.mul_sum, mul_assoc] using h
  have hc := polynomial_ridge_annihilator p hp t hw hN c annih
  apply LinearMap.ext
  intro v
  rw [expansion, hc]
  simp

/-- A nonzero polynomial of degree at least N-1 interpolates all data at N sites. -/
theorem polynomial_fixed_sample {N : ℕ} (p : Polynomial ℝ) (hp : p ≠ 0)
    (hN : N ≤ p.natDegree + 1) : FixedSampleUniversal (fun t => p.eval t) N := by
  intro d x
  have h := exact_interpolation_of_span (fun t => p.eval t) x (polynomial_ridge_span p hp hN x)
  rw [Fintype.card_fin] at h
  exact h

theorem fixed_sample_zero (σ : ℝ → ℝ) : FixedSampleUniversal σ 0 := by
  intro d x
  exact ⟨Fin.elim0, Fin.elim0, fun _ => ⟨Fin.elim0, fun i => Fin.elim0 i,
    fun _ _ => Subsingleton.elim _ _⟩⟩

/-- Complete classification at any positive sample size. The right-hand
condition is vacuous for a nonpolynomial activation. For a polynomial
activation it asserts nonvanishing and the exact degree threshold. -/
theorem fixed_sample_universal_iff (σ : ℝ → ℝ) (hσ : Continuous σ) (m : ℕ) :
    FixedSampleUniversal σ (m + 1) ↔ ∀ p : Polynomial ℝ, (∀ t, σ t = p.eval t) →
      p ≠ 0 ∧ m ≤ p.natDegree := by
  constructor
  · intro hall p hp
    let t (i : Fin (m + 1)) : ℝ := i.val
    have ht : StrictMono t := fun _ _ h => Nat.cast_lt.mpr h
    let x : Fin (m + 1) ↪ (Fin 1 → ℝ) :=
      ⟨fun i _ => t i, fun _ _ h => ht.injective (congrFun h 0)⟩
    obtain ⟨w, b, hd⟩ := hall 1 x
    obtain ⟨c, hc, _⟩ := hd (fun i => (-1 : ℝ) ^ i.val)
    let net := NN.Layer.shallowScalar σ w b c
    have hfit : (fun z => net.eval z 0) ∈ fnnSpace 1 σ := ⟨_, w, b, c, fun _ => rfl⟩
    constructor
    · intro hz
      have hn := eq_zero_of_zero_activation (fun t => by simpa [hz] using hp t) hfit
      have he := (congrFun hn (x 0)).symm.trans (hc 0)
      norm_num at he
    · by_contra! hl
      obtain ⟨i, hi⟩ := polynomial_alternating_error hp hl t ht hfit
      change 1 ≤ |(-1 : ℝ) ^ i.val - (NN.Layer.shallowScalar σ w b c).eval (x i) 0| at hi
      rw [hc i, sub_self, abs_zero] at hi
      linarith
  · intro condition
    by_cases h : ∃ p : Polynomial ℝ, ∀ t, σ t = p.eval t
    · obtain ⟨p, hp⟩ := h
      obtain ⟨hn, hdeg⟩ := condition p hp
      rw [funext hp]
      exact polynomial_fixed_sample p hn (by omega)
    · intro d x
      have he := exact_interpolation_fixed_features hσ h x
      rw [Fintype.card_fin] at he
      exact he

/-- For this continuous ridge-network family, exact interpolation with a common
dictionary at every finite sample size is equivalent to uniform approximation
of all continuous targets on every compact domain. -/
theorem all_finite_interpolation_iff_compact_uat (σ : ℝ → ℝ) (hσ : Continuous σ) :
    (∀ n, FixedSampleUniversal σ n) ↔
      ∀ (d : ℕ), 1 ≤ d → ∀ (K : Set (Fin d → ℝ)), IsCompact K →
        ∀ (f : (Fin d → ℝ) → ℝ), ContinuousOn f K → ∀ {ε : ℝ}, 0 < ε →
          ∃ u ∈ fnnSpace d σ, ∀ x ∈ K, |f x - u x| < ε := by
  rw [llps_uat hσ]
  constructor
  · rintro h ⟨p, hp⟩
    have bad := ((fixed_sample_universal_iff σ hσ (p.natDegree + 1)).mp (h _) p hp).2
    omega
  · intro h n
    cases n with
    | zero => exact fixed_sample_zero σ
    | succ m => exact (fixed_sample_universal_iff σ hσ m).mpr fun p hp => (h ⟨p, hp⟩).elim

end RigorousNN.FNN
