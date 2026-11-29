/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.DeepNarrow
import RigorousNN.FNN.DeepProduct
import RigorousNN.FNN.Memorization

/-!
# Memorization with Constant Width

Memorization does not require wide layers: `n` labelled points of `ℝ^d` are fitted exactly
by a ReLU network of width `4` and depth `n + 1`.

1. **Injective projection** (`exists_injective_projection`): finitely many distinct points
   of `ℝ^d` have pairwise distinct images under some linear functional.
2. **Narrow memorization** (`relu_memorization_narrow`): any `n` distinct points of `ℝ^d`
   with arbitrary real labels are fitted exactly by a ReLU network with `n + 1` hidden
   layers of width at most `4`.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

/-- Finitely many distinct points of `ℝ^d` have pairwise distinct images under some linear
functional. -/
theorem exists_injective_projection {d n : ℕ} (x : Fin n → Fin d → ℝ)
    (hx : Function.Injective x) :
    ∃ a : Fin d → ℝ, Function.Injective fun i : Fin n => ∑ k : Fin d, a k * x i k := by
  classical
  obtain ⟨a, ha⟩ := exists_separating_direction
    ((Finset.univ.filter fun p : Fin n × Fin n => p.1 ≠ p.2).image fun p => x p.1 - x p.2)
    (by
      intro v hv
      obtain ⟨p, hp, hpv⟩ := Finset.mem_image.mp hv
      have hne : p.1 ≠ p.2 := (Finset.mem_filter.mp hp).2
      rw [← hpv]
      exact sub_ne_zero.mpr (fun h => hne (hx h)))
  refine ⟨a, ?_⟩
  intro i j hij
  have hij' : ∑ k : Fin d, a k * x i k = ∑ k : Fin d, a k * x j k := hij
  by_contra hne
  have hnz := ha (x i - x j) (Finset.mem_image.mpr
    ⟨(i, j), Finset.mem_filter.mpr ⟨Finset.mem_univ _, hne⟩, rfl⟩)
  apply hnz
  have hsplit : ∑ k : Fin d, a k * (x i - x j) k =
      (∑ k : Fin d, a k * x i k) - ∑ k : Fin d, a k * x j k := by
    simp only [Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]
  rw [hsplit, hij', sub_self]

/-- **Memorization with constant width.** Any `n` distinct points of `ℝ^d` with arbitrary
real labels are fitted exactly by a ReLU multilayer perceptron with `n + 1` hidden layers
of width at most `4`. -/
theorem relu_memorization_narrow {d n : ℕ} (x : Fin n → Fin d → ℝ)
    (hx : Function.Injective x) (y : Fin n → ℝ) :
    ∃ net : Layer d 1, net.IsReLUMLP ∧ net.depth = n + 1 ∧ net.width ≤ 4 ∧
      ∀ i, net.eval (x i) 0 = y i := by
  classical
  obtain ⟨a, hz⟩ := exists_injective_projection x hx
  obtain ⟨m, hm, W₁, B₁, C₁, u, hnet, hu⟩ :=
    exists_relu_interpolant_along (d := 1) (fun _ => 1)
      (Function.extend (fun i : Fin n => ∑ k : Fin d, a k * x i k) y fun _ => 0)
      (Finset.univ.image fun i : Fin n => ∑ k : Fin d, a k * x i k)
  have hmn : m = n := by
    rw [hm, Finset.card_image_of_injective _ hz, Finset.card_univ, Fintype.card_fin]
  subst hmn
  obtain ⟨a₀, ha₀⟩ : ∃ a₀ : ℝ, ∀ i, a₀ ≤ ∑ k : Fin d, a k * x i k := by
    refine ⟨-∑ j, |∑ k : Fin d, a k * x j k|, fun i => ?_⟩
    have h1 : |∑ k : Fin d, a k * x i k| ≤ ∑ j, |∑ k : Fin d, a k * x j k| :=
      Finset.single_le_sum (f := fun j => |∑ k : Fin d, a k * x j k|)
        (fun j _ => abs_nonneg _) (Finset.mem_univ i)
    have h2 := (abs_le.mp (le_refl |∑ k : Fin d, a k * x i k|)).1
    linarith
  obtain ⟨deep, hrelu, hdepth, hw, hdeep⟩ := relu_deep_narrow_of_shallow W₁ B₁ C₁ a₀
  refine ⟨Layer.dense (fun _ : Fin 1 => a) (fun _ => 0) ⨟ deep, ⟨trivial, hrelu⟩, ?_, ?_,
    fun i => ?_⟩
  · change 0 + deep.depth = m + 1
    omega
  · change max 0 deep.width ≤ 4
    omega
  · have hP : (Layer.dense (fun _ : Fin 1 => a) (fun _ => 0)).eval (x i) =
        fun _ => ∑ k : Fin d, a k * x i k := by
      funext r
      change (∑ k : Fin d, a k * x i k) + 0 = ∑ k : Fin d, a k * x i k
      rw [add_zero]
    have h1 := hnet (fun _ => ∑ k : Fin d, a k * x i k)
    simp only [one_mul, Fin.sum_univ_one] at h1
    change deep.eval ((Layer.dense (fun _ : Fin 1 => a) (fun _ => 0)).eval (x i)) 0 = y i
    rw [hP, hdeep _ (ha₀ i), h1,
      hu _ (Finset.mem_image.mpr ⟨i, Finset.mem_univ i, rfl⟩)]
    exact hz.extend_apply y _ i

end FNN
end RigorousNN
