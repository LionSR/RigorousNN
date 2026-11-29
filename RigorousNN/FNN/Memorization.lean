/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.DepthSeparation

/-!
# Finite-Sample Expressivity of ReLU Networks (Memorization)

This file proves that overparameterized ReLU networks interpolate arbitrary labels, and
bounds from below the size needed to do so.

1. **Separating direction** (`exists_separating_direction`): finitely many nonzero vectors
   of `ℝ^d` have a common linear functional that vanishes on none of them.
2. **Interpolation along a direction** (`exists_relu_interpolant_along`): for every finite
   set `s ⊂ ℝ` and every target `f`, a single-hidden-layer ReLU network of width `|s|` that
   depends on its input `x` only through `∑ i, a i * x i` matches `f` at every point
   projecting into `s`.
3. **Memorization** (`relu_memorization`): any `n` distinct points of `ℝ^d` with arbitrary
   real labels are fitted exactly by a single-hidden-layer ReLU network of width `n`
   (Zhang, Bengio, Hardt, Recht and Vinyals).
4. **Symmetric functions** (`symmetric_function_exact_relu`): every function of the Hamming
   weight of `n` bits is computed exactly by a single-hidden-layer ReLU network of width
   `n + 1`.
5. **Capacity bound** (`DeepFNN.alternating_labels_bound`): a scalar ReLU network with `L`
   hidden layers of width at most `m` that fits the alternating labels `0, 1, 0, 1, …` on
   the `2 N + 1` points `0, 1, …, 2 N` satisfies `N + 1 ≤ (m + 1) ^ L`.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

/-! ## A linear functional separating finitely many points -/

/-- Finitely many nonzero vectors admit a linear functional vanishing on none of them. -/
theorem exists_separating_direction {d : ℕ} (V : Finset (Fin d → ℝ))
    (hV : ∀ v ∈ V, v ≠ 0) :
    ∃ a : Fin d → ℝ, ∀ v ∈ V, ∑ i : Fin d, a i * v i ≠ 0 := by
  classical
  induction V using Finset.induction_on with
  | empty => exact ⟨0, fun v hv => absurd hv (Finset.notMem_empty v)⟩
  | insert v V hvV ih =>
    obtain ⟨a, ha⟩ := ih (fun u hu => hV u (Finset.mem_insert_of_mem hu))
    have hv0 : v ≠ 0 := hV v (Finset.mem_insert_self v V)
    obtain ⟨k, hk⟩ : ∃ k, v k ≠ 0 := by
      by_contra hcon
      apply hv0
      funext k
      by_contra hk
      exact hcon ⟨k, hk⟩
    obtain ⟨t, ht⟩ := Infinite.exists_notMem_finset
      ((insert v V).image fun u => -(∑ i : Fin d, a i * u i) / u k)
    refine ⟨fun i => a i + if i = k then t else 0, fun u hu => ?_⟩
    have hsum : ∑ i : Fin d, (a i + if i = k then t else 0) * u i =
        (∑ i : Fin d, a i * u i) + t * u k := by
      simp [add_mul, Finset.sum_add_distrib]
    rw [hsum]
    intro h0
    by_cases huk : u k = 0
    · rw [huk, mul_zero, add_zero] at h0
      rcases Finset.mem_insert.mp hu with huv | huV
      · rw [huv] at huk
        exact hk huk
      · exact ha u huV h0
    · apply ht
      refine Finset.mem_image.mpr ⟨u, hu, ?_⟩
      rw [div_eq_iff huk]
      linarith

/-! ## Interpolation along a direction -/

/-- **One-dimensional ReLU interpolation along a direction.** For every finite set
`s ⊂ ℝ` and target `f`, there is a single-hidden-layer ReLU network of width `|s|` on
`ℝ^d`, depending on its input `x` only through `∑ i, a i * x i`, whose profile `u`
coincides with `f` on `s`. -/
theorem exists_relu_interpolant_along {d : ℕ} (a : Fin d → ℝ) (f : ℝ → ℝ) (s : Finset ℝ) :
    ∃ m : ℕ, m = s.card ∧ ∃ (net : SingleHiddenLayer d m) (u : ℝ → ℝ),
      (∀ x : Fin d → ℝ, net.eval relu x = u (∑ i : Fin d, a i * x i)) ∧
        ∀ τ ∈ s, u τ = f τ := by
  induction s using Finset.induction_on_max with
  | empty =>
    exact ⟨0, rfl, ⟨fun j => j.elim0, fun j => j.elim0, fun j => j.elim0⟩, fun _ => 0,
      fun x => by simp [SingleHiddenLayer.eval],
      fun τ hτ => absurd hτ (Finset.notMem_empty τ)⟩
  | insert t s hmax ih =>
    obtain ⟨m, hm, net, u, hnet, hu⟩ := ih
    have hts : t ∉ s := fun h => lt_irrefl t (hmax t h)
    obtain ⟨b, hb, hbt⟩ : ∃ b : ℝ, (∀ τ ∈ s, τ ≤ b) ∧ b < t := by
      rcases s.eq_empty_or_nonempty with hs | hs
      · refine ⟨t - 1, fun τ hτ => ?_, by linarith⟩
        rw [hs] at hτ
        exact absurd hτ (Finset.notMem_empty τ)
      · obtain ⟨μ, hμ, hμmax⟩ := Finset.exists_max_image s id hs
        exact ⟨μ, fun τ hτ => hμmax τ hτ, hmax μ hμ⟩
    have htb : t - b ≠ 0 := (sub_pos.mpr hbt).ne'
    have hc : (f t - u t) / (t - b) * (t + -b) = f t - u t := by
      rw [← sub_eq_add_neg]
      exact div_mul_cancel₀ _ htb
    refine ⟨m + 1, by rw [Finset.card_insert_of_notMem hts, hm],
      ⟨Fin.cons a net.weights, Fin.cons (-b) net.biases,
        Fin.cons ((f t - u t) / (t - b)) net.outWeights⟩,
      fun τ => u τ + (f t - u t) / (t - b) * relu (τ + -b), fun x => ?_, fun τ hτ => ?_⟩
    · have h := hnet x
      simp only [SingleHiddenLayer.eval] at h ⊢
      rw [Fin.sum_univ_succ]
      simp only [Fin.cons_zero, Fin.cons_succ]
      rw [h]
      ring
    · change u τ + (f t - u t) / (t - b) * relu (τ + -b) = f τ
      rcases Finset.mem_insert.mp hτ with h | hτs
      · have hnn : (0 : ℝ) ≤ t + -b := by linarith
        rw [h, relu_of_nonneg hnn, hc]
        ring
      · have hnp : τ + -b ≤ 0 := by linarith [hb τ hτs]
        rw [relu_of_nonpos hnp, hu τ hτs]
        ring

/-! ## Memorization -/

/-- **Finite-sample expressivity (memorization).** Any `n` distinct points of `ℝ^d` with
arbitrary real labels are fitted exactly by a single-hidden-layer ReLU network of width
`n`. -/
theorem relu_memorization {d n : ℕ} (x : Fin n → Fin d → ℝ) (hx : Function.Injective x)
    (y : Fin n → ℝ) :
    ∃ net : SingleHiddenLayer d n, ∀ i, net.eval relu (x i) = y i := by
  classical
  obtain ⟨a, ha⟩ := exists_separating_direction
    ((Finset.univ.filter fun p : Fin n × Fin n => p.1 ≠ p.2).image fun p => x p.1 - x p.2)
    (by
      intro v hv
      obtain ⟨p, hp, hpv⟩ := Finset.mem_image.mp hv
      have hne : p.1 ≠ p.2 := (Finset.mem_filter.mp hp).2
      rw [← hpv]
      exact sub_ne_zero.mpr (fun h => hne (hx h)))
  have hz : Function.Injective fun i : Fin n => ∑ k : Fin d, a k * x i k := by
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
  obtain ⟨m, hm, net, u, hnet, hu⟩ := exists_relu_interpolant_along a
    (Function.extend (fun i : Fin n => ∑ k : Fin d, a k * x i k) y fun _ => 0)
    (Finset.univ.image fun i : Fin n => ∑ k : Fin d, a k * x i k)
  have hmn : m = n := by
    rw [hm, Finset.card_image_of_injective _ hz, Finset.card_univ, Fintype.card_fin]
  subst hmn
  refine ⟨net, fun i => ?_⟩
  rw [hnet (x i), hu (∑ k : Fin d, a k * x i k)
    (Finset.mem_image.mpr ⟨i, Finset.mem_univ i, rfl⟩)]
  exact hz.extend_apply y _ i

/-- **Permutation-symmetric functions of `n` bits need only `n + 1` neurons.** Every
function of the Hamming weight, in particular the amplitudes of every real symmetric
`n`-qubit state (`W`, GHZ, Dicke states and their superpositions), is computed exactly on
`{0, 1}^n` by a single-hidden-layer ReLU network of width `n + 1`. -/
theorem symmetric_function_exact_relu (n : ℕ) (f : ℕ → ℝ) :
    ∃ net : SingleHiddenLayer n (n + 1), ∀ v : Fin n → Fin 2,
      net.eval relu (fun i => ((v i : ℕ) : ℝ)) = f (∑ i : Fin n, (v i : ℕ)) := by
  classical
  obtain ⟨m, hm, net, u, hnet, hu⟩ := exists_relu_interpolant_along (d := n) (fun _ => 1)
    (Function.extend (Nat.cast : ℕ → ℝ) f fun _ => 0)
    ((Finset.range (n + 1)).image (Nat.cast : ℕ → ℝ))
  have hmn : m = n + 1 := by
    rw [hm, Finset.card_image_of_injective _ Nat.cast_injective, Finset.card_range]
  subst hmn
  refine ⟨net, fun v => ?_⟩
  have hle : ∑ i : Fin n, (v i : ℕ) ≤ n :=
    (Finset.sum_le_sum fun i _ => Nat.le_of_lt_succ (v i).isLt).trans (by simp)
  have h1 := hnet (fun i => ((v i : ℕ) : ℝ))
  simp only [one_mul] at h1
  rw [← Nat.cast_sum] at h1
  rw [h1, hu _ (Finset.mem_image.mpr
    ⟨_, Finset.mem_range.mpr (Nat.lt_succ_of_le hle), rfl⟩)]
  exact Nat.cast_injective.extend_apply f _ _

/-! ## Capacity bound -/

/-- **Memorization capacity bound.** A scalar ReLU network with `L` hidden layers of width
at most `m` that fits the alternating labels `0, 1, 0, 1, …` on the points `0, 1, …, 2 N`
satisfies `N + 1 ≤ (m + 1) ^ L`. -/
theorem DeepFNN.alternating_labels_bound {L m N : ℕ} (net : DeepFNN 1 1 L)
    (hw : net.maxWidth ≤ m)
    (hfit : ∀ j : ℕ, j ≤ 2 * N →
      net.eval relu (fun _ => (j : ℝ)) 0 = ((j % 2 : ℕ) : ℝ)) :
    N + 1 ≤ (m + 1) ^ L := by
  obtain ⟨T, hTcard, hT⟩ := net.isCPWA_scalar hw
  have hN : N ≤ T.card := by
    refine hT.card_ge_of_alternating (fun j : ℕ => (j : ℝ)) Nat.strictMono_cast N (1 / 2)
      (fun i hi => ?_) (fun i hi => ?_)
    · have h := hfit (2 * i) (by omega)
      have hmod : 2 * i % 2 = 0 := by omega
      rw [hmod] at h
      change net.eval relu (fun _ => ((2 * i : ℕ) : ℝ)) 0 < 1 / 2
      rw [h]
      norm_num
    · have h := hfit (2 * i + 1) (by omega)
      have hmod : (2 * i + 1) % 2 = 1 := by omega
      rw [hmod] at h
      change 1 / 2 < net.eval relu (fun _ => ((2 * i + 1 : ℕ) : ℝ)) 0
      rw [h]
      norm_num
  omega

end FNN
end RigorousNN
