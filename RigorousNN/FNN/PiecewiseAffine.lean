/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.DepthSeparation

/-!
# Shallow ReLU Networks are Exactly the Continuous Piecewise-Affine Functions

In one variable, the number of breakpoints of a continuous piecewise-affine function is
exactly the width of the single-hidden-layer ReLU network needed to represent it, up to an
affine term.

1. **Representation** (`IsCPWA.exists_shallow_relu`): a continuous piecewise-affine
   function with breakpoint set `S` equals an affine function plus a single-hidden-layer
   ReLU network of width `|S|`, one neuron `relu (x - t)` per breakpoint `t`.
2. **Converse** (`isCPWA_affine_add_shallow`): an affine function plus a
   single-hidden-layer ReLU network of width `m` is continuous piecewise affine with at
   most `m` breakpoints.
3. **Characterization** (`isCPWA_iff_shallow_relu`): `f` has at most `n` breakpoints if
   and only if `f` is an affine function plus a single-hidden-layer ReLU network of width
   at most `n`.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

open RigorousNN.NN

/-- An affine function is continuous piecewise affine with any breakpoint set. -/
lemma isCPWA_affine (a b : ℝ) (S : Finset ℝ) : IsCPWA (fun x : ℝ => a * x + b) S :=
  fun _ _ _ _ => ⟨a, b, fun _ _ _ => rfl⟩

/-- Sums of functions sharing a breakpoint set share that breakpoint set. -/
lemma IsCPWA.add {f g : ℝ → ℝ} {S : Finset ℝ} (hf : IsCPWA f S) (hg : IsCPWA g S) :
    IsCPWA (fun x => f x + g x) S := by
  intro p q hpq hS
  obtain ⟨c, d, h⟩ := hf p q hpq hS
  obtain ⟨c', d', h'⟩ := hg p q hpq hS
  refine ⟨c + c', d + d', fun x hpx hxq => ?_⟩
  change f x + g x = (c + c') * x + (d + d')
  rw [h x hpx hxq, h' x hpx hxq]
  ring

/-- Appending one neuron to a single-hidden-layer network on `ℝ`. -/
lemma shallowScalar_eval_cons_one {m : ℕ} (σ : ℝ → ℝ) (W : Fin m → Fin 1 → ℝ)
    (B C : Fin m → ℝ) (w β c x : ℝ) :
    (Layer.shallowScalar σ (Fin.cons (fun _ => w) W : Fin (m + 1) → Fin 1 → ℝ)
        (Fin.cons β B : Fin (m + 1) → ℝ) (Fin.cons c C : Fin (m + 1) → ℝ)).eval
        (fun _ => x) 0 =
      c * σ (w * x + β) + (Layer.shallowScalar σ W B C).eval (fun _ => x) 0 := by
  simp only [Layer.shallowScalar_eval]
  rw [Fin.sum_univ_succ]
  simp only [Fin.cons_zero, Fin.cons_succ, Fin.sum_univ_one]

/-- **Representation.** A continuous piecewise-affine function with breakpoint set `S` is
an affine function plus a single-hidden-layer ReLU network of width `|S|`. -/
theorem IsCPWA.exists_shallow_relu (S : Finset ℝ) : ∀ f : ℝ → ℝ, IsCPWA f S →
    ∃ m : ℕ, m = S.card ∧ ∃ (W : Fin m → Fin 1 → ℝ) (B C : Fin m → ℝ) (a b : ℝ),
      ∀ x : ℝ, f x = a * x + b + (Layer.shallowScalar relu W B C).eval (fun _ => x) 0 := by
  induction S using Finset.induction_on_max with
  | empty =>
    intro f hf
    obtain ⟨cd, hcd⟩ := hf.exists_affine_on Set.univ
      (fun _ _ _ _ _ s hs => absurd hs (Finset.notMem_empty s))
    refine ⟨0, rfl, fun j => j.elim0, fun j => j.elim0, fun j => j.elim0, cd.1, cd.2,
      fun x => ?_⟩
    rw [hcd x (Set.mem_univ x)]
    simp
  | insert t S hmax ih =>
    intro f hf
    have htS : t ∉ S := fun h => lt_irrefl t (hmax t h)
    -- The affine pieces immediately to the left and to the right of `t`.
    obtain ⟨cd₁, h₁⟩ := hf.exists_affine_on {x : ℝ | x ≤ t ∧ ∀ s ∈ S, s ≤ x} (by
      intro x hx y hy _ s hs
      rcases Finset.mem_insert.mp hs with h | h
      · exact Or.inr (by rw [h]; exact hy.1)
      · exact Or.inl (hx.2 s h))
    obtain ⟨cd₂, h₂⟩ := hf.exists_affine_on {x : ℝ | t ≤ x} (by
      intro x hx y _ _ s hs
      rcases Finset.mem_insert.mp hs with h | h
      · exact Or.inl (by rw [h]; exact hx)
      · exact Or.inl ((hmax s h).le.trans hx))
    have ht₁ : f t = cd₁.1 * t + cd₁.2 := h₁ t ⟨le_rfl, fun s hs => (hmax s hs).le⟩
    have ht₂ : f t = cd₂.1 * t + cd₂.2 := h₂ t (show t ≤ t from le_refl t)
    have hcont : cd₁.1 * t + cd₁.2 = cd₂.1 * t + cd₂.2 := ht₁.symm.trans ht₂
    -- Removing the kink at `t` leaves a function with breakpoints in `S`.
    have hg : IsCPWA (fun x => f x - (cd₂.1 - cd₁.1) * relu (x - t)) S := by
      intro p q hpq hS
      rcases le_total q t with hqt | htq
      · obtain ⟨c, d, hcd⟩ := hf p q hpq (fun s hs => by
          rcases Finset.mem_insert.mp hs with h | h
          · exact Or.inr (by rw [h]; exact hqt)
          · exact hS s h)
        refine ⟨c, d, fun x hpx hxq => ?_⟩
        change f x - (cd₂.1 - cd₁.1) * relu (x - t) = c * x + d
        have hnp : x - t ≤ 0 := by linarith
        rw [relu_of_nonpos hnp, hcd x hpx hxq]
        ring
      · rcases le_total t p with htp | hpt
        · refine ⟨cd₁.1, cd₂.2 + (cd₂.1 - cd₁.1) * t, fun x hpx hxq => ?_⟩
          change f x - (cd₂.1 - cd₁.1) * relu (x - t) =
            cd₁.1 * x + (cd₂.2 + (cd₂.1 - cd₁.1) * t)
          have hnn : 0 ≤ x - t := by linarith
          rw [relu_of_nonneg hnn, h₂ x (htp.trans hpx)]
          ring
        · have hSp : ∀ s ∈ S, s ≤ p := by
            intro s hs
            rcases hS s hs with h | h
            · exact h
            · exact absurd (lt_of_lt_of_le (hmax s hs) htq) (not_lt.mpr h)
          refine ⟨cd₁.1, cd₁.2, fun x hpx hxq => ?_⟩
          change f x - (cd₂.1 - cd₁.1) * relu (x - t) = cd₁.1 * x + cd₁.2
          rcases le_total x t with hxt | htx
          · have hnp : x - t ≤ 0 := by linarith
            rw [relu_of_nonpos hnp, h₁ x ⟨hxt, fun s hs => (hSp s hs).trans hpx⟩]
            ring
          · have hnn : 0 ≤ x - t := by linarith
            rw [relu_of_nonneg hnn, h₂ x htx]
            linarith [hcont]
    obtain ⟨m, hm, W, B, C, a, b, hnet⟩ := ih _ hg
    refine ⟨m + 1, by rw [Finset.card_insert_of_notMem htS, hm],
      (Fin.cons (fun _ => 1) W : Fin (m + 1) → Fin 1 → ℝ),
      (Fin.cons (-t) B : Fin (m + 1) → ℝ),
      (Fin.cons (cd₂.1 - cd₁.1) C : Fin (m + 1) → ℝ), a, b, fun x => ?_⟩
    have h : f x - (cd₂.1 - cd₁.1) * relu (x - t) =
        a * x + b + (Layer.shallowScalar relu W B C).eval (fun _ => x) 0 := hnet x
    have e : (1 : ℝ) * x + -t = x - t := by ring
    rw [shallowScalar_eval_cons_one, e]
    linarith [h]

/-- **Converse.** An affine function plus a single-hidden-layer ReLU network of width `m`
is continuous piecewise affine with at most `m` breakpoints. -/
theorem isCPWA_affine_add_shallow {m : ℕ} (W : Fin m → Fin 1 → ℝ) (B C : Fin m → ℝ)
    (a b : ℝ) :
    ∃ T : Finset ℝ, T.card ≤ m ∧
      IsCPWA (fun x => a * x + b + (Layer.shallowScalar relu W B C).eval (fun _ => x) 0) T := by
  obtain ⟨T, hTcard, hT⟩ := (Layer.shallowScalar relu W B C).isCPWA_scalar
    (Layer.shallowScalar_isReLUMLP W B C).isReLU (Layer.shallowScalar_depth relu W B C).le
    (Layer.shallowScalar_width relu W B C).le
  rw [pow_one] at hTcard
  exact ⟨T, by omega, (isCPWA_affine a b T).add hT⟩

/-- **Characterization of shallow ReLU networks in one variable.** A function has a
continuous piecewise-affine structure with at most `n` breakpoints if and only if it is an
affine function plus a single-hidden-layer ReLU network of width at most `n`. -/
theorem isCPWA_iff_shallow_relu (f : ℝ → ℝ) (n : ℕ) :
    (∃ S : Finset ℝ, S.card ≤ n ∧ IsCPWA f S) ↔
      ∃ m : ℕ, m ≤ n ∧ ∃ (W : Fin m → Fin 1 → ℝ) (B C : Fin m → ℝ) (a b : ℝ),
        ∀ x : ℝ, f x = a * x + b + (Layer.shallowScalar relu W B C).eval (fun _ => x) 0 := by
  constructor
  · rintro ⟨S, hS, hf⟩
    obtain ⟨m, hm, W, B, C, a, b, h⟩ := IsCPWA.exists_shallow_relu S f hf
    exact ⟨m, by omega, W, B, C, a, b, h⟩
  · rintro ⟨m, hm, W, B, C, a, b, h⟩
    obtain ⟨T, hT, hcp⟩ := isCPWA_affine_add_shallow W B C a b
    have e : f = fun x => a * x + b + (Layer.shallowScalar relu W B C).eval (fun _ => x) 0 :=
      funext h
    rw [e]
    exact ⟨T, by omega, hcp⟩

end FNN
end RigorousNN
