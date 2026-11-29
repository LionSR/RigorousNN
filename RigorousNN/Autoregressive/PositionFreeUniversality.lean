/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.PositionFreeEncoding
import RigorousNN.FNN.FeatureInterpolation

/-!
# Exact finite-label universality without positional features

Two fixed scalar causal heads without positional features admit exact ReLU
readouts on every finite family of words. The hidden features can be chosen
independently of all labels.
-/

namespace RigorousNN.Autoregressive.PositionFreeEncoding

open RigorousNN.FNN
open RigorousNN.NN

private theorem relu_nonpolynomial : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, relu t = p.eval t := by
  rintro ⟨p,hp⟩
  have hz : p = 0 := p.eq_zero_of_infinite_isRoot
    ((Set.Iic_infinite 0).mono fun x hx => (hp x).symm.trans (max_eq_right hx))
  simpa [hz, relu] using hp 1

/-- One shared set of `card S` ReLU features, built on the scalar attention
code, interpolates every real labeling of any finite family of distinct words.
Only the output weights vary between labelings. -/
theorem exact_finite_readout {S : Type*} [Fintype S] (words : S ↪ List Bool) :
    ∃ (w : Fin (Fintype.card S) → Fin 1 → ℝ) (b : Fin (Fintype.card S) → ℝ),
      ∀ y : S → ℝ, ∃! c : Fin (Fintype.card S) → ℝ, ∀ i,
        (Layer.shallowScalar relu w b c).eval
          (fun _ => read (firstSoftmax (liouvilleNumber 2)) (words i)) 0 = y i := by
  apply exact_interpolation_fixed_features continuous_relu relu_nonpolynomial
    (x := ⟨_, ?_⟩)
  intro i j h
  exact words.injective (liouville_read_injective.1 (congrFun h 0))

end RigorousNN.Autoregressive.PositionFreeEncoding
