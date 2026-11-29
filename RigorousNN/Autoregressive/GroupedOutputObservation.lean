/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.GroupedQueryValueSeparation

/-!
# Reading a grouped attention lower bound through an output projection

A fixed linear output projection with a known left inverse preserves the
separation. Its inverse norm in the coordinatewise maximum metric measures
the output tolerance required to distinguish the heads.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Attention

open Matrix Finset

/-- A common fixed output projection with a left inverse of maximum absolute
row sum `C` converts coordinatewise output error `ε` to head error `C * ε`. -/
theorem observe_left_inverse {h o : ℕ}
    (M : Matrix (Fin o) (Fin h) ℝ) (L : Matrix (Fin h) (Fin o) ℝ) (hLM : L * M = 1)
    (x y : Fin h → ℝ) {C ε : ℝ} (hε : 0 ≤ ε) (hC : ∀ i, ∑ j, |L i j| ≤ C)
    (he : ∀ j, |M.mulVec x j - M.mulVec y j| ≤ ε) (i : Fin h) :
    |x i - y i| ≤ C * ε := by
  have h : L.mulVec (M.mulVec x - M.mulVec y) = x - y := by
    rw [← Matrix.mulVec_sub,Matrix.mulVec_mulVec,hLM,Matrix.one_mulVec]
  calc
    |x i - y i| = |∑ j, L i j * (M.mulVec x j - M.mulVec y j)| :=
      congrArg abs (congrFun h.symm i)
    _ ≤ ∑ j, |L i j * (M.mulVec x j - M.mulVec y j)| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ j, |L i j| * ε := sum_le_sum fun j _ => by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (he j) (abs_nonneg _)
    _ = (∑ j, |L i j|) * ε := (sum_mul ..).symm
    _ ≤ _ := mul_le_mul_of_nonneg_right (hC i) hε

/-- A test specifies either one token or a bit-reading pair with a fixed
query position used by all heads. -/
inductive SignProbe (H d : ℕ)
  | blank
  | single (x : SignWord H d)
  | pair (i : Fin d) (x : SignWord H d)

noncomputable def SignProbe.target {H d : ℕ} : SignProbe H d → Fin H → ℝ
  | .blank, _ => 0
  | .single _, _ => 1
  | .pair i x, h => bitOutput (x (h,i))

noncomputable def SignProbe.response {H d G r : ℕ} (group : Fin H → Fin G)
    (Q : Fin H → Fin d → Fin r → ℝ)
    (K : Fin G → Option (SignWord H d) → Fin r → ℝ)
    (v : Fin H → Option (SignWord H d) → ℝ) : SignProbe H d → Fin H → ℝ
  | .blank, h => v h none
  | .single x, h => v h (some x)
  | .pair i x, h => twoKeyRead (Q h i ⬝ᵥ (K (group h) (some x) - K (group h) none))
      (v h none) (v h (some x))

/-- The width obstruction survives a common output projection when its
left inverse is well-conditioned at the requested absolute accuracy. -/
theorem grouped_projected_value_lower {H d G r o : ℕ} (group : Fin H → Fin G)
    (Q : Fin H → Fin d → Fin r → ℝ)
    (K : Fin G → Option (SignWord H d) → Fin r → ℝ)
    (v : Fin H → Option (SignWord H d) → ℝ)
    (M : Matrix (Fin o) (Fin H) ℝ) (L : Matrix (Fin H) (Fin o) ℝ) (hLM : L * M = 1)
    {C ε : ℝ} (hε : 0 ≤ ε) (hC : ∀ i, ∑ j, |L i j| ≤ C) (hsmall : C * ε < 1 / 8)
    (accuracy : ∀ (t : SignProbe H d) j,
      |M.mulVec (t.response group Q K v) j - M.mulVec t.target j| ≤ ε) :
    H * d ≤ G * r := by
  have per (t : SignProbe H d) := observe_left_inverse M L hLM _ _ hε hC (accuracy t)
  apply grouped_query_value_lower group Q K v hsmall
  · intro h
    simpa [SignProbe.response,SignProbe.target] using per .blank h
  · intro h x
    exact per (.single x) h
  · intro h i x
    exact per (.pair i x) h

end RigorousNN.Autoregressive.Attention
