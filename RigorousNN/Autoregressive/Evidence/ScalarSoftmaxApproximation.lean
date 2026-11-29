/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.AttentionApproximation

/-!
# Length-independent approximate value caches for scalar softmax

The query arrives after the keys and values have been summarized. For bounded
logits, a fixed positive accuracy permits one cache width for every context
length. The same moment map is applied to the values and to the constant-one
vector. The second summary depends only on the keys; neither the keys nor the
values are reread when the query arrives.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Attention

open scoped BigOperators Matrix

/-- Evaluate the polynomial numerator and denominator using stored moments. -/
noncomputable def readMoments {w : ℕ} (q : ℝ) (keyMoments valueMoments : Fin w → ℝ) : ℝ :=
  let Q := taylorQuery w (fun _ : Fin 1 => q)
  (Q *ᵥ valueMoments) 0 / (Q *ᵥ keyMoments) 0

private theorem readMoments_eq_mixer {n w : ℕ} (keys x : Fin n → ℝ) (q : ℝ) :
    let K := taylorKey w keys
    let Q := taylorQuery w (fun _ : Fin 1 => q)
    readMoments q (K.transpose *ᵥ (fun _ => 1)) (K.transpose *ᵥ x) =
      (normalizedLinearMixer Q K *ᵥ x) 0 := by
  dsimp only [readMoments]
  rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]
  simp only [Matrix.mulVec, dotProduct, normalizedLinearMixer_apply, mul_one]
  simp only [div_eq_mul_inv, Finset.sum_mul]
  exact Finset.sum_congr rfl fun i _ => mul_right_comm _ _ _

/-- For every positive accuracy one width works for all lengths and all scalar
key tables. The decoder sees only the scalar query and two moment vectors,
one of which depends only on the keys. The bounds hold for every bounded
payload and every query whose logits lie in the unit interval about zero. -/
theorem exists_uniform_moment_cache {ε : ℝ} (hε : 0 < ε) :
    ∃ w : ℕ, ∀ (n : ℕ) (keys x : Fin n → ℝ) (q : ℝ),
      (∀ i, |q * keys i| ≤ 1) → (∀ i, |x i| ≤ 1) →
      let A := (taylorKey w keys).transpose
      |(softmax (Matrix.of fun (_ : Fin 1) i => q * keys i) *ᵥ x) 0 -
        readMoments q (A *ᵥ (fun _ => 1)) (A *ᵥ x)| < ε := by
  obtain ⟨m, hm⟩ := exists_nat_gt (12 / ε)
  let w := max 3 m
  have hw : 3 ≤ w := le_max_left _ _
  have hmf : m ≤ w.factorial := (le_max_right _ _).trans (Nat.self_le_factorial _)
  have hf : (12 : ℝ) / ε < w.factorial :=
    hm.trans_le (by exact_mod_cast hmf)
  have herr : (12 : ℝ) / w.factorial < ε := by
    apply (div_lt_iff₀ (by positivity)).mpr
    simpa [mul_comm] using (div_lt_iff₀ hε).mp hf
  refine ⟨w, fun n keys x q hlogit hx => ?_⟩
  dsimp only
  rw [readMoments_eq_mixer]
  exact (bounded_scalar_softmax_taylor_error hw (fun _ : Fin 1 => q) keys
    (fun _ => hlogit) x hx 0).trans_lt herr

end RigorousNN.Autoregressive.Attention
