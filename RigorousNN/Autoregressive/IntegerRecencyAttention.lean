/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.DiscountedCache
public import RigorousNN.Autoregressive.RationalStreamingAttention
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Executable bounded-memory softmax with an additive linear position bias

A precomputed rational dot-product table is shared by all contexts. At every
step the model shrinks its natural-number counters, then adds the incoming
encoded key and value. The theorem compares its rational readout directly to
ordinary real softmax on the original signed data, for arbitrarily many tokens.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Streaming

/-- Encode a signed scalar v in [−1,1] as an integer in [0,2M]. -/
def shiftedUnits (M : ℕ) (v : ℚ) : ℕ := (rationalUnits M v + M).toNat

theorem shiftedUnits_cast (M : ℕ) (v : ℚ) (hv : |(v : ℝ)| ≤ 1) :
    (shiftedUnits M v : ℝ) = (units M (v : ℝ) : ℝ) + M := by
  obtain ⟨hl, _⟩ := units_bounded M (v : ℝ) hv
  rw [units_cast] at hl ⊢
  have hz : 0 ≤ rationalUnits M v + M := by omega
  exact_mod_cast Int.toNat_of_nonneg hz

theorem shiftedUnits_le (M : ℕ) (v : ℚ) (hv : |(v : ℝ)| ≤ 1) : shiftedUnits M v ≤ 2 * M := by
  obtain ⟨_, hu⟩ := units_bounded M (v : ℝ) hv
  have hu' : (units M (v : ℝ) : ℝ) ≤ M := by exact_mod_cast hu
  exact_mod_cast (show (shiftedUnits M v : ℝ) ≤ 2 * M by rw [shiftedUnits_cast M v hv]; linarith)

def decayRecord {T : Type*} {d V : ℕ} (J M : ℕ) (key : T → Fin d → ℚ)
    (value : T → Fin V → ℚ) (t : T) : DecayRecord ((2 * J + 1) ^ d) V :=
  (rationalCell J (key t), fun j => shiftedUnits M (value t j))

private theorem softmax_affine {I : Type*} [Fintype I] [Nonempty I] (s y : I → ℝ) :
    softmaxAverage s (fun i => 2 * y i - 1) = 2 * softmaxAverage s y - 1 := by
  have hsum : 0 < ∑ i, Real.exp (s i) :=
    Finset.sum_pos (fun i _ => Real.exp_pos _) Finset.univ_nonempty
  unfold softmaxAverage
  simp only [mul_sub, mul_one, Finset.sum_sub_distrib]
  rw [show (∑ i, Real.exp (s i) * (2 * y i)) = 2 * ∑ i, Real.exp (s i) * y i by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl (fun _ _ => by ring)]
  field_simp [hsum.ne']

/-- For signed values the integer filter is rescaled from [0,1] back to [−1,1].
This bound incorporates quantization of keys, queries, kernel weights, values,
and each counter update. The exponent in the storage bound is the grid dimension. -/
theorem integer_recency_softmax {T : Type*} {d V n : ℕ} [Nonempty (Fin n)]
    (token : Fin n → T) (key : T → Fin d → ℚ) (value : T → Fin V → ℚ) (query : Fin d → ℚ)
    (J H K M U p q : ℕ) (hJ : 0 < J) (hH : 0 < H) (hK : 0 < K) (hM : 0 < M)
    (hU : 0 < U) (hp : 0 < p) (hpq : p < q)
    (hk : ∀ t i, |(key t i : ℝ)| ≤ 1) (hq : ∀ i, |(query i : ℝ)| ≤ 1)
    (hv : ∀ i j, |(value (token i) j : ℝ)| ≤ 1) (j : Fin V) :
    let w := finiteWeights J H K U (rationalCell H query)
    let cache := decayRun p q (2 * M) (List.ofFn fun i => decayRecord J M key value (token i))
    let exact := softmaxAverage
      (fun i => logit (fun a => (query a : ℝ)) (fun a => (key (token i) a : ℝ)) +
        (i.val : ℝ) * Real.log (rate p q)) (fun i => (value (token i) j : ℝ))
    |2 * (cache.read w j : ℝ) - 1 - exact| ≤
      (∑ b, (w b : ℝ)) / ((U : ℝ) * M) + rationalOutputError d J H K M U := by
  let w := finiteWeights J H K U (rationalCell H query)
  let r := fun i => decayRecord J M key value (token i)
  let β := rate p q
  let exactScore (i : Fin n) := logit (fun a => (query a : ℝ)) (fun a => (key (token i) a : ℝ)) +
    (i.val : ℝ) * Real.log β
  let tabScore (i : Fin n) := Real.log (w (r i).1 : ℝ) + (i.val : ℝ) * Real.log β
  let y (i : Fin n) := ((r i).2 j : ℝ) / (2 * (M : ℝ))
  let v (i : Fin n) := (value (token i) j : ℝ)
  let C := (decayRun p q (2 * M) (List.ofFn r)).read w j
  have hm : (0 : ℝ) < M := by exact_mod_cast hM
  have hu : (0 : ℝ) < U := by exact_mod_cast hU
  have hw (b : Fin ((2 * J + 1) ^ d)) : (U : ℝ) ≤ w b := by
    exact_mod_cast (finiteWeights_log_range J H K U hJ hH hK hU _ b).1
  have he := decayCache_softmax p q (2 * M) hp (by omega) (by omega) r
    (fun i j => shiftedUnits_le _ _ (hv i j)) w U hu hw j
  change |(C : ℝ) - softmaxAverage tabScore
    (fun i => ((r i).2 j : ℝ) / ((2 * M : ℕ) : ℝ))| ≤ _ at he
  push_cast at he
  have herr (i : Fin n) : |(2 * y i - 1) - v i| ≤ 1 / (2 * (M : ℝ)) := by
    have hy : 2 * y i - 1 = (units M (v i) : ℝ) / M := by
      change 2 * ((shiftedUnits M (value (token i) j) : ℝ) / (2 * (M : ℝ))) - 1 = _
      rw [shiftedUnits_cast _ _ (hv i j)]
      dsimp [v]
      field_simp
      ring
    rw [hy]
    exact units_accuracy M hM _
  have hzs (i : Fin n) :
      |tabScore i - (exactScore i + tableShift d K U)| ≤ tableLogError d J H K U := by
    have hz := rationalLogit_error J H K U hJ hH hK hU (key (token i)) query (hk _) hq
    convert hz using 2
    dsimp [tabScore, exactScore, r, decayRecord, w]
    ring
  have hnum := softmax_perturbation exactScore tabScore v (fun i => 2 * y i - 1)
    (tableShift d K U) (tableLogError d J H K U) _ (tableLogError_nonneg ..) hzs
    (fun i => hv i j) herr
  rw [softmax_affine] at hnum
  change |2 * (C : ℝ) - 1 - softmaxAverage exactScore v| ≤ _
  calc
    _ ≤ |2 * (C : ℝ) - 1 - (2 * softmaxAverage tabScore y - 1)| +
        |2 * softmaxAverage tabScore y - 1 - softmaxAverage exactScore v| := abs_sub_le ..
    _ ≤ _ := by
      apply add_le_add _ hnum
      rw [show 2 * (C : ℝ) - 1 - (2 * softmaxAverage tabScore y - 1) =
        2 * ((C : ℝ) - softmaxAverage tabScore y) by ring, abs_mul,
        abs_of_pos (by norm_num : 0 < (2 : ℝ))]
      apply (mul_le_mul_of_nonneg_left he (by norm_num : (0 : ℝ) ≤ 2)).trans
      apply le_of_eq
      field_simp
      rfl

end RigorousNN.Autoregressive.Streaming
