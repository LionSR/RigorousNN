/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.QuantizedStreamingAttention
public import Mathlib.Data.Rat.Floor
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Executable causal softmax with rational embeddings

Every stage, including query-table construction, uses rational or integer
arithmetic. The scalar exponential is approximated by scaling, a quadratic,
and raising to the scale power. Queries and keys both have finite coordinates
after encoding. A precomputed weight row can be reused at each visit to that
query cell. Contraction to the scalar attention output uses exact normalization.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Streaming

/-- Fully executable fixed-point encoding of rational input coordinates. -/
def rationalUnits (M : ℕ) (x : ℚ) : ℤ := ⌊(M : ℚ) * x + 1 / 2⌋

theorem units_cast (M : ℕ) (x : ℚ) : units M (x : ℝ) = rationalUnits M x := by
  unfold units rationalUnits
  rw [← Rat.floor_cast (α := ℝ)]
  push_cast
  rfl

def rationalIndex (J : ℕ) (x : ℚ) : Fin (2 * J + 1) :=
  ⟨min (2 * J) (rationalUnits J x + J).toNat, Nat.lt_succ_of_le (min_le_left ..)⟩

def rationalCell {d : ℕ} (J : ℕ) (x : Fin d → ℚ) : Fin ((2 * J + 1) ^ d) :=
  finFunctionFinEquiv (fun i => rationalIndex J (x i))

theorem rationalCell_eq {d : ℕ} (J : ℕ) (x : Fin d → ℚ) :
    rationalCell J x = keyCell J (fun i => (x i : ℝ)) := by
  simp [rationalCell, keyCell, rationalIndex, gridIndex, units_cast]

/-- Positive approximation to exp(v) for a nonnegative rational argument. -/
def scaledExp (K : ℕ) (v : ℚ) : ℚ :=
  let x := v / K
  (1 + x + x ^ 2 / 2) ^ K

private theorem quadratic_log {x : ℝ} (hx : 0 ≤ x) :
    x - x ^ 3 / 4 ≤ Real.log (1 + x + x ^ 2 / 2) ∧ Real.log (1 + x + x ^ 2 / 2) ≤ x := by
  have hy : 0 ≤ x + x ^ 2 / 2 := by positivity
  have ha : 0 < 1 + x + x ^ 2 / 2 := by positivity
  constructor
  · have he := Real.le_log_one_add_of_nonneg hy
    rw [← add_assoc] at he
    apply le_trans _ he
    apply (le_div_iff₀ (show 0 < x + x ^ 2 / 2 + 2 by positivity)).2
    nlinarith [show 0 ≤ x ^ 4 by positivity, show 0 ≤ x ^ 5 by positivity]
  · simpa only [Real.log_exp] using Real.log_le_log ha (Real.quadratic_le_exp_of_nonneg hx)

/-- Only the logarithm of the approximation matters after softmax normalization.
Its one-sided error is cubic in v and inverse-quadratic in the scaling factor. -/
theorem scaledExp_log (K : ℕ) (hK : 0 < K) (v : ℚ) (hv : 0 ≤ v) :
    (v : ℝ) - (v : ℝ) ^ 3 / (4 * (K : ℝ) ^ 2) ≤ Real.log (scaledExp K v : ℝ) ∧
      Real.log (scaledExp K v : ℝ) ≤ v := by
  have hk : (0 : ℝ) < K := by exact_mod_cast hK
  have h := quadratic_log (show 0 ≤ (v : ℝ) / K by positivity)
  simp only [scaledExp, Rat.cast_pow, Rat.cast_add, Rat.cast_one, Rat.cast_div, Rat.cast_ofNat,
    Rat.cast_natCast, Real.log_pow]
  have hs : (K : ℝ) * ((v : ℝ) / K) = v := by field_simp
  have he : (K : ℝ) * ((v : ℝ) / K - ((v : ℝ) / K) ^ 3 / 4) =
      (v : ℝ) - (v : ℝ) ^ 3 / (4 * (K : ℝ) ^ 2) := by field_simp
  have lo := mul_le_mul_of_nonneg_left h.1 hk.le
  have hi := mul_le_mul_of_nonneg_left h.2 hk.le
  rw [he] at lo
  rw [hs] at hi
  exact ⟨lo, hi⟩

def rationalScore {d : ℕ} (J H : ℕ) (k : Fin ((2 * J + 1) ^ d)) (q : Fin ((2 * H + 1) ^ d)) : ℚ :=
  ∑ i : Fin d, center H q i * center J k i

/-- Entire finite weight table. No transcendental constants enter this definition. -/
def finiteWeights {d : ℕ} (J H K U : ℕ) (q : Fin ((2 * H + 1) ^ d))
    (b : Fin ((2 * J + 1) ^ d)) : ℕ :=
  ⌈(U : ℚ) * scaledExp K (rationalScore J H b q + d)⌉₊

private theorem center_norm {d : ℕ} (H : ℕ) (hH : 0 < H) (q : Fin ((2 * H + 1) ^ d)) :
    ∑ i : Fin d, |(center H q i : ℝ)| ≤ (d : ℝ) := by
  simpa [center] using Finset.sum_le_sum (s := Finset.univ) (fun (i : Fin d) _ =>
    gridValue_bounded H hH (finFunctionFinEquiv.symm q i))

theorem rationalScore_cast {d : ℕ} (J H : ℕ) (k : Fin ((2 * J + 1) ^ d))
    (q : Fin ((2 * H + 1) ^ d)) :
    (rationalScore J H k q : ℝ) =
      logit (fun i => (center H q i : ℝ)) (fun i => (center J k i : ℝ)) := by
  simp [rationalScore, logit]

theorem rationalScore_bound {d : ℕ} (J H : ℕ) (hJ : 0 < J) (hH : 0 < H)
    (b : Fin ((2 * J + 1) ^ d)) (q : Fin ((2 * H + 1) ^ d)) :
    |(rationalScore J H b q : ℝ)| ≤ d := by
  rw [rationalScore_cast]
  exact grid_logit_bound _ _ (center_norm H hH q) J hJ b

theorem doubleGrid_error {d : ℕ} (J H : ℕ) (hJ : 0 < J) (hH : 0 < H)
    (k q : Fin d → ℚ) (hk : ∀ i, |(k i : ℝ)| ≤ 1) (hq : ∀ i, |(q i : ℝ)| ≤ 1) :
    |(rationalScore J H (rationalCell J k) (rationalCell H q) : ℝ) -
      logit (fun i => (q i : ℝ)) (fun i => (k i : ℝ))| ≤
        (d : ℝ) * (1 / (2 * (J : ℝ)) + 1 / (2 * (H : ℝ))) := by
  let kc := fun i => (center J (rationalCell J k) i : ℝ)
  let qc := fun i => (center H (rationalCell H q) i : ℝ)
  have h₁ := grid_logit_error qc (fun i => (k i : ℝ)) d (center_norm H hH _) hk J hJ
  have hk₁ : (∑ i, |(k i : ℝ)|) ≤ d := by
    simpa using Finset.sum_le_sum (s := Finset.univ) (fun i _ => hk i)
  have h₂ := grid_logit_error (fun i => (k i : ℝ)) (fun i => (q i : ℝ)) d hk₁ hq H hH
  have comm (a b : Fin d → ℝ) : logit a b = logit b a := by
    unfold logit
    exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  rw [← rationalCell_eq] at h₁ h₂
  rw [rationalScore_cast]
  change |logit qc kc - logit _ _| ≤ _
  calc
    _ ≤ |logit qc kc - logit qc (fun i => (k i : ℝ))| +
        |logit qc (fun i => (k i : ℝ)) - logit (fun i => (q i : ℝ)) (fun i => (k i : ℝ))| :=
      abs_sub_le ..
    _ ≤ _ := by
      rw [mul_add]
      apply add_le_add h₁
      rw [comm qc, comm (fun i => (q i : ℝ))]
      exact h₂

/-- Two-sided range of the integer approximation to exp(z+d), including both
polynomial approximation and integer table rounding. -/
theorem finiteWeights_log_range {d : ℕ} (J H K U : ℕ) (hJ : 0 < J) (hH : 0 < H)
    (hK : 0 < K) (hU : 0 < U) (q : Fin ((2 * H + 1) ^ d)) (b : Fin ((2 * J + 1) ^ d)) :
    let z := (rationalScore J H b q : ℝ) + d
    let w := finiteWeights J H K U q b
    U ≤ w ∧ z + Real.log U - (2 * (d : ℝ)) ^ 3 / (4 * (K : ℝ) ^ 2) ≤ Real.log (w : ℝ) ∧
      Real.log (w : ℝ) ≤ z + Real.log U + logRound U := by
  let z := rationalScore J H b q + d
  let y := scaledExp K z
  let w := finiteWeights J H K U q b
  obtain ⟨hl, hh⟩ := abs_le.mp (rationalScore_bound J H hJ hH b q)
  have hz : (0 : ℚ) ≤ z := by
    have ha : (0 : ℝ) ≤ (rationalScore J H b q : ℝ) + d := by linarith
    exact_mod_cast ha
  have hy : 1 ≤ y := by
    dsimp [y, scaledExp]
    apply one_le_pow₀
    have hdiv : 0 ≤ z / (K : ℚ) := by positivity
    linarith [sq_nonneg (z / (K : ℚ))]
  have hU' : (0 : ℚ) < U := by exact_mod_cast hU
  have hs : (U : ℚ) * y ≤ w := Nat.le_ceil _
  have hs' : (w : ℚ) ≤ (U : ℚ) * y + 1 :=
    (Nat.ceil_lt_add_one (mul_nonneg hU'.le (zero_le_one.trans hy))).le
  have h₀ : (U : ℚ) ≤ w := (by simpa only [mul_one] using
    (mul_le_mul_of_nonneg_left hy hU'.le) : (U : ℚ) ≤ U * y) |>.trans hs
  have huw : U ≤ w := by exact_mod_cast h₀
  refine ⟨huw, ?_⟩
  have hu : (0 : ℝ) < U := by exact_mod_cast hU
  have hyr : (1 : ℝ) ≤ y := by exact_mod_cast hy
  have hypos : (0 : ℝ) < y := zero_lt_one.trans_le hyr
  have hr : (U : ℝ) * (y : ℝ) ≤ w := by exact_mod_cast hs
  have hrr : (w : ℝ) ≤ (U : ℝ) * (y : ℝ) + 1 := by exact_mod_cast hs'
  have hmul : (w : ℝ) ≤ (U : ℝ) * (y : ℝ) * (1 + 1 / (U : ℝ)) := by
    apply hrr.trans
    field_simp
    nlinarith [mul_le_mul_of_nonneg_left hyr hu.le]
  have hp := scaledExp_log K hK z hz
  change _ ≤ Real.log (y : ℝ) ∧ Real.log (y : ℝ) ≤ _ at hp
  have hwlo := Real.log_le_log (mul_pos hu hypos) hr
  have hwhi := Real.log_le_log ((mul_pos hu hypos).trans_le hr) hmul
  rw [Real.log_mul hu.ne' hypos.ne'] at hwlo
  rw [Real.log_mul (mul_pos hu hypos).ne' (by positivity), Real.log_mul hu.ne' hypos.ne'] at hwhi
  have hz₁ : (z : ℝ) ≤ 2 * d := by dsimp [z]; push_cast; linarith
  have hpow := div_le_div_of_nonneg_right (pow_le_pow_left₀ (by exact_mod_cast hz) hz₁ 3)
    (by positivity : 0 ≤ 4 * (K : ℝ) ^ 2)
  change _ ≤ Real.log (w : ℝ) ∧ Real.log (w : ℝ) ≤ _
  dsimp [z] at hp hpow
  push_cast at hp hpow
  unfold logRound
  constructor <;> linarith [hp.1, hp.2]

/-- Uniform logit approximation error for a rational query-table read. -/
noncomputable def tableLogError (d J H K U : ℕ) : ℝ :=
  d * (1 / (2 * (J : ℝ)) + 1 / (2 * (H : ℝ))) +
    ((2 * (d : ℝ)) ^ 3 / (4 * (K : ℝ) ^ 2) + logRound U) / 2

/-- Common row shift preserving the softmax output. -/
noncomputable def tableShift (d K U : ℕ) : ℝ :=
  d + Real.log U + (logRound U - (2 * (d : ℝ)) ^ 3 / (4 * (K : ℝ) ^ 2)) / 2

theorem tableLogError_nonneg (d J H K U : ℕ) : 0 ≤ tableLogError d J H K U := by
  unfold tableLogError
  have := logRound_nonneg U
  positivity

theorem rationalLogit_error {d : ℕ} (J H K U : ℕ) (hJ : 0 < J) (hH : 0 < H)
    (hK : 0 < K) (hU : 0 < U) (key query : Fin d → ℚ)
    (hk : ∀ i, |(key i : ℝ)| ≤ 1) (hq : ∀ i, |(query i : ℝ)| ≤ 1) :
    |Real.log (finiteWeights J H K U (rationalCell H query) (rationalCell J key) : ℝ) -
      (logit (fun i => (query i : ℝ)) (fun i => (key i : ℝ)) + tableShift d K U)| ≤
        tableLogError d J H K U := by
  have hr := (finiteWeights_log_range J H K U hJ hH hK hU (rationalCell H query)
    (rationalCell J key)).2
  have hg := abs_le.mp (doubleGrid_error J H hJ hH key query hk hq)
  rw [abs_le]
  unfold tableLogError tableShift
  constructor <;> linarith [hg.1, hg.2, hr.1, hr.2]

/-- Executable conversion of an incoming rational key and value into the cache record. -/
def rationalRecord {T : Type*} {d V : ℕ} (J M : ℕ) (key : T → Fin d → ℚ)
    (value : T → Fin V → ℚ) (t : T) : Record ((2 * J + 1) ^ d) V :=
  (rationalCell J (key t), fun j => rationalUnits M (value t j))

theorem rationalRecord_eq {T : Type*} {d V : ℕ} (J M : ℕ) (key : T → Fin d → ℚ)
    (value : T → Fin V → ℚ) (t : T) :
    rationalRecord J M key value t = encode (fun t => rationalCell J (key t))
      (fun t j => (value t j : ℝ)) M t := by simp [rationalRecord, encode, units_cast]

/-- Worst-case coordinate error in the causal output. -/
noncomputable def rationalOutputError (d J H K M U : ℕ) : ℝ :=
  let δ := tableLogError d J H K U
  1 / (2 * (M : ℝ)) + 2 * ((Real.exp δ - 1) / (Real.exp δ + 1))

/-- A complete rational-arithmetic streaming implementation of a bounded
ordinary softmax head. Uniformity includes arbitrary data-dependent queries
and every nonempty prefix. The same cache serves all such queries. -/
theorem rational_causal_softmax {T : Type*} {d V n : ℕ} [Nonempty (Fin n)]
    (token : Fin n → T) (key : T → Fin d → ℚ) (value : T → Fin V → ℚ) (query : Fin d → ℚ)
    (J H K M U : ℕ) (hJ : 0 < J) (hH : 0 < H) (hK : 0 < K) (hM : 0 < M) (hU : 0 < U)
    (hk : ∀ t i, |(key t i : ℝ)| ≤ 1) (hq : ∀ i, |(query i : ℝ)| ≤ 1)
    (j : Fin V) (hv : ∀ i, |(value (token i) j : ℝ)| ≤ 1) :
    |((summarize (List.ofFn fun i => rationalRecord J M key value (token i))).readRat
        (finiteWeights J H K U (rationalCell H query)) M j : ℝ) -
      softmaxAverage (fun i => logit (fun a => (query a : ℝ)) (fun a => (key (token i) a : ℝ)))
        (fun i => (value (token i) j : ℝ))| ≤ rationalOutputError d J H K M U := by
  let w := finiteWeights J H K U (rationalCell H query)
  have hw (b : Fin ((2 * J + 1) ^ d)) : 0 < (w b : ℝ) := by
    exact_mod_cast hU.trans_le (finiteWeights_log_range J H K U hJ hH hK hU _ b).1
  have h := cache_softmax_error token (fun t => rationalCell J (key t))
    (fun t j => (value t j : ℝ)) M hM (fun t => logit (fun a => (query a : ℝ))
      (fun a => (key t a : ℝ))) (fun b => Real.log (w b : ℝ)) (tableShift d K U)
    (tableLogError d J H K U) (tableLogError_nonneg ..)
    (fun i => rationalLogit_error J H K U hJ hH hK hU _ _ (hk _) hq) j hv
  rw [Cache.readRat_cast]
  simpa only [rationalRecord_eq, Real.exp_log (hw _), rationalOutputError, w] using h

/-- A simple integer upper bound for each entry of the compiled weight table. -/
theorem finiteWeights_bounded {d : ℕ} (J H K U : ℕ) (hJ : 0 < J) (hH : 0 < H)
    (hK : 0 < K) (hU : 0 < U) (q : Fin ((2 * H + 1) ^ d)) (b : Fin ((2 * J + 1) ^ d)) :
    finiteWeights J H K U q b ≤ (U + 1) * 3 ^ (2 * d) := by
  let w := finiteWeights J H K U q b
  have hu : 0 < (U : ℝ) := by exact_mod_cast hU
  obtain ⟨hw, _, hhi⟩ := finiteWeights_log_range J H K U hJ hH hK hU q b
  have hw' : 0 < (w : ℝ) := by exact_mod_cast hU.trans_le hw
  have hz := (abs_le.mp (rationalScore_bound J H hJ hH b q)).2
  have hpow : Real.exp (2 * (d : ℝ)) ≤ (3 : ℝ) ^ (2 * d) := by
    calc
      _ = Real.exp (((2 * d : ℕ) : ℝ) * 1) := by push_cast; ring_nf
      _ = (Real.exp 1) ^ (2 * d) := Real.exp_nat_mul ..
      _ ≤ _ := pow_le_pow_left₀ (Real.exp_pos _).le Real.exp_one_lt_three.le _
  have hread := Real.exp_le_exp.mpr hhi
  change Real.exp (Real.log (w : ℝ)) ≤ _ at hread
  rw [Real.exp_log hw', Real.exp_add, Real.exp_add, Real.exp_log hu, logRound,
    Real.exp_log (by positivity)] at hread
  have he := Real.exp_le_exp.mpr (by linarith : (rationalScore J H b q : ℝ) + d ≤ 2 * d)
  have hm : (U : ℝ) * (1 + 1 / (U : ℝ)) = U + 1 := by field_simp
  rw [mul_assoc, hm, mul_comm] at hread
  exact_mod_cast hread.trans (mul_le_mul_of_nonneg_left (he.trans hpow) (by positivity))

/-- Packed finite lookup table covering every query row. -/
def compileTable (d J H K U : ℕ) :
    Vector (Vector ℕ ((2 * J + 1) ^ d)) ((2 * H + 1) ^ d) :=
  Vector.ofFn (fun q => Vector.ofFn (fun b => finiteWeights J H K U q b))

theorem compileTable_get (d J H K U : ℕ) (q : Fin ((2 * H + 1) ^ d))
    (b : Fin ((2 * J + 1) ^ d)) :
    ((compileTable d J H K U).get q).get b = finiteWeights J H K U q b := by
  simp [compileTable, Vector.get]
  rfl

end RigorousNN.Autoregressive.Streaming
