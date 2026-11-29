/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.CausalMaskedRows
public import RigorousNN.Autoregressive.CausalTriangularRank
public import RigorousNN.Autoregressive.CausalDiagonalConditioning

/-!
# An exact versus approximate width gap for ordinary causal softmax

A positive score bias on the current site, and zero on all older sites and
the reference, needs width n for exact pure dot-product attention on n sites.
A width-one head approximates all bounded scalar outputs to arbitrary
precision on these same contexts. Its required query/key magnitude for a
uniform reference-log-odds fit is known exactly.
-/

@[expose] public section

open Matrix
open scoped BigOperators Matrix

namespace RigorousNN.Autoregressive.CausalDiagonal

/-- Read actual scalar values from a probability row. -/
def readProb {J : Type*} [Fintype J] (p v : J → ℝ) : ℝ := ∑ j, p j * v j

theorem read_probabilities {J : Type*} [Fintype J] (s v : J → ℝ) :
    readProb (probabilities s) v = softmaxAverage s v := by
  simp only [readProb, probabilities, softmaxAverage, div_mul_eq_mul_div, Finset.sum_div]

/-- A family of independent scalar values can observe every probability. -/
theorem all_value_reads_iff {J : Type*} [Fintype J] (p q : J → ℝ) :
    (∀ v : J → ℝ, (∀ j, |v j| ≤ 1) → readProb p v = readProb q v) ↔ p = q := by
  classical
  constructor
  · intro h
    funext j
    let v (k : J) : ℝ := if k = j then 1 else 0
    have hv k : |v k| ≤ 1 := by by_cases he : k = j <;> simp [v, he]
    simpa [readProb, v] using h v hv
  · rintro rfl
    exact fun _ _ => rfl

/-- Exact width for the probability table of a self bias. Queries, ordinary
keys and the single reference key may all be learned from scratch. -/
theorem exact_causal_width {n d : ℕ} {A : ℝ} (hA : A ≠ 0) :
    (∃ (Q K : Matrix (Fin n) (Fin d) ℝ) (ref : Fin d → ℝ),
      ∀ i, learnedRows Q K ref i = causalRows (selfBias n A) i) ↔ n ≤ d := by
  constructor
  · rintro ⟨Q, K, ref, he⟩
    apply (width_iff hA).mp
    refine ⟨Q, relativeKeys K ref, ?_⟩
    apply (causalRows_eq_iff ..).mp
    intro i
    exact (learnedRows_eq Q K ref i).symm.trans (he i)
  · intro hd
    obtain ⟨Q, K, he⟩ := (width_iff hA).mpr hd
    refine ⟨Q, K, 0, fun i => ?_⟩
    have hr : relativeKeys K 0 = K := by ext; simp [relativeKeys]
    rw [learnedRows_eq, hr]
    exact (causalRows_eq_iff ..).mpr he i

/-- At every accuracy a single scalar query and key dimension suffice for
all value probes at all rows simultaneously. All rows include the reference.
The same query and key matrices serve every probe. -/
theorem rank_one_approximates {n : ℕ} {A ε : ℝ} (hA : 0 < A) (hε : 0 < ε) :
    ∃ (Q K : Matrix (Fin (n+1)) (Fin 1) ℝ), ∀ i (v : Visible i → ℝ), (∀ j, |v j| ≤ 1) →
      |readProb (learnedRows Q K 0 i) v - readProb (causalRows (selfBias (n+1) A) i) v| ≤ ε := by
  let δ := min ε (A/2)
  have hδ : 0 < δ := lt_min hε (half_pos hA)
  have hf := geometric_fit (n := n) hδ (min_le_right ε (A/2))
  let t := (A-δ)/δ
  let q (i : Fin (n+1)) := (t^i.val)⁻¹
  let k (i : Fin (n+1)) := (A-δ)*t^i.val
  have hfit : Fits n A δ q k := hf.1
  let Q : Matrix (Fin (n+1)) (Fin 1) ℝ := Matrix.of fun i _ => q i
  let K : Matrix (Fin (n+1)) (Fin 1) ℝ := Matrix.of fun i _ => k i
  have hmatch (i j : Fin (n+1)) (hj : j ≤ i) :
      |(Q * (relativeKeys K 0).transpose) i j - selfBias (n+1) A i j| ≤ δ := by
    simpa [selfBias, Q, K, relativeKeys, Matrix.mul_apply, Fintype.sum_unique] using hfit i j hj
  refine ⟨Q, K, fun i v hv => ?_⟩
  rw [learnedRows_eq]
  change |readProb (probabilities _) v - readProb (probabilities _) v| ≤ ε
  simp only [read_probabilities]
  exact (causal_read_error _ _ hδ.le hmatch i v hv).trans (min_le_left ..)

/-- A concrete finite-domain nonclosure in output space: exact scalar-head
fitting fails for two or more ordinary sites, even though every positive
uniform tolerance on all bounded value reads can be met. -/
theorem exact_vs_approximate (n : ℕ) {A : ℝ} (hA : 0 < A) :
    (¬ ∃ (Q K : Matrix (Fin (n+2)) (Fin 1) ℝ) (ref : Fin 1 → ℝ),
        ∀ i (v : Visible i → ℝ), (∀ j, |v j| ≤ 1) →
          readProb (learnedRows Q K ref i) v =
            readProb (causalRows (selfBias (n+2) A) i) v) ∧
    ∀ ε : ℝ, 0 < ε → ∃ (Q K : Matrix (Fin (n+2)) (Fin 1) ℝ),
        ∀ i (v : Visible i → ℝ), (∀ j, |v j| ≤ 1) →
          |readProb (learnedRows Q K 0 i) v - readProb (causalRows (selfBias (n+2) A) i) v| ≤
            ε := by
  constructor
  · rintro ⟨Q,K,ref,h⟩
    have hbad := (exact_causal_width (n := n+2) (d := 1) hA.ne').mp
      ⟨Q, K, ref, fun i => (all_value_reads_iff ..).mp (h i)⟩
    omega
  · exact fun _ he => rank_one_approximates hA he

end RigorousNN.Autoregressive.CausalDiagonal
