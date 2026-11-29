/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.CausalMaskedRows
public import RigorousNN.Autoregressive.CausalDiagonalConditioning

/-!
# Bounded scalar keys for uniform absolute accuracy on all prefix lengths

A positive diagonal bonus changes a long uniform prefix by vanishing total
mass. A single geometric scalar key/query bank handles the finitely many
short rows, while a zero query gives the uniform average on every longer row.
The same bounded scalar positions work for all context lengths.
-/

@[expose] public section

open Finset
namespace RigorousNN.Autoregressive.CausalDiagonal

/-- A single favored key changes a bounded uniform read by O(1/card J). -/
theorem single_bump_dilution {J : Type*} [Fintype J] [DecidableEq J]
    (a : J) {A : ℝ} (hA : 0 ≤ A) (v : J → ℝ) (hv : ∀ j, |v j| ≤ 1) :
    |softmaxAverage (fun j => if a = j then A else 0) v - softmaxAverage (fun _ => 0) v| ≤
      2*(Real.exp A-1) / Fintype.card J := by
  let B := Real.exp A - 1
  let N := (Fintype.card J : ℝ)
  let μ := (∑ j, v j)/N
  have hN : 0 < N := by
    let : Nonempty J := ⟨a⟩
    dsimp [N]
    exact_mod_cast (Fintype.card_pos : 0 < Fintype.card J)
  have hB : 0 ≤ B := sub_nonneg.mpr (Real.one_le_exp_iff.mpr hA)
  have he (j : J) : Real.exp (if a = j then A else 0) = 1 + (if a = j then B else 0) := by
    by_cases h : a = j <;> simp [h,B]
  have h₁ (j : J) : Real.exp (if a = j then A else 0) * v j =
      v j + (if a = j then B*v j else 0) := by
    rw [he]
    by_cases h : a = j <;> simp [h,add_mul]
  have hsum : (∑ j, Real.exp (if a=j then A else 0)) = N+B := by
    simp [he,sum_add_distrib,N]
  have hnum : (∑ j, Real.exp (if a=j then A else 0)*v j) = (∑ j, v j)+B*v a := by
    simp [h₁,sum_add_distrib]
  have hz : softmaxAverage (fun _ : J => 0) v = μ := by simp [softmaxAverage,μ,N]
  have hμ : |μ| ≤ 1 := by
    rw [show |μ| = |∑ j, v j|/N by rw [abs_div,abs_of_pos hN],div_le_one hN]
    exact (abs_sum_le_sum_abs ..).trans ((sum_le_sum fun i _ => hv i).trans_eq (by simp [N]))
  have hdiff : softmaxAverage (fun j => if a=j then A else 0) v -
      softmaxAverage (fun _ => 0) v = B * (v a - μ) / (N+B) := by
    rw [hz,softmaxAverage,hsum,hnum]
    dsimp only [μ]
    field_simp [hN.ne', (add_pos_of_pos_of_nonneg hN hB).ne']
    ring
  rw [hdiff,abs_div,abs_mul,abs_of_nonneg hB,abs_of_pos (add_pos_of_pos_of_nonneg hN hB)]
  have hm := (abs_sub (v a) μ).trans (add_le_add (hv a) hμ)
  calc
    _ ≤ B * (1+1) / (N+B) := by gcongr
    _ ≤ B * (1+1) / N := div_le_div_of_nonneg_left (by positivity) hN (by linarith)
    _ = _ := by dsimp [B,N]; ring
/-- The self-biased output is uniformly close to the flat row on late prefixes.
The denominator counts the BOS reference and all ordinary sites up to i. -/
theorem selfBias_uniform_read {n : ℕ} (i : Fin n) {A : ℝ} (hA : 0 ≤ A)
    (v : Visible i → ℝ) (hv : ∀ j, |v j| ≤ 1) :
    |softmaxAverage (visibleScores (selfBias n A) i) v - softmaxAverage (fun _ => 0) v| ≤
      2*(Real.exp A-1)/(i.val+2) := by
  let t : Visible i := some (Fin.last i.val)
  have he : visibleScores (selfBias n A) i = (fun j => if t=j then A else 0) := by
    funext j
    cases j with
    | none => rfl
    | some j =>
      have heq : (i = site i j) ↔ (Fin.last i.val = j) := by simp [Fin.ext_iff,site]
      simp [t,visibleScores,selfBias,heq]
  rw [he]
  simpa [Visible,add_assoc] using single_bump_dilution t hA v hv

/-- A single coordinate per position gives dot products q_i k_j and a zero
score against the BOS reference. Its parameters are shared across all lengths. -/
def scalarPositionScores (q k : ℕ → ℝ) (n : ℕ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => q i.val * k j.val

/-- An explicit finite key magnitude suffices. Choose any integer cutoff T
at least 2(exp A-1)/ε and use δ=min(ε,A/2) in the geometric fit. -/
theorem bounded_scalar_at_cutoff {A ε : ℝ} (hA : 0 < A) (hε : 0 < ε) (T : ℕ)
    (hT : 2 * (Real.exp A - 1) / ε ≤ T) :
    let δ := min ε (A/2)
    ∃ q k : ℕ → ℝ, (∀ j, |q j| ≤ 1) ∧
      (∀ j, |k j| ≤ (A-δ)*((A-δ)/δ)^T) ∧
      (∀ j, T < j → q j = 0) ∧ ∀ (n : ℕ) (i : Fin n) (v : Visible i → ℝ),
      (∀ j, |v j| ≤ 1) → |softmaxAverage (visibleScores (scalarPositionScores q k n) i) v -
        softmaxAverage (visibleScores (selfBias n A) i) v| ≤ ε := by
  let δ := min ε (A/2)
  have hδ : 0 < δ := lt_min hε (half_pos hA)
  have hhalf : δ ≤ A/2 := min_le_right ..
  let t := (A-δ)/δ
  let q₀ (i : Fin (T+1)) := (t^i.val)⁻¹
  let k₀ (i : Fin (T+1)) := (A-δ)*t^i.val
  obtain ⟨hfit,hq,hk⟩ := geometric_fit (n := T) hδ hhalf
  let q (j : ℕ) := if h : j < T+1 then q₀ ⟨j,h⟩ else 0
  let k (j : ℕ) := if h : j < T+1 then k₀ ⟨j,h⟩ else 0
  have hR := (abs_nonneg (k₀ 0)).trans (hk 0)
  refine ⟨q,k,?_,?_,?_,?_⟩
  · intro j
    dsimp only [q]
    split <;> first | exact hq _ | norm_num
  · intro j
    dsimp only [k]
    split <;> first | exact hk _ | simpa only [abs_zero] using hR
  · intro j hj
    exact dite_eq_right (by omega)
  · intro n i v hv
    by_cases hi : i.val < T+1
    · apply (prefix_read_error _ _ hδ.le i ?_ v hv).trans (min_le_left ..)
      intro j hji
      have hj : j.val < T+1 := lt_of_le_of_lt hji hi
      have h := hfit ⟨i.val,hi⟩ ⟨j.val,hj⟩ hji
      change |q i.val * k j.val - (if i=j then A else 0)| ≤ δ
      rw [show q i.val = q₀ ⟨i.val,hi⟩ from dite_eq_left hi,
        show k j.val = k₀ ⟨j.val,hj⟩ from dite_eq_left hj]
      simpa only [Fin.ext_iff] using h
    · have hz : visibleScores (scalarPositionScores q k n) i = fun _ => 0 := by
        funext j
        cases j with
        | none => rfl
        | some j =>
          change q i.val * k (site i j).val = 0
          rw [show q i.val = 0 from dite_eq_right hi,zero_mul]
      rw [hz,abs_sub_comm]
      apply (selfBias_uniform_read i hA.le v hv).trans
      apply (div_le_iff₀ (by positivity)).mpr
      have hTi : (T:ℝ) ≤ (i.val:ℝ) + 2 := by exact_mod_cast (show T ≤ i.val+2 by omega)
      have hcut := (div_le_iff₀ hε).mp hT
      calc
        _ ≤ (T:ℝ)*ε := hcut
        _ ≤ _ := by simpa [mul_comm] using mul_le_mul_of_nonneg_right hTi hε.le

/-- The same bounded scalar position maps approximate all bounded payload
reads at every length. Only a finite initial segment needs a nonzero query. -/
theorem bounded_scalar_uniform_read {A ε : ℝ} (hA : 0 < A) (hε : 0 < ε) :
    ∃ (q k : ℕ → ℝ) (R : ℝ) (T : ℕ), (∀ j, |q j| ≤ 1) ∧ (∀ j, |k j| ≤ R) ∧
      (∀ j, T ≤ j → q j = 0) ∧ ∀ (n : ℕ) (i : Fin n) (v : Visible i → ℝ),
      (∀ j, |v j| ≤ 1) → |softmaxAverage (visibleScores (scalarPositionScores q k n) i) v -
        softmaxAverage (visibleScores (selfBias n A) i) v| ≤ ε := by
  let T := ⌈2*(Real.exp A-1)/ε⌉₊
  obtain ⟨q,k,hq,hk,hzero,hread⟩ := bounded_scalar_at_cutoff hA hε T (Nat.le_ceil _)
  exact ⟨q,k,_,T+1,hq,hk,fun j hj => hzero j hj,hread⟩

private theorem average_eq_probability_sum {J : Type*} [Fintype J] (s v : J → ℝ) :
    softmaxAverage s v = ∑ j, probabilities s j * v j := by
  simp only [softmaxAverage,probabilities,div_mul_eq_mul_div,Finset.sum_div]

/-- A choice of signed payloads makes the read discrepancy equal the
ℓ¹ distance of the visible probability rows. -/
theorem visible_probability_error {J : Type*} [Fintype J] (s t : J → ℝ) {ε : ℝ}
    (he : ∀ v : J → ℝ, (∀ j, |v j| ≤ 1) → |softmaxAverage s v - softmaxAverage t v| ≤ ε) :
    ∑ j, |probabilities s j - probabilities t j| ≤ ε := by
  let v j := if probabilities t j ≤ probabilities s j then (1:ℝ) else -1
  have hv (j) : |v j| ≤ 1 := by dsimp only [v]; split <;> norm_num
  have hj (j) : (probabilities s j - probabilities t j) * v j =
      |probabilities s j - probabilities t j| := by
    by_cases h : probabilities t j ≤ probabilities s j
    · simp [v,h,abs_of_nonneg (sub_nonneg.mpr h)]
    · simp [v,h,abs_of_neg (sub_neg.mpr (lt_of_not_ge h))]
  have h := he v hv
  rw [average_eq_probability_sum,average_eq_probability_sum,← Finset.sum_sub_distrib] at h
  simp_rw [← sub_mul,hj] at h
  exact (le_abs_self _).trans h

/-- A single bounded scalar positional head approximates every visible
probability row in ℓ¹, using the same infinite parameter sequences. -/
theorem bounded_scalar_uniform_rows {A ε : ℝ} (hA : 0 < A) (hε : 0 < ε) :
    ∃ (q k : ℕ → ℝ) (R : ℝ) (T : ℕ), (∀ j, |q j| ≤ 1) ∧ (∀ j, |k j| ≤ R) ∧
      (∀ j, T ≤ j → q j = 0) ∧ ∀ (n : ℕ) (i : Fin n),
      ∑ j, |causalRows (scalarPositionScores q k n) i j - causalRows (selfBias n A) i j| ≤ ε := by
  obtain ⟨q,k,R,T,hq,hk,hT,hread⟩ := bounded_scalar_uniform_read hA hε
  exact ⟨q,k,R,T,hq,hk,hT,fun n i => visible_probability_error _ _ (hread n i)⟩

end RigorousNN.Autoregressive.CausalDiagonal
