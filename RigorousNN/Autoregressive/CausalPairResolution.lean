/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.CausalDiagonalConditioning
public import RigorousNN.Autoregressive.TwoKeyAttention
public import RigorousNN.Autoregressive.SoftmaxMargin

/-!
# Fixed observable error forces exponential scalar key range

A two-key softmax reads value zero at a reference and value one at a causal
candidate. The target is `p` for the self candidate and `1/2` for earlier
candidates. With uniform output error `ε > 0`, the minimum product of query
and centered-key magnitudes grows exponentially in length exactly when
`p - ε > 1/2 + ε`, for `1/2 ≤ p ≤ 1`. Constant features attain the optimum
when the two probability intervals overlap. The choice `p = 3/4`, `ε = 1/40`
gives an exponential base greater than nine.

On full rows a single boosted position gets diluted as the length increases.
For a score boost of `log 3`, the zero-score head attains error at most
`2/(m+2)` on any scalar read of `m` values in the unit interval.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.CausalDiagonal

open Attention

/-- Lower diagonal and upper off-diagonal score magnitudes allowed by the
specified probability tolerance. -/
noncomputable def pairDiagonalFloor : ℝ := Real.log (29/11)
noncomputable def pairOffCeiling : ℝ := Real.log (21/19)

private theorem ceiling_pos : 0 < pairOffCeiling := Real.log_pos (by norm_num)

private theorem prob_mono : StrictMono secondKeyProb := by
  intro x y hxy
  apply (div_lt_div_iff₀ (by positivity) (by positivity)).mpr
  linarith only [Real.exp_lt_exp.mpr hxy]

/-- The gain between each successive pair of reference-centered keys exceeds nine. -/
theorem pair_factor_gt_nine : 9 < pairDiagonalFloor / pairOffCeiling := by
  rw [lt_div_iff₀ ceiling_pos]
  have h : ((21/19:ℝ)^9) < 29/11 := by norm_num
  have hh := Real.log_lt_log (by norm_num : 0 < (21/19:ℝ)^9) h
  rw [Real.log_pow] at hh
  exact hh

private theorem floor_pos : 0 < pairDiagonalFloor := Real.log_pos (by norm_num)

/-- Observe the reference and just one candidate, with scores from the same
position features that are reused throughout the causal mask family. -/
noncomputable def pairRead (q bos k : ℝ) : ℝ := twoKeyRead (q*k-q*bos) 0 1

theorem pairRead_eq (q bos k : ℝ) : pairRead q bos k = secondKeyProb (q*(k - bos)) := by
  simp [pairRead, twoKeyRead, mul_sub]

/-- This probe is the standard two-key normalized softmax with values zero and one. -/
theorem pairRead_softmax (q bos k : ℝ) :
    pairRead q bos k =
      ∑ j : Fin 2, softmax (Matrix.of fun (_ : Fin 1) => ![q*bos,q*k]) 0 j *
        (![0,1] j : ℝ) := twoKeyRead_softmax _ _ _ _

theorem pairRead_target_values :
    twoKeyRead (Real.log 3) 0 1 = 3/4 ∧ twoKeyRead 0 0 1 = 1/2 := by
  norm_num [twoKeyRead, secondKeyProb, Real.exp_log]

/-- The dimensions are `n + 1` ordinary positions, plus the reference key. -/
def PairFits (n : ℕ) (bos : ℝ) (q k : Fin (n + 1) → ℝ) : Prop :=
  ∀ i j, j ≤ i → |pairRead (q i) bos (k j) - (if i=j then 3/4 else 1/2)| ≤ 1/40

/-- Log odds of an interior probability. -/
noncomputable def pairLogit (u : ℝ) : ℝ := Real.log (u / (1 - u))

private theorem prob_logit {u : ℝ} (hu : 0 < u) (hu' : u < 1) :
    secondKeyProb (pairLogit u) = u := by
  unfold secondKeyProb pairLogit
  rw [Real.exp_log (div_pos hu (by linarith))]
  field_simp
  ring

private theorem prob_neg (z : ℝ) : secondKeyProb (-z) = 1 - secondKeyProb z := by
  unfold secondKeyProb
  rw [Real.exp_neg]
  field_simp
  ring

/-- The target probability is `p` for the selected self key and `1 / 2`
for any selected earlier key. -/
def PairFitsAt (n : ℕ) (p ε bos : ℝ) (q k : Fin (n + 1) → ℝ) : Prop :=
  ∀ i j, j ≤ i → |pairRead (q i) bos (k j) - (if i = j then p else 1 / 2)| ≤ ε

/-- Shrinking each query just enough to reach the diagonal floor preserves
both the query magnitude budget and all earlier-key bounds. -/
private theorem normalize_floor {n : ℕ} {a b : ℝ} (ha : 0 < a)
    {q k : Fin (n + 1) → ℝ} (hd : ∀ i, a ≤ q i * k i) (he : ∀ i j, j < i → |q i * k j| ≤ b) :
    ∃ u : Fin (n + 1) → ℝ, (∀ i, |u i| ≤ |q i|) ∧
      (∀ i, u i * k i = a) ∧ (∀ i j, j < i → |u i * k j| ≤ b) := by
  let f (i : Fin (n + 1)) := a / (q i * k i)
  have hpos i := ha.trans_le (hd i)
  have hf (i : Fin (n + 1)) : 0 ≤ f i ∧ f i ≤ 1 :=
    ⟨div_nonneg ha.le (hpos i).le, (div_le_one (hpos i)).mpr (hd i)⟩
  refine ⟨fun i => f i * q i, fun i => ?_, fun i => ?_, fun i j hj => ?_⟩
  · rw [abs_mul, abs_of_nonneg (hf i).1]
    exact mul_le_of_le_one_left (abs_nonneg _) (hf i).2
  · rw [mul_assoc]
    exact div_mul_cancel₀ _ (hpos i).ne'
  · rw [mul_assoc,abs_mul, abs_of_nonneg (hf i).1]
    exact (mul_le_of_le_one_left (abs_nonneg _) (hf i).2).trans (he i j hj)

/-- Exact observable tradeoff for any separated probe probabilities.
There are `n + 1` ordinary positions and a reference key with value zero.
For disjoint output bands the factor `a / b` strictly exceeds one. -/
theorem pair_resolution_parametric {n : ℕ} {p ε Q R : ℝ} (bos : ℝ)
    (hε : 0 < ε) (hsep : 1 / 2 + ε ≤ p - ε) (hp : p ≤ 1) (hQ : 0 < Q) :
    let a := pairLogit (p - ε)
    let b := pairLogit (1 / 2 + ε)
    (∃ q k : Fin (n + 1) → ℝ, PairFitsAt n p ε bos q k ∧
        (∀ i, |q i| ≤ Q) ∧ (∀ j, |k j - bos| ≤ R)) ↔ a * (a / b) ^ n ≤ Q * R := by
  let a := pairLogit (p - ε)
  let b := pairLogit (1 / 2 + ε)
  have hpa : secondKeyProb a = p - ε := prob_logit (by linarith) (by linarith)
  have hpb : secondKeyProb b = 1 / 2 + ε := prob_logit (by linarith) (by linarith)
  have hnb : secondKeyProb (-b) = 1 / 2 - ε := by rw [prob_neg,hpb]; ring
  have hb : 0 < b := by
    apply prob_mono.lt_iff_lt.mp
    rw [hpb]
    norm_num [secondKeyProb]
    exact hε
  have hba : b ≤ a := prob_mono.le_iff_le.mp (by rwa [hpb,hpa])
  have ha := hb.trans_le hba
  have off (z : ℝ) : |secondKeyProb z - 1 / 2| ≤ ε ↔ |z| ≤ b := by
    rw [abs_le,abs_le,←prob_mono.le_iff_le (a := -b) (b := z),
      ←prob_mono.le_iff_le (a := z) (b := b),hnb,hpb]
    constructor <;> rintro ⟨h,g⟩ <;> constructor <;> linarith
  have feas := feasible_iff (n := n) (A := a + b) (R := R) hb (by linarith) hQ
  rw [add_sub_cancel_right] at feas
  change _ ↔ a * (a / b) ^ n ≤ Q * R
  rw [←feas]
  constructor
  · rintro ⟨q,k,fit,hq,hk⟩
    let c (j : Fin (n + 1)) := k j - bos
    have hd (i : Fin (n + 1)) : a ≤ q i * c i := by
      apply prob_mono.le_iff_le.mp
      rw [hpa]
      have h := fit i i le_rfl
      rw [ite_eq_left rfl,pairRead_eq] at h
      linarith only [(abs_le.mp h).1]
    have he (i j : Fin (n + 1)) (hj : j < i) : |q i * c j| ≤ b := by
      have h := fit i j hj.le
      rw [ite_eq_right hj.ne',pairRead_eq,off] at h
      exact h
    obtain ⟨u,hu,ud,ue⟩ := normalize_floor ha hd he
    refine ⟨u,c,fun i j hj => ?_,fun i => (hu i).trans (hq i),hk⟩
    by_cases hij : i = j
    · subst j; simp [ud, abs_of_pos hb]
    · simpa [hij] using ue i j (lt_of_le_of_ne hj (Ne.symm hij))
  · rintro ⟨q,k,fit,hq,hk⟩
    have hd (i : Fin (n + 1)) : a ≤ q i * k i := by
      have h := fit i i le_rfl
      rw [ite_eq_left rfl] at h
      linarith only [(abs_le.mp h).1]
    have he (i j : Fin (n + 1)) (hj : j < i) : |q i * k j| ≤ b := by
      have h := fit i j hj.le
      simpa [hj.ne'] using h
    obtain ⟨u,hu,ud,ue⟩ := normalize_floor ha hd he
    refine ⟨u,fun j => k j + bos,fun i j hj => ?_,fun i => (hu i).trans (hq i),
      fun j => by simpa using hk j⟩
    rw [pairRead_eq,add_sub_cancel_right]
    by_cases hij : i = j
    · subst j; simp [ud,hpa, abs_of_pos hε]
    · rw [ite_eq_right hij,off]
      exact ue i j (lt_of_le_of_ne hj (Ne.symm hij))

/-- Strictly disjoint probability bands force an exponential base greater than one. -/
theorem pair_resolution_factor_gt_one {p ε : ℝ} (hε : 0 < ε)
    (hsep : 1 / 2 + ε < p - ε) (hp : p ≤ 1) :
    1 < pairLogit (p - ε) / pairLogit (1 / 2 + ε) := by
  have ha : secondKeyProb (pairLogit (p - ε)) = p - ε := prob_logit (by linarith) (by linarith)
  have hb : secondKeyProb (pairLogit (1 / 2 + ε)) = 1 / 2 + ε :=
    prob_logit (by linarith) (by linarith)
  have hz : secondKeyProb 0 = 1 / 2 := by norm_num [secondKeyProb]
  have hbpos : 0 < pairLogit (1 / 2 + ε) := prob_mono.lt_iff_lt.mp (by rw [hb,hz]; linarith)
  exact (one_lt_div hbpos).mpr (prob_mono.lt_iff_lt.mp (by rwa [ha,hb]))

/-- When the two output bands overlap, a constant query and centered key
attain the optimum at every length. They produce probability
`max (1/2) (p-ε)` on every probe. -/
theorem pair_resolution_overlap {n : ℕ} {p ε Q R : ℝ} (bos : ℝ)
    (hε : 0 < ε) (hlo : 1 / 2 ≤ p) (hp : p ≤ 1) (hov : p - ε ≤ 1 / 2 + ε)
    (hQ : 0 < Q) :
    (∃ q k : Fin (n + 1) → ℝ, PairFitsAt n p ε bos q k ∧
        (∀ i, |q i| ≤ Q) ∧ (∀ j, |k j - bos| ≤ R)) ↔
      pairLogit (max (1 / 2) (p - ε)) ≤ Q * R := by
  let c := max (1 / 2) (p - ε)
  let a := pairLogit c
  have clo : 1 / 2 ≤ c := le_max_left _ _
  have cd : p - ε ≤ c := le_max_right _ _
  have cup : c ≤ p := max_le hlo (by linarith)
  have cuo : c ≤ 1 / 2 + ε := max_le (by linarith) hov
  have pa : secondKeyProb a = c := prob_logit (by linarith) (max_lt (by norm_num) (by linarith))
  have pz : secondKeyProb 0 = 1 / 2 := by norm_num [secondKeyProb]
  have ha : 0 ≤ a := prob_mono.le_iff_le.mp (by rwa [pa,pz])
  change _ ↔ a ≤ Q * R
  constructor
  · rintro ⟨q,k,hf,hq,hk⟩
    have hr : 0 ≤ R := (abs_nonneg _).trans (hk 0)
    by_cases small : p - ε ≤ 1 / 2
    · have hzero : a = 0 := prob_mono.injective (by rw [pa,pz]; exact max_eq_left small)
      rw [hzero]
      exact mul_nonneg hQ.le hr
    · have hread := hf 0 0 le_rfl
      rw [pairRead_eq,ite_eq_left rfl] at hread
      have hdiag : a ≤ q 0 * (k 0 - bos) := by
        apply prob_mono.le_iff_le.mp
        rw [pa,show c = p - ε from max_eq_right (le_of_not_ge small)]
        linarith only [(abs_le.mp hread).1]
      exact hdiag.trans ((le_abs_self _).trans (by
        rw [abs_mul]
        exact mul_le_mul (hq 0) (hk 0) (abs_nonneg _) hQ.le))
  · intro h
    refine ⟨fun _ => Q, fun _ => a / Q + bos, fun i j _ => ?_, fun _ => (abs_of_pos hQ).le,
      fun _ => ?_⟩
    · rw [pairRead_eq,add_sub_cancel_right,show Q * (a / Q) = a by field_simp,pa]
      split <;> apply abs_le.mpr <;> constructor <;> linarith
    · rw [add_sub_cancel_right, abs_of_nonneg (div_nonneg ha hQ.le), div_le_iff₀ hQ]
      simpa [mul_comm] using h

/-- Exact norm product threshold at a fixed output tolerance. The reference
has arbitrary scalar key `bos`, and only distances from it enter the budget. -/
theorem pair_resolution_iff {n : ℕ} (bos : ℝ) {Q R : ℝ} (hQ : 0 < Q) :
    (∃ q k : Fin (n + 1) → ℝ, PairFits n bos q k ∧ (∀ i, |q i| ≤ Q) ∧
      (∀ j, |k j - bos| ≤ R)) ↔
      pairDiagonalFloor * (pairDiagonalFloor / pairOffCeiling)^n ≤ Q*R := by
  have h := pair_resolution_parametric (n:=n) (p:=3/4) (ε:=1/40) (R:=R) bos
    (by norm_num) (by norm_num) (by norm_num) hQ
  convert h using 1 <;>
    norm_num [PairFits, PairFitsAt, pairLogit, pairDiagonalFloor, pairOffCeiling]

/-- Coarser rational lower bound, useful without evaluating any logarithms. -/
theorem pair_resolution_at_least_nine {n : ℕ} {bos Q R : ℝ} (hQ : 0 < Q)
    (q k : Fin (n + 1) → ℝ) (h : PairFits n bos q k)
    (hq : ∀ i, |q i| ≤ Q) (hk : ∀ j, |k j - bos| ≤ R) :
    (9/10:ℝ) * 9^n ≤ Q*R := by
  have hl : (9/10:ℝ) ≤ pairDiagonalFloor := by
    have bound := Real.le_log_one_add_of_nonneg (by norm_num : 0 ≤ (18/11:ℝ))
    norm_num [pairDiagonalFloor] at bound ⊢
    exact bound
  exact (mul_le_mul hl (pow_le_pow_left₀ (by norm_num) pair_factor_gt_nine.le n)
    (by positivity) floor_pos.le).trans ((pair_resolution_iff bos hQ).mp ⟨q,k,h,hq,hk⟩)

/-- On a full visible row of `m` keys a single `log 3` score boost has a
small absolute effect on any unit-range scalar read. The uniform head has
zero scores at all keys. -/
theorem full_row_uniform_error {m : ℕ} (i : Fin m) (v : Fin m → ℝ)
    (hv : ∀ j, v j ∈ Set.Icc 0 1) :
    |softmaxAverage (fun j => if j=i then Real.log 3 else 0) v -
      softmaxAverage (fun _ => 0) v| ≤ 2 / ((m : ℝ) + 2) := by
  have hm : (0:ℝ) < m := by exact_mod_cast (show 0 < m from (Nat.zero_le i.val).trans_lt i.isLt)
  have w (j : Fin m) : Real.exp (if j=i then Real.log 3 else 0) = 1 + if j=i then 2 else 0 := by
    by_cases h : j=i <;> norm_num [h, Real.exp_log]
  have den : ∑ j : Fin m, Real.exp (if j=i then Real.log 3 else 0) = (m:ℝ)+2 := by
    simp [w, Finset.sum_add_distrib]
  have num : (∑ j, Real.exp (if j=i then Real.log 3 else 0)*v j) = (∑ j,v j) + 2*v i := by
    simp [w, add_mul, Finset.sum_add_distrib, ite_mul]
  let avg := (∑ j,v j) / m
  have ha : 0 ≤ avg := div_nonneg (Finset.sum_nonneg (fun j _ => (hv j).1)) hm.le
  have hu : avg ≤ 1 := (div_le_one hm).mpr (by
    calc
      (∑ j,v j) ≤ ∑ _j : Fin m, (1:ℝ) := Finset.sum_le_sum (fun j _ => (hv j).2)
      _ = _ := by simp)
  have hfe : ((∑ j,v j) + 2*v i)/((m:ℝ)+2) - avg = (2/((m:ℝ)+2))*(v i-avg) := by
    dsimp [avg]
    field_simp
    ring
  simp only [softmaxAverage, num, den, Real.exp_zero, one_mul, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  change |((∑ j,v j) + 2*v i)/((m:ℝ)+2) - avg| ≤ _
  rw [hfe, abs_mul, abs_of_nonneg (by positivity : 0 ≤ 2/((m:ℝ)+2))]
  apply mul_le_of_le_one_right (by positivity)
  exact abs_le.mpr ⟨by linarith [(hv i).1], by linarith [(hv i).2]⟩

/-- The same fixed tolerance already holds for the uniform full-row read
when there are at least 78 visible keys. -/
theorem full_row_uniform_one_fortieth {m : ℕ} (hm : 78 ≤ m) (i : Fin m) (v : Fin m → ℝ)
    (hv : ∀ j, v j ∈ Set.Icc 0 1) :
    |softmaxAverage (fun j => if j=i then Real.log 3 else 0) v -
      softmaxAverage (fun _ => 0) v| ≤ 1 / 40 := by
  apply (full_row_uniform_error i v hv).trans
  rw [div_le_iff₀ (by positivity)]
  have h : (78:ℝ) ≤ m := by exact_mod_cast hm
  linarith

end RigorousNN.Autoregressive.CausalDiagonal
