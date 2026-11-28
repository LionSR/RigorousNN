/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.SpecialFunctions.Complex.Log
import Mathlib.Topology.Algebra.Order.LiminfLimsup
import RigorousNN.RBM.Defs

/-!
# Universal approximation theorems for Restricted Boltzmann Machines

This file proves:
1. Classical RBM universal approximation (Le Roux & Bengio 2008; Montúfar & Ay
   2011): every probability distribution `p` on `{0, 1}^n` is approximated
   arbitrarily closely in `ℓ^1` (total variation) and Kullback--Leibler
   divergence by a real binary RBM with `m = |supp(p)| ≤ 2^n` hidden units.
2. Complex quantum-state RBM universal approximation: every `n`-qubit quantum
   state vector `ψ : (Fin n → Fin 2) → ℂ` is approximated arbitrarily closely
   in both `ℓ^∞` and `ℓ^2` norms by a complex binary RBM with
   `m = |supp(ψ)| ≤ 2^n` hidden units.
-/

open scoped BigOperators Topology

namespace RigorousNN
namespace RBM

/-- Affine real expression `-d_H(v, u)` for the negative Hamming distance on
`{0, 1}^n`: equals `0` iff `v = u`, and is `≤ -1` whenever `v ≠ u`. -/
def negHammingBias {n : ℕ} (u : Fin n → Fin 2) : ℝ :=
  -(∑ i : Fin n, bitReal (u i))

def negHammingWeight {n : ℕ} (u : Fin n → Fin 2) (i : Fin n) : ℝ :=
  2 * bitReal (u i) - 1

lemma negHamming_eval {n : ℕ} (u v : Fin n → Fin 2) :
    negHammingBias u + ∑ i : Fin n, negHammingWeight u i * bitReal (v i) =
      -(∑ i : Fin n, if u i = v i then (0 : ℝ) else 1) := by
  unfold negHammingBias negHammingWeight
  have h1 : ∑ i : Fin n, (2 * bitReal (u i) - 1) * bitReal (v i) -
      ∑ i : Fin n, bitReal (u i) =
      -(∑ i : Fin n, if u i = v i then (0 : ℝ) else 1) := by
    rw [← Finset.sum_sub_distrib, ← Finset.sum_neg_distrib]
    congr 1; ext i
    generalize hu : u i = ui; generalize hv : v i = vi
    fin_cases ui <;> fin_cases vi <;> simp [bitReal]
    ring
  linarith

lemma negHamming_self {n : ℕ} (u : Fin n → Fin 2) :
    negHammingBias u + ∑ i : Fin n, negHammingWeight u i * bitReal (u i) = 0 := by
  rw [negHamming_eval]
  simp

lemma negHamming_le_neg_one {n : ℕ} {u v : Fin n → Fin 2} (hne : u ≠ v) :
    negHammingBias u + ∑ i : Fin n, negHammingWeight u i * bitReal (v i) ≤ -1 := by
  rw [negHamming_eval]
  have hex : ∃ i : Fin n, u i ≠ v i := by
    by_contra h
    push Not at h
    exact hne (funext h)
  rcases hex with ⟨i, hi⟩
  have h1 : (1 : ℝ) ≤ ∑ j : Fin n, if u j = v j then (0 : ℝ) else 1 := by
    have hmem : i ∈ (Finset.univ : Finset (Fin n)) := Finset.mem_univ i
    calc
      (1 : ℝ) = if u i = v i then (0 : ℝ) else 1 := by simp [hi]
      _ ≤ ∑ j : Fin n, if u j = v j then (0 : ℝ) else 1 :=
        Finset.single_le_sum (f := fun j => if u j = v j then (0 : ℝ) else 1)
          (fun j _ => by split_ifs <;> norm_num) hmem
  linarith

private lemma tendsto_finset_prod' {ι α M : Type*} [CommMonoid M] [TopologicalSpace M]
    [ContinuousMul M] {l : Filter α} (s : Finset ι) (f : ι → α → M) (a : ι → M)
    (hf : ∀ i ∈ s, Filter.Tendsto (f i) l (nhds (a i))) :
    Filter.Tendsto (fun x => ∏ i ∈ s, f i x) l (nhds (∏ i ∈ s, a i)) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using tendsto_const_nhds
  | @insert i s hi ih =>
    simp_rw [Finset.prod_insert hi]
    exact (hf i (Finset.mem_insert_self i s)).mul
      (ih fun j hj => hf j (Finset.mem_insert_of_mem hj))

private lemma tendsto_finset_sum' {ι α M : Type*} [AddCommMonoid M] [TopologicalSpace M]
    [ContinuousAdd M] {l : Filter α} (s : Finset ι) (f : ι → α → M) (a : ι → M)
    (hf : ∀ i ∈ s, Filter.Tendsto (f i) l (nhds (a i))) :
    Filter.Tendsto (fun x => ∑ i ∈ s, f i x) l (nhds (∑ i ∈ s, a i)) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using tendsto_const_nhds
  | @insert i s hi ih =>
    simp_rw [Finset.sum_insert hi]
    exact (hf i (Finset.mem_insert_self i s)).add
      (ih fun j hj => hf j (Finset.mem_insert_of_mem hj))

/-- Build a real binary RBM placing one Hamming-spike hidden unit on each
configuration in a list `supp`, with positive target ratio `target u > 1`
and sharpness `α > 0`. -/
noncomputable def spikeRealRBM {n : ℕ} (supp : List (Fin n → Fin 2))
    (target : (Fin n → Fin 2) → ℝ) (α : ℝ) : RealBinaryRBM n supp.length where
  visBias := 0
  hidBias := fun j => Real.log (target (supp.get j) - 1) + α * negHammingBias (supp.get j)
  weights := fun j i => α * negHammingWeight (supp.get j) i

lemma spikeRealRBM_theta {n : ℕ} (supp : List (Fin n → Fin 2))
    (target : (Fin n → Fin 2) → ℝ) (α : ℝ) (v : Fin n → Fin 2) (j : Fin supp.length) :
    (spikeRealRBM supp target α).theta v j =
      Real.log (target (supp.get j) - 1) +
        α * (negHammingBias (supp.get j) +
          ∑ i : Fin n, negHammingWeight (supp.get j) i * bitReal (v i)) := by
  simp only [RealBinaryRBM.theta, spikeRealRBM, mul_add, Finset.mul_sum, mul_assoc]
  ring

lemma spikeRealRBM_tendsto {n : ℕ} (supp : List (Fin n → Fin 2)) (hnodup : supp.Nodup)
    (target : (Fin n → Fin 2) → ℝ) (htarget : ∀ u ∈ supp, 1 < target u) (v : Fin n → Fin 2) :
    Filter.Tendsto (fun α : ℝ => (spikeRealRBM supp target α).weight v) Filter.atTop
      (nhds (if v ∈ supp then target v else 1)) := by
  have hfactor : ∀ j : Fin supp.length,
      Filter.Tendsto (fun α : ℝ => 1 + Real.exp ((spikeRealRBM supp target α).theta v j))
        Filter.atTop
        (nhds (if supp.get j = v then target (supp.get j) else 1)) := by
    intro j
    by_cases heq : supp.get j = v
    · rw [ite_eq_left heq]
      have hconst : ∀ α : ℝ,
          1 + Real.exp ((spikeRealRBM supp target α).theta v j) = target (supp.get j) := by
        intro α
        rw [spikeRealRBM_theta, heq, negHamming_self, mul_zero, add_zero]
        have hpos : 0 < target v - 1 := by
          have hmem : v ∈ supp := heq ▸ List.get_mem supp j
          linarith [htarget v hmem]
        rw [← heq, Real.exp_log (by rwa [heq])]
        ring
      simp_rw [hconst]
      exact tendsto_const_nhds
    · rw [ite_eq_right heq]
      have hle : negHammingBias (supp.get j) +
          ∑ i : Fin n, negHammingWeight (supp.get j) i * bitReal (v i) ≤ -1 :=
        negHamming_le_neg_one heq
      have hlim_neg : Filter.Tendsto
          (fun α : ℝ => Real.log (target (supp.get j) - 1) +
            α * (negHammingBias (supp.get j) +
              ∑ i : Fin n, negHammingWeight (supp.get j) i * bitReal (v i)))
          Filter.atTop Filter.atBot := by
        rw [Filter.tendsto_atBot]
        intro B
        filter_upwards [Filter.eventually_ge_atTop (max 0 (Real.log (target (supp.get j) - 1) - B))]
          with α hα
        have hα0 : 0 ≤ α := le_trans (le_max_left _ _) hα
        have hα1 : Real.log (target (supp.get j) - 1) - B ≤ α :=
          le_trans (le_max_right _ _) hα
        nlinarith
      have hexp0 : Filter.Tendsto
          (fun α : ℝ => Real.exp ((spikeRealRBM supp target α).theta v j))
          Filter.atTop (nhds 0) := by
        simp_rw [spikeRealRBM_theta]
        exact Real.tendsto_exp_atBot.comp hlim_neg
      simpa using tendsto_const_nhds.add hexp0
  have hprod := tendsto_finset_prod' (Finset.univ : Finset (Fin supp.length))
    (fun j α => 1 + Real.exp ((spikeRealRBM supp target α).theta v j))
    (fun j => if supp.get j = v then target (supp.get j) else 1)
    (fun j _ => hfactor j)
  have hprod_val : (∏ j : Fin supp.length, if supp.get j = v then target (supp.get j) else 1) =
      if v ∈ supp then target v else 1 := by
    by_cases hv : v ∈ supp
    · rw [ite_eq_left hv]
      obtain ⟨j₀, hj₀⟩ := List.mem_iff_get.mp hv
      rw [Finset.prod_eq_single j₀]
      · rw [ite_eq_left hj₀, hj₀]
      · intro j _ hjne
        have hne : supp.get j ≠ v := by
          intro h
          apply hjne
          exact hnodup.get_inj_iff.mp (h.trans hj₀.symm)
        rw [ite_eq_right hne]
      · intro h; exact absurd (Finset.mem_univ j₀) h
    · rw [ite_eq_right hv]
      apply Finset.prod_eq_one
      intro j _
      have hne : supp.get j ≠ v := fun h => hv (h ▸ List.get_mem supp j)
      rw [ite_eq_right hne]
  rw [hprod_val] at hprod
  refine hprod.congr fun α => ?_
  rw [RealBinaryRBM.weight_eq_prod]
  simp [spikeRealRBM]

/-- **Classical RBM Universal Approximation Theorem (Le Roux & Bengio 2008;
Montúfar & Ay 2011)** — `ℓ^1` (total variation) and pointwise version:
every probability distribution `p` on `{0, 1}^n` is approximated arbitrarily
closely by a real binary RBM with `m = |supp(p)| ≤ 2^n` hidden units. -/
theorem classical_rbm_uat_l1 {n : ℕ} (p : (Fin n → Fin 2) → ℝ)
    (hp_nonneg : ∀ v, 0 ≤ p v) (hp_sum : ∑ v : Fin n → Fin 2, p v = 1)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ (m : ℕ) (rbm : RealBinaryRBM n m),
      m ≤ 2 ^ n ∧
      (∑ v : Fin n → Fin 2, |p v - rbm.probDist v|) < ε := by
  classical
  let suppSet : Finset (Fin n → Fin 2) := Finset.univ.filter fun v => p v ≠ 0
  let supp : List (Fin n → Fin 2) := suppSet.toList
  have hnodup : supp.Nodup := Finset.nodup_toList suppSet
  have hlen : supp.length ≤ 2 ^ n := by
    calc
      supp.length = suppSet.card := Finset.length_toList suppSet
      _ ≤ (Finset.univ : Finset (Fin n → Fin 2)).card := Finset.card_le_univ _
      _ = 2 ^ n := by simp [Fintype.card_fin]
  have hsupp_nonempty : suppSet.Nonempty := by
    by_contra hemp
    rw [Finset.not_nonempty_iff_eq_empty] at hemp
    have hall0 : ∀ v : Fin n → Fin 2, p v = 0 := by
      intro v
      by_contra hne
      have : v ∈ suppSet := Finset.mem_filter.mpr ⟨Finset.mem_univ v, hne⟩
      rw [hemp] at this
      exact Finset.notMem_empty v this
    simp [hall0] at hp_sum
  have hmem_supp : ∀ v, v ∈ supp ↔ p v ≠ 0 := by
    intro v
    simp [supp, suppSet]
  -- Pick `δ > 0` smaller than `min_{u ∈ supp} p u` and small enough for the off-support mass.
  let minP : ℝ := suppSet.inf' hsupp_nonempty p
  have hminP_pos : 0 < minP := by
    rw [Finset.lt_inf'_iff]
    intro u hu
    have hne : p u ≠ 0 := (Finset.mem_filter.mp hu).2
    exact lt_of_le_of_ne (hp_nonneg u) (Ne.symm hne)
  let δ : ℝ := min (minP / 2) (ε / (4 * (2 ^ n : ℝ)))
  have hδ_pos : 0 < δ := lt_min (half_pos hminP_pos) (div_pos hε (by positivity))
  have htarget : ∀ u ∈ supp, 1 < p u / δ := by
    intro u hu
    have huSet : u ∈ suppSet := (Finset.mem_toList).mp hu
    have hle : minP ≤ p u := Finset.inf'_le p huSet
    have hδ_lt : δ < p u := lt_of_le_of_lt (min_le_left _ _) (by linarith)
    exact (one_lt_div hδ_pos).mpr hδ_lt
  let target : (Fin n → Fin 2) → ℝ := fun u => p u / δ
  -- Limit of `probDist` as `α → ∞` is `q_δ(v) = (if v ∈ supp then p v / δ else 1) / Z_δ`.
  let wLim : (Fin n → Fin 2) → ℝ := fun v => if v ∈ supp then p v / δ else 1
  let ZLim : ℝ := ∑ v : Fin n → Fin 2, wLim v
  have hZLim_eq : ZLim = 1 / δ + ((Finset.univ \ suppSet).card : ℝ) := by
    have hsplit : ZLim = (∑ v ∈ suppSet, wLim v) + (∑ v ∈ Finset.univ \ suppSet, wLim v) := by
      dsimp [ZLim]
      rw [← Finset.sum_union disjoint_sdiff_self_right,
        Finset.union_sdiff_of_subset (Finset.subset_univ _)]
    rw [hsplit]
    have h1 : ∑ v ∈ suppSet, wLim v = 1 / δ := by
      have hsum_supp : ∑ v ∈ suppSet, p v = 1 := by
        rw [← hp_sum]
        apply Finset.sum_subset (Finset.subset_univ _)
        intro v _ hv
        simpa [suppSet] using hv
      calc
        ∑ v ∈ suppSet, wLim v = ∑ v ∈ suppSet, p v / δ := by
          refine Finset.sum_congr rfl fun v hv => ?_
          have hmem : v ∈ supp := (Finset.mem_toList).mpr hv
          simp only [wLim, ite_eq_left hmem]
        _ = (∑ v ∈ suppSet, p v) / δ := (Finset.sum_div _ _ _).symm
        _ = 1 / δ := by rw [hsum_supp]
    have h2 : ∑ v ∈ Finset.univ \ suppSet, wLim v = ((Finset.univ \ suppSet).card : ℝ) := by
      calc
        ∑ v ∈ Finset.univ \ suppSet, wLim v = ∑ _v ∈ Finset.univ \ suppSet, (1 : ℝ) := by
          refine Finset.sum_congr rfl fun v hv => ?_
          have hnot : v ∉ supp := by
            intro hm
            exact (Finset.mem_sdiff.mp hv).2 ((Finset.mem_toList).mp hm)
          simp [wLim, hnot]
        _ = ((Finset.univ \ suppSet).card : ℝ) := by simp
    rw [h1, h2]
  have hZLim_pos : 0 < ZLim := by
    rw [hZLim_eq]
    have : 0 < 1 / δ := one_div_pos.mpr hδ_pos
    positivity
  have hlim_prob : ∀ v, Filter.Tendsto (fun α : ℝ => (spikeRealRBM supp target α).probDist v)
      Filter.atTop (nhds (wLim v / ZLim)) := by
    intro v
    have hnum := spikeRealRBM_tendsto supp hnodup target htarget v
    have hden : Filter.Tendsto (fun α : ℝ => (spikeRealRBM supp target α).partition)
        Filter.atTop (nhds ZLim) :=
      tendsto_finset_sum' Finset.univ
        (fun u α => (spikeRealRBM supp target α).weight u) wLim
        (fun u _ => spikeRealRBM_tendsto supp hnodup target htarget u)
    exact hnum.div hden (ne_of_gt hZLim_pos)
  have hlim_l1 : Filter.Tendsto
      (fun α : ℝ => ∑ v : Fin n → Fin 2, |p v - (spikeRealRBM supp target α).probDist v|)
      Filter.atTop (nhds (∑ v : Fin n → Fin 2, |p v - wLim v / ZLim|)) :=
    tendsto_finset_sum' Finset.univ
      (fun v α => |p v - (spikeRealRBM supp target α).probDist v|)
      (fun v => |p v - wLim v / ZLim|)
      (fun v _ => (tendsto_const_nhds.sub (hlim_prob v)).abs)
  -- Bound the limiting `ℓ^1` error strictly below `ε`.
  have hcard_le : ((Finset.univ \ suppSet).card : ℝ) ≤ (2 ^ n : ℝ) := by
    have : (Finset.univ \ suppSet).card ≤ (Finset.univ : Finset (Fin n → Fin 2)).card :=
      Finset.card_le_univ _
    simpa [Fintype.card_fun, Fintype.card_fin] using (Nat.cast_le (α := ℝ)).mpr this
  have hlim_bound : (∑ v : Fin n → Fin 2, |p v - wLim v / ZLim|) < ε := by
    let c : ℝ := ((Finset.univ \ suppSet).card : ℝ)
    have hc_nonneg : 0 ≤ c := Nat.cast_nonneg _
    have hδZ : δ * ZLim = 1 + δ * c := by
      rw [hZLim_eq]
      field_simp [ne_of_gt hδ_pos]
      ring
    have h1_le : 1 ≤ 1 + δ * c := by linarith [mul_nonneg (le_of_lt hδ_pos) hc_nonneg]
    have hterm_le : ∀ v : Fin n → Fin 2,
        |p v - wLim v / ZLim| =
        if v ∈ supp then p v * (δ * c / (1 + δ * c)) else δ / (1 + δ * c) := by
      intro v
      by_cases hv : v ∈ supp
      · rw [ite_eq_left hv]
        have hw : wLim v / ZLim = p v / (1 + δ * c) := by
          simp only [wLim, ite_eq_left hv]
          rw [div_div, hδZ]
        rw [hw]
        have hsub : p v - p v / (1 + δ * c) = p v * (δ * c / (1 + δ * c)) := by
          field_simp [ne_of_gt (lt_of_lt_of_le zero_lt_one h1_le)]
          ring
        rw [hsub, abs_of_nonneg (by positivity [hp_nonneg v])]
      · rw [ite_eq_right hv]
        have hp0 : p v = 0 := by
          by_contra hne
          exact hv ((hmem_supp v).mpr hne)
        have hw : wLim v / ZLim = δ / (1 + δ * c) := by
          simp only [wLim, ite_eq_right hv]
          have hZeq : ZLim = (1 + δ * c) / δ := by
            rw [← hδZ]
            field_simp [ne_of_gt hδ_pos]
          rw [hZeq, one_div_div]
        rw [hp0, hw, zero_sub, abs_neg, abs_of_nonneg (by positivity)]
    simp_rw [hterm_le]
    have hsplit :
        (∑ v : Fin n → Fin 2, if v ∈ supp then p v * (δ * c / (1 + δ * c)) else δ / (1 + δ * c)) =
        (∑ v ∈ suppSet, p v * (δ * c / (1 + δ * c))) +
        (∑ _v ∈ Finset.univ \ suppSet, δ / (1 + δ * c)) := by
      have hdecomp : ∀ f : (Fin n → Fin 2) → ℝ,
          ∑ v : Fin n → Fin 2, f v = (∑ v ∈ suppSet, f v) + ∑ v ∈ Finset.univ \ suppSet, f v := by
        intro f
        rw [← Finset.sum_union disjoint_sdiff_self_right,
          Finset.union_sdiff_of_subset (Finset.subset_univ _)]
      rw [hdecomp]
      congr 1
      · refine Finset.sum_congr rfl fun v hv => ?_
        have hmem : v ∈ supp := (Finset.mem_toList).mpr hv
        simp only [ite_eq_left hmem]
      · refine Finset.sum_congr rfl fun v hv => ?_
        have hnot : v ∉ supp := fun hm => (Finset.mem_sdiff.mp hv).2 ((Finset.mem_toList).mp hm)
        simp only [ite_eq_right hnot]
    rw [hsplit]
    have hsum_supp : ∑ v ∈ suppSet, p v = 1 := by
      rw [← hp_sum]
      apply Finset.sum_subset (Finset.subset_univ _)
      intro v _ hv
      simpa [suppSet] using hv
    rw [← Finset.sum_mul, hsum_supp, one_mul, Finset.sum_const, nsmul_eq_mul]
    have htot : δ * c / (1 + δ * c) + c * (δ / (1 + δ * c)) = 2 * (δ * c) / (1 + δ * c) := by
      ring
    rw [htot]
    have hdiv_le : 2 * (δ * c) / (1 + δ * c) ≤ 2 * (δ * c) :=
      div_le_self (by positivity) h1_le
    have hδ_le : δ ≤ ε / (4 * (2 ^ n : ℝ)) := min_le_right _ _
    have h2n_pos : (0 : ℝ) < (2 ^ n : ℝ) := by positivity
    have hmul : δ * c ≤ ε / 4 := by
      calc
        δ * c ≤ (ε / (4 * (2 ^ n : ℝ))) * (2 ^ n : ℝ) :=
          mul_le_mul hδ_le hcard_le hc_nonneg (by positivity)
        _ = ε / 4 := by field_simp [ne_of_gt h2n_pos]
    linarith
  have hev := hlim_l1.eventually (gt_mem_nhds hlim_bound)
  rcases Filter.eventually_atTop.mp hev with ⟨α, hα⟩
  exact ⟨supp.length, spikeRealRBM supp target α, hlen, hα α le_rfl⟩

/-- **Classical RBM Universal Approximation Theorem (Kullback--Leibler divergence)**:
every probability distribution `p` on `{0, 1}^n` is approximated arbitrarily
closely in KL divergence by a real binary RBM with `m ≤ 2^n` hidden units. -/
theorem classical_rbm_uat_kl {n : ℕ} (p : (Fin n → Fin 2) → ℝ)
    (hp_nonneg : ∀ v, 0 ≤ p v) (hp_sum : ∑ v : Fin n → Fin 2, p v = 1)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ (m : ℕ) (rbm : RealBinaryRBM n m),
      m ≤ 2 ^ n ∧
      (∑ v : Fin n → Fin 2, if p v = 0 then 0 else p v * Real.log (p v / rbm.probDist v)) < ε := by
  classical
  let suppSet : Finset (Fin n → Fin 2) := Finset.univ.filter fun v => p v ≠ 0
  have hsupp_nonempty : suppSet.Nonempty := by
    by_contra hemp
    rw [Finset.not_nonempty_iff_eq_empty] at hemp
    have hall0 : ∀ v : Fin n → Fin 2, p v = 0 := by
      intro v
      by_contra hne
      have : v ∈ suppSet := Finset.mem_filter.mpr ⟨Finset.mem_univ v, hne⟩
      rw [hemp] at this
      exact Finset.notMem_empty v this
    simp [hall0] at hp_sum
  let minP : ℝ := suppSet.inf' hsupp_nonempty p
  have hminP_pos : 0 < minP := by
    rw [Finset.lt_inf'_iff]
    intro u hu
    exact lt_of_le_of_ne (hp_nonneg u) (Ne.symm (Finset.mem_filter.mp hu).2)
  -- If `‖p - q‖₁ < η` with `η < minP / 2`, then on `supp(p)`, `q v > p v / 2`
  -- and `log(p v / q v) ≤ p v / q v - 1 = (p v - q v) / q v ≤ 2 |p v - q v| / p v`,
  -- so `∑_{supp} p v log(p v / q v) ≤ 2 ‖p - q‖₁ < 2 η`!
  let η : ℝ := min (minP / 2) (ε / 2)
  have hη : 0 < η := lt_min (half_pos hminP_pos) (half_pos hε)
  rcases classical_rbm_uat_l1 p hp_nonneg hp_sum hη with ⟨m, rbm, hm, hl1⟩
  refine ⟨m, rbm, hm, ?_⟩
  have hterm : ∀ v : Fin n → Fin 2,
      (if p v = 0 then 0 else p v * Real.log (p v / rbm.probDist v)) ≤
      2 * |p v - rbm.probDist v| := by
    intro v
    by_cases hp0 : p v = 0
    · rw [ite_eq_left hp0]
      positivity
    · rw [ite_eq_right hp0]
      have hp_pos : 0 < p v := lt_of_le_of_ne (hp_nonneg v) (Ne.symm hp0)
      have hv_supp : v ∈ suppSet := Finset.mem_filter.mpr ⟨Finset.mem_univ v, hp0⟩
      have hmin_le : minP ≤ p v := Finset.inf'_le p hv_supp
      have hdiff_lt : |p v - rbm.probDist v| < η := by
        calc
          |p v - rbm.probDist v| ≤ ∑ u : Fin n → Fin 2, |p u - rbm.probDist u| :=
            Finset.single_le_sum (f := fun u => |p u - rbm.probDist u|)
              (fun u _ => abs_nonneg _) (Finset.mem_univ v)
          _ < η := hl1
      have hq_gt : p v / 2 < rbm.probDist v := by
        have h1 : |p v - rbm.probDist v| < p v / 2 :=
          lt_of_lt_of_le hdiff_lt (le_trans (min_le_left _ _) (by linarith))
        linarith [(abs_lt.mp h1).2]
      have hq_pos : 0 < rbm.probDist v := rbm.probDist_pos v
      have hlog_le : Real.log (p v / rbm.probDist v) ≤ p v / rbm.probDist v - 1 :=
        Real.log_le_sub_one_of_pos (div_pos hp_pos hq_pos)
      calc
        p v * Real.log (p v / rbm.probDist v)
            ≤ p v * (p v / rbm.probDist v - 1) :=
              mul_le_mul_of_nonneg_left hlog_le (le_of_lt hp_pos)
        _ = (p v / rbm.probDist v) * (p v - rbm.probDist v) := by
              field_simp [ne_of_gt hq_pos]
        _ ≤ (p v / rbm.probDist v) * |p v - rbm.probDist v| :=
              mul_le_mul_of_nonneg_left (le_abs_self _) (le_of_lt (div_pos hp_pos hq_pos))
        _ ≤ 2 * |p v - rbm.probDist v| := by
              have hratio : p v / rbm.probDist v ≤ 2 := by
                rw [div_le_iff₀ hq_pos]
                linarith
              exact mul_le_mul_of_nonneg_right hratio (abs_nonneg _)
  calc
    (∑ v : Fin n → Fin 2, if p v = 0 then 0 else p v * Real.log (p v / rbm.probDist v))
        ≤ ∑ v : Fin n → Fin 2, 2 * |p v - rbm.probDist v| :=
          Finset.sum_le_sum fun v _ => hterm v
    _ = 2 * ∑ v : Fin n → Fin 2, |p v - rbm.probDist v| := (Finset.mul_sum _ _ _).symm
    _ < 2 * η := by linarith
    _ ≤ ε := by linarith [min_le_right (minP / 2) (ε / 2)]

/-- Build a complex binary RBM placing one Hamming-spike hidden unit on each
configuration in `supp`, scaled globally by `δ > 0`. -/
noncomputable def spikeComplexRBM {n : ℕ} (supp : List (Fin n → Fin 2))
    (ψ : (Fin n → Fin 2) → ℂ) (δ α : ℝ) : BinaryRBM n supp.length where
  scale := Complex.log (δ : ℂ)
  visBias := 0
  hidBias := fun j =>
    Complex.log (ψ (supp.get j) / (δ : ℂ) - 1) + (α * negHammingBias (supp.get j) : ℂ)
  weights := fun j i => (α * negHammingWeight (supp.get j) i : ℂ)

lemma spikeComplexRBM_theta {n : ℕ} (supp : List (Fin n → Fin 2))
    (ψ : (Fin n → Fin 2) → ℂ) (δ α : ℝ) (v : Fin n → Fin 2) (j : Fin supp.length) :
    (spikeComplexRBM supp ψ δ α).theta v j =
      Complex.log (ψ (supp.get j) / (δ : ℂ) - 1) +
        ((α * (negHammingBias (supp.get j) +
          ∑ i : Fin n, negHammingWeight (supp.get j) i * bitReal (v i)) : ℝ) : ℂ) := by
  simp only [BinaryRBM.theta, spikeComplexRBM, bitVal, bitReal]
  push_cast
  simp only [mul_add, Finset.mul_sum, mul_assoc]
  ring

lemma spikeComplexRBM_tendsto {n : ℕ} (supp : List (Fin n → Fin 2)) (hnodup : supp.Nodup)
    (ψ : (Fin n → Fin 2) → ℂ) {δ : ℝ} (hδ : 0 < δ)
    (hsupp_ne : ∀ u ∈ supp, ψ u / (δ : ℂ) - 1 ≠ 0) (v : Fin n → Fin 2) :
    Filter.Tendsto (fun α : ℝ => (spikeComplexRBM supp ψ δ α).eval v) Filter.atTop
      (nhds (if v ∈ supp then ψ v else (δ : ℂ))) := by
  have hδC : (δ : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (ne_of_gt hδ)
  have hfactor : ∀ j : Fin supp.length,
      Filter.Tendsto (fun α : ℝ => 1 + Complex.exp ((spikeComplexRBM supp ψ δ α).theta v j))
        Filter.atTop
        (nhds (if supp.get j = v then ψ (supp.get j) / (δ : ℂ) else 1)) := by
    intro j
    by_cases heq : supp.get j = v
    · rw [ite_eq_left heq]
      have hconst : ∀ α : ℝ,
          1 + Complex.exp ((spikeComplexRBM supp ψ δ α).theta v j) =
            ψ (supp.get j) / (δ : ℂ) := by
        intro α
        rw [spikeComplexRBM_theta, heq, negHamming_self, mul_zero, Complex.ofReal_zero, add_zero]
        have hne : ψ v / (δ : ℂ) - 1 ≠ 0 := hsupp_ne v (heq ▸ List.get_mem supp j)
        rw [Complex.exp_log hne, ← heq]
        ring
      simp_rw [hconst]
      exact tendsto_const_nhds
    · rw [ite_eq_right heq]
      have hle : negHammingBias (supp.get j) +
          ∑ i : Fin n, negHammingWeight (supp.get j) i * bitReal (v i) ≤ -1 :=
        negHamming_le_neg_one heq
      have hnorm_lim : Filter.Tendsto
          (fun α : ℝ => ‖Complex.exp ((spikeComplexRBM supp ψ δ α).theta v j)‖)
          Filter.atTop (nhds 0) := by
        have hrew : ∀ α : ℝ,
            ‖Complex.exp ((spikeComplexRBM supp ψ δ α).theta v j)‖ =
            Real.exp ((Complex.log (ψ (supp.get j) / (δ : ℂ) - 1)).re +
              α * (negHammingBias (supp.get j) +
                ∑ i : Fin n, negHammingWeight (supp.get j) i * bitReal (v i))) := by
          intro α
          rw [spikeComplexRBM_theta, Complex.norm_exp]
          simp
        simp_rw [hrew]
        refine Real.tendsto_exp_atBot.comp ?_
        rw [Filter.tendsto_atBot]
        intro B
        filter_upwards [Filter.eventually_ge_atTop
            (max 0 ((Complex.log (ψ (supp.get j) / (δ : ℂ) - 1)).re - B))] with α hα
        have hα0 : 0 ≤ α := le_trans (le_max_left _ _) hα
        have hα1 : (Complex.log (ψ (supp.get j) / (δ : ℂ) - 1)).re - B ≤ α :=
          le_trans (le_max_right _ _) hα
        nlinarith
      have hexp0 : Filter.Tendsto
          (fun α : ℝ => Complex.exp ((spikeComplexRBM supp ψ δ α).theta v j))
          Filter.atTop (nhds 0) :=
        tendsto_zero_iff_norm_tendsto_zero.mpr hnorm_lim
      simpa using tendsto_const_nhds.add hexp0
  have hprod := tendsto_finset_prod' (Finset.univ : Finset (Fin supp.length))
    (fun j α => 1 + Complex.exp ((spikeComplexRBM supp ψ δ α).theta v j))
    (fun j => if supp.get j = v then ψ (supp.get j) / (δ : ℂ) else 1)
    (fun j _ => hfactor j)
  have hprod_val :
      (∏ j : Fin supp.length, if supp.get j = v then ψ (supp.get j) / (δ : ℂ) else 1) =
      if v ∈ supp then ψ v / (δ : ℂ) else 1 := by
    by_cases hv : v ∈ supp
    · rw [ite_eq_left hv]
      obtain ⟨j₀, hj₀⟩ := List.mem_iff_get.mp hv
      rw [Finset.prod_eq_single j₀]
      · rw [ite_eq_left hj₀, hj₀]
      · intro j _ hjne
        have hne : supp.get j ≠ v := fun h => hjne (hnodup.get_inj_iff.mp (h.trans hj₀.symm))
        rw [ite_eq_right hne]
      · intro h; exact absurd (Finset.mem_univ j₀) h
    · rw [ite_eq_right hv]
      apply Finset.prod_eq_one
      intro j _
      have hne : supp.get j ≠ v := fun h => hv (h ▸ List.get_mem supp j)
      rw [ite_eq_right hne]
  rw [hprod_val] at hprod
  have hmul := tendsto_const_nhds (x := (δ : ℂ)).mul hprod
  have hlim_eq : (δ : ℂ) * (if v ∈ supp then ψ v / (δ : ℂ) else 1) =
      if v ∈ supp then ψ v else (δ : ℂ) := by
    split_ifs
    · exact mul_div_cancel₀ _ hδC
    · ring
  rw [hlim_eq] at hmul
  refine hmul.congr fun α => ?_
  rw [BinaryRBM.eval_eq_prod]
  simp only [spikeComplexRBM, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero,
    Complex.exp_log hδC]

/-- **Universal Approximation of `n`-qubit Quantum States by Complex RBMs**:
every `n`-qubit state vector `ψ : (Fin n → Fin 2) → ℂ` is approximated
arbitrarily closely in both `ℓ^∞` and `ℓ^2` norms by a complex binary RBM with
at most `2^n` hidden units. -/
theorem complex_rbm_quantum_uat {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) {ε : ℝ} (hε : 0 < ε) :
    ∃ (m : ℕ) (rbm : BinaryRBM n m),
      m ≤ 2 ^ n ∧
      (∀ v, ‖ψ v - rbm.eval v‖ < ε) ∧
      Real.sqrt (∑ v : Fin n → Fin 2, ‖ψ v - rbm.eval v‖ ^ 2) < ε := by
  classical
  let suppSet : Finset (Fin n → Fin 2) := Finset.univ.filter fun v => ψ v ≠ 0
  let supp : List (Fin n → Fin 2) := suppSet.toList
  have hnodup : supp.Nodup := Finset.nodup_toList suppSet
  have hlen : supp.length ≤ 2 ^ n := by
    calc
      supp.length = suppSet.card := Finset.length_toList suppSet
      _ ≤ (Finset.univ : Finset (Fin n → Fin 2)).card := Finset.card_le_univ _
      _ = 2 ^ n := by simp [Fintype.card_fin]
  by_cases hemp : suppSet.Nonempty
  · let minNorm : ℝ := suppSet.inf' hemp fun v => ‖ψ v‖
    have hmin_pos : 0 < minNorm := by
      rw [Finset.lt_inf'_iff]
      intro u hu
      exact norm_pos_iff.mpr (Finset.mem_filter.mp hu).2
    let δ : ℝ := min (minNorm / 2) (ε / (2 * (2 ^ n : ℝ)))
    have hδ_pos : 0 < δ := lt_min (half_pos hmin_pos) (div_pos hε (by positivity))
    have hsupp_ne : ∀ u ∈ supp, ψ u / (δ : ℂ) - 1 ≠ 0 := by
      intro u hu h0
      have hEq : ψ u = (δ : ℂ) := by
        have h1 : ψ u / (δ : ℂ) = 1 := sub_eq_zero.mp h0
        have hδC : (δ : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (ne_of_gt hδ_pos)
        calc
          ψ u = (ψ u / (δ : ℂ)) * (δ : ℂ) := (div_mul_cancel₀ _ hδC).symm
          _ = (δ : ℂ) := by rw [h1, one_mul]
      have hnorm : ‖ψ u‖ = δ := by
        rw [hEq, Complex.norm_real, Real.norm_of_nonneg (le_of_lt hδ_pos)]
      have hle : minNorm ≤ ‖ψ u‖ := Finset.inf'_le (fun v => ‖ψ v‖) ((Finset.mem_toList).mp hu)
      have hδ_lt : δ < minNorm := lt_of_le_of_lt (min_le_left _ _) (by linarith)
      linarith
    let targetLim : (Fin n → Fin 2) → ℂ := fun v => if v ∈ supp then ψ v else (δ : ℂ)
    have hpt_lim : ∀ v, Filter.Tendsto (fun α : ℝ => ‖ψ v - (spikeComplexRBM supp ψ δ α).eval v‖)
        Filter.atTop (nhds ‖ψ v - targetLim v‖) := fun v =>
      (tendsto_const_nhds.sub (spikeComplexRBM_tendsto supp hnodup ψ hδ_pos hsupp_ne v)).norm
    have hpt_bd : ∀ v, ‖ψ v - targetLim v‖ < ε / (2 ^ n : ℝ) := by
      intro v
      by_cases hv : v ∈ supp
      · simp only [targetLim, ite_eq_left hv, sub_self, norm_zero]
        positivity
      · have hψ0 : ψ v = 0 := by
          by_contra hne
          exact hv ((Finset.mem_toList).mpr (Finset.mem_filter.mpr ⟨Finset.mem_univ v, hne⟩))
        simp only [targetLim, ite_eq_right hv, hψ0, zero_sub, norm_neg, Complex.norm_real,
          Real.norm_of_nonneg (le_of_lt hδ_pos)]
        have h1 : δ ≤ ε / (2 * (2 ^ n : ℝ)) := min_le_right _ _
        have h2 : ε / (2 * (2 ^ n : ℝ)) < ε / (2 ^ n : ℝ) := by
          have hpos : (0 : ℝ) < (2 ^ n : ℝ) := by positivity
          rw [div_lt_div_iff₀ (by positivity) hpos]
          nlinarith
        exact lt_of_le_of_lt h1 h2
    have hev_all : ∀ᶠ α : ℝ in Filter.atTop,
        ∀ v : Fin n → Fin 2, ‖ψ v - (spikeComplexRBM supp ψ δ α).eval v‖ < ε / (2 ^ n : ℝ) := by
      rw [Filter.eventually_all]
      intro v
      exact (hpt_lim v).eventually (gt_mem_nhds (hpt_bd v))
    rcases Filter.eventually_atTop.mp hev_all with ⟨α, hα⟩
    have hbd := hα α le_rfl
    refine ⟨supp.length, spikeComplexRBM supp ψ δ α, hlen, ?_, ?_⟩
    · intro v
      have h1 : (1 : ℝ) ≤ (2 ^ n : ℝ) := one_le_pow₀ (by norm_num)
      exact lt_of_lt_of_le (hbd v) (div_le_self (le_of_lt hε) h1)
    · have hsq_sum :
          (∑ v : Fin n → Fin 2, ‖ψ v - (spikeComplexRBM supp ψ δ α).eval v‖ ^ 2) < ε ^ 2 := by
        have hlt : (∑ v : Fin n → Fin 2, ‖ψ v - (spikeComplexRBM supp ψ δ α).eval v‖ ^ 2) <
            ∑ _v : Fin n → Fin 2, (ε / (2 ^ n : ℝ)) ^ 2 := by
          refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun v _ => ?_
          have hq_pos : 0 < ε / (2 ^ n : ℝ) := by positivity
          exact sq_lt_sq' (by linarith [norm_nonneg (ψ v - (spikeComplexRBM supp ψ δ α).eval v)])
            (hbd v)
        have hcard : (∑ _v : Fin n → Fin 2, (ε / (2 ^ n : ℝ)) ^ 2) =
            (2 ^ n : ℝ) * (ε / (2 ^ n : ℝ)) ^ 2 := by
          simp [Fintype.card_fin]
        rw [hcard] at hlt
        have hle : (2 ^ n : ℝ) * (ε / (2 ^ n : ℝ)) ^ 2 ≤ ε ^ 2 := by
          have h1 : (1 : ℝ) ≤ (2 ^ n : ℝ) := one_le_pow₀ (by norm_num)
          have hpos : (0 : ℝ) < (2 ^ n : ℝ) := by positivity
          have hsq : (2 ^ n : ℝ) ≤ (2 ^ n : ℝ) ^ 2 := by nlinarith
          rw [div_pow, mul_div_assoc', div_le_iff₀ (by positivity)]
          nlinarith [sq_nonneg ε]
        linarith
      exact (Real.sqrt_lt' hε).mpr hsq_sum
  · -- Identically zero state `ψ = 0`: take 0 hidden units with small scale `δ`.
    rw [Finset.not_nonempty_iff_eq_empty] at hemp
    have hall0 : ∀ v : Fin n → Fin 2, ψ v = 0 := by
      intro v
      by_contra hne
      have : v ∈ suppSet := Finset.mem_filter.mpr ⟨Finset.mem_univ v, hne⟩
      rw [hemp] at this
      exact Finset.notMem_empty v this
    let δ : ℝ := ε / (2 * (2 ^ n : ℝ))
    have hδ_pos : 0 < δ := div_pos hε (by positivity)
    have hδC : (δ : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (ne_of_gt hδ_pos)
    let rbm : BinaryRBM n 0 := ⟨Complex.log (δ : ℂ), 0, Fin.elim0, Fin.elim0⟩
    have heval : ∀ v, rbm.eval v = (δ : ℂ) := by
      intro v
      rw [BinaryRBM.eval_eq_prod]
      simp [rbm, Complex.exp_log hδC]
    refine ⟨0, rbm, Nat.zero_le _, ?_, ?_⟩
    · intro v
      rw [hall0 v, heval v, zero_sub, norm_neg, Complex.norm_real,
        Real.norm_of_nonneg (le_of_lt hδ_pos)]
      have h1 : (1 : ℝ) ≤ (2 ^ n : ℝ) := one_le_pow₀ (by norm_num)
      dsimp [δ]
      rw [div_lt_iff₀ (by positivity)]
      nlinarith
    · have hsq_sum : (∑ v : Fin n → Fin 2, ‖ψ v - rbm.eval v‖ ^ 2) < ε ^ 2 := by
        have hrew : ∀ v : Fin n → Fin 2, ‖ψ v - rbm.eval v‖ ^ 2 = δ ^ 2 := by
          intro v
          rw [hall0 v, heval v, zero_sub, norm_neg, Complex.norm_real,
            Real.norm_of_nonneg (le_of_lt hδ_pos)]
        simp_rw [hrew]
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fin,
          nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat]
        have h1 : (1 : ℝ) ≤ (2 ^ n : ℝ) := one_le_pow₀ (by norm_num)
        have hpos : (0 : ℝ) < (2 ^ n : ℝ) := by positivity
        have hsq : (2 ^ n : ℝ) ≤ (2 ^ n : ℝ) ^ 2 := by nlinarith
        have hε2 : 0 < ε ^ 2 := sq_pos_of_pos hε
        dsimp [δ]
        rw [div_pow, mul_div_assoc', div_lt_iff₀ (by positivity)]
        nlinarith
      exact (Real.sqrt_lt' hε).mpr hsq_sum

end RBM
end RigorousNN
