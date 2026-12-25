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
   2011): a probability distribution on `{0, 1}^n` whose support is covered by `k` pairs of
   configurations that differ in one entry is approximated arbitrarily closely in `ℓ^1`
   (total variation) and Kullback--Leibler divergence by real binary RBMs with `k - 1` hidden
   units (`classical_rbm_uat_of_edges`). Hence `2^(n-1) - 1` hidden units suffice for every
   distribution (`classical_rbm_uat`).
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

/-- The configuration `v` lies on the edge `(x, i)` of the cube `{0, 1}^n`: it agrees with `x` in
all entries but possibly the `i`-th. -/
def OnEdge {n : ℕ} (e : (Fin n → Fin 2) × Fin n) (v : Fin n → Fin 2) : Prop :=
  ∀ j ≠ e.2, v j = e.1 j

/-- An affine function with prescribed values on an edge and a small exponential elsewhere. -/
lemma exists_affine_on_edge {n : ℕ} (e : (Fin n → Fin 2) × Fin n) (F : (Fin n → Fin 2) → ℝ)
    {ε : ℝ} (hε : 0 < ε) : ∃ (b : ℝ) (w : Fin n → ℝ),
      (∀ v, OnEdge e v → b + ∑ j, w j * bitReal (v j) = F v) ∧
      ∀ v, ¬ OnEdge e v → Real.exp (b + ∑ j, w j * bitReal (v j)) < ε := by
  obtain ⟨x, i⟩ := e
  let s := F (Function.update x i 0)
  let t := F (Function.update x i 1) - s
  let β := s + |t| - Real.log ε + 1
  let D : (Fin n → Fin 2) → ℝ := fun v => ∑ j, if j = i ∨ v j = x j then (0 : ℝ) else 1
  let β' := max β 0
  have hval : ∀ v, s - β' * (∑ j, if j = i then 0 else bitReal (x j)) +
      ∑ j, (if j = i then t else β' * (2 * bitReal (x j) - 1)) * bitReal (v j) =
        s + t * bitReal (v i) - β' * D v := by
    intro v
    have h1 : ∀ j, (if j = i then t else β' * (2 * bitReal (x j) - 1)) * bitReal (v j) =
        (if j = i then t * bitReal (v j) else 0) +
          β' * (if j = i then 0 else bitReal (x j)) -
          β' * (if j = i ∨ v j = x j then (0 : ℝ) else 1) := by
      intro j
      by_cases hj : j = i
      · simp [hj]
      · generalize v j = a
        generalize x j = b
        fin_cases a <;> fin_cases b <;> simp [hj, bitReal]
        ring
    simp only [h1, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, D,
      Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    ring
  refine ⟨_, _, fun v hv => (hval v).trans ?_, fun v hv => ?_⟩
  · have hD : D v = 0 := Finset.sum_eq_zero fun j _ => by
      by_cases hj : j = i
      · simp [hj]
      · simp [hv j hj]
    have hv' : v = Function.update x i (v i) := by
      funext j
      by_cases hj : j = i
      · subst hj; simp
      · simpa [hj] using hv j hj
    rw [hD]
    rcases (by omega : v i = 0 ∨ v i = 1) with h | h
    · rw [hv', h]; simp [s, bitReal]
    · rw [hv', h]; simp [s, t, bitReal]
  · rw [hval v, ← Real.lt_log_iff_exp_lt hε]
    have hD : 1 ≤ D v := by
      simp only [OnEdge, not_forall] at hv
      obtain ⟨j, hj, hvj⟩ := hv
      calc (1 : ℝ) = if j = i ∨ v j = x j then (0 : ℝ) else 1 := by simp [hj, hvj]
        _ ≤ D v := Finset.single_le_sum
          (f := fun j => if j = i ∨ v j = x j then (0 : ℝ) else 1)
          (fun j _ => by split_ifs <;> norm_num) (Finset.mem_univ j)
    have ht : t * bitReal (v i) ≤ |t| := by
      rcases (by omega : v i = 0 ∨ v i = 1) with h | h
      · simp [h, bitReal]
      · simpa [h, bitReal] using le_abs_self t
    have h1 : β' ≤ β' * D v := le_mul_of_one_le_right (le_max_right _ _) hD
    have h2 : β ≤ β' := le_max_left _ _
    simp only [β] at h2
    linarith

open Classical in
/-- **Theorem 1 of Montúfar and Ay (2011), unnormalized.** A nonnegative function supported on
the union of `m + 1` edges is a limit of multiples of weights of machines with `m` hidden units. -/
theorem exists_weight_near_of_edges {n : ℕ} (E : Finset ((Fin n → Fin 2) × Fin n))
    (hE : E.Nonempty) : ∀ (h : (Fin n → Fin 2) × Fin n → (Fin n → Fin 2) → ℝ),
      (∀ e ∈ E, ∀ v, 0 < h e v) → ∀ ε > 0, ∃ m, m + 1 = E.card ∧
        ∃ (rbm : RealBinaryRBM n m) (c : ℝ), 0 < c ∧
          ∀ v, |c * rbm.weight v - ∑ e ∈ E, if OnEdge e v then h e v else 0| < ε := by
  induction hE using Finset.Nonempty.cons_induction with
  | singleton e =>
    intro h hh ε hε
    obtain ⟨b, w, h1, h2⟩ := exists_affine_on_edge e (fun v => Real.log (h e v)) hε
    refine ⟨0, by simp, ⟨w, Fin.elim0, Fin.elim0⟩, Real.exp b, Real.exp_pos b, fun v => ?_⟩
    rw [RealBinaryRBM.weight_eq_prod, Finset.sum_singleton]
    simp only [Finset.univ_eq_empty, Finset.prod_empty, mul_one, ← Real.exp_add]
    by_cases hv : OnEdge e v
    · simp [hv, h1 v hv, Real.exp_log (hh e (by simp) v), hε]
    · simpa [hv] using h2 v hv
  | cons e E he hE ih =>
    intro h hh ε hε
    obtain ⟨m, hm, rbm, c, hc, hq⟩ := ih h (fun e he v => hh e (Finset.mem_cons_of_mem he) v)
      (ε / 2) (half_pos hε)
    have hpos : ∀ v, 0 < c * rbm.weight v := fun v => mul_pos hc (rbm.weight_pos v)
    set G := ∑ v, c * rbm.weight v
    have hG : ∀ v, c * rbm.weight v ≤ G := fun v =>
      Finset.single_le_sum (fun v _ => (hpos v).le) (Finset.mem_univ v)
    have hG0 : 0 < G := (hpos 0).trans_le (hG 0)
    obtain ⟨b, w, h1, h2⟩ := exists_affine_on_edge e
      (fun v => Real.log (h e v / (c * rbm.weight v))) (div_pos (half_pos hε) hG0)
    refine ⟨m + 1, by rw [Finset.card_cons, hm],
      ⟨rbm.visBias, Fin.cons b rbm.hidBias, Fin.cons w rbm.weights⟩, c, hc, fun v => ?_⟩
    have hw : c * (⟨rbm.visBias, Fin.cons b rbm.hidBias, Fin.cons w rbm.weights⟩ :
        RealBinaryRBM n (m + 1)).weight v =
          c * rbm.weight v + c * rbm.weight v * Real.exp (b + ∑ j, w j * bitReal (v j)) := by
      rw [RealBinaryRBM.weight_eq_prod, RealBinaryRBM.weight_eq_prod, Fin.prod_univ_succ]
      simp only [RealBinaryRBM.theta, Fin.cons_zero, Fin.cons_succ]
      ring
    have hsmall : |c * rbm.weight v * Real.exp (b + ∑ j, w j * bitReal (v j)) -
        if OnEdge e v then h e v else 0| < ε / 2 := by
      by_cases hv : OnEdge e v
      · rw [h1 v hv, Real.exp_log (div_pos (hh e (Finset.mem_cons_self e E) v) (hpos v)),
          mul_div_cancel₀ _ (hpos v).ne', ite_eq_left hv, sub_self, abs_zero]
        exact half_pos hε
      · rw [ite_eq_right hv, sub_zero, abs_of_pos (mul_pos (hpos v) (Real.exp_pos _))]
        calc _ ≤ G * Real.exp (b + ∑ j, w j * bitReal (v j)) :=
              mul_le_mul_of_nonneg_right (hG v) (Real.exp_pos _).le
          _ < G * (ε / 2 / G) := mul_lt_mul_of_pos_left (h2 v hv) hG0
          _ = ε / 2 := mul_div_cancel₀ _ hG0.ne'
    rw [hw, Finset.sum_cons]
    have := abs_add_le (c * rbm.weight v - ∑ e ∈ E, if OnEdge e v then h e v else 0)
      (c * rbm.weight v * Real.exp (b + ∑ j, w j * bitReal (v j)) -
        if OnEdge e v then h e v else 0)
    calc _ = _ := by congr 1; ring
      _ ≤ _ := this
      _ < ε / 2 + ε / 2 := add_lt_add (hq v) hsmall
      _ = ε := add_halves ε

/-- Normalizing an approximation of a probability distribution at most doubles the `ℓ¹` error. -/
lemma sum_abs_sub_probDist_le {n m : ℕ} (rbm : RealBinaryRBM n m) {p : (Fin n → Fin 2) → ℝ}
    (hp : ∑ v, p v = 1) {c : ℝ} (hc : 0 < c) :
    ∑ v, |p v - rbm.probDist v| ≤ 2 * ∑ v, |c * rbm.weight v - p v| := by
  have hZ : 0 < rbm.partition := rbm.partition_pos
  have hq : ∀ v, 0 ≤ rbm.probDist v := fun v => (rbm.probDist_pos v).le
  have h1 : ∀ v, c * rbm.weight v = rbm.probDist v * (c * rbm.partition) := fun v => by
    rw [RealBinaryRBM.probDist]; field_simp
  have h2 : |c * rbm.partition - 1| ≤ ∑ v, |c * rbm.weight v - p v| := by
    rw [RealBinaryRBM.partition, Finset.mul_sum, ← hp, ← Finset.sum_sub_distrib]
    exact Finset.abs_sum_le_sum_abs _ _
  calc ∑ v, |p v - rbm.probDist v|
      ≤ ∑ v, (|c * rbm.weight v - p v| + rbm.probDist v * |c * rbm.partition - 1|) := by
        refine Finset.sum_le_sum fun v _ => ?_
        rw [← abs_of_nonneg (hq v), ← abs_mul, abs_of_nonneg (hq v), abs_sub_comm (c * _) (p v)]
        refine le_trans (le_of_eq ?_) (abs_add_le _ _)
        congr 1
        rw [h1]; ring
    _ = ∑ v, |c * rbm.weight v - p v| + |c * rbm.partition - 1| := by
        rw [Finset.sum_add_distrib, ← Finset.sum_mul, rbm.sum_probDist, one_mul]
    _ ≤ _ := by linarith

/-- The Kullback--Leibler divergence is small if the `ℓ¹` distance is small. -/
lemma exists_kl_lt_of_l1_lt {n : ℕ} {p : (Fin n → Fin 2) → ℝ} (hp : ∀ v, 0 ≤ p v) {ε : ℝ}
    (hε : 0 < ε) : ∃ η > 0, ∀ q : (Fin n → Fin 2) → ℝ, ∑ v, |p v - q v| < η →
      ∑ v, (if p v = 0 then 0 else p v * Real.log (p v / q v)) < ε := by
  obtain ⟨a, ha, hap⟩ : ∃ a > 0, ∀ v, p v ≠ 0 → a ≤ p v := by
    by_cases h : (Finset.univ.filter fun v => p v ≠ 0).Nonempty
    · obtain ⟨u, hu, hmin⟩ := Finset.exists_min_image _ p h
      exact ⟨p u, (hp u).lt_of_ne' (by simpa using hu), fun v hv => hmin v (by simpa using hv)⟩
    · refine ⟨1, one_pos, fun v hv => absurd ⟨v, by simpa using hv⟩ h⟩
  refine ⟨min (a / 2) (ε / 2), lt_min (half_pos ha) (half_pos hε), fun q hq => ?_⟩
  have hterm : ∀ v, (if p v = 0 then 0 else p v * Real.log (p v / q v)) ≤ 2 * |p v - q v| := by
    intro v
    split_ifs with h0
    · positivity
    have hpv : 0 < p v := (hp v).lt_of_ne' h0
    have hd : |p v - q v| < a / 2 :=
      ((Finset.single_le_sum (f := fun u => |p u - q u|) (fun _ _ => abs_nonneg _)
        (Finset.mem_univ v)).trans_lt hq).trans_le (min_le_left _ _)
    have hqv : p v / 2 < q v := by linarith [(abs_lt.mp hd).2, hap v h0]
    have hq0 : 0 < q v := (half_pos hpv).trans hqv
    calc p v * Real.log (p v / q v) ≤ p v * (p v / q v - 1) :=
          mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (div_pos hpv hq0)) hpv.le
      _ = p v / q v * (p v - q v) := by field_simp
      _ ≤ p v / q v * |p v - q v| := by gcongr; exact le_abs_self _
      _ ≤ 2 * |p v - q v| := by
          gcongr
          rw [div_le_iff₀ hq0]; linarith
  calc _ ≤ ∑ v, 2 * |p v - q v| := Finset.sum_le_sum fun v _ => hterm v
    _ = 2 * ∑ v, |p v - q v| := (Finset.mul_sum _ _ _).symm
    _ < ε := by linarith [hq.trans_le (min_le_right (a / 2) (ε / 2))]

/-- **Universal approximation by reduced RBMs** (Montúfar and Ay 2011, Theorem 1). Let the support
of the probability distribution `p` on `{0, 1}^n` be covered by `k` pairs of configurations that
differ in one entry. Then `p` is approximated arbitrarily well, in `ℓ¹` and in Kullback--Leibler
divergence, by RBMs with `k - 1` hidden units. -/
theorem classical_rbm_uat_of_edges {n : ℕ} {p : (Fin n → Fin 2) → ℝ} (hp : ∀ v, 0 ≤ p v)
    (hp1 : ∑ v, p v = 1) (E : Finset ((Fin n → Fin 2) × Fin n))
    (hE : ∀ v, p v ≠ 0 → ∃ e ∈ E, OnEdge e v) {ε : ℝ} (hε : 0 < ε) :
    ∃ rbm : RealBinaryRBM n (E.card - 1), (∑ v, |p v - rbm.probDist v|) < ε ∧
      (∑ v, if p v = 0 then 0 else p v * Real.log (p v / rbm.probDist v)) < ε := by
  classical
  obtain ⟨η, hη, hkl⟩ := exists_kl_lt_of_l1_lt hp hε
  have hne : E.Nonempty := by
    by_contra h
    rw [Finset.not_nonempty_iff_eq_empty] at h
    have h0 : ∀ v, p v = 0 := fun v => by
      by_contra hv
      obtain ⟨e, he, -⟩ := hE v hv
      simp [h] at he
    simp [h0] at hp1
  -- Assign each point of the support to one edge; all edges get a small mass `δ` in addition.
  have hE' : ∀ v, ∃ e, p v ≠ 0 → e ∈ E ∧ OnEdge e v := fun v => by
    by_cases h0 : p v = 0
    · exact ⟨hne.choose, fun h => absurd h0 h⟩
    · exact (hE v h0).imp fun e he _ => he
  choose φ hφ using hE'
  let ζ := min ε η
  have hζ : 0 < ζ := lt_min hε hη
  have hk : (0 : ℝ) < E.card := by exact_mod_cast hne.card_pos
  let δ := ζ / (8 * 2 ^ n * E.card)
  have hδ : 0 < δ := by positivity
  obtain ⟨m, hm, rbm, c, hc, hq⟩ := exists_weight_near_of_edges E hne
    (fun e v => δ + if p v ≠ 0 ∧ φ v = e then p v else 0)
    (fun e _ v => add_pos_of_pos_of_nonneg hδ (by split_ifs <;> simp [hp v]))
    (ζ / (8 * 2 ^ n)) (by positivity)
  obtain rfl : m = E.card - 1 := by omega
  have hsum : ∀ v, |(∑ e ∈ E, if OnEdge e v then δ + (if p v ≠ 0 ∧ φ v = e then p v else 0) else 0)
      - p v| ≤ ζ / (8 * 2 ^ n) := by
    intro v
    have h1 : (∑ e ∈ E, if OnEdge e v then δ + (if p v ≠ 0 ∧ φ v = e then p v else 0) else 0) =
        (∑ e ∈ E, if OnEdge e v then δ else 0) + p v := by
      have h2 : ∀ e ∈ E, (if OnEdge e v then δ + (if p v ≠ 0 ∧ φ v = e then p v else 0) else 0) =
          (if OnEdge e v then δ else 0) + if φ v = e then p v else 0 := fun e _ => by
        by_cases h0 : p v = 0
        · simp [h0]
        · by_cases h3 : φ v = e
          · subst h3; simp [(hφ v h0).2, h0]
          · simp [h3]
      rw [Finset.sum_congr rfl h2, Finset.sum_add_distrib, Finset.sum_ite_eq]
      by_cases h0 : p v = 0
      · simp [h0]
      · simp [(hφ v h0).1]
    rw [h1, add_sub_cancel_right, abs_of_nonneg (Finset.sum_nonneg fun _ _ => by
      split_ifs <;> simp [hδ.le])]
    calc _ ≤ ∑ _e ∈ E, δ := Finset.sum_le_sum fun _ _ => by split_ifs <;> simp [hδ.le]
      _ = ζ / (8 * 2 ^ n) := by
          rw [Finset.sum_const, nsmul_eq_mul]
          simp only [δ]
          field_simp
  have hl1 : ∑ v, |p v - rbm.probDist v| < ζ := by
    refine (sum_abs_sub_probDist_le rbm hp1 hc).trans_lt ?_
    have h1 : ∀ v, |c * rbm.weight v - p v| ≤ ζ / (4 * 2 ^ n) := fun v => by
      refine (abs_sub_le _ _ _).trans ((add_le_add (hq v).le (hsum v)).trans (le_of_eq ?_))
      field_simp
      norm_num
    calc _ ≤ 2 * ∑ _v : Fin n → Fin 2, ζ / (4 * 2 ^ n) := by gcongr with v; exact h1 v
      _ = ζ / 2 := by
          rw [Finset.sum_const, nsmul_eq_mul]
          simp only [Finset.card_univ, Fintype.card_fun, Fintype.card_fin, Nat.cast_pow,
            Nat.cast_ofNat]
          field_simp
          norm_num
      _ < ζ := half_lt_self hζ
  exact ⟨rbm, hl1.trans_le (min_le_left _ _), hkl _ (hl1.trans_le (min_le_right _ _))⟩

/-- **Classical RBM universal approximation** (Le Roux and Bengio 2008; Montúfar and Ay 2011,
Corollary 1): every probability distribution on `{0, 1}^n` is approximated arbitrarily well, in
`ℓ¹` and in Kullback--Leibler divergence, by RBMs with `2^(n-1) - 1` hidden units. -/
theorem classical_rbm_uat {n : ℕ} {p : (Fin n → Fin 2) → ℝ} (hp : ∀ v, 0 ≤ p v)
    (hp1 : ∑ v, p v = 1) {ε : ℝ} (hε : 0 < ε) :
    ∃ rbm : RealBinaryRBM n (2 ^ (n - 1) - 1), (∑ v, |p v - rbm.probDist v|) < ε ∧
      (∑ v, if p v = 0 then 0 else p v * Real.log (p v / rbm.probDist v)) < ε := by
  classical
  cases n with
  | zero =>
    let rbm : RealBinaryRBM 0 (2 ^ (0 - 1) - 1) := ⟨0, 0, 0⟩
    have h1 : ∀ v, p v = 1 := fun v => by rw [← hp1, Fintype.sum_unique, Subsingleton.elim v]
    have h2 : ∀ v, rbm.probDist v = 1 := fun v => by
      rw [← rbm.sum_probDist, Fintype.sum_unique, Subsingleton.elim v]
    exact ⟨rbm, by simp [h1, h2, hε], by simp [h1, h2, hε]⟩
  | succ n =>
    -- The edges in the direction of the first entry.
    let E : Finset ((Fin (n + 1) → Fin 2) × Fin (n + 1)) :=
      Finset.univ.map ⟨fun u : Fin n → Fin 2 => (Fin.cons 0 u, 0), fun u u' h => by
        simpa using h⟩
    have hcard : E.card = 2 ^ n := by simp [E]
    have := classical_rbm_uat_of_edges hp hp1 E (fun v _ => ⟨(Fin.cons 0 (Fin.tail v), 0),
      Finset.mem_map_of_mem _ (Finset.mem_univ (Fin.tail v)), fun j hj => by
        obtain ⟨j, rfl⟩ := Fin.exists_succ_eq.mpr hj
        simp [Fin.tail]⟩) hε
    rwa [hcard] at this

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
