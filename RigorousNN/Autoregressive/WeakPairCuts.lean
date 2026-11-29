/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.WeakPairProducts

/-! # Individual prefix errors do not determine all-order approximation error -/

namespace RigorousNN.Autoregressive.WeakPairs

open RBM

private def Separable {n : ℕ} (S : Finset (Fin n)) (ψ : (Fin n → Fin 2) → ℂ) : Prop :=
  ∃ f : (↥S → Fin 2) → ℂ, ∃ g : (↥Sᶜ → Fin 2) → ℂ,
    ∀ x y, ψ (joinConfig S x y) = f x * g y

private theorem Separable.rank_le {n : ℕ} {S : Finset (Fin n)} {ψ : (Fin n → Fin 2) → ℂ}
    (h : Separable S ψ) : (bipartitionMatrix S ψ).rank ≤ 1 := by
  obtain ⟨f,g,hh⟩ := h
  simpa only [Fintype.card_fin] using matrix_rank_le_of_sum_mul (κ := Fin 1) (bipartitionMatrix S ψ)
    (fun _ => f) (fun _ => g)
    (fun x y => by simpa only [Fin.sum_univ_one, bipartitionMatrix] using hh x y)

private theorem sep_inside {n : ℕ} {S : Finset (Fin n)} (ψ : (Fin n → Fin 2) → ℂ)
    (h : ∀ v w, (∀ i ∈ S, v i = w i) → ψ v = ψ w) : Separable S ψ := by
  refine ⟨fun x => ψ (joinConfig S x 0), fun _ => 1, fun x y => ?_⟩
  rw [mul_one]
  exact h _ _ fun i hi => by simp [joinConfig, hi]

private theorem sep_outside {n : ℕ} {S : Finset (Fin n)} (ψ : (Fin n → Fin 2) → ℂ)
    (h : ∀ v w, (∀ i ∉ S, v i = w i) → ψ v = ψ w) : Separable S ψ := by
  refine ⟨fun _ => 1, fun y => ψ (joinConfig S 0 y), fun x y => ?_⟩
  rw [one_mul]
  exact h _ _ fun i hi => by simp [joinConfig, hi]

private theorem sep_atom {n : ℕ} (S : Finset (Fin n)) (i : Fin n) (f : Fin 2 → ℂ) :
    Separable S (fun v => f (v i)) := by
  by_cases hi : i ∈ S
  · exact sep_inside _ fun _ _ h => congrArg f (h i hi)
  · exact sep_outside _ fun _ _ h => congrArg f (h i hi)

private theorem Separable.mul {n : ℕ} {S : Finset (Fin n)} {ψ φ : (Fin n → Fin 2) → ℂ}
    (h : Separable S ψ) (h' : Separable S φ) : Separable S (fun v => ψ v * φ v) := by
  obtain ⟨f,g,h⟩ := h
  obtain ⟨f',g',h'⟩ := h'
  refine ⟨fun x => f x * f' x, fun y => g y * g' y, fun x y => ?_⟩
  dsimp only
  rw [h,h']; ring

private theorem sep_prod {n : ℕ} {ι : Type*} [Fintype ι] {S : Finset (Fin n)}
    (F : ι → (Fin n → Fin 2) → ℂ) (h : ∀ j, Separable S (F j)) :
    Separable S (fun v => ∏ j, F j v) := by
  choose f g hh using h
  refine ⟨fun x => ∏ j, f j x, fun y => ∏ j, g j y, fun x y => ?_⟩
  simp only [hh, Finset.prod_mul_distrib]

private def zbit (j : Fin 2) : ℂ := if j = 0 then 1 else 0

private def retained (a : ℝ) (s : Fin 2 → Fin 2) : ℂ := (a : ℂ) * zbit (s 0) * zbit (s 1)

private def truncate {m : ℕ} (q : Fin m) (a b : ℝ) (v : Fin (m * 2) → Fin 2) : ℂ :=
  ∏ i, (if i = q then retained a else localAmplitude a b) (fun j => v (site i j))

private theorem retained_at (a b : ℝ) (s : Fin 2 → Fin 2) :
    retained a s = if s 0 = 0 then localAmplitude a b s else 0 := by
  by_cases h0 : s 0 = 0
  · by_cases h1 : s 1 = 0
    · simp [retained, zbit, localAmplitude, h0, h1]
    · simp [retained, zbit, localAmplitude, h0, h1, Ne.symm h1]
  · simp [retained, zbit, h0]

private theorem truncate_at {m : ℕ} (q : Fin m) (a b : ℝ) (v : Fin (m * 2) → Fin 2) :
    truncate q a b v = if v (site q 0) = 0 then state m a b v else 0 := by
  by_cases h : v (site q 0) = 0
  · simp only [ite_eq_left h, truncate, state]
    apply Finset.prod_congr rfl
    intro i _
    by_cases hi : i = q
    · subst i
      simp [retained_at a b, h]
    · simp [hi]
  · simp only [ite_eq_right h, truncate]
    exact Finset.prod_eq_zero (Finset.mem_univ q) (by simp [retained_at a b, h])

private theorem kept_error {m : ℕ} (q : Fin m) {a b : ℝ} (hn : a ^ 2 + b ^ 2 = 1) :
    (∑ v, ‖state m a b v - truncate q a b v‖ ^ 2) = b ^ 2 := by
  let F (i : Fin m) (s : Fin 2 → Fin 2) : ℝ :=
    if i = q ∧ s 0 = 0 then 0 else ‖localAmplitude a b s‖ ^ 2
  have he (v : Fin (m * 2) → Fin 2) :
      ‖state m a b v - truncate q a b v‖ ^ 2 = ∏ i, F i (fun j => v (site i j)) := by
    rw [truncate_at]
    by_cases hq : v (site q 0) = 0
    · simp only [ite_eq_left hq, sub_self, norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
        zero_pow]
      exact (Finset.prod_eq_zero (Finset.mem_univ q) (by simp [F, hq])).symm
    · simp only [ite_eq_right hq, sub_zero, state, norm_prod, ← Finset.prod_pow]
      apply Finset.prod_congr rfl
      intro i _
      by_cases hi : i = q <;> simp [F, hi, hq]
  have hmass (i : Fin m) : (∑ s, F i s) = if i = q then b ^ 2 else 1 := by
    by_cases hi : i = q
    · subst i
      rw [sum_pair]
      simp [F, Fin.sum_univ_two, localAmplitude, Real.norm_eq_abs, sq_abs]
    · simp [F, hi, local_mass, hn]
  simp_rw [he]
  rw [sum_pair_product F]
  simp [hmass]

private theorem truncate_separable {m k : ℕ} (hk : k < m * 2) (a b : ℝ) :
    let q : Fin m := ⟨k / 2, by omega⟩
    Separable (prefixCut (m * 2) k) (truncate q a b) := by
  let q : Fin m := ⟨k / 2, by omega⟩
  let S := prefixCut (m * 2) k
  change Separable S (truncate q a b)
  apply sep_prod
  intro i
  by_cases hi : i = q
  · subst i
    simp only [ite_true]
    exact (sep_inside (S := S) (fun _ => (a : ℂ)) (fun _ _ _ => rfl)).mul
      (sep_atom S (site q 0) zbit) |>.mul (sep_atom S (site q 1) zbit)
  · simp only [ite_eq_right hi]
    rcases lt_or_gt_of_ne hi with hlt | hgt
    · apply sep_inside
      intro v w h
      apply congrArg (localAmplitude a b)
      funext j
      apply h
      change _ ∈ Finset.univ.filter _
      apply Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
      change j.val + 2 * i.val < k
      change i.val < k / 2 at hlt
      have hj := j.isLt
      omega
    · apply sep_outside
      intro v w h
      apply congrArg (localAmplitude a b)
      funext j
      apply h
      intro hj
      have hbad := (Finset.mem_filter.mp hj).2
      change j.val + 2 * i.val < k at hbad
      change k / 2 < i.val at hgt
      omega

/-- In the adjacent-pair order, every prefix has a rank-one approximation with
squared error at most b². The approximation may depend on the prefix. -/
theorem every_prefix_small_error (m : ℕ) {a b : ℝ} (hn : a ^ 2 + b ^ 2 = 1) (k : ℕ) :
    ∃ φ : (Fin (m * 2) → Fin 2) → ℂ, (bipartitionMatrix (prefixCut (m * 2) k) φ).rank ≤ 1 ∧
      (∑ v, ‖state m a b v - φ v‖ ^ 2) ≤ b ^ 2 := by
  by_cases hk : k < m * 2
  · exact ⟨_, (truncate_separable hk a b).rank_le, (kept_error _ hn).le⟩
  · refine ⟨state m a b, ?_, by simp [sq_nonneg]⟩
    have he : prefixCut (m * 2) k = Finset.univ := by
      ext i
      simp [prefixCut, show i.val < k by have := i.isLt; omega]
    rw [he]
    simpa using (bipartitionMatrix Finset.univ (state m a b)).rank_le_card_width

/-- At fixed δ the per-cut and all-order global errors differ. For small δ the
ratio of the global error to this local bound tends to m. -/
theorem weak_pair_counterexample (m : ℕ) {δ : ℝ} (hδ : 0 ≤ δ) (hδ' : δ ≤ 1 / 2) :
    ∃ ψ : (Fin (m * 2) → Fin 2) → ℂ, (∑ v, ‖ψ v‖ ^ 2 = 1) ∧
      (∀ k, ∃ φ : (Fin (m * 2) → Fin 2) → ℂ, (bipartitionMatrix (prefixCut (m * 2) k) φ).rank ≤ 1 ∧
        (∑ v, ‖ψ v - φ v‖ ^ 2) ≤ δ) ∧
      ∀ π : Equiv.Perm (Fin (m * 2)), IsLeast
        {x : ℝ | ∃ A : OpenMPS (m * 2) 1, x = ∑ v, ‖inSiteOrder π ψ v - A.eval v‖ ^ 2}
        (1 - (1 - δ) ^ m) := by
  let a := Real.sqrt (1 - δ)
  let b := Real.sqrt δ
  have ha : a ^ 2 = 1 - δ := Real.sq_sqrt (by linarith)
  have hb : b ^ 2 = δ := Real.sq_sqrt hδ
  have hn : a ^ 2 + b ^ 2 = 1 := by rw [ha,hb]; ring
  have hba : b ≤ a := Real.sqrt_le_sqrt (by linarith)
  refine ⟨state m a b, state_mass m hn, ?_, ?_⟩
  · intro k
    simpa only [hb] using every_prefix_small_error m hn k
  · intro π
    simpa only [ha] using exists_width_one_minimizer (Real.sqrt_nonneg _) hba hn π

/-- The exact accumulated error divided by the individual squared-error budget
tends to the number of pairs as the budget decreases to zero. -/
theorem weak_pair_error_ratio (m : ℕ) :
    Filter.Tendsto (fun δ : ℝ => (1 - (1 - δ) ^ m) / δ)
      (nhdsWithin 0 (Set.Ioi 0)) (nhds (m : ℝ)) := by
  let f (δ : ℝ) := ∑ i ∈ Finset.range m, (1 - δ) ^ i
  have hf : Continuous f := by unfold f; fun_prop
  have h0 : f 0 = m := by simp [f]
  rw [← h0]
  apply hf.continuousWithinAt.tendsto.congr'
  filter_upwards [self_mem_nhdsWithin] with δ hδ
  have hpos : (0 : ℝ) < δ := hδ
  apply (eq_div_iff hpos.ne').mpr
  have h := geom_sum_mul (1 - δ) m
  dsimp only [f]
  linarith [(show (1 - δ) - 1 = -δ by ring) ▸ h]

end RigorousNN.Autoregressive.WeakPairs
