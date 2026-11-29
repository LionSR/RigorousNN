/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.LLPS
import RigorousNN.FNN.PolynomialFiniteDifference

/-!
# Sharp alternation obstruction on a finite sample

On any `N + 1` ordered real sites, labels alternating between one and minus
one have best uniform approximation error exactly one among one-hidden-layer
networks with polynomial activation of degree less than `N`. The bound holds
for arbitrary widths and parameters; the zero-width network attains it.
-/

namespace RigorousNN.FNN

open scoped Polynomial

/-- A polynomial of degree below the number of sign changes cannot approximate
alternating signs on ordered distinct points with uniform error below one. -/
theorem polynomial_eval_alternating_error {N : ℕ} (q : ℝ[X]) (hq : q.natDegree < N)
    (x : Fin (N + 1) → ℝ) (hx : StrictMono x) :
    ∃ i, 1 ≤ |(-1 : ℝ) ^ i.val - q.eval (x i)| := by
  classical
  by_contra! h
  have hnz : q ≠ 0 := by
    rintro rfl
    simpa using h 0
  have gap (i : Fin N) : ∃ r ∈ Set.Ioo (x i.castSucc) (x i.succ), q.eval r = 0 := by
    have hl := abs_lt.mp (h i.castSucc)
    have hr := abs_lt.mp (h i.succ)
    simp only [Fin.val_castSucc] at hl
    simp only [Fin.val_succ, pow_succ, mul_neg, mul_one] at hr
    have hh := (hx (show i.castSucc < i.succ from Fin.castSucc_lt_succ)).le
    rcases neg_one_pow_eq_or ℝ i.val with hsign | hsign
    · rw [hsign] at hl hr
      exact intermediate_value_Ioo' hh q.continuous.continuousOn (show
        0 ∈ Set.Ioo (q.eval (x i.succ)) (q.eval (x i.castSucc)) from ⟨by linarith, by linarith⟩)
    · rw [hsign] at hl hr
      exact intermediate_value_Ioo hh q.continuous.continuousOn (show
        0 ∈ Set.Ioo (q.eval (x i.castSucc)) (q.eval (x i.succ)) from ⟨by linarith, by linarith⟩)
  choose root hroot heval using gap
  have strict : StrictMono root := by
    intro i j hij
    have hle : i.succ ≤ j.castSucc := by exact hij
    exact (hroot i).2.trans_le (hx.monotone hle) |>.trans (hroot j).1
  let roots := Finset.univ.image root
  have hcount : roots.card = N := by simp [roots, Finset.card_image_of_injective _ strict.injective]
  have hbound : roots.card ≤ q.natDegree := by
    apply Polynomial.card_le_degree_of_subset_roots
    intro r hr
    obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp (show r ∈ roots from hr)
    exact (Polynomial.mem_roots hnz).mpr (heval i)
  omega

/-- The sharp alternation lower bound is independent of the width and weights
of the one-hidden-layer ridge network. -/
theorem polynomial_alternating_error {σ : ℝ → ℝ} {p : ℝ[X]} (hσp : ∀ t, σ t = p.eval t)
    {N : ℕ} (hdeg : p.natDegree < N) (x : Fin (N + 1) → ℝ) (hx : StrictMono x)
    {u : (Fin 1 → ℝ) → ℝ} (hu : u ∈ fnnSpace 1 σ) :
    ∃ i, 1 ≤ |(-1 : ℝ) ^ i.val - u (fun _ => x i)| := by
  obtain ⟨q, hq, heval⟩ := exists_poly_of_mem_fnnSpace_poly hσp hu
  obtain ⟨i, hi⟩ := polynomial_eval_alternating_error q (hq.trans_lt hdeg) x hx
  exact ⟨i, by rwa [heval]⟩

/-- The identically zero activation produces only the zero function, including
on a sample of one point. There is no output bias in `SingleHiddenLayer`. -/
theorem eq_zero_of_zero_activation {d : ℕ} {σ : ℝ → ℝ} (hσ : ∀ t, σ t = 0)
    {u : (Fin d → ℝ) → ℝ} (hu : u ∈ fnnSpace d σ) : u = 0 := by
  obtain ⟨m, net, h⟩ := hu
  funext x
  simp [← h x, SingleHiddenLayer.eval, hσ]

/-- On arbitrary increasing sites, the best attainable error is exactly one.
The zero-activation disjunct includes the singleton sample `N = 0`. -/
theorem polynomial_alternating_minimax {σ : ℝ → ℝ} {p : ℝ[X]} (hσp : ∀ t, σ t = p.eval t)
    {N : ℕ} (hp : p = 0 ∨ p.natDegree < N) (x : Fin (N + 1) → ℝ) (hx : StrictMono x) :
    IsLeast {e : ℝ | ∃ u ∈ fnnSpace 1 σ, ∀ i, |(-1 : ℝ) ^ i.val - u (fun _ => x i)| ≤ e} 1 := by
  constructor
  · refine ⟨0, mem_fnnSpace_zero _ _, fun i => ?_⟩
    simp [abs_pow]
  · rintro e ⟨u, hu, herror⟩
    rcases hp with rfl | hdeg
    · have he := eq_zero_of_zero_activation (by simpa using hσp) hu
      simpa [he] using herror 0
    · obtain ⟨i, hi⟩ := polynomial_alternating_error hσp hdeg x hx hu
      exact hi.trans (herror i)

/-- The consecutive sites `0,…,N` already obstruct arbitrary labels.
This criterion covers all degrees below `N` and the zero activation. -/
theorem polynomial_fails_on_consecutive {σ : ℝ → ℝ} {p : ℝ[X]} (hσp : ∀ t, σ t = p.eval t)
    {N : ℕ} (hp : p = 0 ∨ p.natDegree < N) :
    ¬∀ labels : Fin (N + 1) → ℝ, ∃ u ∈ fnnSpace 1 σ, ∀ i, u (fun _ => (i.val : ℝ)) = labels i := by
  intro h
  obtain ⟨u, hu, hfit⟩ := h (fun i => (-1 : ℝ) ^ i.val)
  have hleast := polynomial_alternating_minimax hσp hp (fun i => (i.val : ℝ))
    (fun i j hij => show (i.val : ℝ) < j.val from Nat.cast_lt.mpr hij)
  have he : (1 : ℝ) ≤ 0 := hleast.2 ⟨u, hu, fun i => by simp [hfit i]⟩
  norm_num at he

/-- Mean squared error on `0,…,N` against alternating signs, when the
sample index has the binomial distribution with parameter one half. -/
noncomputable def binomialAlternatingMSE (N : ℕ) (u : (Fin 1 → ℝ) → ℝ) : ℝ :=
  (∑ k ∈ Finset.range (N + 1),
    (N.choose k : ℝ) * ((-1 : ℝ) ^ k - u (fun _ => (k : ℝ))) ^ 2) / (2 : ℝ) ^ N

/-- The excess error over one is exactly the network's mean square under the
same distribution. This also handles the zero polynomial on a singleton sample. -/
theorem polynomial_binomial_error_identity {σ : ℝ → ℝ} {p : ℝ[X]}
    (hσp : ∀ t, σ t = p.eval t) {N : ℕ} (hp : p = 0 ∨ p.natDegree < N)
    {u : (Fin 1 → ℝ) → ℝ} (hu : u ∈ fnnSpace 1 σ) :
    binomialAlternatingMSE N u =
      1 + (∑ k ∈ Finset.range (N + 1), (N.choose k : ℝ) * u (fun _ => (k : ℝ)) ^ 2) /
        (2 : ℝ) ^ N := by
  let val (k : ℕ) := u (fun _ => (k : ℝ))
  have horth : ∑ k ∈ Finset.range (N + 1), (N.choose k : ℝ) * (-1 : ℝ) ^ k * val k = 0 := by
    rcases hp with rfl | hdeg
    · simp [val, eq_zero_of_zero_activation (by simpa using hσp) hu]
    · obtain ⟨q, hq, hev⟩ := exists_poly_of_mem_fnnSpace_poly hσp hu
      simpa only [val, hev] using polynomial_binomial_orthogonal (hq.trans_lt hdeg)
  have hterm (k : ℕ) :
      (N.choose k : ℝ) * ((-1 : ℝ) ^ k - val k) ^ 2 =
      (N.choose k : ℝ) - 2 * ((N.choose k : ℝ) * (-1 : ℝ) ^ k * val k) +
        (N.choose k : ℝ) * val k ^ 2 := by
    rcases neg_one_pow_eq_or ℝ k with h | h <;> rw [h] <;> ring
  have hmass : ∑ k ∈ Finset.range (N + 1), (N.choose k : ℝ) = (2 : ℝ) ^ N := by
    exact_mod_cast Nat.sum_range_choose N
  change (∑ k ∈ _, (N.choose k : ℝ) * ((-1 : ℝ) ^ k - val k) ^ 2) / _ = _
  simp only [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
    horth, mul_zero, sub_zero, hmass]
  rw [add_div, div_self (by positivity)]

/-- Population mean squared error one is sharp under binomial sampling for
the same alternating example, regardless of the network's hidden width. -/
theorem polynomial_binomial_minimax {σ : ℝ → ℝ} {p : ℝ[X]} (hσp : ∀ t, σ t = p.eval t)
    {N : ℕ} (hp : p = 0 ∨ p.natDegree < N) :
    IsLeast (binomialAlternatingMSE N '' fnnSpace 1 σ) 1 := by
  constructor
  · refine ⟨0, mem_fnnSpace_zero _ _, ?_⟩
    simp [polynomial_binomial_error_identity hσp hp (mem_fnnSpace_zero 1 σ)]
  · rintro _ ⟨u, hu, rfl⟩
    rw [polynomial_binomial_error_identity hσp hp hu]
    apply le_add_of_nonneg_right
    positivity

end RigorousNN.FNN
