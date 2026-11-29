/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import QICLean.Channel.Schmidt.MaximalOverlap
import RigorousNN.Autoregressive.TensorialRNN
import RigorousNN.Autoregressive.UniformRetrieval
import RigorousNN.Autoregressive.RampRank

/-!
# Conditional copy likelihood witnesses the bond dimension of a Born tensor train

At a cut, put the complex amplitude of each continuation in a row and each
prefix in a column. Normalize the squared amplitudes within the column.
Selecting independently for every continuation the prefix that assigns it
the largest probability gives total mass at most the matrix rank. This
directly bounds sampled-copy probability and the probability assigned to
distinct correct answers, using only conditional probabilities.
-/

namespace RigorousNN.Autoregressive.BornCopy

open Matrix
open scoped BigOperators Matrix ComplexOrder

variable {X Y : Type*} [Fintype Y]

/-- Born conditional given a positive-mass prefix. A zero-mass column
contributes zero to the certificate. -/
noncomputable def conditionalProb (A : Matrix Y X ℂ) (y : Y) (x : X) : ℝ :=
  ‖A y x‖ ^ 2 / ∑ z, ‖A z x‖ ^ 2

/-- Each continuation can choose its most favorable prefix. The total
conditional mass of those choices never exceeds the amplitude cut rank. -/
theorem conditional_mass_le_rank [Fintype X] (A : Matrix Y X ℂ) (owner : Y → X) :
    (∑ y, conditionalProb A y (owner y)) ≤ A.rank := by
  classical
  let H := (isHermitian_mul_conjTranspose_self A)
  let P := H.supportProj
  have hP : P * A = A := supportProj_mul_conjTranspose_mul_self A
  have hp : P.IsHermitian := H.supportProj_isHermitian
  have hidem : P * P = P := H.supportProj_idem
  have each (y : Y) : conditionalProb A y (owner y) ≤ ∑ z, ‖P y z‖ ^ 2 := by
    let x := owner y
    let mass := ∑ z, ‖A z x‖ ^ 2
    have hm : 0 ≤ mass := Finset.sum_nonneg fun _ _ => sq_nonneg _
    change ‖A y x‖ ^ 2 / mass ≤ _
    rcases eq_or_lt_of_le hm with hzero | hpos
    · rw [← hzero, div_zero]
      exact Finset.sum_nonneg fun _ _ => sq_nonneg _
    apply (div_le_iff₀ hpos).mpr
    have hnorm : ‖A y x‖ ≤ ∑ z, ‖P y z‖ * ‖A z x‖ := by
      calc
        _ = ‖∑ z, P y z * A z x‖ := by
          exact congrArg (fun B : Matrix Y X ℂ => ‖B y x‖) hP.symm
        _ ≤ ∑ z, ‖P y z * A z x‖ := norm_sum_le _ _
        _ = _ := by simp
    exact (pow_le_pow_left₀ (norm_nonneg _) hnorm 2).trans
      (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun z => ‖P y z‖) (fun z => ‖A z x‖))
  calc
    _ ≤ ∑ y, ∑ z, ‖P y z‖ ^ 2 := Finset.sum_le_sum fun y _ => each y
    _ = (Pᴴ * P).trace.re := by
      rw [Matrix.trace_conjTranspose_mul_self_re_eq_sum_norm_sq]
      exact Finset.sum_comm
    _ = A.rank := by
      rw [hp.eq, hidem]
      have htrace : P.trace.re = (↑(A * Aᴴ).rank : ℂ).re :=
        congrArg Complex.re H.supportProj_trace
      rw [htrace, Matrix.rank_self_mul_conjTranspose, Complex.natCast_re]

/-- Any left/right tensor contraction through a bond `B` has this
likelihood bound, independently of the physical alphabet sizes. -/
theorem factored_conditional_mass_le {B : Type*} [Fintype B]
    (left : Matrix Y B ℂ) (right : Matrix B X ℂ) (owner : Y → X) :
    (∑ y, conditionalProb (left * right) y (owner y)) ≤ Fintype.card B := by
  let selected : Matrix B Y ℂ := fun b y => right b (owner y)
  have h := conditional_mass_le_rank (left * selected) id
  apply h.trans
  exact_mod_cast (Matrix.rank_mul_le_left left selected).trans left.rank_le_card_width

/-- Grouping all continuations into disjoint events, including variable-length
prefix cylinders, still permits a different most-favorable prefix per event. -/
theorem coarse_mass_le_rank [Fintype X] {Z : Type*} [Fintype Z] [DecidableEq Z]
    (A : Matrix Y X ℂ) (group : Y → Z) (owner : Z → X) :
    (∑ z, ∑ y, if group y = z then conditionalProb A y (owner z) else 0) ≤ A.rank := by
  classical
  rw [Finset.sum_comm]
  simpa using conditional_mass_le_rank A (fun y => owner (group y))

/-- A surrogate table can contain lower bounds obtained by partial suffix
enumeration. If each selected prefix loses at most `δ x` in total positive
probability differences, summing those one-sided errors preserves a rank
lower bound. For normalized probability columns, the full positive difference
is total variation. Only prefixes selected as winners enter the error sum. -/
theorem conditional_mass_stable [Fintype X] [DecidableEq X] (A : Matrix Y X ℂ) (T : Y → X → ℝ)
    (owner : Y → X) (δ : X → ℝ)
    (h : ∀ x, (∑ y, max (T y x - conditionalProb A y x) 0) ≤ δ x) :
    (∑ y, T y (owner y)) ≤ A.rank + ∑ x ∈ Finset.univ.image owner, δ x := by
  classical
  let diff (y : Y) (x : X) := max (T y x - conditionalProb A y x) 0
  have point (y : Y) : T y (owner y) ≤ conditionalProb A y (owner y) + diff y (owner y) := by
    dsimp [diff]
    linarith [le_max_left (T y (owner y) - conditionalProb A y (owner y)) 0]
  have excess : (∑ y, diff y (owner y)) ≤ ∑ x ∈ Finset.univ.image owner, δ x := by
    calc
      _ ≤ ∑ y, ∑ x ∈ Finset.univ.image owner, diff y x := by
        apply Finset.sum_le_sum
        intro y _
        exact Finset.single_le_sum (f := fun x => diff y x)
          (fun x _ => le_max_right (T y x - conditionalProb A y x) 0)
          (Finset.mem_image_of_mem owner (Finset.mem_univ y))
      _ = ∑ x ∈ Finset.univ.image owner, ∑ y, diff y x := Finset.sum_comm
      _ ≤ _ := Finset.sum_le_sum fun x _ => h x
  calc
    _ ≤ ∑ y, (conditionalProb A y (owner y) + diff y (owner y)) :=
      Finset.sum_le_sum fun y _ => point y
    _ = _ + _ := Finset.sum_add_distrib
    _ ≤ _ := add_le_add (conditional_mass_le_rank A owner) excess

/-- A panel of prefixes and disjoint observable events lower-bounds the bond required
for uniform conditional total-variation approximation. For normalized columns total
positive discrepancy equals total variation. An experiment can choose the panel
after observing the target distributions. -/
theorem coarse_uniform_stability [Fintype X] {Z : Type*} [Fintype Z]
    [DecidableEq Z] (A : Matrix Y X ℂ) (target : Y → X → ℝ) (group : Y → Z)
    (owner : Z → X) (δ : ℝ) (hδ : 0 ≤ δ)
    (h : ∀ x, (∑ y, max (target y x - conditionalProb A y x) 0) ≤ δ) :
    (∑ z, ∑ y, if group y = z then target y (owner z) else 0) ≤
      A.rank + (Fintype.card X : ℝ) * δ := by
  classical
  let winner (y : Y) := owner (group y)
  calc
    _ = ∑ y, target y (winner y) := by
      rw [Finset.sum_comm]
      simp [winner]
    _ ≤ A.rank + ∑ x ∈ Finset.univ.image winner, δ :=
      conditional_mass_stable A target winner (fun _ => δ) h
    _ ≤ _ := by
      rw [Finset.sum_const, nsmul_eq_mul]
      exact add_le_add le_rfl (mul_le_mul_of_nonneg_right
        (by exact_mod_cast Finset.card_le_univ (Finset.univ.image winner)) hδ)

/-- Under uniformly weighted labels, the total negative log likelihood of
the correct, distinct continuations is bounded below by `n*log(n/D)` for any
bond budget `D`. Positivity excludes the infinite-loss case. -/
theorem diagonal_nll_lower {n D : ℕ} (A : Matrix (Fin n) (Fin n) ℂ)
    (hr : A.rank ≤ D) (hn : 0 < n) (hD : 0 < D) (hp : ∀ i, 0 < conditionalProb A i i) :
    (n : ℝ) * Real.log ((n : ℝ) / D) ≤ -(∑ i, Real.log (conditionalProb A i i)) := by
  let a : ℝ := D / n
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have hD' : 0 < (D : ℝ) := by exact_mod_cast hD
  have ha : 0 < a := div_pos hD' hn'
  have hmass : (∑ i, conditionalProb A i i) ≤ D := by
    exact (conditional_mass_le_rank A id).trans (by exact_mod_cast hr)
  have hratio : (∑ i, conditionalProb A i i / a) ≤ n := by
    rw [← Finset.sum_div, div_le_iff₀ ha]
    simpa [a, hn'.ne', ← mul_div_assoc] using hmass
  have hpoint (i : Fin n) : Real.log (conditionalProb A i i) - Real.log a ≤
      conditionalProb A i i / a - 1 := by
    rw [← Real.log_div (hp i).ne' ha.ne']
    exact Real.log_le_sub_one_of_pos (div_pos (hp i) ha)
  have hs := Finset.sum_le_sum (s := Finset.univ) fun i _ => hpoint i
  simp only [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one] at hs
  have hinv : Real.log ((n : ℝ) / D) = -Real.log a := by
    dsimp [a]
    rw [Real.log_div hn'.ne' hD'.ne', Real.log_div hD'.ne' hn'.ne']
    ring
  rw [hinv]
  linarith

/-- A Born conditional probability of a single continuation belongs to the
unit interval, including the zero convention for a zero-mass column. -/
theorem conditionalProb_mem_unit (A : Matrix Y X ℂ) (y : Y) (x : X) :
    conditionalProb A y x ∈ Set.Icc (0 : ℝ) 1 := by
  let m := ∑ z, ‖A z x‖ ^ 2
  have hm : 0 ≤ m := Finset.sum_nonneg fun _ _ => sq_nonneg _
  change 0 ≤ ‖A y x‖ ^ 2 / m ∧ ‖A y x‖ ^ 2 / m ≤ 1
  refine ⟨div_nonneg (sq_nonneg _) hm, ?_⟩
  rcases eq_or_lt_of_le hm with hz | hp
  · simp [← hz]
  · rw [div_le_iff₀ hp, one_mul]
    exact Finset.single_le_sum (fun i _ => sq_nonneg ‖A i x‖) (Finset.mem_univ y)

/-- A threshold form of the weighted identification bound. Choosing the
threshold at the `D`th largest prior yields the sum of the `D` largest priors
for a rank-`D` cut; this form also applies to unnormalized weights. -/
theorem weighted_diagonal_le_threshold {I : Type*} [Fintype I]
    (A : Matrix I I ℂ) (prior : I → ℝ) (τ : ℝ) (hτ : 0 ≤ τ) :
    (∑ i, prior i * conditionalProb A i i) ≤ τ * A.rank + ∑ i, max (prior i - τ) 0 := by
  have point (i : I) : prior i * conditionalProb A i i ≤
      τ * conditionalProb A i i + max (prior i - τ) 0 := by
    have hp := conditionalProb_mem_unit A i i
    have le := mul_le_mul_of_nonneg_left hp.2 (le_max_right (prior i - τ) 0)
    have lo := mul_le_mul_of_nonneg_right (le_max_left (prior i - τ) 0) hp.1
    nlinarith
  calc
    _ ≤ ∑ i, (τ * conditionalProb A i i + max (prior i - τ) 0) :=
      Finset.sum_le_sum fun i _ => point i
    _ = _ + _ := Finset.sum_add_distrib
    _ ≤ _ := by
      rw [← Finset.mul_sum]
      exact add_le_add (mul_le_mul_of_nonneg_left (conditional_mass_le_rank A id) hτ) le_rfl

/-- A probabilistic hidden-state model with `D` possible states obeys the
same conditional copy test. The only needed properties are a mixing weight
of at most one and a continuation subdistribution at each hidden state. -/
theorem stochastic_factor_mass_le {B : Type*} [Fintype B] (store : X → B → ℝ)
    (emit : B → Y → ℝ) (hw : ∀ x b, store x b ≤ 1) (hp : ∀ b y, 0 ≤ emit b y)
    (hs : ∀ b, ∑ y, emit b y ≤ 1) (owner : Y → X) :
    (∑ y, ∑ b, store (owner y) b * emit b y) ≤ Fintype.card B := by
  rw [Finset.sum_comm]
  calc
    _ ≤ ∑ b, ∑ y, emit b y := by
      apply Finset.sum_le_sum
      intro b _
      apply Finset.sum_le_sum
      intro y _
      simpa using mul_le_mul_of_nonneg_right (hw (owner y) b) (hp b y)
    _ ≤ ∑ _b : B, (1 : ℝ) := Finset.sum_le_sum fun b _ => hs b
    _ = _ := by simp

/-- On all prefixes and continuations of an open matrix-product state, the
conditional likelihood bound depends on the single
bond crossing the prefix cut. -/
theorem openMPS_conditional_mass_le {n D : ℕ} (mps : OpenMPS n D) (k : ℕ)
    (owner : (↥((prefixCut n k)ᶜ) → Fin 2) → (↥(prefixCut n k) → Fin 2)) :
    (∑ y, conditionalProb (RBM.bipartitionMatrix (prefixCut n k) mps.eval)ᵀ y (owner y)) ≤ D := by
  apply (conditional_mass_le_rank _ _).trans
  exact_mod_cast (Matrix.rank_transpose _).le.trans (openMPS_schmidtRank_le mps k)

/-- A width-two positional softmax kernel places at least three quarters of
the likelihood on the correct label at every length. Matching those
probabilities up to average deficit `ε` requires amplitude rank
`n*(3/4-ε)`, even when the remaining labels' probabilities are free. -/
theorem positional_attention_rank_lower {n : ℕ} (A : Matrix (Fin n) (Fin n) ℂ)
    (ε : ℝ) (h : (∑ i, (Attention.softmax (Attention.positionalScores n (Real.log 7)) i i -
      conditionalProb A i i)) ≤ n * ε) : (n : ℝ) * (3 / 4 - ε) ≤ A.rank := by
  have teacher := Finset.sum_le_sum (s := Finset.univ)
    (fun (i : Fin n) _ => Attention.positional_diagonal_three_quarters i)
  have student := conditional_mass_le_rank A id
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at teacher
  rw [Finset.sum_sub_distrib] at h
  change (∑ i, conditionalProb A i i) ≤ A.rank at student
  linarith

/-- Uniformly confuse the labels within each of `b` disjoint groups of
equal size. Only the group label crosses the tensor cut. -/
def bucketAmplitude (b m : ℕ) : Matrix (Fin b × Fin m) (Fin b × Fin m) ℂ :=
  Matrix.of fun y x => if y.1 = x.1 then 1 else 0

/-- The bucket amplitude table has a factorization over `b` labels. -/
theorem bucket_rank_le (b m : ℕ) : (bucketAmplitude b m).rank ≤ b := by
  let L : Matrix (Fin b × Fin m) (Fin b) ℂ := Matrix.of fun y c => if y.1 = c then 1 else 0
  let R : Matrix (Fin b) (Fin b × Fin m) ℂ := Matrix.of fun c x => if c = x.1 then 1 else 0
  have h : bucketAmplitude b m = L * R := by
    ext y x
    simp [L, R, bucketAmplitude, Matrix.mul_apply]
  rw [h]
  simpa using (Matrix.rank_mul_le_left L R).trans L.rank_le_card_width

/-- The grouping protocol attains the uniform bound `b/(b*m)=1/m` on every
correct label, hence also the negative-log-likelihood bound. -/
theorem bucket_diagonal (b m : ℕ) (x : Fin b × Fin m) :
    conditionalProb (bucketAmplitude b m) x x = 1 / m := by
  rw [conditionalProb, Fintype.sum_prod_type]
  simp [bucketAmplitude, apply_ite, ite_pow]

/-- A nonnegative rank-two amplitude matrix that has the diagonal as the
unique maximum of every conditional distribution. Thus even perfect greedy
decoding need not certify a growing amplitude rank. -/
noncomputable def greedyScores (n : ℕ) : Matrix (Fin n) (Fin n) ℂ :=
  (Matrix.of fun y : Fin n => ![((n : ℂ) + 1)^2 - (y.val : ℂ)^2, (2 : ℂ) * y.val]) *
    (Matrix.of fun b : Fin 2 => fun x : Fin n => ![(1 : ℂ), (x.val : ℂ)] b)

/-- The greedy example uses two intermediate coordinates. -/
theorem greedyScores_rank (n : ℕ) : (greedyScores n).rank ≤ 2 := by
  apply (Matrix.rank_mul_le_left _ _).trans
  simpa using Matrix.rank_le_card_width
    (Matrix.of fun y : Fin n => ![((n : ℂ) + 1)^2 - (y.val : ℂ)^2, (2 : ℂ) * y.val])

private def score {n : ℕ} (y x : Fin n) : ℝ :=
  ((n : ℝ) + 1)^2 + 2 * y.val * x.val - (y.val : ℝ)^2

private theorem score_formula {n : ℕ} (y x : Fin n) :
    greedyScores n y x = (score y x : ℂ) := by
  simp [score, greedyScores, Matrix.mul_apply, Fin.sum_univ_two]
  ring

private theorem score_pos {n : ℕ} (y x : Fin n) : 0 < score y x := by
  have hy : (y.val : ℝ) < n + 1 := by exact_mod_cast Nat.lt_succ_of_lt y.isLt
  have hy0 : 0 ≤ (y.val : ℝ) := Nat.cast_nonneg _
  have hn : 0 ≤ (n : ℝ) := Nat.cast_nonneg _
  have hs := sq_lt_sq' (by linarith : -((n : ℝ) + 1) < (y.val : ℝ)) hy
  dsimp [score]
  nlinarith [mul_nonneg (Nat.cast_nonneg (α := ℝ) y.val) (Nat.cast_nonneg (α := ℝ) x.val)]

/-- For arbitrary label counts the correct label is the unique greedy answer,
although the total probability assigned to the correct labels is at most two. -/
theorem greedyScores_unique {n : ℕ} (x y : Fin n) (hne : y ≠ x) :
    conditionalProb (greedyScores n) y x < conditionalProb (greedyScores n) x x := by
  have hne' : (y.val : ℝ) ≠ x.val := by exact_mod_cast (mt Fin.ext hne)
  have hscore : score y x < score x x := by
    dsimp [score]
    nlinarith [sq_pos_of_ne_zero (sub_ne_zero.mpr hne')]
  have mass : 0 < ∑ z, ‖greedyScores n z x‖ ^ 2 := by
    apply Finset.sum_pos' (fun _ _ => sq_nonneg _)
    refine ⟨x, Finset.mem_univ _, ?_⟩
    rw [score_formula, Complex.norm_real, Real.norm_eq_abs, abs_of_pos (score_pos x x)]
    exact sq_pos_of_pos (score_pos x x)
  apply div_lt_div_of_pos_right _ mass
  rw [score_formula, score_formula, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs,
    Real.norm_eq_abs, abs_of_pos (score_pos x x), abs_of_pos (score_pos y x)]
  exact pow_lt_pow_left₀ hscore (score_pos y x).le (by decide)

/-- A phase-independent full-rank criterion observable in conditional
probabilities. It applies to each arbitrary complex choice of amplitudes. -/
theorem rank_of_sqrt_dominance {I : Type*} [Fintype I] [DecidableEq I] (A : Matrix I I ℂ)
    (h : ∀ i, ∑ j ∈ Finset.univ.erase i, Real.sqrt (conditionalProb A j i) <
      Real.sqrt (conditionalProb A i i)) :
    A.rank = Fintype.card I := by
  apply Matrix.rank_of_det_ne_zero
  apply det_ne_zero_of_sum_col_lt_diag
  intro i
  let a := Real.sqrt (∑ j, ‖A j i‖ ^ 2)
  have scaled (j : I) : Real.sqrt (conditionalProb A j i) = ‖A j i‖ / a := by
    unfold conditionalProb a
    rw [Real.sqrt_div (sq_nonneg _), Real.sqrt_sq (norm_nonneg _)]
  have hi := h i
  simp_rw [scaled, ← Finset.sum_div] at hi
  rcases eq_or_lt_of_le (Real.sqrt_nonneg (∑ j, ‖A j i‖ ^ 2)) with hz | hp
  · change 0 = a at hz
    simp [← hz] at hi
  · exact (div_lt_div_iff_of_pos_right hp).mp hi

/-- Doubling a softmax whose diagonal already exceeds a half yields a
distribution for which every exact complex Born factorization has full rank. -/
theorem doubled_softmax_full_rank {n : ℕ} (s : Matrix (Fin n) (Fin n) ℝ)
    (A : Matrix (Fin n) (Fin n) ℂ)
    (dominates : ∀ i, 1 / 2 < Attention.softmax s i i)
    (hprob : ∀ i y, conditionalProb A y i = Attention.softmax ((2 : ℝ) • s) i y) :
    A.rank = n := by
  refine (rank_of_sqrt_dominance A ?_).trans (Fintype.card_fin n)
  intro i
  let den := Real.sqrt (∑ y, Real.exp (2 * s i y))
  have hd : 0 < den := Real.sqrt_pos.mpr (Finset.sum_pos (fun _ _ => Real.exp_pos _)
    ⟨i, Finset.mem_univ _⟩)
  have scaled (j : Fin n) :
      Real.sqrt (conditionalProb A j i) = Real.exp (s i j) / den := by
    rw [hprob]
    change Real.sqrt (Real.exp (2 * s i j) / ∑ y, Real.exp (2 * s i y)) = _
    rw [Real.sqrt_div (Real.exp_nonneg _), ← Real.exp_half]
    congr 2
    ring
  simp_rw [scaled, ← Finset.sum_div]
  apply (div_lt_div_iff_of_pos_right hd).mpr
  rw [Finset.sum_erase_eq_sub (Finset.mem_univ i)]
  have hh := dominates i
  change 1 / 2 < Real.exp (s i i) / ∑ j, Real.exp (s i j) at hh
  have pos : 0 < ∑ j, Real.exp (s i j) := Finset.sum_pos (fun _ _ => Real.exp_pos _)
    ⟨i, Finset.mem_univ _⟩
  rw [lt_div_iff₀ pos] at hh
  linarith

/-- A native width-two positional attention kernel at twice the fixed
`log 7` gain requires maximal amplitude rank for exact matching. -/
theorem positional_attention_full_rank {n : ℕ} (A : Matrix (Fin n) (Fin n) ℂ)
    (h : ∀ i y, conditionalProb A y i =
      Attention.softmax ((2 : ℝ) • Attention.positionalScores n (Real.log 7)) i y) :
    A.rank = n := by
  apply doubled_softmax_full_rank _ A _ h
  intro i
  linarith [Attention.positional_diagonal_three_quarters i]

end RigorousNN.Autoregressive.BornCopy
