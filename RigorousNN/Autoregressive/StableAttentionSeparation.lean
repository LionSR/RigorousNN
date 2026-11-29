/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.UniformRetrieval

/-!
# Stable separation of positional softmax and linear value caches

A single two-coordinate positional softmax head keeps a fixed fraction of
each requested value at every context length. Any linear cache of fewer real
coordinates than input positions identifies two opposite points of the value
cube. The target separates their outputs even if the cache readout is an
arbitrary nonlinear function. Queries and keys of the competing linear
feature heads are fixed as the scalar values range over the cube.
-/

@[expose] public section

open scoped BigOperators Matrix NNReal

namespace RigorousNN.Autoregressive.Attention

/-- Nonnegative rows summing to one. -/
def RowStochastic {n : ℕ} (P : Matrix (Fin n) (Fin n) ℝ) : Prop :=
  (∀ i j, 0 ≤ P i j) ∧ ∀ i, ∑ j, P i j = 1

theorem softmax_rowStochastic {n : ℕ} (S : Matrix (Fin n) (Fin n) ℝ) :
    RowStochastic (softmax S) := by
  constructor
  · intro i j
    exact div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun k _ => (Real.exp_pos _).le)
  · intro i
    have hden : 0 < ∑ k, Real.exp (S i k) :=
      (Real.exp_pos _).trans_le (Finset.single_le_sum (fun k _ => (Real.exp_pos (S i k)).le)
        (Finset.mem_univ i))
    simp [softmax, div_eq_mul_inv, ← Finset.sum_mul, hden.ne']

/-- The worst retrieval error in a stochastic row is exactly twice the mass
outside its diagonal entry. The upper bound holds on the entire signed cube. -/
theorem stochastic_row_error {n : ℕ} (P : Matrix (Fin n) (Fin n) ℝ) (hP : RowStochastic P)
    (x : Fin n → ℝ) (hx : ∀ j, |x j| ≤ 1) (i : Fin n) :
    |(P *ᵥ x) i - x i| ≤ 2 * (1 - P i i) := by
  have hdiff : (P *ᵥ x) i - x i = ∑ j ∈ Finset.univ.erase i, P i j * (x j - x i) := by
    have hfull : (P *ᵥ x) i - x i = ∑ j, P i j * (x j - x i) := by
      simp only [Matrix.mulVec, dotProduct, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul,
        hP.2 i, one_mul]
    rw [hfull, ← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
    simp
  have hrest : P i i + ∑ j ∈ Finset.univ.erase i, P i j = 1 :=
    (Finset.add_sum_erase _ _ (Finset.mem_univ i)).trans (hP.2 i)
  rw [hdiff]
  calc |∑ j ∈ Finset.univ.erase i, P i j * (x j - x i)|
      ≤ ∑ j ∈ Finset.univ.erase i, |P i j * (x j - x i)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ Finset.univ.erase i, P i j * 2 := Finset.sum_le_sum fun j _ => by
      rw [abs_mul, abs_of_nonneg (hP.1 i j)]
      exact mul_le_mul_of_nonneg_left ((abs_sub ..).trans (by linarith [hx i, hx j])) (hP.1 i j)
    _ = _ := by rw [← Finset.sum_mul]; linarith

/-- A signed value vector attains the rowwise upper bound. -/
theorem stochastic_row_error_attained {n : ℕ} (P : Matrix (Fin n) (Fin n) ℝ)
    (hP : RowStochastic P) (i : Fin n) :
    ∃ x : Fin n → ℝ, (∀ j, |x j| ≤ 1) ∧ |(P *ᵥ x) i - x i| = 2 * (1 - P i i) := by
  let x : Fin n → ℝ := fun j => if j = i then -1 else 1
  refine ⟨x, fun j => by dsimp [x]; split <;> norm_num, ?_⟩
  have he : (P *ᵥ x) i = 1 - 2 * P i i := by
    change ∑ j, P i j * (if j = i then -1 else 1) = _
    have h (j : Fin n) : P i j * (if j = i then -1 else 1) =
        P i j - (if j = i then 2 * P i j else 0) := by split <;> ring
    simp only [h, Finset.sum_sub_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true, hP.2 i]
  have hdiag : P i i ≤ 1 := (Finset.single_le_sum (fun j _ => hP.1 i j)
    (Finset.mem_univ i)).trans_eq (hP.2 i)
  rw [he, show x i = -1 by simp [x], abs_of_nonneg (by linarith)]
  ring

private theorem antipodal_kernel {n : ℕ} {V : Type*} [AddCommGroup V] [Module ℝ V]
    [FiniteDimensional ℝ V] (E : (Fin n → ℝ) →ₗ[ℝ] V) (hd : Module.finrank ℝ V < n) :
    ∃ x : Fin n → ℝ, ∃ i, (∀ j, |x j| ≤ 1) ∧ x i = 1 ∧ E x = 0 := by
  have hker : E.ker ≠ ⊥ := by
    intro hz
    have h := LinearMap.finrank_le_finrank_of_injective (f := E) (LinearMap.ker_eq_bot.mp hz)
    rw [Module.finrank_fin_fun] at h
    omega
  obtain ⟨v, hv, hv₀⟩ := E.ker.ne_bot_iff.mp hker
  have hzero := LinearMap.mem_ker.mp hv
  let : Nonempty (Fin n) := Fin.pos_iff_nonempty.mp (by omega)
  obtain ⟨i, _, hm⟩ := Finset.univ.exists_max_image (fun j => |v j|) Finset.univ_nonempty
  have hi : v i ≠ 0 := by
    intro he
    apply hv₀
    funext j
    exact abs_eq_zero.mp (le_antisymm (by simpa [he] using hm j (Finset.mem_univ _)) (abs_nonneg _))
  refine ⟨(v i)⁻¹ • v, i, fun j => ?_, by simp [hi], by simp [hzero]⟩
  change |(v i)⁻¹ * v j| ≤ 1
  rw [mul_comm, ← div_eq_mul_inv, abs_div]
  exact (div_le_one (abs_pos.mpr hi)).mpr (hm j (Finset.mem_univ _))

/-- A linear cache of lower dimension and any decoder suffer a worst-coordinate
error of at least 2p−1 for a stochastic target with diagonal at least p. -/
theorem stochastic_linear_cache_lower {n : ℕ} {V : Type*} [AddCommGroup V] [Module ℝ V]
    [FiniteDimensional ℝ V] (P : Matrix (Fin n) (Fin n) ℝ) (hP : RowStochastic P) (p : ℝ)
    (hp : ∀ i, p ≤ P i i) (E : (Fin n → ℝ) →ₗ[ℝ] V) (hd : Module.finrank ℝ V < n)
    (read : V → Fin n → ℝ) :
    ∃ x : Fin n → ℝ, ∃ i, (∀ j, |x j| ≤ 1) ∧ 2 * p - 1 ≤ |(P *ᵥ x) i - read (E x) i| := by
  obtain ⟨u, i, hu, hi, hz⟩ := antipodal_kernel E hd
  have he := (abs_le.mp (stochastic_row_error P hP u hu i)).1
  rw [hi] at he
  by_cases hr : read 0 i ≤ 0
  · refine ⟨u, i, hu, ?_⟩
    rw [hz]
    linarith [le_abs_self ((P *ᵥ u) i - read 0 i), hp i]
  · refine ⟨-u, i, fun j => by simpa using hu j, ?_⟩
    rw [map_neg, hz, neg_zero, Matrix.mulVec_neg]
    change 2 * p - 1 ≤ |-(P *ᵥ u) i - read 0 i|
    linarith [neg_le_abs (-(P *ᵥ u) i - read 0 i), hp i]

/-- A fixed gain log 7 and two positional features suffice to separate one
softmax head from every sub-length linear value cache at error one half,
including caches equipped with arbitrary nonlinear decoders. -/
theorem positional_fixed_gain_cache_gap {n : ℕ} {V : Type*} [AddCommGroup V] [Module ℝ V]
    [FiniteDimensional ℝ V] (E : (Fin n → ℝ) →ₗ[ℝ] V) (hd : Module.finrank ℝ V < n)
    (read : V → Fin n → ℝ) :
    ∃ x : Fin n → ℝ, ∃ i, (∀ j, |x j| ≤ 1) ∧
      1 / 2 ≤ |(softmax (positionalScores n (Real.log 7)) *ᵥ x) i - read (E x) i| := by
  simpa only [show 2 * (3 / 4 : ℝ) - 1 = 1 / 2 by norm_num] using
    stochastic_linear_cache_lower _ (softmax_rowStochastic _) (3 / 4)
      positional_diagonal_three_quarters E hd read

/-- For tolerance ε, a single gain independent of context length makes
the approximation gap at least 1−ε simultaneously at every length. -/
theorem positional_gain_uniform_cache_gap {ε : ℝ} (hε : 0 < ε) (hε' : ε ≤ 1) :
    ∃ g : ℝ, ∀ n : ℕ,
      (∀ x : Fin n → ℝ, (∀ j, |x j| ≤ 1) → ∀ i,
        |(softmax (positionalScores n g) *ᵥ x) i - x i| ≤ ε) ∧
      ∀ (d : ℕ), d < n → ∀ (E : (Fin n → ℝ) →ₗ[ℝ] (Fin d → ℝ)) (read : (Fin d → ℝ) → Fin n → ℝ),
        ∃ x : Fin n → ℝ, ∃ i, (∀ j, |x j| ≤ 1) ∧
          1 - ε ≤ |(softmax (positionalScores n g) *ᵥ x) i - read (E x) i| := by
  let g := Real.log (4 / ε)
  have hg : 0 < g := Real.log_pos ((lt_div_iff₀ hε).mpr (by linarith))
  have hexp : Real.exp (-g) = ε / 4 := by
    rw [Real.exp_neg, Real.exp_log (by positivity : 0 < 4 / ε)]
    field_simp
  refine ⟨g, fun n => ?_⟩
  have hdiag (i : Fin n) : 1 - ε / 2 ≤ softmax (positionalScores n g) i i := by
    apply (le_trans _ (positional_diagonal_uniform g hg i))
    have hd : 4 - ε ≠ 0 := by linarith
    have hden : 1 / (1 + 2 * (ε / 4 / (1 - ε / 4))) = (4 - ε) / (4 + ε) := by
      have heq : 1 + 2 * (ε / 4 / (1 - ε / 4)) = (4 + ε) / (4 - ε) := by
        field_simp [hd]
        ring
      rw [heq, one_div, inv_div]
    rw [hexp, hden, le_div_iff₀ (by linarith : 0 < 4 + ε)]
    nlinarith [sq_nonneg ε]
  refine ⟨fun x hx i => (stochastic_row_error _ (softmax_rowStochastic _) x hx i).trans
    (by linarith [hdiag i]), fun d hd E read => ?_⟩
  simpa only [show 2 * (1 - ε / 2) - 1 = 1 - ε by ring] using
    stochastic_linear_cache_lower _ (softmax_rowStochastic _) _ hdiag E (by simpa using hd) read

/-- A cache uniformly within δ of a low-dimensional linear encoder still
has a separation if its readout is L-Lipschitz. The loss in the certified
gap is at most Lδ. -/
theorem positional_perturbed_cache_gap {n d : ℕ} (hd : d < n)
    (E : (Fin n → ℝ) →ₗ[ℝ] (Fin d → ℝ)) (cache : (Fin n → ℝ) → Fin d → ℝ)
    (read : (Fin d → ℝ) → Fin n → ℝ) (L : ℝ≥0) (hread : LipschitzWith L read)
    (δ : ℝ) (hcache : ∀ x, (∀ j, |x j| ≤ 1) → dist (cache x) (E x) ≤ δ) :
    ∃ x : Fin n → ℝ, ∃ i, (∀ j, |x j| ≤ 1) ∧
      1 / 2 - L * δ ≤ |(softmax (positionalScores n (Real.log 7)) *ᵥ x) i - read (cache x) i| := by
  obtain ⟨x, i, hx, he⟩ := positional_fixed_gain_cache_gap E (by simpa using hd) read
  have hc : |read (cache x) i - read (E x) i| ≤ L * δ := by
    rw [← Real.dist_eq]
    exact (dist_le_pi_dist _ _ i).trans ((hread.dist_le_mul _ _).trans
      (mul_le_mul_of_nonneg_left (hcache x hx) L.coe_nonneg))
  refine ⟨x, i, hx, ?_⟩
  have h := abs_sub_le ((softmax (positionalScores n (Real.log 7)) *ᵥ x) i)
    (read (cache x) i) (read (E x) i)
  linarith

/-- The least real linear cache width for uniform error strictly below 1/2
equals the context length. At sufficient width a linear embedding with a
softmax readout recovers the target exactly. -/
theorem positional_half_error_iff_width {n d : ℕ} :
    (∃ (E : (Fin n → ℝ) →ₗ[ℝ] (Fin d → ℝ)) (read : (Fin d → ℝ) → Fin n → ℝ),
      ∀ x : Fin n → ℝ, (∀ j, |x j| ≤ 1) → ∀ i,
        |(softmax (positionalScores n (Real.log 7)) *ᵥ x) i - read (E x) i| < 1 / 2) ↔ n ≤ d := by
  constructor
  · rintro ⟨E, read, h⟩
    by_contra! hd
    obtain ⟨x, i, hx, he⟩ := positional_fixed_gain_cache_gap E (by simpa using hd) read
    exact (not_lt_of_ge he) (h x hx i)
  · intro hd
    obtain ⟨e, rfl⟩ := Nat.exists_eq_add_of_le hd
    let E : (Fin n → ℝ) →ₗ[ℝ] (Fin (n + e) → ℝ) := LinearMap.pi <|
      Fin.append (fun i => LinearMap.proj i) (fun _ => 0)
    let read := fun y : Fin (n + e) → ℝ =>
      softmax (positionalScores n (Real.log 7)) *ᵥ (fun i : Fin n => y (i.castAdd e))
    refine ⟨E, read, fun x _ i => ?_⟩
    have he : (fun j : Fin n => E x (j.castAdd e)) = x := by
      ext j
      simp only [E, LinearMap.pi_apply, Fin.append_left, LinearMap.proj_apply]
    dsimp only [read]
    rw [he]
    norm_num

/-- Multiple position-only linear heads collectively encode scalar values by
one linear map into their concatenated key-feature coordinates. Per-row scales
are arbitrary, and a nonlinear decoder may see all head outputs at every query.
-/
theorem positional_multihead_linear_gap {H : Type*} [Fintype H] {n : ℕ}
    (d m : H → ℕ) (hd : ∑ h, d h < n)
    (s : ∀ h, Fin (m h) → ℝ) (Q : ∀ h, Matrix (Fin (m h)) (Fin (d h)) ℝ)
    (K : ∀ h, Matrix (Fin n) (Fin (d h)) ℝ) (read : ((h : H) → Fin (m h) → ℝ) → Fin n → ℝ) :
    ∃ x : Fin n → ℝ, ∃ i, (∀ j, |x j| ≤ 1) ∧
      1 / 2 ≤ |(softmax (positionalScores n (Real.log 7)) *ᵥ x) i -
        read (fun h => linearMixer (s h) (Q h) (K h) *ᵥ x) i| := by
  let E : (Fin n → ℝ) →ₗ[ℝ] ((h : H) → Fin (d h) → ℝ) :=
    LinearMap.pi (fun h => (K h).transpose.mulVecLin)
  let project := fun z : (h : H) → Fin (d h) → ℝ =>
    fun h => Matrix.diagonal (s h) *ᵥ (Q h *ᵥ z h)
  have hdim : Module.finrank ℝ ((h : H) → Fin (d h) → ℝ) < n := by
    rw [Module.finrank_pi_fintype]
    simpa only [Module.finrank_fin_fun] using hd
  obtain ⟨x, i, hx, he⟩ := positional_fixed_gain_cache_gap E hdim (fun z => read (project z))
  refine ⟨x, i, hx, ?_⟩
  have hproj : project (E x) = fun h => linearMixer (s h) (Q h) (K h) *ᵥ x := by
    funext h
    simp only [project, E, LinearMap.pi_apply, Matrix.mulVecLin_apply, Matrix.mulVec_mulVec,
      linearMixer, Matrix.mul_assoc]
  simpa only [hproj] using he

/-- The same gap holds for normalized feature attention; the denominator is
fixed by the positional queries and keys throughout the experiment. -/
theorem positional_normalized_multihead_gap {H : Type*} [Fintype H] {n : ℕ}
    (d m : H → ℕ) (hd : ∑ h, d h < n) (Q : ∀ h, Matrix (Fin (m h)) (Fin (d h)) ℝ)
    (K : ∀ h, Matrix (Fin n) (Fin (d h)) ℝ) (read : ((h : H) → Fin (m h) → ℝ) → Fin n → ℝ) :
    ∃ x : Fin n → ℝ, ∃ i, (∀ j, |x j| ≤ 1) ∧
      1 / 2 ≤ |(softmax (positionalScores n (Real.log 7)) *ᵥ x) i -
        read (fun h => normalizedLinearMixer (Q h) (K h) *ᵥ x) i| :=
  positional_multihead_linear_gap d m hd _ Q K read

private theorem mass_le_inverse_count {n r : ℕ} (hr : 0 < r) (s : Matrix (Fin n) (Fin n) ℝ)
    (i : Fin n) (T : Finset (Fin n)) (hT : r ≤ T.card) (h : ∀ j ∈ T, s i i ≤ s i j) :
    softmax s i i ≤ 1 / (r : ℝ) := by
  have hden : 0 < ∑ j, Real.exp (s i j) := (Real.exp_pos (s i i)).trans_le
    (Finset.single_le_sum (fun j _ => (Real.exp_pos (s i j)).le) (Finset.mem_univ i))
  change Real.exp _ / _ ≤ _
  rw [div_le_div_iff₀ hden (Nat.cast_pos.mpr hr), one_mul]
  calc Real.exp (s i i) * r ≤ Real.exp (s i i) * T.card :=
           mul_le_mul_of_nonneg_left (Nat.cast_le.mpr hT) (Real.exp_pos _).le
       _ = ∑ _j ∈ T, Real.exp (s i i) := by simp [nsmul_eq_mul, mul_comm]
       _ ≤ ∑ j ∈ T, Real.exp (s i j) := Finset.sum_le_sum fun j hj => Real.exp_le_exp.mpr (h j hj)
       _ ≤ _ := Finset.sum_le_univ_sum_of_nonneg (fun j => (Real.exp_pos _).le)

/-- Some row of every scalar dot-product head has diagonal at most the reciprocal
of ceil(n/2). Group queries by sign and select the worst key in the larger
group: at least half the positions score as highly as that row's own key. -/
theorem scalar_softmax_diagonal_count {n : ℕ} (hn : 0 < n) (q k : Fin n → ℝ) :
    ∃ i, softmax (Matrix.of fun a b => q a * k b) i i ≤ 1 / (((n + 1) / 2 : ℕ) : ℝ) := by
  classical
  let T := Finset.univ.filter fun j => 0 ≤ q j
  let r := (n + 1) / 2
  have hr : 0 < r := by dsimp [r]; omega
  by_cases ht : r ≤ T.card
  · obtain ⟨i, hi, hm⟩ := T.exists_min_image k (Finset.card_pos.mp (hr.trans_le ht))
    have hqi : 0 ≤ q i := (Finset.mem_filter.mp hi).2
    exact ⟨i, mass_le_inverse_count hr _ i T ht fun j hj =>
      mul_le_mul_of_nonneg_left (hm j hj) hqi⟩
  · have hs : T.card ≤ n := (Finset.card_le_univ T).trans_eq (Fintype.card_fin _)
    have hc : r ≤ Tᶜ.card := by
      rw [Finset.card_compl, Fintype.card_fin]
      dsimp [r] at *
      omega
    obtain ⟨i, hi, hm⟩ := Tᶜ.exists_max_image k (Finset.card_pos.mp (hr.trans_le hc))
    have hqi : q i ≤ 0 := by
      have hnot := Finset.mem_compl.mp hi
      simp only [T, Finset.mem_filter, Finset.mem_univ, true_and, not_le] at hnot
      exact hnot.le
    exact ⟨i, mass_le_inverse_count hr _ i Tᶜ hc fun j hj =>
      mul_le_mul_of_nonpos_left (hm j hj) hqi⟩

/-- With at least three positions some scalar-head row puts at most half
its mass on the intended position. -/
theorem scalar_softmax_diagonal_obstruction {n : ℕ} (hn : 3 ≤ n) (q k : Fin n → ℝ) :
    ∃ i, softmax (Matrix.of fun a b => q a * k b) i i ≤ 1 / 2 := by
  obtain ⟨i, hi⟩ := scalar_softmax_diagonal_count (by omega : 0 < n) q k
  exact ⟨i, hi.trans (one_div_le_one_div_of_le (by norm_num)
    (by exact_mod_cast (show 2 ≤ (n + 1) / 2 by omega)))⟩

/-- Although scalar softmax can have full algebraic rank, a bare scalar
dot-product head incurs retrieval error at least one on some bounded input
when n≥3. The two-coordinate positional score attains error at most one half
simultaneously on the same cube. -/
theorem scalar_vs_positional_retrieval {n : ℕ} (hn : 3 ≤ n) :
    (∀ q k : Fin n → ℝ, ∃ x : Fin n → ℝ, ∃ i, (∀ j, |x j| ≤ 1) ∧
      1 ≤ |(softmax (Matrix.of fun a b => q a * k b) *ᵥ x) i - x i|) ∧
    (∀ x : Fin n → ℝ, (∀ j, |x j| ≤ 1) → ∀ i,
      |(softmax (positionalScores n (Real.log 7)) *ᵥ x) i - x i| ≤ 1 / 2) := by
  constructor
  · intro q k
    obtain ⟨i, hi⟩ := scalar_softmax_diagonal_obstruction hn q k
    obtain ⟨x, hx, he⟩ := stochastic_row_error_attained _ (softmax_rowStochastic _) i
    exact ⟨x, i, hx, he.ge.trans' (by linarith)⟩
  · intro x hx i
    exact (stochastic_row_error _ (softmax_rowStochastic _) x hx i).trans (by
      linarith [positional_diagonal_three_quarters i])

private lemma scalar_two_groups (a b : ℕ) (hb : 0 < b) (hab : a ≤ b)
    (t : ℝ) (ht : 0 < t) :
    ∃ q k : Fin (a + b) → ℝ, ∀ i,
      t / ((b : ℝ) * (1 + t)) ≤ softmax (Matrix.of fun u v => q u * k v) i i := by
  let q : Fin (a + b) → ℝ := Fin.append (fun _ => -Real.log t) (fun _ => Real.log t)
  let k : Fin (a + b) → ℝ := Fin.append (fun _ => 0) (fun _ => 1)
  have hb' : 0 < (b : ℝ) := Nat.cast_pos.mpr hb
  have ha' : (a : ℝ) ≤ b := Nat.cast_le.mpr hab
  refine ⟨q, k, fun i => ?_⟩
  refine Fin.addCases (fun _ => ?_) (fun _ => ?_) i <;>
    simp only [softmax, Matrix.of_apply, q, k, Fin.append_left, Fin.append_right, Fin.sum_univ_add,
      mul_zero, mul_one, Real.exp_zero, Real.exp_neg, Real.exp_log ht, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  · have hd : 0 < (a:ℝ) + b * t⁻¹ := by positivity
    rw [div_le_div_iff₀ (by positivity) hd]
    have htinv := mul_inv_cancel₀ ht.ne'
    nlinarith [mul_le_mul_of_nonneg_right ha' ht.le,
      congrArg (fun z : ℝ => (b:ℝ) * z) htinv]
  · rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_le_mul_of_nonneg_right ha' ht.le]

/-- The optimal worst-case bounded-value retrieval error of a single bare
scalar dot-product head is 2(1−1/ceil(n/2)) in the infimum sense. Two balanced
groups of tied keys approach this value with increasing query magnitude. -/
theorem scalar_retrieval_minimax {n : ℕ} (hn : 0 < n) :
    let m := (n + 1) / 2
    (∀ q k : Fin n → ℝ, ∃ x : Fin n → ℝ, ∃ i, (∀ j, |x j| ≤ 1) ∧
      2 * (1 - 1 / (m : ℝ)) ≤ |(softmax (Matrix.of fun a b => q a * k b) *ᵥ x) i - x i|) ∧
    (∀ ε : ℝ, 0 < ε → ∃ q k : Fin n → ℝ, ∀ x : Fin n → ℝ, (∀ j, |x j| ≤ 1) → ∀ i,
      |(softmax (Matrix.of fun a b => q a * k b) *ᵥ x) i - x i| ≤ 2 * (1 - 1 / (m : ℝ)) + ε) := by
  let m := (n + 1) / 2
  have hm : 0 < m := by dsimp [m]; omega
  constructor
  · intro q k
    obtain ⟨i, hi⟩ := scalar_softmax_diagonal_count hn q k
    obtain ⟨x, hx, he⟩ := stochastic_row_error_attained _ (softmax_rowStochastic _) i
    exact ⟨x, i, hx, by rw [he]; linarith⟩
  · intro ε hε
    let t := 2 / ε
    have ht : 0 < t := by dsimp [t]; positivity
    have hlen : n / 2 + m = n := by dsimp [m]; omega
    have h := scalar_two_groups (n / 2) m hm (by dsimp [m]; omega) t ht
    rw [hlen] at h
    obtain ⟨q, k, hq⟩ := h
    refine ⟨q, k, fun x hx i => (stochastic_row_error _ (softmax_rowStochastic _) x hx i).trans ?_⟩
    have hm' : 1 ≤ (m:ℝ) := by exact_mod_cast hm
    have hmpos : 0 < (m:ℝ) := by positivity
    have hgain : t * ε = 2 := by dsimp [t]; field_simp
    have hsmall : 2 / ((m:ℝ) * (1 + t)) ≤ ε := by
      apply (div_le_iff₀ (by positivity)).mpr
      have H := mul_le_mul_of_nonneg_right hm' (mul_nonneg hε.le (by linarith : 0 ≤ 1 + t))
      nlinarith
    have hid : 2 * (1 - t / ((m:ℝ) * (1 + t))) = 2 * (1 - 1 / (m:ℝ)) + 2 / ((m:ℝ) * (1 + t)) := by
      field_simp
      ring
    change 2 * (1 - _) ≤ 2 * (1 - 1 / (m:ℝ)) + ε
    linarith [hq i]

/-- For a target mixing matrix, omission of one cache coordinate is possible
at error η exactly when the matrix contracts some direction at the boundary
of the unit cube to size at most η. The forward implication permits every
nonlinear decoder. The converse uses a linear readout. -/
theorem one_missing_coordinate_iff {n m : ℕ} (P : Matrix (Fin m) (Fin (n + 1)) ℝ) (η : ℝ) :
    (∃ (E : (Fin (n + 1) → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (read : (Fin n → ℝ) → Fin m → ℝ),
      ∀ x : Fin (n + 1) → ℝ, (∀ j, |x j| ≤ 1) → ∀ j, |(P *ᵥ x) j - read (E x) j| ≤ η) ↔
    (∃ u : Fin (n + 1) → ℝ, ∃ i, (∀ j, |u j| ≤ 1) ∧ u i = 1 ∧ ∀ j, |(P *ᵥ u) j| ≤ η) := by
  constructor
  · rintro ⟨E, read, h⟩
    obtain ⟨u, i, hu, hi, hz⟩ := antipodal_kernel E (by simp)
    refine ⟨u, i, hu, hi, fun j => ?_⟩
    have hp := abs_le.mp (h u hu j)
    have hm := abs_le.mp (h (-u) (fun j => by simpa using hu j) j)
    simp only [hz, map_neg, neg_zero, Matrix.mulVec_neg, Pi.neg_apply] at hp hm
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  · rintro ⟨u, i, hu, hi, h⟩
    let E : (Fin (n + 1) → ℝ) →ₗ[ℝ] (Fin n → ℝ) := LinearMap.pi fun j =>
      LinearMap.proj (i.succAbove j) - u (i.succAbove j) • LinearMap.proj i
    let embed (y : Fin n → ℝ) : Fin (n + 1) → ℝ := i.insertNth 0 y
    refine ⟨E, fun y => P *ᵥ embed y, fun x hx j => ?_⟩
    have hv : x - embed (E x) = x i • u := by
      funext t
      refine i.succAboveCases ?_ (fun l => ?_) t
      · simp [embed, hi]
      · simp only [Pi.sub_apply, embed, Fin.insertNth_apply_succAbove, E, LinearMap.pi_apply,
          LinearMap.sub_apply, LinearMap.proj_apply, LinearMap.smul_apply, Pi.smul_apply,
          smul_eq_mul]
        ring
    have hdiff : (P *ᵥ x) j - (P *ᵥ embed (E x)) j = x i * (P *ᵥ u) j := by
      have he := congrFun (congrArg (fun v => P *ᵥ v) hv) j
      simpa only [Matrix.mulVec_sub, Pi.sub_apply, Matrix.mulVec_smul, Pi.smul_apply, smul_eq_mul]
        using he
    rw [hdiff, abs_mul]
    simpa using mul_le_mul (hx i) (h j) (abs_nonneg _) zero_le_one

end RigorousNN.Autoregressive.Attention
