/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.SquareRootTower
import RigorousNN.Autoregressive.TensorRNNStrictDim

/-!
# Strict inclusions for normalized memories: MPS, 1D and 2D MPS-RNNs

Wu, Rossi, Vicentini, and Carleo (2023, `arXiv:2206.12363`, [Wu2023]) divide the memory at every
step by the norm of the updates for both spins. The memory after several steps is then not an affine
function of the memory at a cut, and the argument of `TensorRNNStrictDim` does not apply.

The norms are nested square roots of polynomials. For fixed spins after the cut, the sign of
`p(0) - θ p(1)` for a later conditional probability is determined by the signs of polynomials in the
`2 χ` real coordinates of the memory at the cut (`Tower.exists_signs`). A bound of Warren's type
limits the number of sign patterns of `m 2 ^ m` such conditions, at most `2 m` steps after the cut,
by `2 ^ (24 m χ)` (`card_patterns_le`).

A 2D MPS-RNN with rows of length `2 m` and memories in `ℂ²` can store `m` bits in the phase of the
memory in each column, and compare the phase in a column with a number that is written in the last
row. The number of patterns is `2 ^ (m ^ 2)`. Hence a 1D MPS-RNN for the same state has a dimension
of at least `m / 24` (`exists_twoDim_le_card`), and for every `χ ≥ 2` the 1D MPS-RNNs are a proper
subset of the 2D MPS-RNNs (`exists_twoDim_ne_oneRow_l2Scale`).

The inclusion of MPS in 1D MPS-RNNs is also strict (`exists_oneRow_ne_openMPS_l2Scale`). Whether the
inclusion of 2D MPS-RNNs in tensor-RNNs is strict for normalized memories and `χ ≥ 2` is open here:
both have memories of the same total dimension, and the count of patterns does not separate them.
-/

open scoped BigOperators Matrix

namespace RigorousNN.Autoregressive.TensorRNN

/-! ### Conditional probabilities are determined by the wave function -/

section condProb
variable {L L' : ℕ} {ι ι' : Type*} [Fintype ι] [Fintype ι']

/-- The conditional probability of the spin `σ` at step `t`. -/
noncomputable def condProb (net : TensorRNN L ι) (N : (Fin 2 → ι → ℂ) → ℝ) (v : ℕ → Fin 2) (t : ℕ)
    (σ : Fin 2) : ℝ := net.weight N v t σ / ∑ σ', net.weight N v t σ'

/-- The probability of the first `t` spins. -/
noncomputable def prefixProb (net : TensorRNN L ι) (N : (Fin 2 → ι → ℂ) → ℝ) (v : ℕ → Fin 2)
    (t : ℕ) : ℝ := ∏ j ∈ Finset.range t, net.condProb N v j (v j)

variable {net : TensorRNN L ι} {N : (Fin 2 → ι → ℂ) → ℝ}

lemma weight_nonneg (hη : ∀ t s, 0 ≤ net.η t s) (v : ℕ → Fin 2) (t : ℕ) (σ : Fin 2) :
    0 ≤ net.weight N v t σ :=
  Finset.sum_nonneg fun s _ => mul_nonneg (hη t s) (by positivity)

lemma condProb_nonneg (hη : ∀ t s, 0 ≤ net.η t s) (v : ℕ → Fin 2) (t : ℕ) (σ : Fin 2) :
    0 ≤ net.condProb N v t σ :=
  div_nonneg (weight_nonneg hη _ _ _) (Finset.sum_nonneg fun _ _ => weight_nonneg hη _ _ _)

lemma prefixProb_nonneg (hη : ∀ t s, 0 ≤ net.η t s) (v : ℕ → Fin 2) (t : ℕ) :
    0 ≤ net.prefixProb N v t := Finset.prod_nonneg fun _ _ => condProb_nonneg hη _ _ _

lemma norm_amplitude_sq (hη : ∀ t s, 0 ≤ net.η t s) (n : ℕ) (v : ℕ → Fin 2) :
    ‖net.amplitude N n v‖ ^ 2 = net.prefixProb N v n := by
  rw [amplitude, norm_prod, ← Finset.prod_pow]
  refine Finset.prod_congr rfl fun t _ => ?_
  rw [norm_mul, Complex.norm_exp_ofReal_mul_I, mul_one, Complex.norm_real, Real.norm_eq_abs,
    sq_abs]
  exact Real.sq_sqrt (condProb_nonneg hη v t (v t))

lemma condProb_congr {v v' : ℕ → Fin 2} {t : ℕ} (h : ∀ j < t, v j = v' j) :
    net.condProb N v t = net.condProb N v' t := by
  funext σ
  simp only [condProb, weight, raw_congr net N t h]

lemma prefixProb_succ_update (v : ℕ → Fin 2) (t : ℕ) (σ : Fin 2) :
    net.prefixProb N (Function.update v t σ) (t + 1) =
      net.prefixProb N v t * net.condProb N v t σ := by
  have h : ∀ j ≤ t, ∀ l < j, Function.update v t σ l = v l := fun j hj l hl =>
    Function.update_of_ne (by omega) _ _
  rw [prefixProb, Finset.prod_range_succ, condProb_congr (h t le_rfl), Function.update_self]
  congr 1
  refine Finset.prod_congr rfl fun j hj => ?_
  have := Finset.mem_range.1 hj
  rw [condProb_congr (h j this.le), Function.update_of_ne this.ne]

lemma sum_condProb_le (v : ℕ → Fin 2) (t : ℕ) : ∑ σ, net.condProb N v t σ ≤ 1 := by
  simp only [condProb, ← Finset.sum_div]
  exact div_self_le_one _

variable {net' : TensorRNN L' ι'} {N' : (Fin 2 → ι' → ℂ) → ℝ}

/-- If two networks have wave functions of the same modulus on `n` spins, and the conditional
probabilities of the first are defined everywhere, then the probabilities of all initial segments
agree. -/
theorem prefixProb_eq (hη : ∀ t s, 0 ≤ net.η t s) (hη' : ∀ t s, 0 ≤ net'.η t s) {n : ℕ}
    (hpos : ∀ v, ∀ t < n, ∑ σ, net.weight N v t σ ≠ 0)
    (h : ∀ v, ‖net'.amplitude N' n v‖ = ‖net.amplitude N n v‖) :
    ∀ t ≤ n, ∀ v, net'.prefixProb N' v t = net.prefixProb N v t := by
  have hsum : ∀ v, ∀ t < n, ∑ σ, net.condProb N v t σ = 1 := fun v t ht => by
    simp only [condProb, ← Finset.sum_div]
    exact div_self (hpos v t ht)
  have hle : ∀ d ≤ n, ∀ v, net.prefixProb N v (n - d) ≤ net'.prefixProb N' v (n - d) := by
    intro d
    induction d with
    | zero =>
      intro _ v
      rw [Nat.sub_zero, ← norm_amplitude_sq hη, ← norm_amplitude_sq hη', h]
    | succ d ih =>
      intro hd v
      have ht : n - d = n - (d + 1) + 1 := by omega
      have h1 := Finset.sum_le_sum fun σ (_ : σ ∈ Finset.univ) =>
        ih (by omega) (Function.update v (n - (d + 1)) σ)
      simp only [ht, prefixProb_succ_update, ← Finset.mul_sum] at h1
      rw [hsum v _ (by omega), mul_one] at h1
      exact h1.trans (mul_le_of_le_one_right (prefixProb_nonneg hη' _ _) (sum_condProb_le _ _))
  intro t
  induction t with
  | zero => intro _ v; simp [prefixProb]
  | succ t ih =>
    intro ht v
    have hle' : ∀ σ ∈ Finset.univ, net.prefixProb N (Function.update v t σ) (t + 1) ≤
        net'.prefixProb N' (Function.update v t σ) (t + 1) := fun σ _ => by
      have := hle (n - (t + 1)) (by omega) (Function.update v t σ)
      rwa [show n - (n - (t + 1)) = t + 1 by omega] at this
    have heq := (Finset.sum_eq_sum_iff_of_le hle').1 (le_antisymm (Finset.sum_le_sum hle') (by
      simp only [prefixProb_succ_update, ← Finset.mul_sum]
      rw [hsum v t (by omega), mul_one, ih (by omega) v]
      exact mul_le_of_le_one_right (prefixProb_nonneg hη _ _) (sum_condProb_le _ _)))
    simpa using (heq (v t) (Finset.mem_univ _)).symm

/-- On a configuration of positive probability the conditional probabilities agree. -/
lemma condProb_eq (hη : ∀ t s, 0 ≤ net.η t s) (hη' : ∀ t s, 0 ≤ net'.η t s) {n : ℕ}
    (hpos : ∀ v, ∀ t < n, ∑ σ, net.weight N v t σ ≠ 0)
    (h : ∀ v, ‖net'.amplitude N' n v‖ = ‖net.amplitude N n v‖) {v : ℕ → Fin 2} {t : ℕ} (ht : t < n)
    (hv : net.prefixProb N v t ≠ 0) (σ : Fin 2) :
    net'.condProb N' v t σ = net.condProb N v t σ := by
  have h1 := prefixProb_eq hη hη' hpos h (t + 1) ht (Function.update v t σ)
  rw [prefixProb_succ_update, prefixProb_succ_update, prefixProb_eq hη hη' hpos h t ht.le v] at h1
  exact mul_left_cancel₀ hv h1

end condProb

/-! ### The number of patterns of a 1D MPS-RNN -/

section patterns
variable {n : ℕ} {ι : Type*} [Fintype ι] (net : TensorRNN n ι) (k : ℕ) (b : ℕ → Fin 2)

/-- The memory `r` steps after the cut `k`, for the spins `b` after the cut, multiplied by the
product of the norms, and this product. The coordinates `y` are the real and imaginary parts of the
memory at the cut. -/
noncomputable def scaled (y : ι × Fin 2 → ℝ) : ℕ → (ι → ℂ) × ℝ
  | 0 => (fun s => ⟨y (s, 0), y (s, 1)⟩, 1)
  | r + 1 =>
    let g : Fin 2 → ι → ℂ := fun σ => net.Mx (k + r + 1) σ *ᵥ (scaled y r).1 +
      ((scaled y r).2 : ℂ) • net.bias (k + r + 1) σ
    (g (b (k + r + 1)), l2Scale g)

/-- The updates at step `k + r + 1`, multiplied by the product of the norms. -/
noncomputable def scaledRaw (y : ι × Fin 2 → ℝ) (r : ℕ) (σ : Fin 2) : ι → ℂ :=
  net.Mx (k + r + 1) σ *ᵥ (scaled net k b y r).1 +
    ((scaled net k b y r).2 : ℂ) • net.bias (k + r + 1) σ

/-- The products of the norms. -/
noncomputable def norms (j : ℕ) (y : ι × Fin 2 → ℝ) : ℝ := (scaled net k b y (j + 1)).2

/-- The difference `p(0) - θ p(1)` at step `k + r + 1`, up to a positive factor. -/
noncomputable def comparison (θ : ℝ) (r : ℕ) (y : ι × Fin 2 → ℝ) : ℝ :=
  ∑ s, net.η (k + r + 1) s * ‖scaledRaw net k b y r 0 s‖ ^ 2 +
    -θ * ∑ s, net.η (k + r + 1) s * ‖scaledRaw net k b y r 1 s‖ ^ 2

lemma sq_l2Scale (g : Fin 2 → ι → ℂ) : l2Scale g ^ 2 = ∑ σ, ∑ s, ‖g σ s‖ ^ 2 :=
  Real.sq_sqrt (by positivity)

/-- A complex function whose real and imaginary parts are linear in the tower. -/
def LinearTower (s : ℕ → (ι × Fin 2 → ℝ) → ℝ) (r : ℕ) (F : (ι × Fin 2 → ℝ) → ℂ) : Prop :=
  Tower s r 1 (fun y => (F y).re) ∧ Tower s r 1 fun y => (F y).im

namespace LinearTower
omit [Fintype ι]
variable {s : ℕ → (ι × Fin 2 → ℝ) → ℝ} {r : ℕ} {F G : (ι × Fin 2 → ℝ) → ℂ}

lemma const_mul (c : ℂ) (h : LinearTower s r F) : LinearTower s r fun y => c * F y :=
  ⟨by simpa [Complex.mul_re, sub_eq_add_neg] using (h.1.smul c.re).add (h.2.smul (-c.im)),
    by simpa [Complex.mul_im] using (h.2.smul c.re).add (h.1.smul c.im)⟩

lemma ofReal_mul {f : (ι × Fin 2 → ℝ) → ℝ} (h : Tower s r 1 f) (c : ℂ) :
    LinearTower s r fun y => (f y : ℂ) * c :=
  ⟨by simpa [mul_comm] using h.smul c.re, by simpa [mul_comm] using h.smul c.im⟩

lemma add (hF : LinearTower s r F) (hG : LinearTower s r G) :
    LinearTower s r fun y => F y + G y :=
  ⟨by simpa using hF.1.add hG.1, by simpa using hF.2.add hG.2⟩

lemma sum {α : Type*} (t : Finset α) {f : α → (ι × Fin 2 → ℝ) → ℂ}
    (h : ∀ a, LinearTower s r (f a)) : LinearTower s r fun y => ∑ a ∈ t, f a y :=
  ⟨by simpa using Tower.sum t fun a _ => (h a).1, by simpa using Tower.sum t fun a _ => (h a).2⟩

lemma norm_sq (hs : ∀ j < r, Tower s j 2 fun y => s j y ^ 2) (h : LinearTower s r F) :
    Tower s r 2 fun y => ‖F y‖ ^ 2 := by
  simpa only [Complex.sq_norm, Complex.normSq_apply] using
    (Tower.mul hs h.1 h.1).add (Tower.mul hs h.2 h.2)

end LinearTower

lemma linearTower_scaledRaw {r : ℕ}
    (h1 : ∀ s, LinearTower (norms net k b) r fun y => (scaled net k b y r).1 s)
    (h2 : Tower (norms net k b) r 1 fun y => (scaled net k b y r).2) (σ : Fin 2) (s : ι) :
    LinearTower (norms net k b) r fun y => scaledRaw net k b y r σ s := by
  simpa only [scaledRaw, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Matrix.mulVec, dotProduct] using
    (LinearTower.sum Finset.univ fun u => (h1 u).const_mul (net.Mx (k + r + 1) σ s u)).add
      (LinearTower.ofReal_mul h2 (net.bias (k + r + 1) σ s))

/-- The multiplied memories and the products of the norms are linear in the tower of the norms. -/
lemma tower_scaled : ∀ r, (∀ j < r, Tower (norms net k b) j 2 fun y => norms net k b j y ^ 2) ∧
    (∀ s, LinearTower (norms net k b) r fun y => (scaled net k b y r).1 s) ∧
      Tower (norms net k b) r 1 fun y => (scaled net k b y r).2
  | 0 => ⟨by simp, fun s => ⟨Tower.coord (s, 0) 0, Tower.coord (s, 1) 0⟩, Tower.const 1 0 1⟩
  | r + 1 => by
    obtain ⟨hs, h1, h2⟩ := tower_scaled r
    have h := linearTower_scaledRaw net k b h1 h2
    refine ⟨fun j hj => ?_, fun s => ⟨(h (b (k + r + 1)) s).1.succ, (h (b (k + r + 1)) s).2.succ⟩,
      Tower.root r⟩
    rcases (Nat.lt_succ_iff.1 hj).eq_or_lt with rfl | hj
    · have : ∀ y, norms net k b j y ^ 2 = ∑ σ, ∑ s, ‖scaledRaw net k b y j σ s‖ ^ 2 :=
        fun y => sq_l2Scale _
      simp only [this]
      exact Tower.sum _ fun σ _ => Tower.sum _ fun s _ => (h σ s).norm_sq hs
    · exact hs j hj

lemma tower_comparison (θ : ℝ) (r : ℕ) : Tower (norms net k b) r 2 (comparison net k b θ r) := by
  obtain ⟨hs, h1, h2⟩ := tower_scaled net k b r
  have h := fun σ => Tower.sum Finset.univ fun s (_ : s ∈ Finset.univ) =>
    ((linearTower_scaledRaw net k b h1 h2 σ s).norm_sq hs).smul (net.η (k + r + 1) s)
  exact (h 0).add ((h 1).smul (-θ))

lemma exists_comparison_signs (θ : ℝ) {r R : ℕ} (hr : r ≤ R) :
    ∃ f : (Fin R → Fin 6) → MvPolynomial (ι × Fin 2) ℝ, (∀ i, (f i).totalDegree ≤ 2 ^ R * 2) ∧
      ∀ x y, (∀ i, 0 < MvPolynomial.eval x (f i) ↔ 0 < MvPolynomial.eval y (f i)) →
        (0 < comparison net k b θ r x ↔ 0 < comparison net k b θ r y) := by
  refine Tower.exists_signs (s := norms net k b) (fun j y => Real.sqrt_nonneg _)
    (tower_scaled net k b R).1 ?_
  induction R, hr using Nat.le_induction with
  | base => exact tower_comparison net k b θ r
  | succ R _ ih => exact ih.succ

/-- The coordinates of the memory at the cut. -/
noncomputable def cutCoord (v : ℕ → Fin 2) (p : ι × Fin 2) : ℝ :=
  if p.2 = 0 then (net.memory l2Scale v k p.1).re else (net.memory l2Scale v k p.1).im

variable {net k b}

lemma sum_weight_ne_zero {L : ℕ} {net : TensorRNN L ι} {N : (Fin 2 → ι → ℂ) → ℝ} {v : ℕ → Fin 2}
    {t : ℕ} (h : ∑ σ, net.weight N v t σ ≠ 0) : net.raw N v t ≠ 0 := fun h0 => by
  simp [weight, h0] at h

/-- The scaled memories are positive multiples of the memories of the network. -/
lemma scaled_eq {v : ℕ → Fin 2} (hb : ∀ t, k < t → v t = b t) {r : ℕ} (hr : k + r < n)
    (hpos : ∀ t < n, ∑ σ, net.weight l2Scale v t σ ≠ 0) :
    0 < (scaled net k b (cutCoord net k v) r).2 ∧ (scaled net k b (cutCoord net k v) r).1 =
      ((scaled net k b (cutCoord net k v) r).2 : ℂ) • net.memory l2Scale v (k + r) := by
  induction r with
  | zero => exact ⟨one_pos, by funext s; apply Complex.ext <;> simp [scaled, cutCoord]⟩
  | succ r ih =>
    obtain ⟨h1, h2⟩ := ih (by omega)
    set P := (scaled net k b (cutCoord net k v) r).2
    have hraw : scaledRaw net k b (cutCoord net k v) r =
        (P : ℂ) • net.raw l2Scale v (k + r + 1) := by
      funext σ
      rw [scaledRaw, h2, Pi.smul_apply, raw_oneRow net l2Scale (by omega) (by omega),
        Matrix.mulVec_smul, smul_add]
      rfl
    have hN := l2Scale_pos (sum_weight_ne_zero (hpos (k + r + 1) (by omega)))
    have hS : (scaled net k b (cutCoord net k v) (r + 1)).2 =
        P * l2Scale (net.raw l2Scale v (k + r + 1)) := by
      change l2Scale (scaledRaw net k b (cutCoord net k v) r) = _
      rw [hraw]
      refine (sq_eq_sq₀ (a := l2Scale _) (Real.sqrt_nonneg _) (mul_pos h1 hN).le).1 ?_
      rw [mul_pow, sq_l2Scale, sq_l2Scale, Finset.mul_sum]
      simp [Finset.mul_sum, mul_pow]
    refine ⟨by rw [hS]; positivity, ?_⟩
    change scaledRaw net k b (cutCoord net k v) r (b (k + r + 1)) = _
    rw [hS, hraw, ← add_assoc, memory_eq, hb _ (by omega)]
    funext s
    have : (l2Scale (net.raw l2Scale v (k + r + 1)) : ℂ) ≠ 0 := Complex.ofReal_ne_zero.2 hN.ne'
    simp only [Pi.smul_apply, smul_eq_mul, Complex.ofReal_mul]
    field_simp

lemma comparison_pos_iff {v : ℕ → Fin 2} (hb : ∀ t, k < t → v t = b t) {r : ℕ}
    (hr : k + r + 1 < n) (hη : ∀ t s, 0 ≤ net.η t s)
    (hpos : ∀ t < n, ∑ σ, net.weight l2Scale v t σ ≠ 0) (θ : ℝ) :
    0 < comparison net k b θ r (cutCoord net k v) ↔
      θ * net.condProb l2Scale v (k + r + 1) 1 < net.condProb l2Scale v (k + r + 1) 0 := by
  obtain ⟨h1, h2⟩ := scaled_eq (net := net) hb (r := r) (by omega) hpos
  set P := (scaled net k b (cutCoord net k v) r).2 with hP
  have hraw : ∀ σ, scaledRaw net k b (cutCoord net k v) r σ =
      (P : ℂ) • net.raw l2Scale v (k + r + 1) σ := fun σ => by
    rw [scaledRaw, h2, raw_oneRow net l2Scale (by omega) hr, Matrix.mulVec_smul, smul_add]
    rfl
  have hw : ∀ σ, ∑ s, net.η (k + r + 1) s * ‖scaledRaw net k b (cutCoord net k v) r σ s‖ ^ 2 =
      P ^ 2 * net.weight l2Scale v (k + r + 1) σ := fun σ => by
    rw [hraw, weight, Finset.mul_sum]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [Pi.smul_apply, smul_eq_mul, norm_mul, Complex.norm_real, mul_pow, Real.norm_eq_abs, sq_abs]
    ring
  have hs : 0 < ∑ σ, net.weight l2Scale v (k + r + 1) σ :=
    (Finset.sum_nonneg fun _ _ => weight_nonneg hη _ _ _).lt_of_ne' (hpos _ hr)
  rw [comparison, hw, hw, condProb, condProb, ← mul_div_assoc, div_lt_div_iff_of_pos_right hs,
    show ∀ x y : ℝ, P ^ 2 * x + -θ * (P ^ 2 * y) = P ^ 2 * (x - θ * y) by intros; ring,
    mul_pos_iff_of_pos_left (by positivity), sub_pos]

/-- **The number of patterns of comparisons.** Let `J` be a set of tests. A test `j` fixes the spins
after the cut `k` and asks at step `k + r j + 1`, with `r j ≤ R`, whether `p(0) > θ p(1)`. The
number of patterns of the outcomes, as the spins up to the cut vary, is bounded independently of the
number of these spins. -/
theorem card_patterns_le {J A : Type*} [Fintype J] [Fintype A] (hη : ∀ t s, 0 ≤ net.η t s) (θ : ℝ)
    (x : A → J → ℕ → Fin 2) (b : J → ℕ → Fin 2) (r : J → ℕ) {R : ℕ} (hR : ∀ j, r j ≤ R)
    (hr : ∀ j, k + r j + 1 < n) (hpre : ∀ a j j', ∀ t ≤ k, x a j t = x a j' t)
    (hsuf : ∀ a j t, k < t → x a j t = b j t)
    (hpos : ∀ a j, ∀ t < n, ∑ σ, net.weight l2Scale (x a j) t σ ≠ 0)
    (hinj : ∀ a a', (∀ j, θ * net.condProb l2Scale (x a j) (k + r j + 1) 1 <
        net.condProb l2Scale (x a j) (k + r j + 1) 0 ↔
      θ * net.condProb l2Scale (x a' j) (k + r j + 1) 1 <
        net.condProb l2Scale (x a' j) (k + r j + 1) 0) → a = a') :
    Fintype.card A ≤
      (Fintype.card J * 6 ^ R * (2 ^ R * 2) + 2) ^ (2 * Fintype.card ι) := by
  classical
  rcases isEmpty_or_nonempty J with hJ | ⟨⟨j₀⟩⟩
  · have : Subsingleton A := ⟨fun a a' => hinj a a' fun j => hJ.elim j⟩
    exact (Fintype.card_le_one_iff_subsingleton.2 this).trans (Nat.one_le_pow _ _ (by omega))
  choose f hf hf' using fun j => exists_comparison_signs net k (b j) θ (hR j)
  let y : A → ι × Fin 2 → ℝ := fun a => cutCoord net k (x a j₀)
  have hy : ∀ a j, cutCoord net k (x a j) = y a := fun a j => by
    have : net.memory l2Scale (x a j) k = net.memory l2Scale (x a j₀) k := by
      rw [memory_eq, memory_eq, raw_congr net l2Scale k fun t ht => hpre a j j₀ t ht.le,
        hpre a j j₀ k le_rfl]
    funext p
    simp only [y, cutCoord, this]
  let Φ : (ι × Fin 2 → ℝ) → Finset J := fun z =>
    Finset.univ.filter fun j => 0 < comparison net k (b j) θ (r j) z
  have hΦ : ∀ a j, j ∈ Φ (y a) ↔ θ * net.condProb l2Scale (x a j) (k + r j + 1) 1 <
      net.condProb l2Scale (x a j) (k + r j + 1) 0 := fun a j => by
    rw [← comparison_pos_iff (hsuf a j) (hr j) hη (hpos a j), hy]
    simp [Φ]
  have hcard := FNN.card_image_le_of_signs (fun i : J × (Fin R → Fin 6) => f i.1 i.2)
    (fun i => hf i.1 i.2) (Finset.univ.image y) Φ fun z _ z' _ hz => by
      ext j
      simpa [Φ] using hf' j z z' fun i => hz (j, i)
  rw [Finset.image_image, Finset.card_image_of_injective _ fun a a' haa' => hinj a a' fun j => by
    rw [← hΦ, ← hΦ]; exact iff_of_eq (congrArg (j ∈ ·) haa')] at hcard
  simpa [mul_comm (Fintype.card ι)] using hcard

end patterns

/-! ### A 2D MPS-RNN with phases as memories -/

section phases
variable {ι : Type*} [Fintype ι] [DecidableEq ι] {i₀ i₁ : ι} {m : ℕ} {z ζ : ℂ}

/-- The memory `ζ / √2` in the coordinate `i₀`. -/
noncomputable def cell (i₀ : ι) (ζ : ℂ) : ι → ℂ := fun s => if s = i₀ then ζ * (√2 : ℂ)⁻¹ else 0

/-- The network for rows of length `2 m`. In the first `m` rows, the spin in the row `y` multiplies
the memory in its column by `z ^ (2 ^ y σ)`. The first `m` steps of the next row write a phase in
the same way. The other steps of this row compare this phase with the one in the column above if the
spin is `0`, and keep it if the spin is `1`. -/
noncomputable def phaseNet (m : ℕ) (z : ℂ) (i₀ i₁ : ι) : TensorRNN (2 * m) ι where
  T := 0
  Mx := fun t σ s u => if u = i₀ ∧ 2 * m * m ≤ t then
      if t < 2 * m * m + m then if s = i₀ then z ^ (2 ^ (t - 2 * m * m) * (σ : ℕ)) else 0
      else if σ = 0 then if s = i₀ ∨ s = i₁ then 1 else 0
      else if s = i₀ then 2 else 0
    else 0
  My := fun t σ s u => if u = i₀ then
      if t < 2 * m * m then if s = i₀ then z ^ (2 ^ (t / (2 * m)) * (σ : ℕ)) else 0
      else if t < 2 * m * m + m then 0
      else if σ = 0 then if s = i₀ then -1 else if s = i₁ then 1 else 0
      else 0
    else 0
  bias := fun t σ => if t < 2 * m ∨ t = 2 * m * m then cell i₀ (z ^ (σ : ℕ)) else 0
  η := fun _ s => if s = i₀ then 1 else 1 / 4
  w := 0
  c := 0

local notation "raw" => TensorRNN.raw
local notation "Φ" => phaseNet m z i₀ i₁

omit [Fintype ι] in
lemma phaseNet_Mx (t : ℕ) (σ : Fin 2) (s u : ι) : (Φ).Mx t σ s u =
    if u = i₀ ∧ 2 * m * m ≤ t then
      if t < 2 * m * m + m then if s = i₀ then z ^ (2 ^ (t - 2 * m * m) * (σ : ℕ)) else 0
      else if σ = 0 then if s = i₀ ∨ s = i₁ then 1 else 0
      else if s = i₀ then 2 else 0
    else 0 := rfl

omit [Fintype ι] in
lemma phaseNet_My (t : ℕ) (σ : Fin 2) (s u : ι) : (Φ).My t σ s u = if u = i₀ then
      if t < 2 * m * m then if s = i₀ then z ^ (2 ^ (t / (2 * m)) * (σ : ℕ)) else 0
      else if t < 2 * m * m + m then 0
      else if σ = 0 then if s = i₀ then -1 else if s = i₁ then 1 else 0
      else 0
    else 0 := rfl

omit [Fintype ι] in
lemma phaseNet_bias (t : ℕ) (σ : Fin 2) : (Φ).bias t σ =
    if t < 2 * m ∨ t = 2 * m * m then cell i₀ (z ^ (σ : ℕ)) else 0 := rfl

lemma phaseNet_raw_apply (N : (Fin 2 → ι → ℂ) → ℝ) (v : ℕ → Fin 2) (t : ℕ) (σ : Fin 2) (s : ι) :
    raw Φ N v t σ s = (Φ).Mx t σ s i₀ * (Φ).left N v t i₀ + (Φ).My t σ s i₀ * (Φ).up N v t i₀ +
      (Φ).bias t σ s := by
  have hT : ∀ i j, (Φ).T t σ s i j = 0 := fun _ _ => rfl
  rw [TensorRNN.raw, update]
  simp only [Matrix.mulVec, dotProduct, hT, zero_mul, Finset.sum_const_zero, zero_add]
  rw [Finset.sum_eq_single i₀ (fun u _ hu => by simp [phaseNet_Mx, hu]) (by simp),
    Finset.sum_eq_single i₀ (fun u _ hu => by simp [phaseNet_My, hu]) (by simp)]

lemma l2Scale_two (hi : i₀ ≠ i₁) {g : Fin 2 → ι → ℂ} (p q : Fin 2 → ℂ)
    (h : ∀ σ s, g σ s = if s = i₀ then p σ else if s = i₁ then q σ else 0) :
    l2Scale g = √(∑ σ, (‖p σ‖ ^ 2 + ‖q σ‖ ^ 2)) := by
  rw [l2Scale]
  congr 1
  refine Finset.sum_congr rfl fun σ _ => ?_
  rw [← Finset.sum_subset (Finset.subset_univ {i₀, i₁}) fun s _ hs => by
    simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hs
    simp [h, hs.1, hs.2], Finset.sum_pair hi]
  simp [h, hi.symm]

lemma norm_sq_inv_sqrt_two (hζ : ‖ζ‖ = 1) : ‖ζ * (√2 : ℂ)⁻¹‖ ^ 2 = 1 / 2 := by
  rw [norm_mul, hζ, one_mul, norm_inv, Complex.norm_real, inv_pow, Real.norm_eq_abs, sq_abs,
    Real.sq_sqrt (by norm_num)]
  norm_num

/-- If the updates are cells, so is the memory. -/
lemma memory_of_cell (hi : i₀ ≠ i₁) {v : ℕ → Fin 2} {t : ℕ} (ξ : Fin 2 → ℂ) (hξ : ∀ σ, ‖ξ σ‖ = 1)
    (h : ∀ σ, raw Φ l2Scale v t σ = cell i₀ (ξ σ)) :
    (Φ).memory l2Scale v t = cell i₀ (ξ (v t)) := by
  have h1 : l2Scale (raw Φ l2Scale v t) = 1 := by
    rw [l2Scale_two hi (fun σ => ξ σ * (√2 : ℂ)⁻¹) 0 fun σ s => by simp [h, cell], Fin.sum_univ_two,
      norm_sq_inv_sqrt_two (hξ 0), norm_sq_inv_sqrt_two (hξ 1)]
    norm_num
  simp [memory_eq, h1, h]

lemma raw_store_first (v : ℕ → Fin 2) {t : ℕ} (ht : t < 2 * m) (σ : Fin 2) :
    raw Φ l2Scale v t σ = cell i₀ (z ^ (σ : ℕ)) := by
  have hm : 0 < m := by omega
  have h1 : t < 2 * m * m := by nlinarith
  have hup : (Φ).up l2Scale v t = 0 := by rw [up, ite_eq_right (by omega)]
  funext s
  rw [phaseNet_raw_apply, hup]
  simp [phaseNet_Mx, phaseNet_My, phaseNet_bias, ht, h1.not_ge]

lemma raw_store (v : ℕ → Fin 2) {t : ℕ} (ht : 2 * m ≤ t) (ht' : t < 2 * m * m)
    (hup : (Φ).up l2Scale v t = cell i₀ ζ) (σ : Fin 2) :
    raw Φ l2Scale v t σ = cell i₀ (z ^ (2 ^ (t / (2 * m)) * (σ : ℕ)) * ζ) := by
  funext s
  rw [phaseNet_raw_apply, hup]
  by_cases hs : s = i₀ <;>
    simp [phaseNet_Mx, phaseNet_My, phaseNet_bias, cell, ht', ht'.not_ge, ht.not_gt, ht'.ne, hs]
  ring

lemma left_row (v : ℕ → Fin 2) {r : ℕ} (hr : 0 < r) (hr' : r < 2 * m) :
    (Φ).left l2Scale v (2 * m * m + r) = (Φ).memory l2Scale v (2 * m * m + r - 1) := by
  rw [left, Nat.mul_add_mod, Nat.mod_eq_of_lt hr', ite_eq_right hr.ne']

lemma raw_write_first (v : ℕ → Fin 2) (hm : 0 < m) (σ : Fin 2) :
    raw Φ l2Scale v (2 * m * m) σ = cell i₀ (z ^ (σ : ℕ)) := by
  have h0 : 2 * m * m ≠ 0 := by positivity
  have hl : (Φ).left l2Scale v (2 * m * m) = 0 := by
    rw [left, Nat.mul_mod_right, ite_eq_left rfl, ite_eq_right h0]
  funext s
  rw [phaseNet_raw_apply, hl]
  simp [phaseNet_Mx, phaseNet_My, phaseNet_bias, hm]

lemma raw_write (v : ℕ → Fin 2) {r : ℕ} (hr : 0 < r) (hr' : r < m)
    (hl : (Φ).left l2Scale v (2 * m * m + r) = cell i₀ ζ) (σ : Fin 2) :
    raw Φ l2Scale v (2 * m * m + r) σ = cell i₀ (z ^ (2 ^ r * (σ : ℕ)) * ζ) := by
  have h1 : ¬ 2 * m * m + r < 2 * m := by nlinarith
  funext s
  rw [phaseNet_raw_apply, hl]
  by_cases hs : s = i₀ <;>
    simp [phaseNet_Mx, phaseNet_My, phaseNet_bias, cell, hr', hr.ne', h1, hs]
  ring

/-- The comparison of the two phases. -/
lemma raw_compare (hi : i₀ ≠ i₁) (v : ℕ → Fin 2) {r : ℕ} (hm : 0 < m) (hr : m ≤ r)
    (hup : (Φ).up l2Scale v (2 * m * m + r) = cell i₀ ζ) (σ : Fin 2) (s : ι) :
    raw Φ l2Scale v (2 * m * m + r) σ s =
      if s = i₀ then ![(Φ).left l2Scale v (2 * m * m + r) i₀ - ζ * (√2 : ℂ)⁻¹,
        2 * (Φ).left l2Scale v (2 * m * m + r) i₀] σ
      else if s = i₁ then ![(Φ).left l2Scale v (2 * m * m + r) i₀ + ζ * (√2 : ℂ)⁻¹, 0] σ
      else 0 := by
  have h1 : ¬ 2 * m * m + r < 2 * m := by nlinarith
  have h2 : r ≠ 0 := by omega
  rw [phaseNet_raw_apply, hup]
  fin_cases σ <;> by_cases hs : s = i₀ <;> by_cases hs' : s = i₁ <;>
    simp [phaseNet_Mx, phaseNet_My, phaseNet_bias, cell, hr.not_gt, sub_eq_add_neg, h1, h2, hs, hs',
      hi, hi.symm]

/-- The memories before the comparisons are phases, for all spins. -/
lemma exists_memory_eq_cell (hi : i₀ ≠ i₁) (hm : 0 < m) (hz : ‖z‖ = 1) (v : ℕ → Fin 2) :
    ∀ t < 2 * m * m + m, ∃ ξ : Fin 2 → ℂ, (∀ σ, ‖ξ σ‖ = 1) ∧
      ∀ σ, raw Φ l2Scale v t σ = cell i₀ (ξ σ) := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    intro ht
    rcases lt_or_ge t (2 * m) with h1 | h1
    · exact ⟨_, fun σ => by simp [hz], raw_store_first v h1⟩
    rcases lt_or_ge t (2 * m * m) with h2 | h2
    · obtain ⟨ξ, hξ, h⟩ := ih (t - 1 - 2 * (t % (2 * m))) (by omega) (by omega)
      have hup : (Φ).up l2Scale v t = cell i₀ (ξ (v (t - 1 - 2 * (t % (2 * m))))) := by
        rw [up, ite_eq_left ⟨by omega, h1⟩, memory_of_cell hi ξ hξ h]
      exact ⟨fun σ => z ^ (2 ^ (t / (2 * m)) * (σ : ℕ)) * ξ (v (t - 1 - 2 * (t % (2 * m)))),
        fun σ => by simp [hz, hξ], raw_store v h1 h2 hup⟩
    obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le h2
    rcases Nat.eq_zero_or_pos r with rfl | hr
    · exact ⟨_, fun σ => by simp [hz], raw_write_first v hm⟩
    · obtain ⟨ξ, hξ, h⟩ := ih (2 * m * m + r - 1) (by omega) (by omega)
      have hl := left_row (z := z) (i₀ := i₀) (i₁ := i₁) v hr (show r < 2 * m by omega)
      rw [memory_of_cell hi ξ hξ h] at hl
      exact ⟨_, fun σ => by simp [hz, hξ], raw_write v hr (by omega) hl⟩

lemma exists_up_eq_cell (hi : i₀ ≠ i₁) (hz : ‖z‖ = 1) (v : ℕ → Fin 2) {r : ℕ}
    (hr : r < 2 * m) : ∃ ζ, ‖ζ‖ = 1 ∧ (Φ).up l2Scale v (2 * m * m + r) = cell i₀ ζ := by
  have hm : 0 < m := by omega
  have h1 : 2 * m ≤ 2 * m * m := by nlinarith
  obtain ⟨ξ, hξ, h⟩ := exists_memory_eq_cell (z := z) hi hm hz v (2 * m * m + r - 1 - 2 * r)
    (by omega)
  refine ⟨_, hξ (v (2 * m * m + r - 1 - 2 * r)), ?_⟩
  rw [up, ite_eq_left ⟨by omega, by omega⟩, Nat.mul_add_mod, Nat.mod_eq_of_lt hr,
    memory_of_cell hi ξ hξ h]

omit [Fintype ι] in
lemma phaseNet_η_pos (t : ℕ) (s : ι) : 0 < (Φ).η t s := by
  simp only [phaseNet]; split_ifs <;> norm_num

lemma phaseNet_weight_pos {v : ℕ → Fin 2} {t : ℕ} {σ : Fin 2} (h : raw Φ l2Scale v t σ ≠ 0) :
    0 < (Φ).weight l2Scale v t σ := by
  obtain ⟨s, hs⟩ := Function.ne_iff.1 h
  exact Finset.sum_pos' (fun s _ => mul_nonneg (phaseNet_η_pos _ _).le (by positivity))
    ⟨s, Finset.mem_univ _, mul_pos (phaseNet_η_pos _ _) (pow_pos (norm_pos_iff.2 hs) 2)⟩

omit [Fintype ι] in
lemma cell_ne_zero (hζ : ‖ζ‖ = 1) : cell i₀ ζ ≠ 0 := fun h => by
  have := congrFun h i₀
  have h0 : ζ ≠ 0 := norm_ne_zero_iff.1 (by simp [hζ])
  simp [cell, h0] at this

/-- The conditional probabilities are defined for all spins. -/
lemma phaseNet_sum_weight_ne_zero (hi : i₀ ≠ i₁) (hm : 0 < m) (hz : ‖z‖ = 1) (v : ℕ → Fin 2) :
    ∀ t < 2 * m * m + 2 * m, ∑ σ, (Φ).weight l2Scale v t σ ≠ 0 := by
  intro t ht
  have hw : ∀ σ, 0 ≤ (Φ).weight l2Scale v t σ :=
    weight_nonneg (fun t s => (phaseNet_η_pos t s).le) v t
  suffices h : raw Φ l2Scale v t 0 ≠ 0 by
    rw [Fin.sum_univ_two]
    exact (add_pos_of_pos_of_nonneg (phaseNet_weight_pos h) (hw 1)).ne'
  rcases lt_or_ge t (2 * m * m + m) with h1 | h1
  · obtain ⟨ξ, hξ, h⟩ := exists_memory_eq_cell (z := z) hi hm hz v t h1
    rw [h]; exact cell_ne_zero (hξ 0)
  · obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le (show 2 * m * m ≤ t by omega)
    obtain ⟨ζ, hζ, hup⟩ := exists_up_eq_cell (z := z) hi hz v (show r < 2 * m by omega)
    intro h0
    have e0 := congrFun h0 i₀
    have e1 := congrFun h0 i₁
    rw [raw_compare hi v hm (by omega) hup] at e0 e1
    simp only [ite_true, hi.symm, ite_false, Matrix.cons_val_zero, Pi.zero_apply] at e0 e1
    refine cell_ne_zero (i₀ := i₀) hζ (funext fun s => ?_)
    have : ζ * (√2 : ℂ)⁻¹ = 0 := by linear_combination (e1 - e0) / 2
    simp [cell, this]

/-- The number with the binary digits `a 0, …, a (k - 1)`. -/
def digits (a : ℕ → Fin 2) (k : ℕ) : ℕ := ∑ i ∈ Finset.range k, 2 ^ i * (a i : ℕ)

lemma digits_succ (a : ℕ → Fin 2) (k : ℕ) : digits a (k + 1) = digits a k + 2 ^ k * (a k : ℕ) :=
  Finset.sum_range_succ _ _

lemma digits_lt (a : ℕ → Fin 2) (k : ℕ) : digits a k < 2 ^ k := by
  induction k with
  | zero => simp [digits]
  | succ k ih =>
    have : 2 ^ k * (a k : ℕ) ≤ 2 ^ k * 1 := Nat.mul_le_mul_left _ (by omega)
    rw [digits_succ, pow_succ]; omega

lemma eq_of_digits_eq {a b : ℕ → Fin 2} : ∀ {k : ℕ}, digits a k = digits b k → ∀ i < k, a i = b i
  | 0, _, _, hi => absurd hi (Nat.not_lt_zero _)
  | k + 1, h, i, hi => by
    have ha := digits_lt a k
    have hb := digits_lt b k
    rw [digits_succ, digits_succ] at h
    have hk : a k = b k := by
      generalize a k = p at *
      generalize b k = q at *
      fin_cases p <;> fin_cases q <;> simp_all
      all_goals omega
    rcases (Nat.lt_succ_iff.1 hi).eq_or_lt with rfl | hi
    · exact hk
    · exact eq_of_digits_eq (by rw [hk] at h; omega) i hi

/-- The spins: the first `m` rows contain the digits `α` for the last `m` columns, and the next row
contains the digits `c` and then only `1`. -/
def digitConfig (m : ℕ) (α : ℕ → ℕ → Fin 2) (c : ℕ → Fin 2) (t : ℕ) : Fin 2 :=
  if t < 2 * m * m then α (snakeColumn (2 * m) t - m) (t / (2 * m))
  else if t < 2 * m * m + m then c (t - 2 * m * m) else 1

variable {α : ℕ → ℕ → Fin 2} {c : ℕ → Fin 2}

lemma memory_store (hi : i₀ ≠ i₁) (hm : 0 < m) (hz : ‖z‖ = 1) : ∀ t < 2 * m * m,
    (Φ).memory l2Scale (digitConfig m α c) t =
      cell i₀ (z ^ digits (α (snakeColumn (2 * m) t - m)) (t / (2 * m) + 1)) := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    intro ht
    have hv : digitConfig m α c t = α (snakeColumn (2 * m) t - m) (t / (2 * m)) := by
      simp [digitConfig, ht]
    rcases lt_or_ge t (2 * m) with h1 | h1
    · rw [memory_of_cell hi _ (fun σ => by simp [hz]) (raw_store_first _ h1), hv,
        Nat.div_eq_of_lt h1]
      simp [digits]
    · have hdiv : (t - 1 - 2 * (t % (2 * m))) / (2 * m) + 1 = t / (2 * m) := by
        have h2 := Nat.mod_lt t (show 0 < 2 * m by omega)
        have h3 := Nat.div_add_mod t (2 * m)
        have h4 : 0 < t / (2 * m) := Nat.div_pos h1 (by omega)
        obtain ⟨q, hq⟩ := Nat.exists_eq_succ_of_ne_zero h4.ne'
        rw [hq, Nat.succ_eq_add_one, mul_add, mul_one] at h3
        rw [show t - 1 - 2 * (t % (2 * m)) = 2 * m * q + (2 * m - 1 - t % (2 * m)) by omega,
          Nat.mul_add_div (by omega), Nat.div_eq_of_lt (by omega), hq, add_zero]
      have hup : (Φ).up l2Scale (digitConfig m α c) t =
          cell i₀ (z ^ digits (α (snakeColumn (2 * m) t - m)) (t / (2 * m))) := by
        rw [up, ite_eq_left ⟨by omega, h1⟩, ih _ (by omega) (by omega),
          snakeColumn_up (by omega) h1, hdiv]
      rw [memory_of_cell hi _ (fun σ => by simp [hz]) (raw_store _ h1 ht hup), hv, digits_succ,
        ← pow_add, add_comm]

lemma memory_write (hi : i₀ ≠ i₁) (hz : ‖z‖ = 1) : ∀ r < m,
    (Φ).memory l2Scale (digitConfig m α c) (2 * m * m + r) = cell i₀ (z ^ digits c (r + 1)) := by
  intro r hr
  have hm : 0 < m := by omega
  revert hr
  induction r with
  | zero =>
    intro _
    rw [add_zero, memory_of_cell hi _ (fun σ => by simp [hz]) (raw_write_first _ hm)]
    simp [digitConfig, digits, hm]
  | succ r ih =>
    intro hr
    have hl := left_row (z := z) (i₀ := i₀) (i₁ := i₁) (digitConfig m α c)
      (show 0 < r + 1 by omega) (show r + 1 < 2 * m by omega)
    rw [← add_assoc, Nat.add_sub_cancel, ih (by omega)] at hl
    rw [memory_of_cell hi _ (fun σ => by simp [hz]) (raw_write _ r.succ_pos hr hl),
      digits_succ c (r + 1), ← pow_add, add_comm (digits c (r + 1))]
    simp [digitConfig, hr]

lemma up_compare (hi : i₀ ≠ i₁) (he : Even m) (hz : ‖z‖ = 1) {j : ℕ} (hj : j < m) :
    (Φ).up l2Scale (digitConfig m α c) (2 * m * m + (m + j)) = cell i₀ (z ^ digits (α j) m) := by
  have hm : 0 < m := by omega
  have h1 : 2 * m ≤ 2 * m * m := by nlinarith
  have hdiv : (2 * m * m + (m + j) - 1 - 2 * (m + j)) / (2 * m) + 1 = m := by
    obtain ⟨q, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hm.ne'
    rw [Nat.succ_eq_add_one, Nat.add_right_cancel_iff, Nat.div_eq_iff (by omega)]
    rw [Nat.succ_eq_add_one] at hj
    have : 2 * (q + 1) * (q + 1) = q * (2 * (q + 1)) + 2 * (q + 1) := by ring
    omega
  have hmod : (2 * m * m + (m + j)) % (2 * m) = m + j := by
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
  have hcol := snakeColumn_up (L := 2 * m) (t := 2 * m * m + (m + j)) (by omega) (by omega)
  rw [snakeColumn_mul_add m (show m + j < 2 * m by omega), ite_eq_left he, hmod] at hcol
  rw [up, ite_eq_left ⟨by omega, by omega⟩, hmod, memory_store hi hm hz _ (by omega), hcol, hdiv,
    Nat.add_sub_cancel_left]

lemma left_compare (hi : i₀ ≠ i₁) (he : Even m) (hz : ‖z‖ = 1) : ∀ j < m,
    (Φ).left l2Scale (digitConfig m α c) (2 * m * m + (m + j)) = cell i₀ (z ^ digits c m) := by
  intro j hj
  have hm : 0 < m := by omega
  revert hj
  induction j with
  | zero =>
    intro _
    rw [left_row _ (by omega) (by omega),
      show 2 * m * m + (m + 0) - 1 = 2 * m * m + (m - 1) by omega,
      memory_write hi hz _ (by omega), Nat.sub_add_cancel hm]
  | succ j ih =>
    intro hj
    rw [left_row _ (by omega) (by omega),
      show 2 * m * m + (m + (j + 1)) - 1 = 2 * m * m + (m + j) by omega, memory_eq]
    have hraw := raw_compare hi (digitConfig m α c) hm (Nat.le_add_right m j)
      (up_compare hi he hz (z := z) (α := α) (c := c) (show j < m by omega))
    rw [ih (by omega)] at hraw
    have hp := norm_sq_inv_sqrt_two (show ‖z ^ digits c m‖ = 1 by simp [hz])
    have hq := norm_sq_inv_sqrt_two (show ‖z ^ digits (α j) m‖ = 1 by simp [hz])
    set p := z ^ digits c m * (√2 : ℂ)⁻¹ with hpdef
    set q := z ^ digits (α j) m * (√2 : ℂ)⁻¹
    have hcell : cell i₀ (z ^ digits c m) i₀ = p := by simp [cell, p]
    have hN : l2Scale (raw Φ l2Scale (digitConfig m α c) (2 * m * m + (m + j))) = 2 := by
      rw [l2Scale_two hi _ _ hraw, hcell, Fin.sum_univ_two]
      have h4 : √(4 : ℝ) = 2 := by
        rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
      rw [← h4]
      congr 1
      have := parallelogram_law_with_norm ℝ p q
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, norm_mul, norm_zero, Complex.norm_ofNat]
      nlinarith
    have hv : digitConfig m α c (2 * m * m + (m + j)) = 1 := by
      simp [digitConfig]
    rw [hN, hv]
    funext s
    rw [hraw, hcell]
    by_cases hs : s = i₀ <;> simp [cell, hs, p]

/-- **The comparison.** In the last row the conditional probability of `0` is larger than a quarter
of the one of `1` exactly if the two phases are different. -/
lemma compare_iff (hi : i₀ ≠ i₁) (he : Even m) (hz : IsPrimitiveRoot z (2 ^ m)) {j : ℕ}
    (hj : j < m) :
    1 / 4 * (Φ).condProb l2Scale (digitConfig m α c) (2 * m * m + (m + j)) 1 <
        (Φ).condProb l2Scale (digitConfig m α c) (2 * m * m + (m + j)) 0 ↔
      digits c m ≠ digits (α j) m := by
  have hm : 0 < m := by omega
  have hz1 : ‖z‖ = 1 := hz.norm'_eq_one (by positivity)
  have hraw := raw_compare hi (digitConfig m α c) hm (Nat.le_add_right m j)
    (up_compare hi he hz1 (z := z) (α := α) (c := c) hj)
  rw [left_compare hi he hz1 j hj] at hraw
  have hp := norm_sq_inv_sqrt_two (show ‖z ^ digits c m‖ = 1 by simp [hz1])
  have hq := norm_sq_inv_sqrt_two (show ‖z ^ digits (α j) m‖ = 1 by simp [hz1])
  have hpq : z ^ digits c m * (√2 : ℂ)⁻¹ = z ^ digits (α j) m * (√2 : ℂ)⁻¹ ↔
      digits c m = digits (α j) m := by
    rw [mul_left_inj' (by simp)]
    exact ⟨hz.pow_inj (digits_lt _ _) (digits_lt _ _), fun h => by rw [h]⟩
  set p := z ^ digits c m * (√2 : ℂ)⁻¹ with hpdef
  set q := z ^ digits (α j) m * (√2 : ℂ)⁻¹
  have hcell : cell i₀ (z ^ digits c m) i₀ = p := by simp [cell, p]
  have hw : ∀ σ (a b : ℂ), (∀ s, raw Φ l2Scale (digitConfig m α c) (2 * m * m + (m + j)) σ s =
      if s = i₀ then a else if s = i₁ then b else 0) →
      (Φ).weight l2Scale (digitConfig m α c) (2 * m * m + (m + j)) σ =
        ‖a‖ ^ 2 + 1 / 4 * ‖b‖ ^ 2 := by
    intro σ a b h
    rw [weight, ← Finset.sum_subset (Finset.subset_univ {i₀, i₁}) fun s _ hs => by
      simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hs
      simp [h, hs.1, hs.2], Finset.sum_pair hi]
    rw [h, h, ite_eq_left rfl, ite_eq_right hi.symm, ite_eq_left rfl,
      show ∀ t, (Φ).η t i₀ = 1 from fun _ => ite_eq_left rfl,
      show ∀ t, (Φ).η t i₁ = 1 / 4 from fun _ => ite_eq_right hi.symm, one_mul]
  have h0 := hw 0 _ _ (hraw 0)
  have h1 := hw 1 _ _ (hraw 1)
  simp only [hcell, Matrix.cons_val_zero, Matrix.cons_val_one, norm_mul, norm_zero,
    Complex.norm_ofNat] at h0 h1
  have hpar := parallelogram_law_with_norm ℝ p q
  have hs : 0 < ∑ σ, (Φ).weight l2Scale (digitConfig m α c) (2 * m * m + (m + j)) σ := by
    rw [Fin.sum_univ_two, h0, h1]
    nlinarith [sq_nonneg ‖p - q‖, sq_nonneg ‖p + q‖]
  rw [condProb, condProb, ← mul_div_assoc, div_lt_div_iff_of_pos_right hs, h0, h1, Ne, ← hpq,
    ← sub_eq_zero, ← norm_eq_zero]
  constructor
  · intro h h'
    rw [h'] at h hpar
    nlinarith
  · intro h
    have : 0 < ‖p - q‖ ^ 2 := by positivity
    nlinarith

/-- The configurations of the comparisons have a positive probability. -/
lemma prefixProb_digitConfig_ne_zero (hi : i₀ ≠ i₁) (hm : 0 < m) (he : Even m) (hz : ‖z‖ = 1) :
    ∀ t < 2 * m * m + 2 * m, (Φ).prefixProb l2Scale (digitConfig m α c) t ≠ 0 := by
  intro t ht
  refine Finset.prod_ne_zero_iff.2 fun l hl => ?_
  have hl : l < t := Finset.mem_range.1 hl
  refine div_ne_zero (phaseNet_weight_pos ?_).ne'
    (phaseNet_sum_weight_ne_zero hi hm hz _ l (by omega))
  rcases lt_or_ge l (2 * m * m + m) with h1 | h1
  · obtain ⟨ξ, hξ, h⟩ := exists_memory_eq_cell (z := z) hi hm hz (digitConfig m α c) l h1
    rw [h]; exact cell_ne_zero (hξ _)
  · obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le h1
    intro h0
    have hv : digitConfig m α c (2 * m * m + m + j) = 1 := by
      simp [digitConfig, add_assoc]
    have e := congrFun h0 i₀
    rw [hv, add_assoc, raw_compare hi _ hm (Nat.le_add_right m j)
      (up_compare hi he hz (show j < m by omega)),
      left_compare hi he hz j (by omega)] at e
    have hz0 : z ≠ 0 := norm_ne_zero_iff.1 (by simp [hz])
    simp [cell, hz0] at e

end phases

/-! ### The dimension of an equivalent 1D MPS-RNN -/

lemma pattern_bound {m χ : ℕ} (hm : 0 < m)
    (h : 2 ^ (m * m) ≤ (m * 2 ^ m * 6 ^ (2 * m) * (2 ^ (2 * m) * 2) + 2) ^ (2 * χ)) :
    m ≤ 24 * χ := by
  have h1 : m * 2 ^ m * 6 ^ (2 * m) * (2 ^ (2 * m) * 2) + 2 ≤ 2 ^ (12 * m) := by
    have h6 : 6 ^ (2 * m) ≤ 2 ^ (6 * m) :=
      (Nat.pow_le_pow_left (show 6 ≤ 2 ^ 3 by norm_num) _).trans (by rw [← pow_mul]; ring_nf; rfl)
    have hm' : m ≤ 2 ^ m := Nat.lt_two_pow_self.le
    calc _ ≤ 2 ^ m * 2 ^ m * 2 ^ (6 * m) * (2 ^ (2 * m) * 2) + 2 := by gcongr
      _ = 2 ^ (10 * m + 1) + 2 := by rw [← pow_add, ← pow_add, ← pow_succ, ← pow_add]; ring_nf
      _ ≤ 2 ^ (10 * m + 1) + 2 ^ (10 * m + 1) := by
        have : 2 ^ 1 ≤ 2 ^ (10 * m + 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
        omega
      _ = 2 ^ (10 * m + 2) := by ring
      _ ≤ _ := Nat.pow_le_pow_right (by norm_num) (by omega)
  have h2 := h.trans (Nat.pow_le_pow_left h1 (2 * χ))
  rw [← pow_mul] at h2
  have h3 := (Nat.pow_le_pow_iff_right (by norm_num)).1 h2
  refine Nat.le_of_mul_le_mul_left (h3.trans_eq ?_) hm
  ring

/-- **A 2D MPS-RNN whose 1D MPS-RNNs have a dimension proportional to the length of the rows.** Let
the memories have at least two coordinates and let `m` be even. There is a 2D MPS-RNN with
normalized memories on `m + 1` rows of length `2 m`, such that a 1D MPS-RNN with normalized memories
in `ℂ^χ'` for the same state has `χ' ≥ m / 24`. -/
theorem exists_twoDim_le_card {ι : Type*} [Fintype ι] [Nontrivial ι] {m : ℕ} (hm : 0 < m)
    (he : Even m) :
    ∃ net : TensorRNN (2 * m) ι, net.T = 0 ∧ (∀ t s, 0 < net.η t s) ∧
      ∀ (χ' : ℕ) (net' : TensorRNN (2 * m * m + 2 * m) (Fin χ')), (∀ t s, 0 ≤ net'.η t s) →
        (∀ v : Fin (2 * m * m + 2 * m) → Fin 2,
          net'.amplitude l2Scale (2 * m * m + 2 * m) (extend v) =
            net.amplitude l2Scale (2 * m * m + 2 * m) (extend v)) → m ≤ 24 * χ' := by
  classical
  obtain ⟨i₀, i₁, hi⟩ := exists_pair_ne ι
  obtain ⟨z, hz⟩ : ∃ z : ℂ, IsPrimitiveRoot z (2 ^ m) :=
    ⟨_, Complex.isPrimitiveRoot_exp _ (by positivity)⟩
  have hz1 : ‖z‖ = 1 := hz.norm'_eq_one (by positivity)
  have hsum := phaseNet_sum_weight_ne_zero hi hm hz1
  have hpre := fun α c => prefixProb_digitConfig_ne_zero (α := α) (c := c) hi hm he hz1
  obtain ⟨n, hn⟩ : ∃ n, n = 2 * m * m + 2 * m := ⟨_, rfl⟩
  rw [← hn] at hsum
  simp only [← hn] at hpre
  rw [← hn]
  refine ⟨phaseNet m z i₀ i₁, rfl, phaseNet_η_pos, fun χ' net' hη' h => ?_⟩
  have h2 : 2 * m ≤ 2 * m * m := by nlinarith
  have hη := fun t s => (phaseNet_η_pos (m := m) (z := z) (i₀ := i₀) (i₁ := i₁) t s).le
  have hamp : ∀ v, ‖net'.amplitude l2Scale n v‖ = ‖(phaseNet m z i₀ i₁).amplitude l2Scale n v‖ :=
    fun v => by rw [amplitude_congr net' _ (eq_extend v), amplitude_congr (phaseNet m z i₀ i₁) _
      (eq_extend v), h]
  let col : (Fin m → Fin m → Fin 2) → ℕ → ℕ → Fin 2 := fun a j =>
    if hj : j < m then extend (a ⟨j, hj⟩) else 0
  let x : (Fin m → Fin m → Fin 2) → Fin m × (Fin m → Fin 2) → ℕ → Fin 2 := fun a j =>
    digitConfig m (col a) (extend j.2)
  have hcond : ∀ a j, ∀ t < n, ∀ σ, net'.condProb l2Scale (x a j) t σ =
      (phaseNet m z i₀ i₁).condProb l2Scale (x a j) t σ := fun a j t ht σ =>
    condProb_eq hη hη' hsum hamp ht (hpre _ _ t ht) σ
  have key : ∀ a (j : Fin m × (Fin m → Fin 2)),
      1 / 4 * net'.condProb l2Scale (x a j) (2 * m * m - 1 + (m + j.1) + 1) 1 <
        net'.condProb l2Scale (x a j) (2 * m * m - 1 + (m + j.1) + 1) 0 ↔ j.2 ≠ a j.1 := by
    intro a j
    have hj := j.1.2
    rw [show 2 * m * m - 1 + (m + (j.1 : ℕ)) + 1 = 2 * m * m + (m + j.1) by omega,
      hcond a j _ (by omega), hcond a j _ (by omega), compare_iff hi he hz hj]
    refine not_congr ⟨fun h => funext fun i => ?_, fun h => ?_⟩
    · have := eq_of_digits_eq h i i.2
      simpa [col, extend_val] using this
    · simp [col, h]
  have := card_patterns_le (k := 2 * m * m - 1) hη' (1 / 4) x
    (fun j => digitConfig m 0 (extend j.2)) (fun j => m + j.1) (R := 2 * m)
    (fun j => by have := j.1.2; omega) (fun j => by have := j.1.2; omega)
    (fun a j j' t ht => by simp [x, digitConfig, show t < 2 * m * m by omega])
    (fun a j t ht => by simp [x, digitConfig, show ¬ t < 2 * m * m by omega])
    (fun a j t ht h0 => by
      have h1 := hcond a j t ht
      have h3 : ∑ σ, net'.condProb l2Scale (x a j) t σ = 1 := by
        simp only [h1]
        simp only [condProb, ← Finset.sum_div]
        exact div_self (hsum _ t ht)
      simp only [condProb, h0, div_zero, Finset.sum_const_zero, zero_ne_one] at h3)
    (fun a a' haa' => funext fun j => by
      have := (key a (j, a j)).symm.trans ((haa' (j, a j)).trans (key a' (j, a j)))
      simpa using this)
  refine pattern_bound hm ?_
  simpa [← pow_mul] using this

/-- **2D MPS-RNNs are more general than 1D MPS-RNNs, with normalized memories, for every `χ ≥ 2`.**
For `χ = 1` see `exists_twoDim_ne_oneRow`. -/
theorem exists_twoDim_ne_oneRow_l2Scale {χ : ℕ} (hχ : 2 ≤ χ) :
    ∃ (L n : ℕ) (net : TensorRNN L (Fin χ)), net.T = 0 ∧ (∀ t s, 0 < net.η t s) ∧
      ∀ net' : TensorRNN n (Fin χ), (∀ t s, 0 ≤ net'.η t s) →
        ∃ v : Fin n → Fin 2, net'.amplitude l2Scale n (extend v) ≠
          net.amplitude l2Scale n (extend v) := by
  have : Nontrivial (Fin χ) := Fin.nontrivial_iff_two_le.2 hχ
  obtain ⟨net, hT, hη, h⟩ := exists_twoDim_le_card (ι := Fin χ) (m := 24 * χ + 2) (by omega)
    ⟨12 * χ + 1, by ring⟩
  refine ⟨_, 2 * (24 * χ + 2) * (24 * χ + 2) + 2 * (24 * χ + 2), net, hT, hη, fun net' hη' => ?_⟩
  by_contra! h'
  have := h χ net' hη' h'
  omega

/-! ### 1D MPS-RNNs and MPS -/

section partialSums
variable {ι : Type*} [Fintype ι] [DecidableEq ι] {i₀ i₁ : ι} {n : ℕ} {ε : ℝ} {γ : ℕ → ℤ}

/-- A 1D network without vector term. Its memory is proportional to `1` in the coordinate `i₀` and
to the partial sum `1 + ∑ j ≤ t, v j * γ j` in the coordinate `i₁`. -/
def ratioNet (n : ℕ) (i₀ i₁ : ι) (ε : ℝ) (γ : ℕ → ℤ) : TensorRNN n ι where
  T := 0
  Mx := fun t σ s u => if s = i₀ then (if u = i₀ then 1 else 0) else if s = i₁ then
    (if u = i₀ then (σ : ℕ) * (γ t : ℂ) else if u = i₁ then 1 else 0) else 0
  My := 0
  bias := 0
  η := fun _ s => if s = i₁ then 1 else ε
  w := 0
  c := 0

/-- The partial sum at step `t`, if the spin at this step is `σ`. -/
def partialSum (γ : ℕ → ℤ) (v : ℕ → Fin 2) (t : ℕ) (σ : Fin 2) : ℤ :=
  1 + ∑ l ∈ Finset.range t, ((v l : ℕ) : ℤ) * γ l + (σ : ℕ) * γ t

lemma partialSum_self (v : ℕ → Fin 2) (t : ℕ) : partialSum γ v t (v t) =
    1 + ∑ l ∈ Finset.range (t + 1), ((v l : ℕ) : ℤ) * γ l := by
  rw [partialSum, Finset.sum_range_succ, add_assoc]

lemma ratioNet_raw (hi : i₀ ≠ i₁) (v : ℕ → Fin 2) : ∀ t < n, ∃ C : ℝ, 0 < C ∧ ∀ σ s,
    (ratioNet n i₀ i₁ ε γ).raw l2Scale v t σ s =
      C * if s = i₀ then 1 else if s = i₁ then (partialSum γ v t σ : ℂ) else 0 := by
  have step : ∀ t < n, ∀ (h : ι → ℂ), (ratioNet n i₀ i₁ ε γ).left l2Scale v t = h → ∀ σ s,
      (ratioNet n i₀ i₁ ε γ).raw l2Scale v t σ s = if s = i₀ then h i₀ else if s = i₁ then
        (σ : ℕ) * (γ t : ℂ) * h i₀ + h i₁ else 0 := by
    intro t ht h hh σ s
    have hup : (ratioNet n i₀ i₁ ε γ).up l2Scale v t = 0 := by rw [up, ite_eq_right (by omega)]
    rw [raw, update, hh, hup]
    simp only [Matrix.mulVec, dotProduct, ratioNet, Pi.zero_apply, zero_mul, Finset.sum_const_zero,
      zero_add, add_zero, mul_zero]
    split_ifs with h1 h2
    · simp
    · rw [← Finset.sum_subset (Finset.subset_univ {i₀, i₁}) fun u _ hu => by
        simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hu
        simp [hu.1, hu.2], Finset.sum_pair hi]
      simp [hi.symm]
    · simp
  intro t
  induction t with
  | zero =>
    intro ht
    refine ⟨1, one_pos, fun σ s => ?_⟩
    rw [step 0 ht 1 (by simp [left])]
    simp [partialSum, add_comm]
  | succ t ih =>
    intro ht
    obtain ⟨C, hC, h⟩ := ih (by omega)
    have hN : 0 < l2Scale ((ratioNet n i₀ i₁ ε γ).raw l2Scale v t) := l2Scale_pos fun h0 => by
      have := (h 0 i₀).symm.trans (congrFun (congrFun h0 0) i₀)
      simp [hC.ne'] at this
    refine ⟨C / l2Scale ((ratioNet n i₀ i₁ ε γ).raw l2Scale v t), by positivity, fun σ s => ?_⟩
    rw [step (t + 1) ht ((ratioNet n i₀ i₁ ε γ).memory l2Scale v t) (by
      rw [left, Nat.mod_eq_of_lt ht, ite_eq_right t.succ_ne_zero, Nat.add_sub_cancel]), memory_eq]
    simp only [h, ite_true, hi.symm, ite_false, partialSum_self]
    rw [partialSum]
    push_cast
    split_ifs <;> ring

/-- The modulus of the wave function of `ratioNet`. -/
noncomputable def ratioAmplitude (n : ℕ) (γ : ℕ → ℤ) (v : ℕ → Fin 2) (ε : ℝ) : ℝ :=
  ∏ t ∈ Finset.range n, √((ε + (partialSum γ v t (v t) : ℝ) ^ 2) /
    ∑ σ, (ε + (partialSum γ v t σ : ℝ) ^ 2))

lemma ratioNet_amplitude (hi : i₀ ≠ i₁) (v : ℕ → Fin 2) :
    (ratioNet n i₀ i₁ ε γ).amplitude l2Scale n v = (ratioAmplitude n γ v ε : ℂ) := by
  rw [amplitude, ratioAmplitude, Complex.ofReal_prod]
  refine Finset.prod_congr rfl fun t ht => ?_
  obtain ⟨C, hC, h⟩ := ratioNet_raw (ε := ε) (γ := γ) hi v t (Finset.mem_range.1 ht)
  have hw : ∀ σ, (ratioNet n i₀ i₁ ε γ).weight l2Scale v t σ =
      C ^ 2 * (ε + (partialSum γ v t σ : ℝ) ^ 2) := fun σ => by
    rw [weight, ← Finset.sum_subset (Finset.subset_univ {i₀, i₁}) fun s _ hs => by
      simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hs
      simp [h, hs.1, hs.2], Finset.sum_pair hi, h, h]
    have h1 : ‖(partialSum γ v t σ : ℂ)‖ ^ 2 = (partialSum γ v t σ : ℝ) ^ 2 := by
      rw [← Complex.ofReal_intCast, Complex.norm_real, Real.norm_eq_abs, sq_abs]
    simp only [ite_true, hi.symm, ite_false, norm_mul, mul_pow, h1, Complex.norm_real,
      Real.norm_eq_abs, sq_abs, norm_one, ratioNet, hi]
    ring
  have hp : (ratioNet n i₀ i₁ ε γ).phase l2Scale v t = 0 := by simp [phase, ratioNet]
  rw [hp, Complex.arg_zero]
  simp only [hw, ← Finset.mul_sum]
  rw [mul_div_mul_left _ _ (by positivity)]
  simp

/-- **1D MPS-RNNs are more general than MPS, with normalized memories, for every `χ ≥ 2`.** For
`χ = 1` see `exists_oneRow_ne_openMPS`. For `η = 0` in the first coordinate the wave function
vanishes where a partial sum vanishes, and it is not an MPS. This remains true for small positive
weights, because the MPS of bond dimension `χ` form a closed set. -/
theorem exists_oneRow_ne_openMPS_l2Scale {χ : ℕ} (hχ : 2 ≤ χ) :
    ∃ net : TensorRNN (2 * (χ + 1)) (Fin χ), net.T = 0 ∧ net.My = 0 ∧ (∀ t s, 0 < net.η t s) ∧
      ∀ mps : OpenMPS (2 * (χ + 1)) χ, ∃ v : Fin (2 * (χ + 1)) → Fin 2,
        net.amplitude l2Scale (2 * (χ + 1)) (extend v) ≠ mps.eval v := by
  let i₀ : Fin χ := ⟨0, by omega⟩
  let i₁ : Fin χ := ⟨1, by omega⟩
  have hi : i₀ ≠ i₁ := by simp [i₀, i₁]
  let γ := testWeights (χ + 1)
  let f := ratioAmplitude (2 * (χ + 1)) γ
  have hden : ∀ v, ∀ t < 2 * (χ + 1), 0 < ∑ σ, (0 + (partialSum γ v t σ : ℝ) ^ 2) := by
    intro v t _
    rw [Fin.sum_univ_two, zero_add, zero_add]
    by_cases h0 : partialSum γ v t 0 = 0
    · have h1 : partialSum γ v t 1 ≠ 0 := by
        rcases Nat.eq_zero_or_pos t with rfl | ht
        · simp [partialSum] at h0
        have h2 : partialSum γ v t 1 = partialSum γ v t 0 + γ t := by simp [partialSum]
        rw [h2, h0, zero_add]
        simp only [γ, testWeights]
        split_ifs
        · have : (2 : ℤ) ^ 2 ≤ 2 ^ (t + 1) := pow_le_pow_right₀ one_le_two (by omega)
          omega
        · simp
      have : (partialSum γ v t 1 : ℝ) ≠ 0 := Int.cast_ne_zero.2 h1
      positivity
    · have : (partialSum γ v t 0 : ℝ) ≠ 0 := Int.cast_ne_zero.2 h0
      positivity
  have hzero : ∀ v, (f v 0 : ℂ) = 0 ↔ ∃ t < 2 * (χ + 1), 1 + ∑ l ∈ Finset.range (t + 1),
      ((v l : ℕ) : ℤ) * γ l = 0 := fun v => by
    rw [Complex.ofReal_eq_zero, show f v 0 = ratioAmplitude (2 * (χ + 1)) γ v 0 from rfl,
      ratioAmplitude, Finset.prod_eq_zero_iff]
    simp only [Finset.mem_range]
    refine exists_congr fun t => and_congr_right fun ht => ?_
    rw [Real.sqrt_eq_zero (div_nonneg (by positivity) (hden v t ht).le), div_eq_zero_iff,
      or_iff_left (hden v t ht).ne', zero_add, sq_eq_zero_iff, Int.cast_eq_zero, partialSum_self]
  have hcont : ∀ v, ContinuousAt (fun ε => (f v ε : ℂ)) 0 := fun v => by
    refine Complex.continuous_ofReal.continuousAt.comp (tendsto_finsetProd _ fun t ht => ?_)
    refine (Real.continuous_sqrt.continuousAt.comp (ContinuousAt.div (by fun_prop) (by fun_prop)
      (hden v t (Finset.mem_range.1 ht)).ne'))
  have hdet : ContinuousAt (fun ε => (Matrix.of fun i j : Fin (χ + 1) =>
      (f (testSpins (χ + 1) i j) ε : ℂ)).det) 0 := by
    simp only [Matrix.det_apply]
    exact tendsto_finsetSum _ fun p _ => (tendsto_finsetProd _ fun i _ => hcont _).const_smul _
  have hne := hdet.eventually_ne (det_testSpins_ne_zero χ.succ_pos (fun v => (f v 0 : ℂ)) hzero)
  obtain ⟨ε, hε, hε0⟩ := ((hne.filter_mono nhdsWithin_le_nhds).and
    (self_mem_nhdsWithin (s := Set.Ioi (0 : ℝ)))).exists
  refine ⟨ratioNet _ i₀ i₁ ε γ, rfl, rfl, fun t s => ?_, fun mps => ?_⟩
  · have : 0 < ε := hε0
    simp only [ratioNet]; split_ifs <;> positivity
  by_contra! h
  refine hε ?_
  rw [← det_testSpins_eq_zero χ.lt_succ_self mps]
  congr 1
  ext i j
  rw [Matrix.of_apply, Matrix.of_apply, ← ratioNet_amplitude hi, amplitude_congr _ _ (eq_extend _),
    h]

end partialSums

end RigorousNN.Autoregressive.TensorRNN
