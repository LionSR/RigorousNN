/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.OpenMPSTensorRNN
import RigorousNN.Autoregressive.TensorRNNStrict

/-!
# Strict inclusions of MPS, MPS-RNNs and tensor-RNNs for every bond dimension

Wu, Rossi, Vicentini, and Carleo (2023, `arXiv:2206.12363`, [Wu2023]) state the strict inclusions

  `MPS ⊊ 1D MPS-RNN ⊊ 2D MPS-RNN ⊊ tensor-RNN`

for a fixed dimension `χ` of the memories. The source gives no proof. This file proves them for
every `χ ≥ 1`, for memories that are not normalized. The states are on a system whose size depends
on `χ`.

Without the tensor term the memory at a later site is an affine function of the memory at a cut, for
fixed spins between them. Suppose that the last spin of the configuration `(a i, b j)` can be `1`
exactly if `i = j`. Then the memories at the cut for the prefixes `a i` are affinely independent,
and there are at most `χ + 1` of them (`card_le_of_oneRow`). On a lattice with rows of length `L`, a
network that computes the scalar product of two rows gives `L - 1` such pairs, and a network that
tests whether two rows are equal gives `2 ^ (L - 1)` pairs. A 1D MPS-RNN allows `χ + 1` pairs and a
2D MPS-RNN allows `L χ + 1`.
-/

open scoped BigOperators Matrix

namespace RigorousNN.Autoregressive.TensorRNN

/-- If the matrix of the products `p i ⬝ q j` is triangular with a nonzero diagonal, the number of
vectors is at most the dimension. -/
lemma card_le_of_triangular {κ : Type*} [Fintype κ] {M : ℕ} (p q : Fin M → κ → ℂ)
    (h0 : ∀ i j, i < j → p i ⬝ᵥ q j = 0) (h1 : ∀ i, p i ⬝ᵥ q i ≠ 0) : M ≤ Fintype.card κ := by
  classical
  let P : Matrix (Fin M) κ ℂ := Matrix.of p
  let Q : Matrix (Fin M) κ ℂ := Matrix.of q
  have hdet : (P * Qᵀ).det ≠ 0 := by
    have ht : (P * Qᵀ).IsLowerTriangular := fun i j hij => h0 i j hij
    rw [Matrix.det_of_isLowerTriangular _ ht]
    exact Finset.prod_ne_zero_iff.2 fun i _ => h1 i
  have hr : (P * Qᵀ).rank = M := by
    rw [Matrix.rank_of_isUnit _ ((Matrix.isUnit_iff_isUnit_det _).2 hdet.isUnit), Fintype.card_fin]
  exact hr.symm.le.trans ((Matrix.rank_mul_le_left _ _).trans (Matrix.rank_le_card_width _))

section
variable {L : ℕ} {ι : Type*} [Fintype ι]

/-- The zeros of the wave function are the zeros of the weighted updates. -/
lemma amplitude_eq_zero_iff_of_nonneg (net : TensorRNN L ι) (hη : ∀ t s, 0 ≤ net.η t s)
    (N : (Fin 2 → ι → ℂ) → ℝ) (n : ℕ) (v : ℕ → Fin 2) : net.amplitude N n v = 0 ↔
      ∃ t < n, ∀ s, net.η t s = 0 ∨ net.raw N v t (v t) s = 0 := by
  have hw : ∀ t σ, 0 ≤ net.weight N v t σ := fun t σ =>
    Finset.sum_nonneg fun s _ => mul_nonneg (hη t s) (by positivity)
  rw [amplitude, Finset.prod_eq_zero_iff]
  simp only [Finset.mem_range]
  refine exists_congr fun t => and_congr_right fun _ => ?_
  rw [mul_eq_zero, or_iff_left (Complex.exp_ne_zero _), Complex.ofReal_eq_zero,
    Real.sqrt_eq_zero (div_nonneg (hw _ _) (Finset.sum_nonneg fun _ _ => hw _ _)), div_eq_zero_iff]
  have h : net.weight N v t (v t) = 0 ↔ ∀ s, net.η t s = 0 ∨ net.raw N v t (v t) s = 0 := by
    rw [weight, Finset.sum_eq_zero_iff_of_nonneg fun s _ => mul_nonneg (hη t s) (by positivity)]
    simp
  rw [← h, or_iff_left_of_imp fun h' =>
    (Finset.sum_eq_zero_iff_of_nonneg fun σ _ => hw t σ).1 h' _ (Finset.mem_univ _)]

/-- The wave function depends on the first `n` spins only. -/
lemma amplitude_congr (net : TensorRNN L ι) (N : (Fin 2 → ι → ℂ) → ℝ) {n : ℕ} {v v' : ℕ → Fin 2}
    (h : ∀ t < n, v t = v' t) : net.amplitude N n v = net.amplitude N n v' := by
  refine Finset.prod_congr rfl fun t ht => ?_
  have ht' := Finset.mem_range.1 ht
  have hr : net.raw N v t = net.raw N v' t := raw_congr net N t fun j hj => h j (hj.trans ht')
  have hm : net.memory N v t = net.memory N v' t := by rw [memory_eq, memory_eq, hr, h t ht']
  simp only [weight, phase, hr, hm, h t ht']

lemma eq_extend {n : ℕ} (v : ℕ → Fin 2) : ∀ t < n, v t = extend (fun i : Fin n => v i) t :=
  fun t ht => by simp [extend, ht]

lemma amplitude_eq_of_extend {L' n : ℕ} {net : TensorRNN L ι} {net' : TensorRNN L' ι}
    (h : ∀ v : Fin n → Fin 2, net'.amplitude noScale n (extend v) =
      net.amplitude noScale n (extend v)) (v : ℕ → Fin 2) :
    net'.amplitude noScale n v = net.amplitude noScale n v := by
  rw [amplitude_congr net' _ (eq_extend v), amplitude_congr net _ (eq_extend v), h]

/-- In one row, the updates are affine functions of the previous memory. -/
lemma raw_oneRow {n : ℕ} (net : TensorRNN n ι) (N : (Fin 2 → ι → ℂ) → ℝ) {t : ℕ} (h0 : 0 < t)
    (ht : t < n) (v : ℕ → Fin 2) (σ : Fin 2) :
    net.raw N v t σ = net.Mx t σ *ᵥ net.memory N v (t - 1) + net.bias t σ := by
  have hup : net.up N v t = 0 := by rw [up, ite_eq_right (by omega)]
  have hl : net.left N v t = net.memory N v (t - 1) := by
    rw [left, Nat.mod_eq_of_lt ht, ite_eq_right h0.ne']
  funext s
  rw [raw, update, hup, hl]
  simp

/-- In one row, the updates after a cut are affine functions of the memory at the cut. -/
lemma exists_raw_eq_affine {n : ℕ} (net : TensorRNN n ι) (k : ℕ) (b : ℕ → Fin 2) :
    ∀ t, k < t → t < n → ∃ (A : Fin 2 → Matrix ι ι ℂ) (u : Fin 2 → ι → ℂ), ∀ v : ℕ → Fin 2,
      (∀ j, k < j → j < t → v j = b j) →
        ∀ σ, net.raw noScale v t σ = A σ *ᵥ net.memory noScale v k + u σ := by
  have step := fun t h0 ht v σ => raw_oneRow net noScale (t := t) h0 ht v σ
  intro t hkt
  induction t, hkt using Nat.le_induction with
  | base =>
    exact fun ht => ⟨net.Mx (k + 1), net.bias (k + 1), fun v _ σ => step _ k.succ_pos ht v σ⟩
  | succ t hkt ih =>
    intro ht
    obtain ⟨A, u, h⟩ := ih (by omega)
    refine ⟨fun σ => net.Mx (t + 1) σ * A (b t), fun σ => net.Mx (t + 1) σ *ᵥ u (b t) +
      net.bias (t + 1) σ, fun v hv σ => ?_⟩
    have hm : net.memory noScale v t = A (b t) *ᵥ net.memory noScale v k + u (b t) := by
      rw [← h v (fun j h1 h2 => hv j h1 (by omega)), ← hv t hkt (by omega), memory_eq]
      simp [noScale]
    refine (step _ t.succ_pos ht v σ).trans ?_
    rw [Nat.succ_eq_add_one, Nat.add_sub_cancel, hm, Matrix.mulVec_add, Matrix.mulVec_mulVec,
      add_assoc]

/-- **The number of pairs that a memory can tell apart.** Let `x i j` be configurations of `m + 1`
spins. The first `k + 1` spins depend on `i`, the following ones on `j`, and the last one is `0`.
If the wave function of a 1D MPS-RNN is not zero on `x i j`, and with the last spin `1` it is zero
exactly for `i ≠ j`, then the number of pairs is at most `χ + 1`. -/
theorem card_le_of_oneRow {m k M : ℕ} (hk : k < m) (net : TensorRNN (m + 1) ι)
    (hη : ∀ t s, 0 ≤ net.η t s) (x : Fin M → Fin M → ℕ → Fin 2)
    (hpre : ∀ i j j', ∀ t ≤ k, x i j t = x i j' t) (hsuf : ∀ i i' j t, k < t → x i j t = x i' j t)
    (h0 : ∀ i j, net.amplitude noScale (m + 1) (Function.update (x i j) m 0) ≠ 0)
    (h1 : ∀ i j, net.amplitude noScale (m + 1) (Function.update (x i j) m 1) = 0 ↔ i ≠ j) :
    M ≤ Fintype.card ι + 1 := by
  classical
  have hraw : ∀ i j σ, ∀ t ≤ m, net.raw noScale (Function.update (x i j) m σ) t =
      net.raw noScale (x i j) t := fun i j σ t ht => raw_congr net _ t fun l hl =>
    Function.update_of_ne (by omega) _ _
  -- Only the last factor can vanish.
  have hlast : ∀ i j, (∀ s, net.η m s = 0 ∨ net.raw noScale (x i j) m 1 s = 0) ↔ i ≠ j := by
    intro i j
    rw [← h1 i j, amplitude_eq_zero_iff_of_nonneg net hη]
    constructor
    · intro h
      exact ⟨m, m.lt_succ_self, by simpa [hraw i j 1 m le_rfl] using h⟩
    · rintro ⟨t, ht, h⟩
      rcases (Nat.lt_succ_iff.1 ht).eq_or_lt with rfl | htm
      · simpa [hraw i j 1 t le_rfl] using h
      · refine absurd ((amplitude_eq_zero_iff_of_nonneg net hη _ _ _).2 ⟨t, ht, fun s => ?_⟩)
          (h0 i j)
        rw [hraw i j 0 t htm.le, Function.update_of_ne htm.ne]
        have := h s
        rwa [hraw i j 1 t htm.le, Function.update_of_ne htm.ne] at this
  have hs : ∀ j, ∃ s, net.η m s ≠ 0 ∧ net.raw noScale (x j j) m 1 s ≠ 0 := fun j => by
    have := (hlast j j).not.2 (by simp)
    push Not at this
    exact this
  choose s hs1 hs2 using hs
  choose A u hA using fun j => exists_raw_eq_affine net k (x j j) m hk m.lt_succ_self
  have hmem : ∀ i j, net.memory noScale (x i j) k = net.memory noScale (x i i) k := fun i j => by
    rw [memory_eq, memory_eq, raw_congr net noScale k fun t ht => hpre i j i t ht.le,
      hpre i j i k le_rfl]
  have hr : ∀ i j, net.raw noScale (x i j) m 1 (s j) =
      Sum.elim (net.memory noScale (x i i) k) (fun _ : Unit => 1) ⬝ᵥ
        Sum.elim (A j 1 (s j)) fun _ => u j 1 (s j) := fun i j => by
    rw [hA j (x i j) (fun t h1 _ => hsuf i j j t h1), hmem i j]
    simp [Matrix.mulVec, dotProduct, mul_comm]
  have := card_le_of_triangular
    (fun i => Sum.elim (net.memory noScale (x i i) k) fun _ : Unit => 1)
    (fun j => Sum.elim (A j 1 (s j)) fun _ => u j 1 (s j))
    (fun i j hij => by
      rw [← hr]
      exact ((hlast i j).2 hij.ne (s j)).resolve_left (hs1 j))
    fun i => by rw [← hr]; exact hs2 i
  simpa using this

/-- The same bound for a 2D MPS-RNN with rows of length `L`, with `L χ + 1` pairs. -/
theorem card_le_of_twoDim {m k M : ℕ} (hk : k < m) (hL : 0 < L)
    (net : TensorRNN L ι) (hT : net.T = 0) (hη : ∀ t s, 0 ≤ net.η t s)
    (x : Fin M → Fin M → ℕ → Fin 2)
    (hpre : ∀ i j j', ∀ t ≤ k, x i j t = x i j' t) (hsuf : ∀ i i' j t, k < t → x i j t = x i' j t)
    (h0 : ∀ i j, net.amplitude noScale (m + 1) (Function.update (x i j) m 0) ≠ 0)
    (h1 : ∀ i j, net.amplitude noScale (m + 1) (Function.update (x i j) m 1) = 0 ↔ i ≠ j) :
    M ≤ L * Fintype.card ι + 1 := by
  classical
  have := card_le_of_oneRow hk (net.toOneRow (m + 1)) (fun t s => by
      rw [toOneRow_η]; split_ifs; exacts [hη _ _, le_rfl]) x hpre hsuf
    (fun i j => by rw [toOneRow_amplitude net hT hL]; exact h0 i j)
    fun i j => by rw [toOneRow_amplitude net hT hL]; exact h1 i j
  simpa using this

/-! ### Networks with one number as memory -/

variable [DecidableEq ι]

/-- A network that uses one coordinate `i₀` of the memory and writes the same number in all
coordinates. -/
def scalarNet (L : ℕ) (i₀ : ι) (T Mx My β : ℕ → Fin 2 → ℂ) : TensorRNN L ι where
  T t σ _ i j := if i = i₀ ∧ j = i₀ then T t σ else 0
  Mx t σ _ i := if i = i₀ then Mx t σ else 0
  My t σ _ i := if i = i₀ then My t σ else 0
  bias t σ _ := β t σ
  η _ _ := 1
  w := 0
  c _ _ := 1

lemma scalarNet_raw (i₀ : ι) (T Mx My β : ℕ → Fin 2 → ℂ) (N : (Fin 2 → ι → ℂ) → ℝ)
    (v : ℕ → Fin 2) (t : ℕ) (σ : Fin 2) (s : ι) :
    (scalarNet L i₀ T Mx My β).raw N v t σ s =
      T t σ * (scalarNet L i₀ T Mx My β).left N v t i₀ * (scalarNet L i₀ T Mx My β).up N v t i₀ +
        Mx t σ * (scalarNet L i₀ T Mx My β).left N v t i₀ +
          My t σ * (scalarNet L i₀ T Mx My β).up N v t i₀ + β t σ := by
  rw [raw, update]
  simp [scalarNet, Matrix.mulVec, dotProduct, ite_and]

lemma scalarNet_amplitude_eq_zero_iff (i₀ : ι) (T Mx My β : ℕ → Fin 2 → ℂ) (n : ℕ)
    (v : ℕ → Fin 2) : (scalarNet L i₀ T Mx My β).amplitude noScale n v = 0 ↔
      ∃ t < n, (scalarNet L i₀ T Mx My β).memory noScale v t i₀ = 0 := by
  rw [amplitude_eq_zero_iff_of_nonneg _ fun _ _ => zero_le_one]
  refine exists_congr fun t => and_congr_right fun _ => ?_
  have h1 : ∀ t s, (scalarNet L i₀ T Mx My β).η t s = 1 := fun _ _ => rfl
  simp only [h1, one_ne_zero, false_or, memory_eq, noScale, Complex.ofReal_one, div_one]
  exact ⟨fun h => h i₀, fun h s => by rw [scalarNet_raw] at h ⊢; exact h⟩

/-- A network on two rows of length `L`. The memory is `1 + v` in the first row. In the second row
it starts from `y₀` and is updated by `T p u + M p + U u + b`, with `p` the previous memory and `u`
the one above. At the last site the update for the spin `1` is `p - 1`. -/
noncomputable def rowNet (L : ℕ) (i₀ : ι) (y₀ : ℂ) (T M U b : Fin 2 → ℂ) : TensorRNN L ι :=
  scalarNet L i₀
    (fun t σ => if t ≤ L ∨ t + 1 = 2 * L then 0 else T σ)
    (fun t σ => if t ≤ L then 0 else if t + 1 = 2 * L then (σ : ℕ) else M σ)
    (fun t σ => if t < L ∨ t + 1 = 2 * L then 0 else if t = L then T σ * y₀ + U σ else U σ)
    (fun t σ => if t < L then 1 + (σ : ℕ) else if t + 1 = 2 * L then (if σ = 0 then 1 else -1) else
      if t = L then M σ * y₀ + b σ else b σ)

lemma rowNet_amplitude_eq_zero_iff (hL : 2 ≤ L) (i₀ : ι) {y₀ : ℂ} {T M U b : Fin 2 → ℂ}
    (v : ℕ → Fin 2) (y : ℕ → ℂ) (hy0 : y 0 = y₀)
    (hy : ∀ r, r + 1 < L → y (r + 1) = T (v (L + r)) * y r * (1 + (v (L - 1 - r) : ℕ)) +
      M (v (L + r)) * y r + U (v (L + r)) * (1 + (v (L - 1 - r) : ℕ)) + b (v (L + r)))
    (hne : ∀ r, r + 1 < L → y (r + 1) ≠ 0) :
    (rowNet L i₀ y₀ T M U b).amplitude noScale (2 * L) v = 0 ↔
      v (2 * L - 1) = 1 ∧ y (L - 1) = 1 := by
  set net := rowNet L i₀ y₀ T M U b with hnet
  have hm : ∀ t, net.memory noScale v t i₀ = net.raw noScale v t (v t) i₀ := fun t => by
    simp [memory_eq, noScale]
  have m0 : ∀ t < L, net.memory noScale v t i₀ = 1 + (v t : ℕ) := fun t ht => by
    rw [hm, hnet, rowNet, scalarNet_raw]
    simp [ht, ht.le]
  have hup : ∀ r < L, net.up noScale v (L + r) i₀ = 1 + (v (L - 1 - r) : ℕ) := fun r hr => by
    rw [up, ite_eq_left (by omega), Nat.add_mod_left, Nat.mod_eq_of_lt hr,
      show L + r - 1 - 2 * r = L - 1 - r by omega, m0 _ (by omega)]
  have hleft : ∀ r, r + 1 < L → net.left noScale v (L + (r + 1)) =
      net.memory noScale v (L + r) := fun r hr => by
    rw [left, Nat.add_mod_left, Nat.mod_eq_of_lt hr, ite_eq_right r.succ_ne_zero]
    rfl
  have m1 : ∀ r, r + 1 < L → net.memory noScale v (L + r) i₀ = y (r + 1) := by
    intro r
    induction r with
    | zero =>
      intro hr
      have hu := hup 0 (by omega)
      have e := hy 0 hr
      simp only [add_zero, Nat.sub_zero] at hu e ⊢
      rw [hm, hnet, rowNet, scalarNet_raw, ← rowNet, ← hnet, hu, e, hy0]
      simp [show L + 1 ≠ 2 * L by omega]
      ring
    | succ r ih =>
      intro hr
      rw [hm, hnet, rowNet, scalarNet_raw, ← rowNet, ← hnet, hup _ (by omega),
        hleft r (by omega), ih (by omega), hy _ hr]
      simp [show L + (r + 1) + 1 ≠ 2 * L by omega]
  have m2 : net.memory noScale v (2 * L - 1) i₀ =
      if v (2 * L - 1) = 0 then 1 else y (L - 1) - 1 := by
    have hl := hleft (L - 2) (by omega)
    rw [show L + (L - 2 + 1) = 2 * L - 1 by omega] at hl
    rw [hm, hnet, rowNet, scalarNet_raw, ← rowNet, ← hnet, hl, m1 _ (by omega),
      show L - 2 + 1 = L - 1 by omega]
    generalize v (2 * L - 1) = σ
    have h1 : ¬ 2 * L - 1 ≤ L := by omega
    have h2 : 2 * L - 1 + 1 = 2 * L := by omega
    have h3 : ¬ 2 * L - 1 < L := by omega
    fin_cases σ <;> simp [h1, h2, h3, sub_eq_add_neg]
  rw [hnet, rowNet, scalarNet_amplitude_eq_zero_iff, ← rowNet, ← hnet]
  constructor
  · rintro ⟨t, ht, h⟩
    rcases lt_or_ge t L with h1 | h1
    · rw [m0 t h1] at h
      exact absurd h (by norm_cast; omega)
    · obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le h1
      rcases lt_or_ge (r + 1) L with h2 | h2
      · exact absurd ((m1 r h2).symm.trans h) (hne r h2)
      · rw [show L + r = 2 * L - 1 by omega, m2] at h
        split_ifs at h with h3
        · exact absurd h one_ne_zero
        · exact ⟨by omega, sub_eq_zero.1 h⟩
  · rintro ⟨h1, h2⟩
    exact ⟨2 * L - 1, by omega, by rw [m2, h1, h2]; simp⟩

/-- The configuration with the first row `a`, read backwards, and the second row `b`. -/
def twoRows (L : ℕ) (a b : ℕ → Fin 2) (t : ℕ) : Fin 2 :=
  if t < L then a (L - 1 - t) else b (t - L)

/-- The scalar product of two rows: the last spin `1` has the amplitude `∑ r < L - 1, a r * b r`. -/
noncomputable def dotNet (L : ℕ) (i₀ : ι) : TensorRNN L ι :=
  rowNet L i₀ 1 0 1 (fun σ => (σ : ℕ)) fun σ => -(σ : ℕ)

/-- The comparison of two rows: the last spin `1` is possible if `a r = b r` for `r < L - 1`. -/
noncomputable def eqNet (L : ℕ) (i₀ : ι) : TensorRNN L ι :=
  rowNet L i₀ 2 (fun σ => if σ = 1 then 1 else -1) (fun σ => if σ = 1 then -1 else 2)
    (fun σ => if σ = 1 then -1 else 1) fun σ => if σ = 1 then 2 else -1

lemma twoRows_update (hL : 2 ≤ L) (a b : ℕ → Fin 2) (σ : Fin 2) :
    (∀ r, r + 1 < L → Function.update (twoRows L a b) (2 * L - 1) σ (L + r) = b r) ∧
      ∀ r, r + 1 < L → Function.update (twoRows L a b) (2 * L - 1) σ (L - 1 - r) = a r := by
  constructor <;> intro r hr
  · rw [Function.update_of_ne (by omega), twoRows, ite_eq_right (by omega), Nat.add_sub_cancel_left]
  · rw [Function.update_of_ne (by omega), twoRows, ite_eq_left (by omega),
      show L - 1 - (L - 1 - r) = r by omega]

lemma dotNet_amplitude_eq_zero_iff (hL : 2 ≤ L) (i₀ : ι) (a b : ℕ → Fin 2) (σ : Fin 2) :
    (dotNet L i₀).amplitude noScale (2 * L) (Function.update (twoRows L a b) (2 * L - 1) σ) = 0 ↔
      σ = 1 ∧ ∑ r ∈ Finset.range (L - 1), (b r : ℕ) * (a r : ℕ) = 0 := by
  obtain ⟨hb, ha⟩ := twoRows_update hL a b σ
  rw [dotNet, rowNet_amplitude_eq_zero_iff hL i₀ _
    (fun r => ((1 + ∑ r ∈ Finset.range r, (b r : ℕ) * (a r : ℕ) : ℕ) : ℂ)) (by simp)
    (fun r hr => ?_) fun r _ => ?_, Function.update_self]
  · refine and_congr_right fun _ => ?_
    norm_cast
    omega
  · rw [hb r hr, ha r hr, Finset.sum_range_succ]
    simp only [Pi.zero_apply, Pi.one_apply]
    push_cast
    ring
  · norm_cast
    omega

lemma eqNet_amplitude_eq_zero_iff (hL : 2 ≤ L) (i₀ : ι) (a b : ℕ → Fin 2) (σ : Fin 2) :
    (eqNet L i₀).amplitude noScale (2 * L) (Function.update (twoRows L a b) (2 * L - 1) σ) = 0 ↔
      σ = 1 ∧ ¬ ∀ r < L - 1, b r = a r := by
  obtain ⟨hb, ha⟩ := twoRows_update hL a b σ
  rw [eqNet, rowNet_amplitude_eq_zero_iff hL i₀ _
    (fun r => ((1 + ∏ r ∈ Finset.range r, (if b r = a r then 1 else 0) : ℕ) : ℂ))
    (by norm_num) (fun r hr => ?_) fun r _ => ?_, Function.update_self]
  · refine and_congr_right fun _ => ?_
    norm_cast
    rw [Nat.add_eq_left, Finset.prod_eq_zero_iff]
    push Not
    simp
  · rw [hb r hr, ha r hr, Finset.prod_range_succ]
    generalize ∏ r ∈ Finset.range r, (if b r = a r then 1 else 0) = q
    generalize a r = x
    generalize b r = z
    fin_cases x <;> fin_cases z <;> simp <;> ring
  · norm_cast
    omega

end

/-! ### The strict inclusions -/

/-- **2D MPS-RNNs are more general than 1D MPS-RNNs, for every `χ`.** On two rows of length `χ + 3`
there is a state that is a 2D MPS-RNN with memories in `ℂ^χ` and not a 1D MPS-RNN with memories in
`ℂ^χ`. The memories are not normalized. -/
theorem exists_twoDim_ne_oneRow_of_dim {χ : ℕ} (hχ : 0 < χ) :
    ∃ net : TensorRNN (χ + 3) (Fin χ), net.T = 0 ∧ (∀ t s, 0 < net.η t s) ∧
      ∀ net' : TensorRNN (2 * (χ + 3)) (Fin χ), (∀ t s, 0 ≤ net'.η t s) →
        ∃ v : Fin (2 * (χ + 3)) → Fin 2, net'.amplitude noScale (2 * (χ + 3)) (extend v) ≠
          net.amplitude noScale (2 * (χ + 3)) (extend v) := by
  refine ⟨dotNet (χ + 3) ⟨0, hχ⟩, ?_, fun _ _ => one_pos, fun net' hη => ?_⟩
  · funext t σ s i j
    simp [dotNet, rowNet, scalarNet]
  by_contra! h
  have h' := fun v => (congrArg (fun n => net'.amplitude noScale n v)
    (show 2 * (χ + 3) - 1 + 1 = 2 * (χ + 3) by omega)).trans (amplitude_eq_of_extend h v)
  let e : ℕ → ℕ → Fin 2 := fun i r => if r = i then 1 else 0
  have := card_le_of_oneRow (M := χ + 2) (m := 2 * (χ + 3) - 1) (k := χ + 2) (by omega) net' hη
    (fun i j => twoRows (χ + 3) (e i) (e j))
    (fun i j j' t ht => by simp [twoRows, show t < χ + 3 by omega])
    (fun i i' j t ht => by simp [twoRows, show ¬ t < χ + 3 by omega])
    (fun i j => by
      rw [h', Ne,
        dotNet_amplitude_eq_zero_iff (by omega)]
      simp)
    fun i j => by
      rw [h',
        dotNet_amplitude_eq_zero_iff (by omega)]
      simp only [true_and, Finset.sum_eq_zero_iff, Finset.mem_range]
      constructor
      · rintro h rfl
        simpa [e] using h i (by omega)
      · intro hij r _
        have : ¬ (r = j ∧ r = i) := fun h => hij (Fin.ext (h.2.symm.trans h.1))
        by_cases h1 : r = i <;> by_cases h2 : r = j <;> simp_all [e]
  simp at this

/-- **Tensor-RNNs are more general than 2D MPS-RNNs, for every `χ`.** On two rows of length `χ + 4`
there is a state that is a tensor-RNN with memories in `ℂ^χ` and not a 2D MPS-RNN with memories in
`ℂ^χ`. The memories are not normalized. -/
theorem exists_tensorRNN_ne_twoDim_of_dim {χ : ℕ} (hχ : 0 < χ) :
    ∃ net : TensorRNN (χ + 4) (Fin χ), (∀ t s, 0 < net.η t s) ∧
      ∀ net' : TensorRNN (χ + 4) (Fin χ), net'.T = 0 → (∀ t s, 0 ≤ net'.η t s) →
        ∃ v : Fin (2 * (χ + 4)) → Fin 2, net'.amplitude noScale (2 * (χ + 4)) (extend v) ≠
          net.amplitude noScale (2 * (χ + 4)) (extend v) := by
  refine ⟨eqNet (χ + 4) ⟨0, hχ⟩, fun _ _ => one_pos, fun net' hT hη => ?_⟩
  by_contra! h
  have h' := fun v => (congrArg (fun n => net'.amplitude noScale n v)
    (show 2 * (χ + 4) - 1 + 1 = 2 * (χ + 4) by omega)).trans (amplitude_eq_of_extend h v)
  let e : Fin (2 ^ (χ + 3)) → ℕ → Fin 2 := fun i => extend (finFunctionFinEquiv.symm i)
  have he : ∀ i j, (∀ r < χ + 3, e j r = e i r) ↔ i = j := fun i j => by
    refine ⟨fun h => finFunctionFinEquiv.symm.injective (funext fun r => ?_),
      fun h _ _ => by rw [h]⟩
    rw [← extend_val (finFunctionFinEquiv.symm i) r, ← extend_val (finFunctionFinEquiv.symm j) r]
    exact (h r r.2).symm
  have := card_le_of_twoDim (M := 2 ^ (χ + 3)) (m := 2 * (χ + 4) - 1) (k := χ + 3) (by omega)
    (by omega) net' hT hη (fun i j => twoRows (χ + 4) (e i) (e j))
    (fun i j j' t ht => by simp [twoRows, show t < χ + 4 by omega])
    (fun i i' j t ht => by simp [twoRows, show ¬ t < χ + 4 by omega])
    (fun i j => by
      rw [h', Ne,
        eqNet_amplitude_eq_zero_iff (by omega)]
      simp)
    fun i j => by
      rw [h',
        eqNet_amplitude_eq_zero_iff (by omega), show χ + 4 - 1 = χ + 3 by omega, he]
      simp
  rw [Fintype.card_fin] at this
  have key : ∀ n : ℕ, (n + 4) * n + 1 < 2 ^ (n + 3) := fun n => by
    induction n with
    | zero => norm_num
    | succ n ih =>
      have : 2 * n + 5 ≤ 2 ^ (n + 3) := by
        clear ih
        induction n with
        | zero => norm_num
        | succ n ih => rw [show n + 1 + 3 = n + 3 + 1 by ring, pow_succ]; omega
      rw [show n + 1 + 3 = n + 3 + 1 by ring, pow_succ]
      nlinarith
  exact absurd this (not_le.2 (key χ))

/-- A 1D network whose memory is the partial sum `1 + ∑ j ≤ t, v j * γ j`. -/
noncomputable def sumNet (n : ℕ) {χ : ℕ} (i₀ : Fin χ) (γ : ℕ → ℤ) : TensorRNN n (Fin χ) :=
  scalarNet n i₀ 0 1 0 fun t σ => (σ : ℕ) * γ t

lemma sumNet_amplitude_eq_zero_iff {n χ : ℕ} (i₀ : Fin χ) (γ : ℕ → ℤ) (v : ℕ → Fin 2) :
    (sumNet n i₀ γ).amplitude noScale n v = 0 ↔
      ∃ t < n, 1 + ∑ j ∈ Finset.range (t + 1), ((v j : ℕ) : ℤ) * γ j = 0 := by
  rw [sumNet, scalarNet_amplitude_eq_zero_iff, ← sumNet]
  refine exists_congr fun t => and_congr_right fun ht => ?_
  suffices h : (sumNet n i₀ γ).memory noScale v t i₀ =
      ((1 + ∑ j ∈ Finset.range (t + 1), ((v j : ℕ) : ℤ) * γ j : ℤ) : ℂ) by
    rw [h]; norm_cast
  have hm : ∀ t, (sumNet n i₀ γ).memory noScale v t i₀ =
      (sumNet n i₀ γ).left noScale v t i₀ + (v t : ℕ) * γ t := fun t => by
    rw [memory_eq, sumNet]
    simp only [scalarNet_raw]
    simp [noScale]
  induction t with
  | zero => rw [hm]; simp [left]
  | succ t ih =>
    rw [hm, left, Nat.mod_eq_of_lt ht, ite_eq_right t.succ_ne_zero, Nat.add_sub_cancel,
      ih (by omega), Finset.sum_range_succ _ (t + 1)]
    push_cast
    ring

/-- For fixed spins after a cut, the contraction of an MPS is linear in the contraction of the sites
before the cut. -/
lemma exists_prefixState_eq {n D : ℕ} (mps : OpenMPS n D) (k : ℕ) (b : ℕ → Fin 2) (l : ℕ) :
    ∃ P : Matrix (Fin D) (Fin D) ℂ, ∀ v : ℕ → Fin 2, (∀ t, k ≤ t → v t = b t) →
      prefixState mps v (k + l) = prefixState mps v k ᵥ* P := by
  induction l with
  | zero => exact ⟨1, fun v _ => by simp⟩
  | succ l ih =>
    obtain ⟨P, hP⟩ := ih
    refine ⟨P * siteMatrix mps (k + l) (b (k + l)), fun v hv => ?_⟩
    rw [← add_assoc, prefixState, hP v hv, hv _ (by omega), Matrix.vecMul_vecMul]

/-- The weights of the partial sums for the comparison with MPS. -/
def testWeights (m : ℕ) (t : ℕ) : ℤ := if t < m then 2 ^ (t + 1) - 2 else -2 ^ (t - m)

/-- The prefix `i` of `m` spins has one spin `1`, and the suffix `j` has one spin `0`. -/
def testSpins (m i j t : ℕ) : Fin 2 :=
  if t < m then (if t = i then 1 else 0) else if t = m + j then 0 else 1

/-- The partial sums on the test spins vanish somewhere for `i < j` and nowhere for `i = j`. -/
lemma testSpins_partialSum {m : ℕ} (hm : 0 < m) (i j : Fin m) :
    (i < j → ∃ t < 2 * m, 1 + ∑ l ∈ Finset.range (t + 1),
      ((testSpins m i j l : ℕ) : ℤ) * testWeights m l = 0) ∧
    (i = j → ∀ t < 2 * m, 1 + ∑ l ∈ Finset.range (t + 1),
      ((testSpins m i j l : ℕ) : ℤ) * testWeights m l ≠ 0) := by
  let γ := testWeights m
  let x : Fin m → Fin m → ℕ → Fin 2 := fun i j => testSpins m i j
  have hpre : ∀ i j, ∀ t < m, 1 + ∑ l ∈ Finset.range (t + 1), ((x i j l : ℕ) : ℤ) * γ l =
      if (i : ℕ) ≤ t then 2 ^ ((i : ℕ) + 1) - 1 else 1 := fun i j t ht => by
    have : ∀ l ∈ Finset.range (t + 1), ((x i j l : ℕ) : ℤ) * γ l =
        if (i : ℕ) = l then 2 ^ ((i : ℕ) + 1) - 2 else 0 := fun l hl => by
      have hl' : l < m := by have := Finset.mem_range.1 hl; omega
      by_cases h1 : l = i
      · simp [x, γ, testSpins, testWeights, h1]
      · simp [x, testSpins, hl', h1, Ne.symm h1]
    rw [Finset.sum_congr rfl this, Finset.sum_ite_eq]
    simp only [Finset.mem_range, Nat.lt_succ_iff]
    split_ifs <;> ring
  have hsuf : ∀ i j, ∀ l < m, 1 + ∑ t ∈ Finset.range (m + l + 1), ((x i j t : ℕ) : ℤ) * γ t =
      2 ^ ((i : ℕ) + 1) - 2 ^ (l + 1) + if (j : ℕ) ≤ l then 2 ^ (j : ℕ) else 0 := fun i j l => by
    have hγ : ∀ l, ((x i j (m + l) : ℕ) : ℤ) * γ (m + l) =
        if l = j then 0 else -2 ^ l := fun l => by
      by_cases h1 : l = j <;> simp [x, γ, testSpins, testWeights, h1]
    induction l with
    | zero =>
      intro _
      have h1 := hpre i j (m - 1) (by omega)
      rw [ite_eq_left (by omega), Nat.sub_add_cancel hm] at h1
      rw [add_zero, Finset.sum_range_succ, ← add_assoc, h1]
      have := hγ 0
      rw [add_zero] at this
      rw [this]
      by_cases h2 : (j : ℕ) = 0
      · simp [h2]; ring
      · simp [h2, Ne.symm h2]; ring
    | succ l ih =>
      intro hl
      rw [← add_assoc, Finset.sum_range_succ, ← add_assoc, ih (by omega), add_assoc m l 1, hγ]
      rcases lt_trichotomy (j : ℕ) (l + 1) with h2 | h2 | h2
      · rw [ite_eq_left (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]; ring
      · rw [ite_eq_right (by omega), ite_eq_left (by omega), ite_eq_left (by omega), h2]; ring
      · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]; ring
  refine ⟨fun hij => ?_, ?_⟩
  · have : (i : ℕ) < j := hij
    exact ⟨m + i, by omega, (hsuf i j i i.2).trans (by rw [ite_eq_right (by omega)]; ring)⟩
  · rintro rfl t ht h0
    change 1 + ∑ l ∈ Finset.range (t + 1), ((x i i l : ℕ) : ℤ) * γ l = 0 at h0
    rcases lt_or_ge t m with h1 | h1
    · rw [hpre i i t h1] at h0
      have : (2 : ℤ) ≤ 2 ^ ((i : ℕ) + 1) := by
        rw [pow_succ]; have := one_le_pow₀ (one_le_two (α := ℤ)) (n := (i : ℕ)); omega
      split_ifs at h0 <;> omega
    · obtain ⟨l, rfl⟩ := Nat.exists_eq_add_of_le h1
      rw [hsuf i i l (by omega)] at h0
      have hpos : (0 : ℤ) < 2 ^ (i : ℕ) := by positivity
      rcases lt_trichotomy l i with h2 | h2 | h2
      · rw [ite_eq_right (by omega)] at h0
        have : (2 : ℤ) ^ (l + 1) < 2 ^ ((i : ℕ) + 1) :=
          pow_lt_pow_right₀ one_lt_two (by omega)
        omega
      · rw [ite_eq_left (by omega), h2] at h0
        omega
      · rw [ite_eq_left (by omega)] at h0
        have : (2 : ℤ) ^ ((i : ℕ) + 2) ≤ 2 ^ (l + 1) := pow_le_pow_right₀ one_le_two (by omega)
        rw [pow_succ] at h0
        rw [show (2 : ℤ) ^ ((i : ℕ) + 2) = 4 * 2 ^ (i : ℕ) by ring] at this
        rw [show (2 : ℤ) ^ (l + 1) = 2 ^ l * 2 by ring] at this
        omega

/-- The amplitudes of an MPS for products of prefixes and suffixes form a matrix whose rank is at
most the bond dimension. -/
lemma det_openMPS_eq_zero {m l D : ℕ} (hD : D < m) (mps : OpenMPS (l + l) D)
    (x : Fin m → Fin m → ℕ → Fin 2) (hpre : ∀ i j j', ∀ t < l, x i j t = x i j' t)
    (hsuf : ∀ i i' j t, l ≤ t → x i j t = x i' j t) :
    (Matrix.of fun i j => mps.eval fun t => x i j t).det = 0 := by
  choose P hP using fun j => exists_prefixState_eq mps l (x j j) l
  have hfac : (Matrix.of fun i j => mps.eval fun t => x i j t) =
      Matrix.of (fun i => prefixState mps (x i i) l) *
        (Matrix.of fun j => P j *ᵥ mps.rightVec)ᵀ := by
    ext i j
    have e := eq_extend (n := l + l) (x i j)
    rw [Matrix.of_apply, OpenMPS.eval, ← prefixState_extend mps _ _ le_rfl,
      ← prefixState_congr mps _ e, hP j (x i j) (fun t ht => hsuf i j j t ht),
      prefixState_congr mps l (v' := x i i) fun t ht => hpre i j i t ht,
      ← Matrix.dotProduct_mulVec]
    rfl
  by_contra h
  have hr := Matrix.rank_of_isUnit _ ((Matrix.isUnit_iff_isUnit_det _).2 (isUnit_iff_ne_zero.2 h))
  rw [hfac, Fintype.card_fin] at hr
  have := hr.symm.le.trans ((Matrix.rank_mul_le_left _ _).trans (Matrix.rank_le_card_width _))
  rw [Fintype.card_fin] at this
  omega

lemma det_testSpins_eq_zero {m D : ℕ} (hD : D < m) (mps : OpenMPS (2 * m) D) :
    (Matrix.of fun i j : Fin m => mps.eval fun t => testSpins m i j t).det = 0 := by
  revert mps
  rw [two_mul]
  exact fun mps => det_openMPS_eq_zero hD mps (fun i j => testSpins m i j)
    (fun i j j' t ht => by simp [testSpins, ht])
    fun i i' j t ht => by simp [testSpins, show ¬ t < m by omega]

/-- A matrix that vanishes where a partial sum on the test spins vanishes, and only there, is
invertible. -/
lemma det_testSpins_ne_zero {m : ℕ} (hm : 0 < m) (ψ : (ℕ → Fin 2) → ℂ)
    (hψ : ∀ v, ψ v = 0 ↔ ∃ t < 2 * m, 1 + ∑ l ∈ Finset.range (t + 1),
      ((v l : ℕ) : ℤ) * testWeights m l = 0) :
    (Matrix.of fun i j : Fin m => ψ (testSpins m i j)).det ≠ 0 := by
  have ht : (Matrix.of fun i j : Fin m => ψ (testSpins m i j)).IsLowerTriangular :=
    fun i j hij => (hψ _).2 ((testSpins_partialSum hm i j).1 hij)
  rw [Matrix.det_of_isLowerTriangular _ ht]
  refine Finset.prod_ne_zero_iff.2 fun i _ => fun h => ?_
  obtain ⟨t, ht, h0⟩ := (hψ _).1 h
  exact (testSpins_partialSum hm i i).2 rfl t ht h0

/-- **1D MPS-RNNs are more general than MPS, for every `χ`.** On `2 (χ + 1)` spins there is a 1D
MPS-RNN with memories in `ℂ^χ` whose wave function is not that of an MPS of bond dimension `χ`. The
memories are not normalized. -/
theorem exists_oneRow_ne_openMPS_of_dim {χ : ℕ} (hχ : 0 < χ) :
    ∃ net : TensorRNN (2 * (χ + 1)) (Fin χ), net.T = 0 ∧ net.My = 0 ∧ (∀ t s, 0 < net.η t s) ∧
      ∀ mps : OpenMPS (2 * (χ + 1)) χ, ∃ v : Fin (2 * (χ + 1)) → Fin 2,
        net.amplitude noScale (2 * (χ + 1)) (extend v) ≠ mps.eval v := by
  refine ⟨sumNet (2 * (χ + 1)) ⟨0, hχ⟩ (testWeights (χ + 1)), ?_, ?_, fun _ _ => one_pos,
    fun mps => ?_⟩
  · funext t σ s i j; simp [sumNet, scalarNet]
  · funext t σ s i; simp [sumNet, scalarNet]
  by_contra! h
  refine det_testSpins_ne_zero χ.succ_pos _
    (sumNet_amplitude_eq_zero_iff (⟨0, hχ⟩ : Fin χ) (testWeights (χ + 1))) ?_
  rw [← det_testSpins_eq_zero χ.lt_succ_self mps]
  congr 1
  ext i j
  rw [Matrix.of_apply, Matrix.of_apply, amplitude_congr _ _ (eq_extend _), h]

end RigorousNN.Autoregressive.TensorRNN
