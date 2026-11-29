/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LinearAttention
public import Mathlib.Algebra.Order.Floor.Semiring
public import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Absolute-probability approximation of positive two-feature linear attention

Normalizing two nonnegative features makes every row a convex combination of
two fixed key distributions. Quantizing the mixing coefficient gives a bank
of `k` prototypes. One-hot queries and log-probability keys select these
prototypes with ordinary softmax. The `ℓ¹` error is at most `1/k` per row,
independently of the number of keys and queries. The construction concerns
a fixed mixing matrix and allows the features to depend on that matrix.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Attention

open Finset Matrix

/-- Two normalized key columns and a single mixing coefficient per query. -/
theorem positive_two_feature_mixture {m n : ℕ} (hn : 0 < n)
    (Q : Matrix (Fin m) (Fin 2) ℝ) (K : Matrix (Fin n) (Fin 2) ℝ)
    (hq : ∀ i r, 0 ≤ Q i r) (hq' : ∀ i, ∃ r, 0 < Q i r)
    (hk : ∀ j r, 0 < K j r) :
    ∃ (P : Fin 2 → Fin n → ℝ) (a : Fin m → ℝ),
      (∀ r j, 0 < P r j) ∧ (∀ r, ∑ j, P r j = 1) ∧
      (∀ i, 0 ≤ a i ∧ a i ≤ 1) ∧
      ∀ i j, normalizedLinearMixer Q K i j = a i * P 0 j + (1 - a i) * P 1 j := by
  let s (r : Fin 2) := ∑ j, K j r
  have hs (r : Fin 2) : 0 < s r := (hk ⟨0,hn⟩ r).trans_le
    (single_le_sum (fun j _ => (hk j r).le) (mem_univ (⟨0,hn⟩ : Fin n)))
  let z (i : Fin m) := Q i 0 * s 0 + Q i 1 * s 1
  have hz (i : Fin m) : 0 < z i := by
    obtain ⟨r,hr⟩ := hq' i
    fin_cases r
    · exact add_pos_of_pos_of_nonneg (mul_pos hr (hs 0)) (mul_nonneg (hq i 1) (hs 1).le)
    · exact add_pos_of_nonneg_of_pos (mul_nonneg (hq i 0) (hs 0).le) (mul_pos hr (hs 1))
  let a (i : Fin m) := Q i 0 * s 0 / z i
  have other (i : Fin m) : 1 - a i = Q i 1 * s 1 / z i := by
    dsimp only [a]
    field_simp [(hz i).ne']
    dsimp [z]
    ring
  refine ⟨fun r j => K j r / s r, a, fun r j => div_pos (hk j r) (hs r), ?_, ?_, ?_⟩
  · intro r
    rw [← sum_div, show (∑ j, K j r) = s r from rfl, div_self (hs r).ne']
  · intro i
    exact ⟨div_nonneg (mul_nonneg (hq i 0) (hs 0).le) (hz i).le,
      sub_nonneg.mp ((other i).symm ▸ div_nonneg (mul_nonneg (hq i 1) (hs 1).le) (hz i).le)⟩
  · intro i j
    have hd : (∑ j, (Q * K.transpose) i j) = z i := by
      simp [Matrix.mul_apply, Fin.sum_univ_two, sum_add_distrib, ← mul_sum, z, s]
    rw [normalizedLinearMixer, linearMixer, Matrix.diagonal_mul, hd, other]
    simp only [Matrix.mul_apply, Fin.sum_univ_two, Matrix.transpose_apply, a]
    field_simp [(hs 0).ne', (hs 1).ne', (hz i).ne']

private noncomputable def midpoint {k : ℕ} (h : Fin k) : ℝ :=
  (h.val + (1/2 : ℝ)) / k

private theorem midpoint_mem {k : ℕ} (hk : 0 < k) (h : Fin k) :
    0 < midpoint h ∧ midpoint h < 1 := by
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  constructor
  · unfold midpoint; positivity
  · rw [midpoint, div_lt_one hk']
    have hi : (h.val : ℝ) + 1 ≤ k := by exact_mod_cast h.isLt
    linarith

private theorem near_midpoint {k : ℕ} (hk : 0 < k) (x : ℝ) (hx : 0 ≤ x) (hx' : x ≤ 1) :
    ∃ h : Fin k, |x - midpoint h| ≤ (1/2 : ℝ) / k := by
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  suffices h : ∃ i : Fin k, (i.val : ℝ) ≤ x * k ∧ x * k ≤ i.val + 1 by
    obtain ⟨i,hlo,hhi⟩ := h
    refine ⟨i,?_⟩
    have he : x - midpoint i = (x * k - (i.val + 1/2)) / k := by
      unfold midpoint
      field_simp
    rw [he, abs_div, abs_of_pos hk']
    apply div_le_div_of_nonneg_right _ hk'.le
    exact abs_le.mpr ⟨by linarith,by linarith⟩
  rcases lt_or_eq_of_le hx' with h | rfl
  · let y := x * k
    have hy : 0 ≤ y := mul_nonneg hx hk'.le
    have hy' : y < k := by simpa [y] using mul_lt_mul_of_pos_right h hk'
    refine ⟨⟨⌊y⌋₊, (Nat.floor_lt' hk.ne').mpr hy'⟩,Nat.floor_le hy, (Nat.lt_floor_add_one y).le⟩
  · refine ⟨⟨k-1,by omega⟩, ?_, ?_⟩ <;> simp [Nat.cast_sub (show 1 ≤ k by omega)]

/-- A shared softmax head with one-hot queries selects any of a finite bank
of positive probability rows exactly. -/
theorem prototype_softmax {d n m : ℕ} (row : Fin d → Fin n → ℝ)
    (hpos : ∀ b j, 0 < row b j) (hs : ∀ b, ∑ j, row b j = 1) (bin : Fin m → Fin d) :
    ∃ K : Matrix (Fin n) (Fin d) ℝ, ∀ i j,
      softmax ((Matrix.of fun i b => if b = bin i then (1 : ℝ) else 0) * K.transpose) i j =
        row (bin i) j := by
  let K : Matrix (Fin n) (Fin d) ℝ := Matrix.of fun j h => Real.log (row h j)
  let Q : Matrix (Fin m) (Fin d) ℝ := Matrix.of fun i h => if h = bin i then 1 else 0
  have hlog (i j) : (Q * K.transpose) i j = Real.log (row (bin i) j) := by
    simp [Q, K, Matrix.mul_apply, ite_mul]
  refine ⟨K,fun i j => ?_⟩
  change softmax (Q * K.transpose) i j = _
  simp [softmax, hlog, Real.exp_log (hpos ..), hs]

/-- A shared `k`-dimensional softmax key map and one-hot queries approximate
every mixture row in `ℓ¹`. Total variation is half this error. -/
theorem two_mixture_softmax_approx {m n k : ℕ} (hk : 0 < k) (p q : Fin n → ℝ)
    (hp : ∀ j, 0 < p j) (hq : ∀ j, 0 < q j)
    (hpsum : ∑ j, p j = 1) (hqsum : ∑ j, q j = 1)
    (a : Fin m → ℝ) (ha : ∀ i, 0 ≤ a i ∧ a i ≤ 1) :
    ∃ (bin : Fin m → Fin k) (K : Matrix (Fin n) (Fin k) ℝ), ∀ i,
      ∑ j, |(a i * p j + (1-a i) * q j) -
        softmax ((Matrix.of fun i h => if h = bin i then (1 : ℝ) else 0) * K.transpose) i j| ≤
        1 / (k : ℝ) := by
  classical
  choose bin hbin using fun i => near_midpoint hk (a i) (ha i).1 (ha i).2
  let row (h : Fin k) (j : Fin n) := midpoint h * p j + (1 - midpoint h) * q j
  have hrow (h : Fin k) (j : Fin n) : 0 < row h j := by
    exact add_pos (mul_pos (midpoint_mem hk h).1 (hp j))
      (mul_pos (sub_pos.mpr (midpoint_mem hk h).2) (hq j))
  have hmass (h : Fin k) : ∑ j, row h j = 1 := by
    simp [row, sum_add_distrib, ← mul_sum, hpsum, hqsum]
  obtain ⟨K,hout⟩ := prototype_softmax row hrow hmass bin
  have hdiff : ∑ j, |p j - q j| ≤ 2 := by
    calc
      _ ≤ ∑ j, (p j + q j) := sum_le_sum fun j _ =>
        (abs_sub (p j) (q j)).trans_eq (by rw [abs_of_pos (hp j), abs_of_pos (hq j)])
      _ = _ := by rw [sum_add_distrib, hpsum, hqsum]; norm_num
  refine ⟨bin,K,fun i => ?_⟩
  simp_rw [hout]
  have he (j : Fin n) : a i * p j + (1-a i) * q j - row (bin i) j =
      (a i - midpoint (bin i)) * (p j - q j) := by dsimp [row]; ring
  simp_rw [he, abs_mul, ← mul_sum]
  calc
    _ ≤ ((1/2 : ℝ) / k) * 2 :=
      mul_le_mul (hbin i) hdiff (sum_nonneg fun j _ => abs_nonneg _) (by positivity)
    _ = _ := by ring

/-- Every positive normalized width-two linear kernel admits finite-width
dot-product softmax approximation with length-independent absolute row error. -/
theorem positive_two_feature_softmax_approx {m n k : ℕ} (hn : 0 < n) (hk : 0 < k)
    (Q : Matrix (Fin m) (Fin 2) ℝ) (K : Matrix (Fin n) (Fin 2) ℝ)
    (hq : ∀ i r, 0 ≤ Q i r) (hq' : ∀ i, ∃ r, 0 < Q i r) (hK : ∀ j r, 0 < K j r) :
    ∃ (Q' : Matrix (Fin m) (Fin k) ℝ) (K' : Matrix (Fin n) (Fin k) ℝ),
      ∀ i, ∑ j, |normalizedLinearMixer Q K i j - softmax (Q' * K'.transpose) i j| ≤
        1 / (k : ℝ) := by
  obtain ⟨P,a,hp,hpsum,ha,he⟩ := positive_two_feature_mixture hn Q K hq hq' hK
  obtain ⟨bin,K',h⟩ := two_mixture_softmax_approx hk (P 0) (P 1)
    (hp 0) (hp 1) (hpsum 0) (hpsum 1) a ha
  exact ⟨_,K',fun i => by simpa only [he] using h i⟩

end RigorousNN.Autoregressive.Attention
