/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LinearMixtureApproximation
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Data.Sym.Card
import Mathlib.Tactic.FunProp

/-!
# A finite softmax cover for positive linear attention

A normalized positive linear mixer with `r+1` features has rows in the
convex hull of `r+1` key distributions. Rounding the first `r` mixture
coefficients downward and adding the remainder to the last gives at most
`min(k^r, choose(k+r,k))` shared prototypes with rowwise ℓ¹ error at most `2r/k`. The
softmax query is one-hot. The query and key features may depend on the
whole mixing matrix. For nonnegative key features, continuity gives
the same width and an arbitrarily small additive error whenever the original
row normalization denominators are positive.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Attention

open Finset Matrix

/-- Each normalized linear-attention row is a convex mixture of normalized
key columns. The query weights include the column sums. -/
theorem positive_linear_mixture {m n d : ℕ} (hn : 0 < n)
    (Q : Matrix (Fin m) (Fin d) ℝ) (K : Matrix (Fin n) (Fin d) ℝ)
    (hq : ∀ i b, 0 ≤ Q i b) (hq' : ∀ i, ∃ b, 0 < Q i b)
    (hk : ∀ j b, 0 < K j b) :
    ∃ (p : Fin d → Fin n → ℝ) (w : Fin m → Fin d → ℝ),
      (∀ b j, 0 < p b j) ∧ (∀ b, ∑ j, p b j = 1) ∧
      (∀ i b, 0 ≤ w i b) ∧ (∀ i, ∑ b, w i b = 1) ∧
      ∀ i j, normalizedLinearMixer Q K i j = ∑ b, w i b * p b j := by
  let s (b : Fin d) := ∑ j, K j b
  let z (i : Fin m) := ∑ b, Q i b * s b
  have hs (b : Fin d) : 0 < s b := (hk ⟨0,hn⟩ b).trans_le
    (single_le_sum (fun j _ => (hk j b).le) (mem_univ (⟨0,hn⟩ : Fin n)))
  have hz (i : Fin m) : 0 < z i := by
    obtain ⟨b, hb⟩ := hq' i
    exact sum_pos' (fun a _ => mul_nonneg (hq i a) (hs a).le)
      ⟨b, mem_univ _, mul_pos hb (hs b)⟩
  refine ⟨fun b j => K j b / s b, fun i b => Q i b * s b / z i,
    fun b j => div_pos (hk j b) (hs b), ?_, fun i b =>
      div_nonneg (mul_nonneg (hq i b) (hs b).le) (hz i).le, ?_, ?_⟩
  · intro b
    rw [← sum_div, show (∑ j, K j b) = s b from rfl, div_self (hs b).ne']
  · intro i
    rw [← sum_div, show (∑ b, Q i b * s b) = z i from rfl, div_self (hz i).ne']
  · intro i j
    have hd : (∑ j, (Q * K.transpose) i j) = z i := by
      simp only [Matrix.mul_apply, Matrix.transpose_apply]
      rw [sum_comm]
      simp [z, s, mul_sum]
    rw [normalizedLinearMixer_apply, hd, Matrix.mul_apply, Finset.sum_div]
    apply sum_congr rfl
    intro b _
    simp only [Matrix.transpose_apply]
    field_simp [(hs b).ne', (hz i).ne']

private noncomputable def gridValue {k : ℕ} (a : Fin k) : ℝ := a.val / (k : ℝ)

private theorem exists_gridValue {k : ℕ} (hk : 0 < k) (x : ℝ) (hx : 0 ≤ x)
    (hx' : x ≤ 1) :
    ∃ b : Fin k, gridValue b ≤ x ∧ x - gridValue b ≤ 1 / (k : ℝ) := by
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  suffices h : ∃ b : Fin k, (b.val : ℝ) ≤ x * k ∧ x * k ≤ b.val + 1 by
    obtain ⟨b, hlo, hhi⟩ := h
    refine ⟨b, (div_le_iff₀ hk').mpr hlo, ?_⟩
    rw [sub_le_iff_le_add, gridValue, ← add_div, le_div_iff₀ hk']
    linarith
  rcases lt_or_eq_of_le hx' with h | rfl
  · let y := x * k
    have hy : 0 ≤ y := mul_nonneg hx hk'.le
    have hy' : y < k := by simpa [y] using mul_lt_mul_of_pos_right h hk'
    exact ⟨⟨⌊y⌋₊, (Nat.floor_lt' hk.ne').mpr hy'⟩, Nat.floor_le hy, (Nat.lt_floor_add_one y).le⟩
  · exact ⟨⟨k - 1, by omega⟩, by simp [Nat.cast_sub (show 1 ≤ k by omega)],
      by simp [Nat.cast_sub (show 1 ≤ k by omega)]⟩

/-- Number of prototype coordinates. Only grid points in the simplex are needed. -/
def mixtureCoverWidth (r k : ℕ) : ℕ := min (k ^ r) ((r + k).choose k)

private theorem grid_encoding {r k : ℕ} (hk : 0 < k) :
    ∃ (encode : (Fin r → Fin k) → Fin (mixtureCoverWidth r k))
      (decode : Fin (mixtureCoverWidth r k) → (Fin r → Fin k)),
      ∀ a, ∑ s, (a s).val ≤ k → decode (encode a) = a := by
  classical
  unfold mixtureCoverWidth
  by_cases h : k ^ r ≤ (r + k).choose k
  · rw [min_eq_left h]
    exact ⟨finFunctionFinEquiv, finFunctionFinEquiv.symm, fun a _ =>
      finFunctionFinEquiv.symm_apply_apply a⟩
  rw [min_eq_right (le_of_not_ge h)]
  let idx : Sym (Fin (r + 1)) k ≃ Fin ((r + k).choose k) := Fintype.equivFinOfCardEq (by
    rw [Sym.card_sym_eq_choose, Fintype.card_fin, show r + 1 + k - 1 = r + k by omega])
  let bag (a : Fin r → Fin k) : Multiset (Fin (r + 1)) :=
    (∑ s, Multiset.replicate (a s).val s.castSucc) +
      Multiset.replicate (k - ∑ s, (a s).val) (Fin.last r)
  have hcard (a : Fin r → Fin k) (h : ∑ s, (a s).val ≤ k) : (bag a).card = k := by
    simp [bag, Multiset.card_sum, Nat.add_sub_of_le h]
  let pack (a : Fin r → Fin k) : Sym (Fin (r + 1)) k :=
    if h : ∑ s, (a s).val ≤ k then ⟨bag a, hcard a h⟩ else Sym.replicate k (Fin.last r)
  let unpack (b : Sym (Fin (r + 1)) k) (s : Fin r) : Fin k :=
    ⟨min (b.val.count s.castSucc) (k - 1), by omega⟩
  refine ⟨fun a => idx (pack a), fun i => unpack (idx.symm i), fun a ha => ?_⟩
  funext s
  apply Fin.ext
  have hcount : (bag a).count s.castSucc = (a s).val := by
    simp [bag, Multiset.count_sum', Multiset.count_replicate, Ne.symm (Fin.castSucc_ne_last s)]
  have hpack : (pack a).val = bag a := by
    have hp : pack a = ⟨bag a, hcard a ha⟩ := dite_eq_left ha
    exact congrArg Subtype.val hp
  simpa only [Equiv.symm_apply_apply, unpack, hpack, hcount] using
    min_eq_left (show (a s).val ≤ k - 1 by have := (a s).isLt; omega)

private theorem simplex_grid {m r k : ℕ} (hk : 0 < k)
    (w : Fin m → Fin (r + 1) → ℝ) (hw : ∀ i b, 0 ≤ w i b) (hws : ∀ i, ∑ b, w i b = 1) :
    ∃ (v : Fin (mixtureCoverWidth r k) → Fin (r + 1) → ℝ)
      (bin : Fin m → Fin (mixtureCoverWidth r k)),
      (∀ a b, 0 ≤ v a b) ∧ (∀ a, ∑ b, v a b = 1) ∧
      ∀ i, ∑ b, |w i b - v (bin i) b| ≤ 2 * (r : ℝ) / k := by
  classical
  have hw1 (i b) : w i b ≤ 1 := hws i ▸ single_le_sum (fun a _ => hw i a) (mem_univ b)
  choose code hlo hgap using fun i (s : Fin r) =>
    exists_gridValue hk (w i s.castSucc) (hw i _) (hw1 i _)
  obtain ⟨encode, decode, inverse⟩ := grid_encoding (r := r) hk
  have hmass (i) : ∑ s, (code i s).val ≤ k := by
    have hsmall : ∑ s, gridValue (code i s) ≤ ∑ s : Fin r, w i s.castSucc :=
      sum_le_sum fun s _ => hlo i s
    have h := hws i
    rw [Fin.sum_univ_castSucc] at h
    have hle : (∑ s, gridValue (code i s)) ≤ 1 := by linarith [hw i (Fin.last r)]
    simp only [gridValue, ← sum_div] at hle
    have hpos : (0 : ℝ) < k := by exact_mod_cast hk
    have hsum := (div_le_iff₀ hpos).mp hle
    rw [one_mul] at hsum
    exact_mod_cast hsum
  let bin (i : Fin m) := encode (code i)
  let val (a : Fin (mixtureCoverWidth r k)) (s : Fin r) := gridValue (decode a s)
  have hval (i s) : val (bin i) s = gridValue (code i s) := by simp [val, bin, inverse _ (hmass i)]
  let clean (a : Fin (mixtureCoverWidth r k)) (s : Fin r) := if ∑ t, val a t ≤ 1 then val a s else 0
  have hc (a s) : 0 ≤ clean a s := by
    dsimp [clean]
    split_ifs
    · dsimp [val, gridValue]; positivity
    · exact le_rfl
  have hcs (a) : ∑ s, clean a s ≤ 1 := by
    by_cases h : ∑ t, val a t ≤ 1 <;> simp [clean, *]
  let v (a : Fin (mixtureCoverWidth r k)) : Fin (r + 1) → ℝ :=
    Fin.lastCases (1 - ∑ t, clean a t) (clean a)
  have hfirst (a) (s : Fin r) : v a s.castSucc = clean a s := by simp [v]
  have hlast (a) : v a (Fin.last r) = 1 - ∑ t, clean a t := by simp [v]
  have hgood (i) : ∑ t, val (bin i) t ≤ 1 := by
    calc
      _ ≤ ∑ t : Fin r, w i t.castSucc := sum_le_sum fun s _ => (hval i s).symm ▸ hlo i s
      _ ≤ 1 := by
        have h := hws i
        rw [Fin.sum_univ_castSucc] at h
        linarith [hw i (Fin.last r)]
  have hbin (i s) : clean (bin i) s = gridValue (code i s) := by
    dsimp only [clean]
    rw [ite_eq_left (hgood i), hval]
  refine ⟨v, bin, fun a b => Fin.lastCases (by rw [hlast]; exact sub_nonneg.mpr (hcs a))
    (fun s => by rw [hfirst]; exact hc a s) b, fun a => ?_, fun i => ?_⟩
  · rw [Fin.sum_univ_castSucc, hlast]
    simp [hfirst]
  · let err (s : Fin r) := w i s.castSucc - gridValue (code i s)
    have he (s : Fin r) : 0 ≤ err s := sub_nonneg.mpr (hlo i s)
    have htail : w i (Fin.last r) - v (bin i) (Fin.last r) = - ∑ s, err s := by
      have h := hws i
      rw [Fin.sum_univ_castSucc] at h
      simp only [hlast, hbin, err, sum_sub_distrib]
      linarith
    rw [Fin.sum_univ_castSucc, htail, abs_neg, abs_of_nonneg (sum_nonneg fun s _ => he s)]
    simp only [hfirst, hbin]
    change (∑ s, |err s|) + ∑ s, err s ≤ _
    simp only [abs_of_nonneg (he _)]
    have hsum : ∑ s, err s ≤ ∑ _s : Fin r, 1 / (k : ℝ) := sum_le_sum fun s _ => hgap i s
    simp at hsum
    rw [div_eq_mul_inv, mul_assoc]
    linarith

/-- One-hot queries select a shared bank of softmax prototypes for a mixture
of `r+1` fixed positive distributions. -/
theorem finite_mixture_softmax_approximation {m n r k : ℕ} (hk : 0 < k)
    (p : Fin (r + 1) → Fin n → ℝ) (w : Fin m → Fin (r + 1) → ℝ)
    (hp : ∀ b j, 0 < p b j) (hps : ∀ b, ∑ j, p b j = 1)
    (hw : ∀ i b, 0 ≤ w i b) (hws : ∀ i, ∑ b, w i b = 1) :
    ∃ (bin : Fin m → Fin (mixtureCoverWidth r k))
      (K : Matrix (Fin n) (Fin (mixtureCoverWidth r k)) ℝ), ∀ i,
      ∑ j, |(∑ b, w i b * p b j) -
        softmax ((Matrix.of fun i h => if h = bin i then (1 : ℝ) else 0) * K.transpose) i j| ≤
        2 * (r : ℝ) / k := by
  classical
  obtain ⟨v, bin, hv, hvs, hdist⟩ := simplex_grid hk w hw hws
  let row (a : Fin (mixtureCoverWidth r k)) (j : Fin n) := ∑ b, v a b * p b j
  have hr (a j) : 0 < row a j := by
    have h : 0 < ∑ b, v a b := hvs a ▸ zero_lt_one
    obtain ⟨b, _, hb⟩ := (sum_pos_iff_of_nonneg (fun b _ => hv a b)).mp h
    exact sum_pos' (fun b _ => mul_nonneg (hv a b) (hp b j).le)
      ⟨b, mem_univ _, mul_pos hb (hp b j)⟩
  have hrs (a) : ∑ j, row a j = 1 := by
    dsimp [row]
    rw [sum_comm]
    simpa only [← mul_sum, hps, mul_one] using hvs a
  obtain ⟨K, hK⟩ := prototype_softmax row hr hrs bin
  refine ⟨bin, K, fun i => ?_⟩
  simp_rw [hK, row, ← sum_sub_distrib, ← sub_mul]
  calc
    _ ≤ ∑ j, ∑ b, |(w i b - v (bin i) b) * p b j| := sum_le_sum fun j _ =>
      abs_sum_le_sum_abs _ _
    _ = ∑ b, |w i b - v (bin i) b| := by
      rw [sum_comm]
      simp only [abs_mul, abs_of_pos (hp _ _), ← mul_sum, hps, mul_one]
    _ ≤ _ := hdist i

/-- For fixed queries and keys, a normalized positive linear attention head
of width `r+1` admits a dot-product softmax approximation whose width
and rowwise ℓ¹ error bounds are independent of both sequence lengths. -/
theorem positive_linear_softmax_approximation {m n r k : ℕ} (hn : 0 < n) (hk : 0 < k)
    (Q : Matrix (Fin m) (Fin (r + 1)) ℝ) (K : Matrix (Fin n) (Fin (r + 1)) ℝ)
    (hq : ∀ i b, 0 ≤ Q i b) (hq' : ∀ i, ∃ b, 0 < Q i b)
    (hK : ∀ j b, 0 < K j b) :
    ∃ (bin : Fin m → Fin (mixtureCoverWidth r k))
      (Ks : Matrix (Fin n) (Fin (mixtureCoverWidth r k)) ℝ), ∀ i,
      ∑ j, |normalizedLinearMixer Q K i j -
        softmax ((Matrix.of fun i h => if h = bin i then (1 : ℝ) else 0) * Ks.transpose) i j| ≤
        2 * (r : ℝ) / k := by
  obtain ⟨p, w, hp, hps, hw, hws, he⟩ := positive_linear_mixture hn Q K hq hq' hK
  simpa only [he] using finite_mixture_softmax_approximation hk p w hp hps hw hws

open scoped Topology
open Filter

/-- Zero key features are permitted, with an arbitrarily small additive
error, whenever each original row has positive normalization mass. -/
theorem nonnegative_linear_softmax_approximation {m n r k : ℕ} (hn : 0 < n) (hk : 0 < k)
    (Q : Matrix (Fin m) (Fin (r + 1)) ℝ) (K : Matrix (Fin n) (Fin (r + 1)) ℝ)
    (hq : ∀ i b, 0 ≤ Q i b) (hK : ∀ j b, 0 ≤ K j b)
    (hden : ∀ i, 0 < ∑ j, (Q * K.transpose) i j) {η : ℝ} (hη : 0 < η) :
    ∃ (bin : Fin m → Fin (mixtureCoverWidth r k))
      (Ks : Matrix (Fin n) (Fin (mixtureCoverWidth r k)) ℝ), ∀ i,
      ∑ j, |normalizedLinearMixer Q K i j -
        softmax ((Matrix.of fun i h => if h = bin i then (1 : ℝ) else 0) * Ks.transpose) i j| ≤
        2 * (r : ℝ) / k + η := by
  classical
  let keys (t : ℝ) : Matrix (Fin n) (Fin (r + 1)) ℝ := Matrix.of fun j b => K j b + t
  have hzero : keys 0 = K := by ext j b; simp [keys]
  have hs (i j) : Continuous (fun t => (Q * (keys t).transpose) i j) := by
    simp only [Matrix.mul_apply, Matrix.transpose_apply, keys, Matrix.of_apply]
    fun_prop
  have hc (i j) : ContinuousAt (fun t => normalizedLinearMixer Q (keys t) i j) 0 := by
    simp only [normalizedLinearMixer_apply]
    apply ContinuousAt.div (hs i j).continuousAt
    · exact (continuous_finsetSum _ (fun j _ => hs i j)).continuousAt
    · simpa only [hzero] using (hden i).ne'
  let err (i : Fin m) (t : ℝ) := ∑ j, |normalizedLinearMixer Q K i j -
    normalizedLinearMixer Q (keys t) i j|
  have he (i) : ContinuousAt (err i) 0 := by
    dsimp only [err]
    fun_prop (disch := apply hc)
  have hz (i) : err i 0 = 0 := by simp [err, hzero]
  have hevent (i) : ∀ᶠ t in 𝓝 (0 : ℝ), err i t < η :=
    (he i).eventually_lt continuousAt_const (by simpa [hz] using hη)
  have hall : ∀ᶠ t in 𝓝 (0 : ℝ), ∀ i, err i t < η := Filter.eventually_all.mpr hevent
  have hr : ∀ᶠ t in 𝓝[>] (0 : ℝ), ∀ i, err i t < η := hall.filter_mono nhdsWithin_le_nhds
  have hp : ∀ᶠ t : ℝ in 𝓝[>] 0, 0 < t := self_mem_nhdsWithin
  obtain ⟨t, ht, hte⟩ := (hp.and hr).exists
  have hq' (i) : ∃ b, 0 < Q i b := by
    by_contra! h
    have hzq (b) : Q i b = 0 := le_antisymm (h b) (hq i b)
    simpa [Matrix.mul_apply, hzq] using hden i
  obtain ⟨bin, Ks, hfit⟩ := positive_linear_softmax_approximation hn hk Q (keys t) hq hq'
    (fun j b => add_pos_of_nonneg_of_pos (hK j b) ht)
  refine ⟨bin, Ks, fun i => ?_⟩
  calc
    _ ≤ ∑ j, (|normalizedLinearMixer Q K i j - normalizedLinearMixer Q (keys t) i j| +
      |normalizedLinearMixer Q (keys t) i j -
        softmax ((Matrix.of fun i h => if h = bin i then (1 : ℝ) else 0) * Ks.transpose) i j|) :=
        sum_le_sum fun j _ => abs_sub_le _ _ _
    _ ≤ _ := by
      rw [sum_add_distrib]
      exact (add_le_add (hte i).le (hfit i)).trans_eq (add_comm _ _)

end RigorousNN.Autoregressive.Attention
