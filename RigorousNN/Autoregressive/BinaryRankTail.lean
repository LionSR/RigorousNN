/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.RobustCutExistence
public import Mathlib.LinearAlgebra.Matrix.GeneralLinearGroup.Card
public import Mathlib.FieldTheory.Finiteness

/-!
# A binary rank tail from ordered independent kernel vectors

Double-count a matrix together with an independent tuple in its kernel. Every
matrix with kernel dimension at least `d` contributes at least `|GL(d,2)|`
tuples. Among all matrices the average number of such tuples is at most one.
-/

@[expose] public section

namespace RigorousNN.Autoregressive

private abbrev F := ZMod 2

private abbrev Frame (d : ℕ) (V : Type*) [AddCommGroup V] [Module F V] :=
  {v : Fin d → V // LinearIndependent F v}

/-- Binary rectangular matrices whose rank is at most the threshold. -/
abbrev RectLowRank (n m r : ℕ) :=
  {A : Matrix (Fin n) (Fin m) (ZMod 2) // A.rank ≤ r}

private abbrev Domain (n m d : ℕ) :=
  Σ a : RectLowRank n m (m - d), Frame d (LinearMap.ker a.1.mulVecLin)

private abbrev Codomain (n m d : ℕ) :=
  Σ v : Frame d (Fin m → F), Fin n → LinearMap.ker (Matrix.of v.1).mulVecLin

private def swapWitness {n m d : ℕ} (w : Domain n m d) : Codomain n m d := by
  let L := LinearMap.ker w.1.1.mulVecLin
  let v (i : Fin d) : Fin m → F := (w.2.1 i).val
  have hv : LinearIndependent F v := w.2.2.map' L.subtype L.ker_subtype
  refine ⟨⟨v, hv⟩, fun j => ⟨w.1.1.row j, ?_⟩⟩
  apply LinearMap.mem_ker.mpr
  funext i
  have h := congrFun (LinearMap.mem_ker.mp (w.2.1 i).property) j
  change v i ⬝ᵥ w.1.1.row j = 0
  rw [dotProduct_comm]
  exact h

private theorem swapWitness_injective (n m d : ℕ) : Function.Injective (@swapWitness n m d) := by
  rintro ⟨a, v⟩ ⟨b, u⟩ h
  have hm := congrArg (fun w : Codomain n m d => Matrix.of fun j => (w.2 j).val) h
  have he : a = b := Subtype.ext hm
  subst b
  congr 1
  apply Subtype.ext
  funext i
  apply Subtype.ext
  exact congrArg (fun w : Codomain n m d => w.1.val i) h

private theorem rank_nullity {m n : ℕ} (A : Matrix (Fin m) (Fin n) F) :
    A.rank + Module.finrank F (LinearMap.ker A.mulVecLin) = n := by
  simpa only [Matrix.rank, Module.finrank_pi, Fintype.card_fin] using
    A.mulVecLin.finrank_range_add_finrank_ker

/-- The number of ordered bases of a binary `d`-space. -/
def binaryFrameCount (d : ℕ) : ℕ := ∏ i : Fin d, (2 ^ d - 2 ^ i.val)

/-- Frame counting for a rectangular binary matrix with `n` rows and `m` columns. -/
theorem binary_rectLowRank_frame_bound {n m d : ℕ} (hd : d ≤ m) :
    Nat.card (RectLowRank n m (m - d)) * binaryFrameCount d ≤ 2 ^ (m * d) * 2 ^ ((m - d) * n) := by
  classical
  have large (a : RectLowRank n m (m - d)) :
      binaryFrameCount d ≤ Nat.card (Frame d (LinearMap.ker a.val.mulVecLin)) := by
    have dim : a.val.rank + Module.finrank F (LinearMap.ker a.val.mulVecLin) = m :=
      rank_nullity a.val
    have hker : d ≤ Module.finrank F (LinearMap.ker a.val.mulVecLin) := by
      have := a.property
      omega
    rw [show Nat.card (Frame d (LinearMap.ker a.val.mulVecLin)) = _ from
      card_linearIndependent hker]
    unfold binaryFrameCount
    apply Finset.prod_le_prod
    intro i _
    simp only [F, ZMod.card]
    exact Nat.sub_le_sub_right (Nat.pow_le_pow_right (by decide) hker) _
  have hdom : Nat.card (RectLowRank n m (m - d)) * binaryFrameCount d ≤
      Nat.card (Domain n m d) := by
    rw [Nat.card_sigma, Nat.card_eq_fintype_card]
    simpa using (Finset.sum_le_sum (s := Finset.univ) (fun a _ => large a))
  have small (v : Frame d (Fin m → F)) :
      Nat.card (Fin n → LinearMap.ker (Matrix.of v.val).mulVecLin) = 2 ^ ((m - d) * n) := by
    have hlin : LinearIndependent F (Matrix.of v.val).row := v.2
    have hr : (Matrix.of v.val).rank = d := hlin.rank_matrix.trans (Fintype.card_fin d)
    have hdim := rank_nullity (Matrix.of v.val)
    have hker : Module.finrank F (LinearMap.ker (Matrix.of v.val).mulVecLin) = m - d := by omega
    rw [Nat.card_fun, Module.natCard_eq_pow_finrank (K := F), hker, Nat.card_fin,
      Nat.card_zmod, pow_mul]
  have hframe : Nat.card (Frame d (Fin m → F)) ≤ 2 ^ (m * d) := by
    apply (Nat.card_le_card_of_injective (fun w : Frame d (Fin m → F) => w.val)
      Subtype.val_injective).trans_eq
    rw [Nat.card_fun, Nat.card_fun, Nat.card_fin, Nat.card_fin, Nat.card_zmod, pow_mul]
  calc
    _ ≤ Nat.card (Domain n m d) := hdom
    _ ≤ Nat.card (Codomain n m d) := Nat.card_le_card_of_injective _ (swapWitness_injective n m d)
    _ = Nat.card (Frame d (Fin m → F)) * 2 ^ ((m - d) * n) := by
      rw [Nat.card_sigma]
      simp_rw [small]
      simp
    _ ≤ 2 ^ (m * d) * 2 ^ ((m - d) * n) := Nat.mul_le_mul_right _ hframe

/-- A random binary square has probability at most `1 / |GL(d,2)|` of nullity
at least `d`, expressed without a probability-space convention or division. -/
theorem binary_lowRank_frame_bound {m d : ℕ} (hd : d ≤ m) :
    Nat.card (LowRank m (m - d)) * binaryFrameCount d ≤ 2 ^ (m ^ 2) := by
  apply (binary_rectLowRank_frame_bound (n := m) hd).trans_eq
  rw [← pow_add]
  congr 1
  obtain ⟨b, rfl⟩ := Nat.exists_eq_add_of_le hd
  simp only [Nat.add_sub_cancel_left]
  ring

private theorem product_complement_bound (f : ℕ → ℚ) (n : ℕ) (hf : ∀ i < n, 0 ≤ f i ∧ f i ≤ 1) :
    1 - ∑ i ∈ Finset.range n, f i ≤ ∏ i ∈ Finset.range n, (1 - f i) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have hin : 0 ≤ f n ∧ f n ≤ 1 := hf n (Nat.lt_succ_self n)
    have hs : 0 ≤ ∑ i ∈ Finset.range n, f i :=
      Finset.sum_nonneg fun i hi => (hf i ((Finset.mem_range.mp hi).trans (Nat.lt_succ_self n))).1
    have hb := mul_le_mul_of_nonneg_right (ih fun i hi => hf i (hi.trans (Nat.lt_succ_self n)))
      (sub_nonneg.mpr hin.2)
    rw [Finset.sum_range_succ, Finset.prod_range_succ]
    nlinarith [mul_nonneg hs hin.1]

private theorem product_ge_quarter (k : ℕ) :
    (1 / 4 : ℚ) ≤ ∏ i ∈ Finset.range (k + 1), (1 - 2 ^ i / 2 ^ (k + 1)) := by
  have hgeom (n : ℕ) : ∑ i ∈ Finset.range n, (2 : ℚ) ^ i = 2 ^ n - 1 := by
    induction n with
    | zero => simp
    | succ n ih => rw [Finset.sum_range_succ, ih, pow_succ]; ring
  have hsum : ∑ i ∈ Finset.range k, (2 : ℚ) ^ i / 2 ^ (k + 1) ≤ 1 / 2 := by
    rw [show ∑ i ∈ Finset.range k, (2 : ℚ) ^ i / 2 ^ (k + 1) =
      (∑ i ∈ Finset.range k, (2 : ℚ) ^ i) / 2 ^ (k + 1) by simp [div_eq_mul_inv, Finset.sum_mul],
      hgeom]
    apply (div_le_iff₀ (by positivity)).mpr
    rw [pow_succ]
    linarith
  have hb := product_complement_bound (fun i => (2 : ℚ) ^ i / 2 ^ (k + 1)) k (by
    intro i hi
    refine ⟨by positivity, (div_le_one (by positivity)).mpr ?_⟩
    exact pow_le_pow_right₀ (by norm_num) (by omega))
  have he : (2 : ℚ) ^ k / 2 ^ (k + 1) = 1 / 2 := by rw [pow_succ]; field_simp
  rw [Finset.prod_range_succ, he]
  linarith

private theorem normalizedFrameCount (d : ℕ) :
    (binaryFrameCount d : ℚ) / (2 ^ d) ^ d =
      ∏ i ∈ Finset.range d, ((1 : ℚ) - 2 ^ i / 2 ^ d) := by
  rw [← Fin.prod_univ_eq_prod_range]
  unfold binaryFrameCount
  rw [Nat.cast_prod, show ((2 : ℚ) ^ d) ^ d = ∏ _i : Fin d, (2 : ℚ) ^ d by simp,
    ← Finset.prod_div_distrib]
  apply Finset.prod_congr rfl
  intro i _
  rw [Nat.cast_sub (Nat.pow_le_pow_right (by decide) i.isLt.le)]
  push_cast
  field_simp

/-- At least one quarter of all binary square matrices are invertible, uniformly
in the dimension. Equivalently, the frame count is at least one quarter of `2^(d²)`. -/
theorem binaryFrameCount_quarter (d : ℕ) : 2 ^ (d ^ 2) ≤ 4 * binaryFrameCount d := by
  cases d with
  | zero => simp [binaryFrameCount]
  | succ k =>
    have h := product_ge_quarter k
    rw [← normalizedFrameCount] at h
    have h' := (le_div_iff₀ (by positivity)).mp h
    have hb : (2 : ℚ) ^ ((k + 1) ^ 2) ≤ 4 * (binaryFrameCount (k + 1) : ℚ) := by
      rw [pow_two, pow_mul]
      linarith
    exact_mod_cast hb

/-- Simultaneous high rank on overlapping cuts with a constant-factor Gaussian
tail: the cut count only needs to satisfy `4 |C| < 2^(d²)`. -/
theorem exists_binary_robust_blocks_of_frame {U C : Type*} [Finite U] [Fintype C] {m d : ℕ}
    (hd : d ≤ m) (pos : C → (Fin m × Fin m ↪ U))
    (h : 4 * Fintype.card C < 2 ^ (d ^ 2)) :
    ∃ bits : U → ZMod 2, ∀ c : C, m - d < (cutBlock (pos c) bits).rank := by
  have hsize : Fintype.card C < binaryFrameCount d :=
    Nat.lt_of_mul_lt_mul_left (h.trans_le (binaryFrameCount_quarter d))
  apply exists_binary_robust_blocks_of_card pos
  by_cases hzero : Nat.card (LowRank m (m - d)) = 0
  · rw [hzero, Nat.mul_zero]
    exact Nat.pow_pos (by decide)
  · rw [Nat.mul_comm]
    exact (Nat.mul_lt_mul_of_pos_left hsize (Nat.pos_of_ne_zero hzero)).trans_le
      (binary_lowRank_frame_bound hd)

end RigorousNN.Autoregressive
