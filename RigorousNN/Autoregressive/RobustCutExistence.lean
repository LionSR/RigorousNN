/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.AttentionDimension
public import Mathlib.Algebra.Field.ZMod
public import Mathlib.Data.Fintype.BigOperators

/-!
# Simultaneously high-rank binary cuts

A family of cuts selects square arrays of distinct coordinates in a single binary
assignment. The arrays may overlap arbitrarily. Counting certificates of low rank
gives a single assignment with high rank across all cuts at once.
-/

@[expose] public section

namespace RigorousNN.Autoregressive

private theorem factor_of_rank_le {m r : ℕ} {F : Type*} [Field F]
    (A : Matrix (Fin m) (Fin m) F) (hr : A.rank ≤ r) :
    ∃ (P : Matrix (Fin m) (Fin r) F) (Q : Matrix (Fin m) (Fin r) F), P * Q.transpose = A := by
  obtain ⟨P, Q, h⟩ := Attention.exists_query_key_factorization A
  obtain ⟨t, rfl⟩ := Nat.exists_eq_add_of_le hr
  refine ⟨Matrix.of fun i => Fin.addCases (P i) (fun _ => 0),
          Matrix.of fun j => Fin.addCases (Q j) (fun _ => 0), ?_⟩
  ext i j
  trans (P * Q.transpose) i j
  · simp [Matrix.mul_apply, Fin.sum_univ_add]
  · exact congrArg (fun M => M i j) h

/-- Binary square matrices of rank at most the indicated threshold. -/
abbrev LowRank (m r : ℕ) := {A : Matrix (Fin m) (Fin m) (ZMod 2) // A.rank ≤ r}

/-- A binary matrix of rank at most `r` admits a certificate of `2mr` bits. -/
theorem binary_lowRank_card_le (m r : ℕ) :
    Nat.card (LowRank m r) ≤ 2 ^ (2 * m * r) := by
  classical
  have hf (a : LowRank m r) := factor_of_rank_le (m := m) (r := r) (F := ZMod 2) a.val a.property
  let P (a : LowRank m r) := (hf a).choose
  let Q (a : LowRank m r) := (hf a).choose_spec.choose
  have h (a : LowRank m r) : P a * (Q a).transpose = a.val := (hf a).choose_spec.choose_spec
  have hi : Function.Injective (fun a : LowRank m r => (P a, Q a)) := by
    intro a b he
    apply Subtype.ext
    have hP : P a = P b := congrArg Prod.fst he
    have hQ : Q a = Q b := congrArg Prod.snd he
    rw [← h a, ← h b, hP, hQ]
  apply (Nat.card_le_card_of_injective _ hi).trans_eq
  change Nat.card ((Fin m → Fin r → ZMod 2) × (Fin m → Fin r → ZMod 2)) = _
  rw [Nat.card_prod, Nat.card_fun, Nat.card_fun, Nat.card_zmod, Nat.card_fin, Nat.card_fin,
    ← pow_mul, ← pow_add]
  congr 1
  ring

/-- Cut `c` reads this matrix from the global assignment of bits. -/
def cutBlock {U : Type*} {m : ℕ} (pos : Fin m × Fin m ↪ U) (bits : U → ZMod 2) :
    Matrix (Fin m) (Fin m) (ZMod 2) := Matrix.of fun i j => bits (pos (i, j))

private abbrev BlockCode {U C : Type*} {m : ℕ} (pos : C → (Fin m × Fin m ↪ U)) (r : ℕ) :=
  Σ c : C, LowRank m r × (↥((Set.range (pos c))ᶜ : Set U) → ZMod 2)

private noncomputable def recover {U C : Type*} {m r : ℕ}
    (pos : C → (Fin m × Fin m ↪ U)) (w : BlockCode pos r) (u : U) : ZMod 2 := by
  classical
  exact if hu : u ∈ Set.range (pos w.1) then
    let ij := (Equiv.ofInjective _ (pos w.1).injective).symm ⟨u, hu⟩
    w.2.1.val ij.1 ij.2
  else w.2.2 ⟨u, hu⟩

private theorem recover_bits {U C : Type*} {m r : ℕ}
    (pos : C → (Fin m × Fin m ↪ U)) (c : C) (bits : U → ZMod 2)
    (h : (cutBlock (pos c) bits).rank ≤ r) :
    recover pos (r := r) ⟨c, ⟨cutBlock (pos c) bits, h⟩, fun u => bits u⟩ = bits := by
  classical
  funext u
  unfold recover
  split_ifs with hu
  · let e := Equiv.ofInjective _ (pos c).injective
    have he := congrArg Subtype.val (e.apply_symm_apply ⟨u, hu⟩)
    change bits (pos c _) = bits u
    exact congrArg bits he
  · rfl

/-- Count low-rank completions for each cut, preserving all bits outside that cut. -/
theorem exists_binary_robust_blocks_of_card {U C : Type*} [Finite U] [Fintype C] {m r : ℕ}
    (pos : C → (Fin m × Fin m ↪ U))
    (h : Fintype.card C * Nat.card (LowRank m r) < 2 ^ (m ^ 2)) :
    ∃ bits : U → ZMod 2, ∀ c : C, r < (cutBlock (pos c) bits).rank := by
  classical
  let := Fintype.ofFinite U
  by_cases hc : Nonempty C
  · obtain ⟨c₀⟩ := hc
    have hU : m * m ≤ Fintype.card U := by
      simpa using Fintype.card_le_of_injective _ (pos c₀).injective
    have hcFree (c : C) : Fintype.card ((Set.range (pos c))ᶜ : Set U) = Fintype.card U - m * m := by
      rw [Fintype.card_compl_set, ← Fintype.card_congr (Equiv.ofInjective _ (pos c).injective)]
      simp
    by_contra! hbad
    have hs : Function.Surjective (recover pos (r := r)) := by
      intro bits
      obtain ⟨c, hlow⟩ := hbad bits
      exact ⟨_, recover_bits pos c bits hlow⟩
    have hc := Fintype.card_le_of_surjective _ hs
    have hcode :
        Fintype.card (BlockCode pos r) = Fintype.card C * Nat.card (LowRank m r) *
          2 ^ (Fintype.card U - m * m) := by
      simp [BlockCode, Fintype.card_sigma, hcFree, ZMod.card, Nat.card_eq_fintype_card,
        Nat.mul_assoc]
    rw [hcode, Fintype.card_fun, ZMod.card] at hc
    rw [pow_two] at h
    have hp : 0 < 2 ^ (Fintype.card U - m * m) := Nat.pow_pos (by decide)
    have hlt := Nat.mul_lt_mul_of_pos_right h hp
    rw [← pow_add, Nat.add_sub_cancel' hU] at hlt
    exact hlt.not_ge hc
  · exact ⟨fun _ => 0, fun c => (hc ⟨c⟩).elim⟩

/-- A binary assignment simultaneously has rank greater than `r` on every
selected square if the union bound by two-factor certificates is below one.
Injectivity is required within each square; different squares may overlap. -/
theorem exists_binary_robust_blocks {U C : Type*} [Finite U] [Fintype C] {m r : ℕ}
    (pos : C → (Fin m × Fin m ↪ U))
    (h : Fintype.card C * 2 ^ (2 * m * r) < 2 ^ (m ^ 2)) :
    ∃ bits : U → ZMod 2, ∀ c : C, r < (cutBlock (pos c) bits).rank :=
  exists_binary_robust_blocks_of_card pos
    (lt_of_le_of_lt (Nat.mul_le_mul_left _ (binary_lowRank_card_le m r)) h)

/-! ### Counting with pivot rows -/

private theorem exists_spanning_rows {m r : ℕ} (hrm : r ≤ m)
    (A : Matrix (Fin m) (Fin m) (ZMod 2)) (hA : A.rank ≤ r) :
    ∃ s : Finset (Fin m), s.card = r ∧ ∀ i : Fin m,
      A.row i ∈ Submodule.span (ZMod 2) (Set.range fun j : s => A.row j) := by
  classical
  obtain ⟨b, hb, hspan, _⟩ := Submodule.exists_fun_fin_finrank_span_eq (ZMod 2) (Set.range A.row)
  choose ix hix using hb
  let t := Finset.univ.image ix
  have ht : t.card ≤ r := by
    calc
      t.card ≤ _ := Finset.card_image_le
      _ = A.rank := by simp [A.rank_eq_finrank_span_row]
      _ ≤ r := hA
  obtain ⟨s, hts, _, hs⟩ := Finset.exists_subsuperset_card_eq
    (Finset.subset_univ t) ht (by simpa using hrm)
  refine ⟨s, hs, fun i => ?_⟩
  apply Submodule.span_mono (s := Set.range b)
  · rintro v ⟨j, rfl⟩
    exact ⟨⟨ix j, hts (Finset.mem_image_of_mem _ (Finset.mem_univ j))⟩, hix j⟩
  · rw [hspan]
    exact Submodule.subset_span (Set.mem_range_self i)

private abbrev RowChoice (m r : ℕ) := ↥((Finset.univ : Finset (Fin m)).powersetCard r)

private abbrev RowCertificate (m r : ℕ) :=
  Σ s : RowChoice m r, (s.val → Fin m → ZMod 2) × (↥(s.valᶜ) → s.val → ZMod 2)

private def unpackRows {m r : ℕ} (w : RowCertificate m r) :
    Matrix (Fin m) (Fin m) (ZMod 2) := Matrix.of fun i j =>
  if hi : i ∈ w.1.val then w.2.1 ⟨i, hi⟩ j
  else ∑ k : w.1.val, w.2.2 ⟨i, Finset.mem_compl.mpr hi⟩ k * w.2.1 k j

private theorem compressRows {m r : ℕ} (hrm : r ≤ m) (a : LowRank m r) :
    ∃ w : RowCertificate m r, unpackRows w = a.val := by
  classical
  obtain ⟨s, hs, hspan⟩ := exists_spanning_rows hrm a.val a.property
  have hrep (i : Fin m) := (Submodule.mem_span_range_iff_exists_fun (ZMod 2)).mp (hspan i)
  choose coeff hcoeff using hrep
  let choice : RowChoice m r := ⟨s, Finset.mem_powersetCard.mpr ⟨Finset.subset_univ _, hs⟩⟩
  refine ⟨⟨choice, (fun k j => a.val k j), fun i => coeff i⟩, ?_⟩
  ext i j
  by_cases hi : i ∈ s
  · simp [unpackRows, choice, hi]
  · simpa [unpackRows, choice, hi, Finset.sum_apply] using congrFun (hcoeff i) j

/-- Coding the pivot rows and all coefficients of the other rows improves the
factor count to a rank-deficiency-square exponent. -/
theorem binary_lowRank_card_le_pivots {m r : ℕ} (hrm : r ≤ m) :
    Nat.card (LowRank m r) ≤ m.choose r * 2 ^ (r * m + (m - r) * r) := by
  classical
  let encode (a : LowRank m r) := (compressRows hrm a).choose
  have hi : Function.Injective encode := by
    intro a b hab
    apply Subtype.ext
    exact (compressRows hrm a).choose_spec.symm.trans
      ((congrArg unpackRows hab).trans (compressRows hrm b).choose_spec)
  have hsize (s : RowChoice m r) : s.val.card = r := (Finset.mem_powersetCard.mp s.property).2
  have hc := Fintype.card_le_of_injective _ hi
  have hpayload (s : RowChoice m r) :
      Fintype.card ((s.val → Fin m → ZMod 2) × (↥(s.valᶜ) → s.val → ZMod 2)) =
        2 ^ (r * m + (m - r) * r) := by
    simp [hsize, ZMod.card, pow_add, pow_mul, Nat.mul_comm]
  simpa only [Nat.card_eq_fintype_card, RowCertificate, Fintype.card_sigma, hpayload,
    Finset.sum_const, Finset.card_univ, nsmul_eq_mul, RowChoice, Fintype.card_coe,
    Finset.card_powersetCard, Fintype.card_fin, Nat.cast_id] using hc

/-- A single assignment achieves rank above `r` across every selected block as
soon as the squared rank deficiency outweighs the cut and pivot choices. -/
theorem exists_binary_robust_blocks_of_deficiency {U C : Type*} [Finite U] [Fintype C]
    {m r : ℕ} (hrm : r ≤ m) (pos : C → (Fin m × Fin m ↪ U))
    (h : Fintype.card C * m.choose r < 2 ^ ((m - r) ^ 2)) :
    ∃ bits : U → ZMod 2, ∀ c : C, r < (cutBlock (pos c) bits).rank := by
  apply exists_binary_robust_blocks_of_card pos
  apply lt_of_le_of_lt (Nat.mul_le_mul_left _ (binary_lowRank_card_le_pivots hrm))
  rw [← Nat.mul_assoc]
  have he : (m - r) ^ 2 + (r * m + (m - r) * r) = m ^ 2 := by
    obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hrm
    simp only [Nat.add_sub_cancel_left]
    ring
  simpa only [← pow_add, he] using Nat.mul_lt_mul_of_pos_right h
    (show 0 < 2 ^ (r * m + (m - r) * r) from Nat.pow_pos (by decide))

end RigorousNN.Autoregressive
