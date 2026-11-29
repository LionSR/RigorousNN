/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Combinatorics.Colex
public import Mathlib.Logic.Equiv.Fin.Basic
public import RigorousNN.Autoregressive.RetrievalMemory

/-!
# Bit-optimal retrieval with an additive linear-attention cache

An unnormalized scalar-value feature head sums positional keys times binary
values in unsigned integer accumulators. A query reads a dot product with the
cache. The final decoder has access to the queried address. Packing successive
bits into distinct powers of two within each cache cell realizes the full
information-theoretic capacity of this model with exact finite arithmetic.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Retrieval

open Finset
open scoped BigOperators

/-- Cache of a scalar-value, unnormalized linear-attention head, before bounding
its word size. `K i r` is feature `r` of the key at position `i`. -/
def keyValueSum {n d : ℕ} (K : Fin n → Fin d → ℕ) (x : Fin n → Bool) (r : Fin d) : ℕ :=
  ∑ i, K i r * (x i).toNat

/-- A finite-precision feature head with an address-dependent output decoder.
`fits` ensures unsigned integer accumulation cannot overflow on any prefix,
since keys and values are nonnegative. -/
structure PackedHead (n d p : ℕ) where
  key : Fin n → Fin d → ℕ
  query : Fin n → Fin d → ℕ
  decode : Fin n → ℕ → Bool
  fits : ∀ x r, keyValueSum key x r < 2 ^ p

/-- The only prefix-dependent information retained by the feature head. -/
def PackedHead.cache {n d p : ℕ} (H : PackedHead n d p) (x : Fin n → Bool) :
    Fin d → Fin (2 ^ p) := fun r => ⟨keyValueSum H.key x r, H.fits x r⟩

/-- Query projection followed by the pointwise decoder. -/
def PackedHead.read {n d p : ℕ} (H : PackedHead n d p) (c : Fin d → Fin (2 ^ p))
    (i : Fin n) : Bool := H.decode i (∑ r, H.query i r * (c r).val)

/-- The packed key writes one positional power of two in its assigned row. -/
def positionalKey {n d p : ℕ} (slot : Fin n ↪ Fin d × Fin p) (i : Fin n)
    (r : Fin d) : ℕ :=
  if (slot i).1 = r then 2 ^ (slot i).2.val else 0

private def activeOffsets {n d p : ℕ} (slot : Fin n ↪ Fin d × Fin p) (x : Fin n → Bool)
    (r : Fin d) : Finset ℕ :=
  (univ.filter fun i => (slot i).1 = r ∧ x i = true).image fun i => (slot i).2.val

private lemma packed_sum {n d p : ℕ} (slot : Fin n ↪ Fin d × Fin p) (x : Fin n → Bool)
    (r : Fin d) : keyValueSum (positionalKey slot) x r = ∑ j ∈ activeOffsets slot x r, 2 ^ j := by
  have hinj : Set.InjOn (fun i => (slot i).2.val)
      ↑(univ.filter fun i => (slot i).1 = r ∧ x i = true) := by
    intro i hi j hj he
    exact slot.injective (Prod.ext ((mem_filter.mp hi).2.1.trans (mem_filter.mp hj).2.1.symm)
      (Fin.ext he))
  rw [activeOffsets, sum_image hinj, sum_filter]
  apply sum_congr rfl
  intro i _
  by_cases hr : (slot i).1 = r <;> cases x i <;> simp [positionalKey, hr]

private lemma mem_own_offset {n d p : ℕ} (slot : Fin n ↪ Fin d × Fin p) (x : Fin n → Bool)
    (i : Fin n) : (slot i).2.val ∈ activeOffsets slot x (slot i).1 ↔ x i = true := by
  constructor
  · intro h
    obtain ⟨j, hj, hbit⟩ := mem_image.mp h
    obtain ⟨hrow, hjbit⟩ := (mem_filter.mp hj).2
    have hji := slot.injective (Prod.ext hrow (Fin.ext hbit))
    simpa [hji] using hjbit
  · intro hx
    exact mem_image.mpr ⟨i, mem_filter.mpr ⟨mem_univ _, rfl, hx⟩, rfl⟩

/-- Positional powers-of-two keys, one-hot queries, and bit extraction. -/
def packedHead {n d p : ℕ} (slot : Fin n ↪ Fin d × Fin p) : PackedHead n d p where
  key := positionalKey slot
  query i r := if (slot i).1 = r then 1 else 0
  decode i z := z.testBit (slot i).2.val
  fits x r := by
    rw [packed_sum]
    apply Nat.geomSum_lt (by decide)
    intro j hj
    obtain ⟨i, _, rfl⟩ := mem_image.mp hj
    exact (slot i).2.isLt

/-- The dot product reads one cache cell, and its queried bit is exactly the
original value. Different positions occupy different bit offsets within a cell. -/
theorem packedHead_exact {n d p : ℕ} (slot : Fin n ↪ Fin d × Fin p) (x : Fin n → Bool)
    (i : Fin n) : (packedHead slot).read ((packedHead slot).cache x) i = x i := by
  simp only [PackedHead.read, PackedHead.cache, packedHead, ite_mul, one_mul, zero_mul,
    sum_ite_eq, mem_univ, ite_true, packed_sum]
  apply Bool.eq_iff_iff.mpr
  rw [← Nat.mem_bitIndices, ← List.mem_toFinset]
  simpa using mem_own_offset slot x i

/-- For exact indexed binary retrieval, `d` accumulators of `p` bits each are
necessary and sufficient precisely when `n ≤ d*p`, allowing the specified
nonlinear bit decoder. -/
theorem packed_linear_retrieval_iff (n d p : ℕ) :
    (∃ H : PackedHead n d p, ∀ x i, H.read (H.cache x) i = x i) ↔ n ≤ d * p := by
  constructor
  · rintro ⟨H, hH⟩
    have h := exact_states H.cache H.read hH
    simp only [Fintype.card_pi_const, Fintype.card_bool, Fintype.card_fin, ← Nat.pow_mul] at h
    simpa [Nat.mul_comm] using (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp h
  · intro h
    let slot := (Fin.castLEEmb h).trans finProdFinEquiv.symm.toEmbedding
    exact ⟨packedHead slot, packedHead_exact slot⟩

end RigorousNN.Autoregressive.Retrieval
