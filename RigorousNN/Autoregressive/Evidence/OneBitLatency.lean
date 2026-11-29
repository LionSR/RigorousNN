/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Evidence.VariableLatency

/-!
# Optimal actual read time with a single cached parity bit

Cache the parity of the entire bit table. For a query mask, read the smaller
of its support and its complement. The cache supplies the one correction
needed in the complement case. The decoder is exact and simultaneously
maximizes the probability of finishing by every cutoff among all exact
decoders with at most two prefill states.
-/


open scoped BigOperators
open RigorousNN.Autoregressive.Attention

namespace RigorousNN.Autoregressive.Evidence

private theorem binary_cases (a : ZMod 2) : a = 0 ∨ a = 1 := by
  exact (show ∀ t : Fin 2, t = 0 ∨ t = 1 from by decide) a

/-- The subset represented by a binary mask; uniform masks correspond to
uniform subsets, including the empty one. -/
def maskSupportEquiv (n : ℕ) : WalshIndex n ≃ Finset (Fin n) where
  toFun q := Finset.univ.filter fun i => q i = 1
  invFun u i := if i ∈ u then 1 else 0
  left_inv q := by
    funext i
    rcases binary_cases (q i) with h | h <;> simp [h]
  right_inv u := by ext i; by_cases h : i ∈ u <;> simp [h]

/-- Relate the parity sign matrix to addition of selected binary records. -/
theorem parity_eq_support_sum {n : ℕ} (x q : WalshIndex n) :
    parity x q = decide ((∑ i ∈ maskSupportEquiv n q, x i) ≠ 0) := by
  let z : ℕ := ∑ i, (x i).val * (q i).val
  have hw : walshRows id x q = (-1 : ℂ) ^ z := by
    simp [walshRows, z, Finset.prod_pow_eq_pow_sum]
  have hz : (z : ZMod 2) = ∑ i ∈ maskSupportEquiv n q, x i := by
    simp only [z, Nat.cast_sum, Nat.cast_mul, ZMod.natCast_zmod_val, maskSupportEquiv,
      Equiv.coe_fn_mk, Finset.sum_filter]
    exact Finset.sum_congr rfl fun i _ => by rcases binary_cases (q i) with h | h <;> simp [h]
  rw [← hz]
  by_cases h : Odd z
  · norm_num [parity, walshBit, hw, h.neg_one_pow, ZMod.natCast_ne_zero_iff_odd.mpr h]
  · have he : Even z := Nat.not_odd_iff_even.mp h
    simp [parity, walshBit, hw, he.neg_one_pow, he.natCast_zmod_two]

/-- Raw bit at an address. -/
def rawParityBit {n : ℕ} (x : WalshIndex n) (i : Fin n) : Bool := decide (x i ≠ 0)

/-- One cached binary value, computed before the mask is supplied. -/
def globalParity {n : ℕ} (x : WalshIndex n) : ZMod 2 := ∑ i, x i

private def listParityTree {I : Type*} (z : ZMod 2) : (d : ℕ) → List I → ReadTree I Bool d
  | 0, _ => .leaf (decide (z ≠ 0))
  | _ + 1, [] => .leaf (decide (z ≠ 0))
  | k + 1, i :: tail => .probe i (listParityTree z k tail) (listParityTree (z + 1) k tail)

private theorem listParityTree_run {I : Type*} (x : I → ZMod 2) (z : ZMod 2)
    (d : ℕ) (l : List I) (h : l.length ≤ d) :
    (listParityTree z d l).run (fun i => decide (x i ≠ 0)) =
      decide (z + (l.map x).sum ≠ 0) := by
  induction d generalizing l z with
  | zero =>
    have hl : l = [] := List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero h)
    simp [hl, listParityTree, ReadTree.run]
  | succ k ih =>
    cases l with
    | nil => simp [listParityTree, ReadTree.run]
    | cons i l =>
      have h' : l.length ≤ k := by simpa using h
      rcases binary_cases (x i) with hi | hi
      · simpa [listParityTree, ReadTree.run, hi] using ih z l h'
      · simpa [listParityTree, ReadTree.run, hi, add_assoc] using ih (z + 1) l h'

private theorem listParityTree_reads {I : Type*} (bits : I → Bool) (z : ZMod 2)
    (d : ℕ) (l : List I) (h : l.length ≤ d) : (listParityTree z d l).reads bits = l.length := by
  induction d generalizing l z with
  | zero =>
    have hl : l = [] := List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero h)
    simp [hl, listParityTree, ReadTree.reads]
  | succ k ih =>
    cases l with
    | nil => simp [listParityTree, ReadTree.reads]
    | cons i l =>
      have h' : l.length ≤ k := by simpa using h
      cases hi : bits i <;> simp [listParityTree, ReadTree.reads, hi, ih _ _ h']

private noncomputable def subsetTree {n : ℕ} (z : ZMod 2) (u : Finset (Fin n)) :
    ReadTree (Fin n) Bool n :=
  listParityTree z n u.toList

private theorem subsetTree_run {n : ℕ} (x : WalshIndex n) (z : ZMod 2) (u : Finset (Fin n)) :
    (subsetTree z u).run (rawParityBit x) = decide (z + (∑ i ∈ u, x i) ≠ 0) := by
  have h : u.toList.length ≤ n := by simpa using Finset.card_le_univ u
  have he : (u.toList.map x).sum = ∑ i ∈ u, x i := by
    simp
  change (listParityTree z n u.toList).run (fun i => decide (x i ≠ 0)) = _
  rw [listParityTree_run x z n u.toList h, he]

private theorem subsetTree_reads {n : ℕ} (bits : Fin n → Bool) (z : ZMod 2) (u : Finset (Fin n)) :
    (subsetTree z u).reads bits = u.card := by
  have h : u.toList.length ≤ n := by simpa using Finset.card_le_univ u
  simpa [subsetTree] using listParityTree_reads bits z n u.toList h

/-- Read the smaller side of the mask partition and use the cached parity if
the selected side was its complement. Ties use the mask itself. -/
noncomputable def oneBitProtocol {n : ℕ} (cache : ZMod 2) (q : WalshIndex n) :
    ReadTree (Fin n) Bool n :=
  let u := maskSupportEquiv n q
  if u.card ≤ uᶜ.card then subsetTree 0 u else subsetTree cache uᶜ

/-- Every query is answered exactly. -/
theorem oneBitProtocol_correct {n : ℕ} (x q : WalshIndex n) :
    (oneBitProtocol (globalParity x) q).run (rawParityBit x) = parity x q := by
  rw [parity_eq_support_sum]
  simp only [oneBitProtocol]
  split
  · simp [subsetTree_run]
  · rw [subsetTree_run, globalParity, ← Finset.sum_add_sum_compl (maskSupportEquiv n q) x,
      add_assoc]
    have hz (a : ZMod 2) : a + a = 0 := by rcases binary_cases a with rfl | rfl <;> decide
    rw [hz, add_zero]

/-- The actual number of reads is the Hamming distance to the nearer of the
zero and all-one masks, for every input and every query. -/
theorem oneBitProtocol_reads {n : ℕ} (cache : ZMod 2) (q : WalshIndex n) (bits : Fin n → Bool) :
    (oneBitProtocol cache q).reads bits =
      min (maskSupportEquiv n q).card (maskSupportEquiv n q)ᶜ.card := by
  simp only [oneBitProtocol]
  split <;> rename_i h
  · simp [subsetTree_reads, min_eq_left h]
  · simp [subsetTree_reads, min_eq_right (le_of_not_ge h)]


/-- Number of subsets at Hamming distance at most `r` from one of the two
opposite corners of the binary cube. This includes all dimensions and budgets. -/
theorem antipodal_count (I : Type*) [Fintype I] [DecidableEq I] (r : ℕ) :
    (Finset.univ.filter fun s : Finset I => min s.card sᶜ.card ≤ r).card =
      min (2 ^ Fintype.card I) (2 * binaryVolume (Fintype.card I) r) := by
  classical
  let lo := Finset.univ.filter fun s : Finset I => s.card ≤ r
  let hi := Finset.univ.filter fun s : Finset I => sᶜ.card ≤ r
  have e : {s : Finset I // sᶜ.card ≤ r} ≃ LowSupport I r :=
    { toFun := fun s => ⟨s.valᶜ, s.property⟩
      invFun := fun s => ⟨s.valᶜ, by simpa using s.property⟩
      left_inv := by intro s; ext i; simp
      right_inv := by intro s; ext i; simp }
  have hlo : lo.card = binaryVolume (Fintype.card I) r := by
    rw [← card_lowSupport I r]
    exact (Fintype.card_of_subtype lo (by simp [lo])).symm
  have hhi : hi.card = binaryVolume (Fintype.card I) r := by
    rw [← card_lowSupport I r, ← Fintype.card_congr e]
    exact (Fintype.card_of_subtype hi (by simp [hi])).symm
  have hunion : (Finset.univ.filter fun s : Finset I => min s.card sᶜ.card ≤ r) = lo ∪ hi := by
    ext s
    simp [lo, hi, min_le_iff]
  rw [hunion]
  by_cases hr : 2 * r < Fintype.card I
  · have hdisj : Disjoint lo hi := Finset.disjoint_left.mpr fun s hs ht => by
      have hl : s.card ≤ r := (Finset.mem_filter.mp hs).2
      have hh : sᶜ.card ≤ r := (Finset.mem_filter.mp ht).2
      have := s.card_add_card_compl
      omega
    have hu := Finset.card_le_univ (lo ∪ hi)
    rw [Finset.card_union_of_disjoint hdisj, hlo, hhi, ← two_mul, Fintype.card_finset] at hu
    rw [Finset.card_union_of_disjoint hdisj, hlo, hhi, ← two_mul, min_eq_right hu]
  · have hall : lo ∪ hi = Finset.univ := by
      ext s
      simp only [lo, hi, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
      have := s.card_add_card_compl
      omega
    have hu := Finset.card_union_le lo hi
    rw [hall, Finset.card_univ, Fintype.card_finset, hlo, hhi, ← two_mul] at hu
    rw [hall, Finset.card_univ, Fintype.card_finset, min_eq_left hu]

/-- Under independent uniform binary contexts and masks the explicit protocol
attains the cardinality bound at every read cutoff. -/
theorem oneBit_fastFraction (n r : ℕ) :
    fastFraction (globalParity (n := n)) rawParityBit oneBitProtocol r =
      (min (2 ^ n) (2 * binaryVolume n r) : ℕ) / (2 ^ n : ℝ) := by
  classical
  have hq : (∑ q : WalshIndex n,
        if min (maskSupportEquiv n q).card (maskSupportEquiv n q)ᶜ.card ≤ r then (1 : ℝ) else 0) =
      (min (2 ^ n) (2 * binaryVolume n r) : ℕ) := by
    rw [(maskSupportEquiv n).sum_comp (fun s => if min s.card sᶜ.card ≤ r then (1 : ℝ) else 0),
      Finset.sum_boole, antipodal_count]
    simp
  unfold fastFraction
  simp only [oneBitProtocol_reads, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
    ← Finset.mul_sum, hq]
  simp [WalshIndex]
  field_simp


private theorem fastFraction_le_one {X J S I : Type*} [Fintype X] [Nonempty X]
    [Fintype J] [Nonempty J] {d : ℕ}
    (encode : X → S) (read : X → I → Bool) (protocol : S → J → ReadTree I Bool d) (r : ℕ) :
    fastFraction encode read protocol r ≤ 1 := by
  unfold fastFraction
  apply (div_le_one (by positivity)).2
  calc
    _ ≤ ∑ _j : J, ∑ _x : X, (1 : ℝ) :=
      Finset.sum_le_sum fun j _ => Finset.sum_le_sum fun x _ => by split <;> norm_num
    _ = _ := by simp [mul_comm]

/-- Stochastic optimality of a single cached bit. Every exact protocol with at
most two states, any adaptive decoder, and any finite worst-case read budget
has no larger probability of finishing by `r` than this construction. -/
theorem oneBit_fastFraction_optimal {n d : ℕ} {S : Type*} [Fintype S] (hstates : Fintype.card S ≤ 2)
    (encode : WalshIndex n → S) (protocol : S → WalshIndex n → ReadTree (Fin n) Bool d)
    (correct : ∀ x q, (protocol (encode x) q).run (rawParityBit x) = parity x q) (r : ℕ) :
    fastFraction encode rawParityBit protocol r ≤
      fastFraction (globalParity (n := n)) rawParityBit oneBitProtocol r := by
  rw [oneBit_fastFraction]
  by_cases hr : 2 * binaryVolume n r ≤ 2 ^ n
  · rw [min_eq_right hr]
    have h := exact_fastFraction_le parity (parity_gram n) encode rawParityBit protocol correct r
    simp only [WalshIndex, Fintype.card_fin, Fintype.card_fun, ZMod.card,
      Nat.cast_pow, Nat.cast_ofNat] at h
    apply h.trans
    apply div_le_div_of_nonneg_right _ (by positivity)
    exact_mod_cast Nat.mul_le_mul_right (binaryVolume n r) hstates
  · rw [min_eq_left (le_of_not_ge hr)]
    simpa using fastFraction_le_one encode rawParityBit protocol r


/-- A finite binomial sum for the minimum expected read count at every length. -/
theorem oneBit_meanReads (n : ℕ) :
    meanReads (globalParity (n := n)) rawParityBit oneBitProtocol =
      ∑ r ∈ Finset.range n, (1 - (min (2 ^ n) (2 * binaryVolume n r) : ℕ) / (2 ^ n : ℝ)) := by
  rw [meanReads_eq_tail (le_refl n)]
  simp only [oneBit_fastFraction]

/-- The same one-bit protocol minimizes the expected number of actual reads,
including against protocols with a larger worst-case read budget. -/
theorem oneBit_meanReads_optimal {n d : ℕ} {S : Type*} [Fintype S] (hstates : Fintype.card S ≤ 2)
    (encode : WalshIndex n → S) (protocol : S → WalshIndex n → ReadTree (Fin n) Bool d)
    (correct : ∀ x q, (protocol (encode x) q).run (rawParityBit x) = parity x q) :
    meanReads (globalParity (n := n)) rawParityBit oneBitProtocol ≤
      meanReads encode rawParityBit protocol := by
  rw [meanReads_eq_tail (Nat.le_max_left n d), meanReads_eq_tail (Nat.le_max_right n d)]
  exact Finset.sum_le_sum fun r _ =>
    sub_le_sub_left (oneBit_fastFraction_optimal hstates encode protocol correct r) 1

end RigorousNN.Autoregressive.Evidence
