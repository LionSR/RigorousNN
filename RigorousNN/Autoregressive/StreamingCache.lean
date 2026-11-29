/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SoftmaxPerturbation
public import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Data.List.OfFn
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# A deterministic mergeable streaming softmax cache

Each arriving key chooses a dictionary cell. The cache stores the number of
tokens and the signed sum of discretized value coordinates within each cell.
At query time these suffice for exact attention over the encoded tokens.
Integer addition makes merging independent of partition and ordering. A known
outgoing block can be subtracted without accumulating roundoff. Separate
theorems compare this integer-state computation to ordinary data-dependent
dot-product softmax on the original prefix.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Streaming

/-- Encoded key and fixed-point value vector of an input token. -/
abbrev Record (B V : ℕ) := Fin B × (Fin V → ℤ)

/-- The query-independent integer state. A new query does not revisit old
keys or values. All value coordinates share the same count table. -/
structure Cache (B V : ℕ) where
  count : Fin B → ℕ
  total : Fin B → Fin V → ℤ

/-- Empty stream. -/
def Cache.empty {B V : ℕ} : Cache B V := ⟨0, 0⟩

/-- Pointwise addition merges independent blocks. -/
def Cache.merge {B V : ℕ} (s t : Cache B V) : Cache B V :=
  ⟨fun b => s.count b + t.count b, fun b j => s.total b j + t.total b j⟩

/-- Subtract a known outgoing block. Count subtraction is exact when that
block is contained in the current state, as in a sliding-window update. -/
def Cache.remove {B V : ℕ} (s old : Cache B V) : Cache B V :=
  ⟨fun b => s.count b - old.count b, fun b j => s.total b j - old.total b j⟩

/-- State update from one encoded token. -/
def Cache.one {B V : ℕ} (r : Record B V) : Cache B V :=
  ⟨fun b => if b = r.1 then 1 else 0, fun b j => if b = r.1 then r.2 j else 0⟩

/-- Incremental insertion. -/
def Cache.push {B V : ℕ} (s : Cache B V) (r : Record B V) := s.merge (.one r)

theorem Cache.extensional {B V : ℕ} {s t : Cache B V}
    (hc : ∀ b, s.count b = t.count b) (hv : ∀ b j, s.total b j = t.total b j) : s = t := by
  cases s; cases t; congr <;> funext <;> solve | apply hc | apply hv

@[simp] theorem Cache.merge_empty {B V : ℕ} (s : Cache B V) : s.merge .empty = s :=
  extensional (by simp [merge, empty]) (by simp [merge, empty])

@[simp] theorem Cache.empty_merge {B V : ℕ} (s : Cache B V) : empty.merge s = s :=
  extensional (by simp [merge, empty]) (by simp [merge, empty])

theorem Cache.merge_comm {B V : ℕ} (s t : Cache B V) : s.merge t = t.merge s :=
  extensional (fun _ => Nat.add_comm ..) (fun _ _ => Int.add_comm ..)

theorem Cache.merge_assoc {B V : ℕ} (s t u : Cache B V) :
    (s.merge t).merge u = s.merge (t.merge u) :=
  extensional (fun _ => Nat.add_assoc ..) (fun _ _ => Int.add_assoc ..)

@[simp] theorem Cache.remove_left {B V : ℕ} (s t : Cache B V) : (s.merge t).remove s = t :=
  extensional (by simp [merge, remove]) (by simp [merge, remove])

/-- Batch semantics for a chronological list. The append and fold theorems
identify it with actual left-to-right streaming updates. -/
def summarize {B V : ℕ} : List (Record B V) → Cache B V
  | [] => .empty
  | r :: rs => (Cache.one r).merge (summarize rs)

theorem summarize_append {B V : ℕ} (a b : List (Record B V)) :
    summarize (a ++ b) = (summarize a).merge (summarize b) := by
  induction a with
  | nil => simp [summarize]
  | cons r l ih => simp [summarize, ih, Cache.merge_assoc]

theorem fold_push {B V : ℕ} (s : Cache B V) (a : List (Record B V)) :
    a.foldl Cache.push s = s.merge (summarize a) := by
  induction a generalizing s with
  | nil => simp [summarize]
  | cons r l ih => simp [Cache.push, summarize, ih, Cache.merge_assoc]

theorem summarize_permutation {B V : ℕ} {a b : List (Record B V)} (h : a.Perm b) :
    summarize a = summarize b := by
  induction h with
  | nil => rfl
  | cons r _ ih => simp [summarize, ih]
  | swap a b l =>
    simp only [summarize, ← Cache.merge_assoc]
    rw [Cache.merge_comm (Cache.one a) (Cache.one b)]
  | trans _ _ ih ih' => exact ih.trans ih'

/-- Sliding a window by replacing any outgoing prefix with a new suffix
gives exactly its batch state. This interface requires the outgoing block. -/
theorem slide_exact {B V : ℕ} (old kept next : List (Record B V)) :
    ((summarize (old ++ kept)).remove (summarize old)).merge (summarize next) =
      summarize (kept ++ next) := by simp [summarize_append]

/-- Returned rational value when the query produces positive integer weights
and values use 1/M units. All accumulation before the last division is integral. -/
def Cache.readRat {B V : ℕ} (s : Cache B V) (w : Fin B → ℕ) (M : ℕ) (j : Fin V) : ℚ :=
  let numerator : ℤ := ∑ b, (w b : ℤ) * s.total b j
  let denominator : ℕ := M * ∑ b, w b * s.count b
  (numerator : ℚ) / denominator

/-- Evaluation with real kernel weights, on the same executable integer state. -/
noncomputable def Cache.read {B V : ℕ} (s : Cache B V) (w : Fin B → ℝ) (M : ℕ)
    (j : Fin V) : ℝ :=
  (∑ b, w b * (s.total b j : ℝ)) / ((M : ℝ) * ∑ b, w b * (s.count b : ℝ))

theorem Cache.readRat_cast {B V : ℕ} (s : Cache B V) (w : Fin B → ℕ) (M : ℕ) (j : Fin V) :
    ((s.readRat w M j : ℚ) : ℝ) = s.read (fun b => (w b : ℝ)) M j := by
  simp [readRat, read]

private theorem sum_count_weights {B V : ℕ} (w : Fin B → ℝ) (rs : List (Record B V)) :
    (∑ b, w b * ((summarize rs).count b : ℝ)) = (rs.map (fun r => w r.1)).sum := by
  induction rs with
  | nil => simp [summarize, Cache.empty]
  | cons r l ih =>
    simp only [summarize, Cache.merge, Cache.one, Nat.cast_add, Nat.cast_ite, Nat.cast_one,
      Nat.cast_zero, mul_add, Finset.sum_add_distrib, ih, List.map_cons, List.sum_cons]
    simp [mul_ite]

private theorem sum_total_weights {B V : ℕ} (w : Fin B → ℝ) (rs : List (Record B V))
    (j : Fin V) : (∑ b, w b * ((summarize rs).total b j : ℝ)) =
      (rs.map (fun r => w r.1 * (r.2 j : ℝ))).sum := by
  induction rs with
  | nil => simp [summarize, Cache.empty]
  | cons r l ih =>
    simp only [summarize, Cache.merge, Cache.one, Int.cast_add, Int.cast_ite, Int.cast_zero,
      mul_add, Finset.sum_add_distrib, ih, List.map_cons, List.sum_cons]
    simp [mul_ite]

/-- Fixed-point scalar quantization with ties rounded toward positive infinity. -/
noncomputable def units (M : ℕ) (x : ℝ) : ℤ := ⌊(M : ℝ) * x + 1 / 2⌋

theorem units_accuracy (M : ℕ) (hM : 0 < M) (x : ℝ) :
    |(units M x : ℝ) / M - x| ≤ 1 / (2 * (M : ℝ)) := by
  have hm : (0 : ℝ) < M := by exact_mod_cast hM
  have hl := Int.floor_le ((M : ℝ) * x + 1 / 2)
  have hu := Int.lt_floor_add_one ((M : ℝ) * x + 1 / 2)
  change (units M x : ℝ) ≤ _ at hl
  change _ < (units M x : ℝ) + 1 at hu
  rw [abs_le]
  constructor <;> field_simp [hm.ne', hm] <;> linarith only [hl, hu]

theorem units_bounded (M : ℕ) (x : ℝ) (hx : |x| ≤ 1) :
    -(M : ℤ) ≤ units M x ∧ units M x ≤ M := by
  have hl := Int.floor_le ((M : ℝ) * x + 1 / 2)
  have hu := Int.lt_floor_add_one ((M : ℝ) * x + 1 / 2)
  change (units M x : ℝ) ≤ _ at hl
  change _ < (units M x : ℝ) + 1 at hu
  have h₀ : (0 : ℝ) ≤ M := Nat.cast_nonneg _
  have hlow := mul_le_mul_of_nonneg_left (abs_le.mp hx).1 h₀
  have hupp := mul_le_mul_of_nonneg_left (abs_le.mp hx).2 h₀
  constructor
  · by_contra! h
    have he : (units M x : ℤ) + 1 ≤ -(M : ℤ) := by omega
    have he' : (units M x : ℝ) + 1 ≤ -(M : ℝ) := by exact_mod_cast he
    linarith
  · by_contra! h
    have he : (M : ℤ) + 1 ≤ units M x := by omega
    have he' : (M : ℝ) + 1 ≤ (units M x : ℝ) := by exact_mod_cast he
    linarith

/-- The key and value maps can depend on the arriving token (including a hidden
state supplied by a previous layer). Only their encoded contributions persist. -/
noncomputable def encode {T : Type*} {B V : ℕ} (cell : T → Fin B)
    (value : T → Fin V → ℝ) (M : ℕ) (t : T) : Record B V :=
  (cell t, fun j => units M (value t j))

/-- Exact cache-to-attention identity on a data-dependent stream. -/
theorem read_history {B V n : ℕ} (rs : Fin n → Record B V) (w : Fin B → ℝ)
    (M : ℕ) (j : Fin V) :
    (summarize (List.ofFn rs)).read w M j =
      mean (fun i => w (rs i).1) (fun i => ((rs i).2 j : ℝ) / M) := by
  rw [Cache.read, sum_count_weights, sum_total_weights, mean]
  simp only [← List.ofFn_comp', List.sum_ofFn]
  simp only [div_eq_mul_inv, mul_inv_rev, ← mul_assoc, ← Finset.sum_mul]
  ring

/-- A per-coordinate uniform approximation to full positive-temperature softmax
at every nonempty prefix and for each current query, independent of its length. -/
theorem cache_softmax_error {T : Type*} {B V n : ℕ} [Nonempty (Fin n)]
    (token : Fin n → T) (cell : T → Fin B) (value : T → Fin V → ℝ) (M : ℕ) (hM : 0 < M)
    (score : T → ℝ) (compressedScore : Fin B → ℝ) (shift δ : ℝ) (hδ : 0 ≤ δ)
    (hs : ∀ i, |compressedScore (cell (token i)) - (score (token i) + shift)| ≤ δ)
    (j : Fin V) (hv : ∀ i, |value (token i) j| ≤ 1) :
    |(summarize (List.ofFn fun i => encode cell value M (token i))).read
        (fun b => Real.exp (compressedScore b)) M j -
      softmaxAverage (fun i => score (token i)) (fun i => value (token i) j)| ≤
        1 / (2 * (M : ℝ)) + 2 * ((Real.exp δ - 1) / (Real.exp δ + 1)) := by
  rw [read_history]
  exact softmax_perturbation _ _ _ _ shift δ _ hδ hs hv
    (fun i => units_accuracy M hM (value (token i) j))

/-- For every reachable bucket, the absolute numerator is at most the
value-unit bound times that bucket's count. -/
theorem summary_bounds {B V : ℕ} (M : ℕ) (rs : List (Record B V))
    (hM : ∀ r ∈ rs, ∀ j, -(M : ℤ) ≤ r.2 j ∧ r.2 j ≤ M) (b : Fin B) :
    (summarize rs).count b ≤ rs.length ∧
      ∀ j, -((M : ℤ) * (summarize rs).count b) ≤ (summarize rs).total b j ∧
        (summarize rs).total b j ≤ (M : ℤ) * (summarize rs).count b := by
  induction rs with
  | nil => simp [summarize, Cache.empty]
  | cons r rs ih =>
    have hi := ih (fun u hu j => hM u (List.mem_cons_of_mem _ hu) j)
    have hr (j : Fin V) := hM r List.mem_cons_self j
    by_cases hb : b = r.1
    · simp only [summarize, Cache.merge, Cache.one, ite_eq_left hb, List.length_cons,
        Nat.cast_add, Nat.cast_one]
      refine ⟨by omega, fun j => ?_⟩
      constructor <;> linarith [(hi.2 j).1, (hi.2 j).2, (hr j).1, (hr j).2]
    · simp only [summarize, Cache.merge, Cache.one, ite_eq_right hb, zero_add, List.length_cons]
      exact ⟨by omega, hi.2⟩

/-- A finite storage layout for streams of at most N records with value
coordinates in signed units between −M and M. -/
abbrev PackedCache (B V M N : ℕ) :=
  (Fin B → Fin (N + 1)) × (Fin B → Fin V → Fin (2 * M * N + 1))

/-- Exact number of possible codes in the displayed layout. -/
theorem packedCache_card (B V M N : ℕ) :
    Fintype.card (PackedCache B V M N) = (N + 1) ^ B * ((2 * M * N + 1) ^ V) ^ B := by
  simp [PackedCache]

/-- Decode a finite layout whose signed sums are offset by M times N. -/
def unpack {B V M N : ℕ} (s : PackedCache B V M N) : Cache B V :=
  ⟨fun b => (s.1 b).val, fun b j => ((s.2 b j).val : ℤ) - (M : ℤ) * N⟩

/-- Every reachable state at horizon N has a lossless packed representation.
The value counters require O(log(NM+1)) bits apiece. -/
theorem summary_packable {B V : ℕ} (M N : ℕ) (rs : List (Record B V)) (hlen : rs.length ≤ N)
    (hu : ∀ r ∈ rs, ∀ j, -(M : ℤ) ≤ r.2 j ∧ r.2 j ≤ M) :
    ∃ s : PackedCache B V M N, unpack s = summarize rs := by
  let raw := summarize rs
  have hc (b : Fin B) : raw.count b ≤ N := (summary_bounds M rs hu b).1.trans hlen
  have hv (b : Fin B) (j : Fin V) :
      -((M : ℤ) * N) ≤ raw.total b j ∧ raw.total b j ≤ (M : ℤ) * N := by
    have hbound := (summary_bounds M rs hu b).2 j
    have hm := mul_le_mul_of_nonneg_left (by exact_mod_cast hc b :
      ((raw.count b : ℕ) : ℤ) ≤ N) (Int.natCast_nonneg M)
    exact ⟨(neg_le_neg hm).trans hbound.1, hbound.2.trans hm⟩
  let z (b : Fin B) (j : Fin V) := raw.total b j + (M : ℤ) * N
  have hz (b : Fin B) (j : Fin V) : ((z b j).toNat : ℤ) = z b j :=
    Int.toNat_of_nonneg (by dsimp [z]; linarith [(hv b j).1])
  have hz' (b : Fin B) (j : Fin V) : (z b j).toNat < 2 * M * N + 1 := by
    have hi : ((z b j).toNat : ℤ) < ((2 * M * N + 1 : ℕ) : ℤ) := by
      rw [hz]; dsimp [z]; linarith [(hv b j).2]
    exact_mod_cast hi
  refine ⟨(fun b => ⟨raw.count b, Nat.lt_succ_of_le (hc b)⟩,
    fun b j => ⟨(z b j).toNat, hz' b j⟩), Cache.extensional (fun _ => rfl) ?_⟩
  intro b j
  change ((z b j).toNat : ℤ) - (M : ℤ) * N = raw.total b j
  rw [hz]
  exact add_sub_cancel_right ..

/-- Quantizing the values of a bounded stream establishes the packed-memory
bound automatically. No stream needs a list of its earlier keys at query time. -/
theorem encoded_prefix_packable {T : Type*} {B V : ℕ} (cell : T → Fin B)
    (value : T → Fin V → ℝ) (M N : ℕ) (stream : List T) (hlen : stream.length ≤ N)
    (hv : ∀ t ∈ stream, ∀ j, |value t j| ≤ 1) :
    ∃ s : PackedCache B V M N, unpack s = summarize (stream.map (encode cell value M)) := by
  apply summary_packable M N _ (by simpa using hlen)
  intro r hr j
  obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hr
  exact units_bounded M (value t j) (hv t ht j)

end RigorousNN.Autoregressive.Streaming
