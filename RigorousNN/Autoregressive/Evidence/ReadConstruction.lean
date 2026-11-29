/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.FieldTheory.Finiteness
public import Mathlib.LinearAlgebra.FreeModule.Finite.Matrix
public import Mathlib.LinearAlgebra.Matrix.Dual
public import Mathlib.LinearAlgebra.Matrix.Rank
public import Mathlib.Algebra.Field.ZMod
public import Mathlib.Data.Fintype.Pi

/-!
# A perfect one-read protocol for binary masked parity

Index the raw bits by the nonzero binary vectors of length `s`. The query is a
mask on these positions. Its syndrome is computed from the mask alone and
either vanishes or names a single raw position. Removing that position leaves
a query in the parity-check kernel, whose evaluations can be cached with
`2^s - 1 - s` binary symbols. This is the radius-one Hamming code construction.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.HammingRead

open Matrix
open scoped BigOperators

/-- The raw coordinates are the `2^s - 1` nonzero binary syndrome vectors. -/
abbrev Position (s : ℕ) := {v : Fin s → ZMod 2 // v ≠ 0}

/-- Each column is its own nonzero address. -/
def checkMatrix (s : ℕ) : Matrix (Fin s) (Position s) (ZMod 2) := fun j i => i.val j

/-- The cache stores the input's pairing with the kernel of this parity check. -/
abbrev Code (s : ℕ) := (checkMatrix s).mulVecLin.ker

/-- A possible single raw read contributes either a coordinate vector or zero
to the mask. -/
def correction {s : ℕ} : Option (Position s) → Position s → ZMod 2
  | none => 0
  | some i => Pi.single i 1

/-- The query determines its optional read address before inspecting any data. -/
def probe {s : ℕ} (q : Position s → ZMod 2) : Option (Position s) :=
  if h : (checkMatrix s).mulVec q = 0 then none else some ⟨_, h⟩

private theorem syndrome_correction {s : ℕ} (q : Position s → ZMod 2) :
    (checkMatrix s).mulVec (correction (probe q)) = (checkMatrix s).mulVec q := by
  classical
  unfold probe
  split
  · rename_i h
    simp [correction, h]
  · simp only [correction, Matrix.mulVec_single_one]
    rfl

/-- Removing the addressed position gives a kernel mask. -/
def center {s : ℕ} (q : Position s → ZMod 2) : Code s :=
  ⟨q - correction (probe q), by
    rw [LinearMap.mem_ker, map_sub, sub_eq_zero]
    exact (syndrome_correction q).symm⟩

/-- A cached state is a linear functional on the kernel. -/
abbrev State (s : ℕ) := Module.Dual (ZMod 2) (Code s)

/-- Prefill the cache with the data's pairing on the code. -/
noncomputable def encode {s : ℕ} (x : Position s → ZMod 2) : State s :=
  (dotProductEquiv (ZMod 2) (Position s) x).comp (Code s).subtype

/-- The raw reply returns zero for an empty request and exactly one input bit
for a nonempty one. -/
def reply {ι : Type*} (x : ι → ZMod 2) : Option ι → ZMod 2
  | none => 0
  | some i => x i

private theorem pairing_correction {s : ℕ} (x : Position s → ZMod 2)
    (i : Option (Position s)) : x ⬝ᵥ correction i = reply x i := by
  cases i <;> simp [correction, reply]

/-- Decode using the cache and the reply at the query-selected address. -/
def decode {s : ℕ} (cache : State s) (q : Position s → ZMod 2) (raw : ZMod 2) : ZMod 2 :=
  cache (center q) + raw

/-- One optional raw read suffices for every input and every independently
chosen binary mask. -/
theorem decode_correct {s : ℕ} (x q : Position s → ZMod 2) :
    decode (encode x) q (reply x (probe q)) = x ⬝ᵥ q := by
  change x ⬝ᵥ (q - correction (probe q)) + reply x (probe q) = _
  rw [dotProduct_sub, pairing_correction, sub_add_cancel]

/-- The number of addressable raw input bits. -/
theorem position_card (s : ℕ) : Fintype.card (Position s) = 2 ^ s - 1 := by
  classical
  rw [show Fintype.card (Position s) =
    Fintype.card {v : Fin s → ZMod 2 // ¬ v = 0} from rfl, Fintype.card_subtype_compl]
  simp [ZMod.card]

private theorem check_surjective (s : ℕ) :
    Function.Surjective (checkMatrix s).mulVecLin := by
  intro v
  by_cases h : v = 0
  · exact ⟨0, by simp [h]⟩
  · refine ⟨Pi.single (⟨v, h⟩ : Position s) 1, ?_⟩
    change (checkMatrix s).mulVec _ = v
    rw [Matrix.mulVec_single_one]
    rfl

/-- Rank-nullity removes one dimension per independent syndrome constraint. -/
theorem code_finrank (s : ℕ) : Module.finrank (ZMod 2) (Code s) = 2 ^ s - 1 - s := by
  have h := (checkMatrix s).mulVecLin.finrank_range_add_finrank_ker
  rw [(LinearMap.range_eq_top.mpr (check_surjective s)), finrank_top,
    Module.finrank_pi, Module.finrank_pi, Fintype.card_fin, position_card] at h
  change s + Module.finrank (ZMod 2) (Code s) = 2 ^ s - 1 at h
  omega

/-- Number of words in the binary Hamming code. -/
theorem code_card (s : ℕ) : Nat.card (Code s) = 2 ^ (2 ^ s - 1 - s) := by
  rw [Module.natCard_eq_pow_finrank (K := ZMod 2), Nat.card_eq_fintype_card,
    ZMod.card, code_finrank]

/-- The cache dimension is the number of raw bits minus the syndrome length. -/
theorem state_finrank (s : ℕ) :
    Module.finrank (ZMod 2) (State s) = 2 ^ s - 1 - s := by
  change Module.finrank (ZMod 2) (Code s →ₗ[ZMod 2] ZMod 2) = _
  rw [Module.finrank_linearMap_self, code_finrank]

/-- The whole cache, including its decoder, needs at most
`2^s - 1 - s` data-dependent bits. -/
theorem state_card (s : ℕ) : Nat.card (State s) = 2 ^ (2 ^ s - 1 - s) := by
  rw [Module.natCard_eq_pow_finrank (K := ZMod 2), Nat.card_eq_fintype_card,
    ZMod.card, state_finrank]

/-- A linear prefill cache in ordinary binary coordinates, with an optional raw
read whose address is a function of the query alone. -/
structure OneRead (n bits : ℕ) where
  cache : (Fin n → ZMod 2) →ₗ[ZMod 2] (Fin bits → ZMod 2)
  address : (Fin n → ZMod 2) → Option (Fin n)
  answer : (Fin bits → ZMod 2) → (Fin n → ZMod 2) → ZMod 2 → ZMod 2
  correct (x q : Fin n → ZMod 2) :
    answer (cache x) q (reply x (address q)) = x ⬝ᵥ q

/-- Linear dependence of the kernel cache on the input. -/
noncomputable def encodeLinear (s : ℕ) :
    (Position s → ZMod 2) →ₗ[ZMod 2] State s :=
  (LinearMap.lcomp (ZMod 2) (ZMod 2) (Code s).subtype).comp
    (dotProductEquiv (ZMod 2) (Position s)).toLinearMap

/-- Splitting the compactly coded block from its uncoded tail preserves the requested parity. -/
theorem dot_split {s p n : ℕ} (e : Position s ⊕ Fin p ≃ Fin n)
    (x q : Fin n → ZMod 2) :
    (x ∘ e ∘ Sum.inl) ⬝ᵥ (q ∘ e ∘ Sum.inl) +
      (x ∘ e ∘ Sum.inr) ⬝ᵥ (q ∘ e ∘ Sum.inr) = x ⬝ᵥ q := by
  rw [← comp_equiv_dotProduct_comp_equiv x q e]
  simp [dotProduct, Fintype.sum_sum_type, Function.comp_def]

/-- At every input length `n`, a linear cache of `n - floor(log₂(n+1))`
binary symbols suffices for exact recovery of every parity with one raw
probe. Use a perfect Hamming block and cache the leftover coordinates. -/
noncomputable def oneRead (n : ℕ) : OneRead n (n - (n + 1).log2) := by
  classical
  let s := (n + 1).log2
  let p := n - (2 ^ s - 1)
  have blockFits : 2 ^ s ≤ n + 1 := Nat.log2_self_le (Nat.succ_ne_zero _)
  have parityFits : s < 2 ^ s := Nat.lt_two_pow_self
  let e : Position s ⊕ Fin p ≃ Fin n := Fintype.equivFinOfCardEq (by
    rw [Fintype.card_sum, position_card, Fintype.card_fin]
    dsimp [p]
    omega)
  let left := LinearMap.funLeft (ZMod 2) (ZMod 2) (e ∘ Sum.inl)
  let right := LinearMap.funLeft (ZMod 2) (ZMod 2) (e ∘ Sum.inr)
  let pack : (State s × (Fin p → ZMod 2)) ≃ₗ[ZMod 2] (Fin (n - s) → ZMod 2) :=
    LinearEquiv.ofFinrankEq _ _ (by
      rw [Module.finrank_prod, state_finrank, Module.finrank_pi, Module.finrank_pi,
        Fintype.card_fin, Fintype.card_fin]
      dsimp [p]
      omega)
  refine {
    cache := pack.toLinearMap.comp (((encodeLinear s).comp left).prod right)
    address := fun q => (probe (left q)).map (e ∘ Sum.inl)
    answer := fun cache q raw =>
      decode (pack.symm cache).1 (left q) raw + (pack.symm cache).2 ⬝ᵥ right q
    correct := ?_ }
  intro x q
  have raw_eq : reply x ((probe (left q)).map (e ∘ Sum.inl)) =
      reply (left x) (probe (left q)) := by
    cases probe (left q) <;> rfl
  change decode (pack.symm (pack _)).1 _ _ + (pack.symm (pack _)).2 ⬝ᵥ _ = _
  rw [pack.symm_apply_apply, raw_eq]
  change decode (encode (left x)) (left q) (reply (left x) (probe (left q))) + _ = _
  rw [decode_correct]
  exact dot_split e x q

end RigorousNN.Autoregressive.HammingRead
