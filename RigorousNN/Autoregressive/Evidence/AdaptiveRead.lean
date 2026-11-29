/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Basic.Complex.Basic
public import Mathlib.Data.Fintype.Powerset
public import Mathlib.Data.Fintype.Prod
public import Mathlib.LinearAlgebra.Matrix.Rank

/-!
# Adaptive binary reads after a finite summary

A query chooses a decision tree after it sees a stored summary. Each node
reads one addressed bit and each child may choose a different next address.
An arbitrary numerical recoding of the leaf labels factors through a fixed
dictionary of square-free bit monomials of degree at most the read budget.
For a summary with `S` states this bounds the rank by `S` times the size of
a binary Hamming ball. The stored summary is an arbitrary function.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Evidence

open scoped BigOperators

/-- A decision tree with room for at most `r` binary reads from addresses `I`.
A leaf can stop early, and a branch selects its descendants using its reply. -/
inductive ReadTree (I O : Type*) : ℕ → Type _ where
  | leaf {r : ℕ} (value : O) : ReadTree I O r
  | probe {r : ℕ} (address : I) (zero one : ReadTree I O r) : ReadTree I O (r + 1)

/-- Run the decoder against a table of bits. -/
def ReadTree.run {I O : Type*} {r : ℕ} (tree : ReadTree I O r) (bits : I → Bool) : O :=
  match tree with
  | .leaf value => value
  | .probe i zero one => if bits i then one.run bits else zero.run bits

/-- Supports of square-free bit monomials of degree at most `r`. -/
abbrev LowSupport (I : Type*) (r : ℕ) := {u : Finset I // u.card ≤ r}

/-- The binary Hamming ball volume, allowing budgets larger than the dimension. -/
def binaryVolume (n r : ℕ) : ℕ := ∑ k ∈ Finset.range (r + 1), n.choose k

/-- Sum any weight depending only on the size of a low-degree support. -/
theorem sum_lowSupport_by_size (I : Type*) [Fintype I] (r : ℕ) (f : ℕ → ℕ) :
    (∑ u : LowSupport I r, f u.val.card) =
      ∑ k ∈ Finset.range (r + 1), (Fintype.card I).choose k * f k := by
  classical
  let e : LowSupport I r ≃ (k : Fin (r + 1)) × {s : Finset I // s.card = k.val} :=
    { toFun := fun s => ⟨⟨s.val.card, Nat.lt_succ_of_le s.property⟩, s.val, rfl⟩
      invFun := fun ⟨k, s⟩ => ⟨s.val, s.property.le.trans (Nat.le_of_lt_succ k.isLt)⟩
      left_inv := fun _ => rfl
      right_inv := by
        rintro ⟨⟨k, hk⟩, ⟨s, hs⟩⟩
        change s.card = k at hs
        subst k
        rfl }
  calc
    _ = ∑ t : (k : Fin (r + 1)) × {s : Finset I // s.card = k.val}, f t.1.val :=
      Fintype.sum_equiv e _ _ (fun _ => rfl)
    _ = _ := by
      simp only [Fintype.sum_sigma, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
        Fintype.card_finset_len]
      exact Fin.sum_univ_eq_sum_range (fun k => (Fintype.card I).choose k * f k) (r + 1)

theorem card_lowSupport (I : Type*) [Fintype I] (r : ℕ) :
    Fintype.card (LowSupport I r) = binaryVolume (Fintype.card I) r := by
  simpa [binaryVolume] using sum_lowSupport_by_size I r (fun _ => 1)

/-- A square-free bit monomial equals one exactly when its support consists of set bits. -/
def bitMonomial {I : Type*} (bits : I → Bool) (u : Finset I) : ℂ :=
  if ∀ i ∈ u, bits i = true then 1 else 0

private theorem bitMonomial_insert {I : Type*} [DecidableEq I]
    (bits : I → Bool) (i : I) (u : Finset I) :
    bitMonomial bits (insert i u) = if bits i then bitMonomial bits u else 0 := by
  cases hi : bits i <;> simp [bitMonomial, hi]

/-- Push coefficients along a map between finite dictionaries. Distinct source
features with the same destination contribute to the same coefficient. -/
def pushCoeff {A B : Type*} [Fintype A] [DecidableEq B]
    (f : A → B) (w : A → ℂ) (b : B) : ℂ :=
  ∑ a, if f a = b then w a else 0

theorem sum_pushCoeff {A B : Type*} [Fintype A] [Fintype B] [DecidableEq B]
    (f : A → B) (w : A → ℂ) (v : B → ℂ) :
    ∑ b, v b * pushCoeff f w b = ∑ a, v (f a) * w a := by
  classical
  simp_rw [pushCoeff, Finset.mul_sum, mul_ite, mul_zero]
  rw [Finset.sum_comm]
  simp

/-- Every adaptive decoder of depth at most `r` has a degree-at-most-`r`
multilinear expansion, with coefficients independent of the bit table. -/
theorem ReadTree.exists_monomial_expansion {I O : Type*} [Fintype I] {r : ℕ}
    (tree : ReadTree I O r) (out : O → ℂ) :
    ∃ w : LowSupport I r → ℂ, ∀ bits : I → Bool,
      out (tree.run bits) = ∑ u, bitMonomial bits u.val * w u := by
  classical
  induction tree with
  | @leaf r value =>
    let empty : LowSupport I r := ⟨∅, by simp⟩
    refine ⟨fun u => if empty = u then out value else 0, fun bits => ?_⟩
    simp [ReadTree.run, mul_ite, empty, bitMonomial]
  | @probe r i zero one ih₀ ih₁ =>
    obtain ⟨w₀, h₀⟩ := ih₀
    obtain ⟨w₁, h₁⟩ := ih₁
    let keep (u : LowSupport I r) : LowSupport I (r + 1) := ⟨u, Nat.le_succ_of_le u.property⟩
    let add (u : LowSupport I r) : LowSupport I (r + 1) :=
      ⟨insert i u.val, (Finset.card_insert_le _ _).trans (Nat.succ_le_succ u.property)⟩
    refine ⟨fun v => pushCoeff keep w₀ v + pushCoeff add (fun u => w₁ u - w₀ u) v, fun bits => ?_⟩
    simp_rw [mul_add, Finset.sum_add_distrib]
    rw [sum_pushCoeff, sum_pushCoeff]
    cases hi : bits i
    · simp [ReadTree.run, hi, keep, add, bitMonomial_insert, h₀]
    · simp only [ReadTree.run, hi, ite_true, keep, add, bitMonomial_insert, mul_sub,
        Finset.sum_sub_distrib, h₁]
      abel

/-- Arbitrary summaries with finitely many states and arbitrary query-dependent
adaptive trees factor through a dictionary indexed by state and low-degree support. -/
theorem summary_probe_rank_le {X J S I O : Type*} [Fintype J] [Fintype S] [Fintype I]
    {r : ℕ} (encode : X → S) (read : X → I → Bool)
    (protocol : S → J → ReadTree I O r) (out : O → ℂ) :
    (Matrix.of fun x j => out ((protocol (encode x) j).run (read x))).rank ≤
      Fintype.card S * binaryVolume (Fintype.card I) r := by
  classical
  choose w hw using fun s j => (protocol s j).exists_monomial_expansion out
  let E : Matrix X (S × LowSupport I r) ℂ :=
    Matrix.of fun x p => if encode x = p.1 then bitMonomial (read x) p.2.val else 0
  let G : Matrix (S × LowSupport I r) J ℂ := Matrix.of fun p j => w p.1 j p.2
  have hfactor : (Matrix.of fun x j => out ((protocol (encode x) j).run (read x))) = E * G := by
    ext x j
    rw [Matrix.mul_apply, Fintype.sum_prod_type]
    simp [E, G, ite_mul, Finset.sum_ite_irrel, hw]
  rw [hfactor]
  simpa [card_lowSupport] using
    (Matrix.rank_mul_le_left E G).trans E.rank_le_card_width

end RigorousNN.Autoregressive.Evidence
