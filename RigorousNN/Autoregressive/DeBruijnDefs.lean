/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Data.Fintype.Pi
public import Mathlib.Data.Fintype.Prod
public import Mathlib.Data.Fintype.Card

/-! # The loopless undirected binary de Bruijn graph -/

@[expose] public section

namespace RigorousNN.Autoregressive.DeBruijn

abbrev Vertex (d : ℕ) := Fin d → Bool

/-- Shift the register one position to the left and append a new bit. -/
def shiftIn {d : ℕ} (p : Vertex d) (b : Bool) : Vertex d :=
  fun j => if h : j.val + 1 < d then p ⟨j.val + 1, h⟩ else b

/-- Distinct registers are neighbors if a shift carries one into the other. -/
def Adj {d : ℕ} (p q : Vertex d) : Prop :=
  p ≠ q ∧ ((∃ b : Bool, q = shiftIn p b) ∨ (∃ b : Bool, p = shiftIn q b))

instance {d : ℕ} (p q : Vertex d) : Decidable (Adj p q) := by
  unfold Adj
  infer_instance

theorem adj_comm {d : ℕ} {p q : Vertex d} : Adj p q ↔ Adj q p := by
  simp only [Adj, ne_comm, or_comm]

/-- The inner vertex boundary of a cut. -/
def boundary {d : ℕ} (S : Finset (Vertex d)) : Finset (Vertex d) :=
  S.filter (fun p => ∃ q ∉ S, Adj p q)

theorem mem_boundary {d : ℕ} {S : Finset (Vertex d)} {p : Vertex d} :
    p ∈ boundary S ↔ p ∈ S ∧ ∃ q ∉ S, Adj p q := Finset.mem_filter

end RigorousNN.Autoregressive.DeBruijn
