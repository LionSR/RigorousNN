/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.DeBruijnDefs
import Mathlib.Data.Fintype.BigOperators

/-!
# A boundary estimate for the explicit bounded-degree de Bruijn graph

Route each ordered pair of binary words by appending the target bits one at a
time. Some intermediate register belongs to the source side and has a neighbor
on the target side. That register, its step index and one complementary word
uniquely determine the ordered pair.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.DeBruijn

private def window {d : ℕ} (x y : Vertex d) (k : ℕ) (hk : k ≤ d) : Vertex d :=
  fun j => if h : k + j.val < d then x ⟨k + j.val, h⟩ else y ⟨k + j.val - d, by omega⟩

private theorem window_zero {d : ℕ} (x y : Vertex d) : window x y 0 (Nat.zero_le _) = x := by
  funext j
  simp [window, j.isLt]

private theorem window_full {d : ℕ} (x y : Vertex d) : window x y d le_rfl = y := by
  funext j
  simp [window]

private theorem window_succ {d : ℕ} (x y : Vertex d) (i : Fin d) :
    window x y (i.val + 1) i.isLt = shiftIn (window x y i.val i.isLt.le) (y i) := by
  funext j
  by_cases h : j.val + 1 < d
  · have he : i.val + 1 + j.val = i.val + (j.val + 1) := by omega
    simp [shiftIn, h, window, he]
  · have he : i.val + 1 + j.val = d + i.val := by omega
    simp [shiftIn, h, window, he]

private def leftover {d : ℕ} (x y : Vertex d) (k : ℕ) : Vertex d :=
  fun j => if j.val < k then x j else y j

/-- The two rotated pieces contained in the register and the complementary
pieces outside it jointly determine both endpoints of a route. -/
private theorem window_leftover_injective {d k : ℕ} (hk : k ≤ d) {x y x' y' : Vertex d}
    (hp : window x y k hk = window x' y' k hk)
    (hz : leftover x y k = leftover x' y' k) : x = x' ∧ y = y' := by
  constructor <;> funext j
  · by_cases h : j.val < k
    · simpa [leftover, h] using congrFun hz j
    · let i : Fin d := ⟨j.val - k, by omega⟩
      have he : k + i.val = j.val := by dsimp [i]; omega
      simpa [window, he, j.isLt] using congrFun hp i
  · by_cases h : j.val < k
    · let i : Fin d := ⟨d - k + j.val, by omega⟩
      have he : k + i.val = d + j.val := by dsimp [i]; omega
      simpa [window, he, show ¬d + j.val < d by omega] using congrFun hp i
    · simpa [leftover, h] using congrFun hz j

private theorem route_crosses {d : ℕ} (S : Finset (Vertex d)) {x y : Vertex d}
    (hx : x ∈ S) (hy : y ∉ S) : ∃ i : Fin d, window x y i.val i.isLt.le ∈ boundary S := by
  have visit (k : ℕ) : ∀ hk : k ≤ d, window x y k hk ∉ S →
      ∃ i : Fin d, window x y i.val i.isLt.le ∈ boundary S := by
    induction k with
    | zero => exact fun _ h => (h ((window_zero x y).symm ▸ hx)).elim
    | succ k ih =>
      intro hk hnext
      let i : Fin d := ⟨k, hk⟩
      by_cases h : window x y k i.isLt.le ∈ S
      · refine ⟨i, mem_boundary.mpr ⟨h, window x y (k + 1) hk, hnext, ?_, ?_⟩⟩
        · exact fun he => hnext (he ▸ h)
        · exact Or.inl ⟨y i, window_succ x y i⟩
      · exact ih i.isLt.le h
  exact visit d le_rfl (by simpa [window_full] using hy)

/-- For a `d`-bit register, the product of the two cut sizes is at most
`d·2^d` times the number of inner boundary sites. The graph is fixed and
has maximum undirected degree four. -/
theorem routed_boundary_bound {d : ℕ} (S : Finset (Vertex d)) :
    S.card * Sᶜ.card ≤ (boundary S).card * d * 2 ^ d := by
  classical
  let step (v : S × ↥Sᶜ) := (route_crosses S v.1.property (Finset.mem_compl.mp v.2.property)).choose
  let encode (v : S × ↥Sᶜ) : ↥(boundary S) × Fin d × Vertex d :=
    (⟨window v.1.val v.2.val (step v).val (step v).isLt.le,
      (route_crosses S v.1.property (Finset.mem_compl.mp v.2.property)).choose_spec⟩,
      step v, leftover v.1.val v.2.val (step v).val)
  have hi : Function.Injective encode := by
    intro v u he
    have hstep : step v = step u := congrArg (fun z => z.2.1) he
    have hwindow : window v.1.val v.2.val (step v).val (step v).isLt.le =
        window u.1.val u.2.val (step u).val (step u).isLt.le := congrArg (fun z => z.1.val) he
    have hleft : leftover v.1.val v.2.val (step v).val =
        leftover u.1.val u.2.val (step u).val := congrArg (fun z => z.2.2) he
    rw [hstep] at hwindow hleft
    obtain ⟨hx, hy⟩ := window_leftover_injective _ hwindow hleft
    exact Prod.ext (Subtype.ext hx) (Subtype.ext hy)
  have hn : Fintype.card (Vertex d) = 2 ^ d := by simp [Vertex]
  simpa only [Fintype.card_prod, Fintype.card_coe, Fintype.card_fin, hn, Nat.mul_assoc] using
    Fintype.card_le_of_injective encode hi

end RigorousNN.Autoregressive.DeBruijn
