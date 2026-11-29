/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.DeltaMemory

/-!
# Sharp approximation failure below the delta-rule feature dimension

For scalar values written once in a fixed address order, the retained matrix
defines a linear map from the input table to a vector of feature coordinates.
Below the dictionary dimension opposite inputs collide, including at an
address where the desired outputs are the two extremes of the value interval.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Delta

open scoped Matrix

variable {n d : ℕ}

/-- Events writing scalar table values at the given list of addresses. -/
def scalarWrites (s : List (Fin n)) (x : Fin n → ℝ) : History n Unit :=
  s.map fun j => (j, fun _ => x j)

/-- The delta state after one scalar write per address in a fixed order.
The largest address is written first, since histories are newest first. -/
noncomputable def tableState (K : Keys n d) (x : Fin n → ℝ) : Matrix Unit (Fin d) ℝ :=
  run K (scalarWrites (List.finRange n) x)

private noncomputable def stateMap (K : Keys n d) :
    List (Fin n) → (Fin n → ℝ) →ₗ[ℝ] (Fin d → ℝ)
  | [] => 0
  | i :: s =>
    let L := stateMap K s
    let prediction := (dotProductBilin ℝ ℝ (K i)).comp L
    L + (LinearMap.proj i - prediction).smulRight (K i)

private theorem stateMap_apply (K : Keys n d) (s : List (Fin n)) (x : Fin n → ℝ) :
    stateMap K s x = run K (scalarWrites s x) () := by
  induction s with
  | nil => rfl
  | cons i s ih =>
    funext a
    change stateMap K s x a +
        (x i - (K i ⬝ᵥ stateMap K s x)) * K i a =
      run K (scalarWrites s x) () a +
        (x i - (run K (scalarWrites s x) () ⬝ᵥ K i)) * K i a
    rw [ih, dotProduct_comm]

/-- If `d<n`, every decoder of the entire delta state makes error at least
one on some address of some input in the unit cube. The inputs need only
perform one write per address in the fixed order. -/
theorem insufficient_width_error_one (K : Keys n d) (hd : d < n)
    (read : Matrix Unit (Fin d) ℝ → Fin n → ℝ) :
    ∃ x : Fin n → ℝ, (∀ j, |x j| ≤ 1) ∧ ∃ i, 1 ≤ |read (tableState K x) i - x i| := by
  classical
  let L := stateMap K (List.finRange n)
  have hker : L.ker ≠ ⊥ := by
    intro hz
    have h := LinearMap.finrank_le_finrank_of_injective (f := L) (LinearMap.ker_eq_bot.mp hz)
    simp only [Module.finrank_fin_fun] at h
    omega
  obtain ⟨v, hv, hv₀⟩ := L.ker.ne_bot_iff.mp hker
  have hvL : L v = 0 := LinearMap.mem_ker.mp hv
  let : Nonempty (Fin n) := Fin.pos_iff_nonempty.mp (by omega)
  obtain ⟨i, _, hm⟩ := Finset.univ.exists_max_image (fun j => |v j|) Finset.univ_nonempty
  have hi : v i ≠ 0 := by
    intro he
    apply hv₀
    funext j
    apply abs_eq_zero.mp
    exact le_antisymm (by simpa [he] using hm j (Finset.mem_univ _)) (abs_nonneg _)
  let u := (v i)⁻¹ • v
  have hu : u i = 1 := by simp [u, hi]
  have hbound (j : Fin n) : |u j| ≤ 1 := by
    change |(v i)⁻¹ * v j| ≤ 1
    rw [mul_comm, ← div_eq_mul_inv, abs_div]
    exact (div_le_one (abs_pos.mpr hi)).mpr (hm j (Finset.mem_univ _))
  have hzero (x : Fin n → ℝ) (hx : L x = 0) : tableState K x = 0 := by
    ext c j
    cases c
    exact congrFun ((stateMap_apply K (List.finRange n) x).symm.trans hx) j
  have huL : L u = 0 := by simp [u, hvL]
  by_cases hread : read 0 i ≤ 0
  · refine ⟨u, hbound, i, ?_⟩
    rw [hzero u huL, hu]
    linarith [neg_le_abs (read 0 i - 1)]
  · refine ⟨-u, fun j => by simpa using hbound j, i, ?_⟩
    rw [hzero (-u) (by simp [huL])]
    change 1 ≤ |read 0 i - -u i|
    rw [hu]
    linarith [le_abs_self (read 0 i - -1)]

/-- The lower bound of one is attained by a decoder returning zero at every
address, so the worst-case minimax absolute error is exactly one for `d<n`. -/
theorem zero_read_error_le_one (K : Keys n d) (x : Fin n → ℝ) (hx : ∀ j, |x j| ≤ 1) :
    ∀ i, |(fun (_ : Matrix Unit (Fin d) ℝ) (_ : Fin n) => (0 : ℝ)) (tableState K x) i - x i| ≤ 1 :=
  fun i => by simpa using hx i

end RigorousNN.Autoregressive.Delta
