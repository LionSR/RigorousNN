/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.Algebra.MvPolynomial.Funext
public import Mathlib.LinearAlgebra.Matrix.Rank

/-! # Simultaneously full ranks over an infinite set of allowed amplitudes -/

@[expose] public section

namespace RigorousNN.Autoregressive

private theorem exists_full_rank_certificate {I J X K : Type*} [Fintype I] [Fintype J] [Field K]
    (pos : (I × J) ↪ X) :
    ∃ p : MvPolynomial X K, p ≠ 0 ∧ ∀ x : X → K, MvPolynomial.eval x p ≠ 0 →
      (Matrix.of fun i j => x (pos (i, j))).rank = min (Fintype.card I) (Fintype.card J) := by
  classical
  let r := min (Fintype.card I) (Fintype.card J)
  let rows : Fin r ↪ I :=
    (Fin.castLEEmb (min_le_left _ _)).trans (Fintype.equivFin I).symm.toEmbedding
  let cols : Fin r ↪ J :=
    (Fin.castLEEmb (min_le_right _ _)).trans (Fintype.equivFin J).symm.toEmbedding
  let site : Fin r × Fin r ↪ X := (rows.prodMap cols).trans pos
  let P : Matrix (Fin r) (Fin r) (MvPolynomial X K) :=
    Matrix.of fun i j => MvPolynomial.X (site (i,j))
  have hdet (x : X → K) :
      MvPolynomial.eval x P.det = (Matrix.of fun i j => x (site (i,j))).det := by
    rw [RingHom.map_det]
    congr 1
    ext i j
    simp [P]
  have hp : P.det ≠ 0 := by
    let x : X → K := Function.extend site (fun p => if p.1 = p.2 then 1 else 0) 0
    have hid : (Matrix.of fun i j => x (site (i,j))) = (1 : Matrix (Fin r) (Fin r) K) := by
      ext i j
      simp [x, site.injective.extend_apply, Matrix.one_apply]
    intro hp
    have he := hdet x
    rw [hp, map_zero, hid, Matrix.det_one] at he
    exact zero_ne_one he
  refine ⟨P.det, hp, fun x hx => ?_⟩
  let M : Matrix I J K := Matrix.of fun i j => x (pos (i,j))
  have hi : (M.submatrix rows cols).det ≠ 0 := (hdet x) ▸ hx
  apply le_antisymm (le_min M.rank_le_card_height M.rank_le_card_width)
  simpa only [Matrix.rank_of_det_ne_zero hi, Fintype.card_fin] using M.rank_submatrix_le rows cols

/-- Finitely many rectangular arrays read from a shared family of scalar parameters.
When each array uses distinct coordinates, a single assignment can achieve full
rank in every array, even if each coordinate must be drawn from an infinite subset. -/
theorem exists_simultaneous_full_rank {C X K : Type*} [Finite C] [Field K]
    (I J : C → Type*) [∀ c, Fintype (I c)] [∀ c, Fintype (J c)]
    (pos : ∀ c, (I c × J c) ↪ X) (T : Set K) (hT : T.Infinite) :
    ∃ x : X → K, (∀ j, x j ∈ T) ∧ ∀ c,
      (Matrix.of fun i j => x (pos c (i,j))).rank =
        min (Fintype.card (I c)) (Fintype.card (J c)) := by
  classical
  let _ := Fintype.ofFinite C
  choose p hp hcert using fun c => exists_full_rank_certificate (K := K) (pos c)
  let P := ∏ c, p c
  have hP : P ≠ 0 := Finset.prod_ne_zero_iff.mpr fun c _ => hp c
  have hex : ∃ x : X → K, (∀ j, x j ∈ T) ∧ MvPolynomial.eval x P ≠ 0 := by
    by_contra! h
    apply hP
    apply MvPolynomial.funext_set (fun _ => T) (fun _ => hT)
    intro x hx
    simpa using h x (fun j => hx j (Set.mem_univ _))
  obtain ⟨x, hx, hn⟩ := hex
  refine ⟨x, hx, fun c => hcert c x ?_⟩
  unfold P at hn
  rw [map_prod] at hn
  exact Finset.prod_ne_zero_iff.mp hn c (Finset.mem_univ _)

end RigorousNN.Autoregressive
