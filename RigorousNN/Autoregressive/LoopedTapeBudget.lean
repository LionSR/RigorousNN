/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedTapeSpace
import Mathlib.Data.Fintype.Pi

/-!
# A finite stopping budget at fixed tape space

A width-`W` run can distinguish a halt, an outward boundary move, and
indefinite operation inside the same space. If either observable event ever
occurs, one occurs within the first `W |Q| |Γ|^W` rows (including row zero).
The count uses exactly one head and all finite alphabet symbol tapes.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape

open Turing CellularMachine

variable {Γ Λ : Type*} [Inhabited Γ] [Inhabited Λ]

/-- The detector is finite and tests the present row before updating it. -/
def stopped {w : ℕ} (M : TM0.Machine Γ Λ) (s : Fin (w + 1) → Cell Γ Λ) : Bool :=
  overflow M s || (List.finRange (w + 1)).any (fun i => haltCell M (s i))

/-- Encode a unique marked state and its spatial symbols into the full tape row. -/
def mark {w : ℕ} (pos : Fin w) (label : Λ) (symbols : Fin w → Γ) : Fin w → Cell Γ Λ :=
  fun j => (symbols j, if j = pos then some label else none)

private theorem marked_of_supported {w : ℕ} (M : TM0.Machine Γ Λ) (word : List Γ)
    (origin t : ℕ) (hs : Supported w origin (row M word t)) :
    ∃ key : Fin w × Λ × (Fin w → Γ), window (w := w) origin (row M word t) =
      mark key.1 key.2.1 key.2.2 := by
  let p := (trajectory M word t).1
  let cfg := (trajectory M word t).2
  have inside : 0 ≤ p + origin ∧ p + origin < w := by
    by_contra hn
    have hh := hs p (by omega)
    rw [row_eq_snapshot] at hh
    have marker := congrArg Prod.snd hh
    change (if p = p then some cfg.q else none) = none at marker
    simp at marker
  let pos : Fin w := ⟨(p+origin).toNat, by omega⟩
  have hpos : (pos.val : ℤ) = p+origin := Int.toNat_of_nonneg inside.1
  refine ⟨(pos,cfg.q,fun j => (window (w := w) origin (row M word t) j).1), ?_⟩
  funext j
  apply Prod.ext
  · rfl
  have hj : (j.val : ℤ) - origin = p ↔ j = pos := by
    constructor
    · intro h
      exact Fin.ext (by omega)
    · rintro rfl
      omega
  change (row M word t ((j.val : ℤ)-origin)).2 = if j=pos then some cfg.q else none
  rw [row_eq_snapshot]
  change (if (j.val : ℤ) - origin = p then some cfg.q else none) = _
  simp only [hj]

/-- No deterministic state repeats up to and including its first hit. -/
private theorem first_injective {X : Type*} (f : X → X) (x : X) (P : X → Prop) {T : ℕ}
    (hit : P (f^[T] x)) (first : ∀ t < T, ¬P (f^[t] x)) :
    Function.Injective (fun k : Fin (T + 1) => f^[k.val] x) := by
  intro i j he
  have noLt (u v : Fin (T + 1)) (huv : u.val < v.val) (hs : f^[u.val] x = f^[v.val] x) :
      False := by
    have hsmall : T-v.val+u.val < T := by omega
    apply first _ hsmall
    rw [Function.iterate_add_apply, hs, ← Function.iterate_add_apply, Nat.sub_add_cancel (by omega)]
    exact hit
  exact Fin.ext (le_antisymm (le_of_not_gt (fun h => noLt j i h he.symm))
    (le_of_not_gt (fun h => noLt i j h he)))

/-- A finite space-`W` run which ever halts or overflows reaches its first
such row at an index strictly below `W |Q| |Γ|^W`. -/
theorem finite_stopping_budget [Fintype Γ] [Fintype Λ] {w : ℕ} (M : TM0.Machine Γ Λ)
    (word : List Γ) (origin : ℕ) (hfit : origin + max 1 word.length ≤ w + 1) :
    let s₀ := window (w := w + 1) origin (initial word)
    let steps := fun t => (localStep (nextCell M) blank)^[t] s₀
    (∃ t, stopped M (steps t) = true) ↔
      ∃ t < (w + 1) * Fintype.card Λ * (Fintype.card Γ) ^ (w + 1), stopped M (steps t) = true := by
  classical
  dsimp only
  let s₀ := window (w := w + 1) origin (initial (Λ := Λ) word)
  let f := localStep (nextCell M) blank (w := w + 1)
  change (∃ t, stopped M (f^[t] s₀) = true) ↔ ∃ t < _, stopped M (f^[t] s₀) = true
  constructor
  · intro has
    let T := Nat.find has
    have hit : stopped M (f^[T] s₀) = true := Nat.find_spec has
    have first (t : ℕ) (ht : t < T) : ¬stopped M (f^[t] s₀) = true := Nat.find_min has ht
    have safe (t : ℕ) (ht : t < T) : overflow M (f^[t] s₀) = false := by
      have h := first t ht
      cases hz : overflow M (f^[t] s₀) <;> simp_all [stopped]
    have allRows := (fixed_space_iff M word origin T hfit).mp safe
    have keys (k : Fin (T + 1)) : ∃ p : Fin (w + 1) × Λ × (Fin (w + 1) → Γ),
        f^[k.val] s₀ = mark p.1 p.2.1 p.2.2 := by
      obtain ⟨hs,hr⟩ := allRows k.val (by omega)
      obtain ⟨p,hp⟩ := marked_of_supported M word origin k.val hs
      exact ⟨p, hr.trans hp⟩
    choose key hk using keys
    have inj : Function.Injective key := by
      intro i j he
      apply first_injective f s₀ (fun s => stopped M s = true) hit first
      exact (hk i).trans (he ▸ (hk j).symm)
    have bound := Fintype.card_le_of_injective key inj
    simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin] at bound
    refine ⟨T, ?_, hit⟩
    simpa only [Nat.mul_assoc] using Nat.lt_of_succ_le bound
  · rintro ⟨t,_,ht⟩
    exact ⟨t,ht⟩

/-- An event-free finite search through the counting budget certifies actual
divergence on the infinite Post--Turing tape. An overflow is reported as a
separate outcome and carries no claim about eventual unbounded halting. -/
theorem diverges_of_no_event [Fintype Γ] [Fintype Λ] {w : ℕ} (M : TM0.Machine Γ Λ)
    (word : List Γ) (origin : ℕ) (hfit : origin + max 1 word.length ≤ w + 1)
    (clean : ∀ t < (w + 1) * Fintype.card Λ * (Fintype.card Γ) ^ (w + 1),
      stopped M ((localStep (nextCell M) blank)^[t]
        (window (w := w + 1) origin (initial word))) = false) :
    ¬ (TM0.eval M word).Dom := by
  let s₀ := window (w := w + 1) origin (initial (Λ := Λ) word)
  let f := localStep (nextCell M) blank (w := w + 1)
  have never (t : ℕ) : stopped M (f^[t] s₀) = false := by
    cases h : stopped M (f^[t] s₀) with
    | false => rfl
    | true =>
      obtain ⟨u,hu,hbad⟩ := (finite_stopping_budget M word origin hfit).mp ⟨t,h⟩
      have hf := clean u hu
      exact False.elim (Bool.noConfusion (hf.symm.trans hbad))
  have safe (t : ℕ) : overflow M (f^[t] s₀) = false := by
    have hs := never t
    exact (Bool.or_eq_false_iff.mp hs).1
  intro hhalt
  obtain ⟨t,x,hx⟩ := (CellularMachine.halts_iff M word).mp hhalt
  obtain ⟨hs,hr⟩ := (fixed_space_iff M word origin t hfit).mp (fun u _ => safe u) t le_rfl
  have inside : 0 ≤ x + origin ∧ x + origin < w + 1 := by
    by_contra hn
    rw [hs _ (by omega)] at hx
    cases hx
  let j : Fin (w + 1) := ⟨(x+origin).toNat, by omega⟩
  have haddr : (j.val:ℤ) - origin = x := by dsimp [j]; omega
  have hcell : haltCell M ((f^[t] s₀) j) = true := by
    have he := congrFun hr j
    change (f^[t] s₀) j = row M word t ((j.val:ℤ)-origin) at he
    rwa [he,haddr]
  have hu := (Bool.or_eq_false_iff.mp (never t)).2
  have he : (List.finRange (w + 1)).any (fun i => haltCell M ((f^[t] s₀) i)) = true :=
    List.any_eq_true.mpr ⟨j,by simp,hcell⟩
  exact Bool.noConfusion (hu.symm.trans he)

end RigorousNN.Autoregressive.LoopedTape
