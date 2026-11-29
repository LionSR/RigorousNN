/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.NN.Attention

/-!
# Ordered copy with shared position embeddings

Records in class `g` use the same embedding for a given binary payload.
When a fully masked-in sequence stack processes two inputs with identical
class counts, a within-class permutation carries one complete state into the
other at every loop. The distinguished query token stays fixed under that
permutation. For uniformly random independent bits the full-copy success
probability is therefore at most `∏ g, (n g + 1) / 2 ^ (∑ g, n g)`.

The block may update every token, including its keys, values, and residual
stream. The equivariance assumption covers the native full-mask softmax and
linear attention layers with shared positionwise operations.
-/

namespace RigorousNN.Autoregressive.Evidence.CollisionStack

open scoped BigOperators

variable {G : Type*} (n : G → ℕ)

/-- A binary record at each labelled position within its class. -/
abbrev Document := (g : G) → Fin (n g) → Bool

/-- The number of true records in each class. -/
def counts (x : Document n) (g : G) : Fin (n g + 1) :=
  ⟨(Finset.univ.filter fun j => x g j).card, Nat.lt_succ_of_le
    ((Finset.card_le_univ _).trans_eq (Fintype.card_fin _))⟩

private theorem exists_within_class_perm (x y : Document n) (hc : counts n x = counts n y) (g : G) :
    ∃ π : Equiv.Perm (Fin (n g)), ∀ i, x g (π i) = y g i := by
  let X := Finset.univ.filter fun j => x g j = true
  let Y := Finset.univ.filter fun j => y g j = true
  have hh : Y.card = X.card := congrArg Fin.val (congrFun hc.symm g)
  obtain ⟨π, hπ⟩ := Equiv.Perm.exists_map_finset_eq Y X hh
  refine ⟨π, fun i => ?_⟩
  have hm : π i ∈ X ↔ i ∈ Y := by rw [← hπ]; simp
  have hbit : x g (π i) = true ↔ y g i = true := by simpa [X, Y] using hm
  simpa using hbit

/-- Put the fixed query at position zero and embed each record by class and binary value. -/
def encode {N d : ℕ} (e : ((g : G) × Fin (n g)) ≃ Fin N)
    (q : Fin d → ℝ) (record : G → Bool → Fin d → ℝ) (x : Document n) : Fin (N + 1) → Fin d → ℝ :=
  Fin.cases q fun i => record (e.symm i).1 (x (e.symm i).1 (e.symm i).2)

private def fixZero {N : ℕ} (π : Equiv.Perm (Fin N)) : Equiv.Perm (Fin (N + 1)) :=
  (finSuccEquiv N).trans (π.optionCongr.trans (finSuccEquiv N).symm)

private theorem fixZero_zero {N : ℕ} (π : Equiv.Perm (Fin N)) : fixZero π 0 = 0 := by
  simp [fixZero]

private theorem fixZero_succ {N : ℕ} (π : Equiv.Perm (Fin N)) (j : Fin N) :
    fixZero π j.succ = (π j).succ := by simp [fixZero]

private theorem encoded_perm {N d : ℕ} (e : ((g : G) × Fin (n g)) ≃ Fin N)
    (q : Fin d → ℝ) (record : G → Bool → Fin d → ℝ)
    (x y : Document n) (hc : counts n x = counts n y) :
    ∃ ρ : Equiv.Perm (Fin (N + 1)), ρ 0 = 0 ∧ encode n e q record y =
      fun j => encode n e q record x (ρ j) := by
  classical
  choose π hπ using exists_within_class_perm n x y hc
  let within := Equiv.sigmaCongrRight π
  let perm := e.symm.trans (within.trans e)
  refine ⟨fixZero perm, fixZero_zero _, funext ?_⟩
  refine Fin.cases (by rw [fixZero_zero]; rfl) (fun i => ?_)
  simp only [fixZero_succ, encode, Fin.cases_succ]
  have h : e.symm (perm i) = within (e.symm i) := e.symm_apply_apply _
  let readX (a : (g : G) × Fin (n g)) := record a.1 (x a.1 a.2)
  exact (congrArg (record (e.symm i).1) (hπ _ _).symm).trans (congrArg readX h.symm)

private theorem iterate_perm {N d : ℕ} (l : NN.SeqLayer N d d) (hl : l.IsPermEquivariant)
    (π : Equiv.Perm (Fin N)) (X : Fin N → Fin d → ℝ) (T : ℕ) :
    l.eval^[T] (fun i => X (π i)) = fun i => (l.eval^[T] X) (π i) := by
  induction T with
  | zero => rfl
  | succ t ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih]
    exact l.eval_perm hl π _

/-- Even writable contextualized states with arbitrarily many tied blocks
cannot separate two documents of the same histogram when their position
embeddings are shared within a class and every attention mask is full. -/
theorem query_state_eq {N d : ℕ} (e : ((g : G) × Fin (n g)) ≃ Fin N)
    (q : Fin d → ℝ) (record : G → Bool → Fin d → ℝ) (l : NN.SeqLayer (N + 1) d d)
    (hl : l.IsPermEquivariant) (T : ℕ) (x y : Document n) (hc : counts n x = counts n y) :
    l.eval^[T] (encode n e q record x) 0 = l.eval^[T] (encode n e q record y) 0 := by
  obtain ⟨π, hp, he⟩ := encoded_perm n e q record x y hc
  rw [he, iterate_perm l hl]
  simp only [hp]

/-- Any decoder of the query vector reconstructs at most the product of
the class histogram sizes, for every loop count and hidden width. -/
theorem native_stack_copy_count_le [Fintype G] [DecidableEq G] {N d : ℕ}
    (e : ((g : G) × Fin (n g)) ≃ Fin N)
    (q : Fin d → ℝ) (record : G → Bool → Fin d → ℝ) (l : NN.SeqLayer (N + 1) d d)
    (hl : l.IsPermEquivariant) (T : ℕ) (finish : (Fin d → ℝ) → Document n) :
    (Finset.univ.filter fun x => finish (l.eval^[T] (encode n e q record x) 0) = x).card ≤
    ∏ g, (n g + 1) := by
  let summary (x : Document n) := l.eval^[T] (encode n e q record x) 0
  let good := Finset.univ.filter fun x : Document n => finish (summary x) = x
  let encodeGood (x : good) := counts n x.val
  have hinj : Function.Injective encodeGood := by
    intro x y he
    apply Subtype.ext
    have hs := congrArg finish (query_state_eq n e q record l hl T x.val y.val he)
    exact ((Finset.mem_filter.mp x.property).2).symm.trans
      (hs.trans (Finset.mem_filter.mp y.property).2)
  simpa only [Fintype.card_coe, Fintype.card_pi, Fintype.card_fin] using
    Fintype.card_le_of_injective encodeGood hinj

end RigorousNN.Autoregressive.Evidence.CollisionStack
