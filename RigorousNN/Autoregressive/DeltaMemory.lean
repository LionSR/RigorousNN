/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import Mathlib.LinearAlgebra.Matrix.Rank
public import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Exact overwrite capacity of causal delta-rule memory

A unit-gate write updates one fast-weight matrix by an outer product of the
value prediction error and the write key. Histories are stored newest first.
Arbitrarily many writes are allowed, including repeated addresses. Read queries
and write keys are independent parameters. The update is the unit-gate case of
Schlag, Irie, and Schmidhuber, *Linear Transformers Are Secretly Fast Weight
Programmers* (ICML 2021, Section 4).
-/

@[expose] public section

open scoped Matrix BigOperators

namespace RigorousNN.Autoregressive.Delta

variable {n d : ℕ} {V : Type*}

abbrev Keys (n d : ℕ) := Matrix (Fin n) (Fin d) ℝ
abbrev History (n : ℕ) (V : Type*) := List (Fin n × (V → ℝ))

/-- Standard unit-gate delta update. The current prediction uses the same
write key as the correction, even when inference uses a separate query map. -/
noncomputable def write (M : Matrix V (Fin d) ℝ) (k : Fin d → ℝ) (y : V → ℝ) :=
  M + Matrix.vecMulVec (y - M *ᵥ k) k

/-- Causal scan from zero, with the newest write at the head of the list. -/
noncomputable def run (K : Keys n d) : History n V → Matrix V (Fin d) ℝ
  | [] => 0
  | (i, y) :: w => write (run K w) (K i) y

/-- Contents of an ordinary dictionary after assignment, initially zero. -/
def dictionary : History n V → Fin n → V → ℝ
  | [] => 0
  | (i, y) :: w => Function.update (dictionary w) i y

/-- Last-write-wins retrieval for every address and history. -/
def Exact (V : Type*) (K Q : Keys n d) : Prop :=
  ∀ (w : History n V) (j : Fin n), run K w *ᵥ Q j = dictionary w j

private lemma write_read (M : Matrix V (Fin d) ℝ) (k q : Fin d → ℝ) (y : V → ℝ) (c : V) :
    (write M k y *ᵥ q) c = (M *ᵥ q) c + (y c - (M *ᵥ k) c) * (k ⬝ᵥ q) := by
  rw [write, Matrix.add_mulVec, Matrix.vecMulVec_mulVec]
  rfl

private lemma pairing {K Q : Keys n d} (h : K * Q.transpose = 1) (i j : Fin n) :
    K i ⬝ᵥ Q j = if i = j then 1 else 0 := by
  simpa only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply, dotProduct] using
    congrArg (fun A : Matrix (Fin n) (Fin n) ℝ => A i j) h

private lemma exact_of_pairings {K Q : Keys n d} (hK : K * K.transpose = 1)
    (hQ : K * Q.transpose = 1) : Exact V K Q := by
  have both (w : History n V) : ∀ (U : Keys n d), K * U.transpose = 1 →
      ∀ j, run K w *ᵥ U j = dictionary w j := by
    induction w with
    | nil => simp [run, dictionary]
    | cons z w ih =>
      obtain ⟨i, y⟩ := z
      intro U hU j
      funext c
      rw [run, write_read, ih U hU, ih K hK, pairing hU]
      by_cases e : i = j
      · subst j
        simp [dictionary]
      · simp [dictionary, e, Ne.symm e]
  exact fun w j => both w Q hQ j

private lemma read_first (K : Keys n d) (i : Fin n) (q : Fin d → ℝ) (y : V → ℝ) (c : V) :
    (run K [(i, y)] *ᵥ q) c = y c * (K i ⬝ᵥ q) := by
  rw [run, write_read]
  simp [run]

/-- Exact dictionaries are characterized even when read queries are untied.
Single writes force query duality. Two writes force orthonormal write keys. -/
theorem exact_iff_pairings [Nonempty V] (K Q : Keys n d) :
    Exact V K Q ↔ K * K.transpose = 1 ∧ K * Q.transpose = 1 := by
  constructor
  · intro hex
    obtain ⟨c⟩ := ‹Nonempty V›
    have hQ : K * Q.transpose = 1 := by
      ext i j
      have h₁ := congrFun (hex [(i, fun _ => 1)] j) c
      rw [read_first] at h₁
      by_cases he : i = j
      · subst j
        simpa [Matrix.mul_apply, dotProduct, dictionary] using h₁
      · simpa [Matrix.mul_apply, dotProduct, Matrix.one_apply, dictionary, he, Ne.symm he] using h₁
    refine ⟨?_, hQ⟩
    ext i j
    have h₂ := congrFun (hex [(j, 0), (i, fun _ => 1)] j) c
    rw [run, write_read, read_first, read_first, pairing hQ i j, pairing hQ j j] at h₂
    by_cases he : i = j
    · subst j
      simp [dictionary] at h₂
      change K i ⬝ᵥ K i = _
      simpa using (by linarith : K i ⬝ᵥ K i = 1)
    · simp [dictionary, he] at h₂
      change K i ⬝ᵥ K j = _
      simpa [Matrix.one_apply, he] using h₂
  · rintro ⟨hK, hQ⟩
    exact exact_of_pairings hK hQ

/-- A fixed key dimension can support exactly this many independent addresses
with unbounded reuse, for any nonempty value-coordinate type. -/
theorem exact_dimension_iff (V : Type*) [Nonempty V] (n d : ℕ) :
    (∃ K Q : Keys n d, Exact V K Q) ↔ n ≤ d := by
  constructor
  · rintro ⟨K, Q, h⟩
    have hQ := ((exact_iff_pairings K Q).mp h).2
    have hr := (Matrix.rank_mul_le_left K Q.transpose).trans K.rank_le_width
    simpa [hQ] using hr
  · intro h
    let K : Keys n d := fun i a => if a = i.castLE h then 1 else 0
    have hI : K * K.transpose = 1 := by
      ext i j
      rw [Matrix.mul_apply, Matrix.one_apply]
      change (∑ a, K i a * K j a) = _
      simp [K, eq_comm]
    exact ⟨K, K, exact_of_pairings hI hI⟩

/-- A pure additive cache is a commutative sum of timestamp-free token
contributions. The comparison places no limit on the cache or the decoder. -/
def additive {T A : Type*} [AddCommMonoid A] (embed : T → A) (w : List T) : A :=
  (w.map embed).sum

/-- Swapping two writes at the same address leaves every timestamp-free
additive cache unchanged. At least one of the two scalar last-value errors
is at least one half, for an arbitrary nonlinear query readout. -/
theorem additive_swap_error {I A : Type*} [AddCommMonoid A]
    (i : I) (embed : I × ℝ → A) (read : A → I → ℝ) :
    1 / 2 ≤ |read (additive embed [(i, 0), (i, 1)]) i - 0| ∨
    1 / 2 ≤ |read (additive embed [(i, 1), (i, 0)]) i - 1| := by
  have he : additive embed [(i, (0 : ℝ)), (i, 1)] = additive embed [(i, 1), (i, 0)] := by
    simp [additive, add_comm]
  rw [← he]
  by_cases h : 1 / 2 ≤ |read (additive embed [(i, 0), (i, 1)]) i - 0|
  · exact Or.inl h
  · right
    have hlow := (abs_lt.mp (lt_of_not_ge h)).2
    linarith [neg_le_abs (read (additive embed [(i, 0), (i, 1)]) i - 1)]

/-- With orthonormal write keys, a perturbed query sees a linear combination of
the latest values. Previous overwrites do not contribute to the output. -/
theorem read_expansion (K : Keys n d) (hK : K * K.transpose = 1)
    (w : History n V) (q : Fin d → ℝ) (c : V) :
    (run K w *ᵥ q) c = ∑ j, dictionary w j c * (K j ⬝ᵥ q) := by
  classical
  induction w with
  | nil => simp [run, dictionary]
  | cons z w ih =>
    obtain ⟨i, y⟩ := z
    have hk := exact_of_pairings (V := V) hK hK w i
    rw [run, write_read, ih, hk]
    rw [← Finset.sum_erase_add Finset.univ (fun j => dictionary w j c * (K j ⬝ᵥ q))
          (Finset.mem_univ i),
        ← Finset.sum_erase_add Finset.univ (fun j => dictionary ((i,y)::w) j c * (K j ⬝ᵥ q))
          (Finset.mem_univ i)]
    have same : ∑ j ∈ Finset.univ.erase i, dictionary ((i,y)::w) j c * (K j ⬝ᵥ q) =
        ∑ j ∈ Finset.univ.erase i, dictionary w j c * (K j ⬝ᵥ q) := by
      apply Finset.sum_congr rfl
      intro j hj
      rw [dictionary, Function.update_of_ne (Finset.mem_erase.mp hj).1]
    rw [same, dictionary, Function.update_self]
    ring

private theorem dictionary_reachable (y : Fin n → V → ℝ) :
    ∃ w : History n V, dictionary w = y := by
  have puts (s : List (Fin n)) (j : Fin n) (hj : j ∈ s) :
      dictionary (s.map fun i => (i, y i)) j = y j := by
    induction s with
    | nil => simp at hj
    | cons i s ih =>
      by_cases h : j = i
      · subst i
        simp [dictionary]
      · exact (Function.update_of_ne h _ _).trans (ih (List.mem_cons.mp hj |>.resolve_left h))
  exact ⟨(List.finRange n).map fun i => (i, y i), funext fun j => puts _ _ (List.mem_finRange j)⟩

/-- Exact worst-case error under query mismatch. The supremum is attained by
writing one sign per address. Its value is independent of history length. -/
theorem worst_query_error (K : Keys n d) (hK : K * K.transpose = 1) (i : Fin n)
    (q : Fin d → ℝ) :
    IsGreatest {e : ℝ | ∃ w : History n Unit,
      (∀ j, |dictionary w j ()| ≤ 1) ∧ e = |(run K w *ᵥ q) () - dictionary w i ()|}
      (∑ j, |(K j ⬝ᵥ q) - (if i = j then 1 else 0)|) := by
  let a (j : Fin n) := (K j ⬝ᵥ q) - (if i = j then 1 else 0)
  have herr (w : History n Unit) : (run K w *ᵥ q) () - dictionary w i () =
      ∑ j, dictionary w j () * a j := by
    rw [read_expansion K hK]
    simp [a, mul_sub, Finset.sum_sub_distrib, mul_ite]
  constructor
  · let sign (j : Fin n) : ℝ := if 0 ≤ a j then 1 else -1
    obtain ⟨w, hw⟩ := dictionary_reachable (fun j (_ : Unit) => sign j)
    refine ⟨w, fun j => ?_, ?_⟩
    · rw [hw]
      by_cases hj : 0 ≤ a j <;> simp [sign, hj]
    · rw [herr, hw]
      have hsign (j : Fin n) : sign j * a j = |a j| := by
        by_cases hj : 0 ≤ a j
        · simp [sign, hj, abs_of_nonneg hj]
        · simp [sign, hj, abs_of_neg (lt_of_not_ge hj)]
      simp_rw [hsign, abs_of_nonneg (Finset.sum_nonneg fun j _ => abs_nonneg (a j))]
      rfl
  · rintro _ ⟨w, hw, rfl⟩
    rw [herr]
    apply (Finset.abs_sum_le_sum_abs _ _).trans
    exact Finset.sum_le_sum fun j _ => by
      rw [abs_mul]
      simpa [a] using mul_le_mul_of_nonneg_right (hw j) (abs_nonneg (a j))

end RigorousNN.Autoregressive.Delta
