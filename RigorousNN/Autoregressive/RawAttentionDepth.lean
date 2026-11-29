/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.AttentionSquaring
public import Mathlib.Algebra.Polynomial.Roots

/-!
# Sharp depth bounds for raw dot-product attention on real inputs

Along a scalar input line, affine maps, ReLU and even arbitrary choices among
finitely many alternatives preserve a finite collection of polynomial pieces.
A signed unnormalized head multiplies query, key and value coordinates. The
largest possible polynomial degree doubles with fixed keys and triples with
mutable keys. Width, head count and the number of finite branches are unrestricted.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.ParallelIteration.RawDepth

open Polynomial
open scoped Polynomial BigOperators

/-- No regularity of the branch selector is required. -/
def HasPieces (d : ℕ) (f : ℝ → ℝ) : Prop :=
  ∃ C : Finset ℝ[X], (∀ p ∈ C, p.natDegree ≤ d) ∧ ∀ x, ∃ p ∈ C, f x = p.eval x

theorem HasPieces.mono {a b : ℕ} {f : ℝ → ℝ} (h : HasPieces a f) (hab : a ≤ b) :
    HasPieces b f := by
  obtain ⟨C,hd,hc⟩ := h
  exact ⟨C, fun p hp => (hd p hp).trans hab, hc⟩

theorem polynomial_hasPieces (p : ℝ[X]) : HasPieces p.natDegree (fun x => p.eval x) := by
  classical
  exact ⟨{p}, by simp, fun x => ⟨p, by simp⟩⟩

theorem constant_hasPieces (c : ℝ) (d : ℕ) : HasPieces d (fun _ => c) := by
  simpa only [natDegree_C, eval_C] using
    (polynomial_hasPieces (C c)).mono (show (C c).natDegree ≤ d by simp)

theorem input_hasPieces : HasPieces 1 id := by
  change HasPieces 1 (fun x : ℝ => x)
  simpa using polynomial_hasPieces (X : ℝ[X])

private theorem combine {d e k : ℕ} {f g : ℝ → ℝ} (hf : HasPieces d f) (hg : HasPieces e g)
    (op : ℝ[X] → ℝ[X] → ℝ[X]) (val : ℝ → ℝ → ℝ)
    (hdeg : ∀ p q, p.natDegree ≤ d → q.natDegree ≤ e → (op p q).natDegree ≤ k)
    (heval : ∀ p q x, val (p.eval x) (q.eval x) = (op p q).eval x) :
    HasPieces k (fun x => val (f x) (g x)) := by
  classical
  obtain ⟨F,hF,hf⟩ := hf
  obtain ⟨G,hG,hg⟩ := hg
  refine ⟨(F ×ˢ G).image (fun z => op z.1 z.2), ?_, ?_⟩
  · intro p hp
    obtain ⟨⟨a,b⟩, hab, rfl⟩ := Finset.mem_image.mp hp
    obtain ⟨ha,hb⟩ := Finset.mem_product.mp hab
    exact hdeg a b (hF a ha) (hG b hb)
  · intro x
    obtain ⟨p,hp,ep⟩ := hf x
    obtain ⟨q,hq,eq⟩ := hg x
    exact ⟨op p q, Finset.mem_image.mpr ⟨(p,q), Finset.mem_product.mpr ⟨hp,hq⟩, rfl⟩,
      by change val (f x) (g x) = _; rw [ep,eq,heval]⟩

theorem HasPieces.add {d : ℕ} {f g : ℝ → ℝ} (hf : HasPieces d f) (hg : HasPieces d g) :
    HasPieces d (fun x => f x + g x) :=
  combine hf hg (· + ·) (· + ·)
    (fun p q hp hq => (natDegree_add_le ..).trans (max_le hp hq)) (by simp)

theorem HasPieces.mul {d e : ℕ} {f g : ℝ → ℝ} (hf : HasPieces d f) (hg : HasPieces e g) :
    HasPieces (d + e) (fun x => f x * g x) :=
  combine hf hg (· * ·) (· * ·)
    (fun p q hp hq => (natDegree_mul_le ..).trans (Nat.add_le_add hp hq)) (by simp)

theorem sum_hasPieces {ι : Type*} [Fintype ι] {d : ℕ} (f : ι → ℝ → ℝ)
    (hf : ∀ i, HasPieces d (f i)) : HasPieces d (fun x => ∑ i, f i x) := by
  classical
  suffices ∀ s : Finset ι, HasPieces d (fun x => ∑ i ∈ s, f i x) from this Finset.univ
  intro s
  induction s using Finset.induction_on with
  | empty => simpa using constant_hasPieces 0 d
  | insert i s hi ih => simpa only [Finset.sum_insert hi] using (hf i).add ih

/-- Finite choice includes pointwise max, min, ReLU, and arbitrary finite routing. -/
theorem select_hasPieces {ι : Type*} [Finite ι] {d : ℕ} (f : ι → ℝ → ℝ)
    (hf : ∀ i, HasPieces d (f i)) (select : ℝ → ι) :
    HasPieces d (fun x => f (select x) x) := by
  classical
  let _ := Fintype.ofFinite ι
  choose C hd hc using hf
  refine ⟨Finset.univ.biUnion C, ?_, ?_⟩
  · intro p hp
    obtain ⟨i,_,hi⟩ := Finset.mem_biUnion.mp hp
    exact hd i p hi
  · intro x
    obtain ⟨p,hp,he⟩ := hc (select x) x
    exact ⟨p, Finset.mem_biUnion.mpr ⟨select x, Finset.mem_univ _, hp⟩, he⟩

/-- Each coordinate of the actual matrix operation has degree at most the
sum of the degree budgets of its query, key and value coordinates. -/
theorem rawHead_hasPieces {I J D O : Type*} [Fintype J] [Fintype D] {a b c : ℕ}
    (Q : ℝ → Matrix I D ℝ) (K : ℝ → Matrix J D ℝ) (V : ℝ → Matrix J O ℝ)
    (hQ : ∀ i j, HasPieces a (fun x => Q x i j))
    (hK : ∀ i j, HasPieces b (fun x => K x i j))
    (hV : ∀ i j, HasPieces c (fun x => V x i j)) (i : I) (o : O) :
    HasPieces (a + b + c) (fun x => rawHead (Q x) (K x) (V x) i o) := by
  simp only [rawHead, Matrix.mul_apply, Matrix.transpose_apply]
  exact sum_hasPieces _ fun j => (sum_hasPieces _ fun k => (hQ i k).mul (hK j k)).mul (hV j o)

/-- On an infinite set, a polynomial represented by a finite choice of
polynomials must coincide identically with one of the choices. -/
theorem target_mem_pieces (p : ℝ[X]) (C : Finset ℝ[X]) {S : Set ℝ} (hS : S.Infinite)
    (hfit : ∀ x ∈ S, ∃ q ∈ C, p.eval x = q.eval x) : p ∈ C := by
  classical
  by_contra hn
  let diff := ∏ q ∈ C, (p-q)
  have hd : diff ≠ 0 := Finset.prod_ne_zero_iff.mpr (fun q hq => sub_ne_zero.mpr
    (fun he => hn (he ▸ hq)))
  apply hS
  apply (Polynomial.finite_setOfPred_isRoot hd).subset
  intro x hx
  obtain ⟨q,hq,he⟩ := hfit x hx
  change diff.eval x = 0
  rw [show diff.eval x = ∏ t ∈ C, (p-t).eval x by simp [diff, eval_prod]]
  exact Finset.prod_eq_zero hq (by simp [he])

theorem degree_le_on_infinite {d : ℕ} {f : ℝ → ℝ} (hf : HasPieces d f)
    (p : ℝ[X]) {S : Set ℝ} (hS : S.Infinite) (he : ∀ x ∈ S, f x = p.eval x) :
    p.natDegree ≤ d := by
  obtain ⟨C, hd, hc⟩ := hf
  refine hd p (target_mem_pieces p C hS ?_)
  intro x hx
  simpa only [← he x hx] using hc x


inductive Keys where
  | fixed
  | adaptive
deriving DecidableEq

/-- The multiplicative arity of one attention operation. -/
def Keys.arity : Keys → ℕ
  | .fixed => 2
  | .adaptive => 3

/-- A scalar output coordinate of a finite circuit. Only unnormalized
attention advances the depth counter. Any finite affine or selection network
can occur before, after, or between attention layers. Input is one real scalar. -/
inductive Circuit (keys : Keys) : ℕ → (ℝ → ℝ) → Prop where
  | input : Circuit keys 0 id
  | constant (t : ℕ) (c : ℝ) : Circuit keys t (fun _ => c)
  | carry {t f} : Circuit keys t f → Circuit keys (t+1) f
  | affine {t k : ℕ} (bias : ℝ) (w : Fin k → ℝ) (F : Fin k → ℝ → ℝ)
      (h : ∀ j, Circuit keys t (F j)) :
      Circuit keys t (fun x => bias + ∑ j, w j * F j x)
  | select {ι : Type} [Fintype ι] {t : ℕ} (which : ℝ → ι) (F : ι → ℝ → ℝ)
      (h : ∀ j, Circuit keys t (F j)) : Circuit keys t (fun x => F (which x) x)
  | fixedHead {t m n d o : ℕ} (Q : ℝ → Matrix (Fin m) (Fin d) ℝ)
      (K : Matrix (Fin n) (Fin d) ℝ) (V : ℝ → Matrix (Fin n) (Fin o) ℝ)
      (i : Fin m) (j : Fin o) (hq : ∀ a b, Circuit keys t (fun x => Q x a b))
      (hv : ∀ a b, Circuit keys t (fun x => V x a b)) :
      Circuit keys (t+1) (fun x => rawHead (Q x) K (V x) i j)
  | mutableHead {t m n d o : ℕ} (allowed : keys = .adaptive)
      (Q : ℝ → Matrix (Fin m) (Fin d) ℝ) (K : ℝ → Matrix (Fin n) (Fin d) ℝ)
      (V : ℝ → Matrix (Fin n) (Fin o) ℝ) (i : Fin m) (j : Fin o)
      (hq : ∀ a b, Circuit keys t (fun x => Q x a b))
      (hk : ∀ a b, Circuit keys t (fun x => K x a b))
      (hv : ∀ a b, Circuit keys t (fun x => V x a b)) :
      Circuit keys (t+1) (fun x => rawHead (Q x) (K x) (V x) i j)

theorem Circuit.relu {keys t f} (h : Circuit keys t f) :
    Circuit keys t (fun x => max (f x) 0) := by
  classical
  let F : Bool → ℝ → ℝ := fun b => if b then f else fun _ => 0
  have hf (b : Bool) : Circuit keys t (F b) := by
    cases b
    · exact Circuit.constant _ _
    · exact h
  have hc := Circuit.select (fun x => decide (0 ≤ f x)) F hf
  convert hc using 1
  funext x
  by_cases hx : 0 ≤ f x
  · simp [F,hx]
  · simp [F,hx,max_eq_right (le_of_not_ge hx)]

theorem Circuit.degree_bound {keys t f} (h : Circuit keys t f) : HasPieces (keys.arity ^ t) f := by
  have hbase : 2 ≤ keys.arity := by cases keys <;> decide
  induction h with
  | input => simpa using input_hasPieces
  | constant t c => exact constant_hasPieces c _
  | carry h ih =>
    apply ih.mono
    rw [pow_succ]
    exact Nat.le_mul_of_pos_right _ (by omega)
  | affine bias w F _ ih =>
    apply (constant_hasPieces bias _).add
    apply sum_hasPieces
    intro j
    simpa only [Nat.zero_add] using (constant_hasPieces (w j) 0).mul (ih j)
  | select which F _ ih => exact select_hasPieces F ih which
  | @fixedHead t m n d o Q K V i j _ _ ihQ ihV =>
    have hraw := rawHead_hasPieces Q (fun _ => K) V ihQ
      (fun a b => constant_hasPieces (K a b) 0) ihV i j
    apply hraw.mono
    rw [pow_succ, Nat.add_zero, ← Nat.mul_two]
    exact Nat.mul_le_mul_left _ hbase
  | @mutableHead t m n d o hk Q K V i j _ _ _ ihQ ihK ihV =>
    have hraw := rawHead_hasPieces Q K V ihQ ihK ihV i j
    apply hraw.mono
    rw [hk, pow_succ, Keys.arity]
    omega

/-- If the output agrees with a polynomial on any infinite input set, that
polynomial's degree is at most 2^t for fixed keys and 3^t for adaptive keys. -/
theorem polynomial_degree_necessary {keys t f} (h : Circuit keys t f) (p : ℝ[X])
    {S : Set ℝ} (hS : S.Infinite) (he : ∀ x ∈ S, f x = p.eval x) :
    p.natDegree ≤ keys.arity ^ t := degree_le_on_infinite h.degree_bound p hS he

/-- One token, one key coordinate and one value coordinate suffice to
multiply two represented numbers using the constant key 1. -/
theorem Circuit.product {keys t f g} (hf : Circuit keys t f) (hg : Circuit keys t g) :
    Circuit keys (t+1) (fun x => f x * g x) := by
  let Q (x : ℝ) : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => f x
  let K : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => 1
  let V (x : ℝ) : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => g x
  have h := Circuit.fixedHead Q K V 0 0 (fun _ _ => hf) (fun _ _ => hg)
  have he (x : ℝ) : rawHead (Q x) K (V x) 0 0 = f x * g x := by
    rw [rawHead, Matrix.mul_apply, Fin.sum_univ_one, Matrix.mul_apply, Fin.sum_univ_one]
    change f x * 1 * g x = _
    ring
  simpa only [he] using h

/-- With an input-dependent key, the scalar one-token head multiplies three
represented numbers in one layer. -/
theorem Circuit.triple {t f g v} (hf : Circuit .adaptive t f) (hg : Circuit .adaptive t g)
    (hv : Circuit .adaptive t v) :
    Circuit .adaptive (t+1) (fun x => f x * g x * v x) := by
  let Q (x : ℝ) : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => f x
  let K (x : ℝ) : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => g x
  let V (x : ℝ) : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => v x
  have h := Circuit.mutableHead rfl Q K V 0 0 (fun _ _ => hf) (fun _ _ => hg) (fun _ _ => hv)
  have he (x : ℝ) : rawHead (Q x) (K x) (V x) 0 0 = f x * g x * v x := by
    rw [rawHead, Matrix.mul_apply, Fin.sum_univ_one, Matrix.mul_apply, Fin.sum_univ_one]
    rfl
  simpa only [he] using h

/-- Every integer exponent up to the degree bound is attainable. -/
theorem monomial_sufficient (keys : Keys) (t m : ℕ) (hm : m ≤ keys.arity ^ t) :
    Circuit keys t (fun x : ℝ => x^m) := by
  induction t generalizing m with
  | zero =>
    rw [pow_zero] at hm
    rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hm with rfl | rfl
    · simpa using Circuit.constant (keys := keys) 0 1
    · simp only [pow_one]
      exact Circuit.input
  | succ t ih =>
    rw [pow_succ] at hm
    cases keys with
    | fixed =>
      change m ≤ 2^t * 2 at hm
      let a := min m (2^t)
      let b := m - a
      have ha : a ≤ 2^t := min_le_right ..
      have hb : b ≤ 2^t := by dsimp [a,b]; omega
      have hab : a+b=m := by dsimp [a,b]; omega
      have h := (ih a ha).product (ih b hb)
      simpa only [← pow_add, hab] using h
    | adaptive =>
      change m ≤ 3^t * 3 at hm
      let a := min m (3^t)
      let b := min (m-a) (3^t)
      let c := m-a-b
      have ha : a ≤ 3^t := min_le_right ..
      have hb : b ≤ 3^t := min_le_right ..
      have hc : c ≤ 3^t := by dsimp [a,b,c]; omega
      have habc : a+b+c=m := by dsimp [a,b,c]; omega
      have h := (ih a ha).triple (ih b hb) (ih c hc)
      simpa only [← pow_add,habc] using h

/-- Sharp classification at arbitrary finite width. Finite selection does
not alter the exact univariate polynomials attainable at a given head depth. -/
theorem polynomial_exact_iff (keys : Keys) (t : ℕ) (p : ℝ[X]) :
    Circuit keys t (fun x => p.eval x) ↔ p.natDegree ≤ keys.arity ^ t := by
  constructor
  · intro hc
    exact polynomial_degree_necessary hc p Set.infinite_univ (fun _ _ => rfl)
  · intro hd
    let F (k : Fin (p.natDegree + 1)) (x : ℝ) := x^k.val
    have hc := Circuit.affine 0 (fun k : Fin (p.natDegree+1) => p.coeff k.val) F
      (fun k => monomial_sufficient keys t k.val ((Nat.le_of_lt_succ k.isLt).trans hd))
    convert hc using 1
    funext x
    have he := Polynomial.eval_eq_sum_range' (Nat.lt_succ_self p.natDegree) x
    rw [← Fin.sum_univ_eq_sum_range] at he
    simpa [F] using he

/-- Exact characterization of the whole finite-selection class. The selector
may be discontinuous and is allowed to depend on the original scalar input. -/
theorem circuit_iff_finite_pieces (keys : Keys) (t : ℕ) (f : ℝ → ℝ) :
    Circuit keys t f ↔ HasPieces (keys.arity ^ t) f := by
  refine ⟨Circuit.degree_bound, ?_⟩
  rintro ⟨C, hd, hf⟩
  classical
  choose q hq he using hf
  let sel (x : ℝ) : C := ⟨q x, hq x⟩
  let vals (i : C) (x : ℝ) := i.val.eval x
  have hF (i : C) : Circuit keys t (vals i) :=
    (polynomial_exact_iff keys t i.val).mpr (hd i.val i.property)
  have hrep : f = fun x => vals (sel x) x := funext he
  rw [hrep]
  exact Circuit.select sel vals hF

/-- The minimum attention depth for the scalar power x^m. -/
theorem monomial_depth_iff (keys : Keys) (t m : ℕ) :
    Circuit keys t (fun x : ℝ => x^m) ↔ Nat.clog keys.arity m ≤ t := by
  have hb : 1 < keys.arity := by cases keys <;> decide
  rw [Nat.clog_le_iff_le_pow hb]
  simpa using polynomial_exact_iff keys t ((X : ℝ[X]) ^ m)

/-- An explicit tied one-token head attaining maximal degree at every depth. -/
def scalarHead (keys : Keys) (x : ℝ) : ℝ :=
  let q : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => x
  let k : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => match keys with
    | .fixed => 1
    | .adaptive => x
  rawHead q k q 0 0

theorem scalarHead_exact (keys : Keys) (x : ℝ) : scalarHead keys x = x ^ keys.arity := by
  let q : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => x
  have h (key : Matrix (Fin 1) (Fin 1) ℝ) : rawHead q key q 0 0 = x * key 0 0 * x := by
    rw [rawHead, Matrix.mul_apply, Fin.sum_univ_one, Matrix.mul_apply, Fin.sum_univ_one,
      Matrix.transpose_apply]
  cases keys with
  | fixed =>
    let key : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => 1
    change rawHead q key q 0 0 = x^2
    exact (h key).trans (by simp [key, pow_two])
  | adaptive =>
    change rawHead q q q 0 0 = x^3
    rw [h]
    change x*x*x = x^3
    ring

theorem tied_scalarHead (keys : Keys) (t : ℕ) (x : ℝ) :
    (scalarHead keys)^[t] x = x ^ (keys.arity ^ t) := by
  induction t with
  | zero => simp
  | succ t ih => rw [Function.iterate_succ_apply', scalarHead_exact, ih, ← pow_mul, pow_succ]

/-- Even on finite data, a target strictly above every candidate degree
can agree at at most m times the number of candidates when its degree is m. -/
theorem finite_agreement_card (p : ℝ[X]) (C : Finset ℝ[X]) (E : Finset ℝ)
    (hdeg : ∀ q ∈ C, q.natDegree < p.natDegree)
    (hfit : ∀ x ∈ E, ∃ q ∈ C, p.eval x = q.eval x) :
    E.card ≤ C.card * p.natDegree := by
  classical
  let diff := ∏ q ∈ C, (p-q)
  have hne : diff ≠ 0 := Finset.prod_ne_zero_iff.mpr fun q hq =>
    sub_ne_zero.mpr fun h => (hdeg q hq).ne (congrArg natDegree h.symm)
  have he : E ⊆ diff.roots.toFinset := by
    intro x hx
    obtain ⟨q,hq,h⟩ := hfit x hx
    apply Multiset.mem_toFinset.mpr
    apply (mem_roots hne).mpr
    change diff.eval x = 0
    rw [show diff.eval x = ∏ t ∈ C, (p-t).eval x by simp [diff, eval_prod]]
    exact Finset.prod_eq_zero hq (by simp [h])
  calc
    E.card ≤ diff.roots.toFinset.card := Finset.card_le_card he
    _ ≤ diff.roots.card := Multiset.toFinset_card_le _
    _ ≤ diff.natDegree := card_roots' _
    _ ≤ ∑ q ∈ C, (p-q).natDegree := natDegree_prod_le _ _
    _ ≤ ∑ _q ∈ C, p.natDegree := Finset.sum_le_sum fun q hq =>
      (natDegree_sub_le ..).trans (max_le le_rfl (hdeg q hq).le)
    _ = _ := by simp

end RigorousNN.Autoregressive.ParallelIteration.RawDepth
