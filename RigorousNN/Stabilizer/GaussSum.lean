/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Stabilizer.NormalForm

/-!
# Binary quadratic Gauss-sum elimination

Following Lu, Gao & Duan (2019, `arXiv:1810.02352`, Appendix C), this file
formalizes `BinaryGaussSum` over `n` visible bits and `m` hidden bits,
single-variable elimination (`BinaryGaussSum.elim_one`), and full elimination
to a `QuadraticNormalForm` (`BinaryGaussSum.elim_all`).
-/

open scoped BigOperators

namespace RigorousNN
namespace Stabilizer

open RigorousNN.RBM

/-! ### Lu--Gao--Duan Appendix C Binary Quadratic Gauss Sums and Elimination -/

/-- A binary quadratic Gauss sum over `n` visible bits and `m` hidden bits,
combined with a list of already-extracted visible parity constraints:
`Ψ(v) = scale · (∏_{pc ∈ cs} δ(pc(v)=0)) · ∑_{h ∈ {0,1}^m} powI(L(v,h) + 2 Q(v,h))`. -/
structure BinaryGaussSum (n m : ℕ) where
  scale : ℂ
  scale_ne_zero : scale ≠ 0
  lin : Fin (n + m) → ZMod 4
  quad : Fin (n + m) → Fin (n + m) → ZMod 2
  constraints : List (ParityConstraint n)

/-- Combine `v : Fin n → Fin 2` and `h : Fin m → Fin 2` into `Fin (n + m) → Fin 2`. -/
def joinBits {n m : ℕ} (v : Fin n → Fin 2) (h : Fin m → Fin 2) : Fin (n + m) → Fin 2 :=
  Fin.append v h

/-- Total `ZMod 4` phase exponent of a `BinaryGaussSum` on `x : Fin (n + m) → Fin 2`. -/
def BinaryGaussSum.exponent {n m : ℕ} (g : BinaryGaussSum n m) (x : Fin (n + m) → Fin 2) : ZMod 4 :=
  (∑ a : Fin (n + m), g.lin a * bit4 (x a)) +
  (∑ a : Fin (n + m), ∑ b : Fin (n + m) with a < b,
    twoMul (g.quad a b) * bit4 (x a) * bit4 (x b))

/-- Evaluate a `BinaryGaussSum` on visible configuration `v : Fin n → Fin 2`. -/
def BinaryGaussSum.eval {n m : ℕ} (g : BinaryGaussSum n m) (v : Fin n → Fin 2) : ℂ :=
  g.scale *
    (g.constraints.map fun pc => pc.indicator v).prod *
    ∑ h : Fin m → Fin 2, powI (g.exponent (joinBits v h))

/-- When `m = 0`, a `BinaryGaussSum n 0` is already a `QuadraticNormalForm n`. -/
def BinaryGaussSum.toNormalForm {n : ℕ} (g : BinaryGaussSum n 0) : QuadraticNormalForm n where
  scale := g.scale
  scale_ne_zero := g.scale_ne_zero
  lin := fun i => g.lin (Fin.cast (Nat.add_zero n).symm i)
  quad := fun i j => g.quad (Fin.cast (Nat.add_zero n).symm i) (Fin.cast (Nat.add_zero n).symm j)
  constraints := g.constraints

lemma BinaryGaussSum.toNormalForm_eval {n : ℕ} (g : BinaryGaussSum n 0) (v : Fin n → Fin 2) :
    g.toNormalForm.eval v = g.eval v := by
  unfold QuadraticNormalForm.eval BinaryGaussSum.toNormalForm BinaryGaussSum.eval
  dsimp only
  have hsum0 : (∑ h : Fin 0 → Fin 2, powI (g.exponent (joinBits v h))) =
      powI (g.exponent (joinBits v Fin.elim0)) := by
    rw [Fintype.sum_unique]
    exact congrArg (fun h => powI (g.exponent (joinBits v h))) (Subsingleton.elim _ _)
  rw [hsum0]
  unfold BinaryGaussSum.exponent
  have hcast : ∀ a : Fin (n + 0), joinBits v Fin.elim0 a = v (finCongr (Nat.add_zero n) a) := by
    intro a
    have hlt : a.val < n := by omega
    have heq : a = Fin.castAdd 0 ⟨a.val, hlt⟩ := by ext; simp
    rw [heq]; simp [joinBits, finCongr]
  have hprod_fin :
      (∏ a : Fin (n + 0), powI (∑ b : Fin (n + 0) with a < b,
        twoMul (g.quad a b) * bit4 (joinBits v Fin.elim0 a) * bit4 (joinBits v Fin.elim0 b))) =
      ∏ i : Fin n, ∏ j : Fin n with i < j,
        powI (twoMul (g.quad (Fin.cast (Nat.add_zero n).symm i)
            (Fin.cast (Nat.add_zero n).symm j)) *
          bit4 (v i) * bit4 (v j)) := by
    refine Fintype.prod_equiv (finCongr (Nat.add_zero n)) _ _ fun a => ?_
    rw [powI_sum]
    refine Finset.prod_bij (fun b _ => finCongr (Nat.add_zero n) b) ?_ ?_ ?_ ?_
    · intro b hb
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hb ⊢
      exact hb
    · intro b₁ _ b₂ _ h; exact (finCongr (Nat.add_zero n)).injective h
    · intro j hj
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj
      refine ⟨(finCongr (Nat.add_zero n)).symm j, ?_, by simp⟩
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      exact hj
    · intro b _
      rw [hcast a, hcast b]
      rfl
  have hlin_eq : (∑ a : Fin (n + 0), g.lin a * bit4 (joinBits v Fin.elim0 a)) =
      ∑ i : Fin n, g.lin (Fin.cast (Nat.add_zero n).symm i) * bit4 (v i) := by
    refine Fintype.sum_equiv (finCongr (Nat.add_zero n)) _ _ fun a => ?_
    rw [hcast a]; rfl
  rw [powI_add, hlin_eq]
  conv_rhs => arg 2; arg 2; rw [powI_sum]
  rw [hprod_fin]
  ring

lemma sum_univ_add_succ {α : Type*} [AddCommMonoid α] {n m : ℕ}
    (f : Fin (n + (m + 1)) → α) :
    (∑ a : Fin (n + (m + 1)), f a) =
      (∑ a : Fin (n + m), f a.castSucc) + f (Fin.last (n + m)) :=
  Fin.sum_univ_castSucc f

private lemma snoc_last_add {α : Type*} {n m : ℕ} (y : Fin (n + m) → α) (t : α) :
    Fin.snoc (α := fun _ => α) y t (Fin.last (n + m)) = t := by
  simp [Fin.snoc]

/-- Helper: splitting a `Fin (n + (m + 1))` sum into `Fin (n + m)` and `Fin.last (n + m)`. -/
lemma exponent_snoc {n m : ℕ} (g : BinaryGaussSum n (m + 1))
    (y : Fin (n + m) → Fin 2) (t : Fin 2) :
    g.exponent (Fin.snoc y t) =
      (∑ a : Fin (n + m), g.lin a.castSucc * bit4 (y a)) +
      (∑ a : Fin (n + m), ∑ b : Fin (n + m) with a < b,
        twoMul (g.quad a.castSucc b.castSucc) * bit4 (y a) * bit4 (y b)) +
      bit4 t * (g.lin (Fin.last (n + m)) +
        twoMul (∑ a : Fin (n + m), g.quad a.castSucc (Fin.last (n + m)) * bit2 (y a))) := by
  unfold BinaryGaussSum.exponent
  rw [sum_univ_add_succ, sum_univ_add_succ]
  simp only [Fin.snoc_castSucc, snoc_last_add]
  have hlast_empty : (∑ b : Fin ((n + m) + 1) with Fin.last (n + m) < b,
      twoMul (g.quad (Fin.last (n + m)) b) * bit4 t *
        bit4 (Fin.snoc (α := fun _ => Fin 2) y t b)) = 0 := by
    apply Finset.sum_eq_zero
    intro b hb
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hb
    exact absurd hb (not_lt.mpr (Fin.le_last b))
  erw [hlast_empty]
  rw [add_zero]
  have hinner : ∀ a : Fin (n + m),
      (∑ b : Fin ((n + m) + 1) with a.castSucc < b,
        twoMul (g.quad a.castSucc b) * bit4 (y a) * bit4 (Fin.snoc (α := fun _ => Fin 2) y t b)) =
      (∑ b : Fin (n + m) with a < b,
        twoMul (g.quad a.castSucc b.castSucc) * bit4 (y a) * bit4 (y b)) +
      twoMul (g.quad a.castSucc (Fin.last (n + m))) * bit4 (y a) * bit4 t := by
    intro a
    rw [Finset.sum_filter, Fin.sum_univ_castSucc, Finset.sum_filter]
    have hlt_last : a.castSucc < Fin.last (n + m) := Fin.castSucc_lt_last a
    simp only [Fin.castSucc_lt_castSucc_iff, Fin.snoc_castSucc, snoc_last_add, ite_eq_left hlt_last]
  have hsum_inner :
      (∑ a : Fin (n + m), ∑ b : Fin (n + (m + 1)) with a.castSucc < b,
        twoMul (g.quad a.castSucc b) * bit4 (y a) * bit4 (Fin.snoc (α := fun _ => Fin 2) y t b)) =
      (∑ a : Fin (n + m), ∑ b : Fin (n + m) with a < b,
        twoMul (g.quad a.castSucc b.castSucc) * bit4 (y a) * bit4 (y b)) +
      (∑ a : Fin (n + m), twoMul (g.quad a.castSucc (Fin.last (n + m))) * bit4 (y a) * bit4 t) := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun a _ => hinner a
  erw [hsum_inner]
  have hcross : bit4 t *
        twoMul (∑ a : Fin (n + m), g.quad a.castSucc (Fin.last (n + m)) * bit2 (y a)) =
      ∑ a : Fin (n + m), twoMul (g.quad a.castSucc (Fin.last (n + m))) * bit4 (y a) * bit4 t := by
    rw [twoMul_sum, Finset.mul_sum]
    congr 1; ext a
    rw [twoMul_mul_bit4]
    ring
  rw [mul_add, hcross]
  ring

/-- Four-case Gauss-sum evaluation over `t : Fin 2` (Lu--Gao--Duan Appendix C). -/
lemma gauss_sum_bit_zero (A : ZMod 2) :
    (∑ t : Fin 2, powI (bit4 t * (0 + twoMul A))) = if A = 0 then 2 else 0 := by
  rw [Fin.sum_univ_two]
  rcases zmod2_cases A with rfl | rfl
  · have h0 : bit4 0 * (0 + twoMul 0) = 0 := by decide
    have h1 : bit4 1 * (0 + twoMul 0) = 0 := by decide
    rw [h0, h1]; simp; norm_num
  · have h0 : bit4 0 * (0 + twoMul 1) = 0 := by decide
    have h1 : bit4 1 * (0 + twoMul 1) = 2 := by decide
    have hne : (1 : ZMod 2) ≠ 0 := by decide
    rw [h0, h1]; simp [hne]

lemma gauss_sum_bit_two (A : ZMod 2) :
    (∑ t : Fin 2, powI (bit4 t * (2 + twoMul A))) = if (1 : ZMod 2) + A = 0 then 2 else 0 := by
  rw [Fin.sum_univ_two]
  rcases zmod2_cases A with rfl | rfl
  · have h0 : bit4 0 * (2 + twoMul 0) = 0 := by decide
    have h1 : bit4 1 * (2 + twoMul 0) = 2 := by decide
    rw [h0, h1]; simp
  · have h0 : bit4 0 * (2 + twoMul 1) = 0 := by decide
    have h1 : bit4 1 * (2 + twoMul 1) = 0 := by decide
    have heq : (1 : ZMod 2) + 1 = 0 := by decide
    rw [h0, h1]; simp [heq]; norm_num

lemma gauss_sum_bit_even (c A : ZMod 2) :
    (∑ t : Fin 2, powI (bit4 t * (twoMul c + twoMul A))) = if c + A = 0 then 2 else 0 := by
  rcases zmod2_cases c with rfl | rfl
  · simpa [twoMul_zero] using gauss_sum_bit_zero A
  · simpa [show twoMul 1 = 2 by decide] using gauss_sum_bit_two A

lemma gauss_sum_bit_one (A : ZMod 2) :
    (∑ t : Fin 2, powI (bit4 t * (1 + twoMul A))) = (1 + Complex.I) * powI (3 * lift4 A) := by
  rw [Fin.sum_univ_two]
  rcases zmod2_cases A with rfl | rfl
  · have h0 : bit4 0 * (1 + twoMul 0) = 0 := by decide
    have h1 : bit4 1 * (1 + twoMul 0) = 1 := by decide
    have h3 : (3 : ZMod 4) * lift4 0 = 0 := by decide
    rw [h0, h1, h3]; simp
  · have h0 : bit4 0 * (1 + twoMul 1) = 0 := by decide
    have h1 : bit4 1 * (1 + twoMul 1) = 3 := by decide
    have h3 : (3 : ZMod 4) * lift4 1 = 3 := by decide
    rw [h0, h1, h3]; simp; ring_nf; simp [Complex.I_sq]; ring

lemma gauss_sum_bit_three (A : ZMod 2) :
    (∑ t : Fin 2, powI (bit4 t * (3 + twoMul A))) = (1 - Complex.I) * powI (1 * lift4 A) := by
  rw [Fin.sum_univ_two]
  rcases zmod2_cases A with rfl | rfl
  · have h0 : bit4 0 * (3 + twoMul 0) = 0 := by decide
    have h1 : bit4 1 * (3 + twoMul 0) = 3 := by decide
    have h3 : (1 : ZMod 4) * lift4 0 = 0 := by decide
    rw [h0, h1, h3]; simp; ring
  · have h0 : bit4 0 * (3 + twoMul 1) = 0 := by decide
    have h1 : bit4 1 * (3 + twoMul 1) = 1 := by decide
    have h3 : (1 : ZMod 4) * lift4 1 = 1 := by decide
    rw [h0, h1, h3]; simp; ring_nf; simp [Complex.I_sq]; ring

/-- Re-indexing hidden bits by an equivalence `e : Equiv.Perm (Fin m)` preserves
the value of a `BinaryGaussSum` (after symmetrizing upper-triangular entries). -/
def BinaryGaussSum.permuteHidden {n m : ℕ} (g : BinaryGaussSum n m) (e : Equiv.Perm (Fin m)) :
    BinaryGaussSum n m :=
  let π : Equiv.Perm (Fin (n + m)) :=
    (finSumFinEquiv.symm.trans ((Equiv.refl (Fin n)).sumCongr e)).trans finSumFinEquiv
  { scale := g.scale
    scale_ne_zero := g.scale_ne_zero
    lin := fun a => g.lin (π a)
    quad := fun a b => if π a < π b then g.quad (π a) (π b) else g.quad (π b) (π a)
    constraints := g.constraints }

lemma BinaryGaussSum.permuteHidden_eval {n m : ℕ} (g : BinaryGaussSum n m)
    (e : Equiv.Perm (Fin m)) (v : Fin n → Fin 2) :
    (g.permuteHidden e).eval v = g.eval v := by
  let π : Equiv.Perm (Fin (n + m)) :=
    (finSumFinEquiv.symm.trans ((Equiv.refl (Fin n)).sumCongr e)).trans finSumFinEquiv
  unfold BinaryGaussSum.eval
  congr 1
  refine Fintype.sum_equiv (Equiv.arrowCongr e (Equiv.refl (Fin 2))) _ _ fun h => ?_
  congr 1
  have hjoin : ∀ a : Fin (n + m),
      joinBits v (Equiv.arrowCongr e (Equiv.refl (Fin 2)) h) (π a) = joinBits v h a := by
    intro a
    refine Fin.addCases (fun i => ?_) (fun j => ?_) a
    · have hπ : π (Fin.castAdd m i) = Fin.castAdd m i := by
        simp [π, finSumFinEquiv]
      rw [hπ]
      simp [joinBits]
    · have hπ : π (Fin.natAdd n j) = Fin.natAdd n (e j) := by
        simp [π, finSumFinEquiv]
      rw [hπ]
      simp [joinBits]
  unfold BinaryGaussSum.exponent BinaryGaussSum.permuteHidden
  dsimp only
  congr 1
  · refine Fintype.sum_equiv π _ _ fun a => ?_
    rw [hjoin a]
  · -- Both sides sum over unordered pairs `{a, b}` (`a ≠ b`).
    have hpair : ∀ (f : Fin (n + m) → Fin (n + m) → ZMod 4)
        (hsym : ∀ a b, f a b = f b a),
        (∑ a : Fin (n + m), ∑ b : Fin (n + m) with a < b, f a b) =
        ∑ a : Fin (n + m), ∑ b : Fin (n + m) with π a < π b, f a b := by
      intro f hsym
      -- Map each `{a, b}` with `a < b` to the ordered pair `(min (π a) (π b), max (π a) (π b))`.
      -- Use unordered 2-subsets `Finset.powersetCard 2 univ` as canonical index!
      have hcanon : ∀ (p : Fin (n + m) → Fin (n + m) → Prop) [DecidableRel p]
          (hanti : ∀ a b, a ≠ b → (p a b ↔ ¬ p b a))
          (hirr : ∀ a, ¬ p a a),
          (∑ a : Fin (n + m), ∑ b : Fin (n + m) with p a b, f a b) =
          ∑ s ∈ Finset.powersetCard 2 (Finset.univ : Finset (Fin (n + m))),
            if h : ∃ a b, a ≠ b ∧ s = {a, b} then f h.choose h.choose_spec.choose else 0 := by
        intro p _ hanti hirr
        rw [Finset.sum_sigma']
        refine Finset.sum_bij (fun x _ => ({x.1, x.2} : Finset (Fin (n + m)))) ?_ ?_ ?_ ?_
        · intro x hx
          have hpx : p x.1 x.2 := (Finset.mem_filter.mp (Finset.mem_sigma.mp hx).2).2
          have hne : x.1 ≠ x.2 := fun h => hirr x.1 (h ▸ hpx)
          rw [Finset.mem_powersetCard]
          exact ⟨Finset.subset_univ _, Finset.card_pair hne⟩
        · intro x hx y hy heq
          have hpx : p x.1 x.2 := (Finset.mem_filter.mp (Finset.mem_sigma.mp hx).2).2
          have hpy : p y.1 y.2 := (Finset.mem_filter.mp (Finset.mem_sigma.mp hy).2).2
          have hnex : x.1 ≠ x.2 := fun h => hirr x.1 (h ▸ hpx)
          have hney : y.1 ≠ y.2 := fun h => hirr y.1 (h ▸ hpy)
          have h1 : x.1 ∈ ({y.1, y.2} : Finset _) := by
            rw [← heq]; exact Finset.mem_insert_self _ _
          have h2 : x.2 ∈ ({y.1, y.2} : Finset _) := by
            rw [← heq]; exact Finset.mem_insert_of_mem (Finset.mem_singleton_self _)
          simp only [Finset.mem_insert, Finset.mem_singleton] at h1 h2
          rcases h1 with h1' | h1' <;> rcases h2 with h2' | h2'
          · exact absurd (h1'.trans h2'.symm) hnex
          · cases x; cases y; dsimp at h1' h2'; subst h1'; subst h2'; rfl
          · exfalso; rw [h1', h2'] at hpx; exact (hanti _ _ hney).mp hpy hpx
          · exact absurd (h1'.trans h2'.symm) hnex
        · intro s hs
          rw [Finset.mem_powersetCard] at hs
          rcases Finset.card_eq_two.mp hs.2 with ⟨a, b, hab, rfl⟩
          by_cases h : p a b
          · exact ⟨⟨a, b⟩,
              Finset.mem_sigma.mpr
                ⟨Finset.mem_univ _, Finset.mem_filter.mpr ⟨Finset.mem_univ _, h⟩⟩,
              rfl⟩
          · have hba : p b a := (hanti b a hab.symm).mpr (by simpa using h)
            exact ⟨⟨b, a⟩,
              Finset.mem_sigma.mpr
                ⟨Finset.mem_univ _, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hba⟩⟩,
              Finset.pair_comm b a⟩
        · intro x hx
          have hpx : p x.1 x.2 := (Finset.mem_filter.mp (Finset.mem_sigma.mp hx).2).2
          have hne : x.1 ≠ x.2 := fun h => hirr x.1 (h ▸ hpx)
          have hex : ∃ a b, a ≠ b ∧ ({x.1, x.2} : Finset _) = {a, b} := ⟨x.1, x.2, hne, rfl⟩
          rw [dite_eq_left hex]
          have hpair_val : ∀ a b : Fin (n + m), a ≠ b → ({x.1, x.2} : Finset _) = {a, b} →
              f x.1 x.2 = f a b := by
            intro a b hab heq
            have ha : a ∈ ({x.1, x.2} : Finset _) := by rw [heq]; exact Finset.mem_insert_self _ _
            have hb : b ∈ ({x.1, x.2} : Finset _) := by
              rw [heq]; exact Finset.mem_insert_of_mem (Finset.mem_singleton_self _)
            simp only [Finset.mem_insert, Finset.mem_singleton] at ha hb
            rcases ha with rfl | rfl <;> rcases hb with rfl | rfl
            · exact absurd rfl hab
            · rfl
            · exact hsym _ _
            · exact absurd rfl hab
          exact hpair_val hex.choose hex.choose_spec.choose
            hex.choose_spec.choose_spec.1 hex.choose_spec.choose_spec.2
      rw [hcanon (fun a b => a < b)
            (fun a b h => ⟨fun h1 => not_lt.mpr (le_of_lt h1),
              fun h1 => lt_of_le_of_ne (not_lt.mp h1) h⟩)
            lt_irrefl,
        hcanon (fun a b => π a < π b)
          (fun a b h => ⟨fun h1 => not_lt.mpr (le_of_lt h1),
            fun h1 => lt_of_le_of_ne (not_lt.mp h1) (fun heq => h (π.injective heq))⟩)
          (fun a => lt_irrefl _)]
    let f : Fin (n + m) → Fin (n + m) → ZMod 4 := fun a b =>
      twoMul (if π a < π b then g.quad (π a) (π b) else g.quad (π b) (π a)) *
        bit4 (joinBits v h a) * bit4 (joinBits v h b)
    have hsym : ∀ a b, f a b = f b a := by
      intro a b
      dsimp [f]
      rcases lt_trichotomy (π a) (π b) with hlt | heq | hgt
      · simp [hlt, not_lt.mpr (le_of_lt hlt)]; ring
      · rw [heq]; simp; ring
      · simp [hgt, not_lt.mpr (le_of_lt hgt)]; ring
    change (∑ a : Fin (n + m), ∑ b : Fin (n + m) with a < b, f a b) = _
    rw [hpair f hsym]
    refine Fintype.sum_equiv π _ _ fun a => ?_
    refine Finset.sum_bij (fun b _ => π b) ?_ ?_ ?_ ?_
    · intro b hb
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hb ⊢
      exact hb
    · intro b₁ _ b₂ _ h; exact π.injective h
    · intro y hy
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hy
      exact ⟨π.symm y, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by simpa using hy⟩, by simp⟩
    · intro b hb
      have hlt : π a < π b := (Finset.mem_filter.mp hb).2
      dsimp [f]
      rw [ite_eq_left hlt, hjoin a, hjoin b]

/-- Single-step hidden-variable elimination for `BinaryGaussSum` (Lu--Gao--Duan
Appendix C): eliminating one hidden bit produces either the zero function or a
`BinaryGaussSum` with strictly fewer hidden bits (`m' ≤ m`). -/
theorem BinaryGaussSum.elim_one {n m : ℕ} (g : BinaryGaussSum n (m + 1)) :
    (∀ v : Fin n → Fin 2, g.eval v = 0) ∨
    ∃ (m' : ℕ) (g' : BinaryGaussSum n m'),
      m' ≤ m ∧ ∀ v : Fin n → Fin 2, g'.eval v = g.eval v := by
  classical
  -- Split `∑ h : Fin (m + 1) → Fin 2` into `h' : Fin m → Fin 2` and last bit `t : Fin 2`.
  have hsplit_sum : ∀ v : Fin n → Fin 2,
      (∑ h : Fin (m + 1) → Fin 2, powI (g.exponent (joinBits v h))) =
      ∑ h' : Fin m → Fin 2,
        powI ((∑ a : Fin (n + m), g.lin a.castSucc * bit4 (joinBits v h' a)) +
          (∑ a : Fin (n + m), ∑ b : Fin (n + m) with a < b,
            twoMul (g.quad a.castSucc b.castSucc) *
              bit4 (joinBits v h' a) * bit4 (joinBits v h' b))) *
        ∑ t : Fin 2,
          powI (bit4 t * (g.lin (Fin.last (n + m)) +
            twoMul (∑ a : Fin (n + m),
              g.quad a.castSucc (Fin.last (n + m)) * bit2 (joinBits v h' a)))) := by
    intro v
    let e : (Fin m → Fin 2) × Fin 2 ≃ (Fin (m + 1) → Fin 2) :=
      { toFun := fun p => Fin.snoc p.1 p.2
        invFun := fun h => (Fin.init h, h (Fin.last m))
        left_inv := fun ⟨h', t⟩ => Prod.ext (funext fun i => by simp [Fin.init]) (by simp)
        right_inv := fun h => Fin.snoc_init_self h }
    rw [← Fintype.sum_equiv e (fun p => powI (g.exponent (joinBits v (e p))))
      (fun h => powI (g.exponent (joinBits v h))) (fun _ => rfl), Fintype.sum_prod_type]
    congr 1; ext h'
    rw [Finset.mul_sum]
    congr 1; ext t
    have hjoin_snoc : joinBits v (Fin.snoc h' t) = Fin.snoc (joinBits v h') t := by
      funext a
      refine Fin.lastCases (n := n + m) ?_ (fun a' => ?_) a
      · have h1 : Fin.last (n + m) = Fin.natAdd n (Fin.last m) := by ext; simp
        rw [snoc_last_add, h1]
        simp only [joinBits, Fin.append_right, Fin.snoc_last]
      · refine Fin.addCases (fun i => ?_) (fun j => ?_) a'
        · have h1 : (Fin.castAdd m i).castSucc = Fin.castAdd (m + 1) i := by ext; simp
          rw [Fin.snoc_castSucc, h1]
          simp only [joinBits, Fin.append_left]
        · have h1 : (Fin.natAdd n j).castSucc = Fin.natAdd n j.castSucc := by ext; simp
          rw [Fin.snoc_castSucc, h1]
          simp only [joinBits, Fin.append_right, Fin.snoc_castSucc]
    dsimp [e]
    rw [hjoin_snoc, exponent_snoc, powI_add]
  let Llast : ZMod 4 := g.lin (Fin.last (n + m))
  let α : Fin (n + m) → ZMod 2 := fun a => g.quad a.castSucc (Fin.last (n + m))
  -- Unified even branch (`Llast = twoMul c` for `c : ZMod 2`, covering `0` and `2`).
  have elim_even : ∀ c : ZMod 2, Llast = twoMul c →
      ∃ (m' : ℕ) (g' : BinaryGaussSum n m'),
        m' ≤ m ∧ ∀ v : Fin n → Fin 2, g'.eval v = g.eval v := by
    intro c hL
    by_cases hhid : ∃ j : Fin m, α (Fin.natAdd n j) ≠ 0
    · rcases hhid with ⟨j₀, hj₀⟩
      obtain ⟨m₂, rfl⟩ : ∃ m₂, m = m₂ + 1 := Nat.exists_eq_succ_of_ne_zero (by
        intro h0; subst h0; exact Fin.elim0 j₀)
      have hα_j0 : α (Fin.natAdd n j₀) = 1 := by
        rcases zmod2_cases (α (Fin.natAdd n j₀)) with h | h
        · exact absurd h hj₀
        · exact h
      let ι : Fin (n + m₂) → Fin (n + (m₂ + 1)) := fun a =>
        Fin.addCases (fun i => Fin.castAdd (m₂ + 1) i)
          (fun j => Fin.natAdd n (j₀.succAbove j)) a
      have hι_lt : StrictMono ι := by
        intro a b
        refine Fin.addCases (fun i₁ => ?_) (fun j₁ => ?_) a <;>
        refine Fin.addCases (fun i₂ => ?_) (fun j₂ => ?_) b <;>
        intro hab
        · simp only [ι, Fin.addCases_left, Fin.lt_def, Fin.val_castAdd] at hab ⊢
          exact hab
        · simp only [ι, Fin.addCases_left, Fin.addCases_right, Fin.lt_def,
            Fin.val_castAdd, Fin.val_natAdd]
          have := i₁.isLt; omega
        · exfalso
          simp only [Fin.lt_def, Fin.val_natAdd, Fin.val_castAdd] at hab
          have := i₂.isLt; omega
        · simp only [ι, Fin.addCases_right, Fin.lt_def, Fin.val_natAdd] at hab ⊢
          have hlt : j₁ < j₂ := Fin.lt_def.mpr (by omega)
          exact Nat.add_lt_add_left (j₀.strictMono_succAbove hlt) n
      let α' : Fin (n + m₂) → ZMod 2 := fun a => α (ι a)
      let pos₀ : Fin (n + (m₂ + 1)) := Fin.natAdd n j₀
      let β' : Fin (n + m₂) → ZMod 2 := fun a =>
        if ι a < pos₀ then g.quad (ι a).castSucc pos₀.castSucc
        else g.quad pos₀.castSucc (ι a).castSucc
      let L₀ : ZMod 4 := g.lin pos₀.castSucc
      have hpow_ne : powI (L₀ * lift4 c) ≠ 0 := pow_ne_zero _ Complex.I_ne_zero
      let g' : BinaryGaussSum n m₂ :=
        { scale := 2 * g.scale * powI (L₀ * lift4 c)
          scale_ne_zero := mul_ne_zero (mul_ne_zero (by norm_num) g.scale_ne_zero) hpow_ne
          lin := fun a =>
            g.lin (ι a).castSucc +
            L₀ * (lift4 (α' a) + twoMul (c * α' a)) +
            twoMul (c * β' a + α' a * β' a)
          quad := fun a b =>
            g.quad (ι a).castSucc (ι b).castSucc +
            mod2 L₀ * α' a * α' b +
            (α' a * β' b + α' b * β' a)
          constraints := g.constraints }
      refine ⟨m₂, g', Nat.le_succ m₂, fun v => ?_⟩
      unfold BinaryGaussSum.eval
      rw [hsplit_sum v]
      simp_rw [show g.lin (Fin.last (n + (m₂ + 1))) = twoMul c from hL, gauss_sum_bit_even]
      let eIns : (Fin m₂ → Fin 2) × Fin 2 ≃ (Fin (m₂ + 1) → Fin 2) :=
        { toFun := fun p => j₀.insertNth p.2 p.1
          invFun := fun h' => (fun j => h' (j₀.succAbove j), h' j₀)
          left_inv := fun ⟨h'', s⟩ =>
            Prod.ext (funext fun j => by simp [Fin.insertNth_apply_succAbove])
              (by simp [Fin.insertNth_apply_same])
          right_inv := fun h' => by
            ext j; refine Fin.succAboveCases j₀ (by simp) (fun k => by simp) j }
      rw [← Fintype.sum_equiv eIns _ _ (fun _ => rfl), Fintype.sum_prod_type]
      have hconst_mul :
          (2 * g.scale * powI (L₀ * lift4 c)) * (g.constraints.map fun pc => pc.indicator v).prod *
            (∑ h'' : Fin m₂ → Fin 2, powI (g'.exponent (joinBits v h''))) =
          g.scale * (g.constraints.map fun pc => pc.indicator v).prod *
            (∑ h'' : Fin m₂ → Fin 2,
              2 * (powI (L₀ * lift4 c) * powI (g'.exponent (joinBits v h'')))) := by
        simp_rw [← mul_assoc]; rw [← Finset.mul_sum]; ring
      rw [hconst_mul]
      congr 1; congr 1; ext h''
      let y := joinBits v h''
      let B : ZMod 2 := c + ∑ a : Fin (n + m₂), α' a * bit2 (y a)
      let s₀ : Fin 2 := ⟨B.val, ZMod.val_lt B⟩
      have hs₀_bit2 : bit2 s₀ = B := by simp [bit2, s₀]
      have hjoin_ins : ∀ s : Fin 2, ∀ a : Fin (n + m₂),
          joinBits v (j₀.insertNth s h'') (ι a) = y a := by
        intro s a; refine Fin.addCases (fun i => ?_) (fun j => ?_) a
        · simp [ι, joinBits, y]
        · simp [ι, joinBits, y, Fin.insertNth_apply_succAbove]
      have hjoin_pos0 : ∀ s : Fin 2, joinBits v (j₀.insertNth s h'') pos₀ = s := fun s => by
        simp [pos₀, joinBits, Fin.insertNth_apply_same]
      have hpart : (Finset.univ : Finset (Fin (n + (m₂ + 1)))) =
          insert pos₀ (Finset.univ.image ι) := by
        ext a
        simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_image, true_and, true_iff]
        refine Fin.addCases (fun i => ?_) (fun j => ?_) a
        · exact Or.inr ⟨Fin.castAdd m₂ i, by simp [ι]⟩
        · refine Fin.succAboveCases j₀ (Or.inl rfl)
            (fun k => Or.inr ⟨Fin.natAdd n k, by simp [ι]⟩) j
      have hnot : pos₀ ∉ (Finset.univ.image ι) := by
        intro hm
        rcases Finset.mem_image.mp hm with ⟨a, _, ha⟩
        refine Fin.addCases (fun i => ?_) (fun j => ?_) a ha
        · intro h; have := congrArg Fin.val h; simp [ι, pos₀] at this; omega
        · intro h; have := congrArg Fin.val h
          simp only [ι, Fin.addCases_right, pos₀, Fin.val_natAdd, Nat.add_left_cancel_iff] at this
          exact Fin.succAbove_ne j₀ j (Fin.ext this)
      have hsum_A : ∀ s : Fin 2,
          c + (∑ a : Fin (n + (m₂ + 1)), g.quad a.castSucc (Fin.last (n + (m₂ + 1))) *
            bit2 (joinBits v (j₀.insertNth s h'') a)) =
          B + bit2 s := by
        intro s
        conv_lhs => rw [hpart]
        rw [Finset.sum_insert hnot, Finset.sum_image (fun a _ b _ h => hι_lt.injective h),
          hjoin_pos0, show g.quad pos₀.castSucc (Fin.last (n + (m₂ + 1))) = 1 from hα_j0, one_mul]
        have heq : (∑ x : Fin (n + m₂), g.quad (ι x).castSucc (Fin.last (n + (m₂ + 1))) *
            bit2 (joinBits v (j₀.insertNth s h'') (ι x))) =
            ∑ a : Fin (n + m₂), α' a * bit2 (y a) :=
          Finset.sum_congr rfl fun a _ => by rw [hjoin_ins s a]
        rw [heq]; dsimp [B]; ring
      have hcollapse : ∀ s : Fin 2,
          (if B + bit2 s = 0 then (2 : ℂ) else 0) = if s = s₀ then 2 else 0 := by
        intro s
        have hiff : B + bit2 s = 0 ↔ s = s₀ := by
          have hb2 : ∀ u w : Fin 2, bit2 u = bit2 w ↔ u = w := by decide
          have hch : ∀ x y : ZMod 2, x + y = 0 ↔ y = x := by decide
          rw [hch, ← hs₀_bit2, hb2]
        by_cases h : s = s₀
        · rw [ite_eq_left (hiff.mpr h), ite_eq_left h]
        · rw [ite_eq_right (fun h' => h (hiff.mp h')), ite_eq_right h]
      dsimp [eIns]
      simp_rw [hsum_A, hcollapse]
      rw [Finset.sum_eq_single s₀]
      · simp only [↓reduceIte]
        rw [mul_comm _ (2 : ℂ), ← powI_add]
        congr 1; congr 1
        let x := joinBits v (j₀.insertNth s₀ h'')
        have hx_ins : ∀ a : Fin (n + m₂), x (ι a) = y a := hjoin_ins s₀
        have hx_pos0 : x pos₀ = s₀ := hjoin_pos0 s₀
        have houter : ∀ f : Fin (n + (m₂ + 1)) → ZMod 4,
            (∑ a : Fin (n + (m₂ + 1)), f a) = f pos₀ + ∑ a : Fin (n + m₂), f (ι a) := by
          intro f
          conv_lhs => rw [hpart]
          rw [Finset.sum_insert hnot, Finset.sum_image (fun u _ w _ h => hι_lt.injective h)]
        have hlin_split :
            (∑ a : Fin (n + (m₂ + 1)), g.lin a.castSucc * bit4 (x a)) =
            (∑ a : Fin (n + m₂), g.lin (ι a).castSucc * bit4 (y a)) + L₀ * lift4 B := by
          rw [houter, hx_pos0, ← hs₀_bit2, lift4_bit2, add_comm]
          congr 1; refine Finset.sum_congr rfl fun a _ => by rw [hx_ins a]
        have hquad_split :
            (∑ a : Fin (n + (m₂ + 1)), ∑ b : Fin (n + (m₂ + 1)) with a < b,
              twoMul (g.quad a.castSucc b.castSucc) * bit4 (x a) * bit4 (x b)) =
            (∑ a : Fin (n + m₂), ∑ b : Fin (n + m₂) with a < b,
              twoMul (g.quad (ι a).castSucc (ι b).castSucc) * bit4 (y a) * bit4 (y b)) +
            twoMul (B * ∑ a : Fin (n + m₂), β' a * bit2 (y a)) := by
          have h1 : ∀ a : Fin (n + m₂),
              (∑ b : Fin (n + (m₂ + 1)) with ι a < b,
                twoMul (g.quad (ι a).castSucc b.castSucc) * bit4 (x (ι a)) * bit4 (x b)) =
              (∑ b : Fin (n + m₂) with a < b,
                twoMul (g.quad (ι a).castSucc (ι b).castSucc) * bit4 (y a) * bit4 (y b)) +
              (if ι a < pos₀ then
                twoMul (g.quad (ι a).castSucc pos₀.castSucc) * bit4 (y a) * bit4 s₀ else 0) := by
            intro a; rw [Finset.sum_filter, houter, hx_ins a, hx_pos0, add_comm]
            congr 1; rw [Finset.sum_filter]
            refine Finset.sum_congr rfl fun b _ => ?_
            rw [hx_ins b]
            by_cases hlt : a < b
            · rw [ite_eq_left (hι_lt hlt), ite_eq_left hlt]
            · rw [ite_eq_right (fun h' => hlt (hι_lt.lt_iff_lt.mp h')), ite_eq_right hlt]
          have hpos0_sum :
              (∑ b : Fin (n + (m₂ + 1)) with pos₀ < b,
                twoMul (g.quad pos₀.castSucc b.castSucc) * bit4 (x pos₀) * bit4 (x b)) =
              ∑ a : Fin (n + m₂),
                if pos₀ < ι a then
                  twoMul (g.quad pos₀.castSucc (ι a).castSucc) * bit4 (y a) * bit4 s₀ else 0 := by
            rw [Finset.sum_filter, houter, ite_eq_right (lt_irrefl pos₀), zero_add]
            refine Finset.sum_congr rfl fun a _ => by rw [hx_pos0, hx_ins a]; split_ifs <;> ring
          rw [houter, hpos0_sum]
          simp_rw [h1, Finset.sum_add_distrib]
          have hcombine :
              (∑ a : Fin (n + m₂), if pos₀ < ι a then
                twoMul (g.quad pos₀.castSucc (ι a).castSucc) * bit4 (y a) * bit4 s₀ else 0) +
              (∑ a : Fin (n + m₂), if ι a < pos₀ then
                twoMul (g.quad (ι a).castSucc pos₀.castSucc) * bit4 (y a) * bit4 s₀ else 0) =
              twoMul (B * ∑ a : Fin (n + m₂), β' a * bit2 (y a)) := by
            rw [← Finset.sum_add_distrib, Finset.mul_sum, twoMul_sum]
            refine Finset.sum_congr rfl fun a _ => ?_
            have hne : ι a ≠ pos₀ := fun heq =>
              hnot (Finset.mem_image.mpr ⟨a, Finset.mem_univ a, heq⟩)
            have hterm : twoMul (B * (β' a * bit2 (y a))) =
                twoMul (β' a) * bit4 (y a) * bit4 s₀ := by
              rw [← hs₀_bit2,
                show bit2 s₀ * (β' a * bit2 (y a)) = (β' a * bit2 (y a)) * bit2 s₀ by ring,
                twoMul_mul_bit4, twoMul_mul_bit4]
            rw [hterm]
            rcases lt_or_gt_of_ne hne with hlt | hgt
            · simp [β', hlt, not_lt.mpr (le_of_lt hlt)]
            · simp [β', hgt, not_lt.mpr (le_of_lt hgt)]
          rw [add_comm (∑ a : Fin (n + m₂), if pos₀ < ι a then _ else 0), add_assoc,
            add_comm _ (∑ a : Fin (n + m₂), if pos₀ < ι a then _ else 0), hcombine]
        rw [hlin_split, hquad_split]
        have hB1 := mul_lift4_affine L₀ c α' y
        have hB2 := twoMul_affine_mul_linear c α' β' y
        rw [show B = c + ∑ r : Fin (n + m₂), α' r * bit2 (y r) from rfl, hB1, hB2]
        unfold BinaryGaussSum.exponent
        dsimp [g']
        simp only [add_mul, twoMul_add, Finset.sum_add_distrib]
        ring
      · intro s _ hs; simp [hs]
      · intro h; exact absurd (Finset.mem_univ s₀) h
    · push Not at hhid
      let pc : ParityConstraint n :=
        { const := c
          coeff := fun i => α (Fin.castAdd m i) }
      let g' : BinaryGaussSum n m :=
        { scale := 2 * g.scale
          scale_ne_zero := mul_ne_zero (by norm_num) g.scale_ne_zero
          lin := fun a => g.lin a.castSucc
          quad := fun a b => g.quad a.castSucc b.castSucc
          constraints := pc :: g.constraints }
      refine ⟨m, g', le_rfl, fun v => ?_⟩
      unfold BinaryGaussSum.eval
      rw [hsplit_sum v]
      simp_rw [show g.lin (Fin.last (n + m)) = twoMul c from hL, gauss_sum_bit_even]
      have hA_vis : ∀ h' : Fin m → Fin 2,
          c + (∑ a : Fin (n + m), g.quad a.castSucc (Fin.last (n + m)) *
            bit2 (joinBits v h' a)) = pc.evalMod2 v := by
        intro h'
        rw [Fin.sum_univ_add]
        have hzero : (∑ j : Fin m, g.quad (Fin.natAdd n j).castSucc (Fin.last (n + m)) *
            bit2 (joinBits v h' (Fin.natAdd n j))) = 0 := by
          apply Finset.sum_eq_zero; intro j _
          rw [show g.quad (Fin.natAdd n j).castSucc (Fin.last (n + m)) = 0 from hhid j, zero_mul]
        rw [hzero, add_zero]
        simp only [ParityConstraint.evalMod2, pc, α]
        congr 1; refine Finset.sum_congr rfl fun i _ => by simp [joinBits]
      simp_rw [hA_vis]
      simp only [g', List.map_cons, List.prod_cons, ParityConstraint.indicator]
      by_cases hp : pc.evalMod2 v = 0
      · simp only [ite_eq_left hp]
        rw [← Finset.sum_mul]
        unfold BinaryGaussSum.exponent
        dsimp [g']
        ring
      · simp [hp]
  -- Unified odd branch (`Llast = 1` or `Llast = 3`).
  have elim_odd : ∀ (ω : ℂ) (_ : ω ≠ 0) (k : ZMod 4),
      (∀ A : ZMod 2, (∑ t : Fin 2, powI (bit4 t * (Llast + twoMul A))) =
        ω * powI (k * lift4 A)) →
      ∃ (m' : ℕ) (g' : BinaryGaussSum n m'),
        m' ≤ m ∧ ∀ v : Fin n → Fin 2, g'.eval v = g.eval v := by
    intro ω hω k hgauss
    let g' : BinaryGaussSum n m :=
      { scale := ω * g.scale
        scale_ne_zero := mul_ne_zero hω g.scale_ne_zero
        lin := fun a => g.lin a.castSucc + k * lift4 (α a)
        quad := fun a b => g.quad a.castSucc b.castSucc + mod2 k * α a * α b
        constraints := g.constraints }
    refine ⟨m, g', le_rfl, fun v => ?_⟩
    unfold BinaryGaussSum.eval
    rw [hsplit_sum v]
    simp_rw [show g.lin (Fin.last (n + m)) = Llast from rfl, hgauss]
    have hpull :
        (ω * g.scale) * (g.constraints.map fun pc => pc.indicator v).prod *
          (∑ h' : Fin m → Fin 2, powI (g'.exponent (joinBits v h'))) =
        g.scale * (g.constraints.map fun pc => pc.indicator v).prod *
          (∑ h' : Fin m → Fin 2, ω * powI (g'.exponent (joinBits v h'))) := by
      rw [← Finset.mul_sum]; ring
    rw [hpull]
    congr 1; congr 1; ext h'
    rw [mul_left_comm, ← powI_add]
    congr 1; congr 1
    have hk := mul_lift4_affine k 0 α (joinBits v h')
    have hlift0 : lift4 0 = 0 := rfl
    simp only [zero_add, hlift0, mul_zero, zero_mul, twoMul_zero, add_zero] at hk
    change g'.exponent (joinBits v h') =
      _ + _ + k * lift4 (∑ r : Fin (n + m), α r * bit2 (joinBits v h' r))
    rw [hk]
    unfold BinaryGaussSum.exponent
    dsimp [g']
    simp only [add_mul, twoMul_add, Finset.sum_add_distrib]
    ring
  -- Dispatch on the 4 values of `Llast : ZMod 4`.
  rcases zmod4_cases Llast with hL0 | hL1 | hL2 | hL3
  · exact Or.inr (elim_even 0 (by simpa [twoMul_zero] using hL0))
  · exact Or.inr (elim_odd (1 + Complex.I)
      (fun h => by have := congrArg Complex.re h; simp at this) 3
      (fun A => by rw [hL1]; exact gauss_sum_bit_one A))
  · exact Or.inr (elim_even 1 (by simpa [show twoMul 1 = 2 by decide] using hL2))
  · exact Or.inr (elim_odd (1 - Complex.I)
      (fun h => by have := congrArg Complex.re h; simp at this) 1
      (fun A => by rw [hL3]; exact gauss_sum_bit_three A))

/-- Complete elimination of all hidden variables in any `BinaryGaussSum`:
produces either the zero function or an exact `QuadraticNormalForm n`. -/
theorem BinaryGaussSum.elim_all {n : ℕ} :
    ∀ (m : ℕ) (g : BinaryGaussSum n m),
      (∀ v : Fin n → Fin 2, g.eval v = 0) ∨
      ∃ qnf : QuadraticNormalForm n, ∀ v : Fin n → Fin 2, qnf.eval v = g.eval v := by
  intro m
  induction m using Nat.strong_induction_on with
  | h m ih =>
    intro g
    cases m with
    | zero =>
      exact Or.inr ⟨g.toNormalForm, g.toNormalForm_eval⟩
    | succ k =>
      rcases g.elim_one with hzero | ⟨m', g', hm', heq⟩
      · exact Or.inl hzero
      · rcases ih m' (Nat.lt_succ_of_le hm') g' with hzero' | ⟨qnf, hqnf⟩
        · exact Or.inl fun v => by rw [← heq v, hzero' v]
        · exact Or.inr ⟨qnf, fun v => by rw [hqnf v, heq v]⟩


end Stabilizer
end RigorousNN
