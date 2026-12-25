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

/-! ### Quadratic phases

The exponents of Gauss sums are the sums of functions `k * lift4 ℓ`, where `ℓ` is an affine form
over `ZMod 2`. This description does not use coordinates, and an affine
substitution preserves it. -/

/-- Affine functions of `N` bits with values in `ZMod 2`. -/
def IsAffineForm {N : ℕ} (ℓ : (Fin N → Fin 2) → ZMod 2) : Prop :=
  ∃ (c : ZMod 2) (α : Fin N → ZMod 2), ∀ x, ℓ x = c + ∑ r, α r * bit2 (x r)

namespace IsAffineForm

variable {N M : ℕ}

lemma const (c : ZMod 2) : IsAffineForm fun _ : Fin N → Fin 2 => c := ⟨c, 0, by simp⟩

lemma coord (r : Fin N) : IsAffineForm fun x : Fin N → Fin 2 => bit2 (x r) :=
  ⟨0, Pi.single r 1, by simp [Pi.single_apply]⟩

lemma add {ℓ ℓ' : (Fin N → Fin 2) → ZMod 2} (h : IsAffineForm ℓ) (h' : IsAffineForm ℓ') :
    IsAffineForm fun x => ℓ x + ℓ' x := by
  obtain ⟨c, α, h⟩ := h
  obtain ⟨c', α', h'⟩ := h'
  refine ⟨c + c', α + α', fun x => ?_⟩
  simp only [h, h', Pi.add_apply, add_mul, Finset.sum_add_distrib]
  ring

lemma const_mul {ℓ : (Fin N → Fin 2) → ZMod 2} (k : ZMod 2) (h : IsAffineForm ℓ) :
    IsAffineForm fun x => k * ℓ x := by
  obtain ⟨c, α, h⟩ := h
  refine ⟨k * c, fun r => k * α r, fun x => ?_⟩
  simp only [h, mul_add, Finset.mul_sum, mul_assoc]

lemma sum {ι : Type*} (s : Finset ι) {ℓ : ι → (Fin N → Fin 2) → ZMod 2}
    (h : ∀ i, IsAffineForm (ℓ i)) : IsAffineForm fun x => ∑ i ∈ s, ℓ i x := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using const 0
  | insert a s ha ih => simpa only [Finset.sum_insert ha] using (h a).add ih

/-- An affine substitution. -/
lemma comp {ℓ : (Fin N → Fin 2) → ZMod 2} (h : IsAffineForm ℓ)
    {σ : (Fin M → Fin 2) → Fin N → Fin 2} (hσ : ∀ r, IsAffineForm fun x => bit2 (σ x r)) :
    IsAffineForm fun x => ℓ (σ x) := by
  obtain ⟨c, α, h⟩ := h
  simp only [h]
  exact (const c).add (sum _ fun r => (hσ r).const_mul (α r))

end IsAffineForm

/-- The functions with values in `ZMod 4` generated by the lifts of affine forms. -/
inductive IsQuadraticPhase {N : ℕ} : ((Fin N → Fin 2) → ZMod 4) → Prop
  | lift (k : ZMod 4) {ℓ : (Fin N → Fin 2) → ZMod 2} (h : IsAffineForm ℓ) :
      IsQuadraticPhase fun x => k * lift4 (ℓ x)
  | add {f g : (Fin N → Fin 2) → ZMod 4} (hf : IsQuadraticPhase f) (hg : IsQuadraticPhase g) :
      IsQuadraticPhase fun x => f x + g x

namespace IsQuadraticPhase

variable {N M : ℕ}

lemma sum {ι : Type*} (s : Finset ι) {f : ι → (Fin N → Fin 2) → ZMod 4}
    (h : ∀ i, IsQuadraticPhase (f i)) : IsQuadraticPhase fun x => ∑ i ∈ s, f i x := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using lift (N := N) 0 (.const 0)
  | insert a s ha ih => simpa only [Finset.sum_insert ha] using (h a).add ih

/-- An affine substitution. -/
lemma comp {f : (Fin N → Fin 2) → ZMod 4} (h : IsQuadraticPhase f)
    {σ : (Fin M → Fin 2) → Fin N → Fin 2} (hσ : ∀ r, IsAffineForm fun x => bit2 (σ x r)) :
    IsQuadraticPhase fun x => f (σ x) := by
  induction h with
  | lift k h => exact lift k (h.comp hσ)
  | add _ _ hf hg => exact hf.add hg

lemma bit (k : ZMod 4) (a : Fin N) : IsQuadraticPhase fun x : Fin N → Fin 2 => k * bit4 (x a) := by
  simpa only [lift4_bit2] using lift k (.coord a)

/-- A product of two bits is `(a + b - (a xor b)) / 2`. -/
lemma mul_bit (k : ZMod 2) (a b : Fin N) :
    IsQuadraticPhase fun x : Fin N → Fin 2 => twoMul k * bit4 (x a) * bit4 (x b) := by
  have h : ∀ (k : ZMod 2) (a b : Fin 2), twoMul k * bit4 a * bit4 b =
      lift4 k * bit4 a + lift4 k * bit4 b + -lift4 k * lift4 (bit2 a + bit2 b) := by decide
  simp only [h]
  exact ((bit _ a).add (bit _ b)).add (lift _ ((IsAffineForm.coord a).add (.coord b)))

/-- The coordinates of a quadratic phase. -/
lemma exists_coeff {f : (Fin N → Fin 2) → ZMod 4} (h : IsQuadraticPhase f) :
    ∃ (c : ZMod 4) (lin : Fin N → ZMod 4) (quad : Fin N → Fin N → ZMod 2), ∀ x,
      f x = c + ((∑ a, lin a * bit4 (x a)) +
        ∑ a, ∑ b with a < b, twoMul (quad a b) * bit4 (x a) * bit4 (x b)) := by
  induction h with
  | lift k h =>
    obtain ⟨c, α, h⟩ := h
    exact ⟨_, _, _, fun x => by simp only [h]; rw [mul_lift4_affine, add_assoc]⟩
  | add _ _ hf hg =>
    obtain ⟨c, l, q, hf⟩ := hf
    obtain ⟨c', l', q', hg⟩ := hg
    refine ⟨c + c', l + l', q + q', fun x => ?_⟩
    simp only [hf, hg, Pi.add_apply, twoMul_add, add_mul, Finset.sum_add_distrib]
    ring

/-- A quadratic phase as a function of its last bit. -/
lemma exists_snoc {f : (Fin (N + 1) → Fin 2) → ZMod 4} (h : IsQuadraticPhase f) :
    ∃ (q : (Fin N → Fin 2) → ZMod 4) (L : ZMod 4) (ℓ : (Fin N → Fin 2) → ZMod 2),
      IsQuadraticPhase q ∧ IsAffineForm ℓ ∧
        ∀ y t, f (Fin.snoc y t) = q y + bit4 t * (L + twoMul (ℓ y)) := by
  induction h with
  | @lift k ℓ h =>
    obtain ⟨c, α, h⟩ := h
    have hA : IsAffineForm fun y : Fin N → Fin 2 => c + ∑ r, α r.castSucc * bit2 (y r) :=
      ⟨c, _, fun _ => rfl⟩
    refine ⟨_, k * lift4 (α (Fin.last N)), _, lift k hA,
      hA.const_mul (mod2 k * α (Fin.last N)), fun y t => ?_⟩
    have key : ∀ (k : ZMod 4) (A a : ZMod 2) (t : Fin 2), k * lift4 (A + a * bit2 t) =
        k * lift4 A + bit4 t * (k * lift4 a + twoMul (mod2 k * a * A)) := by decide
    simp only [h, Fin.sum_univ_castSucc, Fin.snoc_castSucc, Fin.snoc_last, ← add_assoc, key]
  | add _ _ hf hg =>
    obtain ⟨q, L, ℓ, hq, hℓ, h⟩ := hf
    obtain ⟨q', L', ℓ', hq', hℓ', h'⟩ := hg
    refine ⟨_, L + L', _, hq.add hq', hℓ.add hℓ', fun y t => ?_⟩
    simp only [h, h', twoMul_add]
    ring

end IsQuadraticPhase

lemma BinaryGaussSum.isQuadraticPhase {n m : ℕ} (g : BinaryGaussSum n m) :
    IsQuadraticPhase g.exponent := by
  unfold BinaryGaussSum.exponent
  exact (IsQuadraticPhase.sum _ fun a => .bit _ a).add
    (.sum _ fun a => .sum _ fun b => .mul_bit _ a b)

/-- Every quadratic phase is the exponent of a Gauss sum. -/
lemma IsQuadraticPhase.exists_gaussSum {n m : ℕ} {f : (Fin (n + m) → Fin 2) → ZMod 4}
    (hf : IsQuadraticPhase f) {c : ℂ} (hc : c ≠ 0) (cs : List (ParityConstraint n)) :
    ∃ g : BinaryGaussSum n m, g.constraints = cs ∧ ∀ v, g.eval v =
      c * (cs.map fun pc => pc.indicator v).prod * ∑ h, powI (f (joinBits v h)) := by
  obtain ⟨z, lin, quad, h⟩ := hf.exists_coeff
  refine ⟨⟨c * powI z, mul_ne_zero hc (pow_ne_zero _ Complex.I_ne_zero), lin, quad, cs⟩, rfl,
    fun v => ?_⟩
  simp only [BinaryGaussSum.eval, BinaryGaussSum.exponent, h, powI_add z, ← Finset.mul_sum]
  ring

lemma joinBits_snoc {n m : ℕ} (v : Fin n → Fin 2) (h : Fin m → Fin 2) (t : Fin 2) :
    joinBits v (Fin.snoc h t) = Fin.snoc (joinBits v h) t := (Fin.append_snoc v h t)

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

/-- Single-step hidden-variable elimination for `BinaryGaussSum` (Lu--Gao--Duan
Appendix C): eliminating one hidden bit produces either the zero function or a
`BinaryGaussSum` with strictly fewer hidden bits (`m' ≤ m`). -/
theorem BinaryGaussSum.elim_one {n m : ℕ} (g : BinaryGaussSum n (m + 1)) :
    (∀ v : Fin n → Fin 2, g.eval v = 0) ∨
    ∃ (m' : ℕ) (g' : BinaryGaussSum n m'),
      m' ≤ m ∧ ∀ v : Fin n → Fin 2, g'.eval v = g.eval v := by
  classical
  refine Or.inr ?_
  obtain ⟨q, L, ℓ, hq, hℓ, hsnoc⟩ := g.isQuadraticPhase.exists_snoc (N := n + m)
  have hsplit : ∀ v, g.eval v = g.scale * (g.constraints.map fun pc => pc.indicator v).prod *
      ∑ h : Fin m → Fin 2, powI (q (joinBits v h)) *
        ∑ t : Fin 2, powI (bit4 t * (L + twoMul (ℓ (joinBits v h)))) := fun v => by
    rw [BinaryGaussSum.eval, ← (Fin.snocEquiv fun _ : Fin (m + 1) => Fin 2).sum_comp,
      Fintype.sum_prod_type, Finset.sum_comm]
    congr 1
    refine Finset.sum_congr rfl fun h _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [Fin.snocEquiv_apply, joinBits_snoc, ← powI_add, ← hsnoc]
  -- If `L` is odd, the sum over `t` is a quadratic phase.
  have odd : ∀ (ω : ℂ) (k : ZMod 4), ω ≠ 0 → (∀ A : ZMod 2,
      (∑ t : Fin 2, powI (bit4 t * (L + twoMul A))) = ω * powI (k * lift4 A)) →
      ∃ (m' : ℕ) (g' : BinaryGaussSum n m'), m' ≤ m ∧ ∀ v, g'.eval v = g.eval v := by
    intro ω k hω hsum
    obtain ⟨g', -, hg'⟩ := (hq.add (.lift k hℓ)).exists_gaussSum (mul_ne_zero g.scale_ne_zero hω)
      g.constraints
    refine ⟨m, g', le_rfl, fun v => ?_⟩
    simp only [hg', hsplit, hsum, powI_add, mul_left_comm _ ω, ← Finset.mul_sum]
    ring
  -- If `L` is even, the sum over `t` is the indicator of an affine condition.
  have even : ∀ c : ZMod 2, L = twoMul c →
      ∃ (m' : ℕ) (g' : BinaryGaussSum n m'), m' ≤ m ∧ ∀ v, g'.eval v = g.eval v := by
    intro c hL
    obtain ⟨c₀, α, hα⟩ := (IsAffineForm.const c).add hℓ
    simp only [hL, gauss_sum_bit_even, hα] at hsplit
    by_cases hhid : ∀ j : Fin m, α (Fin.natAdd n j) = 0
    · -- The condition only involves visible bits.
      let pc : ParityConstraint n := ⟨c₀, fun i => α (Fin.castAdd m i)⟩
      obtain ⟨g', -, hg'⟩ := hq.exists_gaussSum (mul_ne_zero g.scale_ne_zero two_ne_zero)
        (pc :: g.constraints)
      refine ⟨m, g', le_rfl, fun v => ?_⟩
      have hpc : ∀ h : Fin m → Fin 2,
          c₀ + ∑ r, α r * bit2 (joinBits v h r) = pc.evalMod2 v := fun h => by
        simp [Fin.sum_univ_add, hhid, joinBits, ParityConstraint.evalMod2, pc]
      simp only [hg', hsplit, hpc, List.map_cons, List.prod_cons, ParityConstraint.indicator,
        ← Finset.sum_mul]
      split_ifs <;> ring
    · -- The condition determines the hidden bit `j₀`.
      push Not at hhid
      obtain ⟨j₀, hj₀⟩ := hhid
      obtain ⟨k, rfl⟩ : ∃ k, m = k + 1 := Nat.exists_eq_succ_of_ne_zero fun h0 => by
        subst h0; exact j₀.elim0
      have hα₀ : α (Fin.natAdd n j₀) = 1 := (zmod2_cases _).resolve_left hj₀
      let B : (Fin (n + k) → Fin 2) → ZMod 2 := fun y => c₀ +
        ((∑ i, α (Fin.castAdd (k + 1) i) * bit2 (y (Fin.castAdd k i))) +
          ∑ j, α (Fin.natAdd n (j₀.succAbove j)) * bit2 (y (Fin.natAdd n j)))
      let s : (Fin (n + k) → Fin 2) → Fin 2 := fun y => ⟨(B y).val, ZMod.val_lt _⟩
      have hs : ∀ y, bit2 (s y) = B y := fun y => by simp [bit2, s]
      let σ : (Fin (n + k) → Fin 2) → Fin (n + (k + 1)) → Fin 2 := fun y =>
        joinBits (fun i => y (Fin.castAdd k i))
          (j₀.insertNth (α := fun _ => Fin 2) (s y) fun j => y (Fin.natAdd n j))
      have hσ : ∀ r, IsAffineForm fun y => bit2 (σ y r) := by
        refine Fin.addCases (fun i => ?_) (Fin.succAboveCases j₀ ?_ fun j => ?_)
        · simpa [σ, joinBits] using IsAffineForm.coord (Fin.castAdd k i)
        · simp only [σ, joinBits, Fin.append_right, Fin.insertNth_apply_same, hs]
          exact .add (.const _) (.add (.sum _ fun i => .const_mul _ (.coord _))
            (.sum _ fun j => .const_mul _ (.coord _)))
        · simpa [σ, joinBits] using IsAffineForm.coord (Fin.natAdd n j)
      obtain ⟨g', -, hg'⟩ := (hq.comp hσ).exists_gaussSum
        (mul_ne_zero g.scale_ne_zero two_ne_zero) g.constraints
      refine ⟨k, g', Nat.le_succ k, fun v => ?_⟩
      rw [hg', hsplit, ← (Fin.insertNthEquiv (fun _ : Fin (k + 1) => Fin 2) j₀).sum_comp,
        Fintype.sum_prod_type, Finset.sum_comm, mul_right_comm g.scale 2, mul_assoc _ (2 : ℂ),
        Finset.mul_sum]
      congr 1
      refine Finset.sum_congr rfl fun h _ => ?_
      have hcond : ∀ t : Fin 2, c₀ + ∑ r, α r * bit2 (joinBits v
          (j₀.insertNth (α := fun _ => Fin 2) t h) r) = 0 ↔ t = s (joinBits v h) := fun t => by
        have e : c₀ + ∑ r, α r * bit2 (joinBits v (j₀.insertNth (α := fun _ => Fin 2) t h) r) =
            B (joinBits v h) + bit2 t := by
          simp only [Fin.sum_univ_add, Fin.sum_univ_succAbove _ j₀, joinBits, Fin.append_left,
            Fin.append_right, Fin.insertNth_apply_same, Fin.insertNth_apply_succAbove, hα₀, B]
          ring
        rw [e, ← hs]
        clear e
        generalize s (joinBits v h) = u
        revert t u; decide
      simp only [Fin.insertNthEquiv_apply, hcond, mul_ite, mul_zero, Finset.sum_ite_eq',
        Finset.mem_univ, ite_true]
      rw [mul_comm]
      congr 3
      simp [σ, joinBits]
  rcases zmod4_cases L with h | h | h | h
  · exact even 0 (by rw [h, twoMul_zero])
  · exact odd (1 + Complex.I) 3 (fun h => by simpa using congrArg Complex.re h) fun A => by
      rw [h, gauss_sum_bit_one]
  · exact even 1 (by rw [h]; decide)
  · exact odd (1 - Complex.I) 1 (fun h => by simpa using congrArg Complex.re h) fun A => by
      rw [h, gauss_sum_bit_three]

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
