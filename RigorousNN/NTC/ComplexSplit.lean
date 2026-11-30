/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.NTC.ArithmeticCircuit

/-!
# Four-Component Nonnegative Splitting and Sparse Positive Perturbation

This file formalizes the complex-to-nonnegative reduction of Sharir, Shashua & Carleo (2022)
(`arXiv:2103.10293`, Appendix D.3) and makes the paper's `log 0 = -∞` heuristic rigorous over
finite real `RigorousNN.NN.Layer` weights via sparse positive perturbation `perturbPos`:

* `quadIdx`, `quadEquiv`, `decodeQuad`, `decodeComplex`, `encodeComplex` — redundant 4-component
  nonnegative encoding `(Re_+, Re_-, Im_+, Im_-)` of complex vectors.
* `ArithCircuit.splitComplex` — exact 4-component nonnegative reduction preserving linear edge
  count and `O(depth · log maxFanIn)` depth.
* `ArithCircuit.perturbPos`, `ArithCircuit.eval_perturbPos_tendsto`,
  `ArithCircuit.exists_perturbPos_approx_finset` — sparse positive perturbation ensuring
  `IsPositive` with continuity as `η → 0⁺`.
* `complexAC_softplus_approx_finset` — end-to-end native `Layer.IsSoftplus` compilation of any
  complex arithmetic circuit on a finite domain.
-/

open scoped BigOperators

namespace RigorousNN
namespace NTC

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

/-! ### 4-Component Nonnegative Split of Complex Arithmetic Circuits -/

/-- Index of the `q`-th nonnegative component (`0: +Re`, `1: -Re`, `2: +Im`, `3: -Im`) of
complex coordinate `i` in `Fin (4 * a)`. -/
def quadIdx {a : ℕ} (i : Fin a) (q : Fin 4) : Fin (4 * a) :=
  ⟨4 * i.val + q.val, by omega⟩

/-- Equivalence `Fin a × Fin 4 ≃ Fin (4 * a)` placing the 4 nonnegative components of each
complex entry contiguously at `4 * i + q`. -/
def quadEquiv (a : ℕ) : Fin a × Fin 4 ≃ Fin (4 * a) where
  toFun p := quadIdx p.1 p.2
  invFun p := (⟨p.val / 4, by omega⟩, ⟨p.val % 4, by omega⟩)
  left_inv := by
    rintro ⟨⟨i, hi⟩, ⟨q, hq⟩⟩
    ext <;> dsimp [quadIdx] <;> omega
  right_inv := by
    rintro ⟨p, hp⟩
    ext
    dsimp [quadIdx]
    omega

/-- Decode a 4-component real vector `u : Fin 4 → ℝ` to a single complex number
`(u 0 - u 1) + I * (u 2 - u 3)`. -/
def decodeQuad (u : Fin 4 → ℝ) : ℂ :=
  ⟨u 0 - u 1, u 2 - u 3⟩

/-- Decode a 4-component real vector `x : Fin (4 * a) → ℝ` into `Fin a → ℂ`. -/
def decodeComplex {a : ℕ} (x : Fin (4 * a) → ℝ) : Fin a → ℂ :=
  fun i => decodeQuad fun q => x (quadIdx i q)

/-- Nonnegative 4-component decomposition of a single complex scalar `z` via ReLU. -/
def complexQuad (z : ℂ) (r : Fin 4) : ℝ :=
  match r.val with
  | 0 => NN.relu z.re
  | 1 => NN.relu (-z.re)
  | 2 => NN.relu z.im
  | _ => NN.relu (-z.im)

lemma complexQuad_nonneg (z : ℂ) (r : Fin 4) : 0 ≤ complexQuad z r := by
  fin_cases r <;> exact le_max_right _ 0

lemma complexQuad_zero (r : Fin 4) : complexQuad 0 r = 0 := by
  fin_cases r <;> simp [complexQuad, NN.relu]

lemma decodeQuad_complexQuad (z : ℂ) : decodeQuad (complexQuad z) = z := by
  have hrelu : ∀ t : ℝ, NN.relu t - NN.relu (-t) = t := fun t => by
    unfold NN.relu
    rcases le_total 0 t with ht | ht
    · rw [max_eq_left ht, max_eq_right (neg_nonpos.mpr ht), sub_zero]
    · rw [max_eq_right ht, max_eq_left (neg_nonneg.mpr ht), zero_sub, neg_neg]
  apply Complex.ext
  · exact hrelu z.re
  · exact hrelu z.im

/-- Canonical nonnegative 4-component encoding of `z : Fin a → ℂ` into `Fin (4 * a) → ℝ`. -/
def encodeComplex {a : ℕ} (z : Fin a → ℂ) : Fin (4 * a) → ℝ :=
  fun p => complexQuad (z ((quadEquiv a).symm p).1) ((quadEquiv a).symm p).2

lemma encodeComplex_nonneg {a : ℕ} (z : Fin a → ℂ) (p : Fin (4 * a)) :
    0 ≤ encodeComplex z p :=
  complexQuad_nonneg _ _

lemma decodeComplex_encodeComplex {a : ℕ} (z : Fin a → ℂ) :
    decodeComplex (encodeComplex z) = z := by
  funext i
  change decodeQuad (fun q => encodeComplex z (quadEquiv a (i, q))) = z i
  simp only [encodeComplex, Equiv.symm_apply_apply]
  exact decodeQuad_complexQuad (z i)

/-- Division table in the sign group `{+1, -1, +i, -i}` indexed by `Fin 4`: `quadDiv q s` is
the unique `r : Fin 4` such that `unit(r) * unit(s) = unit(q)`. -/
def quadDiv (q s : Fin 4) : Fin 4 :=
  match q.val, s.val with
  | 0, 0 => 0 | 0, 1 => 1 | 0, 2 => 3 | 0, 3 => 2
  | 1, 0 => 1 | 1, 1 => 0 | 1, 2 => 2 | 1, 3 => 3
  | 2, 0 => 2 | 2, 1 => 3 | 2, 2 => 0 | 2, 3 => 1
  | 3, 0 => 3 | 3, 1 => 2 | 3, 2 => 1 | 3, 3 => 0
  | _, _ => 0

/-- Bilinear 4-component complex multiplication identity. -/
lemma decodeQuad_mul_bilinear (w u : Fin 4 → ℝ) :
    decodeQuad (fun q => ∑ s : Fin 4, w (quadDiv q s) * u s) =
      decodeQuad w * decodeQuad u := by
  have h3 : ((3 : Fin 4) : ℕ) = 3 := rfl
  apply Complex.ext <;>
    simp only [decodeQuad, Complex.mul_re, Complex.mul_im, Fin.sum_univ_four, quadDiv,
      Fin.val_zero, Fin.val_one, Fin.val_two, h3] <;>
    ring

lemma decodeQuad_sum {ι : Type*} (s : Finset ι) (f : ι → Fin 4 → ℝ) :
    decodeQuad (fun q => ∑ i ∈ s, f i q) = ∑ i ∈ s, decodeQuad (f i) := by
  apply Complex.ext <;>
    simp [decodeQuad, Finset.sum_sub_distrib]

namespace ArithCircuit

/-- Transport the input and output Nat indices of an `ArithCircuit` along equalities. -/
def castCircuit {K : Type} {a a' b b' : ℕ} (ha : a = a') (hb : b = b')
    (c : ArithCircuit K a b) : ArithCircuit K a' b' :=
  ha ▸ hb ▸ c

@[simp] lemma castCircuit_eval {K : Type} [CommSemiring K] {a a' b b' : ℕ}
    (ha : a = a') (hb : b = b') (c : ArithCircuit K a b) (x : Fin a' → K) (j : Fin b') :
    (castCircuit ha hb c).eval x j =
      c.eval (fun i => x (Fin.cast ha i)) (Fin.cast hb.symm j) := by
  subst ha; subst hb; rfl

@[simp] lemma castCircuit_depth {K : Type} {a a' b b' : ℕ}
    (ha : a = a') (hb : b = b') (c : ArithCircuit K a b) :
    (castCircuit ha hb c).depth = c.depth := by
  subst ha; subst hb; rfl

@[simp] lemma castCircuit_numEdges {K : Type} [Zero K] {a a' b b' : ℕ}
    (ha : a = a') (hb : b = b') (c : ArithCircuit K a b) :
    (castCircuit ha hb c).numEdges = c.numEdges := by
  subst ha; subst hb; rfl

@[simp] lemma castCircuit_maxFanIn {K : Type} [Zero K] {a a' b b' : ℕ}
    (ha : a = a') (hb : b = b') (c : ArithCircuit K a b) :
    (castCircuit ha hb c).maxFanIn = c.maxFanIn := by
  subst ha; subst hb; rfl

@[simp] lemma castCircuit_numSumRows {K : Type} {a a' b b' : ℕ}
    (ha : a = a') (hb : b = b') (c : ArithCircuit K a b) :
    (castCircuit ha hb c).numSumRows = c.numSumRows := by
  subst ha; subst hb; rfl

@[simp] lemma castCircuit_isNonneg {a a' b b' : ℕ}
    (ha : a = a') (hb : b = b') (c : ArithCircuit ℝ a b) :
    (castCircuit ha hb c).IsNonneg ↔ c.IsNonneg := by
  subst ha; subst hb; rfl

@[simp] lemma castCircuit_hasNonemptySumInputs {K : Type} {a a' b b' : ℕ}
    (ha : a = a') (hb : b = b') (c : ArithCircuit K a b) :
    (castCircuit ha hb c).HasNonemptySumInputs ↔ c.HasNonemptySumInputs := by
  subst ha; subst hb; rfl

/-- Stack `b` scalar-output circuits `Fin b → ArithCircuit K a 1` into `ArithCircuit K a b`. -/
def stackCircuits {K : Type} {a : ℕ} :
    {b : ℕ} → (Fin b → ArithCircuit K a 1) → ArithCircuit K a b
  | 0, _ => .wsum Fin.elim0
  | b + 1, f => .concat (stackCircuits fun j : Fin b => f j.castSucc) (f (Fin.last b))

lemma stackCircuits_eval {K : Type} [CommSemiring K] {a : ℕ} :
    {b : ℕ} → (f : Fin b → ArithCircuit K a 1) → (x : Fin a → K) → (j : Fin b) →
      (stackCircuits f).eval x j = (f j).eval x 0
  | 0, _, _, j => j.elim0
  | b + 1, f, x, j => by
    refine Fin.lastCases ?_ (fun i => ?_) j
    · change Fin.append _ ((f (Fin.last b)).eval x) (Fin.natAdd b 0) = _
      rw [Fin.append_right]
    · change Fin.append ((stackCircuits fun k : Fin b => f k.castSucc).eval x) _
        (Fin.castAdd 1 i) = _
      rw [Fin.append_left]
      exact stackCircuits_eval (fun k : Fin b => f k.castSucc) x i

lemma stackCircuits_isNonneg {a : ℕ} :
    {b : ℕ} → {f : Fin b → ArithCircuit ℝ a 1} →
      (∀ j, (f j).IsNonneg) → (stackCircuits f).IsNonneg
  | 0, _, _ => fun j => j.elim0
  | b + 1, _, hf => ⟨stackCircuits_isNonneg fun j => hf j.castSucc, hf (Fin.last b)⟩

lemma stackCircuits_hasNonemptySumInputs {K : Type} {a : ℕ} :
    {b : ℕ} → {f : Fin b → ArithCircuit K a 1} →
      (∀ j, (f j).HasNonemptySumInputs) → (stackCircuits f).HasNonemptySumInputs
  | 0, _, _ => Or.inl rfl
  | b + 1, _, hf => ⟨stackCircuits_hasNonemptySumInputs fun j => hf j.castSucc, hf (Fin.last b)⟩

lemma stackCircuits_depth_le {K : Type} {a : ℕ} :
    {b : ℕ} → {f : Fin b → ArithCircuit K a 1} → {d : ℕ} →
      1 ≤ d → (∀ j, (f j).depth ≤ d) → (stackCircuits f).depth ≤ d
  | 0, _, _, hd1, _ => hd1
  | b + 1, _, _, hd1, hd =>
    max_le (stackCircuits_depth_le hd1 fun j => hd j.castSucc) (hd (Fin.last b))

lemma stackCircuits_numEdges {K : Type} [Zero K] {a : ℕ} :
    {b : ℕ} → (f : Fin b → ArithCircuit K a 1) →
      (stackCircuits f).numEdges = ∑ j : Fin b, (f j).numEdges
  | 0, _ => by classical simp [stackCircuits, numEdges]
  | b + 1, f => by
    change (stackCircuits fun j : Fin b => f j.castSucc).numEdges +
      (f (Fin.last b)).numEdges = _
    rw [stackCircuits_numEdges, Fin.sum_univ_castSucc]

lemma stackCircuits_maxFanIn_le {K : Type} [Zero K] {a : ℕ} :
    {b : ℕ} → {f : Fin b → ArithCircuit K a 1} → {F : ℕ} →
      1 ≤ F → (∀ j, (f j).maxFanIn ≤ F) → (stackCircuits f).maxFanIn ≤ F
  | 0, _, _, hF1, _ => by classical simpa [stackCircuits, maxFanIn] using hF1
  | b + 1, _, _, hF1, hF =>
    max_le (stackCircuits_maxFanIn_le hF1 fun j => hF j.castSucc) (hF (Fin.last b))

lemma stackCircuits_numSumRows {K : Type} {a : ℕ} :
    {b : ℕ} → (f : Fin b → ArithCircuit K a 1) →
      (stackCircuits f).numSumRows = ∑ j : Fin b, (f j).numSumRows
  | 0, _ => rfl
  | b + 1, f => by
    change (stackCircuits fun j : Fin b => f j.castSucc).numSumRows +
      (f (Fin.last b)).numSumRows = _
    rw [stackCircuits_numSumRows, Fin.sum_univ_castSucc]

/-- Single pairwise scalar product `(u, v) ↦ u r * v s` on `Fin (4 + 4)`. -/
def complexMulPair (r s : Fin 4) : ArithCircuit ℝ (4 + 4) 1 :=
  .seq
    (.wsum fun (k : Fin 2) (i : Fin (4 + 4)) =>
      if k = 0 then (if i = Fin.castAdd 4 r then 1 else 0)
      else (if i = Fin.natAdd 4 s then 1 else 0))
    .prod

private lemma complexMulPair_eval (r s : Fin 4) (u v : Fin 4 → ℝ) :
    (complexMulPair r s).eval (Fin.append u v) 0 = u r * v s := by
  simp only [complexMulPair, eval_seq, eval_prod, Fin.prod_univ_two, eval_wsum, ↓reduceIte,
    Fin.one_eq_zero_iff, Nat.reduceEqDiff, ite_mul, one_mul, zero_mul,
    Finset.sum_ite_eq', Finset.mem_univ, Fin.append_left, Fin.append_right]

private lemma complexMulPair_isNonneg (r s : Fin 4) : (complexMulPair r s).IsNonneg := by
  refine ⟨fun k i => ?_, trivial⟩
  dsimp only
  split_ifs <;> norm_num

private lemma complexMulPair_hasNonemptySumInputs (r s : Fin 4) :
    (complexMulPair r s).HasNonemptySumInputs :=
  ⟨Or.inr (by omega), trivial⟩

private lemma complexMulPair_depth (r s : Fin 4) : (complexMulPair r s).depth = 2 := rfl

private lemma complexMulPair_numEdges (r s : Fin 4) : (complexMulPair r s).numEdges = 4 := by
  classical
  simp only [complexMulPair, numEdges, Fin.sum_univ_two, ↓reduceIte, Fin.one_eq_zero_iff,
    Nat.reduceEqDiff]
  have h1 : (Finset.univ.filter fun i : Fin (4 + 4) =>
      (if i = Fin.castAdd 4 r then (1 : ℝ) else 0) ≠ 0).card = 1 := by
    have hset : (Finset.univ.filter fun i : Fin (4 + 4) =>
        (if i = Fin.castAdd 4 r then (1 : ℝ) else 0) ≠ 0) = {Fin.castAdd 4 r} := by
      ext i
      simp
    rw [hset, Finset.card_singleton]
  have h2 : (Finset.univ.filter fun i : Fin (4 + 4) =>
      (if i = Fin.natAdd 4 s then (1 : ℝ) else 0) ≠ 0).card = 1 := by
    have hset : (Finset.univ.filter fun i : Fin (4 + 4) =>
        (if i = Fin.natAdd 4 s then (1 : ℝ) else 0) ≠ 0) = {Fin.natAdd 4 s} := by
      ext i
      simp
    rw [hset, Finset.card_singleton]
  omega

private lemma complexMulPair_maxFanIn (r s : Fin 4) : (complexMulPair r s).maxFanIn ≤ 2 := by
  classical
  simp only [complexMulPair, maxFanIn]
  refine max_le (max_le (by omega) ?_) (by omega)
  refine Finset.sup_le fun k _ => ?_
  fin_cases k
  · have hset : (Finset.univ.filter fun i : Fin (4 + 4) =>
        (if i = Fin.castAdd 4 r then (1 : ℝ) else 0) ≠ 0) = {Fin.castAdd 4 r} := by
      ext i; simp
    simp only [Fin.zero_eta, ↓reduceIte, hset, Finset.card_singleton]
    omega
  · have hset : (Finset.univ.filter fun i : Fin (4 + 4) =>
        (if i = Fin.natAdd 4 s then (1 : ℝ) else 0) ≠ 0) = {Fin.natAdd 4 s} := by
      ext i; simp
    simp only [Fin.mk_one, Fin.one_eq_zero_iff, Nat.reduceEqDiff, ↓reduceIte, hset,
      Finset.card_singleton]
    omega

private lemma complexMulPair_numSumRows (r s : Fin 4) : (complexMulPair r s).numSumRows = 2 := rfl

/-- Nonnegative 4-component binary complex multiplication circuit `ArithCircuit ℝ (4 + 4) 4`. -/
def complexMul2 : ArithCircuit ℝ (4 + 4) 4 :=
  .seq
    (stackCircuits fun idx : Fin (4 * 4) =>
      complexMulPair (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm idx).2)
    (.wsum fun (q : Fin 4) (idx : Fin (4 * 4)) =>
      if (finProdFinEquiv.symm idx).1 = quadDiv q (finProdFinEquiv.symm idx).2
      then 1 else 0)

lemma complexMul2_eval (u v : Fin 4 → ℝ) :
    decodeQuad (complexMul2.eval (Fin.append u v)) = decodeQuad u * decodeQuad v := by
  have hcoord : ∀ q : Fin 4,
      complexMul2.eval (Fin.append u v) q = ∑ s : Fin 4, u (quadDiv q s) * v s := by
    intro q
    simp only [complexMul2, eval_seq, eval_wsum, stackCircuits_eval, complexMulPair_eval]
    rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
    simp only [Equiv.symm_apply_apply]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun s _ => ?_
    simp [Finset.sum_ite_eq']
  have hfun : complexMul2.eval (Fin.append u v) = fun q => ∑ s : Fin 4, u (quadDiv q s) * v s :=
    funext hcoord
  rw [hfun]
  exact decodeQuad_mul_bilinear u v

lemma complexMul2_isNonneg : complexMul2.IsNonneg := by
  refine ⟨stackCircuits_isNonneg fun _ => complexMulPair_isNonneg _ _, fun q idx => ?_⟩
  dsimp only
  split_ifs <;> norm_num

lemma complexMul2_hasNonemptySumInputs : complexMul2.HasNonemptySumInputs :=
  ⟨stackCircuits_hasNonemptySumInputs fun _ => complexMulPair_hasNonemptySumInputs _ _,
    Or.inr (by omega)⟩

lemma complexMul2_depth_le : complexMul2.depth ≤ 3 := by
  have h1 : (stackCircuits fun idx : Fin (4 * 4) =>
      complexMulPair (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm idx).2).depth ≤ 2 :=
    stackCircuits_depth_le (by omega) fun _ => by rw [complexMulPair_depth]
  change _ + 1 ≤ 3
  omega

private lemma complexMul2_comb_row_card (q : Fin 4) :
    (Finset.univ.filter fun idx : Fin (4 * 4) =>
      (if (finProdFinEquiv.symm idx).1 = quadDiv q (finProdFinEquiv.symm idx).2
       then (1 : ℝ) else 0) ≠ 0).card = 4 := by
  have hbi : (Finset.univ.filter fun idx : Fin (4 * 4) =>
      (if (finProdFinEquiv.symm idx).1 = quadDiv q (finProdFinEquiv.symm idx).2
       then (1 : ℝ) else 0) ≠ 0) =
      Finset.univ.image (fun s : Fin 4 => finProdFinEquiv (quadDiv q s, s)) := by
    ext idx
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, ne_eq, ite_eq_right_iff,
      one_ne_zero, imp_false, not_not, Finset.mem_image]
    constructor
    · intro h
      refine ⟨(finProdFinEquiv.symm idx).2, ?_⟩
      rw [← h, Prod.mk.eta, Equiv.apply_symm_apply]
    · rintro ⟨s, rfl⟩
      simp
  rw [hbi, Finset.card_image_of_injective]
  · simp
  · intro s₁ s₂ h
    have h' := finProdFinEquiv.injective h
    exact congrArg Prod.snd h'

lemma complexMul2_numEdges : complexMul2.numEdges = 80 := by
  classical
  change (stackCircuits fun idx : Fin (4 * 4) =>
      complexMulPair (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm idx).2).numEdges +
    ∑ q : Fin 4, (Finset.univ.filter fun idx : Fin (4 * 4) =>
      (if (finProdFinEquiv.symm idx).1 = quadDiv q (finProdFinEquiv.symm idx).2
       then (1 : ℝ) else 0) ≠ 0).card = 80
  rw [stackCircuits_numEdges]
  simp only [complexMulPair_numEdges, complexMul2_comb_row_card, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, smul_eq_mul]

lemma complexMul2_maxFanIn_le : complexMul2.maxFanIn ≤ 4 := by
  classical
  refine max_le ?_ ?_
  · refine (stackCircuits_maxFanIn_le (by omega) fun _ => complexMulPair_maxFanIn _ _).trans
      (by omega)
  · refine max_le (by omega) (Finset.sup_le fun q _ => ?_)
    rw [complexMul2_comb_row_card q]

lemma complexMul2_numSumRows : complexMul2.numSumRows = 36 := by
  change (stackCircuits fun idx : Fin (4 * 4) =>
      complexMulPair (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm idx).2).numSumRows + 4 = 36
  rw [stackCircuits_numSumRows]
  simp [complexMulPair_numSumRows]

/-- Balanced binary tree of `complexMul2` gates multiplying `k + 1` complex inputs in
4-component nonnegative representation, with depth `≤ 3 * Nat.clog 2 (k + 1)` and `80 * k`
edges. -/
def complexProdTree : (k : ℕ) → ArithCircuit ℝ (4 * (k + 1)) 4
  | 0 => .identity
  | m + 1 =>
      let l := (m + 2) / 2 - 1
      let r := (m + 2) - (m + 2) / 2 - 1
      castCircuit (by omega : 4 * (l + 1) + 4 * (r + 1) = 4 * (m + 2)) rfl
        (.seq (.par (complexProdTree l) (complexProdTree r)) complexMul2)
termination_by k => k
decreasing_by all_goals omega

lemma complexProdTree_isNonneg (k : ℕ) : (complexProdTree k).IsNonneg := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [complexProdTree]
      trivial
    | succ m =>
      rw [complexProdTree, castCircuit_isNonneg]
      exact ⟨⟨ih _ (by omega), ih _ (by omega)⟩, complexMul2_isNonneg⟩

lemma complexProdTree_hasNonemptySumInputs (k : ℕ) :
    (complexProdTree k).HasNonemptySumInputs := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [complexProdTree]
      trivial
    | succ m =>
      rw [complexProdTree, castCircuit_hasNonemptySumInputs]
      exact ⟨⟨ih _ (by omega), ih _ (by omega)⟩, complexMul2_hasNonemptySumInputs⟩

lemma complexProdTree_depth_le (k : ℕ) :
    (complexProdTree k).depth ≤ 3 * Nat.clog 2 (k + 1) := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [complexProdTree]
      exact Nat.zero_le _
    | succ m =>
      rw [complexProdTree, castCircuit_depth]
      set l := (m + 2) / 2 - 1
      set r := (m + 2) - (m + 2) / 2 - 1
      set d := Nat.clog 2 (m + 2)
      have hd_pos : 0 < d := by
        by_contra h0
        have hd0 : d = 0 := by omega
        have hle := Nat.le_pow_clog (by norm_num : 1 < 2) (m + 2)
        rw [show Nat.clog 2 (m + 2) = 0 from hd0, pow_zero] at hle
        omega
      have hpow : m + 2 ≤ 2 * 2 ^ (d - 1) := by
        have hle := Nat.le_pow_clog (by norm_num : 1 < 2) (m + 2)
        have hdeq : d = (d - 1) + 1 := by omega
        rw [show Nat.clog 2 (m + 2) = d from rfl, hdeq, pow_succ'] at hle
        exact hle
      have hl_clog : Nat.clog 2 (l + 1) ≤ d - 1 :=
        (Nat.clog_le_iff_le_pow (by norm_num : 1 < 2)).mpr (by omega)
      have hr_clog : Nat.clog 2 (r + 1) ≤ d - 1 :=
        (Nat.clog_le_iff_le_pow (by norm_num : 1 < 2)).mpr (by omega)
      have h1 : (complexProdTree l).depth ≤ 3 * (d - 1) :=
        (ih l (by omega)).trans (Nat.mul_le_mul_left 3 hl_clog)
      have h2 : (complexProdTree r).depth ≤ 3 * (d - 1) :=
        (ih r (by omega)).trans (Nat.mul_le_mul_left 3 hr_clog)
      have h3 := complexMul2_depth_le
      change max (complexProdTree l).depth (complexProdTree r).depth + complexMul2.depth ≤ 3 * d
      omega

lemma complexProdTree_numEdges (k : ℕ) : (complexProdTree k).numEdges = 80 * k := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [complexProdTree]
      rfl
    | succ m =>
      rw [complexProdTree, castCircuit_numEdges]
      change ((complexProdTree ((m + 2) / 2 - 1)).numEdges +
        (complexProdTree (m + 2 - (m + 2) / 2 - 1)).numEdges) + complexMul2.numEdges =
        80 * (m + 1)
      rw [ih _ (by omega), ih _ (by omega), complexMul2_numEdges]
      omega

lemma complexProdTree_maxFanIn_le (k : ℕ) : (complexProdTree k).maxFanIn ≤ 4 := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [complexProdTree]
      exact by decide
    | succ m =>
      rw [complexProdTree, castCircuit_maxFanIn]
      exact max_le (max_le (ih _ (by omega)) (ih _ (by omega))) complexMul2_maxFanIn_le

lemma complexProdTree_numSumRows (k : ℕ) : (complexProdTree k).numSumRows = 36 * k := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [complexProdTree]
      rfl
    | succ m =>
      rw [complexProdTree, castCircuit_numSumRows]
      change ((complexProdTree ((m + 2) / 2 - 1)).numSumRows +
        (complexProdTree (m + 2 - (m + 2) / 2 - 1)).numSumRows) + complexMul2.numSumRows =
        36 * (m + 1)
      rw [ih _ (by omega), ih _ (by omega), complexMul2_numSumRows]
      omega

lemma complexProdTree_eval (k : ℕ) (x : Fin (4 * (k + 1)) → ℝ) :
    decodeQuad ((complexProdTree k).eval x) = ∏ i : Fin (k + 1), decodeComplex x i := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [complexProdTree, eval_identity, Fin.prod_univ_one]
      rfl
    | succ m =>
      rw [complexProdTree]
      set l := (m + 2) / 2 - 1
      set r := (m + 2) - (m + 2) / 2 - 1
      have hlr : (l + 1) + (r + 1) = m + 2 := by omega
      have h4 : 4 * (l + 1) + 4 * (r + 1) = 4 * (m + 2) := by omega
      let xL : Fin (4 * (l + 1)) → ℝ :=
        fun p => x (Fin.cast h4 (Fin.castAdd (4 * (r + 1)) p))
      let xR : Fin (4 * (r + 1)) → ℝ :=
        fun p => x (Fin.cast h4 (Fin.natAdd (4 * (l + 1)) p))
      have heval : (castCircuit h4 rfl
          (.seq (.par (complexProdTree l) (complexProdTree r)) complexMul2)).eval x =
          complexMul2.eval (Fin.append ((complexProdTree l).eval xL)
            ((complexProdTree r).eval xR)) := by
        funext q
        rw [castCircuit_eval, eval_seq, eval_par]
        rfl
      rw [heval, complexMul2_eval, ih l (by omega) xL, ih r (by omega) xR]
      have hL : ∀ i : Fin (l + 1),
          decodeComplex xL i = decodeComplex x (Fin.cast hlr (Fin.castAdd (r + 1) i)) := by
        intro i
        apply Complex.ext <;> rfl
      have hR : ∀ j : Fin (r + 1),
          decodeComplex xR j = decodeComplex x (Fin.cast hlr (Fin.natAdd (l + 1) j)) := by
        intro j
        have hidx : ∀ q : Fin 4,
            Fin.cast h4 (Fin.natAdd (4 * (l + 1)) (quadIdx j q)) =
              quadIdx (Fin.cast hlr (Fin.natAdd (l + 1) j)) q := by
          intro q
          ext
          dsimp [quadIdx]
          omega
        simp only [decodeComplex, decodeQuad, xR, hidx]
      simp_rw [hL, hR]
      rw [← Fin.prod_univ_add (f := fun p => decodeComplex x (Fin.cast hlr p))]
      exact Equiv.prod_comp (finCongr hlr) fun i => decodeComplex x i

/-- 4-component nonnegative split of a complex arithmetic circuit `c : ArithCircuit ℂ a b`
into `ArithCircuit ℝ (4 * a) (4 * b)`. -/
def splitComplex : {a b : ℕ} → ArithCircuit ℂ a b → ArithCircuit ℝ (4 * a) (4 * b)
  | _, _, .identity => .identity
  | a, b, .wsum W =>
      .wsum fun p_out p_in =>
        let o := (quadEquiv b).symm p_out
        let k := (quadEquiv a).symm p_in
        complexQuad (W o.1 k.1) (quadDiv o.2 k.2)
  | 0, _, .prod =>
      .seq (.prod (a := 0)) (.wsum fun (q : Fin 4) (_ : Fin 1) => if q = 0 then 1 else 0)
  | k + 1, _, .prod => complexProdTree k
  | _, _, .seq c₁ c₂ => .seq c₁.splitComplex c₂.splitComplex
  | _, _, @ArithCircuit.par _ a b c d c₁ c₂ =>
      castCircuit (Nat.mul_add 4 a c).symm (Nat.mul_add 4 b d).symm
        (.par c₁.splitComplex c₂.splitComplex)
  | _, _, @ArithCircuit.concat _ a b c c₁ c₂ =>
      castCircuit rfl (Nat.mul_add 4 b c).symm (.concat c₁.splitComplex c₂.splitComplex)

lemma splitComplex_isNonneg {a b : ℕ} (c : ArithCircuit ℂ a b) : c.splitComplex.IsNonneg := by
  induction c with
  | identity => trivial
  | wsum W => exact fun _ _ => complexQuad_nonneg _ _
  | @prod a =>
    cases a with
    | zero =>
      refine ⟨trivial, fun q _ => ?_⟩
      dsimp only
      split_ifs <;> norm_num
    | succ k => exact complexProdTree_isNonneg k
  | seq _ _ ih₁ ih₂ => exact ⟨ih₁, ih₂⟩
  | par _ _ ih₁ ih₂ =>
    rw [splitComplex, castCircuit_isNonneg]
    exact ⟨ih₁, ih₂⟩
  | concat _ _ ih₁ ih₂ =>
    rw [splitComplex, castCircuit_isNonneg]
    exact ⟨ih₁, ih₂⟩

lemma splitComplex_hasNonemptySumInputs {a b : ℕ} {c : ArithCircuit ℂ a b}
    (hc : c.HasNonemptySumInputs) : c.splitComplex.HasNonemptySumInputs := by
  induction c with
  | identity => trivial
  | @wsum a b W =>
    rcases hc with rfl | ha
    · exact Or.inl (by omega)
    · exact Or.inr (by omega)
  | @prod a =>
    cases a with
    | zero => exact ⟨trivial, Or.inr (by omega)⟩
    | succ k => exact complexProdTree_hasNonemptySumInputs k
  | seq _ _ ih₁ ih₂ => exact ⟨ih₁ hc.1, ih₂ hc.2⟩
  | par _ _ ih₁ ih₂ =>
    rw [splitComplex, castCircuit_hasNonemptySumInputs]
    exact ⟨ih₁ hc.1, ih₂ hc.2⟩
  | concat _ _ ih₁ ih₂ =>
    rw [splitComplex, castCircuit_hasNonemptySumInputs]
    exact ⟨ih₁ hc.1, ih₂ hc.2⟩

/-- **Exact complex reconstruction.** For any `c : ArithCircuit ℂ a b` and any 4-component real
input `x : Fin (4 * a) → ℝ`, decoding the output of `c.splitComplex` reproduces `c.eval` on the
decoded input identically. -/
theorem splitComplex_eval {a b : ℕ} (c : ArithCircuit ℂ a b) (x : Fin (4 * a) → ℝ) :
    decodeComplex (c.splitComplex.eval x) = c.eval (decodeComplex x) := by
  induction c with
  | identity => rfl
  | @wsum a b W =>
    funext j
    have hq : (fun q : Fin 4 => (splitComplex (wsum W)).eval x (quadIdx j q)) =
        fun q => ∑ i : Fin a, ∑ s : Fin 4,
          complexQuad (W j i) (quadDiv q s) * x (quadIdx i s) := by
      funext q
      change ∑ p : Fin (4 * a),
        complexQuad (W ((quadEquiv b).symm (quadEquiv b (j, q))).1 ((quadEquiv a).symm p).1)
          (quadDiv ((quadEquiv b).symm (quadEquiv b (j, q))).2 ((quadEquiv a).symm p).2) *
          x p = _
      rw [← (quadEquiv a).sum_comp, Fintype.sum_prod_type]
      simp only [Equiv.symm_apply_apply]
      rfl
    change decodeQuad (fun q => (splitComplex (wsum W)).eval x (quadIdx j q)) =
      ∑ i : Fin a, W j i * decodeComplex x i
    rw [hq, decodeQuad_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [decodeQuad_mul_bilinear, decodeQuad_complexQuad]
    rfl
  | @prod a =>
    cases a with
    | zero =>
      funext j
      fin_cases j
      apply Complex.ext <;> simp [splitComplex, decodeComplex, decodeQuad, quadIdx]
    | succ k =>
      funext j
      fin_cases j
      exact complexProdTree_eval k x
  | seq c₁ c₂ ih₁ ih₂ =>
    simp only [splitComplex, eval_seq]
    rw [ih₂, ih₁]
  | @par a b c d c₁ c₂ ih₁ ih₂ =>
    let xL : Fin (4 * a) → ℝ :=
      fun p => x (Fin.cast (Nat.mul_add 4 a c).symm (Fin.castAdd (4 * c) p))
    let xR : Fin (4 * c) → ℝ :=
      fun p => x (Fin.cast (Nat.mul_add 4 a c).symm (Fin.natAdd (4 * a) p))
    have hxL : decodeComplex xL = fun i => decodeComplex x (Fin.castAdd c i) := by
      funext i; apply Complex.ext <;> rfl
    have hxR : decodeComplex xR = fun i => decodeComplex x (Fin.natAdd a i) := by
      funext i
      have hidx : ∀ q : Fin 4,
          Fin.cast (Nat.mul_add 4 a c).symm (Fin.natAdd (4 * a) (quadIdx i q)) =
            quadIdx (Fin.natAdd a i) q := by
        intro q; ext; dsimp [quadIdx]; omega
      simp only [decodeComplex, decodeQuad, xR, hidx]
    funext j
    rw [eval_par]
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · rw [Fin.append_left]
      have hcoord : (fun q => (par c₁ c₂).splitComplex.eval x (quadIdx (Fin.castAdd d i) q)) =
          fun q => c₁.splitComplex.eval xL (quadIdx i q) := by
        funext q
        rw [splitComplex, castCircuit_eval, eval_par]
        have hq : Fin.cast (Nat.mul_add 4 b d) (quadIdx (Fin.castAdd d i) q) =
            Fin.castAdd (4 * d) (quadIdx i q) := by
          ext; dsimp [quadIdx]
        rw [hq, Fin.append_left]
      change decodeQuad (fun q => (par c₁ c₂).splitComplex.eval x (quadIdx (Fin.castAdd d i) q)) =
        _
      rw [hcoord]
      have h := congrFun (ih₁ xL) i
      rwa [hxL] at h
    · rw [Fin.append_right]
      have hcoord : (fun q => (par c₁ c₂).splitComplex.eval x (quadIdx (Fin.natAdd b i) q)) =
          fun q => c₂.splitComplex.eval xR (quadIdx i q) := by
        funext q
        rw [splitComplex, castCircuit_eval, eval_par]
        have hq : Fin.cast (Nat.mul_add 4 b d) (quadIdx (Fin.natAdd b i) q) =
            Fin.natAdd (4 * b) (quadIdx i q) := by
          ext; dsimp [quadIdx]; omega
        rw [hq, Fin.append_right]
      change decodeQuad (fun q => (par c₁ c₂).splitComplex.eval x (quadIdx (Fin.natAdd b i) q)) = _
      rw [hcoord]
      have h := congrFun (ih₂ xR) i
      rwa [hxR] at h
  | @concat a b c c₁ c₂ ih₁ ih₂ =>
    funext j
    rw [eval_concat]
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · rw [Fin.append_left]
      have hcoord : (fun q => (concat c₁ c₂).splitComplex.eval x (quadIdx (Fin.castAdd c i) q)) =
          fun q => c₁.splitComplex.eval x (quadIdx i q) := by
        funext q
        rw [splitComplex, castCircuit_eval, eval_concat]
        have hq : Fin.cast (Nat.mul_add 4 b c) (quadIdx (Fin.castAdd c i) q) =
            Fin.castAdd (4 * c) (quadIdx i q) := by
          ext; dsimp [quadIdx]
        rw [hq, Fin.append_left]
        rfl
      change decodeQuad (fun q => (concat c₁ c₂).splitComplex.eval x
        (quadIdx (Fin.castAdd c i) q)) = _
      rw [hcoord]
      exact congrFun (ih₁ x) i
    · rw [Fin.append_right]
      have hcoord : (fun q => (concat c₁ c₂).splitComplex.eval x (quadIdx (Fin.natAdd b i) q)) =
          fun q => c₂.splitComplex.eval x (quadIdx i q) := by
        funext q
        rw [splitComplex, castCircuit_eval, eval_concat]
        have hq : Fin.cast (Nat.mul_add 4 b c) (quadIdx (Fin.natAdd b i) q) =
            Fin.natAdd (4 * b) (quadIdx i q) := by
          ext; dsimp [quadIdx]; omega
        rw [hq, Fin.append_right]
        rfl
      change decodeQuad (fun q => (concat c₁ c₂).splitComplex.eval x
        (quadIdx (Fin.natAdd b i) q)) = _
      rw [hcoord]
      exact congrFun (ih₂ x) i

lemma splitComplex_depth_le {a b : ℕ} (c : ArithCircuit ℂ a b) :
    c.splitComplex.depth ≤ 3 * c.depth * (Nat.clog 2 c.maxFanIn + 1) := by
  induction c with
  | identity => exact Nat.zero_le _
  | wsum _ =>
    change 1 ≤ 3 * 1 * (Nat.clog 2 _ + 1)
    omega
  | @prod a =>
    cases a with
    | zero =>
      change 2 ≤ 3 * 1 * (Nat.clog 2 (max 1 0) + 1)
      omega
    | succ k =>
      have h := complexProdTree_depth_le k
      have hmax : max 1 (k + 1) = k + 1 := max_eq_right (by omega)
      change (complexProdTree k).depth ≤ 3 * 1 * (Nat.clog 2 (max 1 (k + 1)) + 1)
      rw [hmax]
      omega
  | seq c₁ c₂ ih₁ ih₂ =>
    change c₁.splitComplex.depth + c₂.splitComplex.depth ≤
      3 * (c₁.depth + c₂.depth) * (Nat.clog 2 (max c₁.maxFanIn c₂.maxFanIn) + 1)
    have h1 := ih₁.trans (Nat.mul_le_mul_left _
      (Nat.add_le_add_right (Nat.clog_mono_right 2 (le_max_left c₁.maxFanIn c₂.maxFanIn)) 1))
    have h2 := ih₂.trans (Nat.mul_le_mul_left _
      (Nat.add_le_add_right (Nat.clog_mono_right 2 (le_max_right c₁.maxFanIn c₂.maxFanIn)) 1))
    have hlin : 3 * (c₁.depth + c₂.depth) * (Nat.clog 2 (max c₁.maxFanIn c₂.maxFanIn) + 1) =
        3 * c₁.depth * (Nat.clog 2 (max c₁.maxFanIn c₂.maxFanIn) + 1) +
        3 * c₂.depth * (Nat.clog 2 (max c₁.maxFanIn c₂.maxFanIn) + 1) := by ring
    omega
  | par c₁ c₂ ih₁ ih₂ =>
    rw [splitComplex, castCircuit_depth]
    change max c₁.splitComplex.depth c₂.splitComplex.depth ≤
      3 * max c₁.depth c₂.depth * (Nat.clog 2 (max c₁.maxFanIn c₂.maxFanIn) + 1)
    refine max_le ?_ ?_
    · exact ih₁.trans (Nat.mul_le_mul (Nat.mul_le_mul_left 3 (le_max_left _ _))
        (Nat.add_le_add_right (Nat.clog_mono_right 2 (le_max_left _ _)) 1))
    · exact ih₂.trans (Nat.mul_le_mul (Nat.mul_le_mul_left 3 (le_max_right _ _))
        (Nat.add_le_add_right (Nat.clog_mono_right 2 (le_max_right _ _)) 1))
  | concat c₁ c₂ ih₁ ih₂ =>
    rw [splitComplex, castCircuit_depth]
    change max c₁.splitComplex.depth c₂.splitComplex.depth ≤
      3 * max c₁.depth c₂.depth * (Nat.clog 2 (max c₁.maxFanIn c₂.maxFanIn) + 1)
    refine max_le ?_ ?_
    · exact ih₁.trans (Nat.mul_le_mul (Nat.mul_le_mul_left 3 (le_max_left _ _))
        (Nat.add_le_add_right (Nat.clog_mono_right 2 (le_max_left _ _)) 1))
    · exact ih₂.trans (Nat.mul_le_mul (Nat.mul_le_mul_left 3 (le_max_right _ _))
        (Nat.add_le_add_right (Nat.clog_mono_right 2 (le_max_right _ _)) 1))

private lemma wsum_split_row_card_le {a b : ℕ} (W : Fin b → Fin a → ℂ) (p_out : Fin (4 * b)) :
    (Finset.univ.filter fun p_in : Fin (4 * a) =>
      complexQuad (W ((quadEquiv b).symm p_out).1 ((quadEquiv a).symm p_in).1)
        (quadDiv ((quadEquiv b).symm p_out).2 ((quadEquiv a).symm p_in).2) ≠ 0).card ≤
    4 * (Finset.univ.filter fun i : Fin a => W ((quadEquiv b).symm p_out).1 i ≠ 0).card := by
  classical
  let S_in := Finset.univ.filter fun i : Fin a => W ((quadEquiv b).symm p_out).1 i ≠ 0
  let img := (S_in ×ˢ (Finset.univ : Finset (Fin 4))).image (quadEquiv a)
  have hsub : (Finset.univ.filter fun p_in : Fin (4 * a) =>
      complexQuad (W ((quadEquiv b).symm p_out).1 ((quadEquiv a).symm p_in).1)
        (quadDiv ((quadEquiv b).symm p_out).2 ((quadEquiv a).symm p_in).2) ≠ 0) ⊆ img := by
    intro p_in hp
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hp
    refine Finset.mem_image.mpr ⟨(quadEquiv a).symm p_in, ?_, Equiv.apply_symm_apply _ _⟩
    refine Finset.mem_product.mpr ⟨?_, Finset.mem_univ _⟩
    simp only [S_in, Finset.mem_filter, Finset.mem_univ, true_and]
    intro h0
    rw [h0, complexQuad_zero] at hp
    exact hp rfl
  refine (Finset.card_le_card hsub).trans ?_
  rw [Finset.card_image_of_injective _ (quadEquiv a).injective, Finset.card_product,
    Finset.card_univ, Fintype.card_fin, mul_comm]

lemma splitComplex_numEdges_le {a b : ℕ} (c : ArithCircuit ℂ a b) :
    c.splitComplex.numEdges ≤ 80 * c.numEdges + c.numGates := by
  induction c with
  | identity => exact Nat.zero_le _
  | @wsum a b W =>
    classical
    change ∑ p_out : Fin (4 * b), (Finset.univ.filter fun p_in : Fin (4 * a) =>
      complexQuad (W ((quadEquiv b).symm p_out).1 ((quadEquiv a).symm p_in).1)
        (quadDiv ((quadEquiv b).symm p_out).2 ((quadEquiv a).symm p_in).2) ≠ 0).card ≤
      80 * (∑ j : Fin b, (Finset.univ.filter fun i : Fin a => W j i ≠ 0).card) + 1
    calc ∑ p_out : Fin (4 * b), _
        ≤ ∑ p_out : Fin (4 * b),
            4 * (Finset.univ.filter fun i : Fin a => W ((quadEquiv b).symm p_out).1 i ≠ 0).card :=
          Finset.sum_le_sum fun p_out _ => wsum_split_row_card_le W p_out
      _ = ∑ jq : Fin b × Fin 4,
            4 * (Finset.univ.filter fun i : Fin a => W jq.1 i ≠ 0).card := by
          rw [← (quadEquiv b).sum_comp]
          simp only [Equiv.symm_apply_apply]
      _ = 16 * ∑ j : Fin b, (Finset.univ.filter fun i : Fin a => W j i ≠ 0).card := by
          rw [Fintype.sum_prod_type]
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul,
            ← Finset.mul_sum]
          ring
      _ ≤ 80 * (∑ j : Fin b, (Finset.univ.filter fun i : Fin a => W j i ≠ 0).card) + 1 := by
          omega
  | @prod a =>
    cases a with
    | zero =>
      classical
      have hcard : ∑ q : Fin 4, (Finset.univ.filter fun _ : Fin 1 =>
          (if q = 0 then (1 : ℝ) else 0) ≠ 0).card = 1 := by
        rw [Fin.sum_univ_four]
        simp
      change 0 + ∑ q : Fin 4, (Finset.univ.filter fun _ : Fin 1 =>
          (if q = 0 then (1 : ℝ) else 0) ≠ 0).card ≤ 80 * 0 + 1
      rw [hcard]
    | succ k =>
      change (complexProdTree k).numEdges ≤ 80 * (k + 1) + 1
      rw [complexProdTree_numEdges]
      omega
  | seq _ _ ih₁ ih₂ =>
    change _ + _ ≤ 80 * (_ + _) + (_ + _)
    omega
  | par _ _ ih₁ ih₂ =>
    rw [splitComplex, castCircuit_numEdges]
    change _ + _ ≤ 80 * (_ + _) + (_ + _)
    omega
  | concat _ _ ih₁ ih₂ =>
    rw [splitComplex, castCircuit_numEdges]
    change _ + _ ≤ 80 * (_ + _) + (_ + _)
    omega

lemma splitComplex_maxFanIn_le {a b : ℕ} (c : ArithCircuit ℂ a b) :
    c.splitComplex.maxFanIn ≤ 4 * c.maxFanIn := by
  induction c with
  | identity => simp [splitComplex, maxFanIn]
  | @wsum a b W =>
    classical
    change max 1 (Finset.univ.sup fun p_out : Fin (4 * b) =>
      (Finset.univ.filter fun p_in : Fin (4 * a) =>
        complexQuad (W ((quadEquiv b).symm p_out).1 ((quadEquiv a).symm p_in).1)
          (quadDiv ((quadEquiv b).symm p_out).2 ((quadEquiv a).symm p_in).2) ≠ 0).card) ≤
      4 * max 1 (Finset.univ.sup fun j : Fin b =>
        (Finset.univ.filter fun i : Fin a => W j i ≠ 0).card)
    have h1 : 1 ≤ 4 * max 1 (Finset.univ.sup fun j : Fin b =>
        (Finset.univ.filter fun i : Fin a => W j i ≠ 0).card) := by
      have : 1 ≤ max 1 (Finset.univ.sup fun j : Fin b =>
          (Finset.univ.filter fun i : Fin a => W j i ≠ 0).card) := le_max_left _ _
      omega
    refine max_le h1 (Finset.sup_le fun p_out _ => ?_)
    refine (wsum_split_row_card_le W p_out).trans (Nat.mul_le_mul_left 4 ?_)
    refine le_trans ?_ (le_max_right 1 _)
    exact Finset.le_sup (f := fun j : Fin b =>
      (Finset.univ.filter fun i : Fin a => W j i ≠ 0).card)
      (Finset.mem_univ ((quadEquiv b).symm p_out).1)
  | @prod a =>
    cases a with
    | zero =>
      classical
      change max (max 1 0) (max 1 (Finset.univ.sup fun q : Fin 4 =>
        (Finset.univ.filter fun _ : Fin 1 =>
          (if q = 0 then (1 : ℝ) else 0) ≠ 0).card)) ≤ 4 * max 1 0
      have hsup : (Finset.univ.sup fun q : Fin 4 =>
          (Finset.univ.filter fun _ : Fin 1 =>
            (if q = 0 then (1 : ℝ) else 0) ≠ 0).card) ≤ 1 :=
        Finset.sup_le fun q _ => (Finset.card_le_univ _).trans (by simp)
      omega
    | succ k =>
      have h := complexProdTree_maxFanIn_le k
      have h1 : 1 ≤ max 1 (k + 1) := le_max_left _ _
      change (complexProdTree k).maxFanIn ≤ 4 * max 1 (k + 1)
      omega
  | seq _ _ ih₁ ih₂ =>
    change max _ _ ≤ 4 * max _ _
    omega
  | par _ _ ih₁ ih₂ =>
    rw [splitComplex, castCircuit_maxFanIn]
    change max _ _ ≤ 4 * max _ _
    omega
  | concat _ _ ih₁ ih₂ =>
    rw [splitComplex, castCircuit_maxFanIn]
    change max _ _ ≤ 4 * max _ _
    omega

lemma splitComplex_numSumRows_le {a b : ℕ} (c : ArithCircuit ℂ a b) :
    c.splitComplex.numSumRows ≤ 4 * c.numSumRows + 36 * c.numEdges + 4 * c.numGates := by
  induction c with
  | identity => exact Nat.zero_le _
  | @wsum a b W =>
    change 4 * b ≤ 4 * b + 36 * (wsum W).numEdges + 4 * 1
    omega
  | @prod a =>
    cases a with
    | zero =>
      change 0 + 4 ≤ 4 * 0 + 36 * 0 + 4 * 1
      omega
    | succ k =>
      change (complexProdTree k).numSumRows ≤ 4 * 0 + 36 * (k + 1) + 4 * 1
      rw [complexProdTree_numSumRows]
      omega
  | seq _ _ ih₁ ih₂ =>
    change _ + _ ≤ 4 * (_ + _) + 36 * (_ + _) + 4 * (_ + _)
    omega
  | par _ _ ih₁ ih₂ =>
    rw [splitComplex, castCircuit_numSumRows]
    change _ + _ ≤ 4 * (_ + _) + 36 * (_ + _) + 4 * (_ + _)
    omega
  | concat _ _ ih₁ ih₂ =>
    rw [splitComplex, castCircuit_numSumRows]
    change _ + _ ≤ 4 * (_ + _) + 36 * (_ + _) + 4 * (_ + _)
    omega

/-! ### Sparse Positive Perturbation & Continuity -/

/-- Sparse positive perturbation of a nonnegative real arithmetic circuit: on any `wsum` row
that lacks a strictly positive entry, set column `0` to `η`; leave all other entries unchanged.
This adds at most `1` edge per zero row while preserving `depth` and `maxFanIn`. -/
noncomputable def perturbPos (η : ℝ) : {a b : ℕ} → ArithCircuit ℝ a b → ArithCircuit ℝ a b
  | _, _, .identity => .identity
  | _, _, .wsum W =>
      .wsum fun j i => by
        classical
        exact if (∃ i', 0 < W j i') then W j i else if i.val = 0 then η else W j i
  | _, _, .prod => .prod
  | _, _, .seq c₁ c₂ => .seq (c₁.perturbPos η) (c₂.perturbPos η)
  | _, _, .par c₁ c₂ => .par (c₁.perturbPos η) (c₂.perturbPos η)
  | _, _, .concat c₁ c₂ => .concat (c₁.perturbPos η) (c₂.perturbPos η)

lemma perturbPos_isPositive {a b : ℕ} {c : ArithCircuit ℝ a b} (hc : c.IsNonneg)
    (hne : c.HasNonemptySumInputs) {η : ℝ} (hη : 0 < η) :
    (c.perturbPos η).IsPositive := by
  induction c with
  | identity => trivial
  | @wsum a b W =>
    classical
    refine ⟨fun j i => ?_, fun j => ?_⟩
    · dsimp only
      split_ifs
      · exact hc j i
      · exact hη.le
      · exact hc j i
    · by_cases hex : ∃ i', 0 < W j i'
      · rcases hex with ⟨i', hi'⟩
        have hex' : ∃ i', 0 < W j i' := ⟨i', hi'⟩
        exact ⟨i', by simp [hex', hi']⟩
      · have ha : 0 < a := by
          rcases hne with hb0 | ha
          · exact False.elim ((hb0 ▸ j).elim0)
          · exact ha
        exact ⟨⟨0, ha⟩, by simp [hex, hη]⟩
  | prod => trivial
  | seq _ _ ih₁ ih₂ => exact ⟨ih₁ hc.1 hne.1, ih₂ hc.2 hne.2⟩
  | par _ _ ih₁ ih₂ => exact ⟨ih₁ hc.1 hne.1, ih₂ hc.2 hne.2⟩
  | concat _ _ ih₁ ih₂ => exact ⟨ih₁ hc.1 hne.1, ih₂ hc.2 hne.2⟩

lemma perturbPos_depth {a b : ℕ} (c : ArithCircuit ℝ a b) (η : ℝ) :
    (c.perturbPos η).depth = c.depth := by
  induction c with
  | identity => rfl
  | wsum _ => rfl
  | prod => rfl
  | seq c₁ c₂ ih₁ ih₂ =>
    change (c₁.perturbPos η).depth + (c₂.perturbPos η).depth = c₁.depth + c₂.depth
    rw [ih₁, ih₂]
  | par c₁ c₂ ih₁ ih₂ =>
    change max (c₁.perturbPos η).depth (c₂.perturbPos η).depth = max c₁.depth c₂.depth
    rw [ih₁, ih₂]
  | concat c₁ c₂ ih₁ ih₂ =>
    change max (c₁.perturbPos η).depth (c₂.perturbPos η).depth = max c₁.depth c₂.depth
    rw [ih₁, ih₂]

private lemma perturbPos_row_card_le {a : ℕ} {w : Fin a → ℝ} (hw : ∀ i, 0 ≤ w i) (η : ℝ) :
    (Finset.univ.filter fun i : Fin a =>
      (if (∃ i', 0 < w i') then w i else if i.val = 0 then η else w i) ≠ 0).card ≤
    max 1 (Finset.univ.filter fun i : Fin a => w i ≠ 0).card := by
  classical
  by_cases hex : ∃ i', 0 < w i'
  · simp only [hex, ↓reduceIte]
    exact le_max_right 1 _
  · simp only [hex, ↓reduceIte]
    have hw0 : ∀ i, w i = 0 := fun i => by
      have hle : w i ≤ 0 := by
        by_contra hlt
        exact hex ⟨i, not_le.mp hlt⟩
      exact le_antisymm hle (hw i)
    have hsub : (Finset.univ.filter fun i : Fin a =>
        (if i.val = 0 then η else w i) ≠ 0) ⊆ Finset.univ.filter fun i : Fin a => i.val = 0 := by
      intro i hi
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢
      by_contra h0
      simp [h0, hw0 i] at hi
    have hcard : (Finset.univ.filter fun i : Fin a => i.val = 0).card ≤ 1 := by
      refine Finset.card_le_one.mpr fun i hi j hj => ?_
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi hj
      exact Fin.ext (hi.trans hj.symm)
    exact ((Finset.card_le_card hsub).trans hcard).trans (le_max_left 1 _)

lemma perturbPos_maxFanIn_le {a b : ℕ} {c : ArithCircuit ℝ a b} (hc : c.IsNonneg) (η : ℝ) :
    (c.perturbPos η).maxFanIn ≤ c.maxFanIn := by
  induction c with
  | identity => exact le_rfl
  | @wsum a b W =>
    classical
    change max 1 (Finset.univ.sup fun j : Fin b =>
      (Finset.univ.filter fun i : Fin a =>
        (if (∃ i', 0 < W j i') then W j i else if i.val = 0 then η else W j i) ≠ 0).card) ≤
      max 1 (Finset.univ.sup fun j : Fin b =>
        (Finset.univ.filter fun i : Fin a => W j i ≠ 0).card)
    refine max_le (le_max_left _ _) (Finset.sup_le fun j _ => ?_)
    refine (perturbPos_row_card_le (hc j) η).trans (max_le (le_max_left _ _) ?_)
    refine le_trans ?_ (le_max_right 1 _)
    exact Finset.le_sup (f := fun r : Fin b =>
      (Finset.univ.filter fun i : Fin a => W r i ≠ 0).card) (Finset.mem_univ j)
  | prod => exact le_rfl
  | seq _ _ ih₁ ih₂ => exact max_le_max (ih₁ hc.1) (ih₂ hc.2)
  | par _ _ ih₁ ih₂ => exact max_le_max (ih₁ hc.1) (ih₂ hc.2)
  | concat _ _ ih₁ ih₂ => exact max_le_max (ih₁ hc.1) (ih₂ hc.2)

lemma perturbPos_numEdges_le {a b : ℕ} {c : ArithCircuit ℝ a b} (hc : c.IsNonneg) (η : ℝ) :
    (c.perturbPos η).numEdges ≤ c.numEdges + c.numSumRows := by
  induction c with
  | identity => exact Nat.zero_le _
  | @wsum a b W =>
    classical
    change ∑ j : Fin b, (Finset.univ.filter fun i : Fin a =>
        (if (∃ i', 0 < W j i') then W j i else if i.val = 0 then η else W j i) ≠ 0).card ≤
      (∑ j : Fin b, (Finset.univ.filter fun i : Fin a => W j i ≠ 0).card) + b
    calc ∑ j : Fin b, _
        ≤ ∑ j : Fin b, ((Finset.univ.filter fun i : Fin a => W j i ≠ 0).card + 1) := by
          refine Finset.sum_le_sum fun j _ => ?_
          exact (perturbPos_row_card_le (hc j) η).trans (by omega)
      _ = (∑ j : Fin b, (Finset.univ.filter fun i : Fin a => W j i ≠ 0).card) + b := by
          rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
            smul_eq_mul, mul_one]
  | prod => exact Nat.le_add_right _ _
  | seq _ _ ih₁ ih₂ =>
    change _ + _ ≤ (_ + _) + (_ + _)
    have h1 := ih₁ hc.1
    have h2 := ih₂ hc.2
    omega
  | par _ _ ih₁ ih₂ =>
    change _ + _ ≤ (_ + _) + (_ + _)
    have h1 := ih₁ hc.1
    have h2 := ih₂ hc.2
    omega
  | concat _ _ ih₁ ih₂ =>
    change _ + _ ≤ (_ + _) + (_ + _)
    have h1 := ih₁ hc.1
    have h2 := ih₂ hc.2
    omega

/-- At `η = 0`, `perturbPos 0` leaves the evaluation of a nonnegative circuit unchanged. -/
lemma perturbPos_zero_eval {a b : ℕ} {c : ArithCircuit ℝ a b} (hc : c.IsNonneg)
    (x : Fin a → ℝ) : (c.perturbPos 0).eval x = c.eval x := by
  induction c with
  | identity => rfl
  | @wsum a b W =>
    classical
    funext j
    simp only [perturbPos, eval_wsum]
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases hex : ∃ i', 0 < W j i'
    · simp [hex]
    · have h0 : W j i = 0 := by
        have hle : W j i ≤ 0 := by
          by_contra hlt
          exact hex ⟨i, not_le.mp hlt⟩
        exact le_antisymm hle (hc j i)
      simp [hex, h0]
  | prod => rfl
  | seq _ _ ih₁ ih₂ =>
    simp only [perturbPos, eval_seq, ih₁ hc.1, ih₂ hc.2]
  | par _ _ ih₁ ih₂ =>
    simp only [perturbPos, eval_par, ih₁ hc.1, ih₂ hc.2]
  | concat _ _ ih₁ ih₂ =>
    simp only [perturbPos, eval_concat, ih₁ hc.1, ih₂ hc.2]

private lemma continuous_append_circuit {X : Type*} [TopologicalSpace X] {b c : ℕ}
    {f : X → Fin b → ℝ} {g : X → Fin c → ℝ} (hf : Continuous f) (hg : Continuous g) :
    Continuous fun t => Fin.append (f t) (g t) := by
  refine continuous_pi fun j => ?_
  refine Fin.addCases (fun i => ?_) (fun i => ?_) j
  · simp only [Fin.append_left]
    exact (continuous_apply i).comp hf
  · simp only [Fin.append_right]
    exact (continuous_apply i).comp hg

/-- Evaluating `c.perturbPos (η t)` at `g t` varies continuously with `t` whenever `η` and `g`
are continuous. -/
theorem continuous_eval_perturbPos {X : Type*} [TopologicalSpace X] {a b : ℕ}
    (c : ArithCircuit ℝ a b) {η : X → ℝ} {g : X → Fin a → ℝ}
    (hη : Continuous η) (hg : Continuous g) :
    Continuous fun t => (c.perturbPos (η t)).eval (g t) := by
  induction c with
  | identity => exact hg
  | @wsum a b W =>
    classical
    refine continuous_pi fun j => ?_
    simp only [perturbPos, eval_wsum]
    refine continuous_finsetSum Finset.univ fun i _ => ?_
    refine Continuous.mul ?_ ((continuous_apply i).comp hg)
    by_cases hex : ∃ i', 0 < W j i'
    · simp only [hex, ↓reduceIte]
      exact continuous_const
    · simp only [hex, ↓reduceIte]
      by_cases hi0 : i.val = 0
      · simp only [hi0, ↓reduceIte]
        exact hη
      · simp only [hi0, ↓reduceIte]
        exact continuous_const
  | prod =>
    refine continuous_pi fun _ => ?_
    simp only [perturbPos, eval_prod]
    exact continuous_finsetProd Finset.univ fun i _ => (continuous_apply i).comp hg
  | seq _ _ ih₁ ih₂ =>
    exact ih₂ (ih₁ hg)
  | par _ _ ih₁ ih₂ =>
    exact continuous_append_circuit
      (ih₁ (continuous_pi fun i => (continuous_apply _).comp hg))
      (ih₂ (continuous_pi fun i => (continuous_apply _).comp hg))
  | concat _ _ ih₁ ih₂ =>
    exact continuous_append_circuit (ih₁ hg) (ih₂ hg)

/-- As `η → 0⁺`, `(c.perturbPos η).eval (fun i => x i + η)` converges to `c.eval x`. -/
theorem eval_perturbPos_tendsto {a b : ℕ} {c : ArithCircuit ℝ a b} (hc : c.IsNonneg)
    (x : Fin a → ℝ) :
    Filter.Tendsto (fun η : ℝ => (c.perturbPos η).eval (fun i => x i + η))
      (nhdsWithin 0 (Set.Ioi 0)) (nhds (c.eval x)) := by
  have hcont : Continuous (fun η : ℝ => (c.perturbPos η).eval (fun i => x i + η)) :=
    continuous_eval_perturbPos c continuous_id
      (continuous_pi fun i => continuous_const.add continuous_id)
  have h0 : (c.perturbPos 0).eval (fun i => x i + 0) = c.eval x := by
    simp only [add_zero]
    exact perturbPos_zero_eval hc x
  have ht := hcont.continuousAt (x := (0 : ℝ))
  rw [ContinuousAt, h0] at ht
  exact ht.mono_left nhdsWithin_le_nhds

/-- **Uniform positive-perturbation approximation on any finite input domain.** For any
nonnegative circuit `c` with nonempty sum inputs, any finite set `S : Finset (Fin a → ℝ)`, and
any `δ > 0`, there exists `η > 0` such that `c.perturbPos η` is strictly positive and
approximates `c.eval x` within `δ` at every `x ∈ S` and output coordinate `j`. -/
theorem exists_perturbPos_approx_finset {a b : ℕ} {c : ArithCircuit ℝ a b}
    (hc : c.IsNonneg) (hne : c.HasNonemptySumInputs)
    (S : Finset (Fin a → ℝ)) {δ : ℝ} (hδ : 0 < δ) :
    ∃ η : ℝ, 0 < η ∧ (c.perturbPos η).IsPositive ∧
      ∀ x ∈ S, ∀ j : Fin b, |(c.perturbPos η).eval (fun i => x i + η) j - c.eval x j| ≤ δ := by
  have hpt : ∀ x : Fin a → ℝ, ∃ r : ℝ, 0 < r ∧
      ∀ η : ℝ, 0 < η → η < r →
        ‖(c.perturbPos η).eval (fun i => x i + η) - c.eval x‖ ≤ δ := by
    intro x
    have hcont : Continuous (fun η : ℝ => (c.perturbPos η).eval (fun i => x i + η)) :=
      continuous_eval_perturbPos c continuous_id
        (continuous_pi fun i => continuous_const.add continuous_id)
    have h0 : (c.perturbPos 0).eval (fun i => x i + 0) = c.eval x := by
      simp only [add_zero]
      exact perturbPos_zero_eval hc x
    have hball := Metric.continuousAt_iff.mp (hcont.continuousAt (x := (0 : ℝ))) δ hδ
    obtain ⟨r, hr, hball⟩ := hball
    refine ⟨r, hr, fun η hη0 hηr => ?_⟩
    have hdist := hball (show dist η 0 < r by
      rw [Real.dist_eq, sub_zero, abs_of_pos hη0]
      exact hηr)
    rw [h0, dist_eq_norm] at hdist
    exact hdist.le
  choose r hr_pos hr_bound using hpt
  by_cases hS : S.Nonempty
  · let rMin := S.inf' hS r
    have hrMin_pos : 0 < rMin := (Finset.lt_inf'_iff hS).mpr fun x _ => hr_pos x
    let η := rMin / 2
    have hη_pos : 0 < η := half_pos hrMin_pos
    refine ⟨η, hη_pos, perturbPos_isPositive hc hne hη_pos, fun x hx j => ?_⟩
    have hη_lt : η < r x := by
      have hle : rMin ≤ r x := Finset.inf'_le r hx
      dsimp only [η]
      linarith
    have hnorm := hr_bound x η hη_pos hη_lt
    simpa only [Pi.sub_apply, Real.norm_eq_abs] using
      (norm_le_pi_norm ((c.perturbPos η).eval (fun i => x i + η) - c.eval x) j).trans hnorm
  · rw [Finset.not_nonempty_iff_eq_empty] at hS
    refine ⟨1, one_pos, perturbPos_isPositive hc hne one_pos, fun x hx => ?_⟩
    simp [hS] at hx

end ArithCircuit

/-- **End-to-end 4-component softplus compilation of complex arithmetic circuits on any finite
domain.** Combines `splitComplex`, `perturbPos`, and Step 1 (`toSoftplusLayer`) to approximate
any complex arithmetic circuit `c : ArithCircuit ℂ a b` with nonempty sum inputs over a finite
domain `S` to arbitrary precision `δ > 0` by a native softplus `Layer (4 * a) (4 * b)`. -/
theorem complexAC_softplus_approx_finset {a b : ℕ} (c : ArithCircuit ℂ a b)
    (hne : c.HasNonemptySumInputs) (S : Finset (Fin a → ℂ)) {δ : ℝ} (hδ : 0 < δ) :
    ∃ (η : ℝ) (net : Layer (4 * a) (4 * b)),
      0 < η ∧
      net.IsSoftplus ∧
      net.depth ≤ 3 * c.depth * (Nat.clog 2 c.maxFanIn + 1) * Nat.clog 2 (4 * c.maxFanIn) ∧
      net.numNeurons ≤ 116 * c.numEdges + 4 * c.numSumRows + 5 * c.numGates ∧
      ∀ z ∈ S, ∀ j : Fin b,
        ‖decodeComplex (fun p =>
            Real.exp (net.eval (fun q => Real.log (encodeComplex z q + η)) p)) j -
          c.eval z j‖ ≤ δ := by
  classical
  let cR := c.splitComplex
  have hcR_nn : cR.IsNonneg := c.splitComplex_isNonneg
  have hcR_ne : cR.HasNonemptySumInputs := c.splitComplex_hasNonemptySumInputs hne
  let S_R : Finset (Fin (4 * a) → ℝ) := S.image encodeComplex
  have hδ4 : 0 < δ / 4 := by linarith
  obtain ⟨η, hη_pos, hcP_pos, happrox⟩ :=
    ArithCircuit.exists_perturbPos_approx_finset hcR_nn hcR_ne S_R hδ4
  let net := (cR.perturbPos η).toSoftplusLayer hcP_pos
  refine ⟨η, net, hη_pos, (cR.perturbPos η).toSoftplusLayer_isSoftplus hcP_pos, ?_, ?_, ?_⟩
  · have hdepth := (cR.perturbPos η).toSoftplusLayer_depth_le hcP_pos
    rw [ArithCircuit.perturbPos_depth] at hdepth
    have hF1 := ArithCircuit.perturbPos_maxFanIn_le hcR_nn η
    have hF2 := c.splitComplex_maxFanIn_le
    have hD := c.splitComplex_depth_le
    exact hdepth.trans (Nat.mul_le_mul hD (Nat.clog_mono_right 2 (hF1.trans hF2)))
  · have hN := (cR.perturbPos η).toSoftplusLayer_numNeurons_le hcP_pos
    have hE1 := ArithCircuit.perturbPos_numEdges_le hcR_nn η
    have hE2 := c.splitComplex_numEdges_le
    have hR := c.splitComplex_numSumRows_le
    dsimp only [net, cR] at hN hE1 ⊢
    omega
  · intro z hz j
    have hpos_in : ∀ q : Fin (4 * a), 0 < encodeComplex z q + η := fun q =>
      add_pos_of_nonneg_of_pos (encodeComplex_nonneg z q) hη_pos
    have hexp : ∀ p : Fin (4 * b),
        Real.exp (net.eval (fun q => Real.log (encodeComplex z q + η)) p) =
          (cR.perturbPos η).eval (fun q => encodeComplex z q + η) p := fun p => by
      rw [ArithCircuit.toSoftplusLayer_eval_log _ hcP_pos hpos_in p,
        Real.exp_log (ArithCircuit.eval_pos_of_isPositive hcP_pos hpos_in p)]
    simp_rw [hexp]
    have hrec : c.eval z j = decodeComplex (cR.eval (encodeComplex z)) j := by
      rw [ArithCircuit.splitComplex_eval, decodeComplex_encodeComplex]
    rw [hrec]
    have hzR : encodeComplex z ∈ S_R := Finset.mem_image_of_mem encodeComplex hz
    have hcoord : ∀ r : Fin 4,
        |(cR.perturbPos η).eval (fun q => encodeComplex z q + η) (quadIdx j r) -
          cR.eval (encodeComplex z) (quadIdx j r)| ≤ δ / 4 :=
      fun r => happrox (encodeComplex z) hzR (quadIdx j r)
    set u := fun r : Fin 4 =>
      (cR.perturbPos η).eval (fun q => encodeComplex z q + η) (quadIdx j r)
    set v := fun r : Fin 4 => cR.eval (encodeComplex z) (quadIdx j r)
    have hre : |(decodeQuad u - decodeQuad v).re| ≤ δ / 2 := by
      have hsub : (decodeQuad u - decodeQuad v).re = (u 0 - v 0) - (u 1 - v 1) := by
        simp only [decodeQuad, Complex.sub_re]; ring
      rw [hsub]
      calc |(u 0 - v 0) - (u 1 - v 1)|
          ≤ |u 0 - v 0| + |u 1 - v 1| := abs_sub _ _
        _ ≤ δ / 4 + δ / 4 := add_le_add (hcoord 0) (hcoord 1)
        _ = δ / 2 := by ring
    have him : |(decodeQuad u - decodeQuad v).im| ≤ δ / 2 := by
      have hsub : (decodeQuad u - decodeQuad v).im = (u 2 - v 2) - (u 3 - v 3) := by
        simp only [decodeQuad, Complex.sub_im]; ring
      rw [hsub]
      calc |(u 2 - v 2) - (u 3 - v 3)|
          ≤ |u 2 - v 2| + |u 3 - v 3| := abs_sub _ _
        _ ≤ δ / 4 + δ / 4 := add_le_add (hcoord 2) (hcoord 3)
        _ = δ / 2 := by ring
    calc ‖decodeQuad u - decodeQuad v‖
        ≤ |(decodeQuad u - decodeQuad v).re| + |(decodeQuad u - decodeQuad v).im| :=
          Complex.norm_le_abs_re_add_abs_im _
      _ ≤ δ / 2 + δ / 2 := add_le_add hre him
      _ = δ := by ring

end NTC

end RigorousNN
