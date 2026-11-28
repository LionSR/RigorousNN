/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import QICLean.Kraus.Word
import TNLean.MPS.Tensor.Defs
import RigorousNN.RBM.Defs

/-!
# String-Bond States and exact inclusion of RBMs

Following Glasser, Pancotti, August, Rodríguez, and Cirac (PRX 2018,
`arXiv:1710.04045`), this file defines String-Bond States (SBS) directly over
`QICLean.Kraus.Word` (`Kraus.evalWord`) and links them to `TNLean.MPS.Tensor.Defs`
(`MPTensor.mpv`), then proves that every fully connected spin RBM with `m` hidden
units on `n ≥ 1` spins is realized identically as a bond-dimension-2 String-Bond
State using diagonal `2 × 2` matrices.
-/

open scoped BigOperators

namespace RigorousNN
namespace SBS

open RigorousNN.RBM

/-- A single ordered string in a String-Bond State on `n` sites of local
dimension `d`, with length `len`, bond dimension `bondDim`, site list
`sites : Fin len → Fin n`, and site-dependent matrices `tensor`. -/
structure BondString (n d : ℕ) where
  len : ℕ
  bondDim : ℕ
  sites : Fin len → Fin n
  tensor : Fin len → Fin d → Matrix (Fin bondDim) (Fin bondDim) ℂ

/-- Evaluate a single string on a physical configuration `v` via `Kraus.evalWord`
and matrix trace. -/
noncomputable def BondString.eval {n d : ℕ} (str : BondString n d)
    (v : Fin n → Fin d) : ℂ :=
  Matrix.trace
    (Kraus.evalWord (fun p : Fin str.len × Fin d => str.tensor p.1 p.2)
      (List.ofFn fun k : Fin str.len => (k, v (str.sites k))))

/-- A String-Bond State (SBS) on `n` sites of local dimension `d` with `M` strings. -/
structure StringBondState (n d M : ℕ) where
  strings : Fin M → BondString n d

/-- Amplitude of a String-Bond State: product of its `M` string traces. -/
noncomputable def StringBondState.eval {n d M : ℕ} (sbs : StringBondState n d M)
    (v : Fin n → Fin d) : ℂ :=
  ∏ r : Fin M, (sbs.strings r).eval v

private lemma evalWord_comp_snd {α β : Type*} {D : ℕ}
    (K : β → Matrix (Fin D) (Fin D) ℂ) :
    ∀ w : List (α × β),
      Kraus.evalWord (fun p : α × β => K p.2) w = Kraus.evalWord K (w.map Prod.snd)
  | [] => rfl
  | p :: w => by
    simp [Kraus.evalWord, evalWord_comp_snd K w]

/-- Embed any translation-invariant `TNLean.MPSTensor d D` as a single-string
String-Bond State of length `n` and bond dimension `D`. -/
def StringBondState.ofMPSTensor {n d D : ℕ} (A : MPSTensor d D) : StringBondState n d 1 where
  strings := fun _ =>
    { len := n
      bondDim := D
      sites := id
      tensor := fun _ s => A s }

/-- Exact bridge between `StringBondState.eval` and `MPTensor.mpv` in `TNLean`. -/
theorem StringBondState.ofMPSTensor_eval {n d D : ℕ} (A : MPSTensor d D)
    (v : Fin n → Fin d) :
    (StringBondState.ofMPSTensor A).eval v = MPTensor.mpv A v := by
  unfold StringBondState.eval BondString.eval MPTensor.mpv StringBondState.ofMPSTensor
  simp only [Fin.prod_univ_one, id_eq]
  rw [evalWord_comp_snd]
  congr 2
  rw [List.map_ofFn]
  rfl

/-- Evaluating a word of diagonal matrices yields the diagonal matrix of products. -/
lemma evalWord_diagonal {ι : Type*} {D : ℕ} (f : ι → Fin D → ℂ) :
    ∀ w : List ι,
      Kraus.evalWord (fun i => Matrix.diagonal (f i)) w =
        Matrix.diagonal (fun a => (w.map fun i => f i a).prod)
  | [] => by simp [Kraus.evalWord, Matrix.diagonal_one]
  | i :: w => by
    simp only [Kraus.evalWord, evalWord_diagonal f w, Matrix.diagonal_mul_diagonal,
      List.map_cons, List.prod_cons]

/-- Trace of a diagonal `BondString` equals the sum over virtual indices `a : Fin D`
of the products of the `a`-th diagonal entries along the string. -/
lemma BondString.eval_diagonal {n d len D : ℕ} (sites : Fin len → Fin n)
    (diag : Fin len → Fin d → Fin D → ℂ) (v : Fin n → Fin d) :
    BondString.eval
      { len := len
        bondDim := D
        sites := sites
        tensor := fun k s => Matrix.diagonal (diag k s) } v =
      ∑ a : Fin D, ∏ k : Fin len, diag k (v (sites k)) a := by
  unfold BondString.eval
  dsimp only
  rw [evalWord_diagonal (f := fun p : Fin len × Fin d => diag p.1 p.2), Matrix.trace_diagonal]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [List.map_ofFn]
  exact List.prod_ofFn

private lemma sum_ite_val_zero {n : ℕ} (hn : 1 ≤ n) (c : ℂ) :
    (∑ k : Fin n, if k.val = 0 then c else 0) = c := by
  have hk0 : (⟨0, by omega⟩ : Fin n) ∈ (Finset.univ : Finset (Fin n)) := Finset.mem_univ _
  rw [Finset.sum_eq_single (⟨0, by omega⟩ : Fin n)]
  · simp
  · intro k _ hne
    have hv : k.val ≠ 0 := fun h => hne (Fin.ext h)
    simp [hv]
  · intro h; exact absurd hk0 h

/-- **Fully connected RBMs are bond-dimension-2 String-Bond States** (Glasser et al. 2018):
for `n ≥ 1` and `m ≥ 1`, every spin RBM on `n` qubits with `m` hidden units is
realized identically as a String-Bond State with `m` full-lattice strings of
bond dimension `2` using diagonal `2 × 2` matrices. -/
theorem rbm_is_sbs_bondDim_two {n m : ℕ} (hn : 1 ≤ n) (hm : 1 ≤ m)
    (rbm : SpinRBM n m) :
    ∃ sbs : StringBondState n 2 m,
      (∀ j : Fin m, (sbs.strings j).len = n) ∧
      (∀ j : Fin m, (sbs.strings j).bondDim = 2) ∧
      (∀ j : Fin m, ∀ k s a b, a ≠ b → (sbs.strings j).tensor k s a b = 0) ∧
      ∀ v : Fin n → Fin 2, sbs.eval v = rbm.eval v := by
  let diagEntry : Fin m → Fin n → Fin 2 → Fin 2 → ℂ := fun j k s a =>
    let pref : ℂ :=
      (if j.val = 0 ∧ k.val = 0 then rbm.scale else 0) +
      (if j.val = 0 then rbm.visBias k * spinVal s else 0)
    let hid : ℂ :=
      (if k.val = 0 then rbm.hidBias j else 0) + rbm.weights j k * spinVal s
    Complex.exp (pref + spinVal a * hid)
  let sbs : StringBondState n 2 m :=
    { strings := fun j =>
        { len := n
          bondDim := 2
          sites := id
          tensor := fun k s => Matrix.diagonal (diagEntry j k s) } }
  refine ⟨sbs, fun _ => rfl, fun _ => rfl, ?_, fun v => ?_⟩
  · intro j k s a b hab
    exact Matrix.diagonal_apply_ne _ hab
  · rw [SpinRBM.eval_eq_prod]
    unfold StringBondState.eval
    have hstr : ∀ j : Fin m,
        (sbs.strings j).eval v =
          (if j.val = 0 then Complex.exp (rbm.scale + ∑ k : Fin n, rbm.visBias k * spinVal (v k))
            else 1) * (2 * Complex.cosh (rbm.theta v j)) := by
      intro j
      change BondString.eval
        { len := n, bondDim := 2, sites := id,
          tensor := fun k s => Matrix.diagonal (diagEntry j k s) } v = _
      rw [BondString.eval_diagonal]
      have hprod_a : ∀ a : Fin 2,
          (∏ k : Fin n, diagEntry j k (v k) a) =
            (if j.val = 0 then
              Complex.exp (rbm.scale + ∑ k : Fin n, rbm.visBias k * spinVal (v k))
            else 1) * Complex.exp (spinVal a * rbm.theta v j) := by
        intro a
        dsimp only [diagEntry]
        rw [← Complex.exp_sum]
        have hexp_eq :
            (∑ k : Fin n,
              (((if j.val = 0 ∧ k.val = 0 then rbm.scale else 0) +
                (if j.val = 0 then rbm.visBias k * spinVal (v k) else 0)) +
              spinVal a * ((if k.val = 0 then rbm.hidBias j else 0) +
                rbm.weights j k * spinVal (v k)))) =
            (if j.val = 0 then rbm.scale + ∑ k : Fin n, rbm.visBias k * spinVal (v k) else 0) +
            spinVal a * rbm.theta v j := by
          rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
            Finset.sum_add_distrib, sum_ite_val_zero hn (rbm.hidBias j)]
          unfold SpinRBM.theta
          by_cases hj : j.val = 0
          · simp only [hj, true_and, ↓reduceIte, sum_ite_val_zero hn rbm.scale]
          · simp only [hj, false_and, ↓reduceIte, Finset.sum_const_zero, add_zero]
        rw [hexp_eq, Complex.exp_add]
        split_ifs <;> simp
      simp_rw [id_eq, hprod_a, Fin.sum_univ_two, spinVal_zero, spinVal_one, neg_one_mul, one_mul]
      rw [← mul_add, Complex.cosh]
      ring
    simp_rw [hstr, Finset.prod_mul_distrib]
    congr 1
    have hj0 : (⟨0, by omega⟩ : Fin m) ∈ (Finset.univ : Finset (Fin m)) := Finset.mem_univ _
    rw [Finset.prod_eq_single (⟨0, by omega⟩ : Fin m)]
    · simp
    · intro j _ hne
      have hv : j.val ≠ 0 := fun h => hne (Fin.ext h)
      simp [hv]
    · intro h; exact absurd hj0 h

/-- General version of `rbm_is_sbs_bondDim_two` valid for arbitrary `m : ℕ`
(including `m = 0`), placing the global scale and visible biases on one extra
bond-dimension-`1` string alongside `m` bond-dimension-`2` strings. -/
theorem rbm_is_sbs_bondDim_le_two {n m : ℕ} (hn : 1 ≤ n) (rbm : SpinRBM n m) :
    ∃ sbs : StringBondState n 2 (m + 1),
      (∀ r : Fin (m + 1), (sbs.strings r).len = n) ∧
      (∀ r : Fin (m + 1), (sbs.strings r).bondDim ≤ 2) ∧
      ∀ v : Fin n → Fin 2, sbs.eval v = rbm.eval v := by
  let visStr : BondString n 2 :=
    { len := n
      bondDim := 1
      sites := id
      tensor := fun k s =>
        Matrix.diagonal fun _ : Fin 1 =>
          Complex.exp ((if k.val = 0 then rbm.scale else 0) + rbm.visBias k * spinVal s) }
  let hidStr : Fin m → BondString n 2 := fun j =>
    { len := n
      bondDim := 2
      sites := id
      tensor := fun k s =>
        Matrix.diagonal fun a : Fin 2 =>
          Complex.exp
            (spinVal a * ((if k.val = 0 then rbm.hidBias j else 0) +
              rbm.weights j k * spinVal s)) }
  let sbs : StringBondState n 2 (m + 1) :=
    { strings := Fin.lastCases visStr hidStr }
  refine ⟨sbs, ?_, ?_, fun v => ?_⟩
  · intro r
    refine Fin.lastCases (by simp [sbs, visStr]) (fun j => by simp [sbs, hidStr]) r
  · intro r
    refine Fin.lastCases (by norm_num [sbs, visStr]) (fun _ => by norm_num [sbs, hidStr]) r
  · rw [SpinRBM.eval_eq_prod]
    unfold StringBondState.eval
    rw [Fin.prod_univ_castSucc]
    have hvis : (sbs.strings (Fin.last m)).eval v =
        Complex.exp (rbm.scale + ∑ k : Fin n, rbm.visBias k * spinVal (v k)) := by
      rw [show sbs.strings (Fin.last m) = visStr by simp [sbs]]
      rw [BondString.eval_diagonal]
      simp only [Fin.sum_univ_one, id_eq, ← Complex.exp_sum, Finset.sum_add_distrib,
        sum_ite_val_zero hn rbm.scale]
    have hhid : (∏ j : Fin m, (sbs.strings j.castSucc).eval v) =
        ∏ j : Fin m, (2 * Complex.cosh (rbm.theta v j)) := by
      refine Finset.prod_congr rfl fun j _ => ?_
      rw [show sbs.strings j.castSucc = hidStr j by simp [sbs]]
      rw [BondString.eval_diagonal]
      simp only [id_eq, ← Complex.exp_sum, ← Finset.mul_sum, Finset.sum_add_distrib,
        sum_ite_val_zero hn (rbm.hidBias j)]
      rw [Fin.sum_univ_two]
      simp only [spinVal_zero, spinVal_one, neg_one_mul, one_mul, SpinRBM.theta, Complex.cosh]
      ring
    rw [hvis, hhid, mul_comm]

end SBS
end RigorousNN
