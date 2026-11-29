/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.OptimalRecovery

/-!
# Parallel multiplication by a single ReLU layer

A common scalar square approximant and the polarization identity approximate
every product of two input vectors in parallel, with an explicit width.
-/

namespace RigorousNN.FNN

open scoped BigOperators
noncomputable section

/-- A real linear map on coordinate vectors as an affine layer with zero bias. -/
def AffineParams.fromLinear {a b : ℕ} (f : (Fin a → ℝ) →ₗ[ℝ] (Fin b → ℝ)) : AffineParams a b :=
  ⟨f.toMatrix', fun _ => 0⟩

theorem AffineParams.eval_fromLinear {a b : ℕ} (f : (Fin a → ℝ) →ₗ[ℝ] (Fin b → ℝ))
    (x : Fin a → ℝ) : (AffineParams.fromLinear f).eval x = f x := by
  ext i
  simpa [fromLinear, AffineParams.eval_eq, Matrix.mulVec, dotProduct] using
    congrFun (f.toMatrix'_mulVec x) i

/-- Apply the same scalar single-hidden-layer network independently to each
coordinate, with no connections between coordinates. -/
private def scalarBank {h : ℕ} (w : Fin h → Fin 1 → ℝ) (b c : Fin h → ℝ) (K : ℕ) :
    IndexedMLP K K 1 :=
  let input : AffineParams K (K * h) :=
    ⟨fun j k => if k = (finProdFinEquiv.symm j).1 then
      w (finProdFinEquiv.symm j).2 0 else 0,
      fun j => b (finProdFinEquiv.symm j).2⟩
  let readout : AffineParams (K * h) K :=
    ⟨fun i j => if (finProdFinEquiv.symm j).1 = i then
      c (finProdFinEquiv.symm j).2 else 0,
      fun _ => 0⟩
  .cons input (.affine readout)

private lemma eval_scalarBank {h K : ℕ} (w : Fin h → Fin 1 → ℝ) (b c : Fin h → ℝ) (x : Fin K → ℝ) :
    (scalarBank w b c K).eval relu x = fun i =>
      (NN.Layer.shallowScalar relu w b c).eval (fun _ => x i) 0 := by
  ext i
  simp only [scalarBank, IndexedMLP.eval_affine, IndexedMLP.eval_cons, AffineParams.eval_eq,
    ite_mul, zero_mul,
    Finset.sum_ite_eq', Finset.mem_univ, ite_true, add_zero]
  rw [← finProdFinEquiv.sum_comp]
  simp only [Fintype.sum_prod_type, Equiv.symm_apply_apply, NN.Layer.shallowScalar_eval,
    Fin.sum_univ_one]
  simp

namespace OuterProduct

def pairForms (p q : ℕ) : AffineParams (p + q) ((p * q) + (p * q)) where
  weights := Fin.append
    (fun k => Fin.append (fun i => if i = (finProdFinEquiv.symm k).1 then 1 else 0)
      (fun j => if j = (finProdFinEquiv.symm k).2 then 1 else 0))
    (fun k => Fin.append (fun i => if i = (finProdFinEquiv.symm k).1 then 1 else 0)
      (fun j => if j = (finProdFinEquiv.symm k).2 then -1 else 0))
  biases := fun _ => 0

lemma eval_pairForms {p q : ℕ} (x : Fin p → ℝ) (y : Fin q → ℝ) :
    (pairForms p q).eval (Fin.append x y) = Fin.append
      (fun k => x (finProdFinEquiv.symm k).1 + y (finProdFinEquiv.symm k).2)
      (fun k => x (finProdFinEquiv.symm k).1 - y (finProdFinEquiv.symm k).2) := by
  ext i
  refine Fin.addCases (fun _ => ?_) (fun _ => ?_) i <;>
    simp only [pairForms, AffineParams.eval_eq, Fin.sum_univ_add, Fin.append_left, Fin.append_right,
      ite_mul, one_mul, zero_mul, neg_one_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true,
      add_zero, sub_eq_add_neg]

def polarize (m : ℕ) : AffineParams (m + m) m where
  weights := fun k => Fin.append (fun i => if i = k then 1 / 4 else 0)
    (fun j => if j = k then -(1 / 4) else 0)
  biases := fun _ => 0

lemma eval_polarize {m : ℕ} (x y : Fin m → ℝ) :
    (polarize m).eval (Fin.append x y) = fun i => (x i - y i) / 4 := by
  ext i
  simp only [polarize, AffineParams.eval_eq, Fin.sum_univ_add, Fin.append_left, Fin.append_right,
    ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true, add_zero]
  ring

lemma map_halves {a b : ℕ} (f : ℝ → ℝ) (x : Fin a → ℝ) (y : Fin b → ℝ) :
    (fun j => f (Fin.append x y j)) = Fin.append (fun i => f (x i)) (fun j => f (y j)) := by
  ext i
  refine Fin.addCases (fun _ => ?_) (fun _ => ?_) i <;> simp

end OuterProduct

open OuterProduct

/-- On the product of two unit cubes one ordinary hidden layer computes all
pairwise products with coordinate error at most 8/N. The explicit width is
twice the number of pairs times the scalar spline width. -/
theorem exists_relu_outer_product (p q N : ℕ) (hN : 1 ≤ N) :
    ∃ P : IndexedMLP (p + q) (p * q) 1, P.hiddenUnits = 2 * p * q * (N + 2) ∧
      ∀ x y, (∀ i, |x i| ≤ 1) → (∀ j, |y j| ≤ 1) → ∀ i j,
        |P.eval relu (Fin.append x y) (finProdFinEquiv (i, j)) - x i * y j| ≤ 8 / (N : ℝ) := by
  have hN' : 0 < (N : ℝ) := Nat.cast_pos.mpr hN
  have hm (x : ℝ) (hx : x ∈ Set.Icc (-2 : ℝ) 2) (y : ℝ) (hy : y ∈ Set.Icc (-2 : ℝ) 2)
      (hxy : |x - y| ≤ (2 - -2) / (N : ℝ)) : |x ^ 2 - y ^ 2| ≤ 16 / (N : ℝ) := by
    rw [sq_sub_sq, abs_mul]
    have hsum : |x + y| ≤ 4 := abs_le.mpr ⟨by linarith [hx.1, hy.1], by linarith [hx.2, hy.2]⟩
    calc |x + y| * |x - y| ≤ 4 * ((2 - -2) / (N : ℝ)) :=
           mul_le_mul hsum hxy (abs_nonneg _) (by norm_num)
         _ = _ := by ring
  obtain ⟨w, b, c, hs⟩ := relu_oneDim_quantitative_rate (by norm_num : (-2 : ℝ) < 2)
    (fun x : ℝ => x ^ 2) hN hm
  let K := p * q + p * q
  let F := ((IndexedMLP.affine (polarize (p * q))).comp (scalarBank w b c K)).comp
    (IndexedMLP.affine (pairForms p q))
  refine ⟨F, ?_, fun x y hx hy i j => ?_⟩
  · simp [F, K, IndexedMLP.hiddenUnits_comp, IndexedMLP.hiddenUnits, scalarBank]
    ring
  · simp only [F, IndexedMLP.eval_comp, IndexedMLP.eval_affine, eval_pairForms, eval_scalarBank]
    rw [map_halves (fun a => (NN.Layer.shallowScalar relu w b c).eval (fun _ => a) 0),
      eval_polarize]
    simp only [Equiv.symm_apply_apply]
    have hi := abs_le.mp (hx i)
    have hj := abs_le.mp (hy j)
    have hp := abs_le.mp (hs (x i + y j) ⟨by linarith, by linarith⟩)
    have hm := abs_le.mp (hs (x i - y j) ⟨by linarith, by linarith⟩)
    simp only [div_eq_mul_inv] at hp hm ⊢
    exact abs_le.mpr ⟨by nlinarith [hp.2, hm.1], by nlinarith [hp.1, hm.2]⟩

/-- Append an affine readout without changing depth or hidden-unit count. -/
theorem IndexedMLP.exists_readout {a b c L : ℕ} (P : IndexedMLP a b L) (A : AffineParams b c) :
    ∃ Q : IndexedMLP a c L, Q.hiddenUnits = P.hiddenUnits ∧
      ∀ x, Q.eval relu x = A.eval (P.eval relu x) := by
  suffices ∃ Q : IndexedMLP a c (0 + L), Q.hiddenUnits = P.hiddenUnits ∧
      ∀ x, Q.eval relu x = A.eval (P.eval relu x) by rwa [Nat.zero_add] at this
  exact ⟨(IndexedMLP.affine A).comp P,
    by simp [IndexedMLP.hiddenUnits_comp, IndexedMLP.hiddenUnits],
    fun x => IndexedMLP.eval_comp ..⟩


end
end RigorousNN.FNN
