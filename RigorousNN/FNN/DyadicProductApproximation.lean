/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.ProductApproximation

/-!
# Exponentially accurate outer products with ReLU tent maps

Each refinement folds the unit interval once and reduces the square error
by a factor of four. All products share the same refinement depth.
-/

namespace RigorousNN.FNN

open OuterProduct
open scoped BigOperators
noncomputable section

private def diagAffine (K : ℕ) (a b : ℝ) : AffineParams K K :=
  ⟨fun i j => if j = i then a else 0, fun _ => b⟩

private lemma eval_diag {K : ℕ} (a b : ℝ) (x : Fin K → ℝ) :
    (diagAffine K a b).eval x = fun i => a * x i + b := by
  ext i; simp [diagAffine, AffineParams.eval_eq, ite_mul]

private def pile {a b c : ℕ} (P : AffineParams a b) (Q : AffineParams a c) :
    AffineParams a (b + c) :=
  ⟨Fin.append P.weights Q.weights, Fin.append P.biases Q.biases⟩

private lemma eval_pile {a b c : ℕ} (P : AffineParams a b) (Q : AffineParams a c) (x : Fin a → ℝ) :
    (pile P Q).eval x = Fin.append (P.eval x) (Q.eval x) := by
  ext i; refine Fin.addCases (fun _ => ?_) (fun _ => ?_) i <;>
    simp only [pile, AffineParams.eval_eq, Fin.append_left, Fin.append_right]

/-- The triangular fold maps [0,1] to itself. -/
private def tent (x : ℝ) := 2 * x - 4 * relu (x - 1 / 2)

private lemma tent_spec (x : ℝ) (hx : 0 ≤ x ∧ x ≤ 1) :
    (0 ≤ tent x ∧ tent x ≤ 1) ∧
      tent x * (1 - tent x) = 4 * x * (1 - x) - tent x := by
  rcases le_total x (1 / 2) with h | h
  · rw [tent, show relu (x - 1 / 2) = 0 from max_eq_right (by linarith)]
    exact ⟨⟨by linarith, by linarith⟩, by ring⟩
  · rw [tent, show relu (x - 1 / 2) = _ from max_eq_left (by linarith)]
    exact ⟨⟨by linarith, by linarith⟩, by ring⟩

private def tentRead (K : ℕ) (a : ℝ) : AffineParams (K + (K + K)) (K + K) where
  weights := Fin.append
    (fun i => Fin.append (fun j => if i = j then 1 else 0)
      (Fin.append (fun j => if i = j then -(2 * a) else 0) (fun j => if i = j then 4 * a else 0)))
    (fun i => Fin.append (fun _ => 0)
      (Fin.append (fun j => if i = j then 2 else 0) (fun j => if i = j then -4 else 0)))
  biases := fun _ => 0

private def tentLayer (K : ℕ) (a : ℝ) : IndexedMLP (K + K) (K + K) 1 :=
  .cons ((diagAffine K 1 0).block (pile (diagAffine K 1 0) (diagAffine K 1 (-(1 / 2)))))
    (.affine (tentRead K a))

private lemma eval_tentLayer {K : ℕ} (a : ℝ) (s t : Fin K → ℝ)
    (hs : ∀ i, 0 ≤ s i) (ht : ∀ i, 0 ≤ t i) :
    (tentLayer K a).eval relu (Fin.append s t) =
      Fin.append (fun i => s i - a * tent (t i)) (fun i => tent (t i)) := by
  simp only [tentLayer, IndexedMLP.eval_affine, IndexedMLP.eval_cons, AffineParams.eval_block,
    eval_pile, eval_diag, map_halves,
    one_mul, add_zero]
  ext i
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i <;>
    simp only [tentRead, AffineParams.eval_eq, Fin.sum_univ_add, Fin.append_left, Fin.append_right,
      ite_mul, one_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true, zero_add, add_zero,
      Finset.sum_const_zero, tent, sub_eq_add_neg] <;>
    rw [show relu (t _) = _ from max_eq_left (ht _)] <;>
    first | (rw [show relu (s _) = _ from max_eq_left (hs _)]; ring) | ring

private def mesh (k : ℕ) : ℝ := (1 / 4 : ℝ) ^ k

private lemma mesh_step (k : ℕ) : mesh (k + 1) = mesh k / 4 := by
  simp [mesh, pow_succ, div_eq_mul_inv]

/-- After k folds, the square residual is exactly 16·4⁻ᵏ·t(1−t). -/
private theorem squareBank (K k : ℕ) :
    ∃ P : IndexedMLP K (K + K) k, P.hiddenUnits = 3 * K * k ∧ ∀ x, (∀ i, |x i| ≤ 2) →
      ∃ s t : Fin K → ℝ, P.eval relu x = Fin.append s t ∧ ∀ i,
        (0 ≤ t i ∧ t i ≤ 1) ∧ s i = (x i) ^ 2 + 16 * mesh k * t i * (1 - t i) := by
  induction k with
  | zero =>
    refine ⟨.affine (pile (diagAffine K 0 4) (diagAffine K (1 / 4) (1 / 2))),
      by simp [IndexedMLP.hiddenUnits],
      fun x hx => ⟨fun _ => 4, fun i => 1 / 4 * x i + 1 / 2, ?_, fun i => ?_⟩⟩
    · simp only [IndexedMLP.eval_affine, eval_pile, eval_diag, zero_mul, zero_add]
    · have hi := abs_le.mp (hx i)
      exact ⟨⟨by linarith, by linarith⟩, by simp [mesh]; ring⟩
  | succ k ih =>
    obtain ⟨Q, hQ, h⟩ := ih
    suffices ∃ P : IndexedMLP K (K + K) (1 + k), P.hiddenUnits = 3 * K * (k + 1) ∧
        ∀ x, (∀ i, |x i| ≤ 2) →
        ∃ s t : Fin K → ℝ, P.eval relu x = Fin.append s t ∧ ∀ i,
          (0 ≤ t i ∧ t i ≤ 1) ∧ s i = (x i) ^ 2 + 16 * mesh (k + 1) * t i * (1 - t i) by
      rwa [Nat.add_comm 1 k] at this
    refine ⟨(tentLayer K (16 * mesh (k + 1))).comp Q, ?_, fun x hx => ?_⟩
    · simp only [IndexedMLP.hiddenUnits_comp, tentLayer, IndexedMLP.hiddenUnits, hQ]; ring
    · obtain ⟨s, t, he, hi⟩ := h x hx
      have hs (i) : 0 ≤ s i := by
        rw [(hi i).2]
        have hm : 0 ≤ mesh k := by unfold mesh; positivity
        positivity [(hi i).1.1, sub_nonneg.mpr (hi i).1.2]
      refine ⟨fun i => s i - 16 * mesh (k + 1) * tent (t i), fun i => tent (t i),
        (IndexedMLP.eval_comp ..).trans ?_, fun i => ⟨(tent_spec _ (hi i).1).1, ?_⟩⟩
      · rw [he, eval_tentLayer _ _ _ hs (fun i => (hi i).1.1)]
      · dsimp only
        rw [(hi i).2, mesh_step]
        have hh := congrArg (fun z : ℝ => 4 * mesh k * z) (tent_spec _ (hi i).1).2
        nlinarith only [hh]

/-- Deep tent-map square approximation computes every pairwise real product
with exponentially decreasing error in the number of hidden layers. -/
theorem exists_deep_relu_outer_product (p q k : ℕ) :
    ∃ P : IndexedMLP (p + q) (p * q) k, P.hiddenUnits = 6 * p * q * k ∧
      ∀ x y, (∀ i, |x i| ≤ 1) → (∀ j, |y j| ≤ 1) → ∀ i j,
        |P.eval relu (Fin.append x y) (finProdFinEquiv (i, j)) - x i * y j| ≤
          2 * (1 / 4 : ℝ) ^ k := by
  let m := p * q
  let K := m + m
  obtain ⟨B, hB, h⟩ := squareBank K k
  let extract : AffineParams (K + K) K := ⟨fun i => Fin.append (fun j => if i = j then 1 else 0)
    (fun _ => 0), fun _ => 0⟩
  have hread (s t : Fin K → ℝ) : extract.eval (Fin.append s t) = s := by
    ext i
    simp only [extract, AffineParams.eval_eq, Fin.sum_univ_add, Fin.append_left, Fin.append_right,
      ite_mul, one_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true,
      Finset.sum_const_zero, add_zero]
  let Z := B.comp (IndexedMLP.affine (pairForms p q))
  obtain ⟨P, hP, hp⟩ := Z.exists_readout ((polarize m).comp extract)
  refine ⟨P, ?_, fun x y hx hy i j => ?_⟩
  · simp only [hP, Z, IndexedMLP.hiddenUnits_comp, IndexedMLP.hiddenUnits, hB, K, m]; ring
  · let z := (pairForms p q).eval (Fin.append x y)
    have hz (i : Fin K) : |z i| ≤ 2 := by
      refine Fin.addCases (m := p * q) (n := p * q) (fun u => ?_) (fun u => ?_) i <;>
        simp only [z, eval_pairForms, Fin.append_left, Fin.append_right]
      · exact (abs_add_le ..).trans (by
          linarith [hx (finProdFinEquiv.symm u).1, hy (finProdFinEquiv.symm u).2])
      · exact (abs_sub ..).trans (by
          linarith [hx (finProdFinEquiv.symm u).1, hy (finProdFinEquiv.symm u).2])
    obtain ⟨s, t, he, ht⟩ := h z hz
    have herr (i : Fin K) : |s i - (z i) ^ 2| ≤ 4 * mesh k := by
      rcases ht i with ⟨⟨h0, h1⟩, hs⟩
      rw [hs, add_sub_cancel_left, abs_of_nonneg (by
        have hm : 0 ≤ mesh k := by unfold mesh; positivity
        positivity [sub_nonneg.mpr h1])]
      have hm : 0 ≤ mesh k := by unfold mesh; positivity
      nlinarith [mul_nonneg hm (sq_nonneg (t i - 1 / 2))]
    rw [hp, AffineParams.eval_comp, show Z.eval relu (Fin.append x y) = B.eval relu z from
      IndexedMLP.eval_comp ..]
    rw [he, hread]
    have hsplit : s = Fin.append (fun u => s (u.castAdd m)) (fun u => s (Fin.natAdd m u)) := by
      ext u
      refine Fin.addCases (fun _ => ?_) (fun _ => ?_) u <;>
        simp only [Fin.append_left, Fin.append_right]
    let u : Fin m := finProdFinEquiv (i, j)
    rw [hsplit, eval_polarize]
    have ha := abs_le.mp (herr (u.castAdd m))
    have hb := abs_le.mp (herr (Fin.natAdd m u))
    simp only [u, m, z, eval_pairForms, Fin.append_left, Fin.append_right,
      Equiv.symm_apply_apply] at ha hb
    change |(s (u.castAdd m) - s (Fin.natAdd m u)) / 4 - x i * y j| ≤ 2 * mesh k
    exact abs_le.mpr ⟨by dsimp [u, m]; nlinarith [ha.1, hb.2],
      by dsimp [u, m]; nlinarith [ha.2, hb.1]⟩

end
end RigorousNN.FNN
