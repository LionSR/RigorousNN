/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.SchmidtTailBounds
import RigorousNN.FNN.OptimalRecovery

/-!
# Exact feedforward ReLU compilation of a complex binary tensor train

Two shifted ReLUs select one of two bounded real affine updates. With a
ternary register carrying the unread bits, a complex train of bond D compiles
to depth n, width 4D + 3 independently of n, and both amplitude components.
The same network tolerates an explicit input perturbation at each binary
vertex. A separate input-rounding layer gives a constant perturbation radius.
Combining the compiler with prefix Schmidt ranks and tails yields exact
representations and quantitative approximation by ordinary ReLU networks.
-/

namespace RigorousNN.Autoregressive

open RigorousNN.FNN Matrix
open scoped BigOperators Matrix
noncomputable section

/-- The maximum hidden layer width. Affine input and output maps cost no
hidden layer. -/
def _root_.RigorousNN.FNN.IndexedMLP.maxHiddenWidth {a b L : ℕ} : IndexedMLP a b L → ℕ
  | .affine _ => 0
  | .cons (dMid := m) _ rest => max m rest.maxHiddenWidth

theorem _root_.RigorousNN.FNN.IndexedMLP.maxHiddenWidth_comp {a b c L M : ℕ}
    (p : IndexedMLP b c M) (q : IndexedMLP a b L) :
    (p.comp q).maxHiddenWidth = max p.maxHiddenWidth q.maxHiddenWidth := by
  induction q with
  | affine v => cases p <;> simp [IndexedMLP.comp, IndexedMLP.maxHiddenWidth]
  | cons v q ih => simp [IndexedMLP.comp, IndexedMLP.maxHiddenWidth, ih, max_left_comm]

/-- Real and imaginary coordinates of a complex row vector. -/
private def coords {d : ℕ} (z : Fin d → ℂ) : Fin (d + d) → ℝ :=
  Fin.append (fun j => (z j).re) (fun j => (z j).im)

/-- Realification of right multiplication by a rectangular complex matrix. -/
private def realLayer {p q : ℕ} (A : Matrix (Fin p) (Fin q) ℂ) : AffineParams (p + p) (q + q) where
  weights := Fin.append
    (fun i => Fin.append (fun j => (A j i).re) (fun j => -(A j i).im))
    (fun i => Fin.append (fun j => (A j i).im) (fun j => (A j i).re))
  biases := fun _ => 0

private theorem eval_realLayer {p q : ℕ} (A : Matrix (Fin p) (Fin q) ℂ) (z : Fin p → ℂ) :
    (realLayer A).eval (coords z) = coords (z ᵥ* A) := by
  ext i
  refine Fin.addCases (fun k => ?_) (fun k => ?_) i <;>
    simp only [AffineParams.eval_eq, realLayer, coords, Fin.sum_univ_add, Fin.append_left,
      Fin.append_right, zero_add, Matrix.vecMul, dotProduct, Complex.re_sum, Complex.im_sum,
      Complex.mul_re, Complex.mul_im, Finset.sum_add_distrib,
      mul_neg, Finset.sum_neg_distrib, sub_eq_add_neg, mul_comm, add_comm]

/-- Stack output rows of two affine layers with a common input. -/
private def rows {d a b : ℕ} (P : AffineParams d a) (Q : AffineParams d b) :
    AffineParams d (a + b) :=
  ⟨Fin.append P.weights Q.weights, Fin.append P.biases Q.biases⟩

private theorem eval_rows {d a b : ℕ} (P : AffineParams d a) (Q : AffineParams d b)
    (x : Fin d → ℝ) :
    (rows P Q).eval x = Fin.append (P.eval x) (Q.eval x) := by
  ext i
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i <;> simp [rows, AffineParams.eval_eq]

private def leftInputs (n a : ℕ) : AffineParams (n + a) n where
  weights := fun i => Fin.append (fun j => if j = i then 1 else 0) (fun _ => 0)
  biases := fun _ => 0

private lemma eval_leftInputs {n a : ℕ} (x : Fin n → ℝ) (z : Fin a → ℝ) :
    (leftInputs n a).eval (Fin.append x z) = x := by
  ext i
  simp only [AffineParams.eval_eq, leftInputs, Fin.sum_univ_add, Fin.append_left, Fin.append_right,
    ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true,
    Finset.sum_const_zero,
    add_zero]

private def identityLayer (n : ℕ) : AffineParams n n where
  weights := fun i j => if j = i then 1 else 0
  biases := fun _ => 0

private lemma eval_identityLayer {n : ℕ} (x : Fin n → ℝ) : (identityLayer n).eval x = x := by
  ext i
  simp [identityLayer, AffineParams.eval_eq, ite_mul]

/-- A signed affine branch with a penalty selected by a single input bit. -/
private def branch {n a b : ℕ} (i : Fin n) (U : AffineParams a b) (c w e : ℝ) :
    AffineParams (n + a) b where
  weights := fun j => Fin.append (fun k => if k = i then w else 0) (fun k => c * U.weights j k)
  biases := fun j => c * U.biases j + e

private lemma eval_branch {n a b : ℕ} (i : Fin n) (U : AffineParams a b)
    (c w e : ℝ) (x : Fin n → ℝ) (z : Fin a → ℝ) (j : Fin b) :
    (branch i U c w e).eval (Fin.append x z) j = c * U.eval z j + w * x i + e := by
  simp only [branch, AffineParams.eval_eq, Fin.sum_univ_add, Fin.append_left, Fin.append_right,
    ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true, mul_assoc, ← Finset.mul_sum]
  ring

/-- Add the two shifted branch values and remove their common offset. -/
private def mergeBranches (b : ℕ) (B : ℝ) : AffineParams (b + b) b where
  weights := fun i => Fin.append (fun j => if j = i then 1 else 0)
    (fun j => if j = i then 1 else 0)
  biases := fun _ => -B

private theorem eval_mergeBranches {b : ℕ} (B : ℝ) (u v : Fin b → ℝ) :
    (mergeBranches b B).eval (Fin.append u v) = fun j => u j + v j - B := by
  ext i
  simp only [mergeBranches, AffineParams.eval_eq, Fin.sum_univ_add, Fin.append_left,
    Fin.append_right, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ,
    ite_true, sub_eq_add_neg]

private theorem map_append {a b : ℕ} (f : ℝ → ℝ) (x : Fin a → ℝ) (y : Fin b → ℝ) :
    (fun j => f (Fin.append x y j)) = Fin.append (fun i => f (x i)) (fun i => f (y i)) := by
  ext j
  refine Fin.addCases (fun i => ?_) (fun i => ?_) j <;> simp

/-- Bounded signed activations need only one shifted ReLU per branch.
The same offset is subtracted after selecting either branch. -/
private def selector {n a b : ℕ} (i : Fin n) (U V : AffineParams a b) (B : ℝ) :
    IndexedMLP (n + a) (n + b) 1 :=
  .cons (rows (leftInputs n a) (rows (branch i U 1 (-(2 * B)) B) (branch i V 1 (2 * B) (-B))))
    (.affine ((identityLayer n).block (mergeBranches b B)))

private lemma shifted_selector (u v B : ℝ) (b : Fin 2) (hu : |u| ≤ B) (hv : |v| ≤ B) :
    relu (u + -(2 * B) * (b.val : ℝ) + B) + relu (v + 2 * B * (b.val : ℝ) + -B) - B =
      if b = 0 then u else v := by
  obtain ⟨hu₁, hu₂⟩ := abs_le.mp hu
  obtain ⟨hv₁, hv₂⟩ := abs_le.mp hv
  rcases show b = 0 ∨ b = 1 by omega with rfl | rfl
  · simp only [Fin.val_zero, Nat.cast_zero, mul_zero, add_zero, ↓reduceIte]
    rw [show relu (u + B) = _ from max_eq_left (by linarith),
        show relu (v + -B) = 0 from max_eq_right (by linarith)]
    ring
  · simp only [Fin.val_one, Nat.cast_one, mul_one, ite_eq_right (by decide : (1 : Fin 2) ≠ 0)]
    rw [show relu (u + -(2 * B) + B) = 0 from max_eq_right (by linarith),
        show relu (v + 2 * B + -B) = _ from max_eq_left (by linarith)]
    ring

private theorem eval_selector {n a b : ℕ} (i : Fin n) (U V : AffineParams a b) (B : ℝ)
    (v : Fin n → Fin 2) (z : Fin a → ℝ)
    (hu : ∀ j, |U.eval z j| ≤ B) (hv : ∀ j, |V.eval z j| ≤ B) :
    (selector i U V B).eval relu (Fin.append (bitEmbed v) z) =
      Fin.append (bitEmbed v) (if v i = 0 then U.eval z else V.eval z) := by
  have hpass : (fun j => relu (bitEmbed v j)) = bitEmbed v := by
    ext j
    exact max_eq_left (Nat.cast_nonneg _)
  simp only [selector, IndexedMLP.eval_cons, IndexedMLP.eval_affine, eval_rows, eval_leftInputs,
    map_append, AffineParams.eval_block, eval_identityLayer, eval_mergeBranches, hpass]
  congr 1
  ext j
  simp only [eval_branch, one_mul, bitEmbed]
  rw [shifted_selector _ _ _ _ (hu j) (hv j)]
  split <;> rfl

private def constantLayer {a b : ℕ} (y : Fin b → ℝ) : AffineParams a b :=
  ⟨fun _ _ => 0, y⟩

private lemma eval_constantLayer {a b : ℕ} (y : Fin b → ℝ) (x : Fin a → ℝ) :
    (constantLayer y).eval x = y := by ext; simp [constantLayer, AffineParams.eval_eq]

/-- An affine output that ignores the bit registers. -/
private def readState {a b : ℕ} (n : ℕ) (U : AffineParams a b) : AffineParams (n + a) b :=
  ⟨fun j => Fin.append (fun _ => 0) (U.weights j), U.biases⟩

private lemma eval_readState {n a b : ℕ} (U : AffineParams a b) (x : Fin n → ℝ) (z : Fin a → ℝ) :
    (readState n U).eval (Fin.append x z) = U.eval z := by
  ext j
  simp [readState, AffineParams.eval_eq, Fin.sum_univ_add]

/-- Sum of the absolute matrix entries for both symbols at one site.
This gives an explicit bound from the parameters, without enumerating input
configurations. -/
private def stageMagnitude {n D : ℕ} (R : LinearTensorialRNN n D) (i : Fin n) : ℝ :=
  ∑ b : Fin 2, ∑ j : Fin D, ∑ l : Fin D, ‖R.W i b l j‖

/-- Uniform coordinate bound after a prefix, computed by propagating
magnitudes from the initial state. -/
private def prefixMagnitude {n D : ℕ} (R : LinearTensorialRNN n D) :
    (k : ℕ) → k ≤ n → ℝ
  | 0, _ => ∑ j, ‖R.h0 j‖
  | k + 1, hk => prefixMagnitude R k (Nat.le_of_succ_le hk) * stageMagnitude R ⟨k, hk⟩

private lemma prefixMagnitude_nonneg {n D : ℕ} (R : LinearTensorialRNN n D) (k : ℕ) (h : k ≤ n) :
    0 ≤ prefixMagnitude R k h := by
  induction k with
  | zero => exact Finset.sum_nonneg fun _ _ => norm_nonneg _
  | succ k ih =>
    exact mul_nonneg (ih _) (Finset.sum_nonneg fun _ _ =>
      Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => norm_nonneg _)

private theorem bound_update {n D : ℕ} (R : LinearTensorialRNN n D) (i : Fin n)
    (b : Fin 2) (z : Fin D → ℂ) (H : ℝ) (hH : 0 ≤ H) (hz : ∀ j, ‖z j‖ ≤ H) (j : Fin D) :
    ‖(z ᵥ* R.W i b) j‖ ≤ H * stageMagnitude R i := by
  have hcol : ∑ l, ‖R.W i b l j‖ ≤ stageMagnitude R i := by
    calc ∑ l, ‖R.W i b l j‖ ≤ ∑ k, ∑ l, ‖R.W i b l k‖ :=
           Finset.single_le_sum (f := fun j => ∑ l, ‖R.W i b l j‖)
             (fun _ _ => Finset.sum_nonneg fun _ _ => norm_nonneg _) (Finset.mem_univ j)
         _ ≤ _ := by
           unfold stageMagnitude
           apply Finset.single_le_sum (f := fun b => ∑ j, ∑ l, ‖R.W i b l j‖)
           · intro a _
             positivity
           · exact Finset.mem_univ b
  calc ‖(z ᵥ* R.W i b) j‖ ≤ ∑ l, ‖z l * R.W i b l j‖ :=
         norm_sum_le Finset.univ (fun l => z l * R.W i b l j)
       _ ≤ ∑ l, H * ‖R.W i b l j‖ := Finset.sum_le_sum fun l _ => by
         rw [norm_mul]
         exact mul_le_mul_of_nonneg_right (hz l) (norm_nonneg _)
       _ = H * (∑ l, ‖R.W i b l j‖) := (Finset.mul_sum ..).symm
       _ ≤ _ := mul_le_mul_of_nonneg_left hcol hH

private theorem bound_hidden {n D : ℕ} (R : LinearTensorialRNN n D)
    (v : Fin n → Fin 2) (k : ℕ) (hk : k ≤ n) (j : Fin D) :
    ‖R.hiddenState v k hk j‖ ≤ prefixMagnitude R k hk := by
  induction k generalizing j with
  | zero => exact Finset.single_le_sum (fun _ _ => norm_nonneg _) (Finset.mem_univ j)
  | succ k ih => exact bound_update R _ _ _ _ (prefixMagnitude_nonneg R k _) (ih _) j

private lemma coords_bound {d : ℕ} {z : Fin d → ℂ} {B : ℝ} (hz : ∀ i, ‖z i‖ ≤ B) :
    ∀ j, |coords z j| ≤ B := by
  intro j
  refine Fin.addCases (fun i => ?_) (fun i => ?_) j
  · simpa only [coords, Fin.append_left] using (Complex.abs_re_le_norm (z i)).trans (hz i)
  · simpa only [coords, Fin.append_right] using (Complex.abs_im_le_norm (z i)).trans (hz i)

/-- Transport just the depth index, retaining every layer and parameter. -/
private def castDepth {a b L M : ℕ} (h : L = M) (P : IndexedMLP a b L) : IndexedMLP a b M :=
  h ▸ P

private theorem eval_castDepth {a b L M : ℕ} (h : L = M) (P : IndexedMLP a b L) (x : Fin a → ℝ) :
    (castDepth h P).eval relu x = P.eval relu x := by subst M; rfl

private theorem width_castDepth {a b L M : ℕ} (h : L = M) (P : IndexedMLP a b L) :
    (castDepth h P).maxHiddenWidth = P.maxHiddenWidth := by subst M; rfl

private theorem units_castDepth {a b L M : ℕ} (h : L = M) (P : IndexedMLP a b L) :
    (castDepth h P).hiddenUnits = P.hiddenUnits := by subst M; rfl

private def prefixChain {n m : ℕ} (A : AffineParams n m) (stage : Fin n → IndexedMLP m m 1) :
    (k : ℕ) → k ≤ n → IndexedMLP n m k
  | 0, _ => .affine A
  | k + 1, hk =>
    castDepth (Nat.add_comm 1 k) ((stage ⟨k, hk⟩).comp (prefixChain A stage k (by omega)))

private def assemble {n m o : ℕ} (A : AffineParams n m) (stage : Fin n → IndexedMLP m m 1)
    (out : AffineParams m o) : IndexedMLP n o n :=
  castDepth (Nat.zero_add n) ((IndexedMLP.affine out).comp (prefixChain A stage n le_rfl))

private theorem assemble_spec {α : Type*} {n m o w : ℕ}
    (A : AffineParams n m) (stage : Fin n → IndexedMLP m m 1) (out : AffineParams m o)
    (x : α → Fin n → ℝ) (y : (k : ℕ) → k ≤ n → α → Fin m → ℝ)
    (hfirst : ∀ v, A.eval (x v) = y 0 (Nat.zero_le _) v)
    (hstage : ∀ (i : Fin n) v, (stage i).eval relu (y i.val i.isLt.le v) = y (i.val + 1) i.isLt v)
    (hwidth : ∀ i, (stage i).maxHiddenWidth ≤ w) (hsize : ∀ i, (stage i).hiddenUnits = w) :
    (assemble A stage out).maxHiddenWidth ≤ w ∧ (assemble A stage out).hiddenUnits = n * w ∧
      ∀ v, (assemble A stage out).eval relu (x v) = out.eval (y n le_rfl v) := by
  have h (k : ℕ) (hk : k ≤ n) :
      (prefixChain A stage k hk).maxHiddenWidth ≤ w ∧
      (prefixChain A stage k hk).hiddenUnits = k * w ∧
      ∀ v, (prefixChain A stage k hk).eval relu (x v) = y k hk v := by
    induction k with
    | zero => exact ⟨Nat.zero_le _, (Nat.zero_mul _).symm, hfirst⟩
    | succ k ih =>
      obtain ⟨hw, hs, he⟩ := ih (Nat.le_of_succ_le hk)
      refine ⟨?_, ?_, fun v => ?_⟩
      · rw [prefixChain, width_castDepth, IndexedMLP.maxHiddenWidth_comp]
        exact max_le (hwidth _) hw
      · rw [prefixChain, units_castDepth, IndexedMLP.hiddenUnits_comp, hsize, hs, Nat.succ_mul]
        omega
      · rw [prefixChain, eval_castDepth, IndexedMLP.eval_comp, he, hstage]
  obtain ⟨hw, hs, he⟩ := h n le_rfl
  refine ⟨?_, ?_, fun v => ?_⟩
  · simpa only [assemble, width_castDepth, IndexedMLP.maxHiddenWidth_comp,
      IndexedMLP.maxHiddenWidth, Nat.zero_max] using hw
  · simpa only [assemble, units_castDepth, IndexedMLP.hiddenUnits_comp, IndexedMLP.hiddenUnits,
      Nat.zero_add] using hs
  · rw [assemble, eval_castDepth, IndexedMLP.eval_comp, he]
    rfl

private def amplitudeReadout {n D : ℕ} (registers : ℕ) (R : LinearTensorialRNN n D) :
    AffineParams (registers + (D + D)) 2 :=
  readState registers (realLayer (fun j (_ : Fin 1) => R.readout j))

private theorem eval_amplitudeReadout {n D c : ℕ} (R : LinearTensorialRNN n D)
    (x : Fin c → ℝ) (v : Fin n → Fin 2) :
    (amplitudeReadout c R).eval (Fin.append x (coords (R.hiddenState v n le_rfl))) =
      ![(R.eval v).re, (R.eval v).im] := by
  rw [amplitudeReadout, eval_readState]
  rw [eval_realLayer (show Matrix (Fin D) (Fin 1) ℂ from fun j _ => R.readout j)]
  ext j
  fin_cases j <;> rfl

private def initialLayer {n D c : ℕ} (A : AffineParams n c) (R : LinearTensorialRNN n D) :
    AffineParams n (c + (D + D)) := rows A (constantLayer (coords R.h0))

private def bitStage {n D : ℕ} (R : LinearTensorialRNN n D) (i : Fin n) :
    IndexedMLP (n + (D + D)) (n + (D + D)) 1 :=
  selector i (realLayer (R.W i 0)) (realLayer (R.W i 1)) (prefixMagnitude R (i.val + 1) i.isLt)

/-- An explicit ReLU parameter transformation retaining one register per input
bit. Gate offsets are products of sums of absolute transition entries. -/
def LinearTensorialRNN.toReLU {n D : ℕ} (R : LinearTensorialRNN n D) : IndexedMLP n 2 n :=
  assemble (initialLayer (identityLayer n) R) (bitStage R) (amplitudeReadout n R)

private theorem branchBound {n D : ℕ} (R : LinearTensorialRNN n D) (i : Fin n)
    (v : Fin n → Fin 2) (b : Fin 2) :
    ∀ j, |(realLayer (R.W i b)).eval (coords (R.hiddenState v i.val i.isLt.le)) j| ≤
      prefixMagnitude R (i.val + 1) i.isLt := by
  rw [eval_realLayer]
  exact coords_bound (bound_update R i b _ _ (prefixMagnitude_nonneg R i.val i.isLt.le)
    (bound_hidden R v i.val i.isLt.le))

/-- The explicit compiler computes both components for every binary input.
It has one layer per site, with at most `n + 4D` neurons per hidden layer. -/
theorem LinearTensorialRNN.toReLU_spec {n D : ℕ} (R : LinearTensorialRNN n D) :
    R.toReLU.maxHiddenWidth ≤ n + 4 * D ∧ R.toReLU.hiddenUnits = n * (n + 4 * D) ∧
      ∀ v, R.toReLU.eval relu (bitEmbed v) = ![(R.eval v).re, (R.eval v).im] := by
  let y (k : ℕ) (hk : k ≤ n) (v : Fin n → Fin 2) :=
    Fin.append (bitEmbed v) (coords (R.hiddenState v k hk))
  have hfirst (v) : (initialLayer (identityLayer n) R).eval (bitEmbed v) =
      y 0 (Nat.zero_le n) v := by
    simp [initialLayer, eval_rows, eval_identityLayer, eval_constantLayer, y, hiddenState]
  have hstage (i : Fin n) (v) :
      (bitStage R i).eval relu (y i.val i.isLt.le v) = y (i.val + 1) i.isLt v := by
    dsimp only [bitStage, y]
    rw [eval_selector _ _ _ _ _ _ (branchBound R i v 0) (branchBound R i v 1)]
    change Fin.append _ (if v i = 0 then _ else _) =
      Fin.append _ (coords (R.hiddenState v i.val i.isLt.le ᵥ* R.W i (v i)))
    rcases show v i = 0 ∨ v i = 1 by omega with hi | hi <;> simp [hi, eval_realLayer]
  obtain ⟨hw, hs, he⟩ := assemble_spec (w := n + 4 * D) _ _ (amplitudeReadout n R) _ y hfirst hstage
    (fun _ => by simp [bitStage, selector, IndexedMLP.maxHiddenWidth]; omega)
    (fun _ => by simp [bitStage, selector, IndexedMLP.hiddenUnits]; omega)
  exact ⟨hw, hs, fun v => (he v).trans (eval_amplitudeReadout R _ v)⟩

/-- Every width-`D` complex linear tensorial RNN on `n` bits compiles to an
ordinary real feedforward ReLU network with `n` hidden layers, each of width
at most `n + 4D`. The two output coordinates are the real and imaginary
amplitudes for arbitrary complex coefficients. -/
theorem linearTensorialRNN_exact_relu {n D : ℕ} (R : LinearTensorialRNN n D) :
    ∃ P : IndexedMLP n 2 n, P.maxHiddenWidth ≤ n + 4 * D ∧
      P.hiddenUnits = n * (n + 4 * D) ∧ ∀ v, P.eval relu (bitEmbed v) =
        ![(R.eval v).re, (R.eval v).im] :=
  ⟨R.toReLU, R.toReLU_spec⟩

/-- An open matrix product state has the same exact ReLU compiler and resource
bounds as its evaluation-equivalent tensorial RNN. -/
theorem openMPS_exact_complex_relu {n D : ℕ} (M : OpenMPS n D) :
    ∃ P : IndexedMLP n 2 n, P.maxHiddenWidth ≤ n + 4 * D ∧
      P.hiddenUnits = n * (n + 4 * D) ∧ ∀ v, P.eval relu (bitEmbed v) =
        ![(M.eval v).re, (M.eval v).im] := by
  simpa only [openMPSLinearRNNEquiv_eval] using
    linearTensorialRNN_exact_relu (openMPSLinearRNNEquiv n D M)

/-- Encode a bit string in ternary using digits zero and two. A leading zero
lies in [0,1], while a leading one lies in [2,3]. -/
private def digitCode : List (Fin 2) → ℝ
  | [] => 0
  | b :: t => 2 * (b.val : ℝ) + digitCode t / 3

private theorem digitCode_bounds (t : List (Fin 2)) : 0 ≤ digitCode t ∧ digitCode t ≤ 3 := by
  induction t with
  | nil => norm_num [digitCode]
  | cons b t ih =>
    have hb : (b.val : ℝ) ≤ 1 := by exact_mod_cast (show b.val ≤ 1 by omega)
    simp only [digitCode]
    constructor <;> linarith [Nat.cast_nonneg (α := ℝ) b.val]

private def unread {n : ℕ} (v : Fin n → Fin 2) (k : ℕ) : ℝ := digitCode ((List.ofFn v).drop k)

private theorem unread_step {n : ℕ} (v : Fin n → Fin 2) (i : Fin n) :
    unread v i.val = 2 * ((v i).val : ℝ) + unread v (i.val + 1) / 3 := by
  have hi : i.val < (List.ofFn v).length := by simp
  conv_lhs => rw [unread, List.drop_eq_getElem_cons hi, digitCode]
  simp [unread]

private def digitWeight (n : ℕ) : Fin n → ℝ := fun i => 2 * (1 / 3 : ℝ) ^ i.val

private def encodeBits (n : ℕ) : AffineParams n 1 := ⟨fun _ => digitWeight n, fun _ => 0⟩

private theorem digitCode_sum {n : ℕ} (v : Fin n → Fin 2) :
    digitCode (List.ofFn v) = ∑ i, digitWeight n i * bitEmbed v i := by
  induction n with
  | zero => simp [digitCode, List.ofFn_zero]
  | succ n ih =>
    rw [List.ofFn_succ, digitCode, ih, Fin.sum_univ_succ]
    simp only [digitWeight, Fin.val_zero, pow_zero, mul_one, Fin.val_succ, pow_succ, bitEmbed]
    rw [Finset.sum_div]
    congr 1
    exact Finset.sum_congr rfl fun i _ => by ring

private theorem eval_encodeBits {n : ℕ} (v : Fin n → Fin 2) :
    (encodeBits n).eval (bitEmbed v) = fun _ => unread v 0 := by
  ext j
  simp [encodeBits, AffineParams.eval_eq, unread, digitCode_sum]

private def digitFeatures (a : ℕ) : AffineParams (1 + a) 3 where
  weights := fun i => Fin.append (fun _ => (![1,-1,1] : Fin 3 → ℝ) i) (fun _ => 0)
  biases := ![1,5 / 4,-7 / 4]

private theorem eval_digitFeatures {a : ℕ} (c : ℝ) (z : Fin a → ℝ) :
    (digitFeatures a).eval (Fin.append (fun _ => c) z) = ![c + 1, 5 / 4 - c, c - 7 / 4] := by
  ext i
  fin_cases i <;> simp [digitFeatures, AffineParams.eval_eq, Fin.sum_univ_add] <;> ring

/-- Decode the next digit and subtract the shared offsets from both branches. -/
private def packedRead (b : ℕ) (B : ℝ) : AffineParams (3 + (b + b)) (1 + b) where
  weights := Fin.append (fun _ => Fin.append ![-9,-12,12] (fun _ => 0))
    (fun j => Fin.append ![0,-(4 * B),-(4 * B)] ((mergeBranches b B).weights j))
  biases := Fin.append (fun _ => 24) (fun _ => -B)

private theorem eval_packedRead {b : ℕ} (B : ℝ) (g : Fin 3 → ℝ) (u v : Fin b → ℝ) :
    (packedRead b B).eval (Fin.append g (Fin.append u v)) =
      Fin.append (fun _ => 24 - 9 * g 0 - 12 * g 1 + 12 * g 2)
        (fun j => u j + v j - B - 4 * B * (g 1 + g 2)) := by
  have hadd (x : Fin b) : x.addNat b = Fin.natAdd b x := Fin.ext (Nat.add_comm ..)
  ext i
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i <;>
    simp [packedRead, mergeBranches, AffineParams.eval_eq, Fin.sum_univ_add,
      Fin.sum_univ_three, ite_mul]
  · ring
  · simp only [hadd, Fin.append_right, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true]
    ring

private def packedSelector {a b : ℕ} (U V : AffineParams a b) (B : ℝ) :
    IndexedMLP (1 + a) (1 + b) 1 :=
  .cons (rows (digitFeatures a)
    (rows (branch 0 U 1 (-(4 * B)) (6 * B)) (branch 0 V 1 (4 * B) (-(6 * B)))))
    (.affine (packedRead b B))

/-- A scalar ternary register recovers its unread suffix and selects one
of two bounded signed numbers in a single hidden layer. -/
private theorem packed_gates (u v B c r e : ℝ) (b : Fin 2) (hu : |u| ≤ B) (hv : |v| ≤ B)
    (hr : 0 ≤ r ∧ r ≤ 3) (he : |e| ≤ 1 / 4) (hc : c = 2 * (b.val : ℝ) + r / 3 + e) :
    (24 - 9 * relu (c + 1) - 12 * relu (5 / 4 - c) + 12 * relu (c - 7 / 4) = r + 3 * e) ∧
    (relu (u + -(4 * B) * c + 6 * B) + relu (v + 4 * B * c + -(6 * B)) - B
      - 4 * B * (relu (5 / 4 - c) + relu (c - 7 / 4)) = if b = 0 then u else v) := by
  obtain ⟨hu₁, hu₂⟩ := abs_le.mp hu
  obtain ⟨hv₁, hv₂⟩ := abs_le.mp hv
  obtain ⟨he₁, he₂⟩ := abs_le.mp he
  have hB : 0 ≤ B := by linarith
  rcases show b = 0 ∨ b = 1 by omega with rfl | rfl
  · norm_num at hc
    have hc₁ : c ≤ 5 / 4 := by linarith
    have hp := mul_nonneg hB (sub_nonneg.mpr hc₁)
    rw [show relu (c + 1) = c + 1 from max_eq_left (by linarith),
      show relu (5 / 4 - c) = 5 / 4 - c from max_eq_left (by linarith),
      show relu (c - 7 / 4) = 0 from max_eq_right (by linarith),
      show relu (u + -(4 * B) * c + 6 * B) = _ from max_eq_left (by nlinarith),
      show relu (v + 4 * B * c + -(6 * B)) = 0 from max_eq_right (by nlinarith),
      ite_eq_left rfl]
    constructor <;> nlinarith
  · norm_num at hc
    have hc₂ : 7 / 4 ≤ c := by linarith
    have hp := mul_nonneg hB (sub_nonneg.mpr hc₂)
    rw [show relu (c + 1) = c + 1 from max_eq_left (by linarith),
      show relu (5 / 4 - c) = 0 from max_eq_right (by linarith),
      show relu (c - 7 / 4) = c - 7 / 4 from max_eq_left (by linarith),
      show relu (u + -(4 * B) * c + 6 * B) = 0 from max_eq_right (by nlinarith),
      show relu (v + 4 * B * c + -(6 * B)) = _ from max_eq_left (by nlinarith),
      ite_eq_right (by decide : (1 : Fin 2) ≠ 0)]
    constructor <;> nlinarith

private theorem eval_packedSelector {a b : ℕ} (U V : AffineParams a b) (B c r e : ℝ)
    (d : Fin 2) (z : Fin a → ℝ) (hB : 0 ≤ B) (hr : 0 ≤ r ∧ r ≤ 3)
    (he : |e| ≤ 1 / 4) (hc : c = 2 * (d.val : ℝ) + r / 3 + e)
    (hu : ∀ j, |U.eval z j| ≤ B) (hv : ∀ j, |V.eval z j| ≤ B) :
    (packedSelector U V B).eval relu (Fin.append (fun _ => c) z) =
      Fin.append (fun _ => r + 3 * e) (if d = 0 then U.eval z else V.eval z) := by
  simp only [packedSelector, IndexedMLP.eval_cons, IndexedMLP.eval_affine, eval_rows,
    eval_digitFeatures, map_append, eval_packedRead]
  congr 1
  · ext j
    exact (packed_gates 0 0 B c r e d (by simpa using hB) (by simpa using hB) hr he hc).1
  · ext j
    simp only [eval_branch, one_mul]
    exact (packed_gates _ _ B c r e d (hu j) (hv j) hr he hc).2.trans (by split <;> rfl)

private def packedStage {n D : ℕ} (R : LinearTensorialRNN n D) (i : Fin n) :
    IndexedMLP (1 + (D + D)) (1 + (D + D)) 1 :=
  packedSelector (realLayer (R.W i 0)) (realLayer (R.W i 1)) (prefixMagnitude R (i.val + 1) i.isLt)

/-- Pack the input bits in a single real register using ternary digits, then
consume one bit per hidden layer. -/
def LinearTensorialRNN.toPackedReLU {n D : ℕ} (R : LinearTensorialRNN n D) : IndexedMLP n 2 n :=
  assemble (initialLayer (encodeBits n) R) (packedStage R) (amplitudeReadout 1 R)

private theorem packedInference {α : Type*} {n D : ℕ} (R : LinearTensorialRNN n D)
    (v : α → Fin n → Fin 2) (x : α → Fin n → ℝ) (e : α → ℝ)
    (hcode : ∀ a, (encodeBits n).eval (x a) 0 = unread (v a) 0 + e a)
    (herr : ∀ a (k : ℕ), k ≤ n → |3 ^ k * e a| ≤ 1 / 4) :
    R.toPackedReLU.maxHiddenWidth ≤ 4 * D + 3 ∧ R.toPackedReLU.hiddenUnits = n * (4 * D + 3) ∧
      ∀ a, R.toPackedReLU.eval relu (x a) = ![(R.eval (v a)).re, (R.eval (v a)).im] := by
  let y (k : ℕ) (hk : k ≤ n) (a : α) :=
    Fin.append (fun _ : Fin 1 => unread (v a) k + 3 ^ k * e a) (coords (R.hiddenState (v a) k hk))
  have hfirst (a) : (initialLayer (encodeBits n) R).eval (x a) = y 0 (Nat.zero_le n) a := by
    simp only [initialLayer, eval_rows, eval_constantLayer, y, pow_zero, one_mul,
      LinearTensorialRNN.hiddenState]
    congr 1
    ext j
    rw [Subsingleton.elim j 0, hcode]
  have hstage (i : Fin n) (a) :
      (packedStage R i).eval relu (y i.val i.isLt.le a) = y (i.val + 1) i.isLt a := by
    dsimp only [packedStage, y]
    rw [eval_packedSelector _ _ _ _ (unread (v a) (i.val + 1)) (3 ^ i.val * e a) (v a i) _
      (prefixMagnitude_nonneg R _ _) (digitCode_bounds _) (herr a _ i.isLt.le)
      (congrArg (· + 3 ^ i.val * e a) (unread_step (v a) i))
      (branchBound R i (v a) 0) (branchBound R i (v a) 1)]
    change Fin.append _ (if v a i = 0 then _ else _) =
      Fin.append _ (coords (R.hiddenState (v a) i.val i.isLt.le ᵥ* R.W i (v a i)))
    congr 1
    · ext j; rw [pow_succ]; ring
    · rcases show v a i = 0 ∨ v a i = 1 by omega with hi | hi <;> simp [hi, eval_realLayer]
  obtain ⟨hw, hs, he⟩ := assemble_spec (w := 4 * D + 3) _ _ (amplitudeReadout 1 R) _ y hfirst hstage
    (fun _ => by simp [packedStage, packedSelector, IndexedMLP.maxHiddenWidth]; omega)
    (fun _ => by simp [packedStage, packedSelector, IndexedMLP.hiddenUnits]; omega)
  exact ⟨hw, hs, fun a => (he a).trans (eval_amplitudeReadout R _ (v a))⟩

/-- One ordinary ReLU layer per site and width independent of the number
of sites suffice on binary inputs with exact real arithmetic. -/
theorem LinearTensorialRNN.toPackedReLU_spec {n D : ℕ} (R : LinearTensorialRNN n D) :
    R.toPackedReLU.maxHiddenWidth ≤ 4 * D + 3 ∧ R.toPackedReLU.hiddenUnits = n * (4 * D + 3) ∧
      ∀ v, R.toPackedReLU.eval relu (bitEmbed v) = ![(R.eval v).re, (R.eval v).im] :=
  packedInference R id bitEmbed (fun _ => 0) (by simp [eval_encodeBits]) (by norm_num)

private lemma encodeBits_error {n : ℕ} (v : Fin n → Fin 2) (x : Fin n → ℝ)
    (δ : ℝ) (hδ : 0 ≤ δ) (hx : ∀ i, |x i - bitEmbed v i| ≤ δ) :
    |(encodeBits n).eval x 0 - unread v 0| ≤ 3 * δ := by
  have hw (i : Fin n) : 0 ≤ digitWeight n i := by unfold digitWeight; positivity
  have hsum : ∑ i, digitWeight n i ≤ 3 := by
    have h := (digitCode_bounds (List.ofFn (fun _ : Fin n => (1 : Fin 2)))).2
    rw [digitCode_sum] at h
    simpa only [bitEmbed, Fin.val_one, Nat.cast_one, mul_one] using h
  have hdiff : (encodeBits n).eval x 0 - unread v 0 =
      ∑ j, digitWeight n j * (x j - bitEmbed v j) := by
    simp [encodeBits, AffineParams.eval_eq, unread, digitCode_sum, mul_sub, Finset.sum_sub_distrib]
  rw [hdiff]
  calc |∑ j, digitWeight n j * (x j - bitEmbed v j)|
      ≤ ∑ j, |digitWeight n j * (x j - bitEmbed v j)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j, digitWeight n j * δ := Finset.sum_le_sum fun i _ => by
      rw [abs_mul, abs_of_nonneg (hw i)]
      exact mul_le_mul_of_nonneg_left (hx i) (hw i)
    _ = (∑ j, digitWeight n j) * δ := (Finset.sum_mul ..).symm
    _ ≤ _ := mul_le_mul_of_nonneg_right hsum hδ

/-- The packed network is exactly constant on a certified neighbourhood of
each binary vertex; its sufficient input precision grows linearly in the bit
length. Arithmetic inside the network remains exact. -/
theorem LinearTensorialRNN.toPackedReLU_robust {n D : ℕ} (R : LinearTensorialRNN n D)
    (v : Fin n → Fin 2) (x : Fin n → ℝ)
    (hx : ∀ i, |x i - bitEmbed v i| ≤ 1 / (12 * (3 : ℝ) ^ n)) :
    R.toPackedReLU.eval relu x = ![(R.eval v).re, (R.eval v).im] := by
  let e := (encodeBits n).eval x 0 - unread v 0
  have he : |e| ≤ 3 * (1 / (12 * (3 : ℝ) ^ n)) :=
    encodeBits_error v x _ (by positivity) hx
  have herr (_a : Unit) (k : ℕ) (hk : k ≤ n) : |3 ^ k * e| ≤ 1 / 4 := by
    rw [abs_mul, abs_of_nonneg (by positivity : 0 ≤ (3 : ℝ) ^ k)]
    calc (3 : ℝ) ^ k * |e| ≤ 3 ^ n * (3 * (1 / (12 * 3 ^ n))) :=
           mul_le_mul (pow_le_pow_right₀ (by norm_num) hk) he (abs_nonneg _) (by positivity)
         _ = 1 / 4 := by field_simp; ring
  exact (packedInference R (fun _ : Unit => v) (fun _ => x) (fun _ => e)
    (fun _ => by dsimp [e]; ring) herr).2.2 ()

/-- Coordinatewise affine shift and rescaling used for the input rounding
layer. -/
private def scaledIdentity (n : ℕ) (a b : ℝ) : AffineParams n n :=
  ⟨fun i j => if j = i then a else 0, fun _ => b⟩

private lemma eval_scaledIdentity (n : ℕ) (a b : ℝ) (x : Fin n → ℝ) :
    (scaledIdentity n a b).eval x = fun j => a * x j + b := by
  ext i
  simp [scaledIdentity, AffineParams.eval_eq, ite_mul]

/-- A one-hidden-layer network rounding a quarter-neighbourhood of each
binary vertex exactly to the vertex. -/
def roundBits (n : ℕ) : IndexedMLP n n 1 :=
  .cons (rows (scaledIdentity n 2 (-(1 / 2))) (scaledIdentity n 2 (-(3 / 2))))
    (.affine ⟨fun i => Fin.append (fun j => if j = i then 1 else 0)
      (fun j => if j = i then -1 else 0), fun _ => 0⟩)

theorem roundBits_eval {n : ℕ} (v : Fin n → Fin 2) (x : Fin n → ℝ)
    (hx : ∀ i, |x i - bitEmbed v i| ≤ 1 / 4) : (roundBits n).eval relu x = bitEmbed v := by
  ext i
  obtain ⟨ha, hb⟩ := abs_le.mp (hx i)
  simp only [roundBits, IndexedMLP.eval_cons, IndexedMLP.eval_affine, eval_rows,
    eval_scaledIdentity, map_append]
  simp only [AffineParams.eval_eq, Fin.sum_univ_add, Fin.append_left, Fin.append_right, ite_mul,
    one_mul, zero_mul, neg_one_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true, add_zero]
  rcases show v i = 0 ∨ v i = 1 by omega with hi | hi
  all_goals simp only [bitEmbed, hi, Fin.val_zero, Fin.val_one, Nat.cast_zero,
    Nat.cast_one] at ha hb ⊢
  · rw [show relu _ = 0 from max_eq_right (by linarith),
        show relu _ = 0 from max_eq_right (by linarith)]
    ring
  · rw [show relu _ = _ from max_eq_left (by linarith),
        show relu _ = _ from max_eq_left (by linarith)]
    ring

/-- Prepending a rounding layer gives a uniform input radius of one quarter,
independent of chain length or tensor coefficients. All later hidden layers
retain the packed width. -/
theorem LinearTensorialRNN.exists_robust_relu {n D : ℕ} (R : LinearTensorialRNN n D) :
    ∃ P : IndexedMLP n 2 (n + 1), P.maxHiddenWidth ≤ max (2 * n) (4 * D + 3) ∧
      P.hiddenUnits = 2 * n + n * (4 * D + 3) ∧ ∀ v x,
        (∀ i, |x i - bitEmbed v i| ≤ 1 / 4) → P.eval relu x = ![(R.eval v).re, (R.eval v).im] := by
  refine ⟨R.toPackedReLU.comp (roundBits n), ?_, ?_, fun v x hx => ?_⟩
  · rw [IndexedMLP.maxHiddenWidth_comp]
    exact max_le (R.toPackedReLU_spec.1.trans (le_max_right ..))
      (by simp [roundBits, IndexedMLP.maxHiddenWidth]; omega)
  · rw [IndexedMLP.hiddenUnits_comp, R.toPackedReLU_spec.2.1]
    simp [roundBits, IndexedMLP.hiddenUnits]; omega
  · rw [IndexedMLP.eval_comp, roundBits_eval v x hx, R.toPackedReLU_spec.2.2]

/-- Every open matrix product state has a depth- and width-controlled ordinary
real ReLU realization on binary inputs. -/
theorem openMPS_packed_relu {n D : ℕ} (M : OpenMPS n D) :
    ∃ P : IndexedMLP n 2 n, P.maxHiddenWidth ≤ 4 * D + 3 ∧ P.hiddenUnits = n * (4 * D + 3) ∧
      ∀ v, P.eval relu (bitEmbed v) = ![(M.eval v).re, (M.eval v).im] := by
  let R := openMPSLinearRNNEquiv n D M
  refine ⟨R.toPackedReLU, R.toPackedReLU_spec.1, R.toPackedReLU_spec.2.1, ?_⟩
  simpa only [R, openMPSLinearRNNEquiv_eval] using R.toPackedReLU_spec.2.2

/-- The activation width of the native sequential network agrees with the indexed
representation's maximum hidden width. -/
theorem _root_.RigorousNN.FNN.IndexedMLP.toLayer_width {a b L : ℕ}
    (σ : ℝ → ℝ) (P : IndexedMLP a b L) : (P.toLayer σ).width = P.maxHiddenWidth := by
  induction P with
  | affine A => rfl
  | cons A P ih =>
    simp [IndexedMLP.toLayer, AffineParams.toLayer, NN.Layer.width, IndexedMLP.maxHiddenWidth, ih]

/-- A single native ReLU MLP returns both components of the complex amplitude
with hidden width independent of the number of sites. -/
theorem openMPS_packed_layer {n D : ℕ} (M : OpenMPS n D) :
    ∃ P : NN.Layer n 2, P.IsReLUMLP ∧ P.depth = n ∧ P.width ≤ 4 * D + 3 ∧
      P.numNeurons = n * (4 * D + 3) ∧
      ∀ v, P.eval (bitEmbed v) = ![(M.eval v).re, (M.eval v).im] := by
  obtain ⟨P, hw, hs, he⟩ := openMPS_packed_relu M
  refine ⟨P.toLayer NN.relu, P.toLayer_isReLUMLP, ?_, ?_, ?_, ?_⟩
  · simp only [IndexedMLP.toLayer_depth]
  · simpa only [IndexedMLP.toLayer_width] using hw
  · simpa only [IndexedMLP.toLayer_numNeurons] using hs
  · simpa only [IndexedMLP.toLayer_eval] using he

/-- Interpret the two real outputs of an ordinary feedforward network on a
binary vertex as a complex amplitude. -/
def reluAmplitude {n L : ℕ} (P : IndexedMLP n 2 L) (v : Fin n → Fin 2) : ℂ :=
  ⟨P.eval relu (bitEmbed v) 0, P.eval relu (bitEmbed v) 1⟩

theorem LinearTensorialRNN.toPackedReLU_amplitude {n D : ℕ} (R : LinearTensorialRNN n D) :
    reluAmplitude R.toPackedReLU = R.eval := by
  ext v : 1
  unfold reluAmplitude
  rw [R.toPackedReLU_spec.2.2]
  rfl

/-- Any binary tensor with maximum prefix rank r is a ReLU amplitude function
of width at most 4r + 3 and depth n. -/
theorem exists_relu_of_prefixRank {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) :
    ∃ P : IndexedMLP n 2 n, P.maxHiddenWidth ≤ 4 * prefixRank ψ + 3 ∧
      P.hiddenUnits = n * (4 * prefixRank ψ + 3) ∧ reluAmplitude P = ψ := by
  obtain ⟨R, hR⟩ := (linearTensorialRNN_iff_prefixRank_le ψ).mpr (le_refl _)
  exact ⟨R.toPackedReLU, R.toPackedReLU_spec.1, R.toPackedReLU_spec.2.1,
    R.toPackedReLU_amplitude.trans hR⟩

/-- Spectral decay across the prefix cuts controls the approximation error of
an ordinary real ReLU network of width 4D + 3 and depth n on the binary cube. -/
theorem exists_relu_error_le_sum_prefixTails {n D : ℕ}
    (ψ : EuclideanSpace ℂ (Fin n → Fin 2)) (hψ : ‖ψ‖ = 1) (hD : 1 ≤ D) :
    ∃ P : IndexedMLP n 2 n, P.maxHiddenWidth ≤ 4 * D + 3 ∧ P.hiddenUnits = n * (4 * D + 3) ∧
      WithLp.toLp 2 (reluAmplitude P) = prefixSpectralProjection D ψ ∧
      ‖WithLp.toLp 2 (reluAmplitude P) - ψ‖ ^ 2 ≤
        ∑ k ∈ Finset.Ico 1 n, schmidtTail ψ (prefixCut n k) D := by
  obtain ⟨R, hproj, herr⟩ := exists_linearRNN_error_le_sum_prefixTails ψ hψ hD
  refine ⟨R.toPackedReLU, R.toPackedReLU_spec.1, R.toPackedReLU_spec.2.1, ?_⟩
  simpa only [R.toPackedReLU_amplitude] using And.intro hproj herr

end
end RigorousNN.Autoregressive
