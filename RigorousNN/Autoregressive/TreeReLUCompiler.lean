/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TreeTensorNetwork
import RigorousNN.FNN.ProductApproximation

/-!
# ReLU simulation of Euclidean-contractive binary tensor trees

Every branch first forms all real pairwise products with one ReLU layer,
then contracts the resulting child tensor against the original coefficients.
The rescaled output stays inside the Euclidean unit ball, so local errors
add across internal vertices, including on a skew tree.
-/

namespace RigorousNN.Autoregressive.TreeTensor

open RigorousNN.FNN
open scoped BigOperators
noncomputable section

/-- Euclidean norm on a bond or a pair of bonds. -/
def bondNorm {ι : Type*} [Fintype ι] (x : ι → ℂ) : ℝ := ‖WithLp.toLp 2 x‖

private lemma bondNorm_nonneg {ι : Type*} [Fintype ι] (x : ι → ℂ) : 0 ≤ bondNorm x :=
  norm_nonneg _

private lemma bondNorm_sq {ι : Type*} [Fintype ι] (x : ι → ℂ) :
    bondNorm x ^ 2 = ∑ i, ‖x i‖ ^ 2 := EuclideanSpace.norm_sq_eq _

private lemma norm_coord_le {ι : Type*} [Fintype ι] (x : ι → ℂ) (i : ι) :
    ‖x i‖ ≤ bondNorm x := PiLp.norm_apply_le (WithLp.toLp 2 x) i

private lemma bondNorm_add_le {ι : Type*} [Fintype ι] (x y : ι → ℂ) :
    bondNorm (x + y) ≤ bondNorm x + bondNorm y := norm_add_le _ _

private lemma bondNorm_scale {ι : Type*} [Fintype ι] (a : ℝ) (x : ι → ℂ) :
    bondNorm (a • x) = |a| * bondNorm x := norm_smul a (WithLp.toLp 2 x)

private def outer {D : ℕ} (x y : Fin D → ℂ) (p : Fin D × Fin D) : ℂ := x p.1 * y p.2

private lemma bondNorm_outer {D : ℕ} (x y : Fin D → ℂ) :
    bondNorm (outer x y) = bondNorm x * bondNorm y := by
  apply (sq_eq_sq₀ (bondNorm_nonneg _) (mul_nonneg (bondNorm_nonneg _) (bondNorm_nonneg _))).mp
  simp only [mul_pow, bondNorm_sq, outer, Fintype.sum_prod_type, norm_mul, Finset.sum_mul,
    Finset.mul_sum]
  exact Finset.sum_comm

private lemma outer_diff {D : ℕ} (x y z w : Fin D → ℂ) :
    outer x y - outer z w = outer (x - z) y + outer z (y - w) := by ext i; simp [outer]; ring

/-- Apply the tensor at a branch to an arbitrary vector on the two child bonds. -/
def contractPairs {D : ℕ} (A : Fin D → Fin D → Fin D → ℂ)
    (z : Fin D × Fin D → ℂ) (j : Fin D) : ℂ := ∑ b, ∑ c, A j b c * z (b, c)

private lemma contract_sub {D : ℕ} (A : Fin D → Fin D → Fin D → ℂ) (x y : Fin D × Fin D → ℂ) :
    contractPairs A x - contractPairs A y = contractPairs A (x - y) := by
  ext j : 1
  simp [contractPairs, mul_sub, Finset.sum_sub_distrib]

/-- Each leaf is a vector of norm at most one for either input. Each branch
maps its two-bond Hilbert space into the parent bond with operator norm at most
one, as in a tree with isometric embeddings directed away from the root. -/
def Contractive {n D : ℕ} {S : Finset (Fin n)} (t : TreeTensor n D S) : Prop :=
  match t with
  | .leaf _ A => ∀ b, bondNorm (A b) ≤ 1
  | .branch _ l r A => l.Contractive ∧ r.Contractive ∧
    ∀ z, bondNorm (contractPairs A z) ≤ bondNorm z

private lemma features_branch {n D : ℕ} {L R : Finset (Fin n)} (hd : Disjoint L R)
    (l : TreeTensor n D L) (r : TreeTensor n D R) (A : Fin D → Fin D → Fin D → ℂ)
    (v : Fin n → Fin 2) :
    (TreeTensor.branch hd l r A).features v =
      contractPairs A (outer (l.features v) (r.features v)) := by
  ext j : 1
  change (∑ b, ∑ c, A j b c * l.features v b * r.features v c) = _
  simp only [contractPairs, outer, mul_assoc]

theorem Contractive.features_le_one {n D : ℕ} {S : Finset (Fin n)} {t : TreeTensor n D S}
    (ht : t.Contractive) (v : Fin n → Fin 2) : bondNorm (t.features v) ≤ 1 := by
  induction t with
  | leaf i A => exact ht (v i)
  | branch hd l r A il ir =>
    obtain ⟨hl, hr, hA⟩ := ht
    rw [features_branch]
    exact (hA _).trans ((bondNorm_outer ..).trans_le
      (by simpa using mul_le_mul (il hl) (ir hr) (bondNorm_nonneg _) zero_le_one))

private def reals {D : ℕ} (x : Fin D → ℂ) : Fin (D + D) → ℝ :=
  Fin.append (fun j => (x j).re) (fun j => (x j).im)

private def decode {D : ℕ} (u : Fin (D + D) → ℝ) (i : Fin D) : ℂ :=
  ⟨u (i.castAdd D), u (Fin.natAdd D i)⟩

private lemma reals_decode {D : ℕ} (u : Fin (D + D) → ℝ) : reals (decode u) = u := by
  ext i
  refine Fin.addCases (fun _ => ?_) (fun _ => ?_) i <;> simp only [reals, decode, Fin.append_left,
    Fin.append_right]

private lemma decode_reals {D : ℕ} (z : Fin D → ℂ) : decode (reals z) = z := by
  ext j : 1
  simp only [decode, reals, Fin.append_left, Fin.append_right]

private lemma reals_bounded {D : ℕ} (z : Fin D → ℂ) (hz : bondNorm z ≤ 1) (i : Fin (D + D)) :
    |reals z i| ≤ 1 := by
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · simpa only [reals, Fin.append_left] using
      (Complex.abs_re_le_norm _).trans ((norm_coord_le z j).trans hz)
  · simpa only [reals, Fin.append_right] using
      (Complex.abs_im_le_norm _).trans ((norm_coord_le z j).trans hz)

/-- Recombine four real products into one complex tensor product entry. -/
private def complexPairs {D : ℕ} (u : Fin ((D + D) * (D + D)) → ℝ) (p : Fin D × Fin D) : ℂ :=
  let atPair (a b : Fin (D + D)) := u (finProdFinEquiv (a, b))
  ⟨atPair (p.1.castAdd D) (p.2.castAdd D) - atPair (Fin.natAdd D p.1) (Fin.natAdd D p.2),
    atPair (p.1.castAdd D) (Fin.natAdd D p.2) + atPair (Fin.natAdd D p.1) (p.2.castAdd D)⟩

private lemma complexPairs_add {D : ℕ} (u v : Fin ((D + D) * (D + D)) → ℝ) :
    complexPairs (u + v) = complexPairs u + complexPairs v := by
  funext p
  apply Complex.ext <;> simp [complexPairs] <;> ring

private lemma complexPairs_smul {D : ℕ} (c : ℝ) (u : Fin ((D + D) * (D + D)) → ℝ) :
    complexPairs (c • u) = c • complexPairs u := by
  funext p
  apply Complex.ext <;> simp [complexPairs, mul_add, mul_sub]

private lemma contract_add {D : ℕ} (A : Fin D → Fin D → Fin D → ℂ) (u v : Fin D × Fin D → ℂ) :
    contractPairs A (u + v) = contractPairs A u + contractPairs A v := by
  ext j : 1
  simp [contractPairs, mul_add, Finset.sum_add_distrib]

private lemma contract_smul {D : ℕ} (A : Fin D → Fin D → Fin D → ℂ) (c : ℝ)
    (u : Fin D × Fin D → ℂ) : contractPairs A (c • u) = c • contractPairs A u := by
  ext j : 1
  simp [contractPairs, Finset.mul_sum, mul_left_comm]

private lemma reals_add {D : ℕ} (x y : Fin D → ℂ) : reals (x + y) = reals x + reals y := by
  ext i
  refine Fin.addCases (fun _ => ?_) (fun _ => ?_) i <;>
    simp only [reals, Pi.add_apply, Fin.append_left, Fin.append_right,
      Complex.add_re, Complex.add_im]

private lemma reals_smul {D : ℕ} (a : ℝ) (x : Fin D → ℂ) : reals (a • x) = a • reals x := by
  ext i
  refine Fin.addCases (fun _ => ?_) (fun _ => ?_) i <;>
    simp only [reals, Pi.smul_apply, Fin.append_left, Fin.append_right,
      Complex.smul_re, Complex.smul_im]

private def branchRead {D : ℕ} (A : Fin D → Fin D → Fin D → ℂ) (c : ℝ) :
    (Fin ((D + D) * (D + D)) → ℝ) →ₗ[ℝ] (Fin (D + D) → ℝ) where
  toFun u := reals (c • contractPairs A (complexPairs u))
  map_add' x y := by rw [complexPairs_add, contract_add, smul_add, reals_add]
  map_smul' a x := by rw [complexPairs_smul, contract_smul, smul_comm, reals_smul]; rfl

private lemma pairs_error {D : ℕ} {x y : Fin D → ℂ} {u : Fin ((D + D) * (D + D)) → ℝ} {δ : ℝ}
    (hδ : 0 ≤ δ) (h : ∀ i j, |u (finProdFinEquiv (i, j)) - reals x i * reals y j| ≤ δ) :
    bondNorm (complexPairs u - outer x y) ≤ (D : ℝ) * (4 * δ) := by
  have hcoord (p : Fin D × Fin D) : ‖(complexPairs u - outer x y) p‖ ≤ 4 * δ := by
    let b := p.1
    let c := p.2
    have hrr := abs_le.mp (h (b.castAdd D) (c.castAdd D))
    have hii := abs_le.mp (h (Fin.natAdd D b) (Fin.natAdd D c))
    have hri := abs_le.mp (h (b.castAdd D) (Fin.natAdd D c))
    have hir := abs_le.mp (h (Fin.natAdd D b) (c.castAdd D))
    simp only [reals, Fin.append_left, Fin.append_right] at hrr hii hri hir
    apply (Complex.norm_le_abs_re_add_abs_im _).trans
    change |(_ - _) - ((x b).re * (y c).re - (x b).im * (y c).im)| +
      |(_ + _) - ((x b).re * (y c).im + (x b).im * (y c).re)| ≤ _
    exact (add_le_add (abs_le.mpr ⟨by linarith, by linarith⟩)
      (abs_le.mpr ⟨by linarith, by linarith⟩)).trans_eq (show 2 * δ + 2 * δ = 4 * δ by ring)
  rw [← sq_le_sq₀ (bondNorm_nonneg _) (by positivity), bondNorm_sq]
  calc ∑ p, ‖(complexPairs u - outer x y) p‖^2 ≤ ∑ _p : Fin D × Fin D, (4 * δ) ^ 2 :=
         Finset.sum_le_sum fun p _ => sq_le_sq₀ (norm_nonneg _) (by positivity) |>.mpr (hcoord p)
       _ = _ := by simp; ring

private lemma norm_triangle {ι : Type*} [Fintype ι] (x y z : ι → ℂ) :
    bondNorm (x - z) ≤ bondNorm (x - y) + bondNorm (y - z) := by
  simpa only [sub_add_sub_cancel] using bondNorm_add_le (x - y) (y - z)

private lemma damp {ι : Type*} [Fintype ι] (x y : ι → ℂ) (δ : ℝ) (hδ : 0 ≤ δ)
    (hy : bondNorm y ≤ 1) (he : bondNorm (x - y) ≤ δ) :
    bondNorm ((1 + δ)⁻¹ • x) ≤ 1 ∧ bondNorm ((1 + δ)⁻¹ • x - y) ≤ 2 * δ := by
  have hpos : 0 < 1 + δ := by linarith
  have hx : bondNorm x ≤ 1 + δ := by
    have h := bondNorm_add_le (x - y) y
    rw [sub_add_cancel] at h
    linarith
  have hunit : bondNorm ((1 + δ)⁻¹ • x) ≤ 1 := by
    rw [bondNorm_scale, abs_of_pos (inv_pos.mpr hpos), inv_mul_le_iff₀ hpos]
    simpa using hx
  have hcoeff : (1 + δ)⁻¹ - 1 = -δ * (1 + δ)⁻¹ := by field_simp; ring
  have hscale : (1 + δ)⁻¹ • x - x = (-δ) • ((1 + δ)⁻¹ • x) := by
    rw [smul_smul, ← hcoeff, sub_smul, one_smul]
  refine ⟨hunit, (norm_triangle _ x y).trans ?_⟩
  rw [hscale, bondNorm_scale, abs_neg, abs_of_nonneg hδ]
  nlinarith [mul_le_mul_of_nonneg_left hunit hδ]

/-- Uniform real outer-product error on unit cubes at a given bond dimension. -/
def Pairwise {D d : ℕ} (U : IndexedMLP ((D + D) + (D + D)) ((D + D) * (D + D)) d) (η : ℝ) : Prop :=
  ∀ x y, (∀ i, |x i| ≤ 1) → (∀ j, |y j| ≤ 1) → ∀ i j,
    |U.eval relu (Fin.append x y) (finProdFinEquiv (i, j)) - x i * y j| ≤ η

private theorem exists_merge {D d : ℕ} (U : IndexedMLP ((D + D) + (D + D)) ((D + D) * (D + D)) d)
    (η : ℝ) (hη : 0 ≤ η) (hprod : Pairwise U η) (A : Fin D → Fin D → Fin D → ℂ)
    (hA : ∀ z, bondNorm (contractPairs A z) ≤ bondNorm z) :
    ∃ P : IndexedMLP ((D + D) + (D + D)) (D + D) d, P.hiddenUnits = U.hiddenUnits ∧
      ∀ x y, bondNorm x ≤ 1 → bondNorm y ≤ 1 →
        let z := decode (P.eval relu (Fin.append (reals x) (reals y)))
        bondNorm z ≤ 1 ∧ bondNorm (z - contractPairs A (outer x y)) ≤ 2 * (D * (4 * η)) := by
  let δ : ℝ := D * (4 * η)
  let f := AffineParams.fromLinear (branchRead A (1 + δ)⁻¹)
  obtain ⟨P, hs, hp⟩ := U.exists_readout f
  refine ⟨P, hs, fun x y hx hy => ?_⟩
  let u := U.eval relu (Fin.append (reals x) (reals y))
  have he : bondNorm (complexPairs u - outer x y) ≤ δ :=
    pairs_error hη (hprod _ _ (reals_bounded x hx) (reals_bounded y hy))
  have he' : bondNorm (contractPairs A (complexPairs u) - contractPairs A (outer x y)) ≤ δ := by
    rw [contract_sub]
    exact (hA _).trans he
  have hxy : bondNorm (contractPairs A (outer x y)) ≤ 1 := by
    apply (hA _).trans
    rw [bondNorm_outer]
    simpa using mul_le_mul hx hy (bondNorm_nonneg _) zero_le_one
  simp only [hp, f, AffineParams.eval_fromLinear]
  change bondNorm (decode (reals _)) ≤ 1 ∧ bondNorm (decode (reals _) - _) ≤ _
  rw [decode_reals]
  exact damp _ _ δ (by dsimp [δ]; positivity) hxy he'


private theorem propagate_error {D : ℕ} (A : Fin D → Fin D → Fin D → ℂ)
    (hA : ∀ z, bondNorm (contractPairs A z) ≤ bondNorm z) (x y x' y' : Fin D → ℂ)
    (hx : bondNorm x ≤ 1) (hy' : bondNorm y' ≤ 1) :
    bondNorm (contractPairs A (outer x' y') - contractPairs A (outer x y)) ≤
      bondNorm (x'-x) + bondNorm (y'-y) := by
  rw [contract_sub]
  apply (hA _).trans
  rw [outer_diff]
  apply (bondNorm_add_le ..).trans
  rw [bondNorm_outer, bondNorm_outer]
  have h₁ := mul_le_mul_of_nonneg_left hy' (bondNorm_nonneg (x'-x))
  have h₂ := mul_le_mul_of_nonneg_right hx (bondNorm_nonneg (y'-y))
  linarith

/-- Number of tensor contractions on the longest leaf-to-root path. -/
def height {n D : ℕ} {S : Finset (Fin n)} (t : TreeTensor n D S) : ℕ :=
  match t with
  | .leaf _ _ => 0
  | .branch _ l r _ => 1 + max l.height r.height

/-- Number of internal vertices. -/
def branchCount {n D : ℕ} {S : Finset (Fin n)} (t : TreeTensor n D S) : ℕ :=
  match t with
  | .leaf _ _ => 0
  | .branch _ l r _ => l.branchCount + r.branchCount + 1

theorem branchCount_add_one {n D : ℕ} {S : Finset (Fin n)} (t : TreeTensor n D S) :
    t.branchCount + 1 = S.card := by
  induction t with
  | leaf _ _ => simp [branchCount]
  | branch hd _ _ _ hl hr =>
    rw [branchCount, Finset.card_union_of_disjoint hd, ← hl, ← hr]
    omega

private lemma height_le_count {n D : ℕ} {S : Finset (Fin n)} (t : TreeTensor n D S) :
    t.height ≤ t.branchCount := by
  induction t with
  | leaf _ _ => rfl
  | branch hd l r A hl hr => simp only [height, branchCount]; omega

private theorem padded {n d L : ℕ} (P : IndexedMLP n d L) (k : ℕ) :
    ∃ Q : IndexedMLP n d (L + k), Q.hiddenUnits = P.hiddenUnits + 2 * d * k ∧
      ∀ x, Q.eval relu x = P.eval relu x := by
  induction k with
  | zero => exact ⟨P, by simp, fun _ => rfl⟩
  | succ k ih =>
    obtain ⟨Q, hs, hq⟩ := ih
    suffices ∃ V : IndexedMLP n d (1 + (L + k)), V.hiddenUnits = P.hiddenUnits + 2 * d * (k + 1) ∧
        ∀ x, V.eval relu x = P.eval relu x by
      rwa [show 1 + (L + k) = L + (k + 1) by omega] at this
    refine ⟨(IndexedMLP.reluId d).comp Q, ?_, fun x => ?_⟩
    · rw [IndexedMLP.hiddenUnits_comp, hs]
      simp only [IndexedMLP.reluId, IndexedMLP.hiddenUnits]
      ring
    · rw [IndexedMLP.eval_comp, IndexedMLP.eval_reluId, hq]

private theorem padTo {n d L H : ℕ} (P : IndexedMLP n d L) (h : L ≤ H) :
    ∃ Q : IndexedMLP n d H, Q.hiddenUnits = P.hiddenUnits + 2 * d * (H - L) ∧
      ∀ x, Q.eval relu x = P.eval relu x := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
  simpa using padded P k

private def leafLayer {n D : ℕ} (i : Fin n) (A : Fin 2 → Fin D → ℂ) : AffineParams n (D + D) :=
  ⟨fun j k => if k = i then reals (A 1) j - reals (A 0) j else 0, reals (A 0)⟩

private lemma leafLayer_eval {n D : ℕ} (i : Fin n) (A : Fin 2 → Fin D → ℂ) (v : Fin n → Fin 2) :
    (leafLayer i A).eval (bitEmbed v) = reals (A (v i)) := by
  ext j
  simp only [leafLayer, AffineParams.eval_eq, ite_mul, zero_mul, Finset.sum_ite_eq',
    Finset.mem_univ, ite_true, bitEmbed]
  rcases show v i = 0 ∨ v i = 1 by omega with h | h <;> simp [h]

private lemma sizeMerge (l r D H d u v : ℕ) (h : u + v ≤ (l + r) * d) :
    H + (l * H + 4 * D * d * l ^ 2 + 2 * (D + D) * u
      + (r * H + 4 * D * d * r ^ 2 + 2 * (D + D) * v)) ≤
      (l + r + 1) * H + 4 * D * d * (l + r + 1) ^ 2 := by
  calc _ = (l + r + 1) * H + 4 * D * (d * l ^ 2 + d * r ^ 2 + u + v) := by ring
       _ ≤ (l + r + 1) * H + 4 * D * (d * (l + r + 1) ^ 2) := by
         apply Nat.add_le_add_left (Nat.mul_le_mul_left _ _) _
         nlinarith only [h, Nat.zero_le (l * r * d), Nat.zero_le (l * d),
           Nat.zero_le (r * d), Nat.zero_le d]
       _ = _ := by ring

/-- Intermediate feature vectors can be approximated while preserving their
unit-ball invariant. -/
private theorem featureNetwork {n D d : ℕ} {S : Finset (Fin n)}
    (U : IndexedMLP ((D + D) + (D + D)) ((D + D) * (D + D)) d) (η : ℝ) (hη : 0 ≤ η)
    (hu : Pairwise U η) (t : TreeTensor n D S) (ht : t.Contractive) :
    ∃ F : IndexedMLP n (D + D) (t.height * d),
      F.hiddenUnits ≤ t.branchCount * U.hiddenUnits + 4 * D * d * t.branchCount ^ 2 ∧
      ∀ v, let z := decode (F.eval relu (bitEmbed v))
           bondNorm z ≤ 1 ∧ bondNorm (z - t.features v) ≤
             t.branchCount * (2 * (D * (4 * η))) := by
  induction t with
  | leaf i A =>
    rw [height, Nat.zero_mul]
    refine ⟨.affine (leafLayer i A), by simp [IndexedMLP.hiddenUnits, branchCount], fun v => ?_⟩
    simp only [IndexedMLP.eval_affine, leafLayer_eval, decode_reals, features, sub_self,
      branchCount, Nat.cast_zero, zero_mul]
    exact ⟨ht (v i), by simp [bondNorm]⟩
  | @branch L R hd l r A il ir =>
    obtain ⟨hl, hr, hA⟩ := ht
    obtain ⟨Fl, hlSize, hFl⟩ := il hl
    obtain ⟨Fr, hrSize, hFr⟩ := ir hr
    let H := max (l.height * d) (r.height * d)
    obtain ⟨Ql, hql, hel⟩ := padTo Fl (le_max_left (l.height * d) (r.height * d))
    obtain ⟨Qr, hqr, her⟩ := padTo Fr (le_max_right (l.height * d) (r.height * d))
    obtain ⟨P, hPs, hP⟩ := exists_merge U η hη hu A hA
    rw [height, Nat.add_mul, Nat.one_mul, max_mul_of_nonneg _ _ (Nat.zero_le d)]
    refine ⟨P.comp (Ql.fork Qr), ?_, fun v => ?_⟩
    · rw [IndexedMLP.hiddenUnits_comp, IndexedMLP.hiddenUnits_fork, hPs, hql, hqr, branchCount]
      let u := H - l.height * d
      let w := H - r.height * d
      have hpad : u + w ≤ (l.branchCount + r.branchCount) * d := by
        have := Nat.mul_le_mul_right d (height_le_count l)
        have := Nat.mul_le_mul_right d (height_le_count r)
        dsimp [u, w, H]
        rw [Nat.add_mul]
        omega
      exact (Nat.add_le_add_left (Nat.add_le_add (Nat.add_le_add_right hlSize _)
        (Nat.add_le_add_right hrSize _)) _).trans (sizeMerge _ _ _ _ d u w hpad)
    · let x := decode (Fl.eval relu (bitEmbed v))
      let y := decode (Fr.eval relu (bitEmbed v))
      have hx := hFl v
      have hy := hFr v
      change bondNorm x ≤ 1 ∧ _ at hx
      change bondNorm y ≤ 1 ∧ _ at hy
      have hp := hP x y hx.1 hy.1
      simp only [IndexedMLP.eval_comp, IndexedMLP.eval_fork, hel, her, features_branch]
      rw [← reals_decode (Fl.eval relu (bitEmbed v)), ← reals_decode (Fr.eval relu (bitEmbed v))]
      refine ⟨hp.1, (norm_triangle _ (contractPairs A (outer x y)) _).trans ?_⟩
      apply (add_le_add hp.2 (propagate_error A hA _ _ x y (hl.features_le_one v) hy.1)).trans
      apply (add_le_add le_rfl (add_le_add hx.2 hy.2)).trans_eq
      simp only [branchCount, Nat.cast_add, Nat.cast_one]
      ring

private def boundaryFunctional {D : ℕ} (b : Fin D → ℂ) (u : Fin D → ℂ) : ℂ := ∑ i, b i * u i

private lemma boundaryFunctional_le {D : ℕ} (b u : Fin D → ℂ) :
    ‖boundaryFunctional b u‖ ≤ bondNorm b * bondNorm u := by
  calc ‖boundaryFunctional b u‖ ≤ ∑ i, ‖b i * u i‖ := norm_sum_le _ _
       _ = ∑ i, ‖b i‖ * ‖u i‖ := Finset.sum_congr rfl fun _ _ => norm_mul ..
       _ ≤ _ := by
         simpa only [bondNorm, EuclideanSpace.norm_eq] using
           Real.sum_mul_le_sqrt_mul_sqrt Finset.univ (fun i => ‖b i‖) (fun i => ‖u i‖)

private def boundaryMap {D : ℕ} (b : Fin D → ℂ) :
    (Fin (D + D) → ℝ) →ₗ[ℝ] (Fin 2 → ℝ) where
  toFun x := ![(boundaryFunctional b (decode x)).re, (boundaryFunctional b (decode x)).im]
  map_add' x y := by
    have he : decode (x + y) = decode x + decode y := by funext j; rfl
    have hz : boundaryFunctional b (decode (x + y)) =
        boundaryFunctional b (decode x) + boundaryFunctional b (decode y) := by
      simp [he, boundaryFunctional, mul_add, Finset.sum_add_distrib]
    ext i
    fin_cases i <;> simp [hz]
  map_smul' c x := by
    have he : decode (c • x) = c • decode x := by
      funext j
      apply Complex.ext <;> simp [decode, Complex.mul_re, Complex.mul_im]
    have hz : boundaryFunctional b (decode (c • x)) = c • boundaryFunctional b (decode x) := by
      simp [he, boundaryFunctional, Finset.mul_sum, mul_left_comm]
    ext i
    fin_cases i <;> simp [hz, Complex.mul_re, Complex.mul_im]

/-- Compile a contractive tree with any ReLU approximation to real outer products.
Depth and hidden-unit costs account for running child branches in parallel. -/
theorem exists_relu_from_outer_product {n D d : ℕ} {S : Finset (Fin n)}
    (U : IndexedMLP ((D + D) + (D + D)) ((D + D) * (D + D)) d) (η : ℝ) (hη : 0 ≤ η)
    (hu : Pairwise U η) (t : TreeTensor n D S) (ht : t.Contractive) (b : Fin D → ℂ) :
    ∃ F : IndexedMLP n 2 (t.height * d),
      F.hiddenUnits ≤ t.branchCount * U.hiddenUnits + 4 * D * d * t.branchCount ^ 2 ∧
      ∀ v, let out := F.eval relu (bitEmbed v)
           ‖(⟨out 0, out 1⟩ : ℂ) - t.eval b v‖ ≤
             bondNorm b * (t.branchCount * (2 * (D * (4 * η)))) := by
  obtain ⟨P, hs, he⟩ := featureNetwork U η hη hu t ht
  obtain ⟨F, hsize, hF⟩ := P.exists_readout (AffineParams.fromLinear (boundaryMap b))
  refine ⟨F, hsize.trans_le hs, fun v => ?_⟩
  let z := decode (P.eval relu (bitEmbed v))
  simp only [hF, AffineParams.eval_fromLinear]
  change ‖boundaryFunctional b z - boundaryFunctional b (t.features v)‖ ≤ _
  rw [show boundaryFunctional b z - boundaryFunctional b (t.features v) =
    boundaryFunctional b (z - t.features v) by
      simp [boundaryFunctional, mul_sub, Finset.sum_sub_distrib]]
  apply (boundaryFunctional_le ..).trans
  apply mul_le_mul_of_nonneg_left _ (bondNorm_nonneg _)
  exact (he v).2

/-- A Euclidean-contractive binary TTN admits an ordinary ReLU approximation
at its own tree height. For B internal vertices and resolution N, at most
8BD²(N+2) + 4DB² neurons suffice. The error is uniform over all binary
configurations and scales linearly with the root boundary norm. -/
theorem exists_relu_approx {n D N : ℕ} {S : Finset (Fin n)} (hN : 1 ≤ N)
    (t : TreeTensor n D S) (ht : t.Contractive) (b : Fin D → ℂ) :
    ∃ F : IndexedMLP n 2 t.height,
      F.hiddenUnits ≤ 8 * t.branchCount * D ^ 2 * (N + 2) + 4 * D * t.branchCount ^ 2 ∧
      ∀ v, let out := F.eval relu (bitEmbed v)
           ‖(⟨out 0, out 1⟩ : ℂ) - t.eval b v‖ ≤
             bondNorm b * (64 * t.branchCount * D / (N : ℝ)) := by
  obtain ⟨U, hU, hu⟩ := exists_relu_outer_product (D + D) (D + D) N hN
  have hh := exists_relu_from_outer_product U _ (by positivity) hu t ht b
  rw [Nat.mul_one] at hh
  obtain ⟨F, hs, he⟩ := hh
  refine ⟨F, hs.trans_eq (by rw [hU]; ring), fun v => (he v).trans_eq ?_⟩
  ring

/-- A resolution chosen from the desired positive error gives an explicit
polynomial hidden-unit bound, including a zero boundary and a single leaf. -/
theorem exists_relu_uniform {n D : ℕ} {S : Finset (Fin n)} (t : TreeTensor n D S)
    (ht : t.Contractive) (b : Fin D → ℂ) (ε : ℝ) (hε : 0 < ε) :
    ∃ F : IndexedMLP n 2 t.height, F.hiddenUnits ≤
      8 * t.branchCount * D ^ 2 * (⌈bondNorm b * 64 * t.branchCount * D / ε⌉₊ + 3)
        + 4 * D * t.branchCount ^ 2 ∧
      ∀ v, let out := F.eval relu (bitEmbed v)
           ‖(⟨out 0, out 1⟩ : ℂ) - t.eval b v‖ ≤ ε := by
  let a := bondNorm b * 64 * t.branchCount * D
  let N := ⌈a / ε⌉₊ + 1
  obtain ⟨F, hs, he⟩ := exists_relu_approx (N := N) (by dsimp [N]; omega) t ht b
  refine ⟨F, hs, fun v => (he v).trans ?_⟩
  have hpos : 0 < (N : ℝ) := by dsimp [N]; positivity
  have hN : a / ε ≤ (N : ℝ) := (Nat.le_ceil _).trans (by dsimp [N]; push_cast; linarith)
  rw [← mul_div_assoc]
  apply (div_le_iff₀ hpos).mpr
  have := (div_le_iff₀ hε).mp hN
  dsimp [a] at this
  nlinarith

end
end RigorousNN.Autoregressive.TreeTensor
