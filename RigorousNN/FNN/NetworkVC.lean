/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.DeepNarrow
import RigorousNN.FNN.DepthLowerBoundC2
import RigorousNN.FNN.SignPatterns

/-!
# VC Dimension of ReLU Networks

A ReLU network with a fixed architecture (`ReLUArchitecture`) and variable weights shatters a set
of `m` points if its comparisons with given thresholds realize all subsets (`Shatters`).

If the set of active units is fixed, the input of each unit is a polynomial in the weights
(`prePoly`, `value_eq_relu`), of degree at most the number of layers. So the number of subsets is
bounded by the number of sign patterns of these polynomials (`SignPatterns`).

* `Shatters.card_le`: `m ≤ 12 W²` for `W` weights. All sets of active units are considered at once
  (Goldberg and Jerrum 1995; Anthony and Bartlett, *Neural Network Learning*, Theorem 8.7).
* `Shatters.card_le_of_depth`: `m = O(W L log (W L))` for `L` hidden layers. The activation patterns
  are counted layer by layer (Bartlett, Maiorov, and Meir 1998). Theorem 8.8 of Anthony and Bartlett
  has the weaker bound `O(W L² log W)`.
-/

open scoped BigOperators
open MvPolynomial
namespace RigorousNN.FNN

/-- The number of values on `Z` of a function that depends only on the signs of polynomials. -/
lemma card_image_le_of_signs {ι κ T : Type*} [Fintype ι] [Fintype κ] [DecidableEq T]
    (f : κ → MvPolynomial ι ℝ) {D : ℕ} (hD : ∀ j, (f j).totalDegree ≤ D)
    (Z : Finset (ι → ℝ)) (Φ : (ι → ℝ) → T)
    (h : ∀ x ∈ Z, ∀ y ∈ Z, (∀ j, 0 < eval x (f j) ↔ 0 < eval y (f j)) → Φ x = Φ y) :
    (Z.image Φ).card ≤ (Fintype.card κ * D + 2) ^ Fintype.card ι := by
  classical
  obtain ⟨Z', hZ', hinj, himg⟩ : ∃ Z' ⊆ Z, Set.InjOn Φ Z' ∧ Z'.image Φ = Z.image Φ := by
    have hr : ∀ t ∈ Z.image Φ, ∃ z ∈ Z, Φ z = t := fun t ht => Finset.mem_image.1 ht
    choose! g hg hgt using hr
    refine ⟨(Z.image Φ).image g, fun z hz => ?_, ?_, ?_⟩
    · obtain ⟨t, ht, rfl⟩ := Finset.mem_image.1 hz; exact hg t ht
    · intro a ha b hb hab
      obtain ⟨t, ht, rfl⟩ := Finset.mem_image.1 (Finset.mem_coe.1 ha)
      obtain ⟨u, hu, rfl⟩ := Finset.mem_image.1 (Finset.mem_coe.1 hb)
      rw [hgt t ht, hgt u hu] at hab; rw [hab]
    · rw [Finset.image_image]
      exact (Finset.image_congr fun t ht => hgt t (Finset.mem_coe.1 ht)).trans Finset.image_id
  rw [← himg, Finset.card_image_of_injOn hinj]
  exact card_sign_patterns_le f hD Z' fun x hx y hy hxy =>
    hinj hx hy (h x (hZ' hx) y (hZ' hy) hxy)

/-- The architecture of a ReLU network with `d` inputs, `N` hidden units, and one affine output
unit: the graph without the weights. -/
structure ReLUArchitecture (d N : ℕ) where
  /-- The layer of a hidden unit, counted from `0`. -/
  layer : Fin N → ℕ
  /-- The number of connections into a hidden unit. -/
  arity : Fin N → ℕ
  /-- The inputs and hidden units connected to a hidden unit. -/
  parent : (v : Fin N) → Fin (arity v) → Fin d ⊕ Fin N
  /-- Connections increase the layer. -/
  layer_lt : ∀ v i u, parent v i = Sum.inr u → layer u < layer v
  /-- The number of connections into the output unit. -/
  outArity : ℕ
  /-- The inputs and hidden units connected to the output unit. -/
  outParent : Fin outArity → Fin d ⊕ Fin N

namespace ReLUArchitecture
variable {d N : ℕ} (A : ReLUArchitecture d N)

/-- The weights: one for each connection and one bias (`none`) for each computation unit. -/
abbrev Param : Type := (Σ v, Option (Fin (A.arity v))) ⊕ Option (Fin A.outArity)

/-- The number of weights. -/
def numWeights : ℕ := (∑ v, (A.arity v + 1)) + (A.outArity + 1)

lemma card_param : Fintype.card A.Param = A.numWeights := by simp [Param, numWeights]

lemma units_le_numWeights : N + 1 ≤ A.numWeights := by
  simp only [numWeights, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, smul_eq_mul, mul_one]
  omega

/-- The network with the weights `w`. -/
noncomputable def toNetwork (w : A.Param → ℝ) : ReLUNetwork d N where
  hidden :=
    { layer := A.layer
      arity := A.arity
      parent := A.parent
      gate := fun v y => NN.relu ((∑ i, w (.inl ⟨v, some i⟩) * y i) + w (.inl ⟨v, none⟩))
      layer_lt := A.layer_lt }
  weight := fun v i => w (.inl ⟨v, some i⟩)
  bias := fun v => w (.inl ⟨v, none⟩)
  gate_eq := fun _ _ => rfl
  outArity := A.outArity
  outParent := A.outParent
  outWeight := fun i => w (.inr (some i))
  outBias := w (.inr none)

/-- The function computed by the network with the weights `w`. -/
noncomputable def eval (w : A.Param → ℝ) (x : Fin d → ℝ) : ℝ := (A.toNetwork w).eval x

/-- The value of a hidden unit. -/
noncomputable def value (w : A.Param → ℝ) (x : Fin d → ℝ) (v : Fin N) : ℝ :=
  (A.toNetwork w).hidden.value x v

/-- The input of a hidden unit as a polynomial in the weights, if exactly the units in `σ` are
active. -/
noncomputable def prePoly (x : Fin d → ℝ) (σ : Finset (Fin N)) (v : Fin N) :
    MvPolynomial A.Param ℝ :=
  (∑ i, X (.inl ⟨v, some i⟩) *
    match _h : A.parent v i with
    | .inl j => C (x j)
    | .inr u => if u ∈ σ then prePoly x σ u else 0) + X (.inl ⟨v, none⟩)
termination_by A.layer v
decreasing_by exact A.layer_lt v i u _h

lemma prePoly_eq (x : Fin d → ℝ) (σ : Finset (Fin N)) (v : Fin N) :
    A.prePoly x σ v = (∑ i, X (.inl ⟨v, some i⟩) * Sum.elim (fun j => C (x j))
      (fun u => if u ∈ σ then A.prePoly x σ u else 0) (A.parent v i)) + X (.inl ⟨v, none⟩) := by
  rw [prePoly]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  split <;> simp_all

/-- The output as a polynomial in the weights, if exactly the units in `σ` are active. -/
noncomputable def outPoly (x : Fin d → ℝ) (σ : Finset (Fin N)) : MvPolynomial A.Param ℝ :=
  (∑ i, X (.inr (some i)) * Sum.elim (fun j => C (x j))
      (fun u => if u ∈ σ then A.prePoly x σ u else 0) (A.outParent i)) + X (.inr none)

lemma totalDegree_sum_X_mul {P ι : Type*} [Fintype ι] (e : ι → P) (o : P)
    (q : ι → MvPolynomial P ℝ) {D : ℕ} (hq : ∀ i, (q i).totalDegree ≤ D) :
    ((∑ i, X (e i) * q i) + X o).totalDegree ≤ D + 1 := by
  refine (totalDegree_add _ _).trans (max_le (totalDegree_finsetSum_le fun i _ => ?_) (by simp))
  refine (totalDegree_mul _ _).trans ?_
  rw [totalDegree_X]; have := hq i; omega

lemma totalDegree_prePoly {ρ : Fin N → ℕ} (hρ : ∀ v i u, A.parent v i = .inr u → ρ u < ρ v)
    (x : Fin d → ℝ) (σ : Finset (Fin N)) (v : Fin N) :
    (A.prePoly x σ v).totalDegree ≤ ρ v + 1 := by
  induction hl : ρ v using Nat.strong_induction_on generalizing v with
  | _ l ih =>
    rw [prePoly_eq]
    refine totalDegree_sum_X_mul _ _ _ fun i => ?_
    cases hp : A.parent v i with
    | inl j => simp
    | inr u =>
      have hu := hρ v i u hp
      simp only [Sum.elim_inr]
      split_ifs
      · have := ih (ρ u) (by omega) u rfl; omega
      · simp

lemma totalDegree_outPoly {D : ℕ} (x : Fin d → ℝ) (σ : Finset (Fin N))
    (h : ∀ v, (A.prePoly x σ v).totalDegree ≤ D) : (A.outPoly x σ).totalDegree ≤ D + 1 := by
  refine totalDegree_sum_X_mul _ _ _ fun i => ?_
  cases A.outParent i with
  | inl j => simp
  | inr u => simp only [Sum.elim_inr]; split_ifs <;> simp [h]

/-- If `σ` contains the active units of the layers below `l`, then the units up to layer `l` are
computed by `prePoly`. -/
lemma value_eq_relu {w : A.Param → ℝ} {x : Fin d → ℝ} {σ : Finset (Fin N)} {l : ℕ}
    (h : ∀ u, A.layer u < l → (u ∈ σ ↔ 0 < A.value w x u)) (v : Fin N) (hv : A.layer v ≤ l) :
    A.value w x v = NN.relu (MvPolynomial.eval w (A.prePoly x σ v)) := by
  induction hl : A.layer v using Nat.strong_induction_on generalizing v with
  | _ k ih =>
    rw [value, SemialgebraicNetwork.value_eq, prePoly_eq]
    simp only [toNetwork, map_add, map_sum, map_mul, eval_X]
    congr 2
    refine Finset.sum_congr rfl fun i _ => ?_
    congr 1
    cases hp : A.parent v i with
    | inl j => simp
    | inr u =>
      have hu := A.layer_lt v i u hp
      have h1 := ih _ (hl ▸ hu) u (by omega) rfl
      have h2 := h u (by omega)
      change A.value w x u = _
      simp only [Sum.elim_inr]
      split_ifs with hs
      · have h3 := h2.1 hs
        rw [h1] at h3 ⊢
        rcases le_total (MvPolynomial.eval w (A.prePoly x σ u)) 0 with h4 | h4
        · rw [NN.relu_of_nonpos h4] at h3; exact absurd h3 (lt_irrefl _)
        · rw [NN.relu_of_nonneg h4]
      · have h3 : A.value w x u ≤ 0 := not_lt.1 fun h => hs (h2.2 h)
        rw [map_zero]
        refine le_antisymm h3 ?_
        rw [h1]; exact relu_nonneg _

lemma relu_pos_iff {t : ℝ} : 0 < NN.relu t ↔ 0 < t := by
  rcases le_total t 0 with h | h
  · rw [NN.relu_of_nonpos h]; exact iff_of_false (lt_irrefl _) h.not_gt
  · rw [NN.relu_of_nonneg h]

lemma eval_eq_outPoly {w : A.Param → ℝ} {x : Fin d → ℝ} {σ : Finset (Fin N)}
    (h : ∀ u, u ∈ σ ↔ 0 < A.value w x u) :
    A.eval w x = MvPolynomial.eval w (A.outPoly x σ) := by
  have hv := fun v => A.value_eq_relu (l := A.layer v) (fun u _ => h u) v le_rfl
  rw [eval, ReLUNetwork.eval, outPoly]
  simp only [toNetwork, map_add, map_sum, map_mul, eval_X]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  cases A.outParent i with
  | inl j => simp
  | inr u =>
    change A.value w x u = _
    simp only [Sum.elim_inr]
    split_ifs with hs
    · have h3 := (h u).1 hs
      rw [hv u] at h3 ⊢
      exact NN.relu_of_nonneg (relu_pos_iff.1 h3).le
    · have h3 : ¬ 0 < A.value w x u := fun h' => hs ((h u).2 h')
      rw [hv u, relu_pos_iff] at h3
      rw [map_zero, hv u, NN.relu_of_nonpos (not_lt.1 h3)]

/-- The networks with the architecture `A`, compared with the threshold `θ j` at the point `x j`,
realize all subsets of the points. -/
def Shatters {m : ℕ} (θ : Fin m → ℝ) (x : Fin m → Fin d → ℝ) : Prop :=
  ∀ S : Finset (Fin m), ∃ w, ∀ j, j ∈ S ↔ θ j < A.eval w (x j)

variable {A} {m : ℕ} {θ : Fin m → ℝ} {x : Fin m → Fin d → ℝ}

/-- The subset realized by the weights `w`. -/
noncomputable def dichotomy (A : ReLUArchitecture d N) (θ : Fin m → ℝ) (x : Fin m → Fin d → ℝ)
    (w : A.Param → ℝ) : Finset (Fin m) := by
  classical exact Finset.univ.filter fun j => θ j < A.eval w (x j)

lemma Shatters.exists_finset (h : A.Shatters θ x) :
    ∃ Z : Finset (A.Param → ℝ), (Z.image (A.dichotomy θ x)).card = 2 ^ m := by
  classical
  choose w hw using h
  refine ⟨Finset.univ.image w, ?_⟩
  have : ∀ S, A.dichotomy θ x (w S) = S := fun S => by ext j; simp [dichotomy, hw S j]
  rw [Finset.image_image, show A.dichotomy θ x ∘ w = id from funext this, Finset.image_id]
  simp

lemma Shatters.two_pow_le (h : A.Shatters θ x) :
    2 ^ m ≤ (m * (2 ^ N * (N + 1)) * (N + 1) + 2) ^ A.numWeights := by
  classical
  obtain ⟨Z, hZ⟩ := h.exists_finset
  let f : Fin m × Finset (Fin N) × Option (Fin N) → MvPolynomial A.Param ℝ := fun a =>
    a.2.2.elim (A.outPoly (x a.1) a.2.1 - C (θ a.1)) fun v => A.prePoly (x a.1) a.2.1 v
  let ρ : Fin N → ℕ := fun v => (Finset.univ.filter fun u => A.layer u < A.layer v).card
  have hρ : ∀ v i u, A.parent v i = .inr u → ρ u < ρ v := fun v i u hp => by
    have hu := A.layer_lt v i u hp
    refine Finset.card_lt_card ⟨fun t ht => ?_, fun hsub => ?_⟩
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and] at ht ⊢; omega
    · have : u ∈ Finset.univ.filter fun t => A.layer t < A.layer u := hsub (by simpa using hu)
      simp at this
  have hρN : ∀ v, ρ v + 1 ≤ N := fun v => by
    have : ρ v < Fintype.card (Fin N) := Finset.card_lt_univ_of_notMem (x := v) (by simp)
    simpa using this
  have hpre : ∀ y σ v, (A.prePoly y σ v).totalDegree ≤ N := fun y σ v =>
    (A.totalDegree_prePoly hρ y σ v).trans (hρN v)
  have hdeg : ∀ a, (f a).totalDegree ≤ N + 1 := by
    rintro ⟨j, σ, _ | v⟩
    · exact (totalDegree_sub _ _).trans (max_le (A.totalDegree_outPoly _ _ (hpre _ _)) (by simp))
    · exact (hpre _ _ _).trans (Nat.le_succ _)
  have hcard := card_image_le_of_signs f hdeg Z (A.dichotomy θ x) (fun w _ w' _ hs => by
    ext j
    let σ : Finset (Fin N) := Finset.univ.filter fun v => 0 < A.value w (x j) v
    have h1 : ∀ u, u ∈ σ ↔ 0 < A.value w (x j) u := fun u => by simp [σ]
    have h2 : ∀ l, ∀ u, A.layer u < l → (u ∈ σ ↔ 0 < A.value w' (x j) u) := by
      intro l
      induction l with
      | zero => exact fun u hu => absurd hu (Nat.not_lt_zero _)
      | succ l ih =>
        intro u hu
        rw [h1 u, A.value_eq_relu (l := A.layer u) (fun u _ => h1 u) u le_rfl,
          A.value_eq_relu ih u (by omega), relu_pos_iff, relu_pos_iff]
        exact hs (j, σ, some u)
    have h3 : ∀ u, u ∈ σ ↔ 0 < A.value w' (x j) u := fun u => h2 _ u (Nat.lt_succ_self _)
    have h4 := hs (j, σ, none)
    simp only [f, Option.elim_none, map_sub, eval_C, sub_pos] at h4
    simpa [dichotomy, A.eval_eq_outPoly h1, A.eval_eq_outPoly h3] using h4)
  rw [hZ, A.card_param] at hcard
  simpa [mul_assoc] using hcard

/-- **VC dimension of ReLU networks** (Goldberg and Jerrum 1995): a shattered set has at most
`12 W²` points, where `W` is the number of weights. -/
theorem Shatters.card_le (h : A.Shatters θ x) : m ≤ 12 * A.numWeights ^ 2 := by
  have h1 := h.two_pow_le
  have hN := A.units_le_numWeights
  set W := A.numWeights
  rcases Nat.eq_zero_or_pos m with rfl | hm
  · exact Nat.zero_le _
  set q := m / (2 * W) with hq
  have hW : 0 < W := by omega
  have hmq : m ≤ 2 * W * 2 ^ q := by
    have h2 : m < 2 * W * (q + 1) := Nat.lt_mul_div_succ m (by omega)
    exact h2.le.trans (Nat.mul_le_mul_left _ (Nat.lt_two_pow_self (n := q)))
  have hW2 : W ≤ 2 ^ W := (Nat.lt_two_pow_self (n := W)).le
  have hbase : m * (2 ^ N * (N + 1)) * (N + 1) + 2 ≤ 2 ^ (4 * W + 1 + q) := by
    have h3 : 2 * 2 ^ N ≤ 2 ^ W := by
      rw [← pow_succ']; exact Nat.pow_le_pow_right two_pos hN
    have h4 : (N + 1) * (N + 1) ≤ 2 ^ W * 2 ^ W :=
      Nat.mul_le_mul (hN.trans hW2) (hN.trans hW2)
    have h5 : 2 * (m * (2 ^ N * (N + 1)) * (N + 1)) ≤
        (2 * 2 ^ W * 2 ^ q) * 2 ^ W * (2 ^ W * 2 ^ W) := by
      calc _ = m * (2 * 2 ^ N) * ((N + 1) * (N + 1)) := by ring
        _ ≤ (2 * W * 2 ^ q) * 2 ^ W * (2 ^ W * 2 ^ W) :=
            Nat.mul_le_mul (Nat.mul_le_mul hmq h3) h4
        _ ≤ _ := by gcongr
    have h6 : 2 ^ (4 * W + 1 + q) = (2 * 2 ^ W * 2 ^ q) * 2 ^ W * (2 ^ W * 2 ^ W) := by ring
    have h7 : 2 ^ 2 ≤ 2 ^ (4 * W + 1 + q) := Nat.pow_le_pow_right two_pos (by
      clear_value q; omega)
    omega
  have h6 : 2 ^ m ≤ 2 ^ ((4 * W + 1 + q) * W) := by
    rw [pow_mul]; exact h1.trans (Nat.pow_le_pow_left hbase _)
  have h7 := (Nat.pow_le_pow_iff_right (by norm_num)).1 h6
  have h8 : 2 * (q * W) ≤ m := by
    have := Nat.div_mul_le_self m (2 * W); rw [← hq] at this; linarith
  nlinarith

/-- The active units of the layers below `l`, for each of the points. -/
noncomputable def activeBelow (A : ReLUArchitecture d N) (x : Fin m → Fin d → ℝ) (l : ℕ)
    (w : A.Param → ℝ) (j : Fin m) : Finset (Fin N) := by
  classical exact Finset.univ.filter fun v => A.layer v < l ∧ 0 < A.value w (x j) v

lemma mem_activeBelow {l : ℕ} {w : A.Param → ℝ} {j : Fin m} {v : Fin N} :
    v ∈ A.activeBelow x l w j ↔ A.layer v < l ∧ 0 < A.value w (x j) v := by simp [activeBelow]

/-- The activation patterns are counted layer by layer. -/
lemma card_image_activeBelow_le [DecidableEq (Fin m → Finset (Fin N))] {L : ℕ}
    (Z : Finset (A.Param → ℝ)) (l : ℕ) (hl : l ≤ L) :
    (Z.image (A.activeBelow x l)).card ≤
      ((m * (N + 1) * (L + 1) + 2) ^ A.numWeights) ^ l := by
  classical
  induction l with
  | zero =>
    have h0 : A.activeBelow x 0 = fun _ _ => ∅ := by
      funext w j; ext v; simp [mem_activeBelow]
    rw [h0, pow_zero]
    exact (Finset.card_le_card (Finset.image_subset_iff.2 fun _ _ =>
      Finset.mem_singleton_self _)).trans (Finset.card_singleton _).le
  | succ l ih =>
    have hres : ∀ w w', A.activeBelow x (l + 1) w = A.activeBelow x (l + 1) w' →
        A.activeBelow x l w = A.activeBelow x l w' := fun w w' h => by
      funext j; ext v
      have := Finset.ext_iff.1 (congrFun h j) v
      simp only [mem_activeBelow] at this ⊢
      constructor <;> intro hv
      · exact ⟨hv.1, (this.1 ⟨by omega, hv.2⟩).2⟩
      · exact ⟨hv.1, (this.2 ⟨by omega, hv.2⟩).2⟩
    have hsub : Z.image (A.activeBelow x (l + 1)) ⊆ (Z.image (A.activeBelow x l)).biUnion
        fun τ => (Z.filter fun w => A.activeBelow x l w = τ).image (A.activeBelow x (l + 1)) := by
      intro t ht
      obtain ⟨w, hw, rfl⟩ := Finset.mem_image.1 ht
      exact Finset.mem_biUnion.2 ⟨_, Finset.mem_image_of_mem _ hw,
        Finset.mem_image_of_mem _ (Finset.mem_filter.2 ⟨hw, rfl⟩)⟩
    refine (Finset.card_le_card hsub).trans ((Finset.card_biUnion_le_card_mul _ _
      ((m * (N + 1) * (L + 1) + 2) ^ A.numWeights) fun τ _ => ?_).trans ?_)
    · let f : Fin m × Fin N → MvPolynomial A.Param ℝ := fun a =>
        if A.layer a.2 ≤ l then A.prePoly (x a.1) (τ a.1) a.2 else 0
      have hdeg : ∀ a, (f a).totalDegree ≤ L + 1 := fun a => by
        simp only [f]
        split_ifs with h
        · exact (A.totalDegree_prePoly A.layer_lt _ _ _).trans (by omega)
        · simp
      have h := card_image_le_of_signs f hdeg (Z.filter fun w => A.activeBelow x l w = τ)
        (A.activeBelow x (l + 1)) (fun w hw w' hw' hs => by
          funext j; ext v
          simp only [mem_activeBelow]
          refine and_congr_right fun hv => ?_
          have h1 : ∀ w ∈ Z.filter fun w => A.activeBelow x l w = τ,
              (0 < A.value w (x j) v ↔ 0 < MvPolynomial.eval w (f (j, v))) := fun w hw => by
            have hw := (Finset.mem_filter.1 hw).2
            have h2 : ∀ u, A.layer u < l → (u ∈ τ j ↔ 0 < A.value w (x j) u) := fun u hu => by
              rw [← hw, mem_activeBelow]; exact and_iff_right hu
            rw [A.value_eq_relu h2 v (by omega), relu_pos_iff]
            simp only [f, ite_eq_left (show A.layer v ≤ l by omega)]
          rw [h1 w hw, h1 w' hw']
          exact hs (j, v))
      refine h.trans ?_
      rw [A.card_param]
      refine Nat.pow_le_pow_left ?_ _
      simp only [Fintype.card_prod, Fintype.card_fin]
      gcongr
      omega
    · rw [pow_succ]
      exact Nat.mul_le_mul_right _ (ih (by omega))

lemma Shatters.two_pow_le_of_depth (h : A.Shatters θ x) {L : ℕ} (hL : ∀ v, A.layer v < L) :
    2 ^ m ≤ (m * (N + 1) * (L + 1) + 2) ^ (A.numWeights * (L + 1)) := by
  classical
  obtain ⟨Z, hZ⟩ := h.exists_finset
  have hsub : Z.image (A.dichotomy θ x) ⊆ (Z.image (A.activeBelow x L)).biUnion
      fun τ => (Z.filter fun w => A.activeBelow x L w = τ).image (A.dichotomy θ x) := by
    intro t ht
    obtain ⟨w, hw, rfl⟩ := Finset.mem_image.1 ht
    exact Finset.mem_biUnion.2 ⟨_, Finset.mem_image_of_mem _ hw,
      Finset.mem_image_of_mem _ (Finset.mem_filter.2 ⟨hw, rfl⟩)⟩
  rw [← hZ, pow_mul, pow_succ]
  refine (Finset.card_le_card hsub).trans ((Finset.card_biUnion_le_card_mul _ _
    ((m * (N + 1) * (L + 1) + 2) ^ A.numWeights) fun τ _ => ?_).trans
      (Nat.mul_le_mul_right _ (card_image_activeBelow_le Z L le_rfl)))
  let f : Fin m → MvPolynomial A.Param ℝ := fun j => A.outPoly (x j) (τ j) - C (θ j)
  have hdeg : ∀ a, (f a).totalDegree ≤ L + 1 := fun a =>
    (totalDegree_sub _ _).trans (max_le (A.totalDegree_outPoly _ _ fun v =>
      (A.totalDegree_prePoly A.layer_lt _ _ v).trans (hL v)) (by simp))
  have h := card_image_le_of_signs f hdeg (Z.filter fun w => A.activeBelow x L w = τ)
    (A.dichotomy θ x) (fun w hw w' hw' hs => by
      ext j
      have h1 : ∀ w ∈ Z.filter fun w => A.activeBelow x L w = τ,
          (θ j < A.eval w (x j) ↔ 0 < MvPolynomial.eval w (f j)) := fun w hw => by
        have hw := (Finset.mem_filter.1 hw).2
        have h2 : ∀ u, u ∈ τ j ↔ 0 < A.value w (x j) u := fun u => by
          rw [← hw, mem_activeBelow]; exact and_iff_right (hL u)
        rw [A.eval_eq_outPoly h2]
        simp [f]
      simp only [dichotomy, Finset.mem_filter, Finset.mem_univ, true_and]
      rw [h1 w hw, h1 w' hw']
      exact hs j)
  refine h.trans ?_
  rw [A.card_param, Fintype.card_fin]
  refine Nat.pow_le_pow_left ?_ _
  gcongr
  exact Nat.le_mul_of_pos_right _ (Nat.succ_pos N)

/-- **VC dimension of ReLU networks of bounded depth**: if the network has `W` weights and `L`
hidden layers, a shattered set has at most `2 V (2 ⌈log₂ V⌉ + 4)` points, where `V = W (L + 1)`. -/
theorem Shatters.card_le_of_depth (h : A.Shatters θ x) {L : ℕ} (hL : ∀ v, A.layer v < L) :
    m ≤ 2 * (A.numWeights * (L + 1)) * (2 * Nat.clog 2 (A.numWeights * (L + 1)) + 4) := by
  have h1 := h.two_pow_le_of_depth hL
  have hN := A.units_le_numWeights
  set V := A.numWeights * (L + 1) with hV
  rcases Nat.eq_zero_or_pos m with rfl | hm
  · exact Nat.zero_le _
  have hV0 : 0 < V := Nat.mul_pos (by omega) (Nat.succ_pos L)
  set q := m / (2 * V) with hq
  set b := Nat.clog 2 V with hb
  have hVb : V ≤ 2 ^ b := Nat.le_pow_clog (by norm_num) V
  have hmq : m ≤ 2 * V * 2 ^ q := by
    have h2 : m < 2 * V * (q + 1) := Nat.lt_mul_div_succ m (by omega)
    exact h2.le.trans (Nat.mul_le_mul_left _ (Nat.lt_two_pow_self (n := q)))
  have hbase : m * (N + 1) * (L + 1) + 2 ≤ 2 ^ (2 * b + 3 + q) := by
    have h3 : m * (N + 1) * (L + 1) ≤ 2 * 2 ^ b * 2 ^ q * 2 ^ b := by
      calc _ = m * ((N + 1) * (L + 1)) := by ring
        _ ≤ (2 * V * 2 ^ q) * V := Nat.mul_le_mul hmq (Nat.mul_le_mul_right _ hN)
        _ ≤ _ := by gcongr
    have h4 : 2 ^ (2 * b + 3 + q) = 4 * (2 * 2 ^ b * 2 ^ q * 2 ^ b) := by ring
    have h5 : 0 < 2 * 2 ^ b * 2 ^ q * 2 ^ b := by positivity
    omega
  have h6 : 2 ^ m ≤ 2 ^ ((2 * b + 3 + q) * V) := by
    rw [pow_mul]; exact h1.trans (Nat.pow_le_pow_left hbase _)
  have h7 := (Nat.pow_le_pow_iff_right (by norm_num)).1 h6
  have h8 : 2 * (q * V) ≤ m := by
    have := Nat.div_mul_le_self m (2 * V); rw [← hq] at this; linarith
  nlinarith
end ReLUArchitecture
end RigorousNN.FNN
