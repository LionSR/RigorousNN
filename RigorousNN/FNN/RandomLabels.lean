/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.NetworkVC

/-!
# Networks of semi-algebraic gates on random labels

Telgarsky (2016, `arXiv:1602.04485`, [Telgarsky2016]) considers a fixed graph of semi-algebraic
gates with `p` real parameters, and the classifiers `1[f ≥ 1/2]` for the functions `f` of the
network as the parameters vary.

* `SemialgebraicGraph.card_labelings_le`: `n` points have at most
  `(n m t α β ^ l + 2) ^ (p (l + 1))` labelings, for `m` gates of type `(t, α, β)` in `l` layers.
  This is a form of Lemma 4.2 of the source.
* `SemialgebraicGraph.vc_le`: the bound of the source for the VC dimension.
* `SemialgebraicGraph.card_fit_le`: for `n ≥ 32 p l² ln (8 e m t α β p (l + 1)) + 16 ln (1 / δ)`
  points, a fraction of at least `1 - δ` of all labels has no network with an error below `1/4`.
* `SemialgebraicGraph.telgarsky_random_labels_false`: with the constants `8` and `4` of the source,
  in place of `32` and `16`, the statement is false.
-/

open scoped BigOperators
open MvPolynomial

namespace RigorousNN.FNN

/-- The degree of a polynomial after a substitution. -/
lemma totalDegree_aeval_le {ι κ : Type*} (s : ι → MvPolynomial κ ℝ) {D γ : ℕ}
    (hs : ∀ i, (s i).totalDegree ≤ D) {r : MvPolynomial ι ℝ} (hr : r.totalDegree ≤ γ) :
    (aeval s r).totalDegree ≤ γ * D := by
  rw [aeval_def, eval₂_eq]
  refine totalDegree_finsetSum_le fun m hm => ?_
  refine (totalDegree_mul _ _).trans ?_
  rw [algebraMap_eq, totalDegree_C, zero_add]
  refine (totalDegree_finsetProd _ _).trans ?_
  calc _ ≤ ∑ i ∈ m.support, m i * D :=
        Finset.sum_le_sum fun i _ => (totalDegree_pow _ _).trans (Nat.mul_le_mul_left _ (hs i))
    _ = (∑ i ∈ m.support, m i) * D := by rw [Finset.sum_mul]
    _ ≤ γ * D := Nat.mul_le_mul_right _ ((le_totalDegree hm).trans hr)

lemma eval_aeval_real {ι κ : Type*} (s : ι → MvPolynomial κ ℝ) (r : MvPolynomial ι ℝ) (w : κ → ℝ) :
    eval w (aeval s r) = eval (fun i => eval w (s i)) r := by
  have hid : (eval w).comp (algebraMap ℝ (MvPolynomial κ ℝ)) = RingHom.id ℝ := by ext r; simp
  rw [map_aeval, hid]
  rfl

/-- A graph of `N` gates on `d` inputs with `P` real parameters. Every gate may use all the
parameters. -/
structure SemialgebraicGraph (d P N : ℕ) where
  /-- The layer of a gate, counted from `0`. -/
  layer : Fin N → ℕ
  /-- The number of arguments of a gate. -/
  arity : Fin N → ℕ
  /-- The arguments of a gate: inputs of the network or outputs of other gates. -/
  parent : (v : Fin N) → Fin (arity v) → Fin d ⊕ Fin N
  /-- The function computed by a gate, of the parameters and the arguments. -/
  gate : (v : Fin N) → (Fin P ⊕ Fin (arity v) → ℝ) → ℝ
  /-- Edges increase the layer. -/
  layer_lt : ∀ v i u, parent v i = Sum.inr u → layer u < layer v
  /-- The output of the network. -/
  out : Fin N

namespace SemialgebraicGraph

variable {d P N : ℕ} (G : SemialgebraicGraph d P N)

/-- The network with the parameters `w`. -/
def toNetwork (w : Fin P → ℝ) : SemialgebraicNetwork d N where
  layer := G.layer
  arity := G.arity
  parent := G.parent
  gate := fun v y => G.gate v (Sum.elim w y)
  layer_lt := G.layer_lt

/-- The value of a gate. -/
noncomputable def value (w : Fin P → ℝ) (x : Fin d → ℝ) (v : Fin N) : ℝ := (G.toNetwork w).value x v

/-- The function computed by the network. -/
noncomputable def eval (w : Fin P → ℝ) (x : Fin d → ℝ) : ℝ := G.value w x G.out

/-- The parameters and the arguments of a gate. -/
noncomputable def args (w : Fin P → ℝ) (x : Fin d → ℝ) (v : Fin N) : Fin P ⊕ Fin (G.arity v) → ℝ :=
  Sum.elim w fun i => Sum.elim x (G.value w x) (G.parent v i)

lemma value_eq (w : Fin P → ℝ) (x : Fin d → ℝ) (v : Fin N) :
    G.value w x v = G.gate v (G.args w x v) := by
  rw [value, SemialgebraicNetwork.value_eq]; rfl

/-- Every gate is `(t, α, β)`-semi-algebraic in the parameters and the arguments, and lies in one of
the layers `0, …, l - 1`. -/
def HasType (l t α β : ℕ) : Prop := ∀ v, G.layer v < l ∧ IsSemialgebraicGate t α β (G.gate v)

/-- The labels of the points `x`: the `j`-th one is `true` if the network is at least `1/2`. -/
noncomputable def labels {n : ℕ} (x : Fin n → Fin d → ℝ) (w : Fin P → ℝ) (j : Fin n) : Bool := by
  classical exact decide (1 / 2 ≤ G.eval w (x j))

/-- The number of values of a function that refines another one. -/
lemma card_image_le_mul {A B C : Type*} [DecidableEq B] [DecidableEq C] (Z : Finset A) (f : A → B)
    (g : A → C) {K : ℕ} (h : ∀ a ∈ Z, ((Z.filter fun b => f b = f a).image g).card ≤ K) :
    (Z.image g).card ≤ (Z.image f).card * K := by
  have hsub : Z.image g ⊆ (Z.image f).biUnion fun τ => (Z.filter fun b => f b = τ).image g := by
    intro c hc
    obtain ⟨a, ha, rfl⟩ := Finset.mem_image.1 hc
    exact Finset.mem_biUnion.2 ⟨_, Finset.mem_image_of_mem _ ha,
      Finset.mem_image_of_mem _ (Finset.mem_filter.2 ⟨ha, rfl⟩)⟩
  refine (Finset.card_le_card hsub).trans (Finset.card_biUnion_le_card_mul _ _ K fun τ hτ => ?_)
  obtain ⟨a, ha, rfl⟩ := Finset.mem_image.1 hτ
  exact h a ha

section count
variable {G} {l t α β n : ℕ} (x : Fin n → Fin d → ℝ)
  (q : (v : Fin N) → Fin t → MvPolynomial (Fin P ⊕ Fin (G.arity v)) ℝ)

/-- The sign conditions of the gates below the layer `l` that hold. -/
noncomputable def conditions (l : ℕ) (w : Fin P → ℝ) : Finset (Fin n × Fin N × Fin t) := by
  classical exact Finset.univ.filter fun a => G.layer a.2.1 < l ∧
    0 ≤ MvPolynomial.eval (G.args w (x a.1) a.2.1) (q a.2.1 a.2.2)

lemma mem_conditions {w : Fin P → ℝ} {a : Fin n × Fin N × Fin t} :
    a ∈ conditions x q l w ↔ G.layer a.2.1 < l ∧
      0 ≤ MvPolynomial.eval (G.args w (x a.1) a.2.1) (q a.2.1 a.2.2) := by simp [conditions]

lemma conditions_of_succ {w w' : Fin P → ℝ}
    (h : conditions x q (l + 1) w = conditions x q (l + 1) w') :
    conditions x q l w = conditions x q l w' := by
  ext a
  have := Finset.ext_iff.1 h a
  simp only [mem_conditions] at this ⊢
  constructor <;> intro hv
  · exact ⟨hv.1, (this.1 ⟨by omega, hv.2⟩).2⟩
  · exact ⟨hv.1, (this.2 ⟨by omega, hv.2⟩).2⟩

/-- The arguments of a gate are polynomials if the values of the previous layers are. -/
lemma exists_args_poly (hβ : 1 ≤ β) {A : Set (Fin P → ℝ)}
    (h : ∃ r : Fin n → Fin N → MvPolynomial (Fin P) ℝ, (∀ j v, (r j v).totalDegree ≤ β ^ l) ∧
      ∀ w ∈ A, ∀ j v, G.layer v < l → G.value w (x j) v = MvPolynomial.eval w (r j v)) :
    ∃ s : Fin n → (v : Fin N) → Fin P ⊕ Fin (G.arity v) → MvPolynomial (Fin P) ℝ,
      (∀ j v i, (s j v i).totalDegree ≤ β ^ l) ∧ ∀ w ∈ A, ∀ j v, G.layer v < l + 1 →
        G.args w (x j) v = fun i => MvPolynomial.eval w (s j v i) := by
  obtain ⟨r, hr, h⟩ := h
  have h1 : 1 ≤ β ^ l := Nat.one_le_pow _ _ hβ
  refine ⟨fun j v => Sum.elim X fun i => Sum.elim (fun a => C (x j a)) (r j) (G.parent v i),
    fun j v i => ?_, fun w hw j v hv => ?_⟩
  · rcases i with i | i
    · simpa using h1
    · cases hp : G.parent v i <;> simp [hp, hr]
  · funext i
    rcases i with i | i
    · simp [args]
    · cases hp : G.parent v i with
      | inl a => simp [args, hp]
      | inr u =>
        have := G.layer_lt v i u hp
        simp [args, hp, h w hw j u (by omega)]

/-- Where the sign conditions are fixed, the values of the gates are polynomials in the
parameters. -/
lemma exists_value_poly (hβ : 1 ≤ β) {c : Fin N → ℕ}
    {L U : (v : Fin N) → Fin (c v) → Finset (Fin t)}
    {p : (v : Fin N) → Fin (c v) → MvPolynomial (Fin P ⊕ Fin (G.arity v)) ℝ}
    (hp : ∀ v j, (p v j).totalDegree ≤ β)
    (hG : ∀ v y, G.gate v y = ∑ j, MvPolynomial.eval y (p v j) *
      ((∏ i ∈ L v j, if MvPolynomial.eval y (q v i) < 0 then 1 else 0) *
        ∏ i ∈ U v j, if 0 ≤ MvPolynomial.eval y (q v i) then 1 else 0)) (w₀ : Fin P → ℝ) :
    ∀ l, ∃ r : Fin n → Fin N → MvPolynomial (Fin P) ℝ, (∀ j v, (r j v).totalDegree ≤ β ^ l) ∧
      ∀ w ∈ {w | conditions x q l w = conditions x q l w₀}, ∀ j v, G.layer v < l →
        G.value w (x j) v = MvPolynomial.eval w (r j v) := by
  classical
  intro l
  induction l with
  | zero => exact ⟨0, by simp, fun _ _ _ _ h => absurd h (Nat.not_lt_zero _)⟩
  | succ l ih =>
    obtain ⟨s, hs, h⟩ := exists_args_poly x hβ ih
    let e : Fin n → Fin N → Fin t → Prop := fun j v i => (j, v, i) ∈ conditions x q (l + 1) w₀
    refine ⟨fun j v => ∑ a, C ((∏ i ∈ L v a, if ¬ e j v i then 1 else 0) *
      ∏ i ∈ U v a, if e j v i then 1 else 0) * aeval (s j v) (p v a), fun j v => ?_,
      fun w hw j v hv => ?_⟩
    · refine totalDegree_finsetSum_le fun a _ => (totalDegree_mul _ _).trans ?_
      rw [totalDegree_C, zero_add, pow_succ, mul_comm]
      exact totalDegree_aeval_le _ (hs j v) (hp v a)
    · have he : ∀ i, (0 ≤ MvPolynomial.eval (G.args w (x j) v) (q v i)) ↔ e j v i := fun i => by
        change _ ↔ (j, v, i) ∈ conditions x q (l + 1) w₀
        rw [← show conditions x q (l + 1) w = _ from hw, mem_conditions]
        exact (and_iff_right hv).symm
      rw [value_eq, hG, map_sum]
      refine Finset.sum_congr rfl fun a _ => ?_
      simp only [← not_le, he]
      rw [map_mul, eval_C, eval_aeval_real, ← h w (conditions_of_succ x q hw) j v hv, mul_comm]

end count

/-- **The number of labelings.** This is the bound of Telgarsky (2016), Lemma 4.2, with
`n m t α β ^ l + 2` in place of `8 e n m t α β ^ l`. -/
theorem card_labelings_le {l t α β n : ℕ} (hG : G.HasType l t α β) (ht : 1 ≤ t) (hα : 1 ≤ α)
    (hβ : 1 ≤ β) (x : Fin n → Fin d → ℝ) (Z : Finset (Fin P → ℝ)) :
    (Z.image (G.labels x)).card ≤ (n * N * t * α * β ^ l + 2) ^ (P * (l + 1)) := by
  classical
  choose hl q c L U p hq hp hgate using hG
  have hN : 1 ≤ N := G.out.pos
  set B := n * N * t * α * β ^ l + 2 with hB
  have hcond : ∀ k ≤ l, (Z.image (conditions x q k)).card ≤ (B ^ P) ^ k := by
    intro k
    induction k with
    | zero =>
      intro _
      refine Finset.card_le_one.2 fun a ha b hb => ?_
      obtain ⟨w, _, rfl⟩ := Finset.mem_image.1 ha
      obtain ⟨w', _, rfl⟩ := Finset.mem_image.1 hb
      ext a; simp [mem_conditions]
    | succ k ih =>
      intro hk
      rw [pow_succ]
      refine (card_image_le_mul Z (conditions x q k) _ (K := B ^ P) fun w₀ _ => ?_).trans
        (Nat.mul_le_mul_right _ (ih (by omega)))
      obtain ⟨s, hs, h⟩ := exists_args_poly x hβ (exists_value_poly x q hβ hp hgate w₀ k)
      let f : Fin n × Fin N × Fin t → MvPolynomial (Fin P) ℝ := fun a =>
        if G.layer a.2.1 < k + 1 then -aeval (s a.1 a.2.1) (q a.2.1 a.2.2) else 0
      have hdeg : ∀ a, (f a).totalDegree ≤ α * β ^ k := fun a => by
        simp only [f]
        split_ifs
        · rw [totalDegree_neg]; exact totalDegree_aeval_le _ (hs _ _) (hq _ _)
        · simp
      refine (card_image_le_of_signs f hdeg _ _ fun w hw w' hw' hs' => ?_).trans ?_
      · ext a
        rw [mem_conditions, mem_conditions]
        refine and_congr_right fun ha => ?_
        have h1 : ∀ w ∈ Z.filter fun w => conditions x q k w = conditions x q k w₀,
            (0 ≤ MvPolynomial.eval (G.args w (x a.1) a.2.1) (q a.2.1 a.2.2) ↔
              ¬ 0 < MvPolynomial.eval w (f a)) := fun w hw => by
          rw [h w (Finset.mem_filter.1 hw).2 a.1 a.2.1 ha]
          simp only [f, ite_eq_left ha, map_neg, eval_aeval_real]
          rw [neg_pos, not_lt]
        rw [h1 w hw, h1 w' hw', hs' a]
      · simp only [Fintype.card_prod, Fintype.card_fin]
        refine Nat.pow_le_pow_left ?_ _
        have : β ^ k ≤ β ^ l := Nat.pow_le_pow_right hβ (by omega)
        calc _ ≤ n * (N * t) * (α * β ^ l) + 2 := by gcongr
          _ = B := by rw [hB]; ring
  rw [mul_add, mul_one, pow_add, pow_mul]
  refine (card_image_le_mul Z (conditions x q l) _ (K := B ^ P) fun w₀ _ => ?_).trans
    (Nat.mul_le_mul_right _ (hcond l le_rfl))
  obtain ⟨r, hr, h⟩ := exists_value_poly x q hβ hp hgate w₀ l
  refine (card_image_le_of_signs (fun j : Fin n => C (1 / 2) - r j G.out) (D := β ^ l)
    (fun j => (totalDegree_sub _ _).trans (max_le (by simp) (hr _ _))) _ _
      fun w hw w' hw' hs => ?_).trans ?_
  · funext j
    have h1 : ∀ w ∈ Z.filter fun w => conditions x q l w = conditions x q l w₀,
        (1 / 2 ≤ G.eval w (x j) ↔
          ¬ 0 < MvPolynomial.eval w (C (1 / 2) - r j G.out)) := fun w hw => by
      rw [eval, h w (Finset.mem_filter.1 hw).2 j G.out (hl _), map_sub, eval_C, sub_pos, not_lt]
    simp only [labels, h1 w hw, h1 w' hw', hs j]
  · simp only [Fintype.card_fin]
    refine Nat.pow_le_pow_left ?_ _
    rw [hB]
    have : 1 ≤ N * t * α := Nat.mul_pos (Nat.mul_pos hN ht) hα
    calc _ ≤ n * (N * t * α) * β ^ l + 2 := by gcongr; exact Nat.le_mul_of_pos_right _ this
      _ = _ := by ring

/-! ### Random labels -/

/-- The labels that some network of the graph fits with an error below `1/4`. -/
noncomputable def fitted {n : ℕ} (x : Fin n → Fin d → ℝ) : Finset (Fin n → Bool) := by
  classical exact Finset.univ.filter fun y =>
    ∃ w, 4 * (Finset.univ.filter fun j => y j ≠ G.labels x w j).card < n

/-- Hoeffding's inequality for fair coins: a fraction of at most `exp (-n / 8)` of all labels
differs from given labels at fewer than a quarter of the points. -/
lemma card_near_le {n : ℕ} (a : Fin n → Bool) :
    ((Finset.univ.filter fun y : Fin n → Bool =>
      4 * (Finset.univ.filter fun j => y j ≠ a j).card < n).card : ℝ) ≤
        2 ^ n * Real.exp (-(n / 8)) := by
  set ρ : ℝ := √√3 with hρ
  have hρ4 : ρ ^ 4 = 3 := by
    rw [show ρ ^ 4 = (ρ ^ 2) ^ 2 by ring, Real.sq_sqrt (by positivity), Real.sq_sqrt (by norm_num)]
  have hρ1 : 1 ≤ ρ := by
    rw [hρ, Real.one_le_sqrt, Real.one_le_sqrt]; norm_num
  have h1 : ∀ y ∈ Finset.univ.filter fun y : Fin n → Bool =>
      4 * (Finset.univ.filter fun j => y j ≠ a j).card < n,
      (1 : ℝ) ≤ ρ ^ n * ∏ j, if y j ≠ a j then (1 / 3 : ℝ) else 1 := fun y hy => by
    have hy := (Finset.mem_filter.1 hy).2
    rw [Finset.prod_ite, Finset.prod_const, Finset.prod_const_one, mul_one]
    calc (1 : ℝ) = ρ ^ (4 * (Finset.univ.filter fun j => y j ≠ a j).card) *
          (1 / 3) ^ (Finset.univ.filter fun j => y j ≠ a j).card := by
            rw [pow_mul, hρ4, ← mul_pow]; norm_num
      _ ≤ _ := by gcongr
  have h2 : ∑ y : Fin n → Bool, ∏ j, (if y j ≠ a j then (1 / 3 : ℝ) else 1) = (4 / 3) ^ n := by
    rw [← Fintype.piFinset_univ, ← Finset.prod_univ_sum (fun _ => Finset.univ)
      fun j b => if b ≠ a j then (1 / 3 : ℝ) else 1]
    rw [Finset.prod_congr rfl fun j _ => show _ = (4 / 3 : ℝ) by
      cases a j <;> norm_num [Fintype.sum_bool]]
    rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  have h3 : ρ * (4 / 3) ≤ 2 * Real.exp (-(1 / 8)) := by
    refine le_of_pow_le_pow_left₀ (n := 4) (by norm_num) (by positivity) ?_
    rw [mul_pow, mul_pow, hρ4, ← Real.exp_nat_mul]
    have h4 : (16 / 27 : ℝ) ≤ Real.exp (-(1 / 2)) := by
      refine le_of_pow_le_pow_left₀ (n := 2) (by norm_num) (by positivity) ?_
      rw [← Real.exp_nat_mul]
      have := Real.exp_neg_one_gt_d9
      norm_num at this ⊢
      linarith
    norm_num at h4 ⊢
    linarith
  calc _ = ∑ _y ∈ Finset.univ.filter fun y : Fin n → Bool =>
        4 * (Finset.univ.filter fun j => y j ≠ a j).card < n, (1 : ℝ) := by simp
    _ ≤ ∑ y ∈ Finset.univ.filter fun y : Fin n → Bool =>
        4 * (Finset.univ.filter fun j => y j ≠ a j).card < n,
          ρ ^ n * ∏ j, if y j ≠ a j then (1 / 3 : ℝ) else 1 := Finset.sum_le_sum h1
    _ ≤ ∑ y : Fin n → Bool, ρ ^ n * ∏ j, if y j ≠ a j then (1 / 3 : ℝ) else 1 :=
        Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) fun y _ _ =>
          mul_nonneg (by positivity) (Finset.prod_nonneg fun j _ => by split_ifs <;> norm_num)
    _ = (ρ * (4 / 3)) ^ n := by rw [← Finset.mul_sum, h2, mul_pow]
    _ ≤ (2 * Real.exp (-(1 / 8))) ^ n := by gcongr
    _ = _ := by rw [mul_pow, ← Real.exp_nat_mul]; congr 2; ring

variable {G}

/-- A finite set of parameters that gives all labelings of the points. -/
lemma exists_finset_labels {n : ℕ} (x : Fin n → Fin d → ℝ) :
    ∃ Z : Finset (Fin P → ℝ), ∀ w, ∃ w' ∈ Z, G.labels x w' = G.labels x w := by
  classical
  have hfin := Set.toFinite (Set.range (G.labels x))
  choose! g hg using fun a (ha : a ∈ Set.range (G.labels x)) => ha
  exact ⟨hfin.toFinset.image g, fun w => ⟨g (G.labels x w), Finset.mem_image_of_mem _ (by simp),
    hg _ ⟨w, rfl⟩⟩⟩

lemma card_fitted_le {n K : ℕ} (x : Fin n → Fin d → ℝ)
    (hK : ∀ Z : Finset (Fin P → ℝ), (Z.image (G.labels x)).card ≤ K) :
    ((G.fitted x).card : ℝ) ≤ K * (2 ^ n * Real.exp (-(n / 8))) := by
  classical
  obtain ⟨Z, hZ⟩ := G.exists_finset_labels x
  have hsub : G.fitted x ⊆ (Z.image (G.labels x)).biUnion fun a =>
      Finset.univ.filter fun y => 4 * (Finset.univ.filter fun j => y j ≠ a j).card < n := by
    intro y hy
    simp only [fitted, Finset.mem_filter, Finset.mem_univ, true_and] at hy
    obtain ⟨w, hw⟩ := hy
    obtain ⟨w', hw', h⟩ := hZ w
    exact Finset.mem_biUnion.2 ⟨_, Finset.mem_image_of_mem _ hw', by simpa [h] using hw⟩
  have h1 : (G.fitted x).card ≤ ∑ a ∈ Z.image (G.labels x), _ :=
    (Finset.card_le_card hsub).trans Finset.card_biUnion_le
  have h2 : ((G.fitted x).card : ℝ) ≤ ∑ a ∈ Z.image (G.labels x), _ :=
    (Nat.cast_le.2 h1).trans_eq (Nat.cast_sum _ _)
  refine (h2.trans (Finset.sum_le_card_nsmul _ _ _ fun a _ => card_near_le a)).trans ?_
  rw [nsmul_eq_mul]
  gcongr
  exact hK Z

/-- The logarithm of the number of labelings, bounded by a linear function of the number of
points. -/
lemma log_labelings_le {l t α β n : ℕ} (hN : 1 ≤ N) (hP : 1 ≤ P) (ht : 1 ≤ t) (hα : 1 ≤ α)
    (hβ : 1 ≤ β) (hn : 1 ≤ n) {κ : ℝ} (hκ : 0 < κ) :
    Real.log (((n * N * t * α * β ^ l + 2) ^ (P * (l + 1)) : ℕ) : ℝ) ≤
      n / κ + P * (l + 1) * (Real.log (3 * κ) - 1 + Real.log (N * t * α) + l * Real.log β +
        Real.log (P * (l + 1))) := by
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hP' : (1 : ℝ) ≤ P := by exact_mod_cast hP
  have ht' : (1 : ℝ) ≤ t := by exact_mod_cast ht
  have hα' : (1 : ℝ) ≤ α := by exact_mod_cast hα
  have hβ' : (1 : ℝ) ≤ β := by exact_mod_cast hβ
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  set a : ℝ := P * (l + 1) with ha
  have ha0 : 0 < a := by positivity
  have h1 : (n * N * t * α * β ^ l + 2 : ℝ) ≤ 3 * (n * (N * t * α) * β ^ l) := by
    have : (1 : ℝ) ≤ n * (N * t * α) * β ^ l := by
      have h2 : (1 : ℝ) ≤ N * t * α := one_le_mul_of_one_le_of_one_le
        (one_le_mul_of_one_le_of_one_le hN' ht') hα'
      exact one_le_mul_of_one_le_of_one_le (one_le_mul_of_one_le_of_one_le hn' h2) (one_le_pow₀ hβ')
    nlinarith
  have h2 : Real.log n ≤ n / (κ * a) - 1 + Real.log (κ * a) := by
    have := Real.log_le_sub_one_of_pos (show (0 : ℝ) < n / (κ * a) by positivity)
    rw [Real.log_div (by positivity) (by positivity)] at this
    linarith
  push_cast
  rw [Real.log_pow]
  push_cast
  rw [← ha]
  have h3 := Real.log_le_log (by positivity) h1
  rw [Real.log_mul (by norm_num) (by positivity), Real.log_mul (by positivity) (by positivity),
    Real.log_mul (by positivity) (by positivity), Real.log_pow] at h3
  rw [Real.log_mul (by positivity) (by positivity)] at h2
  rw [Real.log_mul (by norm_num) (by positivity)]
  calc _ ≤ a * (n / (κ * a) + (Real.log 3 + Real.log κ - 1 + Real.log (N * t * α) +
        l * Real.log β + Real.log a)) := by gcongr; linarith
    _ = _ := by field_simp

/-- **Networks of semi-algebraic gates do not fit random labels** (Telgarsky 2016, Theorem 1.2, with
corrected constants). Let the graph have at most `l` layers and `N` gates of type `(t, α, β)`, with
`P` parameters. If

  `n ≥ 32 P l² ln (8 e N t α β P (l + 1)) + 16 ln (1 / δ)`,

then for a fraction of at least `1 - δ` of all labels of `n` given points every network of the graph
has an error of at least `1/4`. The source has the constants `8` and `4`, and with these the
statement is false (`telgarsky_random_labels_false`). -/
theorem card_fit_le {l t α β n : ℕ} (hG : G.HasType l t α β) (hP : 1 ≤ P) (ht : 1 ≤ t)
    (hα : 1 ≤ α) (hβ : 1 ≤ β) (x : Fin n → Fin d → ℝ) {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1)
    (hn : 32 * P * l ^ 2 * Real.log (8 * Real.exp 1 * N * t * α * β * (P * (l + 1))) +
      16 * Real.log (1 / δ) ≤ n) : ((G.fitted x).card : ℝ) ≤ δ * 2 ^ n := by
  have hN : 1 ≤ N := G.out.pos
  have hl : 1 ≤ l := by have := (hG G.out).1; omega
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hP' : (1 : ℝ) ≤ P := by exact_mod_cast hP
  have ht' : (1 : ℝ) ≤ t := by exact_mod_cast ht
  have hα' : (1 : ℝ) ≤ α := by exact_mod_cast hα
  have hβ' : (1 : ℝ) ≤ β := by exact_mod_cast hβ
  have hl' : (1 : ℝ) ≤ l := by exact_mod_cast hl
  have hM : (1 : ℝ) ≤ N * t * α := one_le_mul_of_one_le_of_one_le
    (one_le_mul_of_one_le_of_one_le hN' ht') hα'
  have ha1 : (1 : ℝ) ≤ P * (l + 1) := one_le_mul_of_one_le_of_one_le hP' (by linarith)
  have hA : Real.log (8 * Real.exp 1 * N * t * α * β * (P * (l + 1))) = Real.log 8 + 1 +
      Real.log (N * t * α) + Real.log β + Real.log (P * (l + 1)) := by
    rw [show 8 * Real.exp 1 * N * t * α * β * (P * (l + 1)) =
      8 * Real.exp 1 * (N * t * α) * β * (P * (l + 1)) by ring, Real.log_mul (by positivity)
      (by positivity), Real.log_mul (by positivity) (by positivity), Real.log_mul (by positivity)
      (by positivity), Real.log_mul (by norm_num) (by positivity), Real.log_exp]
  rw [hA] at hn
  have h8 : 0 < Real.log 8 := Real.log_pos (by norm_num)
  have hlM := Real.log_nonneg hM
  have hlβ := Real.log_nonneg hβ'
  have hla := Real.log_nonneg ha1
  have hlδ : 0 ≤ Real.log (1 / δ) := Real.log_nonneg ((one_le_div hδ).2 hδ1)
  have hn1 : 1 ≤ n := by
    have : (0 : ℝ) < n := lt_of_lt_of_le (by positivity) hn
    exact_mod_cast this
  have h48 : Real.log (3 * 16) - 1 ≤ Real.log 8 + 1 := by
    have h6 : Real.log 6 ≤ 2 := by
      rw [Real.log_le_iff_le_exp (by norm_num), show (2 : ℝ) = 1 + 1 by norm_num, Real.exp_add]
      nlinarith [Real.exp_one_gt_d9]
    rw [show (3 * 16 : ℝ) = 8 * 6 by norm_num, Real.log_mul (by norm_num) (by norm_num)]
    linarith
  have hlog := log_labelings_le (l := l) hN hP ht hα hβ hn1 (κ := 16) (by norm_num)
  set A := Real.log 8 + 1 + Real.log (N * t * α) + Real.log β + Real.log (P * (l + 1)) with hAdef
  have hbr : Real.log (3 * 16) - 1 + Real.log (N * t * α) + l * Real.log β +
      Real.log (P * (l + 1)) ≤ l * A := by
    have : 0 ≤ (l - 1 : ℝ) * (Real.log 8 + 1 + Real.log (N * t * α) + Real.log (P * (l + 1))) :=
      mul_nonneg (by linarith) (by positivity)
    rw [hAdef]; nlinarith
  have hpa : (P * (l + 1) : ℝ) * (Real.log (3 * 16) - 1 + Real.log (N * t * α) + l * Real.log β +
      Real.log (P * (l + 1))) ≤ 2 * P * l ^ 2 * A := by
    have hA0 : 0 ≤ A := by positivity
    calc _ ≤ (P * (l + 1) : ℝ) * (l * A) := by gcongr
      _ ≤ (P * (l + l) : ℝ) * (l * A) := by gcongr
      _ = _ := by ring
  have hfin : Real.log (((n * N * t * α * β ^ l + 2) ^ (P * (l + 1)) : ℕ) : ℝ) ≤
      Real.log δ + n / 8 := by
    rw [one_div, Real.log_inv] at hn
    refine (hlog.trans (add_le_add_right hpa _)).trans ?_
    linarith
  refine (card_fitted_le x (G.card_labelings_le hG ht hα hβ x)).trans ?_
  rw [Real.log_le_iff_le_exp (by positivity), Real.exp_add, Real.exp_log hδ] at hfin
  calc _ ≤ δ * Real.exp (n / 8) * (2 ^ n * Real.exp (-(n / 8))) := by gcongr
    _ = δ * 2 ^ n * (Real.exp (n / 8) * Real.exp (-(n / 8))) := by ring
    _ = _ := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one]

/-- **VC dimension of networks of semi-algebraic gates** (Telgarsky 2016, Lemma 1.3). If the
networks of the graph realize all labels of `n` points, then

  `n ≤ 6 P (l + 1) (ln (2 P (l + 1)) + ln (8 e N t α) + l ln β)`. -/
theorem vc_le {l t α β n : ℕ} (hG : G.HasType l t α β) (hP : 1 ≤ P) (ht : 1 ≤ t)
    (hα : 1 ≤ α) (hβ : 1 ≤ β) (x : Fin n → Fin d → ℝ) (h : ∀ y, ∃ w, G.labels x w = y) :
    (n : ℝ) ≤ 6 * P * (l + 1) * (Real.log (2 * P * (l + 1)) +
      Real.log (8 * Real.exp 1 * N * t * α) + l * Real.log β) := by
  classical
  have hN : 1 ≤ N := G.out.pos
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hP' : (1 : ℝ) ≤ P := by exact_mod_cast hP
  have ht' : (1 : ℝ) ≤ t := by exact_mod_cast ht
  have hα' : (1 : ℝ) ≤ α := by exact_mod_cast hα
  have hβ' : (1 : ℝ) ≤ β := by exact_mod_cast hβ
  have hM : (1 : ℝ) ≤ N * t * α := one_le_mul_of_one_le_of_one_le
    (one_le_mul_of_one_le_of_one_le hN' ht') hα'
  have ha1 : (1 : ℝ) ≤ P * (l + 1) := one_le_mul_of_one_le_of_one_le hP'
    (by linarith [l.cast_nonneg (α := ℝ)])
  have hlM := Real.log_nonneg hM
  have hlβ := Real.log_nonneg hβ'
  have hla := Real.log_nonneg ha1
  have h2 : 0 < Real.log 2 := Real.log_pos one_lt_two
  have h8 : 0 < Real.log 8 := Real.log_pos (by norm_num)
  rw [show 2 * P * (l + 1) = 2 * (P * (l + 1) : ℝ) by ring, show 8 * Real.exp 1 * N * t * α =
    8 * Real.exp 1 * (N * t * α) by ring, Real.log_mul (by norm_num) (by positivity),
    Real.log_mul (x := 8 * Real.exp 1) (by positivity) (by positivity),
    Real.log_mul (x := 8) (by norm_num) (by positivity), Real.log_exp]
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · rw [Nat.cast_zero]; positivity
  obtain ⟨Z, hZ⟩ := G.exists_finset_labels x
  have hall : Z.image (G.labels x) = Finset.univ := Finset.eq_univ_of_forall fun y => by
    obtain ⟨w, rfl⟩ := h y
    obtain ⟨w', hw', h'⟩ := hZ w
    exact Finset.mem_image.2 ⟨w', hw', h'⟩
  have hcard := G.card_labelings_le hG ht hα hβ x Z
  rw [hall, Finset.card_univ, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin] at hcard
  have h1 : Real.log ((2 ^ n : ℕ) : ℝ) ≤ _ :=
    Real.log_le_log (by positivity) (Nat.cast_le.2 hcard)
  have h3 := h1.trans (log_labelings_le (l := l) hN hP ht hα hβ hn (κ := 3) (by norm_num))
  rw [Nat.cast_pow, Real.log_pow, Nat.cast_ofNat] at h3
  have h9 : Real.log (3 * 3) - 1 ≤ Real.log 8 + 1 := by
    have : Real.log (3 * 3) ≤ Real.log (8 * 2) := Real.log_le_log (by norm_num) (by norm_num)
    rw [Real.log_mul (by norm_num) (by norm_num) (x := 8)] at this
    linarith [Real.log_two_lt_d9]
  have h4 : (n : ℝ) * (1 / 3) ≤ n * (Real.log 2 - 1 / 3) := by
    gcongr; linarith [Real.log_two_gt_d9]
  have h5 : (P * (l + 1) : ℝ) * (Real.log (3 * 3) - 1 + Real.log (N * t * α) + l * Real.log β +
      Real.log (P * (l + 1))) ≤ P * (l + 1) * (Real.log 2 + Real.log (P * (l + 1)) +
        (Real.log 8 + 1 + Real.log (N * t * α)) + l * Real.log β) :=
    mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  have h6 : (0 : ℝ) ≤ P * (l + 1) * (Real.log 2 + Real.log (P * (l + 1)) +
        (Real.log 8 + 1 + Real.log (N * t * α)) + l * Real.log β) := by positivity
  have h7 := h3.trans (add_le_add_right h5 _)
  rw [mul_assoc 6, mul_assoc 6]
  linarith

/-! ### The constants of the source -/

/-- One gate that is the constant `0`. -/
def zeroGraph (d : ℕ) : SemialgebraicGraph d 1 1 where
  layer _ := 0
  arity _ := 0
  parent _ i := i.elim0
  gate _ _ := 0
  layer_lt _ i := i.elim0
  out := 0

lemma zeroGraph_hasType : (zeroGraph d).HasType 1 1 1 1 := fun _ =>
  ⟨Nat.zero_lt_one, 0, 0, Fin.elim0, Fin.elim0, Fin.elim0, by simp, fun j => j.elim0,
    fun v => by simp [zeroGraph]⟩

lemma choose_le_card_fitted {n k : ℕ} (hk : 4 * k < n) (x : Fin n → Fin d → ℝ) :
    n.choose k ≤ ((zeroGraph d).fitted x).card := by
  classical
  have hlab : ∀ w j, (zeroGraph d).labels x w j = false := fun w j => by
    have : (zeroGraph d).eval w (x j) = 0 := by rw [eval, value_eq]; rfl
    simp only [labels, this]
    norm_num
  have hT : (Finset.powersetCard k (Finset.univ : Finset (Fin n))).card = n.choose k := by simp
  rw [← hT]
  refine Finset.card_le_card_of_injOn (fun s j => decide (j ∈ s)) (fun s hs => ?_)
    fun s _ s' _ h => ?_
  · have hs := (Finset.mem_powersetCard.1 hs).2
    simp only [fitted, Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_ofPred_eq]
    refine ⟨0, ?_⟩
    simpa only [hlab, ne_eq, decide_eq_false_iff_not, not_not, Finset.filter_univ_mem, hs] using hk
  · ext j
    simpa using congrFun h j

/-- **The printed constants are too small.** With `8 p l² ln (8 e m t α β p (l + 1)) + 4 ln (1 / δ)`
points, as in Theorem 1.2 of Telgarsky (2016), the statement is false. A counterexample is one
classifier, `100` points, and `δ = 256 e ^ (-23)`. -/
theorem telgarsky_random_labels_false :
    ¬ ∀ (d P N l t α β n : ℕ) (G : SemialgebraicGraph d P N) (x : Fin n → Fin d → ℝ) (δ : ℝ),
      G.HasType l t α β → 1 ≤ P → 1 ≤ t → 1 ≤ α → 1 ≤ β → Function.Injective x → 0 < δ → δ ≤ 1 →
      8 * P * l ^ 2 * Real.log (8 * Real.exp 1 * N * t * α * β * (P * (l + 1))) +
        4 * Real.log (1 / δ) ≤ n → ((G.fitted x).card : ℝ) ≤ δ * 2 ^ n := by
  intro h
  have he : (256 : ℝ) * 2 ^ 100 < Real.exp 1 ^ 23 * (Nat.choose 100 24 : ℕ) := by
    have h1 : (2.7182818283 : ℝ) ^ 23 ≤ Real.exp 1 ^ 23 :=
      pow_le_pow_left₀ (by norm_num) Real.exp_one_gt_d9.le _
    refine lt_of_lt_of_le ?_ (mul_le_mul_of_nonneg_right h1 (by positivity))
    have h2 : Nat.choose 100 24 = 79776075565900368755100 := by
      rw [Nat.choose_eq_descFactorial_div_factorial]
      norm_num [Nat.descFactorial, Nat.factorial]
    rw [h2]
    norm_num
  have hδ : (0 : ℝ) < 256 / Real.exp 1 ^ 23 := by positivity
  have hδ1 : 256 / Real.exp 1 ^ 23 ≤ 1 := by
    rw [div_le_one (by positivity)]
    calc (256 : ℝ) ≤ 2 ^ 23 := by norm_num
      _ ≤ _ := pow_le_pow_left₀ (by norm_num) (by linarith [Real.exp_one_gt_d9]) _
  have := h 1 1 1 1 1 1 1 100 (zeroGraph 1) (fun j _ => (j : ℕ)) _ zeroGraph_hasType le_rfl le_rfl
    le_rfl le_rfl (fun i j hij => Fin.ext (by simpa using congrFun hij 0)) hδ hδ1 (by
      have h16 : Real.log 256 = 2 * Real.log 16 := by
        rw [show (256 : ℝ) = 16 ^ 2 by norm_num, Real.log_pow]; norm_num
      have h1 : Real.log (8 * Real.exp 1 * 2) = Real.log 16 + 1 := by
        rw [show 8 * Real.exp 1 * 2 = 16 * Real.exp 1 by ring, Real.log_mul (by norm_num)
          (by positivity), Real.log_exp]
      rw [one_div_div, Real.log_div (by positivity) (by norm_num), Real.log_pow, Real.log_exp, h16]
      norm_num [h1]
      linarith)
  have h2 := (Nat.cast_le (α := ℝ)).2 (choose_le_card_fitted (n := 100) (k := 24) (by norm_num)
    fun j (_ : Fin 1) => ((j : ℕ) : ℝ))
  have h3 := h2.trans this
  rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)] at h3
  linarith

end SemialgebraicGraph

end RigorousNN.FNN
