/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Algebra.MvPolynomial.Funext
import Mathlib.MeasureTheory.Constructions.BorelSpace.Order
import Mathlib.Topology.Algebra.MvPolynomial
import RigorousNN.FNN.PiecewisePolynomial

/-!
# Networks of Semi-Algebraic Gates and Decision Trees

The two classes of approximants in the depth separation of Telgarsky (2016).

* `IsSemialgebraicGate t α β f`: `f : ℝⁿ → ℝ` is `(t, α, β)`-semi-algebraic, a sum of
  polynomials of degree at most `β`, each multiplied by indicators of sign conditions on `t`
  polynomials of degree at most `α`.
* `SemialgebraicNetwork d N`: a directed acyclic graph of `N` gates on `d` inputs, with a
  layer index that increases along the edges. A gate may read the input and every earlier
  layer, so networks with skip connections are included.
* `DecisionTree d`: binary trees with affine tests and constant leaves.

Restricted to a line, a network with `k` layers and `N` gates with `N t α β ≤ 2 ^ k` crosses
a level at most `4 · 2 ^ (k ^ 3)` times (`SemialgebraicNetwork.exists_constantSide`), and a
linear combination of trees crosses it at most once for every inner node
(`exists_constantSide_sum_trees`).
-/

open scoped BigOperators
open MeasureTheory

namespace RigorousNN
namespace FNN

/-! ## Semi-algebraic gates -/

/-- `f : ℝⁿ → ℝ` is `(t, α, β)`-semi-algebraic: there are `t` polynomials `q i` of degree at
most `α` and finitely many triples `(L j, U j, p j)` with `L j`, `U j` sets of indices and
`p j` a polynomial of degree at most `β`, such that `f` is the sum over `j` of `p j` times the
indicators of `q i < 0` for `i ∈ L j` and of `q i ≥ 0` for `i ∈ U j`. -/
def IsSemialgebraicGate (t α β : ℕ) {ι : Type*} (f : (ι → ℝ) → ℝ) : Prop :=
  ∃ (q : Fin t → MvPolynomial ι ℝ) (n : ℕ) (L U : Fin n → Finset (Fin t))
    (p : Fin n → MvPolynomial ι ℝ),
    (∀ i, (q i).totalDegree ≤ α) ∧ (∀ j, (p j).totalDegree ≤ β) ∧
    ∀ v, f v = ∑ j, MvPolynomial.eval v (p j) *
      ((∏ i ∈ L j, if MvPolynomial.eval v (q i) < 0 then 1 else 0) *
        ∏ i ∈ U j, if 0 ≤ MvPolynomial.eval v (q i) then 1 else 0)

private lemma totalDegree_affine_le {ι : Type*} [Fintype ι] (a : ι → ℝ) (b : ℝ) :
    ((∑ i, MvPolynomial.C (a i) * MvPolynomial.X i) + MvPolynomial.C b :
      MvPolynomial ι ℝ).totalDegree ≤ 1 := by
  refine (MvPolynomial.totalDegree_add _ _).trans (max_le ?_ (by simp))
  refine MvPolynomial.totalDegree_finsetSum_le fun i _ => ?_
  refine (MvPolynomial.totalDegree_mul _ _).trans ?_
  simp [MvPolynomial.totalDegree_X]

/-- The standard ReLU gate `v ↦ max (⟨a, v⟩ + b, 0)` is `(1, 1, 1)`-semi-algebraic. -/
theorem isSemialgebraicGate_relu {ι : Type*} [Fintype ι] (a : ι → ℝ) (b : ℝ) :
    IsSemialgebraicGate 1 1 1 fun v : ι → ℝ => NN.relu ((∑ i, a i * v i) + b) := by
  refine ⟨fun _ => (∑ i, MvPolynomial.C (a i) * MvPolynomial.X i) + MvPolynomial.C b, 1,
    fun _ => ∅, fun _ => {0},
    fun _ => (∑ i, MvPolynomial.C (a i) * MvPolynomial.X i) + MvPolynomial.C b,
    fun _ => totalDegree_affine_le a b, fun _ => totalDegree_affine_le a b, fun v => ?_⟩
  simp only [Finset.univ_unique, Finset.sum_singleton, Finset.prod_empty, one_mul,
    Finset.prod_singleton, map_add, map_sum, map_mul, MvPolynomial.eval_C, MvPolynomial.eval_X]
  split_ifs with h
  · rw [relu_of_nonneg h, mul_one]
  · rw [relu_of_nonpos (not_le.mp h).le, mul_zero]

/-- A semi-algebraic gate applied to affine functions of the variables is semi-algebraic with
the same parameters. In particular, fixing some of the arguments of a gate (the parameters of
a network) does not change its type. -/
theorem IsSemialgebraicGate.comp_affine {t α β : ℕ} {ι κ : Type*} [Fintype κ]
    {f : (ι → ℝ) → ℝ} (hf : IsSemialgebraicGate t α β f) (A : ι → κ → ℝ) (b : ι → ℝ) :
    IsSemialgebraicGate t α β fun v : κ → ℝ => f fun i => (∑ j, A i j * v j) + b i := by
  obtain ⟨q, n, L, U, p, hq, hp, h⟩ := hf
  let s : ι → MvPolynomial κ ℝ := fun i =>
    (∑ j, MvPolynomial.C (A i j) * MvPolynomial.X j) + MvPolynomial.C (b i)
  have hdeg : ∀ {r : MvPolynomial ι ℝ} {γ : ℕ}, r.totalDegree ≤ γ →
      (MvPolynomial.aeval s r).totalDegree ≤ γ := by
    intro r γ hr
    rw [MvPolynomial.aeval_def, MvPolynomial.eval₂_eq]
    refine MvPolynomial.totalDegree_finsetSum_le fun m hm => ?_
    refine (MvPolynomial.totalDegree_mul _ _).trans ?_
    rw [MvPolynomial.algebraMap_eq, MvPolynomial.totalDegree_C, zero_add]
    refine (MvPolynomial.totalDegree_finsetProd _ _).trans ?_
    refine le_trans (Finset.sum_le_sum fun i _ => ?_) ((MvPolynomial.le_totalDegree hm).trans hr)
    refine (MvPolynomial.totalDegree_pow _ _).trans ?_
    simpa using Nat.mul_le_mul_left (m i) (totalDegree_affine_le (A i) (b i))
  have heval : ∀ (r : MvPolynomial ι ℝ) (v : κ → ℝ),
      MvPolynomial.eval v (MvPolynomial.aeval s r) =
        MvPolynomial.eval (fun i => (∑ j, A i j * v j) + b i) r := by
    intro r v
    have hid : (MvPolynomial.eval v).comp (algebraMap ℝ (MvPolynomial κ ℝ)) = RingHom.id ℝ := by
      ext r; simp
    rw [MvPolynomial.map_aeval, hid]
    simp only [s, map_add, map_sum, map_mul, MvPolynomial.eval_C, MvPolynomial.eval_X]
    rfl
  exact ⟨fun i => MvPolynomial.aeval s (q i), n, L, U, fun j => MvPolynomial.aeval s (p j),
    fun i => hdeg (hq i), fun j => hdeg (hp j), fun v => by simp only [h, heval]⟩

lemma IsSemialgebraicGate.measurable {t α β : ℕ} {ι : Type*} [Fintype ι] {f : (ι → ℝ) → ℝ}
    (hf : IsSemialgebraicGate t α β f) : Measurable f := by
  obtain ⟨q, n, L, U, p, -, -, h⟩ := hf
  have hc : ∀ r : MvPolynomial ι ℝ, Measurable fun v => MvPolynomial.eval v r := fun r =>
    (MvPolynomial.continuous_eval r).measurable
  rw [funext h]
  refine Finset.measurable_sum _ fun j _ => (hc _).mul (Measurable.mul ?_ ?_)
  · exact Finset.measurable_prod _ fun i _ =>
      Measurable.ite (measurableSet_lt (hc _) measurable_const) measurable_const measurable_const
  · exact Finset.measurable_prod _ fun i _ =>
      Measurable.ite (measurableSet_le measurable_const (hc _)) measurable_const measurable_const

/-- Semi-algebraic gates are bounded on bounded sets. -/
lemma IsSemialgebraicGate.exists_bound {t α β : ℕ} {ι : Type*} [Fintype ι] {f : (ι → ℝ) → ℝ}
    (hf : IsSemialgebraicGate t α β f) (R : ℝ) :
    ∃ B : ℝ, ∀ v : ι → ℝ, (∀ i, |v i| ≤ R) → |f v| ≤ B := by
  obtain ⟨q, n, L, U, p, -, -, h⟩ := hf
  have hK : IsCompact (Set.pi Set.univ fun _ : ι => Set.Icc (-R) R) :=
    isCompact_univ_pi fun _ => isCompact_Icc
  choose B hB using fun j => hK.exists_bound_of_continuousOn
    (MvPolynomial.continuous_eval (p j)).continuousOn
  refine ⟨∑ j, B j, fun v hv => ?_⟩
  rw [h]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  have hind : ∀ (s : Finset (Fin t)) (P : Fin t → Prop) [DecidablePred P],
      |∏ i ∈ s, if P i then (1 : ℝ) else 0| ≤ 1 := by
    intro s P _
    rw [Finset.abs_prod]
    exact Finset.prod_le_one₀ (fun _ _ => abs_nonneg _) fun i _ => by split_ifs <;> simp
  rw [abs_mul, abs_mul]
  have hpj : |MvPolynomial.eval v (p j)| ≤ B j := hB j v fun i _ => abs_le.mp (hv i)
  calc _ ≤ |MvPolynomial.eval v (p j)| * (1 * 1) := by
        gcongr
        · exact hind _ _
        · exact hind _ _
    _ ≤ B j := by simpa using hpj

/-! ## Networks -/

/-- A network of `N` gates on `d` inputs: a directed graph whose edges go from the inputs or
from a gate to a gate of strictly larger layer. -/
structure SemialgebraicNetwork (d N : ℕ) where
  /-- The layer of a gate, counted from `0`. -/
  layer : Fin N → ℕ
  /-- The number of arguments of a gate. -/
  arity : Fin N → ℕ
  /-- The arguments of a gate: inputs of the network or outputs of other gates. -/
  parent : (v : Fin N) → Fin (arity v) → Fin d ⊕ Fin N
  /-- The function computed by a gate. -/
  gate : (v : Fin N) → (Fin (arity v) → ℝ) → ℝ
  /-- Edges increase the layer. -/
  layer_lt : ∀ v i u, parent v i = Sum.inr u → layer u < layer v

namespace SemialgebraicNetwork

variable {d N : ℕ} (net : SemialgebraicNetwork d N)

/-- The value of a gate on the input `x`. -/
noncomputable def value (x : Fin d → ℝ) (v : Fin N) : ℝ :=
  net.gate v fun i =>
    match _h : net.parent v i with
    | .inl j => x j
    | .inr u => value x u
termination_by net.layer v
decreasing_by exact net.layer_lt v i u _h

lemma value_eq (x : Fin d → ℝ) (v : Fin N) :
    net.value x v = net.gate v fun i => Sum.elim x (net.value x) (net.parent v i) := by
  rw [value]
  congr 1
  funext i
  split <;> simp_all

/-- Every gate is `(t, α, β)`-semi-algebraic and lies in one of the layers `0, …, k - 1`. -/
def HasType (k t α β : ℕ) : Prop :=
  ∀ v, net.layer v < k ∧ IsSemialgebraicGate t α β (net.gate v)

variable {net} {k t α β : ℕ}

lemma HasType.measurable (h : net.HasType k t α β) (v : Fin N) :
    Measurable fun x => net.value x v := by
  induction hl : net.layer v using Nat.strong_induction_on generalizing v with
  | _ l ih =>
    simp only [value_eq]
    refine (h v).2.measurable.comp (Measurable.of_eval fun i => ?_)
    cases hp : net.parent v i with
    | inl j => exact measurable_pi_apply j
    | inr u => exact ih _ (hl ▸ net.layer_lt v i u hp) u rfl

lemma HasType.exists_bound (h : net.HasType k t α β) (R : ℝ) (v : Fin N) :
    ∃ B : ℝ, ∀ x : Fin d → ℝ, (∀ i, |x i| ≤ R) → |net.value x v| ≤ B := by
  induction hl : net.layer v using Nat.strong_induction_on generalizing v with
  | _ l ih =>
    have hpar : ∀ i, ∃ B : ℝ, ∀ x : Fin d → ℝ, (∀ i, |x i| ≤ R) →
        |Sum.elim x (net.value x) (net.parent v i)| ≤ B := by
      intro i
      cases hp : net.parent v i with
      | inl j => exact ⟨R, fun x hx => hx j⟩
      | inr u => exact ih _ (hl ▸ net.layer_lt v i u hp) u rfl
    choose B hB using hpar
    obtain ⟨C, hC⟩ := (h v).2.exists_bound (∑ i, |B i|)
    refine ⟨C, fun x hx => ?_⟩
    rw [value_eq]
    refine hC _ fun i => (hB i x hx).trans ((le_abs_self _).trans ?_)
    exact Finset.single_le_sum (f := fun i => |B i|) (fun _ _ => abs_nonneg _) (Finset.mem_univ i)

/-- **Few layers, few pieces.** On a line, all gates in the layers `0, …, l - 1` of a network
of `(t, α, β)`-semi-algebraic gates are piecewise polynomial of degree at most `β ^ l` with
one common breakpoint set, which has fewer than `∏_{i < l} (1 + N t α β ^ i)` points. -/
theorem HasType.isPiecewisePoly (h : net.HasType k t α β) (hβ : 1 ≤ β)
    (a b : Fin d → ℝ) (l : ℕ) :
    ∃ S : Finset ℝ, S.card + 1 ≤ ∏ i ∈ Finset.range l, (1 + N * t * (α * β ^ i)) ∧
      ∀ v, net.layer v < l →
        IsPiecewisePoly (fun z => net.value (fun i => a i * z + b i) v) S (β ^ l) := by
  induction l with
  | zero => exact ⟨∅, by simp, fun v hv => absurd hv (Nat.not_lt_zero _)⟩
  | succ l ih =>
    obtain ⟨S, hS, hval⟩ := ih
    have hpow : β ^ l ≤ β ^ (l + 1) := Nat.pow_le_pow_right hβ (Nat.le_succ l)
    have hpar : ∀ v, net.layer v < l + 1 → ∀ i, IsPiecewisePoly (fun z =>
        Sum.elim (fun i => a i * z + b i) (net.value fun i => a i * z + b i)
          (net.parent v i)) S (β ^ l) := by
      intro v hv i
      cases hp : net.parent v i with
      | inl j => exact (isPiecewisePoly_affine _ _ S).mono subset_rfl (Nat.one_le_pow _ _ hβ)
      | inr u => exact hval u (by have := net.layer_lt v i u hp; omega)
    choose q n L U p hq hp hgate using fun v => (h v).2
    let r : Fin N × Fin t → ℝ → ℝ := fun vi z =>
      if net.layer vi.1 < l + 1 then
        MvPolynomial.eval (fun i => Sum.elim (fun i => a i * z + b i)
          (net.value fun i => a i * z + b i) (net.parent vi.1 i)) (q vi.1 vi.2)
      else 0
    have hr : ∀ vi, IsPiecewisePoly (r vi) S (α * β ^ l) := by
      rintro ⟨v, i⟩
      by_cases hv : net.layer v < l + 1
      · simpa only [r, hv, ite_true] using
          IsPiecewisePoly.mvPolynomial_comp (hpar v hv) (q v i) (hq v i)
      · simp only [r, hv, ite_false]
        exact fun _ _ _ => ⟨0, by simp, fun _ _ => by simp⟩
    obtain ⟨T, hST, hT, hsign⟩ := exists_constant_sign hr
    refine ⟨T, ?_, fun v hv I hI hd => ?_⟩
    · rw [Finset.prod_range_succ]
      refine hT.trans (Nat.mul_le_mul hS ?_)
      simp
    have hdS : Disjoint I (S : Set ℝ) := hd.mono_right (Finset.coe_subset.mpr hST)
    -- On `I` every sign condition of the gate `v` holds everywhere or nowhere.
    have hconst : ∀ i, ∃ s : Prop, ∀ z ∈ I, (0 ≤ MvPolynomial.eval (fun i =>
        Sum.elim (fun i => a i * z + b i) (net.value fun i => a i * z + b i)
          (net.parent v i)) (q v i) ↔ s) := by
      intro i
      rcases hsign I hI hd (v, i) with hs | hs
      · exact ⟨True, fun z hz => iff_true_intro (by simpa only [r, hv, ite_true] using hs z hz)⟩
      · refine ⟨False, fun z hz => iff_false_intro (not_le.mpr ?_)⟩
        simpa only [r, hv, ite_true] using hs z hz
    choose s hs using hconst
    choose P hP hPeq using fun j =>
      IsPiecewisePoly.mvPolynomial_comp (hpar v hv) (p v j) (hp v j) I hI hdS
    classical
    refine ⟨∑ j, Polynomial.C ((∏ i ∈ L v j, if ¬ s i then 1 else 0) *
      ∏ i ∈ U v j, if s i then 1 else 0) * P j, ?_, fun z hz => ?_⟩
    · refine Polynomial.natDegree_sum_le_of_forall_le _ _ fun j _ => ?_
      refine (Polynomial.natDegree_C_mul_le _ _).trans ((hP j).trans ?_)
      rw [pow_succ, mul_comm]
    · change net.value _ v = _
      rw [value_eq, hgate, Polynomial.eval_finsetSum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Polynomial.eval_mul, Polynomial.eval_C, ← hPeq j z hz, mul_comm]
      simp only [← not_le, hs _ z hz]

/-- The arithmetic of the size condition: `N` gates in `k` layers with `N t α β ≤ 2 ^ k`. -/
private lemma pieces_bound {N k t α β : ℕ} (hN : 1 ≤ N) (ht : 1 ≤ t) (hα : 1 ≤ α)
    (hβ : 1 ≤ β) (hsize : N * (t * α * β) ≤ 2 ^ k) :
    (∏ i ∈ Finset.range k, (1 + N * t * (α * β ^ i))) * (1 + β ^ k) ≤ 4 * 2 ^ k ^ 3 := by
  set A := N * t * α with hA
  have hA1 : 1 ≤ A := Nat.mul_pos (Nat.mul_pos hN ht) hα
  have hAβ : A * β ≤ 2 ^ k := by rw [hA]; linarith [hsize, mul_assoc (N * t) α β]
  have hβk : β ≤ 2 ^ k := (Nat.le_mul_of_pos_left β hA1).trans hAβ
  have hprod : ∀ l, ∏ i ∈ Finset.range l, (1 + N * t * (α * β ^ i)) ≤
      2 ^ l * A ^ l * β ^ (∑ i ∈ Finset.range l, i) := by
    intro l
    induction l with
    | zero => simp
    | succ l ih =>
      rw [Finset.prod_range_succ, Finset.sum_range_succ, pow_add]
      have h1 : 1 ≤ A * β ^ l := Nat.mul_pos hA1 (Nat.one_le_pow _ _ hβ)
      calc _ ≤ (2 ^ l * A ^ l * β ^ (∑ i ∈ Finset.range l, i)) * (2 * (A * β ^ l)) := by
            refine Nat.mul_le_mul ih ?_
            have : N * t * (α * β ^ l) = A * β ^ l := by rw [hA]; ring
            omega
        _ = _ := by ring
  have hlast : 1 + β ^ k ≤ 2 * β ^ k := by have := Nat.one_le_pow k β hβ; omega
  set e := ∑ i ∈ Finset.range k, i with he
  have hexp : k + 1 + k * k + k * e ≤ k ^ 3 + 2 := by
    have hG : e * 2 = k * (k - 1) := Finset.sum_range_id_mul_two k
    rcases k with _ | _ | k
    · simp
    · simp [he]
    · have : (k + 2) * e * 2 = (k + 2) * ((k + 2) * (k + 1)) := by
        rw [mul_assoc, hG]; rfl
      nlinarith [Nat.zero_le (k ^ 3), Nat.zero_le (k ^ 2)]
  calc _ ≤ (2 ^ k * A ^ k * β ^ e) * (2 * β ^ k) := Nat.mul_le_mul (hprod k) hlast
    _ = 2 ^ (k + 1) * (A * β) ^ k * β ^ e := by ring
    _ ≤ 2 ^ (k + 1) * (2 ^ k) ^ k * (2 ^ k) ^ e := by gcongr
    _ = 2 ^ (k + 1 + k * k + k * e) := by rw [← pow_mul, ← pow_mul, ← pow_add, ← pow_add]
    _ ≤ 2 ^ (k ^ 3 + 2) := Nat.pow_le_pow_right two_pos hexp
    _ = _ := by ring

/-- **Few layers, few oscillations.** On a line, a network of `(t, α, β)`-semi-algebraic gates
with `k` layers and `N ≤ 2 ^ k / (t α β)` gates lies on one side of a level on every interval
that avoids fewer than `4 · 2 ^ (k ^ 3)` points. -/
theorem HasType.exists_constantSide (h : net.HasType k t α β) (ht : 1 ≤ t) (hα : 1 ≤ α)
    (hβ : 1 ≤ β) (hsize : N * (t * α * β) ≤ 2 ^ k) (o : Fin N) (a b : Fin d → ℝ) (c : ℝ) :
    ∃ T : Finset ℝ, T.card + 1 ≤ 4 * 2 ^ k ^ 3 ∧
      ∀ I : Set ℝ, I.OrdConnected → Disjoint I (T : Set ℝ) →
        ConstantSide (fun z => net.value (fun i => a i * z + b i) o) c I := by
  obtain ⟨S, hS, hval⟩ := h.isPiecewisePoly hβ a b k
  obtain ⟨T, hT, hside⟩ := (hval o (h o).1).exists_constantSide c
  refine ⟨T, hT.trans ((Nat.mul_le_mul_right _ hS).trans ?_), hside⟩
  exact pieces_bound (Nat.lt_of_le_of_lt (Nat.zero_le _) o.2) ht hα hβ hsize

end SemialgebraicNetwork

/-! ## Decision trees -/

/-- Decision trees on `ℝᵈ`: constant leaves, and inner nodes that test `⟨a, x⟩ - b ≥ 0`. -/
inductive DecisionTree (d : ℕ) : Type
  /-- A constant. -/
  | leaf (c : ℝ) : DecisionTree d
  /-- Evaluate `l` if `⟨a, x⟩ - b < 0` and `r` otherwise. -/
  | node (a : Fin d → ℝ) (b : ℝ) (l r : DecisionTree d) : DecisionTree d

namespace DecisionTree

variable {d : ℕ}

/-- The number of nodes, leaves included. -/
def size : DecisionTree d → ℕ
  | leaf _ => 1
  | node _ _ l r => l.size + r.size + 1

open Classical in
/-- The function computed by a tree. -/
noncomputable def eval : DecisionTree d → (Fin d → ℝ) → ℝ
  | leaf c, _ => c
  | node a b l r, x => if 0 ≤ (∑ i, a i * x i) - b then r.eval x else l.eval x

lemma measurable_eval (T : DecisionTree d) : Measurable T.eval := by
  induction T with
  | leaf c => exact measurable_const
  | node a b l r hl hr =>
    refine Measurable.ite (measurableSet_le measurable_const ?_) hr hl
    fun_prop

lemma exists_bound (T : DecisionTree d) : ∃ B : ℝ, ∀ x, |T.eval x| ≤ B := by
  induction T with
  | leaf c => exact ⟨|c|, fun _ => le_rfl⟩
  | node a b l r hl hr =>
    obtain ⟨B, hB⟩ := hl
    obtain ⟨C, hC⟩ := hr
    refine ⟨max B C, fun x => ?_⟩
    rw [eval]
    split_ifs
    · exact (hC x).trans (le_max_right _ _)
    · exact (hB x).trans (le_max_left _ _)

/-- On a line, a tree is constant on every interval that avoids a set with fewer points than
the tree has nodes. -/
lemma exists_constant (T : DecisionTree d) (a b : Fin d → ℝ) :
    ∃ S : Finset ℝ, S.card + 1 ≤ T.size ∧
      ∀ I : Set ℝ, I.OrdConnected → Disjoint I (S : Set ℝ) →
        ∃ c, ∀ z ∈ I, T.eval (fun i => a i * z + b i) = c := by
  classical
  induction T with
  | leaf c => exact ⟨∅, le_rfl, fun _ _ _ => ⟨c, fun _ _ => rfl⟩⟩
  | node w s l r hl hr =>
    obtain ⟨S, hS, hSc⟩ := hl
    obtain ⟨S', hS', hSc'⟩ := hr
    have haff : IsPiecewisePoly (fun z => (∑ i, w i * (a i * z + b i)) - s) ∅ 1 := by
      convert isPiecewisePoly_affine (∑ i, w i * a i) ((∑ i, w i * b i) - s) ∅ using 2 with z
      rw [Finset.sum_mul, ← add_sub_assoc, ← Finset.sum_add_distrib]
      congr 1
      exact Finset.sum_congr rfl fun i _ => by ring
    obtain ⟨Z, hZ, hside⟩ := haff.exists_constantSide 0
    refine ⟨S ∪ S' ∪ Z, ?_, fun I hI hd => ?_⟩
    · have h1 := Finset.card_union_le (S ∪ S') Z
      have h2 := Finset.card_union_le S S'
      simp only [Finset.card_empty] at hZ
      simp only [size]
      omega
    simp only [Finset.coe_union, Set.disjoint_union_right] at hd
    obtain ⟨c, hc⟩ := hSc I hI hd.1.1
    obtain ⟨c', hc'⟩ := hSc' I hI hd.1.2
    rcases hside I hI hd.2 with h | h
    · exact ⟨c', fun z hz => by rw [eval, ite_eq_left (h z hz), hc' z hz]⟩
    · exact ⟨c, fun z hz => by rw [eval, ite_eq_right (not_le.mpr (h z hz)), hc z hz]⟩

end DecisionTree

/-- On a line, a linear combination of decision trees with at most `s` nodes in total lies on
one side of every level on every interval that avoids a set of at most `s` points. -/
theorem exists_constantSide_sum_trees {d n s : ℕ} (w : Fin n → ℝ) (T : Fin n → DecisionTree d)
    (hs : ∑ i, (T i).size ≤ s) (a b : Fin d → ℝ) (c : ℝ) :
    ∃ S : Finset ℝ, S.card ≤ s ∧ ∀ I : Set ℝ, I.OrdConnected → Disjoint I (S : Set ℝ) →
      ConstantSide (fun z => ∑ i, w i * (T i).eval (fun j => a j * z + b j)) c I := by
  classical
  choose S hS hconst using fun i => (T i).exists_constant a b
  refine ⟨Finset.univ.biUnion S, ?_, fun I hI hd => ?_⟩
  · refine Finset.card_biUnion_le.trans (le_trans (Finset.sum_le_sum fun i _ => ?_) hs)
    exact (Nat.le_succ _).trans (hS i)
  have hdi : ∀ i, Disjoint I (S i : Set ℝ) := fun i => hd.mono_right
    (Finset.coe_subset.mpr (Finset.subset_biUnion_of_mem S (Finset.mem_univ i)))
  choose e he using fun i => hconst i I hI (hdi i)
  have hsum : ∀ z ∈ I, ∑ i, w i * (T i).eval (fun j => a j * z + b j) = ∑ i, w i * e i :=
    fun z hz => Finset.sum_congr rfl fun i _ => by rw [he i z hz]
  rcases le_or_gt c (∑ i, w i * e i) with h | h
  · exact Or.inl fun z hz => h.trans_eq (hsum z hz).symm
  · exact Or.inr fun z hz => (hsum z hz).trans_lt h

end FNN
end RigorousNN
