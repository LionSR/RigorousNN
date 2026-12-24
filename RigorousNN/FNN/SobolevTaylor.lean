/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Algebra.MvPolynomial.Degrees
import Mathlib.Analysis.Calculus.BumpFunction.Convolution
import Mathlib.Analysis.Calculus.BumpFunction.FiniteDimension
import Mathlib.Analysis.Distribution.Distribution
import RigorousNN.FNN.YarotskySobolev

/-!
# Yarotsky's Theorem 1 on the unit ball of the Sobolev space `W^{n,∞}([0, 1]ᵈ)`

`RigorousNN.FNN.YarotskySobolev` approximates functions that have local Taylor polynomials of
order `n` at every point of the cube. This file proves that the functions of the source, those
whose weak derivatives up to order `n` are bounded by `1`, are of this kind, and deduces the
theorem as stated there.

1. **Taylor's formula from a table of derivatives** (`HasDerivTable`,
   `HasDerivTable.exists_taylor`): functions `G v`, indexed by the words `v` of partial
   derivatives of length at most `n`, bounded by `1`.
2. **Limits** (`hasTaylorOrder_of_tendsto`): local Taylor polynomials with uniform bounds survive
   convergence on a dense set.
3. **The Sobolev ball** (`sobolevBall`): weak derivatives are derivatives of distributions on the
   open cube, in the sense of Mathlib.
4. **Mollification** (`hasDerivTable_cubeMollify`): convolving the weak derivatives with a bump
   function gives a table of derivatives on a smaller cube.
5. **The theorem** (`sobolevBall_hasTaylorOrder`, `yarotsky_sobolevBall_approx`).

## References

* [Yar17] D. Yarotsky, *Error bounds for approximations with deep ReLU networks*,
  arXiv:1610.01145, Theorem 1.
-/

open scoped BigOperators Topology
open MeasureTheory Set

namespace RigorousNN
namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

variable {d : ℕ}

/-! ## Taylor's formula from a table of derivatives -/

/-- A Taylor estimate for a chain of functions `φ 0, φ 1, …, φ n` on `[0, 1]`, each the derivative
of the one before. -/
lemma taylor_chain {C : ℝ} (n : ℕ) : ∀ φ : ℕ → ℝ → ℝ,
    (∀ k < n, ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (φ k) (φ (k + 1) t) t) →
    (∀ t ∈ Icc (0 : ℝ) 1, |φ n t| ≤ C) → ∀ t ∈ Icc (0 : ℝ) 1,
      |φ 0 t - ∑ k ∈ Finset.range n, φ k 0 / k.factorial * t ^ k| ≤ C := by
  induction n with
  | zero => intro φ _ hb t ht; simpa using hb t ht
  | succ n ih =>
    intro φ hφ hb t ht
    have h0 : (0 : ℝ) ∈ Icc (0 : ℝ) 1 := ⟨le_rfl, zero_le_one⟩
    have hsum : ∀ t, HasDerivAt
        (fun t : ℝ => ∑ k ∈ Finset.range (n + 1), φ k 0 / k.factorial * t ^ k)
        (∑ k ∈ Finset.range n, φ (k + 1) 0 / k.factorial * t ^ k) t := by
      intro t
      have h := HasDerivAt.fun_sum (u := Finset.range (n + 1))
        fun k _ => (hasDerivAt_pow k t).const_mul (φ k 0 / k.factorial)
      convert h using 1
      rw [Finset.sum_range_succ']
      simp only [Nat.cast_zero, zero_mul, mul_zero, add_zero]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [Nat.factorial_succ, Nat.add_sub_cancel]
      push_cast
      field_simp
    have hbound := (convex_Icc (0 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le (C := C)
      (fun s hs => ((hφ 0 n.succ_pos s hs).sub (hsum s)).hasDerivWithinAt)
      (fun s hs => ih (fun k => φ (k + 1)) (fun k hk => hφ (k + 1) (by omega)) hb s hs) h0 ht
    have hzero : ∑ k ∈ Finset.range (n + 1), φ k 0 / k.factorial * (0 : ℝ) ^ k = φ 0 0 := by
      rw [Finset.sum_range_succ']
      simp
    have hC : 0 ≤ C := (abs_nonneg _).trans (hb 0 h0)
    simp only [Pi.sub_apply, hzero, sub_self, sub_zero, Real.norm_eq_abs] at hbound
    refine hbound.trans ?_
    rw [abs_of_nonneg ht.1]
    exact mul_le_of_le_one_right hC ht.2

/-- `G` is a table of partial derivatives up to order `n` on `Q`, bounded by `1`: `G v` is the
derivative of `G []` along the coordinate directions in the word `v`. -/
structure HasDerivTable (n : ℕ) (Q : Set (Fin d → ℝ))
    (G : List (Fin d) → (Fin d → ℝ) → ℝ) : Prop where
  /-- `G (i :: v)` is the `i`-th partial derivative of `G v`. -/
  hasFDerivAt : ∀ v, v.length < n → ∀ x ∈ Q,
    HasFDerivAt (G v) (∑ i, G (i :: v) x • ContinuousLinearMap.proj (R := ℝ) i) x
  /-- All entries are bounded by `1`. -/
  bound : ∀ v, v.length ≤ n → ∀ x ∈ Q, |G v x| ≤ 1

/-- The derivative of order `k` of `G v` in the direction `h`. -/
def directional (G : List (Fin d) → (Fin d → ℝ) → ℝ) (h : Fin d → ℝ) :
    ℕ → List (Fin d) → (Fin d → ℝ) → ℝ
  | 0, v, x => G v x
  | k + 1, v, x => ∑ i, h i * directional G h k (i :: v) x

/-- The homogeneous polynomial `h ↦ directional G h k v a`. -/
noncomputable def directionalPoly (G : List (Fin d) → (Fin d → ℝ) → ℝ) (a : Fin d → ℝ) :
    ℕ → List (Fin d) → MvPolynomial (Fin d) ℝ
  | 0, v => MvPolynomial.C (G v a)
  | k + 1, v => ∑ i, MvPolynomial.X i * directionalPoly G a k (i :: v)

lemma eval_directionalPoly (G : List (Fin d) → (Fin d → ℝ) → ℝ) (a h : Fin d → ℝ) (k : ℕ) :
    ∀ v, MvPolynomial.eval h (directionalPoly G a k v) = directional G h k v a := by
  induction k with
  | zero => intro v; simp [directionalPoly, directional]
  | succ k ih => intro v; simp [directionalPoly, directional, ih]

lemma totalDegree_directionalPoly (G : List (Fin d) → (Fin d → ℝ) → ℝ) (a : Fin d → ℝ) (k : ℕ) :
    ∀ v, (directionalPoly G a k v).totalDegree ≤ k := by
  induction k with
  | zero => intro v; simp [directionalPoly]
  | succ k ih =>
    intro v
    refine MvPolynomial.totalDegree_finsetSum_le fun i _ => ?_
    refine (MvPolynomial.totalDegree_mul _ _).trans ?_
    rw [MvPolynomial.totalDegree_X]
    have := ih (i :: v)
    omega

namespace HasDerivTable

variable {n : ℕ} {Q : Set (Fin d → ℝ)} {G : List (Fin d) → (Fin d → ℝ) → ℝ}

lemma mono (hG : HasDerivTable n Q G) {m : ℕ} (hm : m ≤ n) : HasDerivTable m Q G :=
  ⟨fun v hv => hG.hasFDerivAt v (hv.trans_le hm), fun v hv => hG.bound v (hv.trans hm)⟩

lemma hasDerivAt_directional (hG : HasDerivTable n Q G) (a h : Fin d → ℝ) {t : ℝ}
    (ht : a + t • h ∈ Q) (k : ℕ) : ∀ v : List (Fin d), v.length + k < n →
      HasDerivAt (fun t : ℝ => directional G h k v (a + t • h))
        (directional G h (k + 1) v (a + t • h)) t := by
  induction k with
  | zero =>
    intro v hv
    have hline : HasDerivAt (fun t : ℝ => a + t • h) h t := by
      simpa using ((hasDerivAt_id t).smul_const h).const_add a
    have := (hG.hasFDerivAt v hv _ ht).comp_hasDerivAt t hline
    convert this using 1
    · rfl
    · simp [directional, mul_comm]
  | succ k ih =>
    intro v hv
    exact HasDerivAt.fun_sum fun i _ =>
      (ih (i :: v) (by simp only [List.length_cons]; omega)).const_mul (h i)

lemma abs_directional_le (hG : HasDerivTable n Q G) (h : Fin d → ℝ) {x : Fin d → ℝ} (hx : x ∈ Q)
    (k : ℕ) : ∀ v : List (Fin d), v.length + k ≤ n →
      |directional G h k v x| ≤ (d * ‖h‖) ^ k := by
  induction k with
  | zero => intro v hv; simpa [directional] using hG.bound v hv x hx
  | succ k ih =>
    intro v hv
    calc |directional G h (k + 1) v x|
        ≤ ∑ i, |h i * directional G h k (i :: v) x| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i : Fin d, ‖h‖ * (d * ‖h‖) ^ k := Finset.sum_le_sum fun i _ => by
          rw [abs_mul]
          exact mul_le_mul (norm_le_pi_norm h i)
            (ih _ (by simp only [List.length_cons]; omega)) (abs_nonneg _) (norm_nonneg _)
      _ = (d * ‖h‖) ^ (k + 1) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring

lemma abs_coeff_directionalPoly_le (hG : HasDerivTable n Q G) {a : Fin d → ℝ} (ha : a ∈ Q)
    (k : ℕ) : ∀ v : List (Fin d), v.length + k ≤ n → ∀ m : Fin d →₀ ℕ,
      |(directionalPoly G a k v).coeff m| ≤ (d : ℝ) ^ k := by
  induction k with
  | zero =>
    intro v hv m
    rw [directionalPoly, MvPolynomial.coeff_C]
    split_ifs
    · simpa using hG.bound v hv a ha
    · simp
  | succ k ih =>
    intro v hv m
    rw [directionalPoly, MvPolynomial.coeff_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    refine (Finset.sum_le_sum (g := fun _ => (d : ℝ) ^ k) fun i _ => ?_).trans
      (by simp [pow_succ, mul_comm])
    rw [MvPolynomial.coeff_X_mul']
    split_ifs
    · exact ih _ (by simp only [List.length_cons]; omega) _
    · simp

/-- The Taylor estimate for a table of derivatives, with the polynomial in unexpanded form. -/
lemma taylor (hG : HasDerivTable n Q G) (hQ : Convex ℝ Q) {a x : Fin d → ℝ} (ha : a ∈ Q)
    (hx : x ∈ Q) :
    |G [] x - ∑ k ∈ Finset.range n, directional G (x - a) k [] a / k.factorial| ≤
      (d * ‖x - a‖) ^ n := by
  have hseg : ∀ t ∈ Icc (0 : ℝ) 1, a + t • (x - a) ∈ Q := fun t ht =>
    hQ.add_smul_sub_mem ha hx ht
  have := taylor_chain n (fun k t => directional G (x - a) k [] (a + t • (x - a)))
    (fun k hk t ht => hG.hasDerivAt_directional a (x - a) (hseg t ht) k [] (by simpa using hk))
    (fun t ht => hG.abs_directional_le (x - a) (hseg t ht) n [] (by simp)) 1 ⟨zero_le_one, le_rfl⟩
  simpa [directional] using this

/-- The first entry of a table of order at least `1` is Lipschitz continuous. -/
lemma lipschitz (hG : HasDerivTable n Q G) (hn : 1 ≤ n) (hQ : Convex ℝ Q) {a x : Fin d → ℝ}
    (ha : a ∈ Q) (hx : x ∈ Q) : |G [] x - G [] a| ≤ d * ‖x - a‖ := by
  simpa [directional] using (hG.mono hn).taylor hQ ha hx

end HasDerivTable

/-- A polynomial of total degree less than `s` as a sum over `multiIndices d s`. -/
lemma eval_eq_sum_multiIndices {s : ℕ} (q : MvPolynomial (Fin d) ℝ) (hq : q.totalDegree < s)
    (h : Fin d → ℝ) :
    MvPolynomial.eval h q = ∑ α ∈ multiIndices d s,
      q.coeff (Finsupp.equivFunOnFinite.symm fun i => (α i : ℕ)) * ∏ i, h i ^ (α i : ℕ) := by
  classical
  let e : (Fin d → Fin s) → (Fin d →₀ ℕ) := fun α =>
    Finsupp.equivFunOnFinite.symm fun i => (α i : ℕ)
  have he : Function.Injective e := fun α β hαβ => by
    funext i
    exact Fin.ext (DFunLike.congr_fun hαβ i)
  rw [MvPolynomial.eval_eq']
  have hsub : q.support ⊆ (multiIndices d s).image e := by
    intro m hm
    have hdeg : ∑ i, m i < s := by
      have := MvPolynomial.le_totalDegree hm
      rw [Finsupp.sum_fintype _ _ fun _ => rfl] at this
      omega
    have hi : ∀ i, m i < s := fun i =>
      (Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)).trans_lt hdeg
    refine Finset.mem_image.mpr ⟨fun i => ⟨m i, hi i⟩, ?_, ?_⟩
    · simpa [multiIndices] using hdeg
    · ext i; simp [e]
  rw [Finset.sum_subset hsub fun m _ hm => by
    rw [MvPolynomial.notMem_support_iff.mp hm, zero_mul], Finset.sum_image he.injOn]
  rfl

/-- The constant in the local Taylor polynomials of the unit ball of `W^{n,∞}([0, 1]ᵈ)`. -/
def sobolevConst (d n : ℕ) : ℝ := (n + 1) * (d + 1) ^ n

lemma sobolevConst_pos (d n : ℕ) : 0 < sobolevConst d n := by unfold sobolevConst; positivity

/-- **Taylor's formula from a table of derivatives**, in the form used by `HasTaylorOrder`. -/
theorem HasDerivTable.exists_taylor {n : ℕ} {Q : Set (Fin d → ℝ)}
    {G : List (Fin d) → (Fin d → ℝ) → ℝ} (hG : HasDerivTable n Q G) (hn : 1 ≤ n)
    (hQ : Convex ℝ Q) {a : Fin d → ℝ} (ha : a ∈ Q) :
    ∃ c : (Fin d → Fin n) → ℝ, (∀ α, |c α| ≤ sobolevConst d n) ∧ ∀ x ∈ Q,
      |G [] x - ∑ α ∈ multiIndices d n, c α * monomial α a x| ≤
        sobolevConst d n * ‖x - a‖ ^ n := by
  let q : MvPolynomial (Fin d) ℝ := ∑ k ∈ Finset.range n,
    MvPolynomial.C (1 / (k.factorial : ℝ)) * directionalPoly G a k []
  have hdeg : q.totalDegree < n := by
    refine Nat.lt_of_le_pred hn (MvPolynomial.totalDegree_finsetSum_le fun k hk => ?_)
    refine (MvPolynomial.totalDegree_mul _ _).trans ?_
    rw [MvPolynomial.totalDegree_C, zero_add]
    exact (totalDegree_directionalPoly G a k []).trans
      (Nat.le_pred_of_lt (Finset.mem_range.mp hk))
  have hpow : ∀ k ≤ n, (d : ℝ) ^ k ≤ (d + 1) ^ n := fun k hk =>
    (pow_le_pow_left₀ (by positivity) (by linarith) k).trans
      (pow_le_pow_right₀ (by linarith [Nat.cast_nonneg (α := ℝ) d]) hk)
  refine ⟨fun α => q.coeff (Finsupp.equivFunOnFinite.symm fun i => (α i : ℕ)), fun α => ?_,
    fun x hx => ?_⟩
  · simp only [q, MvPolynomial.coeff_sum, MvPolynomial.coeff_C_mul]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc _ ≤ ∑ _k ∈ Finset.range n, ((d : ℝ) + 1) ^ n := Finset.sum_le_sum fun k hk => by
          have hk' := (Finset.mem_range.mp hk).le
          rw [abs_mul, abs_of_nonneg (by positivity)]
          have h1 : 1 / (k.factorial : ℝ) ≤ 1 :=
            (div_le_one (by positivity)).mpr (by exact_mod_cast k.factorial_pos)
          exact (mul_le_of_le_one_left (abs_nonneg _) h1).trans
            ((hG.abs_coeff_directionalPoly_le ha k [] (by simpa using hk') _).trans (hpow k hk'))
      _ ≤ sobolevConst d n := by
          rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul, sobolevConst]
          gcongr
          linarith
  · have heval : ∑ α ∈ multiIndices d n,
        q.coeff (Finsupp.equivFunOnFinite.symm fun i => (α i : ℕ)) * monomial α a x =
          ∑ k ∈ Finset.range n, directional G (x - a) k [] a / k.factorial := by
      have := eval_eq_sum_multiIndices q hdeg (x - a)
      simp only [Pi.sub_apply] at this
      rw [show (∑ α ∈ multiIndices d n, _ * monomial α a x) = _ from this.symm]
      simp only [q, map_sum, map_mul, MvPolynomial.eval_C, eval_directionalPoly]
      exact Finset.sum_congr rfl fun k _ => by ring
    rw [heval]
    refine (hG.taylor hQ ha hx).trans ?_
    rw [mul_pow, sobolevConst]
    have := hpow n le_rfl
    have h1 : (1 : ℝ) ≤ n + 1 := by linarith [Nat.cast_nonneg (α := ℝ) n]
    gcongr
    exact this.trans (le_mul_of_one_le_left (by positivity) h1)

/-! ## Limits -/

/-- **Local Taylor polynomials survive limits.** Suppose that the functions `f j` have local
Taylor polynomials of order `s` with constant `M` on sets `Q j` that exhaust the cube, and
converge to a continuous function `F` on a dense set. Then `F` has local Taylor polynomials of
order `s` with constant `M` on the cube. -/
theorem hasTaylorOrder_of_tendsto {s : ℕ} {M : ℝ} (hM : 0 ≤ M) {F : (Fin d → ℝ) → ℝ}
    (hF : Continuous F) {f : ℕ → (Fin d → ℝ) → ℝ} {Q : ℕ → Set (Fin d → ℝ)}
    {D : Set (Fin d → ℝ)} (hD : Icc 0 1 ⊆ closure D)
    (hDQ : ∀ x ∈ D, ∀ᶠ j in Filter.atTop, x ∈ Q j)
    (hlim : ∀ x ∈ D, Filter.Tendsto (fun j => f j x) Filter.atTop (𝓝 (F x)))
    (hQ : ∀ a ∈ Icc (0 : Fin d → ℝ) 1, ∃ b : ℕ → Fin d → ℝ, (∀ j, b j ∈ Q j) ∧
      Filter.Tendsto b Filter.atTop (𝓝 a))
    (hf : ∀ j, ∀ a ∈ Q j, ∃ c : (Fin d → Fin s) → ℝ, (∀ α, |c α| ≤ M) ∧ ∀ x ∈ Q j,
      |f j x - ∑ α ∈ multiIndices d s, c α * monomial α a x| ≤ M * ‖x - a‖ ^ s) :
    HasTaylorOrder d s M F := by
  refine ⟨hM, fun a ha => ?_⟩
  obtain ⟨b, hbQ, hba⟩ := hQ a ⟨fun i => (ha i).1, fun i => (ha i).2⟩
  choose c hcM hc using fun j => hf j (b j) (hbQ j)
  have hK : IsCompact (Set.pi univ fun _ : Fin d → Fin s => Icc (-M) M) :=
    isCompact_univ_pi fun _ => isCompact_Icc
  obtain ⟨c₀, hc₀, u, hu, hcu⟩ := hK.tendsto_subseq fun j α _ => abs_le.mp (hcM j α)
  refine ⟨c₀, fun α _ => abs_le.mpr (hc₀ α (mem_univ _)), fun x hx => ?_⟩
  have hclosed : IsClosed {x : Fin d → ℝ |
      |F x - ∑ α ∈ multiIndices d s, c₀ α * monomial α a x| ≤ M * ‖x - a‖ ^ s} := by
    refine isClosed_le ?_ (by fun_prop)
    unfold monomial
    fun_prop
  refine hclosed.closure_subset_iff.mpr (fun x hxD => ?_)
    (hD ⟨fun i => (hx i).1, fun i => (hx i).2⟩)
  have hbu := hba.comp hu.tendsto_atTop
  have h1 : Filter.Tendsto (fun j => |f (u j) x -
      ∑ α ∈ multiIndices d s, c (u j) α * monomial α (b (u j)) x|) Filter.atTop
      (𝓝 |F x - ∑ α ∈ multiIndices d s, c₀ α * monomial α a x|) := by
    refine (((hlim x hxD).comp hu.tendsto_atTop).sub (tendsto_finsetSum _ fun α _ => ?_)).abs
    refine (tendsto_pi_nhds.mp hcu α).mul (tendsto_finsetProd _ fun i _ => ?_)
    exact (tendsto_const_nhds.sub (tendsto_pi_nhds.mp hbu i)).pow _
  have h2 : Filter.Tendsto (fun j => M * ‖x - b (u j)‖ ^ s) Filter.atTop
      (𝓝 (M * ‖x - a‖ ^ s)) :=
    ((tendsto_const_nhds.sub hbu).norm.pow s).const_mul M
  refine le_of_tendsto_of_tendsto h1 h2 ?_
  filter_upwards [hu.tendsto_atTop.eventually (hDQ x hxD)] with j hj using hc (u j) x hj

/-! ## The Sobolev ball -/

open scoped Distributions LineDeriv

/-- The open unit cube. -/
def openCube (d : ℕ) : TopologicalSpace.Opens (Fin d → ℝ) :=
  ⟨Set.pi univ fun _ => Ioo 0 1, isOpen_set_pi finite_univ fun _ _ => isOpen_Ioo⟩

/-- The distribution on the open cube defined by a function. -/
noncomputable def toDistribution (f : (Fin d → ℝ) → ℝ) : 𝓓'(openCube d, ℝ) :=
  Distribution.ofFun (openCube d) f volume ⊤

/-- `g` is measurable and bounded by `1` almost everywhere on the open cube. -/
def UnitBounded (g : (Fin d → ℝ) → ℝ) : Prop :=
  AEStronglyMeasurable g (volume.restrict (openCube d)) ∧
    ∀ᵐ x ∂volume.restrict (openCube d), |g x| ≤ 1

/-- The unit ball `F_{n,d}` of the Sobolev space `W^{n,∞}([0, 1]ᵈ)`: all weak derivatives
`∂_{v 1} ⋯ ∂_{v m} f` of order `m ≤ n` are functions bounded by `1` almost everywhere. Weak
derivatives are derivatives of the distribution defined by `f` on the open cube; the case `m = 0`
is the bound on `f` itself. -/
def sobolevBall (n d : ℕ) : Set ((Fin d → ℝ) → ℝ) :=
  {f | LocallyIntegrableOn f (openCube d) ∧ ∀ m ≤ n, ∀ v : Fin m → Fin d,
    ∃ g : (Fin d → ℝ) → ℝ, UnitBounded g ∧
      ∂^{fun j => (Pi.single (v j) 1 : Fin d → ℝ)} (toDistribution f) = toDistribution g}

/-! ## Mollification -/

section Mollify

/-- The convolution of `g`, extended by `0` outside the open cube, with a bump function. -/
noncomputable def cubeMollify (φ : ContDiffBump (0 : Fin d → ℝ)) (g : (Fin d → ℝ) → ℝ) :
    (Fin d → ℝ) → ℝ :=
  convolution (indicator (openCube d) g) (φ.normed volume) (ContinuousLinearMap.lsmul ℝ ℝ).flip
    volume

lemma cubeMollify_apply (φ : ContDiffBump (0 : Fin d → ℝ)) (g : (Fin d → ℝ) → ℝ) (x : Fin d → ℝ) :
    cubeMollify φ g x = ∫ t, φ.normed volume (x - t) * indicator (openCube d) g t := rfl

lemma isOpen_openCube : IsOpen (openCube d : Set (Fin d → ℝ)) := (openCube d).isOpen

lemma volume_openCube_lt_top : volume (openCube d : Set (Fin d → ℝ)) < ⊤ := by
  change volume (Set.pi univ fun _ : Fin d => Ioo (0 : ℝ) 1) < ⊤
  simp [Real.volume_pi_Ioo]

variable {g g' : (Fin d → ℝ) → ℝ}

lemma UnitBounded.integrable (hg : UnitBounded g) : Integrable (indicator (openCube d) g) := by
  rw [integrable_indicator_iff isOpen_openCube.measurableSet]
  have : IsFiniteMeasure (volume.restrict (openCube d : Set (Fin d → ℝ))) :=
    ⟨by simpa using volume_openCube_lt_top⟩
  exact Integrable.of_bound hg.1 1 (by simpa using hg.2)

lemma UnitBounded.locallyIntegrableOn (hg : UnitBounded g) :
    LocallyIntegrableOn g (openCube d) := by
  have := hg.integrable
  rw [integrable_indicator_iff isOpen_openCube.measurableSet] at this
  exact this.locallyIntegrableOn

lemma UnitBounded.ae_le (hg : UnitBounded g) : ∀ᵐ x, |indicator (openCube d) g x| ≤ 1 := by
  have := (ae_restrict_iff' isOpen_openCube.measurableSet).mp hg.2
  filter_upwards [this] with x hx
  by_cases h : x ∈ (openCube d : Set (Fin d → ℝ))
  · rw [indicator_of_mem h]; exact hx h
  · simp [indicator_of_notMem h]

lemma abs_cubeMollify_le (φ : ContDiffBump (0 : Fin d → ℝ)) (hg : UnitBounded g) (x : Fin d → ℝ) :
    |cubeMollify φ g x| ≤ 1 := by
  have hint : Integrable fun t => φ.normed volume (x - t) :=
    φ.integrable_normed.comp_sub_left x
  calc |cubeMollify φ g x| ≤ ∫ t, φ.normed volume (x - t) := by
        rw [cubeMollify_apply, ← Real.norm_eq_abs]
        refine norm_integral_le_of_norm_le hint ?_
        filter_upwards [hg.ae_le] with t ht
        rw [norm_mul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (φ.nonneg_normed _)]
        exact mul_le_of_le_one_right (φ.nonneg_normed _) ht
    _ = 1 := by rw [integral_sub_left_eq_self (φ.normed volume) volume x, φ.integral_normed]

/-- The test function `t ↦ φ (x - t)`. -/
noncomputable def bumpTest (φ : ContDiffBump (0 : Fin d → ℝ)) (x : Fin d → ℝ)
    (hx : Metric.closedBall x φ.rOut ⊆ openCube d) : 𝓓(openCube d, ℝ) :=
  have hsupp : Function.support (fun t => φ.normed volume (x - t)) ⊆
      Metric.closedBall x φ.rOut := fun t ht => by
    have : x - t ∈ Function.support (φ.normed volume) := ht
    rw [φ.support_normed_eq, mem_ball_zero_iff] at this
    rw [Metric.mem_closedBall, dist_eq_norm, norm_sub_rev]
    exact this.le
  { toFun := fun t => φ.normed volume (x - t)
    contDiff' := φ.contDiff_normed.comp (contDiff_const.sub contDiff_id)
    hasCompactSupport' := HasCompactSupport.of_support_subset_isCompact
      (isCompact_closedBall _ _) hsupp
    tsupport_subset' := (closure_minimal hsupp Metric.isClosed_closedBall).trans hx }

/-- **Mollification turns weak derivatives into derivatives.** If `g' i` is the weak derivative
of `g` in the direction `i`, the mollification of `g` is differentiable with partial derivatives
the mollifications of the `g' i`, at every point whose `φ.rOut`-ball lies in the open cube. -/
lemma hasFDerivAt_cubeMollify (φ : ContDiffBump (0 : Fin d → ℝ)) {g : (Fin d → ℝ) → ℝ}
    {g' : Fin d → (Fin d → ℝ) → ℝ} (hg : UnitBounded g) (hg' : ∀ i, UnitBounded (g' i))
    (hweak : ∀ i, ∂_{(Pi.single i 1 : Fin d → ℝ)} (toDistribution g) = toDistribution (g' i))
    {x : Fin d → ℝ} (hx : Metric.closedBall x φ.rOut ⊆ openCube d) :
    HasFDerivAt (cubeMollify φ g)
      (∑ i, cubeMollify φ (g' i) x •
        ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) i) x := by
  have hcs : HasCompactSupport (φ.normed volume) := φ.hasCompactSupport_normed
  have hsm : ContDiff ℝ 1 (φ.normed volume) := φ.contDiff_normed
  have h := hcs.hasFDerivAt_convolution_right (ContinuousLinearMap.lsmul ℝ ℝ).flip
    hg.integrable.locallyIntegrable hsm x
  refine h.congr_fderiv (ContinuousLinearMap.coe_injective
    (LinearMap.pi_ext (φ := fun _ : Fin d => ℝ) fun i r => ?_))
  rw [ContinuousLinearMap.coe_coe, ContinuousLinearMap.coe_coe]
  -- Both sides are linear in `r`; compare the partial derivatives.
  rw [show (Pi.single i r : Fin d → ℝ) = r • Pi.single i 1 by
    rw [← Pi.single_smul, smul_eq_mul, mul_one], map_smul, map_smul]
  congr 1
  have hright : (∑ j, cubeMollify φ (g' j) x •
      ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) j) (Pi.single i 1) =
        cubeMollify φ (g' i) x := by
    simp [Pi.single_apply]
  rw [hright, convolution_precompR_apply _ hg.integrable.locallyIntegrable (hcs.fderiv ℝ)
    (hsm.continuous_fderiv one_ne_zero)]
  have htest := DFunLike.congr_fun (hweak i) (bumpTest φ x hx)
  rw [Distribution.lineDerivOp_apply_apply, toDistribution, toDistribution,
    Distribution.ofFun_apply hg.locallyIntegrableOn,
    Distribution.ofFun_apply (hg' i).locallyIntegrableOn] at htest
  have hderiv : ∀ t, (-∂_{(Pi.single i 1 : Fin d → ℝ)} (bumpTest φ x hx)) t =
      fderiv ℝ (φ.normed volume) (x - t) (Pi.single i 1) := by
    intro t
    change -((∂_{(Pi.single i 1 : Fin d → ℝ)} (bumpTest φ x hx)) t) = _
    rw [TestFunction.lineDerivOp_eq_lineDerivCLM ℝ, TestFunction.lineDerivCLM_apply, ite_eq_left le_top]
    have h1 : HasFDerivAt (fun t => φ.normed volume (x - t))
        ((fderiv ℝ (φ.normed volume) (x - t)).comp (-ContinuousLinearMap.id ℝ (Fin d → ℝ))) t :=
      ((hsm.differentiable one_ne_zero) _).hasFDerivAt.comp t
        ((hasFDerivAt_id t).const_sub x)
    rw [show lineDeriv ℝ (bumpTest φ x hx) t (Pi.single i 1) = _ from
      (h1.hasLineDerivAt (Pi.single i 1)).lineDeriv]
    simp
  -- Test functions vanish outside the cube, so the extensions by `0` do not matter.
  have hcut : ∀ (ψ : 𝓓(openCube d, ℝ)) (u : (Fin d → ℝ) → ℝ),
      ∫ t, ψ t • u t = ∫ t, ψ t * indicator (openCube d) u t := fun ψ u => by
    refine integral_congr_ae (Filter.Eventually.of_forall fun t => ?_)
    by_cases ht : t ∈ (openCube d : Set (Fin d → ℝ))
    · simp only [indicator_of_mem ht, smul_eq_mul]
    · simp only [indicator_of_notMem ht, mul_zero, show ψ t = 0 from ψ.zero_on_compl ht, zero_smul]
  rw [hcut, hcut] at htest
  simp only [hderiv] at htest
  exact htest

/-- Mollifying the weak derivatives of `f` gives a table of derivatives of the mollification of
`f`, on every set whose points are the centres of `φ.rOut`-balls in the open cube. -/
theorem hasDerivTable_cubeMollify (φ : ContDiffBump (0 : Fin d → ℝ)) {n : ℕ}
    {G : List (Fin d) → (Fin d → ℝ) → ℝ} (hG : ∀ v, v.length ≤ n → UnitBounded (G v))
    (hweak : ∀ v, v.length < n → ∀ i,
      ∂_{(Pi.single i 1 : Fin d → ℝ)} (toDistribution (G v)) = toDistribution (G (i :: v)))
    {Q : Set (Fin d → ℝ)} (hQ : ∀ x ∈ Q, Metric.closedBall x φ.rOut ⊆ openCube d) :
    HasDerivTable n Q fun v => cubeMollify φ (G v) where
  hasFDerivAt v hv x hx := hasFDerivAt_cubeMollify φ (hG v hv.le)
    (fun i => hG (i :: v) (by simpa using hv)) (hweak v hv) (hQ x hx)
  bound v hv x _ := abs_cubeMollify_le φ (hG v hv) x

end Mollify

/-! ## The theorem -/

/-- **The Sobolev ball consists of functions with local Taylor polynomials.** Every `f` in the
unit ball of `W^{n,∞}([0, 1]ᵈ)`, `n ≥ 1`, agrees almost everywhere on the cube with a continuous
function that has local Taylor polynomials of order `n` at every point of the cube, with a
constant depending only on `d` and `n`. -/
theorem sobolevBall_hasTaylorOrder {n : ℕ} (hn : 1 ≤ n) {f : (Fin d → ℝ) → ℝ}
    (hf : f ∈ sobolevBall n d) :
    ∃ F : (Fin d → ℝ) → ℝ, Continuous F ∧ f =ᵐ[volume.restrict (openCube d)] F ∧
      HasTaylorOrder d n (sobolevConst d n) F := by
  obtain ⟨hfl, hder⟩ := hf
  -- The weak derivatives, indexed by words.
  have hex : ∀ v : List (Fin d), ∃ g : (Fin d → ℝ) → ℝ, v.length ≤ n → UnitBounded g ∧
      ∂^{fun j => (Pi.single (v.get j) 1 : Fin d → ℝ)} (toDistribution f) =
        toDistribution g := fun v => by
    by_cases hv : v.length ≤ n
    · obtain ⟨g, hg⟩ := hder _ hv v.get
      exact ⟨g, fun _ => hg⟩
    · exact ⟨0, fun h => absurd h hv⟩
  choose G hG using hex
  have hweak : ∀ v, v.length < n → ∀ i,
      ∂_{(Pi.single i 1 : Fin d → ℝ)} (toDistribution (G v)) = toDistribution (G (i :: v)) := by
    intro v hv i
    rw [← (hG v hv.le).2, ← (hG (i :: v) (by simpa using hv)).2]
    exact (LineDeriv.iteratedLineDerivOp_succ_left
      (fun j : Fin (v.length + 1) => (Pi.single ((i :: v).get j) 1 : Fin d → ℝ))
      (toDistribution f)).symm
  have hG0 : f =ᵐ[volume.restrict (openCube d)] G [] :=
    Distribution.ofFun_injective hfl (hG [] (Nat.zero_le _)).1.locallyIntegrableOn
      (hG [] (Nat.zero_le _)).2
  -- Mollify at scale `η j / 2` on the cube with a margin `η j`.
  let η : ℕ → ℝ := fun j => 1 / ((j : ℝ) + 1 + 1)
  have hη0 : ∀ j, 0 < η j := fun j => by positivity
  have hη : Filter.Tendsto η Filter.atTop (𝓝 0) :=
    (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).comp (Filter.tendsto_add_atTop_nat 1)
      |>.congr fun j => by simp [η]
  have hη1 : ∀ j, η j ≤ 1 / 2 := fun j =>
    one_div_le_one_div_of_le two_pos (by linarith [Nat.cast_nonneg (α := ℝ) j])
  let φ : ℕ → ContDiffBump (0 : Fin d → ℝ) := fun j =>
    ⟨η j / 4, η j / 2, by linarith [hη0 j], by linarith [hη0 j]⟩
  let Q : ℕ → Set (Fin d → ℝ) := fun j => Icc (fun _ => η j) (fun _ => 1 - η j)
  have hQball : ∀ j, ∀ x ∈ Q j, Metric.closedBall x (φ j).rOut ⊆ openCube d := by
    intro j x hx t ht i _
    have h1 : |t i - x i| ≤ η j / 2 :=
      (norm_le_pi_norm (t - x) i).trans (by simpa [dist_eq_norm] using ht)
    have h2 := abs_le.mp h1
    have h3 := hx.1 i
    have h4 := hx.2 i
    have h5 := hη0 j
    simp only at h3 h4
    exact ⟨by linarith, by linarith⟩
  have htable : ∀ j, HasDerivTable n (Q j) fun v => cubeMollify (φ j) (G v) := fun j =>
    hasDerivTable_cubeMollify (φ j) (fun v hv => (hG v hv).1) hweak (hQball j)
  have hQconv : ∀ j, Convex ℝ (Q j) := fun j => convex_Icc _ _
  -- The mollifications converge almost everywhere, hence on a dense subset `D` of the cube.
  have hae := ContDiffBump.ae_convolution_tendsto_right_of_locallyIntegrable (φ := φ) (K := 2)
    (l := Filter.atTop) (μ := volume) (g := indicator (openCube d) (G []))
    (by simpa using hη.div_const 2)
    (Filter.Eventually.of_forall fun j => by change η j / 2 ≤ 2 * (η j / 4); linarith)
    (hG [] (Nat.zero_le _)).1.integrable.locallyIntegrable
  let D : Set (Fin d → ℝ) := openCube d ∩
    {x | Filter.Tendsto (fun j => cubeMollify (φ j) (G []) x) Filter.atTop (𝓝 (G [] x))}
  have hae' : ∀ᵐ x : Fin d → ℝ, x ∈ (openCube d : Set (Fin d → ℝ)) →
      Filter.Tendsto (fun j => cubeMollify (φ j) (G []) x) Filter.atTop (𝓝 (G [] x)) := by
    filter_upwards [hae] with x hx hxΩ
    rw [indicator_of_mem hxΩ] at hx
    exact hx.congr fun j => by rw [cubeMollify, convolution_flip]
  have hDdense : Icc 0 1 ⊆ closure D := by
    have hd := (Measure.dense_of_ae hae').open_subset_closure_inter isOpen_openCube
    have hsub : (openCube d : Set (Fin d → ℝ)) ⊆ closure D :=
      hd.trans (closure_mono fun x hx => ⟨hx.1, hx.2 hx.1⟩)
    have hcl : closure (openCube d : Set (Fin d → ℝ)) = Icc 0 1 := by
      change closure (Set.pi univ fun _ : Fin d => Ioo (0 : ℝ) 1) = _
      rw [closure_pi_set, ← Set.pi_univ_Icc]
      simp [closure_Ioo]
    rw [← hcl]
    exact closure_minimal hsub isClosed_closure
  have hDQ : ∀ x ∈ D, ∀ᶠ j in Filter.atTop, x ∈ Q j := by
    intro x hx
    have : ∀ i, ∀ᶠ j in Filter.atTop, η j ≤ x i ∧ x i ≤ 1 - η j := fun i => by
      have hxi := hx.1 i (mem_univ _)
      filter_upwards [hη.eventually_lt_const hxi.1,
        hη.eventually_lt_const (sub_pos.mpr hxi.2)] with j h1 h2
      exact ⟨h1.le, by linarith⟩
    filter_upwards [Filter.eventually_all.mpr this] with j hj
    exact ⟨fun i => (hj i).1, fun i => (hj i).2⟩
  -- The limit is Lipschitz on `D`; extend it.
  have hLip : LipschitzOnWith d (G []) D := by
    refine LipschitzOnWith.of_dist_le_mul fun x hx y hy => ?_
    rw [Real.dist_eq, dist_eq_norm]
    refine le_of_tendsto (hx.2.sub hy.2).abs ?_
    filter_upwards [hDQ x hx, hDQ y hy] with j h1 h2
    simpa using (htable j).lipschitz hn (hQconv j) h2 h1
  obtain ⟨F, hF, hFG⟩ := hLip.extend_real
  refine ⟨F, hF.continuous, ?_, ?_⟩
  · have := (ae_restrict_iff' isOpen_openCube.measurableSet).mpr hae'
    filter_upwards [hG0, this, ae_restrict_mem isOpen_openCube.measurableSet] with x h1 h2 h3
    rw [h1, hFG ⟨h3, h2⟩]
  · refine hasTaylorOrder_of_tendsto (sobolevConst_pos d n).le hF.continuous hDdense hDQ
      (f := fun j => cubeMollify (φ j) (G [])) (fun x hx => by rw [← hFG hx]; exact hx.2)
      (fun a ha => ?_) fun j a ha => (htable j).exists_taylor hn (hQconv j) ha
    refine ⟨fun j i => η j + (1 - 2 * η j) * a i, fun j => ⟨fun i => ?_, fun i => ?_⟩, ?_⟩
    · have h1 := ha.1 i
      have h2 := hη1 j
      simp only [Pi.zero_apply] at h1
      simp only
      nlinarith
    · have h1 := ha.2 i
      have h2 := hη1 j
      simp only [Pi.one_apply] at h1
      simp only
      nlinarith
    · refine tendsto_pi_nhds.mpr fun i => ?_
      have := hη.add ((tendsto_const_nhds (x := (1 : ℝ)).sub (hη.const_mul 2)).mul_const (a i))
      simpa using this

/-- **Yarotsky (2017), Theorem 1.** For all `d, n ≥ 1` there is a constant `C > 0` such that for
every `ε ∈ (0, 1)` there is one ReLU architecture, of depth at most `C (log (1 / ε) + 1)` and with
at most `C ε ^ (-d / n) (log (1 / ε) + 1)` weights and hidden units, that expresses every function
in the unit ball of `W^{n,∞}([0, 1]ᵈ)` with error `ε`: only the weights `c` of the output unit
depend on the function. The error is in the norm of `L^∞`, and at every point of the cube if `f`
is continuous there. -/
theorem yarotsky_sobolevBall_approx (d n : ℕ) (hd : 1 ≤ d) (hn : 1 ≤ n) :
    ∃ C : ℝ, 0 < C ∧ ∀ ε : ℝ, 0 < ε → ε < 1 →
      ∃ (m : ℕ) (hidden : Layer d m), hidden.IsReLU ∧
        (hidden.depth : ℝ) ≤ C * (Real.log (1 / ε) + 1) ∧
        (hidden.numNeurons : ℝ) ≤ C * ε ^ (-(d : ℝ) / (n : ℝ)) * (Real.log (1 / ε) + 1) ∧
        ((hidden.numParams + (m + 1) : ℕ) : ℝ) ≤
          C * ε ^ (-(d : ℝ) / (n : ℝ)) * (Real.log (1 / ε) + 1) ∧
        ∀ f ∈ sobolevBall n d, ∃ c : Fin m → ℝ,
          (∀ᵐ x ∂volume.restrict (openCube d),
            |f x - (hidden ⨟ Layer.linear fun _ : Fin 1 => c).eval x 0| ≤ ε) ∧
          (ContinuousOn f (Icc 0 1) → ∀ x ∈ Icc (0 : Fin d → ℝ) 1,
            |f x - (hidden ⨟ Layer.linear fun _ : Fin 1 => c).eval x 0| ≤ ε) := by
  obtain ⟨C, hC, h⟩ := yarotsky_sobolev_approx d n hd hn _ (sobolevConst_pos d n)
  refine ⟨C, hC, fun ε hε hε1 => ?_⟩
  obtain ⟨m, hidden, hrelu, hdepth, hneurons, hweights, happ⟩ := h ε hε hε1.le
  refine ⟨m, hidden, hrelu, hdepth, hneurons, hweights, fun f hf => ?_⟩
  obtain ⟨F, hFc, hfF, hF⟩ := sobolevBall_hasTaylorOrder hn hf
  obtain ⟨c, hc⟩ := happ F hF
  have hsub : (openCube d : Set (Fin d → ℝ)) ⊆ Icc 0 1 := fun x hx =>
    ⟨fun i => (hx i (mem_univ _)).1.le, fun i => (hx i (mem_univ _)).2.le⟩
  refine ⟨c, ?_, fun hfc x hx => ?_⟩
  · filter_upwards [hfF, ae_restrict_mem isOpen_openCube.measurableSet] with x h1 h2
    rw [h1]
    exact hc x fun i => ⟨(hsub h2).1 i, (hsub h2).2 i⟩
  · have hopen : EqOn f F (openCube d) :=
      Measure.eqOn_open_of_ae_eq hfF isOpen_openCube (hfc.mono hsub) hFc.continuousOn
    have hcl : Icc 0 1 ⊆ closure (openCube d : Set (Fin d → ℝ)) := by
      change _ ⊆ closure (Set.pi univ fun _ : Fin d => Ioo (0 : ℝ) 1)
      rw [closure_pi_set, ← Set.pi_univ_Icc]
      simp [closure_Ioo]
    rw [hopen.of_subset_closure hfc hFc.continuousOn hsub hcl hx]
    exact hc x fun i => ⟨hx.1 i, hx.2 i⟩

end FNN
end RigorousNN
