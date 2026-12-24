/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import RigorousNN.FNN.DeepProduct

/-!
# Yarotsky (2017) Theorem 1: Deep ReLU Approximation of Smooth Multivariate Functions

This file formalizes Yarotsky's deep ReLU approximation theorem for multivariate smooth
functions on `[0, 1]^d` with `O(ε^{-d/s} log(1/ε))` neurons and `O(log(1/ε))` depth,
natively over `RigorousNN.NN.Layer`:

1. **Multi-input multiplication** (`productNet_numNeurons`, `signedProductNet`,
   `multiProdNet`): extending Yarotsky's binary product network `productNet` on `[0, 1]^2`
   to `[-B, B]^2` and recursively to `r`-fold products on `[-1, 1]^r` with depth at most
   `r (k + 1)`, at most `9 r (k + 1)` hidden neurons, and error at most `2 r · 4^{-k}`.
2. **Multivariate partition of unity** (`hat1D`, `hat1D_partition_of_unity`, `partUnity`,
   `hatLayer`): continuous piecewise-linear hat functions forming a partition of unity on
   `[0, 1]^d` with grid spacing `1 / N`, each coordinate realized in depth `1` with `3 d`
   ReLU neurons.
3. **Local Taylor class and term assembly** (`multiIndices`, `monomial`, `HasTaylorOrder`,
   `hasTaylorOrder_one_of_lipschitz`, `hasTaylorOrder_two_of_c1_lip_oneDim`,
   `stackLayers`, `termNet`): functions admitting uniform degree-`< s` local Taylor approximations with
   remainder `M ‖x - a‖^s`, and ReLU realization of each localized monomial term.
4. **Yarotsky (2017) Theorem 1** (`yarotsky_sobolev_approx_explicit`,
   `yarotsky_sobolev_approx`): for each `ε ∈ (0, 1]` one ReLU architecture of depth
   `O(log(1 / ε) + 1)` with `O(ε^{-d/s} (log(1 / ε) + 1))` hidden neurons and weights
   approximates every function in `HasTaylorOrder d s M` uniformly on `[0, 1]^d` within `ε`; only
   its output weights depend on the function. `RigorousNN.FNN.SobolevTaylor` places the unit ball
   of `W^{s,∞}([0, 1]^d)` in such a class.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

/-! ## 1. Signed and multi-input product networks -/

section MultiProduct

/-- Projection onto the first `r` coordinates of `ℝ^{r+1}`. -/
noncomputable def projInit (r : ℕ) : Layer (r + 1) r :=
  .dense (fun i j => if j = i.castSucc then 1 else 0) 0

/-- Projection onto the last coordinate of `ℝ^{r+1}`. -/
noncomputable def projLast (r : ℕ) : Layer (r + 1) 1 :=
  .dense (fun _ j => if j = Fin.last r then 1 else 0) 0

lemma projInit_eval (r : ℕ) (x : Fin (r + 1) → ℝ) (i : Fin r) :
    (projInit r).eval x i = x i.castSucc := by
  simp [projInit]

lemma projLast_eval (r : ℕ) (x : Fin (r + 1) → ℝ) :
    (projLast r).eval x 0 = x (Fin.last r) := by
  simp [projLast]

/-- Recursive `r`-input product network built from `signedProductNet k 2`, approximating
`∏ i : Fin r, x i` on `[-1, 1]^r`. -/
noncomputable def multiProdNet : (r : ℕ) → ℕ → Layer r 1
  | 0, _ => Layer.dense (fun _ i => Fin.elim0 i) (fun _ => 1)
  | 1, _ => Layer.identity
  | r + 2, k =>
      Layer.concat (projInit (r + 1) ⨟ multiProdNet (r + 1) k) (projLast (r + 1)) ⨟
        signedProductNet k 2

/-- `multiProdNet r k` is a ReLU architecture. -/
theorem multiProdNet_isReLU (r k : ℕ) : (multiProdNet r k).IsReLU := by
  induction r with
  | zero => exact trivial
  | succ n ih =>
    cases n with
    | zero => exact trivial
    | succ m =>
      exact ⟨⟨⟨trivial, ih⟩, trivial⟩, signedProductNet_isReLU k 2⟩

private lemma prod_le_one_of_mem_unit {ι : Type*} (s : Finset ι) (f : ι → ℝ)
    (h0 : ∀ i ∈ s, 0 ≤ f i) (h1 : ∀ i ∈ s, f i ≤ 1) : ∏ i ∈ s, f i ≤ 1 := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    rw [Finset.prod_insert ha]
    have ha0 := h0 a (Finset.mem_insert_self a s)
    have ha1 := h1 a (Finset.mem_insert_self a s)
    have hs0 : 0 ≤ ∏ i ∈ s, f i :=
      Finset.prod_nonneg fun i hi => h0 i (Finset.mem_insert_of_mem hi)
    have hs1 : ∏ i ∈ s, f i ≤ 1 := ih (fun i hi => h0 i (Finset.mem_insert_of_mem hi))
      (fun i hi => h1 i (Finset.mem_insert_of_mem hi))
    nlinarith

/-- `multiProdNet r k` has nonlinear depth at most `r * (k + 1)`. -/
theorem multiProdNet_depth (r k : ℕ) : (multiProdNet r k).depth ≤ r * (k + 1) := by
  induction r with
  | zero => simp [multiProdNet, Layer.depth]
  | succ n ih =>
    cases n with
    | zero => simp [multiProdNet, Layer.depth]
    | succ m =>
      change max (0 + (multiProdNet (m + 1) k).depth) 0 + (signedProductNet k 2).depth ≤
        (m + 2) * (k + 1)
      have hmax : max (0 + (multiProdNet (m + 1) k).depth) 0 = (multiProdNet (m + 1) k).depth := by
        omega
      rw [hmax, signedProductNet_depth]
      nlinarith

/-- `multiProdNet r k` has at most `9 * r * (k + 1)` hidden neurons. -/
theorem multiProdNet_numNeurons (r k : ℕ) : (multiProdNet r k).numNeurons ≤ 9 * r * (k + 1) := by
  induction r with
  | zero => simp [multiProdNet, Layer.numNeurons]
  | succ n ih =>
    cases n with
    | zero => simp [multiProdNet, Layer.numNeurons]
    | succ m =>
      change ((0 + (multiProdNet (m + 1) k).numNeurons) + 0) + (signedProductNet k 2).numNeurons ≤
        9 * (m + 2) * (k + 1)
      rw [signedProductNet_numNeurons]
      nlinarith

private lemma squareNet_numParams (k : ℕ) : (squareNet k).numParams = 12 * k + 10 := by
  have htail : ∀ k s : ℕ, (sqTail s k).numParams = 12 * k + 4 := by
    intro k
    induction k with
    | zero => exact fun _ => rfl
    | succ k ih =>
      intro s
      change (3 * 3 + 3 + 0) + (sqTail (s + 1) k).numParams = 12 * (k + 1) + 4
      rw [ih (s + 1)]
      ring
  change (3 * 1 + 3 + 0) + (sqTail 0 k).numParams = 12 * k + 10
  rw [htail]
  ring

private lemma signedProductNet_numParams (k : ℕ) (B : ℝ) :
    (signedProductNet k B).numParams = 36 * k + 55 := by
  change ((2 * 2 + 2) + (((3 * 2 + 3) + ((squareNet k).numParams +
    ((squareNet k).numParams + (squareNet k).numParams))) + (1 * 3 + 1)) + (1 * 2 + 1)) +
      (1 * 2 + 1) = 36 * k + 55
  rw [squareNet_numParams]
  ring

/-- The number of weights of `multiProdNet r k` is linear in `k + 1`. -/
theorem multiProdNet_numParams (r k : ℕ) :
    (multiProdNet r k).numParams ≤ (r + 1) * ((r + 1) ^ 2 + 55) * (k + 1) := by
  induction r with
  | zero =>
    change 1 * 0 + 1 ≤ _
    nlinarith
  | succ n ih =>
    cases n with
    | zero => exact Nat.zero_le _
    | succ m =>
      change (((m + 1) * (m + 2) + (m + 1) + (multiProdNet (m + 1) k).numParams) +
        (1 * (m + 2) + 1)) + (signedProductNet k 2).numParams ≤ _
      rw [signedProductNet_numParams]
      have h : (m + 2) * (m + 3) ≤ (m + 2) * (m + 3) * (k + 1) := Nat.le_mul_of_pos_right _ k.succ_pos
      nlinarith [Nat.zero_le (m * k), Nat.zero_le (m ^ 2 * k)]

/-- Uniform error bound for `multiProdNet r k` on `[-1, 1]^r`. -/
theorem multiProdNet_error (r k : ℕ)
    (hk : 2 * (r : ℝ) * (1 / 4 : ℝ) ^ k ≤ 1)
    {x : Fin r → ℝ} (hx : ∀ i : Fin r, |x i| ≤ 1) :
    |(multiProdNet r k).eval x 0 - ∏ i : Fin r, x i| ≤ 2 * (r : ℝ) * (1 / 4 : ℝ) ^ k := by
  induction r with
  | zero =>
    simp [multiProdNet]
  | succ n ih =>
    cases n with
    | zero =>
      change |x 0 - ∏ i : Fin 1, x i| ≤ 2 * ((1 : ℕ) : ℝ) * (1 / 4 : ℝ) ^ k
      rw [Fin.prod_univ_one, sub_self, abs_zero]
      positivity
    | succ m =>
      let xInit : Fin (m + 1) → ℝ := fun i => x i.castSucc
      have hxInit : ∀ i : Fin (m + 1), |xInit i| ≤ 1 := fun i => hx i.castSucc
      have hk' : 2 * ((m + 1 : ℕ) : ℝ) * (1 / 4 : ℝ) ^ k ≤ 1 := by
        have hle : ((m + 1 : ℕ) : ℝ) ≤ ((m + 2 : ℕ) : ℝ) := by exact_mod_cast Nat.le_succ (m + 1)
        have hq : (0 : ℝ) ≤ (1 / 4 : ℝ) ^ k := by positivity
        nlinarith
      have hih := ih hk' hxInit
      set p : ℝ := (multiProdNet (m + 1) k).eval xInit 0
      set P : ℝ := ∏ i : Fin (m + 1), xInit i
      set z : ℝ := x (Fin.last (m + 1))
      have hP : |P| ≤ 1 := by
        change |∏ i : Fin (m + 1), xInit i| ≤ 1
        rw [Finset.abs_prod]
        exact prod_le_one_of_mem_unit _ _ (fun i _ => abs_nonneg _) (fun i _ => hxInit i)
      have hp : |p| ≤ 2 := by
        have htri : |p| ≤ |p - P| + |P| := by
          have := abs_add_le (p - P) P
          simpa using this
        linarith
      have hz : |z| ≤ 1 := hx (Fin.last (m + 1))
      have hconcat : (Layer.concat (projInit (m + 1) ⨟ multiProdNet (m + 1) k)
          (projLast (m + 1))).eval x = Fin.append (fun _ : Fin 1 => p) (fun _ : Fin 1 => z) := by
        funext j
        induction j using Fin.addCases with
        | left i =>
          fin_cases i
          simp only [Layer.eval_concat, Fin.append_left, Layer.eval_seq]
          have hinit : (projInit (m + 1)).eval x = xInit := funext (projInit_eval (m + 1) x)
          rw [hinit]
          rfl
        | right i =>
          fin_cases i
          simp only [Layer.eval_concat, Fin.append_right]
          exact projLast_eval (m + 1) x
      have h0 : (Fin.append (fun _ : Fin 1 => p) (fun _ : Fin 1 => z)) (0 : Fin 2) = p :=
        Fin.append_left (fun _ : Fin 1 => p) (fun _ : Fin 1 => z) (0 : Fin 1)
      have h1 : (Fin.append (fun _ : Fin 1 => p) (fun _ : Fin 1 => z)) (1 : Fin 2) = z :=
        Fin.append_right (fun _ : Fin 1 => p) (fun _ : Fin 1 => z) (0 : Fin 1)
      have hstep := signedProductNet_error k (B := 2) (by norm_num)
        (x := Fin.append (fun _ : Fin 1 => p) (fun _ : Fin 1 => z))
        (by rw [h0]; exact hp) (by rw [h1]; linarith)
      rw [h0, h1] at hstep
      have hprod : ∏ i : Fin (m + 2), x i = P * z := Fin.prod_univ_castSucc x
      have heval : (multiProdNet (m + 2) k).eval x 0 =
          (signedProductNet k 2).eval (Fin.append (fun _ : Fin 1 => p) (fun _ : Fin 1 => z)) 0 := by
        change (signedProductNet k 2).eval
          ((Layer.concat (projInit (m + 1) ⨟ multiProdNet (m + 1) k) (projLast (m + 1))).eval x)
          0 = _
        rw [hconcat]
      rw [heval, hprod]
      have htri : |(signedProductNet k 2).eval
            (Fin.append (fun _ : Fin 1 => p) (fun _ : Fin 1 => z)) 0 - P * z| ≤
          |(signedProductNet k 2).eval
            (Fin.append (fun _ : Fin 1 => p) (fun _ : Fin 1 => z)) 0 - p * z| +
          |p * z - P * z| := by
        have := abs_add_le
          ((signedProductNet k 2).eval
            (Fin.append (fun _ : Fin 1 => p) (fun _ : Fin 1 => z)) 0 - p * z)
          (p * z - P * z)
        simpa [sub_add_sub_cancel] using this
      have hmul : |p * z - P * z| ≤ 2 * ((m + 1 : ℕ) : ℝ) * (1 / 4 : ℝ) ^ k := by
        rw [← sub_mul, abs_mul]
        calc |p - P| * |z|
            ≤ (2 * ((m + 1 : ℕ) : ℝ) * (1 / 4 : ℝ) ^ k) * 1 :=
              mul_le_mul hih hz (abs_nonneg _) (by positivity)
          _ = 2 * ((m + 1 : ℕ) : ℝ) * (1 / 4 : ℝ) ^ k := mul_one _
      have hcast : ((m + 2 : ℕ) : ℝ) = ((m + 1 : ℕ) : ℝ) + 1 := by push_cast; ring
      rw [hcast]
      linarith

end MultiProduct

/-! ## 2. 1D hat functions and multivariate partition of unity -/

section PartitionOfUnity

/-- Standard 1D piecewise-linear hat function supported on `[-1, 1]`, realized as a linear
combination of three ReLUs. -/
def hat1D (t : ℝ) : ℝ := relu (t + 1) - 2 * relu t + relu (t - 1)

private lemma hat1D_eq_max (t : ℝ) : hat1D t = max (1 - |t|) 0 := by
  unfold hat1D relu
  rcases le_total t (-1) with h1 | h1
  · have h2 : t ≤ 0 := by linarith
    have h3 : t - 1 ≤ 0 := by linarith
    have h4 : t + 1 ≤ 0 := by linarith
    rw [max_eq_right h4, max_eq_right h2, max_eq_right h3, abs_of_nonpos h2,
      max_eq_right (by linarith)]
    ring
  · rcases le_total t 0 with h2 | h2
    · have h3 : t - 1 ≤ 0 := by linarith
      have h4 : 0 ≤ t + 1 := by linarith
      rw [max_eq_left h4, max_eq_right h2, max_eq_right h3, abs_of_nonpos h2,
        max_eq_left (by linarith)]
      ring
    · rcases le_total t 1 with h3 | h3
      · have h4 : 0 ≤ t + 1 := by linarith
        have h5 : t - 1 ≤ 0 := by linarith
        rw [max_eq_left h4, max_eq_left h2, max_eq_right h5, abs_of_nonneg h2,
          max_eq_left (by linarith)]
        ring
      · have h4 : 0 ≤ t + 1 := by linarith
        have h5 : 0 ≤ t - 1 := by linarith
        rw [max_eq_left h4, max_eq_left h2, max_eq_left h5, abs_of_nonneg h2,
          max_eq_right (by linarith)]
        ring

/-- `hat1D` is everywhere nonnegative. -/
lemma hat1D_nonneg (t : ℝ) : 0 ≤ hat1D t := by
  rw [hat1D_eq_max]
  exact le_max_right _ _

/-- `hat1D` is everywhere bounded above by `1`. -/
lemma hat1D_le_one (t : ℝ) : hat1D t ≤ 1 := by
  rw [hat1D_eq_max]
  exact max_le (by linarith [abs_nonneg t]) zero_le_one

/-- `hat1D` vanishes outside `(-1, 1)`. -/
lemma hat1D_eq_zero_of_abs_ge_one {t : ℝ} (ht : 1 ≤ |t|) : hat1D t = 0 := by
  rw [hat1D_eq_max]
  exact max_eq_right (by linarith)

/-- On `[-1, 1]`, `hat1D t = 1 - |t|`. -/
lemma hat1D_eq_one_sub_abs {t : ℝ} (ht : |t| ≤ 1) : hat1D t = 1 - |t| := by
  rw [hat1D_eq_max]
  exact max_eq_left (by linarith)

/-- The shifted hat functions `t ↦ hat1D (N t - m)` for `m = 0, …, N` form a partition of
unity on `[0, 1]`. -/
theorem hat1D_partition_of_unity (N : ℕ) (hN : 1 ≤ N) {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) :
    ∑ m : Fin (N + 1), hat1D ((N : ℝ) * t - (m : ℝ)) = 1 := by
  rcases eq_or_lt_of_le h1 with rfl | ht_lt
  · rw [Finset.sum_eq_single (Fin.last N)]
    · simp only [mul_one, Fin.val_last, sub_self]
      rw [hat1D_eq_one_sub_abs (by simp)]
      simp
    · intro m _ hm
      have hmlt : (m : ℕ) < N := by
        have hlt := m.isLt
        have hne : (m : ℕ) ≠ N := fun h => hm (Fin.ext h)
        omega
      have hge : 1 ≤ (N : ℝ) * 1 - (m : ℝ) := by
        have : ((m : ℕ) : ℝ) + 1 ≤ (N : ℝ) := by exact_mod_cast hmlt
        linarith
      exact hat1D_eq_zero_of_abs_ge_one (hge.trans (le_abs_self _))
    · intro h
      exact absurd (Finset.mem_univ _) h
  · have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
    let j : ℕ := Nat.floor ((N : ℝ) * t)
    have hNt_nn : 0 ≤ (N : ℝ) * t := mul_nonneg hNpos.le h0
    have hNt_lt : (N : ℝ) * t < (N : ℝ) := by nlinarith
    have hj_le : (j : ℝ) ≤ (N : ℝ) * t := Nat.floor_le hNt_nn
    have hj_lt_real : (j : ℝ) < (N : ℝ) := lt_of_le_of_lt hj_le hNt_lt
    have hj_lt : j < N := Nat.cast_lt.mp hj_lt_real
    have hlt_succ : (N : ℝ) * t < (j : ℝ) + 1 := Nat.lt_floor_add_one _
    let m₀ : Fin (N + 1) := ⟨j, by omega⟩
    let m₁ : Fin (N + 1) := ⟨j + 1, by omega⟩
    have hm_ne : m₀ ≠ m₁ := by
      intro h
      have := congrArg Fin.val h
      simp [m₀, m₁] at this
    have hzero : ∀ m : Fin (N + 1), m ∉ ({m₀, m₁} : Finset (Fin (N + 1))) →
        hat1D ((N : ℝ) * t - (m : ℝ)) = 0 := by
      intro m hm
      simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hm
      have hne0 : (m : ℕ) ≠ j := fun h => hm.1 (Fin.ext h)
      have hne1 : (m : ℕ) ≠ j + 1 := fun h => hm.2 (Fin.ext h)
      rcases lt_or_gt_of_ne hne0 with hlt | hgt
      · have hle : ((m : ℕ) : ℝ) + 1 ≤ (j : ℝ) := by exact_mod_cast hlt
        have hge : 1 ≤ (N : ℝ) * t - (m : ℝ) := by linarith
        exact hat1D_eq_zero_of_abs_ge_one (hge.trans (le_abs_self _))
      · have hge2 : j + 2 ≤ (m : ℕ) := by omega
        have hge2' : (j : ℝ) + 2 ≤ (m : ℝ) := by exact_mod_cast hge2
        have hneg : (N : ℝ) * t - (m : ℝ) ≤ -1 := by linarith
        have habs : 1 ≤ |(N : ℝ) * t - (m : ℝ)| := by
          rw [abs_of_nonpos (by linarith)]
          linarith
        exact hat1D_eq_zero_of_abs_ge_one habs
    rw [← Finset.sum_subset (Finset.subset_univ {m₀, m₁}) (fun m _ hm => hzero m hm),
      Finset.sum_pair hm_ne]
    set u : ℝ := (N : ℝ) * t - (j : ℝ)
    have hu0 : 0 ≤ u := by simp only [u]; linarith
    have hu1 : u < 1 := by simp only [u]; linarith
    have hm1_val : (N : ℝ) * t - (m₁ : ℝ) = u - 1 := by
      simp only [m₁, u]
      push_cast
      ring
    rw [hm1_val, hat1D_eq_one_sub_abs (by rw [abs_of_nonneg hu0]; linarith),
      hat1D_eq_one_sub_abs (by rw [abs_of_nonpos (by linarith)]; linarith),
      abs_of_nonneg hu0, abs_of_nonpos (by linarith)]
    ring

/-- Tensor-product hat partition of unity on `[0, 1]^d` centered at grid node `m / N`. -/
def partUnity (d N : ℕ) (m : Fin d → Fin (N + 1)) (x : Fin d → ℝ) : ℝ :=
  ∏ i : Fin d, hat1D ((N : ℝ) * x i - (m i : ℝ))

/-- Every partition-of-unity function is nonnegative. -/
lemma partUnity_nonneg (d N : ℕ) (m : Fin d → Fin (N + 1)) (x : Fin d → ℝ) :
    0 ≤ partUnity d N m x :=
  Finset.prod_nonneg fun _ _ => hat1D_nonneg _

/-- Every partition-of-unity function is at most `1`. -/
lemma partUnity_le_one (d N : ℕ) (m : Fin d → Fin (N + 1)) (x : Fin d → ℝ) :
    partUnity d N m x ≤ 1 :=
  prod_le_one_of_mem_unit _ _ (fun _ _ => hat1D_nonneg _) (fun _ _ => hat1D_le_one _)

/-- The tensor-product hat functions sum identically to `1` on `[0, 1]^d`. -/
theorem partUnity_sum_eq_one (d N : ℕ) (hN : 1 ≤ N) {x : Fin d → ℝ}
    (hx : ∀ i, 0 ≤ x i ∧ x i ≤ 1) :
    ∑ m : Fin d → Fin (N + 1), partUnity d N m x = 1 := by
  unfold partUnity
  rw [(Fintype.prod_sum fun (i : Fin d) (j : Fin (N + 1)) =>
    hat1D ((N : ℝ) * x i - (j : ℝ))).symm]
  exact Finset.prod_eq_one fun i _ => hat1D_partition_of_unity N hN (hx i).1 (hx i).2

/-- `partUnity d N m x` vanishes whenever `x` is at distance at least `1 / N` from `m / N`
in some coordinate. -/
lemma partUnity_eq_zero_of_dist_ge (d N : ℕ) (hN : 1 ≤ N) (m : Fin d → Fin (N + 1))
    {x : Fin d → ℝ} (hfar : ∃ i, 1 / (N : ℝ) ≤ |x i - (m i : ℝ) / (N : ℝ)|) :
    partUnity d N m x = 0 := by
  obtain ⟨i, hi⟩ := hfar
  have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  have habs : 1 ≤ |(N : ℝ) * x i - (m i : ℝ)| := by
    have heq : (N : ℝ) * x i - (m i : ℝ) = (N : ℝ) * (x i - (m i : ℝ) / (N : ℝ)) := by
      field_simp [hNpos.ne']
    rw [heq, abs_mul, abs_of_pos hNpos]
    calc (1 : ℝ) = (N : ℝ) * (1 / (N : ℝ)) := by field_simp [hNpos.ne']
      _ ≤ (N : ℝ) * |x i - (m i : ℝ) / (N : ℝ)| := mul_le_mul_of_nonneg_left hi hNpos.le
  exact Finset.prod_eq_zero (Finset.mem_univ i) (hat1D_eq_zero_of_abs_ge_one habs)

/-- First dense layer of `hatLayer`: maps `x` to the `3 d` shifted arguments
`N x_i - m_i + {1, 0, -1}`. -/
noncomputable def hatInLayer (d N : ℕ) (m : Fin d → Fin (N + 1)) : Layer d (3 * d) :=
  .dense
    (fun r j => if (finProdFinEquiv.symm r).2 = j then (N : ℝ) else 0)
    (fun r =>
      -(m (finProdFinEquiv.symm r).2 : ℝ) +
        if (finProdFinEquiv.symm r).1 = 0 then 1
        else if (finProdFinEquiv.symm r).1 = 1 then 0 else -1)

/-- Second dense layer of `hatLayer`: combines the three ReLUs per coordinate with weights
`(1, -2, 1)`. -/
noncomputable def hatOutLayer (d : ℕ) : Layer (3 * d) d :=
  .dense
    (fun i r =>
      if (finProdFinEquiv.symm r).2 = i then
        (if (finProdFinEquiv.symm r).1 = 0 then 1
         else if (finProdFinEquiv.symm r).1 = 1 then -2 else 1)
      else 0)
    0

/-- Native depth-`1`, `3 d`-neuron ReLU layer computing `x ↦ (hat1D (N x_i - m_i))_{i=1}^d`. -/
noncomputable def hatLayer (d N : ℕ) (m : Fin d → Fin (N + 1)) : Layer d d :=
  hatInLayer d N m ⨟ Layer.relu ⨟ hatOutLayer d

/-- `hatLayer` computes the vector of 1D hat functions. -/
theorem hatLayer_eval (d N : ℕ) (m : Fin d → Fin (N + 1)) (x : Fin d → ℝ) (i : Fin d) :
    (hatLayer d N m).eval x i = hat1D ((N : ℝ) * x i - (m i : ℝ)) := by
  simp only [hatLayer, Layer.eval_seq, hatOutLayer, Layer.eval_dense, Pi.zero_apply, add_zero,
    Layer.relu, Layer.eval_act]
  rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
  simp only [Equiv.symm_apply_apply]
  have hinner : ∀ k : Fin 3,
      ∑ j : Fin d, (if j = i then
        (if k = 0 then (1 : ℝ) else if k = 1 then -2 else 1) else 0) *
        relu ((hatInLayer d N m).eval x (finProdFinEquiv (k, j))) =
      (if k = 0 then (1 : ℝ) else if k = 1 then -2 else 1) *
        relu ((hatInLayer d N m).eval x (finProdFinEquiv (k, i))) := by
    intro k
    rw [Finset.sum_eq_single i]
    · simp
    · intro j _ hji
      simp [hji]
    · intro h
      exact absurd (Finset.mem_univ i) h
  simp_rw [hinner]
  rw [Fin.sum_univ_three]
  have harg : ∀ k : Fin 3,
      (hatInLayer d N m).eval x (finProdFinEquiv (k, i)) =
        (N : ℝ) * x i - (m i : ℝ) +
          (if k = 0 then 1 else if k = 1 then 0 else -1) := by
    intro k
    simp only [hatInLayer, Layer.eval_dense, Equiv.symm_apply_apply, ite_mul, zero_mul,
      Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
    ring
  rw [harg 0, harg 1, harg 2]
  simp only [↓reduceIte, show (1 : Fin 3) ≠ 0 by decide,
    show (2 : Fin 3) ≠ 0 by decide, show (2 : Fin 3) ≠ 1 by decide]
  unfold hat1D
  have hsub : (N : ℝ) * x i - (m i : ℝ) + -1 = (N : ℝ) * x i - (m i : ℝ) - 1 := by ring
  rw [add_zero, hsub]
  ring

/-- `hatLayer` is a ReLU architecture. -/
theorem hatLayer_isReLU (d N : ℕ) (m : Fin d → Fin (N + 1)) : (hatLayer d N m).IsReLU :=
  ⟨⟨trivial, rfl⟩, trivial⟩

/-- `hatLayer` has nonlinear depth `1`. -/
theorem hatLayer_depth (d N : ℕ) (m : Fin d → Fin (N + 1)) : (hatLayer d N m).depth = 1 := rfl

/-- `hatLayer` has `3 d` hidden ReLU neurons. -/
theorem hatLayer_numNeurons (d N : ℕ) (m : Fin d → Fin (N + 1)) :
    (hatLayer d N m).numNeurons = 3 * d := by
  simp [hatLayer, Layer.numNeurons, Layer.relu, hatInLayer, hatOutLayer]

end PartitionOfUnity

/-! ## 3. Multi-indices, local Taylor class, and term/sum assembly -/

section TaylorAssembly

/-- Multi-indices `α : Fin d → Fin s` of total degree `< s`. -/
def multiIndices (d s : ℕ) : Finset (Fin d → Fin s) :=
  Finset.univ.filter (fun α => (∑ i : Fin d, (α i : ℕ)) < s)

/-- The number of multi-indices of total degree `< s` in `d` variables is at most `s ^ d`. -/
lemma multiIndices_card_le (d s : ℕ) : (multiIndices d s).card ≤ s ^ d := by
  calc (multiIndices d s).card
      ≤ (Finset.univ : Finset (Fin d → Fin s)).card := Finset.card_filter_le _ _
    _ = s ^ d := by simp

/-- Centered multivariate monomial `∏ i, (x i - a i) ^ (α i)`. -/
def monomial {d s : ℕ} (α : Fin d → Fin s) (a x : Fin d → ℝ) : ℝ :=
  ∏ i : Fin d, (x i - a i) ^ (α i : ℕ)

/-- A function `f : ℝ^d → ℝ` has local Taylor approximations of order `s` and constant `M` on
`[0, 1]^d` if at every `a ∈ [0, 1]^d` there exist coefficients `|c α| ≤ M` whose degree-`< s`
Taylor polynomial matches `f x` within `M ‖x - a‖ ^ s` (in sup norm). -/
def HasTaylorOrder (d s : ℕ) (M : ℝ) (f : (Fin d → ℝ) → ℝ) : Prop :=
  0 ≤ M ∧
  ∀ a : Fin d → ℝ, (∀ i, 0 ≤ a i ∧ a i ≤ 1) →
    ∃ c : (Fin d → Fin s) → ℝ,
      (∀ α ∈ multiIndices d s, |c α| ≤ M) ∧
      ∀ x : Fin d → ℝ, (∀ i, 0 ≤ x i ∧ x i ≤ 1) →
        |f x - ∑ α ∈ multiIndices d s, c α * monomial α a x| ≤ M * ‖x - a‖ ^ s

/-- Any `L`-Lipschitz (in sup norm) and `B`-bounded function on `[0, 1]^d` belongs to
`HasTaylorOrder d 1 (max L B)`. -/
theorem hasTaylorOrder_one_of_lipschitz {d : ℕ} {L B : ℝ} {f : (Fin d → ℝ) → ℝ}
    (hbound : ∀ x : Fin d → ℝ, (∀ i, 0 ≤ x i ∧ x i ≤ 1) → |f x| ≤ B)
    (hlip : ∀ x y : Fin d → ℝ, (∀ i, 0 ≤ x i ∧ x i ≤ 1) → (∀ i, 0 ≤ y i ∧ y i ≤ 1) →
      |f x - f y| ≤ L * ‖x - y‖) :
    HasTaylorOrder d 1 (max L B) f := by
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hbound 0 fun _ => ⟨le_rfl, zero_le_one⟩)
  refine ⟨hB0.trans (le_max_right L B), fun a ha => ⟨fun _ => f a, fun _ _ => ?_, fun x hx => ?_⟩⟩
  · exact (hbound a ha).trans (le_max_right L B)
  · have hfilt : multiIndices d 1 = {fun _ => 0} := by
      ext α
      simp only [multiIndices, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
      constructor
      · intro _
        funext i
        exact Fin.eq_zero (α i)
      · rintro rfl
        simp
    rw [hfilt, Finset.sum_singleton]
    have hmon : monomial (fun _ : Fin d => (0 : Fin 1)) a x = 1 := by
      simp [monomial]
    rw [hmon, mul_one, pow_one]
    exact (hlip x a hx ha).trans (mul_le_mul_of_nonneg_right (le_max_left L B) (norm_nonneg _))

/-- Any 1D function on `[0, 1]` whose values, first derivatives, and derivative Lipschitz
constant are bounded by `M` belongs to `HasTaylorOrder 1 2 M`. -/
theorem hasTaylorOrder_two_of_c1_lip_oneDim {M : ℝ} (hM : 0 ≤ M)
    {f : (Fin 1 → ℝ) → ℝ} {f' : ℝ → ℝ}
    (hderiv : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivAt (fun u => f (fun _ => u)) (f' t) t)
    (hf : ∀ t ∈ Set.Icc (0 : ℝ) 1, |f (fun _ => t)| ≤ M)
    (hf' : ∀ t ∈ Set.Icc (0 : ℝ) 1, |f' t| ≤ M)
    (hlip : ∀ t ∈ Set.Icc (0 : ℝ) 1, ∀ u ∈ Set.Icc (0 : ℝ) 1, |f' t - f' u| ≤ M * |t - u|) :
    HasTaylorOrder 1 2 M f := by
  refine ⟨hM, fun a ha => ?_⟩
  have ha0 : a 0 ∈ Set.Icc (0 : ℝ) 1 := ha 0
  have ha_eq : a = fun _ => a 0 := funext fun i => by fin_cases i; rfl
  let c : (Fin 1 → Fin 2) → ℝ := fun α => if α 0 = 0 then f a else f' (a 0)
  refine ⟨c, fun α _ => ?_, fun x hx => ?_⟩
  · dsimp only [c]
    split_ifs
    · rw [ha_eq]
      exact hf (a 0) ha0
    · exact hf' (a 0) ha0
  · have hx0 : x 0 ∈ Set.Icc (0 : ℝ) 1 := hx 0
    have hx_eq : x = fun _ => x 0 := funext fun i => by fin_cases i; rfl
    let α₀ : Fin 1 → Fin 2 := fun _ => 0
    let α₁ : Fin 1 → Fin 2 := fun _ => 1
    have hα_ne : α₀ ≠ α₁ := by
      intro h
      have := congrFun h 0
      simp [α₀, α₁] at this
    have hfilt : multiIndices 1 2 = {α₀, α₁} := by
      ext α
      simp only [multiIndices, Finset.mem_filter, Finset.mem_univ, true_and, Fin.sum_univ_one,
        Finset.mem_insert, Finset.mem_singleton]
      constructor
      · intro _
        rcases Fin.eq_zero_or_eq_succ (α 0) with h0 | ⟨j, hj⟩
        · left; funext i; rw [Fin.eq_zero i]; exact h0
        · right; funext i; rw [Fin.eq_zero i, hj, Fin.eq_zero j]; rfl
      · rintro (rfl | rfl) <;> simp [α₀, α₁]
    have hsum : ∑ α ∈ multiIndices 1 2, c α * monomial α a x =
        f a + f' (a 0) * (x 0 - a 0) := by
      rw [hfilt, Finset.sum_pair hα_ne]
      simp [c, α₀, α₁, monomial]
    have hnorm : ‖x - a‖ = |x 0 - a 0| := by
      rw [Pi.norm_def]
      simp only [Finset.univ_unique, Fin.default_eq_zero, Finset.sup_singleton, Pi.sub_apply,
        coe_nnnorm, Real.norm_eq_abs]
    rw [hsum, hnorm]
    let h : ℝ → ℝ := fun u => f (fun _ => u) - f a - f' (a 0) * (u - a 0)
    have hh_deriv : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivAt h (f' t - f' (a 0)) t := by
      intro t ht
      have h1 := (hderiv t ht).sub_const (f a)
      have h2 := ((hasDerivAt_id t).sub_const (a 0)).const_mul (f' (a 0))
      convert h1.sub h2 using 1
      · funext u
        simp only [h, Pi.sub_apply, id_eq]
      · ring
    have hh_a : h (a 0) = 0 := by
      simp only [h, ← ha_eq, sub_self, mul_zero]
    have hh_x : f x - (f a + f' (a 0) * (x 0 - a 0)) = h (x 0) := by
      simp only [h, ← hx_eq]
      ring
    rw [hh_x]
    rcases lt_trichotomy (a 0) (x 0) with hlt | heq | hgt
    · have hsub : Set.Icc (a 0) (x 0) ⊆ Set.Icc (0 : ℝ) 1 :=
        Set.Icc_subset_Icc ha0.1 hx0.2
      have hcont : ContinuousOn h (Set.Icc (a 0) (x 0)) := fun t ht =>
        (hh_deriv t (hsub ht)).continuousAt.continuousWithinAt
      obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope h (fun t => f' t - f' (a 0)) hlt hcont
        (fun t ht => hh_deriv t (hsub (Set.Ioo_subset_Icc_self ht)))
      rw [hh_a, sub_zero] at hslope
      have hval : h (x 0) = (f' ξ - f' (a 0)) * (x 0 - a 0) := by
        have hne : x 0 - a 0 ≠ 0 := sub_ne_zero.mpr hlt.ne'
        field_simp [hne] at hslope
        linarith
      have hξ_mem : ξ ∈ Set.Icc (0 : ℝ) 1 := hsub (Set.Ioo_subset_Icc_self hξ)
      rw [hval, abs_mul]
      have hξ_dist : |ξ - a 0| ≤ |x 0 - a 0| := by
        rw [abs_of_pos (sub_pos.mpr hξ.1), abs_of_pos (sub_pos.mpr hlt)]
        linarith [hξ.2]
      calc |f' ξ - f' (a 0)| * |x 0 - a 0|
          ≤ (M * |ξ - a 0|) * |x 0 - a 0| :=
            mul_le_mul_of_nonneg_right (hlip ξ hξ_mem (a 0) ha0) (abs_nonneg _)
        _ ≤ (M * |x 0 - a 0|) * |x 0 - a 0| :=
            mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hξ_dist hM) (abs_nonneg _)
        _ = M * |x 0 - a 0| ^ 2 := by ring
    · rw [← heq, hh_a, sub_self, abs_zero]
      positivity
    · have hsub : Set.Icc (x 0) (a 0) ⊆ Set.Icc (0 : ℝ) 1 :=
        Set.Icc_subset_Icc hx0.1 ha0.2
      have hcont : ContinuousOn h (Set.Icc (x 0) (a 0)) := fun t ht =>
        (hh_deriv t (hsub ht)).continuousAt.continuousWithinAt
      obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope h (fun t => f' t - f' (a 0)) hgt hcont
        (fun t ht => hh_deriv t (hsub (Set.Ioo_subset_Icc_self ht)))
      rw [hh_a, zero_sub] at hslope
      have hval : h (x 0) = -((f' ξ - f' (a 0)) * (a 0 - x 0)) := by
        have hne : a 0 - x 0 ≠ 0 := sub_ne_zero.mpr hgt.ne'
        field_simp [hne] at hslope
        linarith
      have hξ_mem : ξ ∈ Set.Icc (0 : ℝ) 1 := hsub (Set.Ioo_subset_Icc_self hξ)
      rw [hval, abs_neg, abs_mul]
      have hξ_dist : |ξ - a 0| ≤ |x 0 - a 0| := by
        rw [abs_of_neg (sub_neg.mpr hξ.2), abs_of_neg (sub_neg.mpr hgt)]
        linarith [hξ.1]
      rw [abs_sub_comm (a 0) (x 0)]
      calc |f' ξ - f' (a 0)| * |x 0 - a 0|
          ≤ (M * |ξ - a 0|) * |x 0 - a 0| :=
            mul_le_mul_of_nonneg_right (hlip ξ hξ_mem (a 0) ha0) (abs_nonneg _)
        _ ≤ (M * |x 0 - a 0|) * |x 0 - a 0| :=
            mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hξ_dist hM) (abs_nonneg _)
        _ = M * |x 0 - a 0| ^ 2 := by ring

/-- The layer `x ↦ (l₀ x, …, l_{n-1} x)` running `n` scalar layers side by side. -/
noncomputable def stackLayers {d : ℕ} : (n : ℕ) → (Fin n → Layer d 1) → Layer d n
  | 0, _ => Layer.dense 0 0
  | n + 1, l => Layer.concat (stackLayers n fun i => l i.castSucc) (l (Fin.last n))

theorem stackLayers_eval {d n : ℕ} (l : Fin n → Layer d 1) (x : Fin d → ℝ) (i : Fin n) :
    (stackLayers n l).eval x i = (l i).eval x 0 := by
  induction n with
  | zero => exact i.elim0
  | succ n ih =>
    refine Fin.lastCases ?_ (fun i => ?_) i
    · exact Fin.append_right _ ((l (Fin.last n)).eval x) (0 : Fin 1)
    · exact (Fin.append_left _ ((l (Fin.last n)).eval x) i).trans (ih _ i)

theorem stackLayers_isReLU {d n : ℕ} {l : Fin n → Layer d 1} (h : ∀ i, (l i).IsReLU) :
    (stackLayers n l).IsReLU := by
  induction n with
  | zero => exact trivial
  | succ n ih => exact ⟨ih fun i => h i.castSucc, h (Fin.last n)⟩

theorem stackLayers_depth_le {d n D : ℕ} {l : Fin n → Layer d 1} (h : ∀ i, (l i).depth ≤ D) :
    (stackLayers n l).depth ≤ D := by
  induction n with
  | zero => exact Nat.zero_le D
  | succ n ih => exact max_le (ih fun i => h i.castSucc) (h (Fin.last n))

theorem stackLayers_numNeurons {d n : ℕ} (l : Fin n → Layer d 1) :
    (stackLayers n l).numNeurons = ∑ i, (l i).numNeurons := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Fin.sum_univ_castSucc, ← ih]
    rfl

theorem stackLayers_numParams {d n : ℕ} (l : Fin n → Layer d 1) :
    (stackLayers n l).numParams = ∑ i, (l i).numParams := by
  induction n with
  | zero => simp [stackLayers, Layer.numParams]
  | succ n ih =>
    rw [Fin.sum_univ_castSucc, ← ih]
    rfl

/-- The grid node `m / N ∈ [0, 1]^d`. -/
noncomputable def gridPt {d : ℕ} (N : ℕ) (m : Fin d → Fin (N + 1)) : Fin d → ℝ :=
  fun i => (m i : ℝ) / (N : ℝ)

lemma gridPt_mem_unit {d N : ℕ} (hN : 1 ≤ N) (m : Fin d → Fin (N + 1)) (i : Fin d) :
    0 ≤ gridPt N m i ∧ gridPt N m i ≤ 1 := by
  have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  unfold gridPt
  constructor
  · positivity
  · rw [div_le_one hNpos]
    exact_mod_cast Nat.le_of_lt_succ (m i).isLt

/-- Coordinate index list repeating each `i : Fin d` exactly `α i` times. -/
def monomialCoords {d s : ℕ} (α : Fin d → Fin s) : List (Fin d) :=
  (List.finRange d).flatMap (fun i => List.replicate (α i : ℕ) i)

private lemma list_sum_map_finRange {d : ℕ} (f : Fin d → ℕ) :
    ((List.finRange d).map f).sum = ∑ i : Fin d, f i :=
  (Fin.sum_univ_def f).symm

private lemma list_prod_map_finRange {d : ℕ} (f : Fin d → ℝ) :
    ((List.finRange d).map f).prod = ∏ i : Fin d, f i :=
  (Fin.prod_univ_def f).symm

private lemma prod_fin_get {β : Type*} (L : List β) (g : β → ℝ) :
    ∏ j : Fin L.length, g (L.get j) = (L.map g).prod := by
  induction L with
  | nil => simp
  | cons a as ih =>
    change ∏ j : Fin (as.length + 1), g ((a :: as).get j) = (List.map g (a :: as)).prod
    rw [Fin.prod_univ_succ, List.map_cons, List.prod_cons]
    exact congrArg (g a * ·) ih

private lemma list_prod_flatMap {α : Type*} (L : List α) (f : α → List ℝ) :
    (L.flatMap f).prod = (L.map (fun a => (f a).prod)).prod := by
  induction L with
  | nil => simp
  | cons a as ih => simp [List.flatMap_cons, List.prod_append, ih]

/-- The length of `monomialCoords α` equals the total degree `∑ i, α i`. -/
lemma monomialCoords_length {d s : ℕ} (α : Fin d → Fin s) :
    (monomialCoords α).length = ∑ i : Fin d, (α i : ℕ) := by
  unfold monomialCoords
  rw [List.length_flatMap]
  simp only [List.length_replicate]
  exact list_sum_map_finRange (fun i => (α i : ℕ))

/-- Product over `monomialCoords α` recovers the multivariate monomial. -/
lemma prod_monomialCoords {d s : ℕ} (α : Fin d → Fin s) (g : Fin d → ℝ) :
    ∏ j : Fin (monomialCoords α).length, g ((monomialCoords α).get j) =
      ∏ i : Fin d, (g i) ^ (α i : ℕ) := by
  rw [prod_fin_get]
  unfold monomialCoords
  rw [List.map_flatMap, list_prod_flatMap]
  simp only [List.map_replicate, List.prod_replicate]
  exact list_prod_map_finRange (fun i => (g i) ^ (α i : ℕ))

/-- Linear offset layer outputting the factors `x i - m i / N` listed by `monomialCoords α`. -/
noncomputable def linearOffsetLayer {d s : ℕ} (N : ℕ) (m : Fin d → Fin (N + 1))
    (α : Fin d → Fin s) : Layer d (monomialCoords α).length :=
  .dense
    (fun j i => if i = (monomialCoords α).get j then 1 else 0)
    (fun j => -gridPt N m ((monomialCoords α).get j))

lemma linearOffsetLayer_eval {d s : ℕ} (N : ℕ) (m : Fin d → Fin (N + 1))
    (α : Fin d → Fin s) (x : Fin d → ℝ) (j : Fin (monomialCoords α).length) :
    (linearOffsetLayer N m α).eval x j =
      x ((monomialCoords α).get j) - gridPt N m ((monomialCoords α).get j) := by
  simp only [linearOffsetLayer, Layer.eval_dense, ite_mul, one_mul, zero_mul,
    Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  ring

/-- ReLU network approximating the localized monomial term
`partUnity d N m x * monomial α (gridPt N m) x`. -/
noncomputable def termNet (d s N : ℕ) (m : Fin d → Fin (N + 1))
    (α : Fin d → Fin s) (k : ℕ) : Layer d 1 :=
  Layer.concat (hatLayer d N m) (linearOffsetLayer N m α) ⨟
    multiProdNet (d + (monomialCoords α).length) k

/-- `termNet` is a ReLU architecture. -/
theorem termNet_isReLU (d s N : ℕ) (m : Fin d → Fin (N + 1))
    (α : Fin d → Fin s) (k : ℕ) : (termNet d s N m α k).IsReLU :=
  ⟨⟨hatLayer_isReLU d N m, trivial⟩, multiProdNet_isReLU _ k⟩

/-- Depth bound for `termNet` when `α ∈ multiIndices d s`. -/
theorem termNet_depth {d s N : ℕ} (m : Fin d → Fin (N + 1)) {α : Fin d → Fin s}
    (hα : α ∈ multiIndices d s) (k : ℕ) :
    (termNet d s N m α k).depth ≤ 1 + (d + s) * (k + 1) := by
  have hdeg : (monomialCoords α).length < s := by
    rw [monomialCoords_length]
    exact (Finset.mem_filter.mp hα).2
  have hmp := multiProdNet_depth (d + (monomialCoords α).length) k
  change max (hatLayer d N m).depth 0 + (multiProdNet (d + (monomialCoords α).length) k).depth ≤
    1 + (d + s) * (k + 1)
  rw [hatLayer_depth]
  have hle : d + (monomialCoords α).length ≤ d + s := by omega
  have hmul : (d + (monomialCoords α).length) * (k + 1) ≤ (d + s) * (k + 1) :=
    Nat.mul_le_mul_right (k + 1) hle
  omega

/-- Hidden neuron bound for `termNet` when `α ∈ multiIndices d s`. -/
theorem termNet_numNeurons {d s N : ℕ} (m : Fin d → Fin (N + 1)) {α : Fin d → Fin s}
    (hα : α ∈ multiIndices d s) (k : ℕ) :
    (termNet d s N m α k).numNeurons ≤ 3 * d + 9 * (d + s) * (k + 1) := by
  have hdeg : (monomialCoords α).length < s := by
    rw [monomialCoords_length]
    exact (Finset.mem_filter.mp hα).2
  have hmp := multiProdNet_numNeurons (d + (monomialCoords α).length) k
  change ((hatLayer d N m).numNeurons + 0) +
      (multiProdNet (d + (monomialCoords α).length) k).numNeurons ≤
    3 * d + 9 * (d + s) * (k + 1)
  rw [hatLayer_numNeurons]
  have hle : d + (monomialCoords α).length ≤ d + s := by omega
  have hmul : 9 * (d + (monomialCoords α).length) * (k + 1) ≤ 9 * (d + s) * (k + 1) :=
    Nat.mul_le_mul_right (k + 1) (Nat.mul_le_mul_left 9 hle)
  omega

/-- The number of weights of `termNet d s N m α k` per unit of `k + 1`. -/
def termWeights (d s : ℕ) : ℕ :=
  6 * d ^ 2 + 4 * d + s * (d + 1) + (d + s + 1) * ((d + s + 1) ^ 2 + 55)

/-- Weight bound for `termNet` when `α ∈ multiIndices d s`. -/
theorem termNet_numParams {d s N : ℕ} (m : Fin d → Fin (N + 1)) {α : Fin d → Fin s}
    (hα : α ∈ multiIndices d s) (k : ℕ) :
    (termNet d s N m α k).numParams ≤ termWeights d s * (k + 1) := by
  have hdeg : (monomialCoords α).length ≤ s := by
    rw [monomialCoords_length]
    exact (Finset.mem_filter.mp hα).2.le
  set r := (monomialCoords α).length
  change ((((3 * d) * d + 3 * d) + 0 + (d * (3 * d) + d)) + (r * d + r)) +
    (multiProdNet (d + r) k).numParams ≤ _
  have h1 : (multiProdNet (d + r) k).numParams ≤
      (d + s + 1) * ((d + s + 1) ^ 2 + 55) * (k + 1) :=
    (multiProdNet_numParams _ k).trans (by gcongr)
  have h2 : r * d + r ≤ s * (d + 1) := by nlinarith
  have h3 : 6 * d ^ 2 + 4 * d + s * (d + 1) ≤ (6 * d ^ 2 + 4 * d + s * (d + 1)) * (k + 1) :=
    Nat.le_mul_of_pos_right _ k.succ_pos
  rw [termWeights, add_mul]
  nlinarith

/-- Approximation error bound for `termNet` on `[0, 1]^d`. -/
theorem termNet_error {d s N : ℕ} (hN : 1 ≤ N) (m : Fin d → Fin (N + 1))
    {α : Fin d → Fin s} (hα : α ∈ multiIndices d s) (k : ℕ)
    (hk : 2 * ((d : ℝ) + (s : ℝ)) * (1 / 4 : ℝ) ^ k ≤ 1)
    {x : Fin d → ℝ} (hx : ∀ i, 0 ≤ x i ∧ x i ≤ 1) :
    |(termNet d s N m α k).eval x 0 - partUnity d N m x * monomial α (gridPt N m) x| ≤
      2 * ((d : ℝ) + (s : ℝ)) * (1 / 4 : ℝ) ^ k := by
  have hdeg : (monomialCoords α).length < s := by
    rw [monomialCoords_length]
    exact (Finset.mem_filter.mp hα).2
  have hle_real : ((d + (monomialCoords α).length : ℕ) : ℝ) ≤ (d : ℝ) + (s : ℝ) := by
    exact_mod_cast show d + (monomialCoords α).length ≤ d + s by omega
  have hq : (0 : ℝ) ≤ (1 / 4 : ℝ) ^ k := by positivity
  have hk' : 2 * ((d + (monomialCoords α).length : ℕ) : ℝ) * (1 / 4 : ℝ) ^ k ≤ 1 := by
    have : 2 * ((d + (monomialCoords α).length : ℕ) : ℝ) * (1 / 4 : ℝ) ^ k ≤
        2 * ((d : ℝ) + (s : ℝ)) * (1 / 4 : ℝ) ^ k := by nlinarith
    exact this.trans hk
  set v : Fin (d + (monomialCoords α).length) → ℝ :=
    (Layer.concat (hatLayer d N m) (linearOffsetLayer N m α)).eval x
  have hv_bound : ∀ r : Fin (d + (monomialCoords α).length), |v r| ≤ 1 := by
    intro r
    induction r using Fin.addCases with
    | left i =>
      simp only [v, Layer.eval_concat, Fin.append_left, hatLayer_eval]
      rw [abs_of_nonneg (hat1D_nonneg _)]
      exact hat1D_le_one _
    | right j =>
      simp only [v, Layer.eval_concat, Fin.append_right, linearOffsetLayer_eval]
      have h1 := hx ((monomialCoords α).get j)
      have h2 := gridPt_mem_unit hN m ((monomialCoords α).get j)
      rw [abs_le]
      constructor <;> linarith
  have hprod : ∏ r : Fin (d + (monomialCoords α).length), v r =
      partUnity d N m x * monomial α (gridPt N m) x := by
    rw [Fin.prod_univ_add]
    congr 1
    · unfold partUnity
      exact Finset.prod_congr rfl fun i _ => by
        simp only [v, Layer.eval_concat, Fin.append_left, hatLayer_eval]
    · simp only [v, Layer.eval_concat, Fin.append_right, linearOffsetLayer_eval]
      exact prod_monomialCoords α (fun i => x i - gridPt N m i)
  have herr := multiProdNet_error (d + (monomialCoords α).length) k hk' hv_bound
  rw [hprod] at herr
  have hstep : 2 * ((d + (monomialCoords α).length : ℕ) : ℝ) * (1 / 4 : ℝ) ^ k ≤
      2 * ((d : ℝ) + (s : ℝ)) * (1 / 4 : ℝ) ^ k := by nlinarith
  exact herr.trans hstep

end TaylorAssembly

/-! ## 4. Yarotsky (2017) Theorem 1 -/

section YarotskyTheorem

/-- **Explicit Yarotsky approximation bound.** Given grid resolution `N ≥ 1` and product
precision `k` with `2 (d + s) · 4^{-k} ≤ 1`, one ReLU layer `hidden`, followed by linear output
units, serves all functions in `HasTaylorOrder d s M`: only the output weights `c` depend on `f`.
The network has depth `≤ 1 + (d + s) (k + 1)`, at most
`(N + 1)^d s^d (3 d + 9 (d + s) (k + 1))` hidden neurons and at most
`(N + 1)^d s^d (termWeights d s (k + 1) + 1) + 1` weights, and its uniform error on `[0, 1]^d` is
at most `M / N^s + (N + 1)^d s^d M · 2 (d + s) · 4^{-k}`. -/
theorem yarotsky_sobolev_approx_explicit {d s : ℕ} {M : ℝ} (hM : 0 < M)
    (N : ℕ) (hN : 1 ≤ N) (k : ℕ)
    (hk : 2 * ((d : ℝ) + (s : ℝ)) * (1 / 4 : ℝ) ^ k ≤ 1) :
    ∃ (n : ℕ) (hidden : Layer d n),
      hidden.IsReLU ∧
      hidden.depth ≤ 1 + (d + s) * (k + 1) ∧
      hidden.numNeurons ≤ (N + 1) ^ d * s ^ d * (3 * d + 9 * (d + s) * (k + 1)) ∧
      hidden.numParams + (n + 1) ≤ (N + 1) ^ d * s ^ d * (termWeights d s * (k + 1) + 1) + 1 ∧
      ∀ f : (Fin d → ℝ) → ℝ, HasTaylorOrder d s M f → ∃ c : Fin n → ℝ,
        ∀ x : Fin d → ℝ, (∀ i, 0 ≤ x i ∧ x i ≤ 1) →
          |f x - (hidden ⨟ Layer.linear fun _ : Fin 1 => c).eval x 0| ≤
            M / (N : ℝ) ^ s +
              ((N + 1 : ℝ) ^ d * (s : ℝ) ^ d * M * (2 * ((d : ℝ) + (s : ℝ)))) *
                (1 / 4 : ℝ) ^ k := by
  let pairs : Finset ((Fin d → Fin (N + 1)) × (Fin d → Fin s)) :=
    (Finset.univ : Finset (Fin d → Fin (N + 1))) ×ˢ multiIndices d s
  have hmem : ∀ p ∈ pairs, p.2 ∈ multiIndices d s := fun p hp => (Finset.mem_product.mp hp).2
  have hcard : pairs.card ≤ (N + 1) ^ d * s ^ d := by
    simp only [pairs, Finset.card_product, Finset.card_univ, Fintype.card_pi_const,
      Fintype.card_fin]
    exact Nat.mul_le_mul_left _ (multiIndices_card_le d s)
  let e := pairs.equivFin
  let l : Fin pairs.card → Layer d 1 := fun i =>
    termNet d s N (e.symm i).1.1 (e.symm i).1.2 k
  have hl : ∀ i, (e.symm i).1.2 ∈ multiIndices d s := fun i => hmem _ (e.symm i).2
  have hsum : ∀ (g : Fin pairs.card → ℕ) (B : ℕ), (∀ i, g i ≤ B) →
      ∑ i, g i ≤ (N + 1) ^ d * s ^ d * B := fun g B hg => by
    refine (Finset.sum_le_card_nsmul _ _ B fun i _ => hg i).trans ?_
    simpa using Nat.mul_le_mul_right B hcard
  refine ⟨pairs.card, stackLayers _ l, stackLayers_isReLU fun i => termNet_isReLU ..,
    stackLayers_depth_le fun i => termNet_depth _ (hl i) k, ?_, ?_, fun f hf => ?_⟩
  · rw [stackLayers_numNeurons]
    exact hsum _ _ fun i => termNet_numNeurons _ (hl i) k
  · rw [stackLayers_numParams]
    have := hsum (fun i => (l i).numParams) _ fun i => termNet_numParams _ (hl i) k
    rw [Nat.mul_add, mul_one]
    omega
  · have hgrid : ∀ m : Fin d → Fin (N + 1),
        ∃ c : (Fin d → Fin s) → ℝ,
          (∀ α ∈ multiIndices d s, |c α| ≤ M) ∧
          ∀ x : Fin d → ℝ, (∀ i, 0 ≤ x i ∧ x i ≤ 1) →
            |f x - ∑ α ∈ multiIndices d s, c α * monomial α (gridPt N m) x| ≤
              M * ‖x - gridPt N m‖ ^ s :=
      fun m => hf.2 (gridPt N m) (gridPt_mem_unit hN m)
    choose c hc_bound hc_err using hgrid
    refine ⟨fun i => c (e.symm i).1.1 (e.symm i).1.2, fun x hx => ?_⟩
    have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
    set out : ℝ := (stackLayers _ l ⨟ Layer.linear fun _ : Fin 1 =>
      fun i => c (e.symm i).1.1 (e.symm i).1.2).eval x 0 with hout
    have heval : out =
        ∑ p ∈ pairs, c p.1 p.2 * (termNet d s N p.1 p.2 k).eval x 0 := by
      rw [← Finset.sum_coe_sort pairs, ← e.symm.sum_comp, hout]
      simp only [Layer.linear, Layer.eval_seq, Layer.eval_dense, stackLayers_eval, Pi.zero_apply,
        add_zero, l]
    let f1 : ℝ :=
      ∑ m : Fin d → Fin (N + 1),
        partUnity d N m x * (∑ α ∈ multiIndices d s, c m α * monomial α (gridPt N m) x)
    have htri : |f x - out| ≤
        |f x - f1| + |f1 - out| := by
      have := abs_add_le (f x - f1) (f1 - out)
      simpa [sub_add_sub_cancel] using this
    have hpart1 : |f x - f1| ≤ M / (N : ℝ) ^ s := by
      have hpu := partUnity_sum_eq_one d N hN hx
      have hdiff : f x - f1 =
          ∑ m : Fin d → Fin (N + 1),
            partUnity d N m x *
              (f x - ∑ α ∈ multiIndices d s, c m α * monomial α (gridPt N m) x) := by
        simp only [f1, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hpu, one_mul]
      rw [hdiff]
      calc |∑ m : Fin d → Fin (N + 1), partUnity d N m x *
              (f x - ∑ α ∈ multiIndices d s, c m α * monomial α (gridPt N m) x)|
          ≤ ∑ m : Fin d → Fin (N + 1), |partUnity d N m x *
              (f x - ∑ α ∈ multiIndices d s, c m α * monomial α (gridPt N m) x)| :=
            Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ m : Fin d → Fin (N + 1), partUnity d N m x * (M / (N : ℝ) ^ s) := by
            refine Finset.sum_le_sum fun m _ => ?_
            rw [abs_mul, abs_of_nonneg (partUnity_nonneg d N m x)]
            by_cases hfar : ∃ i, 1 / (N : ℝ) ≤ |x i - (m i : ℝ) / (N : ℝ)|
            · rw [partUnity_eq_zero_of_dist_ge d N hN m hfar, zero_mul, zero_mul]
            · push Not at hfar
              have hnorm : ‖x - gridPt N m‖ ≤ 1 / (N : ℝ) :=
                (pi_norm_le_iff_of_nonneg (by positivity)).mpr fun i => by
                  simpa [Real.norm_eq_abs, gridPt] using (hfar i).le
              have hpow : ‖x - gridPt N m‖ ^ s ≤ 1 / (N : ℝ) ^ s := by
                calc ‖x - gridPt N m‖ ^ s
                    ≤ (1 / (N : ℝ)) ^ s := pow_le_pow_left₀ (norm_nonneg _) hnorm s
                  _ = 1 / (N : ℝ) ^ s := by rw [one_div_pow]
              have herr : |f x - ∑ α ∈ multiIndices d s, c m α * monomial α (gridPt N m) x| ≤
                  M / (N : ℝ) ^ s := by
                calc |f x - ∑ α ∈ multiIndices d s, c m α * monomial α (gridPt N m) x|
                    ≤ M * ‖x - gridPt N m‖ ^ s := hc_err m x hx
                  _ ≤ M * (1 / (N : ℝ) ^ s) := mul_le_mul_of_nonneg_left hpow hM.le
                  _ = M / (N : ℝ) ^ s := by ring
              exact mul_le_mul_of_nonneg_left herr (partUnity_nonneg d N m x)
        _ = M / (N : ℝ) ^ s := by rw [← Finset.sum_mul, hpu, one_mul]
    have hpart2 : |f1 - out| ≤
        ((N + 1 : ℝ) ^ d * (s : ℝ) ^ d * M * (2 * ((d : ℝ) + (s : ℝ)))) * (1 / 4 : ℝ) ^ k := by
      have hf1_eq : f1 = ∑ p ∈ pairs,
          c p.1 p.2 * (partUnity d N p.1 x * monomial p.2 (gridPt N p.1) x) := by
        simp only [f1, pairs, Finset.sum_product, Finset.mul_sum]
        refine Finset.sum_congr rfl fun m _ => Finset.sum_congr rfl fun α _ => by ring
      rw [hf1_eq, heval, ← Finset.sum_sub_distrib]
      calc |∑ p ∈ pairs, (c p.1 p.2 * (partUnity d N p.1 x * monomial p.2 (gridPt N p.1) x) -
              c p.1 p.2 * (termNet d s N p.1 p.2 k).eval x 0)|
          ≤ ∑ p ∈ pairs, |c p.1 p.2 * (partUnity d N p.1 x * monomial p.2 (gridPt N p.1) x) -
              c p.1 p.2 * (termNet d s N p.1 p.2 k).eval x 0| :=
            Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ _p ∈ pairs, M * (2 * ((d : ℝ) + (s : ℝ)) * (1 / 4 : ℝ) ^ k) := by
            refine Finset.sum_le_sum fun p hp => ?_
            have hα := (Finset.mem_product.mp hp).2
            rw [← mul_sub, abs_mul, abs_sub_comm]
            exact mul_le_mul (hc_bound p.1 p.2 hα) (termNet_error hN p.1 hα k hk hx)
              (abs_nonneg _) hM.le
        _ = (pairs.card : ℝ) * (M * (2 * ((d : ℝ) + (s : ℝ)) * (1 / 4 : ℝ) ^ k)) := by
            rw [Finset.sum_const, nsmul_eq_mul]
        _ ≤ ((N + 1 : ℝ) ^ d * (s : ℝ) ^ d) *
              (M * (2 * ((d : ℝ) + (s : ℝ)) * (1 / 4 : ℝ) ^ k)) := by
            have hcard : (pairs.card : ℝ) ≤ (N + 1 : ℝ) ^ d * (s : ℝ) ^ d := by
              have hc : pairs.card ≤ (N + 1) ^ d * s ^ d := by
                simp only [pairs, Finset.card_product, Finset.card_univ, Fintype.card_pi_const,
                  Fintype.card_fin]
                exact Nat.mul_le_mul_left _ (multiIndices_card_le d s)
              exact_mod_cast hc
            exact mul_le_mul_of_nonneg_right hcard (by positivity)
        _ = ((N + 1 : ℝ) ^ d * (s : ℝ) ^ d * M * (2 * ((d : ℝ) + (s : ℝ)))) *
              (1 / 4 : ℝ) ^ k := by ring
    linarith

/-- The choice of the grid resolution `N` and of the product precision `k` for accuracy `ε`: both
error terms of `yarotsky_sobolev_approx_explicit` are at most `ε / 2`, while `(N + 1) ^ d` is of
order `ε ^ (-d / s)` and `k` of order `log (1 / ε)`. -/
private lemma exists_grid_and_precision (d s : ℕ) (hd : 1 ≤ d) (hs : 1 ≤ s) (M : ℝ)
    (hM : 0 < M) :
    ∃ A K : ℝ, 0 < A ∧ 0 < K ∧ ∀ ε : ℝ, 0 < ε → ε ≤ 1 → ∃ N k : ℕ, 1 ≤ N ∧
      2 * ((d : ℝ) + (s : ℝ)) * (1 / 4 : ℝ) ^ k ≤ 1 ∧
      M / (N : ℝ) ^ s ≤ ε / 2 ∧
      ((N + 1 : ℝ) ^ d * (s : ℝ) ^ d * M * (2 * ((d : ℝ) + (s : ℝ)))) * (1 / 4 : ℝ) ^ k ≤ ε / 2 ∧
      (N + 1 : ℝ) ^ d ≤ A * ε ^ (-(d : ℝ) / (s : ℝ)) ∧
      (k : ℝ) + 1 ≤ K * (Real.log (1 / ε) + 1) := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr (by omega)
  have hs_pos : (0 : ℝ) < (s : ℝ) := Nat.cast_pos.mpr (by omega)
  have hlog4_pos : 0 < Real.log 4 := Real.log_pos (by norm_num)
  let A : ℝ := (2 * M) ^ (1 / (s : ℝ)) + 2
  have hA_pos : 0 < A := by
    have : 0 < (2 * M) ^ (1 / (s : ℝ)) := Real.rpow_pos_of_pos (by positivity) _
    linarith
  let B₀ : ℝ := max (2 * ((d : ℝ) + (s : ℝ)))
    (4 * A ^ d * (s : ℝ) ^ d * M * ((d : ℝ) + (s : ℝ)))
  have hB₀_ge4 : 4 ≤ B₀ := by
    have hds : (2 : ℝ) ≤ (d : ℝ) + (s : ℝ) := by
      have h1 : (1 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
      have h2 : (1 : ℝ) ≤ (s : ℝ) := by exact_mod_cast hs
      linarith
    exact (by linarith : (4 : ℝ) ≤ 2 * ((d : ℝ) + (s : ℝ))).trans (le_max_left _ _)
  have hB₀_pos : 0 < B₀ := by linarith
  have hlogB₀_pos : 0 < Real.log B₀ := Real.log_pos (by linarith)
  let C_k : ℝ := max (((d : ℝ) / (s : ℝ) + 1) / Real.log 4) (Real.log B₀ / Real.log 4 + 2)
  have hCk_pos : 0 < C_k := by
    have : 0 < Real.log B₀ / Real.log 4 + 2 := by positivity
    exact this.trans_le (le_max_right _ _)
  refine ⟨A ^ d, C_k, by positivity, hCk_pos, fun ε hε hε1 => ?_⟩
  have hinv_ge1 : 1 ≤ 1 / ε := (one_le_div hε).mpr hε1
  have hinv_pos : 0 < 1 / ε := by positivity
  have hlog_nn : 0 ≤ Real.log (1 / ε) := Real.log_nonneg hinv_ge1
  have hlog1_ge1 : 1 ≤ Real.log (1 / ε) + 1 := by linarith
  -- Choose grid resolution N
  let targetN : ℝ := (2 * M / ε) ^ (1 / (s : ℝ))
  have htargetN_pos : 0 < targetN := Real.rpow_pos_of_pos (by positivity) _
  let N : ℕ := max 1 ⌈targetN⌉₊
  have hN1 : 1 ≤ N := le_max_left 1 _
  have hN_ge : targetN ≤ (N : ℝ) :=
    (Nat.le_ceil targetN).trans (by exact_mod_cast le_max_right 1 ⌈targetN⌉₊)
  have hN_pow : 2 * M / ε ≤ (N : ℝ) ^ s := by
    have hpow := Real.rpow_le_rpow htargetN_pos.le hN_ge hs_pos.le
    rw [Real.rpow_natCast (N : ℝ) s] at hpow
    have hcancel : targetN ^ (s : ℝ) = 2 * M / ε := by
      dsimp only [targetN]
      rw [← Real.rpow_mul (by positivity : (0 : ℝ) ≤ 2 * M / ε), one_div_mul_cancel hs_pos.ne',
        Real.rpow_one]
    linarith
  have herr1 : M / (N : ℝ) ^ s ≤ ε / 2 := by
    have hNpow_pos : (0 : ℝ) < (N : ℝ) ^ s := by positivity
    rw [div_le_iff₀ hNpow_pos]
    have h1 : 2 * M ≤ ε * (N : ℝ) ^ s := by
      have := (div_le_iff₀ hε).mp hN_pow
      linarith
    linarith
  have hinv_rpow_ge1 : 1 ≤ (1 / ε) ^ (1 / (s : ℝ)) :=
    Real.one_le_rpow hinv_ge1 (by positivity)
  have hN1_le : (N + 1 : ℝ) ≤ A * (1 / ε) ^ (1 / (s : ℝ)) := by
    have hN_le : (N : ℝ) ≤ targetN + 1 := by
      have hceil : (⌈targetN⌉₊ : ℝ) ≤ targetN + 1 :=
        (Nat.ceil_lt_add_one htargetN_pos.le).le
      have h1 : (1 : ℝ) ≤ targetN + 1 := by linarith
      dsimp only [N]
      push_cast
      exact max_le h1 hceil
    have hsplit : targetN = (2 * M) ^ (1 / (s : ℝ)) * (1 / ε) ^ (1 / (s : ℝ)) := by
      dsimp only [targetN]
      rw [div_eq_mul_one_div, Real.mul_rpow (by positivity) hinv_pos.le]
    calc (N + 1 : ℝ)
        ≤ targetN + 2 := by linarith
      _ = (2 * M) ^ (1 / (s : ℝ)) * (1 / ε) ^ (1 / (s : ℝ)) + 2 := by rw [hsplit]
      _ ≤ (2 * M) ^ (1 / (s : ℝ)) * (1 / ε) ^ (1 / (s : ℝ)) +
            2 * (1 / ε) ^ (1 / (s : ℝ)) := by linarith
      _ = A * (1 / ε) ^ (1 / (s : ℝ)) := by dsimp only [A]; ring
  have hrpow_eq : ((1 / ε) ^ (1 / (s : ℝ))) ^ d = ε ^ (-(d : ℝ) / (s : ℝ)) := by
    rw [← Real.rpow_natCast ((1 / ε) ^ (1 / (s : ℝ))) d,
      ← Real.rpow_mul hinv_pos.le, one_div_mul_eq_div, one_div,
      Real.inv_rpow hε.le, ← Real.rpow_neg hε.le, neg_div]
  have hN1_pow_le : (N + 1 : ℝ) ^ d ≤ A ^ d * ε ^ (-(d : ℝ) / (s : ℝ)) := by
    calc (N + 1 : ℝ) ^ d
        ≤ (A * (1 / ε) ^ (1 / (s : ℝ))) ^ d := pow_le_pow_left₀ (by positivity) hN1_le d
      _ = A ^ d * ((1 / ε) ^ (1 / (s : ℝ))) ^ d := mul_pow _ _ _
      _ = A ^ d * ε ^ (-(d : ℝ) / (s : ℝ)) := by rw [hrpow_eq]
  -- Choose product precision k
  let Q : ℝ := B₀ * (1 / ε) ^ ((d : ℝ) / (s : ℝ) + 1)
  have hinv_exp_ge1 : 1 ≤ (1 / ε) ^ ((d : ℝ) / (s : ℝ) + 1) :=
    Real.one_le_rpow hinv_ge1 (by positivity)
  have hQ_ge4 : 4 ≤ Q := by
    calc (4 : ℝ) ≤ B₀ := hB₀_ge4
      _ = B₀ * 1 := (mul_one _).symm
      _ ≤ Q := mul_le_mul_of_nonneg_left hinv_exp_ge1 hB₀_pos.le
  have hQ_pos : 0 < Q := by linarith
  have hlogQ_pos : 0 < Real.log Q := Real.log_pos (by linarith)
  let k : ℕ := ⌈Real.log Q / Real.log 4⌉₊
  have h4k_ge_Q : Q ≤ (4 : ℝ) ^ k := by
    have hk_ge : Real.log Q / Real.log 4 ≤ (k : ℝ) := Nat.le_ceil _
    have hlog_le : Real.log Q ≤ Real.log ((4 : ℝ) ^ k) := by
      rw [Real.log_pow]
      exact (div_le_iff₀ hlog4_pos).mp hk_ge
    have hexp := Real.exp_le_exp.mpr hlog_le
    rwa [Real.exp_log hQ_pos, Real.exp_log (by positivity)] at hexp
  have h4k_pos : (0 : ℝ) < (4 : ℝ) ^ k := by positivity
  have hquarter : (1 / 4 : ℝ) ^ k = ((4 : ℝ) ^ k)⁻¹ := by
    rw [one_div, inv_pow]
  have hk_cond : 2 * ((d : ℝ) + (s : ℝ)) * (1 / 4 : ℝ) ^ k ≤ 1 := by
    rw [hquarter, ← div_eq_mul_inv, div_le_one h4k_pos]
    have h1 : 2 * ((d : ℝ) + (s : ℝ)) ≤ B₀ := le_max_left _ _
    have h2 : B₀ ≤ Q := by
      calc B₀ = B₀ * 1 := (mul_one _).symm
        _ ≤ Q := mul_le_mul_of_nonneg_left hinv_exp_ge1 hB₀_pos.le
    exact (h1.trans h2).trans h4k_ge_Q
  have herr2 : ((N + 1 : ℝ) ^ d * (s : ℝ) ^ d * M * (2 * ((d : ℝ) + (s : ℝ)))) *
      (1 / 4 : ℝ) ^ k ≤ ε / 2 := by
    rw [hquarter, ← div_eq_mul_inv, div_le_iff₀ h4k_pos]
    have hpow_add : ε ^ (-(d : ℝ) / (s : ℝ)) * (1 / ε) =
        (1 / ε) ^ ((d : ℝ) / (s : ℝ) + 1) := by
      rw [Real.rpow_add hinv_pos, Real.rpow_one]
      congr 1
      rw [← hrpow_eq, ← Real.rpow_natCast ((1 / ε) ^ (1 / (s : ℝ))) d,
        ← Real.rpow_mul hinv_pos.le, one_div_mul_eq_div]
    have hcoef_le : 4 * A ^ d * (s : ℝ) ^ d * M * ((d : ℝ) + (s : ℝ)) ≤ B₀ := le_max_right _ _
    have hnum : 2 * ((N + 1 : ℝ) ^ d * (s : ℝ) ^ d * M * (2 * ((d : ℝ) + (s : ℝ)))) / ε ≤ Q := by
      calc 2 * ((N + 1 : ℝ) ^ d * (s : ℝ) ^ d * M * (2 * ((d : ℝ) + (s : ℝ)))) / ε
          = (N + 1 : ℝ) ^ d * (4 * (s : ℝ) ^ d * M * ((d : ℝ) + (s : ℝ))) * (1 / ε) := by
            field_simp [hε.ne']
            ring
        _ ≤ (A ^ d * ε ^ (-(d : ℝ) / (s : ℝ))) *
              (4 * (s : ℝ) ^ d * M * ((d : ℝ) + (s : ℝ))) * (1 / ε) := by
            refine mul_le_mul_of_nonneg_right
              (mul_le_mul_of_nonneg_right hN1_pow_le (by positivity)) hinv_pos.le
        _ = (4 * A ^ d * (s : ℝ) ^ d * M * ((d : ℝ) + (s : ℝ))) *
              (ε ^ (-(d : ℝ) / (s : ℝ)) * (1 / ε)) := by ring
        _ = (4 * A ^ d * (s : ℝ) ^ d * M * ((d : ℝ) + (s : ℝ))) *
              (1 / ε) ^ ((d : ℝ) / (s : ℝ) + 1) := by rw [hpow_add]
        _ ≤ Q := mul_le_mul_of_nonneg_right hcoef_le (by positivity)
    have hnum' := hnum.trans h4k_ge_Q
    have hmul := (div_le_iff₀ hε).mp hnum'
    linarith
  have hk1_le : (k : ℝ) + 1 ≤ C_k * (Real.log (1 / ε) + 1) := by
    have hk_le : (k : ℝ) ≤ Real.log Q / Real.log 4 + 1 :=
      (Nat.ceil_lt_add_one (div_nonneg hlogQ_pos.le hlog4_pos.le)).le
    have hlogQ_eq : Real.log Q =
        Real.log B₀ + ((d : ℝ) / (s : ℝ) + 1) * Real.log (1 / ε) := by
      dsimp only [Q]
      rw [Real.log_mul hB₀_pos.ne' (Real.rpow_pos_of_pos hinv_pos _).ne',
        Real.log_rpow hinv_pos]
    have h1 : ((d : ℝ) / (s : ℝ) + 1) / Real.log 4 ≤ C_k := le_max_left _ _
    have h2 : Real.log B₀ / Real.log 4 + 2 ≤ C_k := le_max_right _ _
    calc (k : ℝ) + 1
        ≤ Real.log Q / Real.log 4 + 2 := by linarith
      _ = (((d : ℝ) / (s : ℝ) + 1) / Real.log 4) * Real.log (1 / ε) +
            (Real.log B₀ / Real.log 4 + 2) := by rw [hlogQ_eq]; ring
      _ ≤ C_k * Real.log (1 / ε) + C_k := by
            have := mul_le_mul_of_nonneg_right h1 hlog_nn
            linarith
      _ = C_k * (Real.log (1 / ε) + 1) := by ring
  exact ⟨N, k, hN1, hk_cond, herr1, herr2, hN1_pow_le, hk1_le⟩

/-- **Yarotsky (2017), Theorem 1, for local Taylor classes.** For every dimension `d ≥ 1`,
smoothness order `s ≥ 1` and Taylor bound `M > 0` there is a constant `C > 0` such that for every
accuracy `ε ∈ (0, 1]` one ReLU architecture serves the whole class `HasTaylorOrder d s M`: there
is a ReLU layer `hidden` such that every `f` in the class is within `ε` on `[0, 1]^d` of
`hidden` followed by a linear output unit. The network has depth at most `C (log (1 / ε) + 1)`,
and its numbers of hidden neurons and of weights are at most
`C ε ^ (-d / s) (log (1 / ε) + 1)`. -/
theorem yarotsky_sobolev_approx (d s : ℕ) (hd : 1 ≤ d) (hs : 1 ≤ s) (M : ℝ) (hM : 0 < M) :
    ∃ C : ℝ, 0 < C ∧ ∀ ε : ℝ, 0 < ε → ε ≤ 1 →
      ∃ (n : ℕ) (hidden : Layer d n), hidden.IsReLU ∧
        (hidden.depth : ℝ) ≤ C * (Real.log (1 / ε) + 1) ∧
        (hidden.numNeurons : ℝ) ≤ C * ε ^ (-(d : ℝ) / (s : ℝ)) * (Real.log (1 / ε) + 1) ∧
        ((hidden.numParams + (n + 1) : ℕ) : ℝ) ≤
          C * ε ^ (-(d : ℝ) / (s : ℝ)) * (Real.log (1 / ε) + 1) ∧
        ∀ f : (Fin d → ℝ) → ℝ, HasTaylorOrder d s M f → ∃ c : Fin n → ℝ,
          ∀ x : Fin d → ℝ, (∀ i, 0 ≤ x i ∧ x i ≤ 1) →
            |f x - (hidden ⨟ Layer.linear fun _ : Fin 1 => c).eval x 0| ≤ ε := by
  obtain ⟨A, K, hA, hK, hpar⟩ := exists_grid_and_precision d s hd hs M hM
  have hs0 : (0 : ℝ) < s := Nat.cast_pos.mpr hs
  obtain ⟨C₁, h₁⟩ : ∃ C₁ : ℝ, C₁ = 1 + ((d : ℝ) + s) * K := ⟨_, rfl⟩
  obtain ⟨C₂, h₂⟩ : ∃ C₂ : ℝ, C₂ = A * (s : ℝ) ^ d * (3 * d + 9 * ((d : ℝ) + s) * K) := ⟨_, rfl⟩
  obtain ⟨C₃, h₃⟩ : ∃ C₃ : ℝ, C₃ = A * (s : ℝ) ^ d * (termWeights d s * K + 1) + 1 := ⟨_, rfl⟩
  have p₁ : 0 < C₁ := by rw [h₁]; positivity
  have p₂ : 0 < C₂ := by rw [h₂]; positivity
  have p₃ : 0 < C₃ := by rw [h₃]; positivity
  refine ⟨C₁ + C₂ + C₃, by positivity, fun ε hε hε1 => ?_⟩
  obtain ⟨N, k, hN, hk, herr₁, herr₂, hNε, hkε⟩ := hpar ε hε hε1
  obtain ⟨n, net, hrelu, hdepth, hneurons, hweights, herr⟩ :=
    yarotsky_sobolev_approx_explicit hM N hN k hk
  have hinv : 1 ≤ 1 / ε := (one_le_div hε).mpr hε1
  set P : ℝ := ε ^ (-(d : ℝ) / (s : ℝ)) with hP
  have hP1 : 1 ≤ P := by
    rw [hP, neg_div, Real.rpow_neg hε.le, ← Real.inv_rpow hε.le, ← one_div]
    exact Real.one_le_rpow hinv (by positivity)
  set Λ : ℝ := Real.log (1 / ε) + 1 with hΛ
  have hΛ1 : 1 ≤ Λ := le_add_of_nonneg_left (Real.log_nonneg hinv)
  have hAP : 0 ≤ A * P := by positivity
  have hbase : (N + 1 : ℝ) ^ d * (s : ℝ) ^ d ≤ A * P * (s : ℝ) ^ d :=
    mul_le_mul_of_nonneg_right hNε (by positivity)
  refine ⟨n, net, hrelu, ?_, ?_, ?_, fun f hf => ?_⟩
  · calc (net.depth : ℝ) ≤ 1 + ((d : ℝ) + s) * ((k : ℝ) + 1) := by exact_mod_cast hdepth
      _ ≤ 1 * Λ + ((d : ℝ) + s) * (K * Λ) := by gcongr; linarith
      _ = C₁ * Λ := by rw [h₁]; ring
      _ ≤ _ := by gcongr; linarith
  · calc (net.numNeurons : ℝ)
        ≤ (N + 1 : ℝ) ^ d * (s : ℝ) ^ d * (3 * d * 1 + 9 * ((d : ℝ) + s) * ((k : ℝ) + 1)) := by
          rw [mul_one]; exact_mod_cast hneurons
      _ ≤ A * P * (s : ℝ) ^ d * (3 * d * Λ + 9 * ((d : ℝ) + s) * (K * Λ)) := by gcongr
      _ = C₂ * P * Λ := by rw [h₂]; ring
      _ ≤ _ := by gcongr; linarith
  · calc ((net.numParams + (n + 1) : ℕ) : ℝ)
        ≤ (N + 1 : ℝ) ^ d * (s : ℝ) ^ d * (termWeights d s * ((k : ℝ) + 1) + 1) + 1 := by
          exact_mod_cast hweights
      _ ≤ A * P * (s : ℝ) ^ d * (termWeights d s * (K * Λ) + Λ) + P * Λ := by
          gcongr
          exact one_le_mul_of_one_le_of_one_le hP1 hΛ1
      _ = C₃ * P * Λ := by rw [h₃]; ring
      _ ≤ _ := by gcongr; linarith
  · obtain ⟨c, hc⟩ := herr f hf
    exact ⟨c, fun x hx => (hc x hx).trans (by linarith)⟩

end YarotskyTheorem

end FNN
end RigorousNN
