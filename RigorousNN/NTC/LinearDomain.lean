/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series
import RigorousNN.NTC.TensorContraction

/-!
# Arithmetic circuits in the linear domain

`toSoftplusLayer` evaluates an arithmetic circuit on the logarithms of its values. A sum of `F`
terms then costs `⌈log₂ F⌉` softplus layers. Here the network works on the values themselves. Sums
are dense layers and cost no depth. A product costs one layer, because

`(softplus (h p) + softplus (-h p) - softplus (h q) - softplus (-h q)) / h² → (p² - q²) / 4`

as `h → 0`. The size of the network does not depend on the accuracy, but its weights do.

* `SoftplusLimit f D E`: softplus networks of depth `D` with `E` edges approximate `f` to every
  accuracy on every finite set.
* `ArithCircuit.softplusLimit_eval`: the map of a real circuit is such a limit, with the depth
  `mulDepth` of its product gates alone.
* `linearReadout`: a ReLU network of depth `4` that computes `log ‖z‖` and `arg z` from the parts of
  `z`. The logarithm is interpolated on a geometric grid.
* `complexAC_to_softplus_linear`: a complex circuit in the logarithmic domain, by a softplus network
  of depth `c.mulDepth + 4`.
* `mpsParCircuit_mulDepth_le`: the parallel contraction of a matrix product state on `N` sites has
  `⌈log₂ N⌉` layers of products.
-/

open scoped BigOperators
open Filter Topology

namespace RigorousNN.NTC

open RigorousNN.NN RigorousNN.Autoregressive
open scoped RigorousNN.NN.Layer

/-! ### Limits of softplus networks -/

/-- Softplus networks of depth at most `D` with at most `E` edges approximate `f` to every accuracy
on every finite set. -/
def SoftplusLimit {a b : ℕ} (f : (Fin a → ℝ) → Fin b → ℝ) (D E : ℕ) : Prop :=
  ∀ (S : Finset (Fin a → ℝ)) (δ : ℝ), 0 < δ → ∃ net : Layer a b, net.IsSoftplus ∧ net.depth ≤ D ∧
    net.numEdges ≤ E ∧ ∀ x ∈ S, ∀ j, |net.eval x j - f x j| ≤ δ

namespace SoftplusLimit

variable {a b c d D D₁ D₂ E E₁ E₂ : ℕ}

lemma mono {f : (Fin a → ℝ) → Fin b → ℝ} (h : SoftplusLimit f D₁ E₁) (hD : D₁ ≤ D) (hE : E₁ ≤ E) :
    SoftplusLimit f D E := fun S δ hδ => by
  obtain ⟨net, h1, h2, h3, h4⟩ := h S δ hδ
  exact ⟨net, h1, h2.trans hD, h3.trans hE, h4⟩

/-- A network of ReLU and softplus units. -/
lemma of_layer {l : Layer a b} (hl : l.IsReLUOrSoftplus) :
    SoftplusLimit l.eval l.depth (3 * l.numEdges) := fun S δ hδ => by
  obtain ⟨net, h1, h2, -, h3, h4⟩ := Layer.exists_softplus_approx_of_isReLUOrSoftplus hl hδ
  exact ⟨net, h1, h2.le, h3, fun x _ j => (norm_le_pi_norm (net.eval x - l.eval x) j).trans (h4 x)⟩

lemma dense (W : Fin b → Fin a → ℝ) (β : Fin b → ℝ) :
    SoftplusLimit (Layer.dense W β).eval 0 (Layer.dense W β).numEdges := fun _ _ hδ =>
  ⟨Layer.dense W β, trivial, le_rfl, le_rfl, fun x _ j => by simpa using hδ.le⟩

lemma seq {f : (Fin a → ℝ) → Fin b → ℝ} {g : (Fin b → ℝ) → Fin c → ℝ} (hf : SoftplusLimit f D₁ E₁)
    (hg : SoftplusLimit g D₂ E₂) (hc : Continuous g) :
    SoftplusLimit (fun x => g (f x)) (D₁ + D₂) (E₁ + E₂) := fun S δ hδ => by
  classical
  have h : ∀ᶠ ρ in 𝓝[>] (0 : ℝ), ∀ x ∈ S, ∀ y, (∀ i, |y i - f x i| ≤ ρ) →
      ∀ j, |g y j - g (f x) j| ≤ δ / 2 := by
    refine (Finset.eventually_all S).2 fun x _ => ?_
    obtain ⟨r, hr, h⟩ :=
      Metric.continuousAt_iff.1 (hc.continuousAt (x := f x)) (δ / 2) (half_pos hδ)
    filter_upwards [Ioo_mem_nhdsGT hr] with ρ hρ y hy j
    have hy' : dist y (f x) < r := (dist_pi_lt_iff hr).2 fun i => (hy i).trans_lt hρ.2
    exact (dist_le_pi_dist (g y) (g (f x)) j).trans (h hy').le
  obtain ⟨ρ, h, hρ⟩ := (h.and self_mem_nhdsWithin).exists
  obtain ⟨n₁, h₁, h₂, h₃, h₄⟩ := hf S ρ hρ
  obtain ⟨n₂, k₁, k₂, k₃, k₄⟩ := hg (S.image n₁.eval) (δ / 2) (half_pos hδ)
  refine ⟨n₁ ⨟ n₂, ⟨h₁, k₁⟩, add_le_add h₂ k₂, add_le_add h₃ k₃, fun x hx j => ?_⟩
  have e₁ := k₄ _ (Finset.mem_image_of_mem _ hx) j
  have e₂ := h x hx _ (h₄ x hx) j
  exact (abs_sub_le _ (g (n₁.eval x) j) _).trans ((add_le_add e₁ e₂).trans_eq (add_halves δ))

lemma par {f : (Fin a → ℝ) → Fin b → ℝ} {g : (Fin c → ℝ) → Fin d → ℝ} (hf : SoftplusLimit f D₁ E₁)
    (hg : SoftplusLimit g D₂ E₂) :
    SoftplusLimit (fun x => Fin.append (f fun i => x (Fin.castAdd _ i))
      (g fun i => x (Fin.natAdd _ i))) (max D₁ D₂) (E₁ + E₂) := fun S δ hδ => by
  classical
  obtain ⟨n₁, h₁, h₂, h₃, h₄⟩ := hf (S.image fun x i => x (Fin.castAdd _ i)) δ hδ
  obtain ⟨n₂, k₁, k₂, k₃, k₄⟩ := hg (S.image fun x i => x (Fin.natAdd _ i)) δ hδ
  refine ⟨n₁.par n₂, ⟨h₁, k₁⟩, max_le_max h₂ k₂, add_le_add h₃ k₃, fun x hx j => ?_⟩
  rw [Layer.eval_par]
  refine Fin.addCases (fun i => ?_) (fun i => ?_) j
  · simpa only [Fin.append_left] using h₄ _ (Finset.mem_image_of_mem _ hx) i
  · simpa only [Fin.append_right] using k₄ _ (Finset.mem_image_of_mem _ hx) i

lemma concat {f : (Fin a → ℝ) → Fin b → ℝ} {g : (Fin a → ℝ) → Fin c → ℝ}
    (hf : SoftplusLimit f D₁ E₁) (hg : SoftplusLimit g D₂ E₂) :
    SoftplusLimit (fun x => Fin.append (f x) (g x)) (max D₁ D₂) (E₁ + E₂) := fun S δ hδ => by
  obtain ⟨n₁, h₁, h₂, h₃, h₄⟩ := hf S δ hδ
  obtain ⟨n₂, k₁, k₂, k₃, k₄⟩ := hg S δ hδ
  refine ⟨n₁.concat n₂, ⟨h₁, k₁⟩, max_le_max h₂ k₂, add_le_add h₃ k₃, fun x hx j => ?_⟩
  rw [Layer.eval_concat]
  refine Fin.addCases (fun i => ?_) (fun i => ?_) j
  · simpa only [Fin.append_left] using h₄ x hx i
  · simpa only [Fin.append_right] using k₄ x hx i

end SoftplusLimit

/-! ### Products -/

lemma softplus_add_softplus_neg (t : ℝ) :
    softplus t + softplus (-t) = 2 * Real.log 2 + 2 * Real.log (Real.cosh (t / 2)) := by
  have hc := Real.cosh_pos (t / 2)
  have h : (1 + Real.exp t) * (1 + Real.exp (-t)) = (2 * Real.cosh (t / 2)) ^ 2 := by
    have e1 : Real.exp t = Real.exp (t / 2) ^ 2 := by rw [← Real.exp_nat_mul]; congr 1; ring
    have e2 : Real.exp (-t) = Real.exp (-(t / 2)) ^ 2 := by
      rw [← Real.exp_nat_mul]; congr 1; ring
    have e3 : Real.exp (t / 2) * Real.exp (-(t / 2)) = 1 := by rw [← Real.exp_add]; simp
    rw [Real.cosh_eq, e1, e2]
    linear_combination (Real.exp (t / 2) * Real.exp (-(t / 2)) - 1) * e3
  rw [softplus, softplus, ← Real.log_mul (by positivity) (by positivity), h, Real.log_pow,
    Real.log_mul two_ne_zero hc.ne']
  push_cast
  ring

lemma one_add_sq_div_two_le_cosh (s : ℝ) : 1 + s ^ 2 / 2 ≤ Real.cosh s := by
  have h1 : |s / 2| ≤ |Real.sinh (s / 2)| := by
    rw [Real.abs_sinh]; exact Real.self_le_sinh_iff.2 (abs_nonneg _)
  have h2 := sq_le_sq.2 h1
  have h3 := Real.cosh_two_mul (s / 2)
  rw [mul_div_cancel₀ s two_ne_zero, Real.cosh_sq] at h3
  linarith

/-- The second difference of softplus gives the square. -/
lemma tendsto_softplus_second_difference (t : ℝ) :
    Tendsto (fun h : ℝ => (softplus (h * t) + softplus (-(h * t)) - 2 * Real.log 2) / h ^ 2)
      (𝓝[>] 0) (𝓝 (t ^ 2 / 4)) := by
  have hlow : Tendsto (fun h : ℝ => t ^ 2 / 4 / (1 + (h * t / 2) ^ 2 / 2)) (𝓝[>] 0)
      (𝓝 (t ^ 2 / 4)) := by
    have : Continuous fun h : ℝ => t ^ 2 / 4 / (1 + (h * t / 2) ^ 2 / 2) :=
      Continuous.div (by fun_prop) (by fun_prop) fun h => by positivity
    simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' hlow tendsto_const_nhds ?_ ?_
  · filter_upwards [self_mem_nhdsWithin] with h (hh : 0 < h)
    have h1 : 1 + (h * t / 2) ^ 2 / 2 ≤ Real.cosh (h * t / 2) := one_add_sq_div_two_le_cosh _
    have h2 : (0 : ℝ) < 1 + (h * t / 2) ^ 2 / 2 := by positivity
    have h3 := (Real.one_sub_inv_le_log_of_pos h2).trans (Real.log_le_log h2 h1)
    rw [softplus_add_softplus_neg, le_div_iff₀ (by positivity)]
    have h4 : t ^ 2 / 4 / (1 + (h * t / 2) ^ 2 / 2) * h ^ 2 =
        2 * (1 - (1 + (h * t / 2) ^ 2 / 2)⁻¹) := by
      field_simp
      ring
    linarith
  · filter_upwards [self_mem_nhdsWithin] with h (hh : 0 < h)
    have h1 := Real.log_le_log (Real.cosh_pos _) (Real.cosh_le_exp_half_sq (h * t / 2))
    rw [Real.log_exp] at h1
    rw [softplus_add_softplus_neg, div_le_iff₀ (by positivity)]
    linarith

/-- The network with four softplus units whose limit for `h → 0` is the product. -/
noncomputable def mulNet (h : ℝ) : Layer 2 1 :=
  Layer.dense ![![h, h], ![-h, -h], ![h, -h], ![-h, h]] 0 ⨟ Layer.softplus ⨟
    Layer.dense (fun _ => ![1 / h ^ 2, 1 / h ^ 2, -(1 / h ^ 2), -(1 / h ^ 2)]) 0

lemma tendsto_mulNet (x : Fin 2 → ℝ) :
    Tendsto (fun h => (mulNet h).eval x 0) (𝓝[>] 0) (𝓝 (x 0 * x 1)) := by
  have h := (tendsto_softplus_second_difference (x 0 + x 1)).sub
    (tendsto_softplus_second_difference (x 0 - x 1))
  rw [show (x 0 + x 1) ^ 2 / 4 - (x 0 - x 1) ^ 2 / 4 = x 0 * x 1 by ring] at h
  refine h.congr fun h => ?_
  simp only [mulNet, Layer.softplus, Layer.eval_seq, Layer.eval_dense, Layer.eval_act,
    Fin.sum_univ_four, Fin.sum_univ_two, Matrix.cons_val, Pi.zero_apply, add_zero]
  rw [show h * x 0 + h * x 1 = h * (x 0 + x 1) by ring,
    show -h * x 0 + -h * x 1 = -(h * (x 0 + x 1)) by ring,
    show h * x 0 + -h * x 1 = h * (x 0 - x 1) by ring,
    show -h * x 0 + h * x 1 = -(h * (x 0 - x 1)) by ring]
  ring

lemma softplusLimit_mul : SoftplusLimit (fun (x : Fin 2 → ℝ) (_ : Fin 1) => x 0 * x 1) 1 16 :=
  fun S δ hδ => by
  have h : ∀ᶠ h in 𝓝[>] (0 : ℝ), ∀ x ∈ S, |(mulNet h).eval x 0 - x 0 * x 1| ≤ δ := by
    refine (Finset.eventually_all S).2 fun x _ => ?_
    filter_upwards [(tendsto_mulNet x).eventually (Metric.closedBall_mem_nhds _ hδ)] with h hh
    exact hh
  obtain ⟨h, hh⟩ := h.exists
  refine ⟨mulNet h, ⟨⟨trivial, rfl⟩, trivial⟩, le_rfl, ?_, fun x hx j => ?_⟩
  · have h1 := Layer.numEdges_dense_le ![![h, h], ![-h, -h], ![h, -h], ![-h, h]] 0
    have h2 := Layer.numEdges_dense_le
      (fun _ : Fin 1 => ![1 / h ^ 2, 1 / h ^ 2, -(1 / h ^ 2), -(1 / h ^ 2)]) 0
    simp only [mulNet, Layer.softplus, Layer.numEdges_seq, Layer.numEdges_act]
    omega
  · rw [Subsingleton.elim j 0]
    exact hh x hx

/-- The product of `a` numbers in `⌈log₂ a⌉` layers. -/
lemma softplusLimit_prod (a : ℕ) :
    SoftplusLimit (fun (x : Fin a → ℝ) (_ : Fin 1) => ∏ i, x i) (Nat.clog 2 a) (16 * a - 16) := by
  induction a using Nat.strong_induction_on with
  | _ a ih =>
  match a, ih with
  | 0, _ =>
    refine fun S δ hδ => ⟨Layer.dense 0 1, trivial, le_rfl, ?_, fun x _ j => by simpa using hδ.le⟩
    exact Layer.numEdges_dense_le _ _
  | 1, _ =>
    refine fun S δ hδ => ⟨Layer.identity, trivial, Nat.zero_le _, le_rfl, fun x _ j => ?_⟩
    rw [Subsingleton.elim j 0]
    simpa using hδ.le
  | m + 2, ih =>
    obtain ⟨l, r, hl, hr, hlr, hcl, hcr⟩ : ∃ l r, 1 ≤ l ∧ 1 ≤ r ∧ l + r = m + 2 ∧
        Nat.clog 2 l < Nat.clog 2 (m + 2) ∧ Nat.clog 2 r < Nat.clog 2 (m + 2) := by
      have h := clog_halves_lt m
      refine ⟨(m + 2) / 2, m + 2 - (m + 2) / 2, by omega, by omega, by omega, ?_, ?_⟩
      · rw [show (m + 2) / 2 = (m + 2) / 2 - 1 + 1 by omega]; exact h.1
      · rw [show m + 2 - (m + 2) / 2 = m + 2 - (m + 2) / 2 - 1 + 1 by omega]; exact h.2
    rw [← hlr] at hcl hcr ⊢
    have h := ((ih l (by omega)).par (ih r (by omega))).seq softplusLimit_mul (by fun_prop)
    have e : (fun (x : Fin (l + r) → ℝ) (_ : Fin 1) => ∏ i, x i) = fun x _ =>
        Fin.append (fun _ : Fin 1 => ∏ i, x (Fin.castAdd r i))
          (fun _ : Fin 1 => ∏ i, x (Fin.natAdd l i)) 0 *
        Fin.append (fun _ : Fin 1 => ∏ i, x (Fin.castAdd r i))
          (fun _ : Fin 1 => ∏ i, x (Fin.natAdd l i)) 1 := by
      funext x _
      rw [Fin.prod_univ_add]
      rfl
    rw [e]
    exact h.mono (by omega) (by omega)

/-! ### Circuits -/

namespace ArithCircuit

/-- The largest number of layers of binary products on a path. Sums do not count. -/
def mulDepth {K : Type} : {a b : ℕ} → ArithCircuit K a b → ℕ
  | _, _, .identity => 0
  | _, _, .wsum _ => 0
  | a, _, .prod => Nat.clog 2 a
  | _, _, .seq c₁ c₂ => c₁.mulDepth + c₂.mulDepth
  | _, _, .par c₁ c₂ => max c₁.mulDepth c₂.mulDepth
  | _, _, .concat c₁ c₂ => max c₁.mulDepth c₂.mulDepth

@[simp] lemma castCircuit_mulDepth {K : Type} {a a' b b' : ℕ} (ha : a = a') (hb : b = b')
    (c : ArithCircuit K a b) : (castCircuit ha hb c).mulDepth = c.mulDepth := by
  subst ha; subst hb; rfl

lemma continuous_eval {a b : ℕ} (c : ArithCircuit ℝ a b) : Continuous c.eval := by
  induction c with
  | identity => exact continuous_id
  | wsum W => exact continuous_pi fun j => by simp only [eval_wsum]; fun_prop
  | prod => exact continuous_pi fun _ => by simp only [eval_prod]; fun_prop
  | seq _ _ h₁ h₂ => exact h₂.comp h₁
  | par _ _ h₁ h₂ =>
    refine continuous_pi fun j => Fin.addCases (fun i => ?_) (fun i => ?_) j
    · simp only [eval_par, Fin.append_left]
      exact (continuous_apply i).comp (h₁.comp (by fun_prop))
    · simp only [eval_par, Fin.append_right]
      exact (continuous_apply i).comp (h₂.comp (by fun_prop))
  | concat _ _ h₁ h₂ =>
    refine continuous_pi fun j => Fin.addCases (fun i => ?_) (fun i => ?_) j
    · simp only [eval_concat, Fin.append_left]
      exact (continuous_apply i).comp h₁
    · simp only [eval_concat, Fin.append_right]
      exact (continuous_apply i).comp h₂

/-- **A real circuit is a limit of softplus networks whose depth counts its products alone.** -/
theorem softplusLimit_eval {a b : ℕ} (c : ArithCircuit ℝ a b) :
    SoftplusLimit c.eval c.mulDepth (16 * c.numEdges) := by
  induction c with
  | identity =>
    exact fun _ _ hδ => ⟨Layer.identity, trivial, le_rfl, le_rfl, fun x _ j => by simpa using hδ.le⟩
  | @wsum a b W =>
    classical
    have e : (wsum W).eval = (Layer.dense W 0).eval := by
      funext x j; simp
    rw [e]
    refine (SoftplusLimit.dense W 0).mono le_rfl ?_
    refine le_trans ?_ (Nat.le_mul_of_pos_left _ (by norm_num))
    rw [Layer.numEdges_dense]
    exact Finset.sum_le_sum fun j _ => Layer.rowEdges_le_card _ fun i hi => by simpa using hi
  | @prod a => exact (softplusLimit_prod a).mono le_rfl (Nat.sub_le _ _)
  | seq c₁ c₂ h₁ h₂ =>
    exact (h₁.seq h₂ c₂.continuous_eval).mono le_rfl (Nat.mul_add 16 _ _).ge
  | par c₁ c₂ h₁ h₂ => exact (h₁.par h₂).mono le_rfl (Nat.mul_add 16 _ _).ge
  | concat c₁ c₂ h₁ h₂ => exact (h₁.concat h₂).mono le_rfl (Nat.mul_add 16 _ _).ge

lemma stackCircuits_mulDepth_le {K : Type} {a D : ℕ} :
    {b : ℕ} → {f : Fin b → ArithCircuit K a 1} → (∀ j, (f j).mulDepth ≤ D) →
      (stackCircuits f).mulDepth ≤ D
  | 0, _, _ => Nat.zero_le _
  | _ + 1, _, h => max_le (stackCircuits_mulDepth_le fun j => h j.castSucc) (h (Fin.last _))

lemma complexMul2_mulDepth_le : complexMul2.mulDepth ≤ 1 := by
  have h : ∀ r s, (complexMulPair r s).mulDepth ≤ 1 := fun r s => by
    change 0 + Nat.clog 2 2 ≤ 1
    decide
  exact stackCircuits_mulDepth_le (f := fun idx : Fin (4 * 4) =>
    complexMulPair (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm idx).2) fun _ => h _ _

lemma complexProdTree_mulDepth_le (k : ℕ) :
    (complexProdTree k).mulDepth ≤ Nat.clog 2 (k + 1) := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero => rw [complexProdTree]; exact Nat.zero_le _
    | succ m =>
      rw [complexProdTree, castCircuit_mulDepth]
      have hd := clog_halves_lt m
      have h1 := ih ((m + 2) / 2 - 1) (by omega)
      have h2 := ih (m + 2 - (m + 2) / 2 - 1) (by omega)
      have h3 := complexMul2_mulDepth_le
      change max (complexProdTree ((m + 2) / 2 - 1)).mulDepth
        (complexProdTree (m + 2 - (m + 2) / 2 - 1)).mulDepth + complexMul2.mulDepth ≤
          Nat.clog 2 (m + 2)
      omega

lemma splitComplex_mulDepth_le {a b : ℕ} (c : ArithCircuit ℂ a b) :
    c.splitComplex.mulDepth ≤ c.mulDepth := by
  induction c with
  | identity => exact le_rfl
  | wsum => exact le_rfl
  | @prod a =>
    cases a with
    | zero => exact le_rfl
    | succ k => exact complexProdTree_mulDepth_le k
  | seq _ _ h₁ h₂ => exact add_le_add h₁ h₂
  | par _ _ h₁ h₂ => rw [splitComplex, castCircuit_mulDepth]; exact max_le_max h₁ h₂
  | concat _ _ h₁ h₂ => rw [splitComplex, castCircuit_mulDepth]; exact max_le_max h₁ h₂

end ArithCircuit

/-! ### Readout of the logarithm and the phase -/

/-- Interpolation of the logarithm on the grid `f exp (k η)`. -/
private lemma sum_ramp_grid {f η t : ℝ} (hf : 0 < f) (hη : 0 < η) (ht : f ≤ t) (K : ℕ) :
    |∑ k ∈ Finset.range K, η * ramp ((t - f * Real.exp (k * η)) /
        (f * Real.exp ((k + 1) * η) - f * Real.exp (k * η))) - min (Real.log (t / f)) (K * η)| ≤ η ∧
      (f * Real.exp (K * η) ≤ t → ∑ k ∈ Finset.range K, η * ramp ((t - f * Real.exp (k * η)) /
        (f * Real.exp ((k + 1) * η) - f * Real.exp (k * η))) = K * η) := by
  have hl : 0 ≤ Real.log (t / f) := Real.log_nonneg ((one_le_div hf).2 ht)
  have hiff : ∀ y : ℝ, f * Real.exp y ≤ t ↔ y ≤ Real.log (t / f) := fun y => by
    rw [Real.le_log_iff_exp_le (div_pos (hf.trans_le ht) hf), le_div_iff₀ hf, mul_comm]
  induction K with
  | zero => simp [hl, hη.le]
  | succ K ih =>
    obtain ⟨h1, h2⟩ := ih
    have hgap : 0 < f * Real.exp ((K + 1) * η) - f * Real.exp (K * η) :=
      sub_pos.2 (mul_lt_mul_of_pos_left (Real.exp_lt_exp.2 (by linarith)) hf)
    rw [Finset.sum_range_succ]
    push_cast
    rcases lt_or_ge t (f * Real.exp (K * η)) with h | h
    · have h3 : Real.log (t / f) < K * η := not_le.1 fun h' => h.not_ge ((hiff _).2 h')
      rw [ramp_eq_zero_of_le_zero (div_nonpos_of_nonpos_of_nonneg (by linarith) hgap.le), mul_zero,
        add_zero]
      refine ⟨?_, fun h' => absurd ((hiff _).1 h') (by linarith)⟩
      rw [min_eq_left h3.le] at h1
      rwa [min_eq_left (by linarith)]
    · have h3 := (hiff _).1 h
      rw [h2 h]
      refine ⟨?_, fun h' => ?_⟩
      · have r0 : 0 ≤ ramp ((t - f * Real.exp (K * η)) /
            (f * Real.exp ((K + 1) * η) - f * Real.exp (K * η))) := by
          rw [ramp_eq_min_max]; positivity
        have r1 : ramp ((t - f * Real.exp (K * η)) /
            (f * Real.exp ((K + 1) * η) - f * Real.exp (K * η))) ≤ 1 := by
          rw [ramp_eq_min_max]; exact min_le_left _ _
        have m1 : K * η ≤ min (Real.log (t / f)) ((K + 1) * η) := le_min h3 (by linarith)
        have m2 : min (Real.log (t / f)) ((K + 1) * η) ≤ (K + 1) * η := min_le_right _ _
        rw [abs_le]
        constructor <;> nlinarith
      · rw [ramp_eq_one_of_one_le ((one_le_div hgap).2 (by linarith))]
        ring

/-- One ramp of the grid as a layer. -/
private noncomputable def rampLayer (α β : ℝ) : Layer 1 1 :=
  Layer.dense (fun _ _ => α) ![β, β - 1] ⨟ Layer.relu ⨟ Layer.dense (fun _ => ![1, -1]) 0

private lemma rampLayer_eval (α β : ℝ) (x : Fin 1 → ℝ) :
    (rampLayer α β).eval x 0 = ramp (α * x 0 + β) := by
  simp only [rampLayer, Layer.relu, Layer.eval_seq, Layer.eval_dense, Layer.eval_act,
    Fin.sum_univ_two, Fin.sum_univ_one, Matrix.cons_val, Pi.zero_apply, add_zero, one_mul, neg_mul]
  rw [ramp, ← add_sub_assoc]
  ring

private lemma rampLayer_numEdges_le (α β : ℝ) : (rampLayer α β).numEdges ≤ 6 := by
  have h1 := Layer.numEdges_dense_le (fun (_ : Fin 2) (_ : Fin 1) => α) ![β, β - 1]
  have h2 := Layer.numEdges_dense_le (fun _ : Fin 1 => ![(1 : ℝ), -1]) 0
  exact add_le_add (add_le_add h1 le_rfl) h2

private lemma stackOutputs_isReLUOrSoftplus {a : ℕ} :
    {b : ℕ} → {f : Fin b → Layer a 1} → (∀ j, (f j).IsReLUOrSoftplus) →
      (stackOutputs f).IsReLUOrSoftplus
  | 0, _, _ => trivial
  | _ + 1, _, h => ⟨stackOutputs_isReLUOrSoftplus fun j => h j.castSucc, h (Fin.last _)⟩

/-- The ramps of the grid `f exp (k η)`, `k < K`, for the input `s t`. -/
private noncomputable def gridLayer (s f η : ℝ) (K : ℕ) : Layer 1 K :=
  stackOutputs fun k : Fin K =>
    rampLayer (s / (f * Real.exp ((k + 1) * η) - f * Real.exp (k * η)))
      (-(f * Real.exp (k * η)) / (f * Real.exp ((k + 1) * η) - f * Real.exp (k * η)))

private lemma gridLayer_eval (s f η : ℝ) (K : ℕ) (x : Fin 1 → ℝ) (k : Fin K) :
    (gridLayer s f η K).eval x k = ramp ((s * x 0 - f * Real.exp (k * η)) /
      (f * Real.exp ((k + 1) * η) - f * Real.exp (k * η))) := by
  rw [gridLayer, stackOutputs_eval, rampLayer_eval]
  congr 1
  ring

private lemma gridLayer_numEdges_le (s f η : ℝ) (K : ℕ) : (gridLayer s f η K).numEdges ≤ 6 * K := by
  rw [gridLayer, stackOutputs_numEdges]
  refine (Finset.sum_le_card_nsmul _ _ 6 fun k _ => rampLayer_numEdges_le _ _).trans ?_
  simp [mul_comm]

/-- A ReLU network with one hidden layer for `t ↦ log |t|`. -/
noncomputable def logAbsNet (f η : ℝ) (K : ℕ) : Layer 1 1 :=
  Layer.concat (gridLayer 1 f η K) (gridLayer (-1) f η K) ⨟
    Layer.dense (fun _ _ => η) fun _ => Real.log f

private lemma logAbsNet_isReLUOrSoftplus (f η : ℝ) (K : ℕ) :
    (logAbsNet f η K).IsReLUOrSoftplus :=
  ⟨⟨stackOutputs_isReLUOrSoftplus fun _ => ⟨⟨trivial, .inl rfl⟩, trivial⟩,
    stackOutputs_isReLUOrSoftplus fun _ => ⟨⟨trivial, .inl rfl⟩, trivial⟩⟩, trivial⟩

private lemma logAbsNet_depth_le (f η : ℝ) (K : ℕ) : (logAbsNet f η K).depth ≤ 1 :=
  max_le (stackOutputs_depth_le fun _ => le_rfl) (stackOutputs_depth_le fun _ => le_rfl)

private lemma logAbsNet_numEdges_le (f η : ℝ) (K : ℕ) : (logAbsNet f η K).numEdges ≤ 14 * K := by
  have h1 := gridLayer_numEdges_le 1 f η K
  have h2 := gridLayer_numEdges_le (-1) f η K
  have h3 := Layer.numEdges_dense_le (fun (_ : Fin 1) (_ : Fin (K + K)) => η) fun _ => Real.log f
  simp only [logAbsNet, Layer.numEdges_seq, Layer.numEdges_concat]
  omega

theorem logAbsNet_approx {f B η : ℝ} (hf : 0 < f) (hη : 0 < η) {K : ℕ}
    (hK : Real.log (B / f) ≤ K * η) {x : Fin 1 → ℝ} (h1 : f ≤ |x 0|) (h2 : |x 0| ≤ B) :
    |(logAbsNet f η K).eval x 0 - Real.log (|x 0|)| ≤ η := by
  have heval : (logAbsNet f η K).eval x 0 =
      ∑ k ∈ Finset.range K, η * ramp ((1 * x 0 - f * Real.exp (k * η)) /
        (f * Real.exp ((k + 1) * η) - f * Real.exp (k * η))) +
      ∑ k ∈ Finset.range K, η * ramp ((-1 * x 0 - f * Real.exp (k * η)) /
        (f * Real.exp ((k + 1) * η) - f * Real.exp (k * η))) + Real.log f := by
    simp only [logAbsNet, Layer.eval_seq, Layer.eval_dense, Layer.eval_concat, Fin.sum_univ_add,
      Fin.append_left, Fin.append_right, gridLayer_eval, Finset.sum_range]
  have hzero : ∀ t : ℝ, t ≤ 0 → ∑ k ∈ Finset.range K, η * ramp ((t - f * Real.exp (k * η)) /
      (f * Real.exp ((k + 1) * η) - f * Real.exp (k * η))) = 0 := fun t ht => by
    refine Finset.sum_eq_zero fun k _ => ?_
    have hgap : 0 < f * Real.exp ((k + 1) * η) - f * Real.exp (k * η) :=
      sub_pos.2 (mul_lt_mul_of_pos_left (Real.exp_lt_exp.2 (by linarith)) hf)
    have hpos : 0 < f * Real.exp (k * η) := by positivity
    rw [ramp_eq_zero_of_le_zero (div_nonpos_of_nonpos_of_nonneg (by linarith) hgap.le), mul_zero]
  have hsum := (sum_ramp_grid hf hη h1 K).1
  have hlog : Real.log (|x 0| / f) ≤ K * η :=
    (Real.log_le_log (div_pos (hf.trans_le h1) hf) (div_le_div_of_nonneg_right h2 hf.le)).trans hK
  rw [min_eq_left hlog, Real.log_div (hf.trans_le h1).ne' hf.ne'] at hsum
  rw [heval]
  rcases le_total 0 (x 0) with h | h
  · rw [hzero (-1 * x 0) (by linarith), one_mul]
    rw [abs_of_nonneg h] at hsum ⊢
    convert hsum using 2
    ring
  · rw [hzero (1 * x 0) (by linarith), neg_one_mul]
    rw [abs_of_nonpos h] at hsum ⊢
    convert hsum using 2
    ring

/-- Logarithms and signs of the real and the imaginary part of `decodeQuad u`. -/
noncomputable def linearStage (f η : ℝ) (K : ℕ) : Layer 4 4 :=
  Layer.dense ![![1, -1, 0, 0], ![0, 0, 1, -1]] 0 ⨟
    Layer.concat (Layer.par (logAbsNet f η K) (logAbsNet f η K))
      (Layer.par (heavisideLayer f) (heavisideLayer f))

private lemma linearStage_eval (f η : ℝ) (K : ℕ) (u : Fin 4 → ℝ) :
    (linearStage f η K).eval u = ![(logAbsNet f η K).eval (fun _ => u 0 - u 1) 0,
      (logAbsNet f η K).eval (fun _ => u 2 - u 3) 0, heavisideApprox f (u 0 - u 1),
      heavisideApprox f (u 2 - u 3)] := by
  have h : (Layer.dense ![![1, -1, 0, 0], ![0, 0, 1, -1]] 0).eval u =
      Fin.append (fun _ : Fin 1 => u 0 - u 1) (fun _ : Fin 1 => u 2 - u 3) := by
    funext i
    fin_cases i
    · simp only [Layer.eval_dense, Fin.sum_univ_four, Pi.zero_apply, add_zero]
      change 1 * u 0 + -1 * u 1 + 0 * u 2 + 0 * u 3 = u 0 - u 1
      ring
    · simp only [Layer.eval_dense, Fin.sum_univ_four, Pi.zero_apply, add_zero]
      change 0 * u 0 + 0 * u 1 + 1 * u 2 + -1 * u 3 = u 2 - u 3
      ring
  rw [linearStage, Layer.eval_seq, h, Layer.eval_concat, Layer.eval_par_append,
    Layer.eval_par_append]
  funext i
  match i with
  | ⟨0, _⟩ => rfl
  | ⟨1, _⟩ => rfl
  | ⟨2, _⟩ => exact heavisideLayer_eval _ _
  | ⟨3, _⟩ => exact heavisideLayer_eval _ _

/-- **Readout from the linear domain.** It maps the four parts of a complex number `z` to
approximations of `log ‖z‖` and `arg z`, for `f ≤ |z.re|, |z.im| ≤ B`. -/
noncomputable def linearReadout (f B ε : ℝ) : Layer 4 2 :=
  linearStage f (ε / 6) ⌈Real.log (B / f) / (ε / 6)⌉₊ ⨟ logPolarTower ε

lemma linearReadout_isReLUOrSoftplus (f B ε : ℝ) : (linearReadout f B ε).IsReLUOrSoftplus :=
  ⟨⟨trivial, ⟨logAbsNet_isReLUOrSoftplus _ _ _, logAbsNet_isReLUOrSoftplus _ _ _⟩,
    (heavisideLayer_isReLU _).isReLUOrSoftplus, (heavisideLayer_isReLU _).isReLUOrSoftplus⟩,
    readoutModulusTower_isSoftplus.isReLUOrSoftplus,
    (readoutPhaseTower_isReLU _).isReLUOrSoftplus⟩

lemma linearReadout_depth_le (f B ε : ℝ) : (linearReadout f B ε).depth ≤ 4 := by
  have h1 := logAbsNet_depth_le f (ε / 6) ⌈Real.log (B / f) / (ε / 6)⌉₊
  have h2 := heavisideLayer_depth f
  have h3 := readoutPhaseTower_depth (ε / 6)
  have h4 := readoutModulusTower_depth
  change 0 + max (max (logAbsNet f (ε / 6) _).depth (logAbsNet f (ε / 6) _).depth)
    (max (heavisideLayer f).depth (heavisideLayer f).depth) +
      max readoutModulusTower.depth (readoutPhaseTower (ε / 6)).depth ≤ 4
  omega

lemma linearReadout_numEdges_le (f B ε : ℝ) : (linearReadout f B ε).numEdges ≤
    28 * ⌈Real.log (B / f) / (ε / 6)⌉₊ + 8 * ⌈Real.log (24 / ε) / √(ε / 6)⌉₊ + 140 := by
  have h1 := logAbsNet_numEdges_le f (ε / 6) ⌈Real.log (B / f) / (ε / 6)⌉₊
  have h2 : (heavisideLayer f).numEdges ≤ 6 := by
    have h1 := Layer.numEdges_dense_le (fun (_ : Fin 2) (_ : Fin 1) => 1 / (2 * f))
      ![1 / 2, -(1 / 2)]
    have h2 := Layer.numEdges_dense_le (fun _ : Fin 1 => ![(1 : ℝ), -1]) 0
    exact add_le_add (add_le_add h1 le_rfl) h2
  have h3 : (logPolarTower ε).numEdges ≤ 8 * ⌈Real.log (24 / ε) / √(ε / 6)⌉₊ + 120 := by
    refine (Layer.IsReLUOrSoftplus.numEdges_le (l := logPolarTower ε)
      ⟨readoutModulusTower_isSoftplus.isReLUOrSoftplus,
        (readoutPhaseTower_isReLU _).isReLUOrSoftplus⟩).trans ?_
    have hN : (logPolarTower ε).numNeurons = 1 + (readoutPhaseTower (ε / 6)).numNeurons := rfl
    have hP := logPolarTower_numParams ε
    rw [hN, hP, readoutPhaseTower_numNeurons, show (4 : ℝ) / (ε / 6) = 24 / ε by ring]
    omega
  have h4 := Layer.numEdges_dense_le ![![(1 : ℝ), -1, 0, 0], ![0, 0, 1, -1]] 0
  simp only [linearReadout, linearStage, Layer.numEdges_seq, Layer.numEdges_concat,
    Layer.numEdges_par]
  omega

theorem linearReadout_approx {f B ε : ℝ} (hf : 0 < f) (hε : 0 < ε) (hε1 : ε ≤ 1) {u : Fin 4 → ℝ}
    (hre : f ≤ |(decodeQuad u).re| ∧ |(decodeQuad u).re| ≤ B)
    (him : f ≤ |(decodeQuad u).im| ∧ |(decodeQuad u).im| ≤ B) :
    ‖((linearReadout f B ε).eval u 0 : ℂ) + Complex.I * ((linearReadout f B ε).eval u 1 : ℂ) -
      Complex.log (decodeQuad u)‖ ≤ ε := by
  have hK : Real.log (B / f) ≤ ⌈Real.log (B / f) / (ε / 6)⌉₊ * (ε / 6) :=
    (div_le_iff₀ (by positivity)).1 (Nat.le_ceil _)
  have hne : ∀ x : ℝ, f ≤ |x| → x ≠ 0 := fun x h h0 => by
    rw [h0, abs_zero] at h; exact h.not_gt hf
  have hbit : ∀ x : ℝ, f ≤ |x| → heavisideApprox f x = if 0 < x then 1 else 0 := fun x h => by
    split_ifs with h0
    · exact heavisideApprox_eq_one hf (by rwa [abs_of_pos h0] at h)
    · rw [abs_of_nonpos (not_lt.1 h0)] at h
      exact heavisideApprox_eq_zero hf (by linarith)
  rw [linearReadout, Layer.eval_seq, linearStage_eval, complex_log_eq_log_norm_add_I_arg]
  exact (logPolarTower_approx hε hε1 (hne _ hre.1) (hne _ him.1)
    (logAbsNet_approx hf (by positivity) hK (x := fun _ => u 0 - u 1) hre.1 hre.2)
    (logAbsNet_approx hf (by positivity) hK (x := fun _ => u 2 - u 3) him.1 him.2)
    (hbit _ hre.1) (hbit _ him.1)).2.2

/-! ### Complex circuits -/

/-- **A complex arithmetic circuit in the logarithmic domain, by a softplus network whose depth
counts the products alone.** Let the real and the imaginary part of the output have moduli in
`[f, B]` on the finite set `S`. There is a softplus network of depth `c.mulDepth + 4` that maps the
parts of the input to the logarithm of the output with error at most `ε`. The number of edges is
linear in the size of the circuit, in `log (B / f)`, and in `1 / ε`. -/
theorem complexAC_to_softplus_linear {a : ℕ} (c : ArithCircuit ℂ a 1) (S : Finset (Fin a → ℂ))
    {f B ε : ℝ} (hf : 0 < f) (hfB : f ≤ B) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hre : ∀ z ∈ S, f ≤ |(c.eval z 0).re| ∧ |(c.eval z 0).re| ≤ B)
    (him : ∀ z ∈ S, f ≤ |(c.eval z 0).im| ∧ |(c.eval z 0).im| ≤ B) :
    ∃ net : Layer (4 * a) 2, net.IsSoftplus ∧ net.depth ≤ c.mulDepth + 4 ∧
      (net.numEdges : ℝ) ≤ (16 * (80 * c.numEdges + c.numGates) : ℕ) +
        (1008 * Real.log (B / f) + 1680) / ε ∧
      ∀ z ∈ S, ‖(net.eval (encodeComplex z) 0 : ℂ) +
        Complex.I * (net.eval (encodeComplex z) 1 : ℂ) - Complex.log (c.eval z 0)‖ ≤ ε := by
  classical
  set R := linearReadout f B (ε / 2) with hR
  have hRs := linearReadout_isReLUOrSoftplus f B (ε / 2)
  have hlim := (c.splitComplex.softplusLimit_eval).seq
    (g := fun x : Fin (4 * 1) → ℝ => R.eval x) (SoftplusLimit.of_layer hRs)
    (Layer.lipschitzWith_of_hasLip (Layer.hasLip_of_isReLUOrSoftplus hRs)).continuous
  obtain ⟨net, h1, h2, h3, h4⟩ := hlim (S.image encodeComplex) (ε / 4) (by positivity)
  refine ⟨net, h1, ?_, ?_, fun z hz => ?_⟩
  · exact h2.trans (add_le_add c.splitComplex_mulDepth_le (linearReadout_depth_le _ _ _))
  · have e1 := c.splitComplex_numEdges_le
    have e2 := linearReadout_numEdges_le f B (ε / 2)
    have e3 : net.numEdges ≤ 16 * (80 * c.numEdges + c.numGates) +
        3 * (28 * ⌈Real.log (B / f) / (ε / 2 / 6)⌉₊ +
          8 * ⌈Real.log (24 / (ε / 2)) / √(ε / 2 / 6)⌉₊ + 140) :=
      h3.trans (add_le_add (Nat.mul_le_mul_left _ e1) (Nat.mul_le_mul_left _ e2))
    have hl : 0 ≤ Real.log (B / f) := Real.log_nonneg ((one_le_div hf).2 hfB)
    have c1 : (⌈Real.log (B / f) / (ε / 2 / 6)⌉₊ : ℝ) ≤ 12 * Real.log (B / f) / ε + 1 := by
      refine (Nat.ceil_lt_add_one (by positivity)).le.trans_eq ?_
      field_simp
      ring
    have c2 : (⌈Real.log (24 / (ε / 2)) / √(ε / 2 / 6)⌉₊ : ℝ) ≤ 48 / ε + 1 := by
      have hx : 0 < 24 / (ε / 2) := by positivity
      have hlog : Real.log (24 / (ε / 2)) ≤ 2 * √(24 / (ε / 2)) := by
        have := Real.log_le_sub_one_of_pos (Real.sqrt_pos.2 hx)
        rw [Real.log_sqrt hx.le] at this
        linarith
      have hs : 2 * √(24 / (ε / 2)) = 48 / ε * √(ε / 2 / 6) := by
        have : 24 / (ε / 2) = (24 / ε) ^ 2 * (ε / 2 / 6) := by field_simp; ring
        rw [this, Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity)]
        ring
      have h0 : 0 ≤ Real.log (24 / (ε / 2)) :=
        Real.log_nonneg ((one_le_div (by positivity)).2 (by linarith))
      refine (Nat.ceil_lt_add_one (div_nonneg h0 (Real.sqrt_nonneg _))).le.trans ?_
      refine add_le_add_left ?_ 1
      rw [div_le_iff₀ (Real.sqrt_pos.2 (by positivity)), ← hs]
      exact hlog
    have e4 : (net.numEdges : ℝ) ≤ (16 * (80 * c.numEdges + c.numGates) : ℕ) +
        3 * (28 * (⌈Real.log (B / f) / (ε / 2 / 6)⌉₊ : ℝ) +
          8 * (⌈Real.log (24 / (ε / 2)) / √(ε / 2 / 6)⌉₊ : ℝ) + 140) := by exact_mod_cast e3
    have hinv : 1 ≤ 1 / ε := (one_le_div hε).2 hε1
    have e5 : (1008 * Real.log (B / f) + 1680) / ε =
        84 * (12 * Real.log (B / f) / ε) + 24 * (48 / ε) + 528 * (1 / ε) := by ring
    rw [e5]
    linarith
  · have hdec : c.eval z 0 = decodeQuad (c.splitComplex.eval (encodeComplex z)) := by
      have h := congrFun (c.splitComplex_eval (encodeComplex z)) 0
      rw [decodeComplex_encodeComplex] at h
      rw [← h]
      rfl
    have hr := hre z hz
    have hi := him z hz
    rw [hdec] at hr hi ⊢
    have k1 := linearReadout_approx hf (half_pos hε) (by linarith) hr hi
    have k2 := h4 _ (Finset.mem_image_of_mem _ hz)
    set g := net.eval (encodeComplex z)
    set r := R.eval (c.splitComplex.eval (encodeComplex z))
    have k3 : ‖((g 0 : ℂ) + Complex.I * (g 1 : ℂ)) - ((r 0 : ℂ) + Complex.I * (r 1 : ℂ))‖ ≤
        ε / 2 := by
      have e : ((g 0 : ℂ) + Complex.I * (g 1 : ℂ)) - ((r 0 : ℂ) + Complex.I * (r 1 : ℂ)) =
          ((g 0 - r 0 : ℝ) : ℂ) + Complex.I * ((g 1 - r 1 : ℝ) : ℂ) := by push_cast; ring
      rw [e]
      refine (norm_add_le _ _).trans ?_
      rw [norm_mul, Complex.norm_I, one_mul, Complex.norm_real, Complex.norm_real,
        Real.norm_eq_abs, Real.norm_eq_abs]
      linarith [k2 0, k2 1]
    exact (norm_sub_le_norm_sub_add_norm_sub _ ((r 0 : ℂ) + Complex.I * (r 1 : ℂ)) _).trans
      ((add_le_add k3 k1).trans_eq (add_halves ε))

/-! ### Matrix product states -/

private lemma pairProdLayer_mulDepth_le (n : ℕ) : (pairProdLayer n).mulDepth ≤ 1 := by
  induction n with
  | zero => exact Nat.zero_le _
  | succ n ih =>
    rw [pairProdLayer, ArithCircuit.castCircuit_mulDepth]
    exact max_le ih (by change Nat.clog 2 2 ≤ 1; decide)

private lemma matChainParCircuit_mulDepth_le {χ d : ℕ} (k : ℕ)
    (A : Fin (k + 1) → Fin d → Matrix (Fin χ) (Fin χ) ℂ) :
    (matChainParCircuit k A).mulDepth ≤ Nat.clog 2 (k + 1) := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero =>
      rw [matChainParCircuit, ArithCircuit.castCircuit_mulDepth]
      exact Nat.zero_le _
    | succ m =>
      rw [matChainParCircuit, ArithCircuit.castCircuit_mulDepth]
      have hd := clog_halves_lt m
      have h1 := fun A => ih ((m + 2) / 2 - 1) (by omega) A
      have h2 := fun A => ih (m + 2 - (m + 2) / 2 - 1) (by omega) A
      have h3 : (matMatMulCircuit χ).mulDepth ≤ 1 := by
        change 0 + (pairProdLayer (χ * χ * χ)).mulDepth + 0 ≤ 1
        have := pairProdLayer_mulDepth_le (χ * χ * χ)
        omega
      refine (add_le_add (max_le ((h1 _).trans (Nat.le_sub_one_of_lt hd.1))
        ((h2 _).trans (Nat.le_sub_one_of_lt hd.2))) h3).trans ?_
      change Nat.clog 2 (m + 2) - 1 + 1 ≤ Nat.clog 2 (m + 2)
      omega

/-- The parallel contraction of a matrix product state has `⌈log₂ N⌉` layers of products. -/
lemma mpsParCircuit_mulDepth_le {N χ d : ℕ} (hN : 1 ≤ N) (mps : OpenMPS N χ d) :
    (mpsParCircuit hN mps).mulDepth ≤ Nat.clog 2 N := by
  change (ArithCircuit.castCircuit _ rfl _).mulDepth + 0 + 0 ≤ _
  rw [ArithCircuit.castCircuit_mulDepth]
  have h := matChainParCircuit_mulDepth_le (N - 1)
    (fun i : Fin (N - 1 + 1) => mps.tensors (Fin.cast (Nat.sub_add_cancel hN) i))
  have hclog : Nat.clog 2 (N - 1 + 1) = Nat.clog 2 N :=
    congrArg (Nat.clog 2) (Nat.sub_add_cancel hN)
  omega

/-- **Matrix product states in logarithmic depth.** An open-boundary matrix product state on `N`
sites whose amplitudes have real and imaginary parts with moduli in `[f, B]` is given by a softplus
network of depth `⌈log₂ N⌉ + 4`, for every bond dimension and every accuracy. -/
theorem mps_softplus_linear {N χ d : ℕ} (hN : 1 ≤ N) (hχ : 1 ≤ χ) (hd : 1 ≤ d) (mps : OpenMPS N χ d)
    {f B ε : ℝ} (hf : 0 < f) (hfB : f ≤ B) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hre : ∀ v, f ≤ |(mps.eval v).re| ∧ |(mps.eval v).re| ≤ B)
    (him : ∀ v, f ≤ |(mps.eval v).im| ∧ |(mps.eval v).im| ≤ B) :
    ∃ net : Layer (4 * (N * d)) 2, net.IsSoftplus ∧ net.depth ≤ Nat.clog 2 N + 4 ∧
      (net.numEdges : ℝ) ≤ (N * (1280 * d + 6464 * χ) * χ ^ 2 : ℕ) +
        (1008 * Real.log (B / f) + 1680) / ε ∧
      (∀ v, ‖(net.eval (encodeComplex (mpsOneHot v)) 0 : ℂ) +
        Complex.I * (net.eval (encodeComplex (mpsOneHot v)) 1 : ℂ) -
          Complex.log (mps.eval v)‖ ≤ ε) ∧
      1 - ε ^ 2 ≤ fidelity mps.eval fun v => Complex.exp
        ((net.eval (encodeComplex (mpsOneHot v)) 0 : ℂ) +
          Complex.I * (net.eval (encodeComplex (mpsOneHot v)) 1 : ℂ)) := by
  classical
  have : Nonempty (Fin N → Fin d) := ⟨fun _ => ⟨0, hd⟩⟩
  obtain ⟨net, h1, h2, h3, h4⟩ := complexAC_to_softplus_linear (mpsParCircuit hN mps)
    (Finset.univ.image mpsOneHot) hf hfB hε hε1
    (fun z hz => by
      obtain ⟨v, -, rfl⟩ := Finset.mem_image.1 hz
      rw [mpsParCircuit_eval]; exact hre v)
    (fun z hz => by
      obtain ⟨v, -, rfl⟩ := Finset.mem_image.1 hz
      rw [mpsParCircuit_eval]; exact him v)
  have h5 : ∀ v, ‖(net.eval (encodeComplex (mpsOneHot v)) 0 : ℂ) +
      Complex.I * (net.eval (encodeComplex (mpsOneHot v)) 1 : ℂ) - Complex.log (mps.eval v)‖ ≤ ε :=
    fun v => by
      have := h4 _ (Finset.mem_image_of_mem mpsOneHot (Finset.mem_univ v))
      rwa [mpsParCircuit_eval] at this
  refine ⟨net, h1, h2.trans (Nat.add_le_add_right (mpsParCircuit_mulDepth_le hN mps) 4), ?_, h5, ?_⟩
  · refine h3.trans (add_le_add_left (Nat.cast_le.2 ?_) _)
    have e1 := mpsParCircuit_numEdges_le hN hχ mps
    have e2 := mpsParCircuit_numGates_le hN hχ mps
    calc _ ≤ 16 * (80 * (N * (d + 5 * χ) * χ ^ 2) + 4 * N * χ ^ 3) := by gcongr
      _ = _ := by ring
  · have h0 : (fun v => Complex.exp (Complex.log (mps.eval v))) = mps.eval := funext fun v =>
      Complex.exp_log fun h => by
        have := (hre v).1
        rw [h, Complex.zero_re, abs_zero] at this
        exact this.not_gt hf
    simpa only [h0] using exp_log_inf_norm_fidelity_ge hε.le h5

end RigorousNN.NTC
