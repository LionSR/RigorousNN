import RigorousNN.FNN.UATVariants
import RigorousNN.FNN.Euclidean
import Mathlib.Analysis.LocallyConvex.Separation
import Mathlib.Analysis.InnerProductSpace.Dual
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Barron's approximation theorem

Theorem 1 of Barron, *Universal approximation bounds for superpositions of a sigmoidal function*
(IEEE Trans. Inform. Theory 39, 1993). Let `f` be a real function on the ball of radius `r` with
`f(x) - f(0) = ∫ (e^{i⟨ω,x⟩} - 1) F̃(dω)` and `∫ |ω| |F̃|(dω) ≤ C`. For every sigmoidal
function `φ`, every probability measure `μ` on the ball, and every `n ≥ 1` there is a network with
one hidden layer of `n` units and activation `φ` whose squared error in `L²(μ)` is at most `(2 r C)² / n`.

The proof writes `f - f(0)` as an integral of indicators of half-spaces of total mass at most
`2 r C`. By separation it lies in the closed convex hull of the multiples `± 2 r C 𝟙[⟨a,x⟩ ≥ t]`
in `L²(μ)`. Maurey's sampling argument gives `n` half-spaces, and `φ(s (⟨a,x⟩ - t) + √s)` tends to
the indicator at every point as `s → ∞`.
-/

open MeasureTheory Filter Topology Set
open scoped ENNReal BigOperators

namespace RigorousNN
namespace FNN

open NN
open scoped RigorousNN.NN.Layer

/-- The indicator of `[0, ∞)`. -/
private noncomputable def heaviside (t : ℝ) : ℝ := if 0 ≤ t then 1 else 0

private lemma measurable_heaviside : Measurable heaviside :=
  Measurable.ite measurableSet_Ici measurable_const measurable_const

private lemma abs_heaviside_le (t : ℝ) : |heaviside t| ≤ 1 := by
  unfold heaviside; split_ifs <;> simp

section Ridge

/-- A wave on `[-A, A]` that vanishes at `0` is an integral of indicators of half-lines. -/
private lemma wave_eq_integral (h : ℂ) {A z : ℝ} (hz : |z| ≤ A) :
    ((Complex.exp (Complex.I * z) - 1) * h).re =
      ∫ t in (0 : ℝ)..A, ((Complex.I * Complex.exp (Complex.I * t) * h).re * heaviside (z - t) +
        (-Complex.I * Complex.exp (-Complex.I * t) * h).re * heaviside (-z - t)) := by
  have hA : 0 ≤ A := (abs_nonneg z).trans hz
  -- the primitive of each of the two waves
  have prim : ∀ (c : ℂ) (y : ℝ), ∫ t in (0 : ℝ)..y, (c * Complex.exp (c * t) * h).re =
      ((Complex.exp (c * y) - 1) * h).re := by
    intro c y
    have hd : ∀ t ∈ uIcc 0 y, HasDerivAt (fun t : ℝ => ((Complex.exp (c * t) - 1) * h).re)
        ((c * Complex.exp (c * t) * h).re) t := by
      intro t _
      have h1 : HasDerivAt (fun t : ℝ => c * (t : ℂ)) c t := by
        simpa using (Complex.ofRealCLM.hasDerivAt (x := t)).const_mul c
      have h2 := ((h1.cexp.sub_const 1).mul_const h)
      have h3 := Complex.reCLM.hasFDerivAt.comp_hasDerivAt t h2
      refine h3.congr_deriv ?_
      simp [mul_comm]
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd
      (Continuous.intervalIntegrable (by fun_prop) _ _)]
    simp
  -- integrating against the indicator cuts the range of integration
  have cut : ∀ (k : ℝ → ℝ), Continuous k → ∀ y : ℝ, |y| ≤ A →
      (IntervalIntegrable (fun t => k t * heaviside (y - t)) volume 0 A) ∧
      ∫ t in (0 : ℝ)..A, k t * heaviside (y - t) = ∫ t in (0 : ℝ)..(max y 0), k t := by
    intro k hk y hy
    have hy0 : (0 : ℝ) ≤ max y 0 := le_max_right _ _
    have hyA : max y 0 ≤ A := max_le ((le_abs_self y).trans hy) hA
    have e1 : ∀ t ∈ Ioc 0 (max y 0), k t * heaviside (y - t) = k t := by
      intro t ht
      have : t ≤ y := by
        rcases le_max_iff.1 ht.2 with h | h
        · exact h
        · exact absurd ht.1 (not_lt.2 h)
      simp [heaviside, this]
    have e2 : ∀ t ∈ Ioc (max y 0) A, k t * heaviside (y - t) = 0 := by
      intro t ht
      have : ¬ t ≤ y := not_le.2 ((le_max_left _ _).trans_lt ht.1)
      simp [heaviside, this]
    have i1 : IntervalIntegrable (fun t => k t * heaviside (y - t)) volume 0 (max y 0) :=
      (hk.intervalIntegrable _ _).congr (by rw [uIoc_of_le hy0]; exact fun t ht => (e1 t ht).symm)
    have i2 : IntervalIntegrable (fun t => k t * heaviside (y - t)) volume (max y 0) A :=
      (intervalIntegrable_const (c := (0 : ℝ))).congr
        (by rw [uIoc_of_le hyA]; exact fun t ht => (e2 t ht).symm)
    refine ⟨i1.trans i2, ?_⟩
    rw [← intervalIntegral.integral_add_adjacent_intervals i1 i2,
      intervalIntegral.integral_of_le hy0, intervalIntegral.integral_of_le hyA,
      setIntegral_congr_fun measurableSet_Ioc e1, setIntegral_congr_fun measurableSet_Ioc e2,
      intervalIntegral.integral_of_le hy0]
    simp
  have c1 := cut (fun t => (Complex.I * Complex.exp (Complex.I * t) * h).re) (by fun_prop) z hz
  have c2 := cut (fun t => (-Complex.I * Complex.exp (-Complex.I * t) * h).re) (by fun_prop) (-z)
    (by rwa [abs_neg])
  rw [intervalIntegral.integral_add c1.1 c2.1, c1.2, c2.2, prim, prim]
  rcases le_total 0 z with h0 | h0
  · rw [max_eq_left h0, max_eq_right (by linarith)]; simp
  · rw [max_eq_right h0, max_eq_left (by linarith)]; simp

/-- If `g` has integral at most `β` in absolute value over every half-space with normal `± z`, then
its integral against a wave of `z` is at most `2 A ‖h‖ β`. -/
private lemma integral_wave_le {X : Type*} [MeasurableSpace X] {μ : Measure X} [SFinite μ]
    {g z : X → ℝ} (hg : Integrable g μ) (hz : Measurable z) {A β : ℝ} (hA : 0 ≤ A)
    (hzA : ∀ᵐ x ∂μ, |z x| ≤ A) (h : ℂ)
    (h₁ : ∀ t, |∫ x, g x * heaviside (z x - t) ∂μ| ≤ β)
    (h₂ : ∀ t, |∫ x, g x * heaviside (-z x - t) ∂μ| ≤ β) :
    |∫ x, g x * ((Complex.exp (Complex.I * z x) - 1) * h).re ∂μ| ≤ 2 * A * ‖h‖ * β := by
  set k₁ : ℝ → ℝ := fun t => (Complex.I * Complex.exp (Complex.I * t) * h).re with hk₁
  set k₂ : ℝ → ℝ := fun t => (-Complex.I * Complex.exp (-Complex.I * t) * h).re with hk₂
  have b₁ : ∀ t, |k₁ t| ≤ ‖h‖ := fun t => (Complex.abs_re_le_norm _).trans (by
    rw [norm_mul, norm_mul, Complex.norm_I, one_mul, mul_comm Complex.I,
      Complex.norm_exp_ofReal_mul_I, one_mul])
  have b₂ : ∀ t, |k₂ t| ≤ ‖h‖ := fun t => (Complex.abs_re_le_norm _).trans (by
    have : -Complex.I * (t : ℂ) = ((-t : ℝ) : ℂ) * Complex.I := by push_cast; ring
    rw [norm_mul, norm_mul, norm_neg, Complex.norm_I, one_mul, this,
      Complex.norm_exp_ofReal_mul_I, one_mul])
  have m₁ : Measurable k₁ := (by fun_prop : Continuous k₁).measurable
  have m₂ : Measurable k₂ := (by fun_prop : Continuous k₂).measurable
  have hle : ∀ (k : ℝ → ℝ), (∀ t, |k t| ≤ ‖h‖) → ∀ t y, |k t * heaviside y| ≤ ‖h‖ := by
    intro k hk t y
    rw [abs_mul]
    exact (mul_le_mul (hk t) (abs_heaviside_le y) (abs_nonneg _) (norm_nonneg _)).trans
      (mul_one _).le
  have hint : ∀ y : X → ℝ, Measurable y → Integrable (fun x => g x * heaviside (y x)) μ :=
    fun y hy => hg.mul_bdd (c := 1) (measurable_heaviside.comp hy).aestronglyMeasurable
      (ae_of_all _ fun x => abs_heaviside_le _)
  have step₁ : ∫ x, g x * ((Complex.exp (Complex.I * z x) - 1) * h).re ∂μ =
      ∫ x, (∫ t in Ioc 0 A,
        g x * (k₁ t * heaviside (z x - t) + k₂ t * heaviside (-z x - t))) ∂μ := by
    refine integral_congr_ae (hzA.mono fun x hx => ?_)
    dsimp only
    rw [wave_eq_integral h hx, intervalIntegral.integral_of_le hA, integral_const_mul]
  have hprod : Integrable (Function.uncurry fun x t =>
      g x * (k₁ t * heaviside (z x - t) + k₂ t * heaviside (-z x - t)))
      (μ.prod (volume.restrict (Ioc 0 A))) := by
    refine (hg.comp_fst (volume.restrict (Ioc 0 A))).mul_bdd (c := ‖h‖ + ‖h‖) ?_ ?_
    · have hh := measurable_heaviside
      exact (by fun_prop : Measurable fun p : X × ℝ =>
        k₁ p.2 * heaviside (z p.1 - p.2) + k₂ p.2 * heaviside (-z p.1 - p.2)).aestronglyMeasurable
    · exact ae_of_all _ fun p => (abs_add_le _ _).trans
        (add_le_add (hle k₁ b₁ _ _) (hle k₂ b₂ _ _))
  rw [step₁, integral_integral_swap hprod, ← intervalIntegral.integral_of_le hA]
  have hβ : 0 ≤ β := (abs_nonneg _).trans (h₁ 0)
  have key : ∀ t ∈ uIoc 0 A,
      ‖∫ x, g x * (k₁ t * heaviside (z x - t) + k₂ t * heaviside (-z x - t)) ∂μ‖ ≤
        2 * ‖h‖ * β := by
    intro t _
    have e : (fun x => g x * (k₁ t * heaviside (z x - t) + k₂ t * heaviside (-z x - t))) =
        fun x => k₁ t * (g x * heaviside (z x - t)) + k₂ t * (g x * heaviside (-z x - t)) := by
      funext x; ring
    rw [e, integral_add ((hint (fun x => z x - t) (hz.sub_const t)).const_mul _)
      ((hint (fun x => -z x - t) (hz.neg.sub_const t)).const_mul _),
      integral_const_mul, integral_const_mul]
    refine (norm_add_le _ _).trans ?_
    rw [norm_mul, norm_mul]
    have := mul_le_mul (b₁ t) (h₁ t) (abs_nonneg _) (norm_nonneg h)
    have := mul_le_mul (b₂ t) (h₂ t) (abs_nonneg _) (norm_nonneg h)
    simp only [Real.norm_eq_abs] at *
    linarith
  have := intervalIntegral.norm_integral_le_of_norm_le_const key
  rw [sub_zero, abs_of_nonneg hA, Real.norm_eq_abs] at this
  linarith

end Ridge

section Hilbert

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- Maurey's sampling argument for a nonzero point of the closed convex hull. -/
private lemma maurey_closure {G : Set H} {M : ℝ} (hM : 0 ≤ M) (hG : ∀ y ∈ G, ‖y‖ ≤ M) {y : H}
    (hy : y ∈ closure (convexHull ℝ G)) (hy0 : y ≠ 0) {n : ℕ} (hn : 1 ≤ n) :
    ∃ e : Fin n → H, (∀ i, e i ∈ G) ∧ ‖y - (1 / (n : ℝ)) • ∑ i, e i‖ < M / √n := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hypos : 0 < ‖y‖ := norm_pos_iff.2 hy0
  have hyM : ‖y‖ ≤ M := by
    have : closure (convexHull ℝ G) ⊆ Metric.closedBall 0 M :=
      closure_minimal (convexHull_min (fun z hz => by simpa using hG z hz)
        (convex_closedBall _ _)) Metric.isClosed_closedBall
    simpa using this hy
  -- the bound for a point at distance `δ` tends to a number below `M / √n`
  have hlim : Tendsto (fun δ : ℝ => √((M ^ 2 - (‖y‖ - δ) ^ 2) / n) + δ) (𝓝[>] 0)
      (𝓝 (√((M ^ 2 - ‖y‖ ^ 2) / n))) := by
    have : Continuous fun δ : ℝ => √((M ^ 2 - (‖y‖ - δ) ^ 2) / n) + δ := by fun_prop
    simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
  have hlt : √((M ^ 2 - ‖y‖ ^ 2) / n) < M / √n := by
    rw [Real.sqrt_div' _ hn0.le]
    refine div_lt_div_of_pos_right ?_ (Real.sqrt_pos.2 hn0)
    rw [Real.sqrt_lt' (hypos.trans_le hyM)]
    nlinarith
  obtain ⟨δ, ⟨hδ, hδy⟩, hδ0⟩ := ((hlim.eventually_lt_const hlt).and
    ((eventually_lt_nhds hypos).filter_mono nhdsWithin_le_nhds)).and
      self_mem_nhdsWithin |>.exists
  replace hδ0 : 0 < δ := hδ0
  obtain ⟨y', hy', hd⟩ := Metric.mem_closure_iff.1 hy δ hδ0
  rw [dist_eq_norm] at hd
  obtain ⟨ι, _, w, z, hw0, hw1, hz, rfl⟩ := mem_convexHull_iff_exists_fintype.1 hy'
  let q := (Fintype.equivFin ι).symm
  obtain ⟨idx, hidx, -⟩ := maurey_empirical_bound hn (fun j => z (q j)) hM
    (fun j => hG _ (hz _)) (fun j => w (q j)) (fun j => hw0 _)
    ((Equiv.sum_comp q w).trans hw1)
  rw [Equiv.sum_comp q fun i => w i • z i] at hidx
  set y' := ∑ i, w i • z i
  refine ⟨fun i => z (q (idx i)), fun i => hz _, lt_of_le_of_lt ?_ hδ⟩
  have hy'n : ‖y‖ - δ ≤ ‖y'‖ := by linarith [norm_sub_norm_le y y']
  have h1 : ‖y' - (1 / (n : ℝ)) • ∑ i, z (q (idx i))‖ ≤ √((M ^ 2 - (‖y‖ - δ) ^ 2) / n) := by
    refine Real.le_sqrt_of_sq_le (hidx.trans (div_le_div_of_nonneg_right ?_ hn0.le))
    have := pow_le_pow_left₀ (sub_nonneg.2 hδy.le) hy'n 2
    linarith
  calc _ ≤ ‖y - y'‖ + ‖y' - (1 / (n : ℝ)) • ∑ i, z (q (idx i))‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ _ := by linarith

end Hilbert

section L2

variable {X : Type*} [MeasurableSpace X] {μ : Measure X}

private lemma norm_toLp_sq {u : X → ℝ} (hu : MemLp u 2 μ) : ‖hu.toLp u‖ ^ 2 = ∫ x, u x ^ 2 ∂μ := by
  rw [← real_inner_self_eq_norm_sq, L2.inner_def]
  refine integral_congr_ae (hu.coeFn_toLp.mono fun x hx => ?_)
  simp [hx, sq]

variable [IsProbabilityMeasure μ]

private lemma memLp_of_le {u : X → ℝ} (hu : AEStronglyMeasurable u μ) {B : ℝ}
    (hB : ∀ᵐ x ∂μ, |u x| ≤ B) : MemLp u 2 μ :=
  MemLp.of_bound hu B hB

private lemma memLp_heaviside {z : X → ℝ} (hz : Measurable z) (t : ℝ) :
    MemLp (fun x => heaviside (z x - t)) 2 μ :=
  memLp_of_le (measurable_heaviside.comp (hz.sub_const t)).aestronglyMeasurable
    (ae_of_all _ fun _ => abs_heaviside_le _)

/-- A steep sigmoidal unit is close in `L²` to the indicator of a half-space. The shift `√s` takes
care of the boundary. -/
private lemma exists_sigmoidal_near {φ : ℝ → ℝ} (hφ : IsSigmoidal φ) (hφm : Measurable φ) {B : ℝ}
    (hB : ∀ t, |φ t| ≤ B) {z : X → ℝ} (hz : Measurable z) (t : ℝ) {δ : ℝ} (hδ : 0 < δ) :
    ∃ s b : ℝ, ∀ h : MemLp (fun x => φ (s * z x + b)) 2 μ,
      ‖h.toLp _ - (memLp_heaviside hz t).toLp _‖ < δ := by
  have hpt : ∀ y : ℝ, Tendsto (fun s : ℝ => φ (s * (y - t) + √s)) atTop
      (𝓝 (heaviside (y - t))) := by
    intro y
    rcases le_or_gt 0 (y - t) with h | h
    · rw [show heaviside (y - t) = 1 by simp [heaviside, h]]
      refine hφ.2.comp (tendsto_atTop_mono' _ ?_ Real.tendsto_sqrt_atTop)
      filter_upwards [eventually_ge_atTop 0] with s hs
      linarith [mul_nonneg hs h]
    · rw [show heaviside (y - t) = 0 by simp [heaviside, not_le.2 h]]
      refine hφ.1.comp ?_
      have h1 : Tendsto (fun s : ℝ => √s * (√s * (y - t) + 1)) atTop atBot :=
        Real.tendsto_sqrt_atTop.atTop_mul_atBot₀
          (tendsto_atBot_add_const_right _ _ (Real.tendsto_sqrt_atTop.atTop_mul_const_of_neg h))
      refine h1.congr' ?_
      filter_upwards [eventually_ge_atTop 0] with s hs
      linear_combination (y - t) * Real.mul_self_sqrt hs
  have hlim : Tendsto (fun s : ℝ => ∫ x, (φ (s * (z x - t) + √s) - heaviside (z x - t)) ^ 2 ∂μ)
      atTop (𝓝 (∫ _, (0 : ℝ) ∂μ)) := by
    refine tendsto_integral_filter_of_dominated_convergence (fun _ => (B + 1) ^ 2) ?_ ?_
      (integrable_const _) ?_
    · have := measurable_heaviside
      exact Eventually.of_forall fun s => Measurable.aestronglyMeasurable (by fun_prop)
    · refine Eventually.of_forall fun s => ae_of_all _ fun x => ?_
      rw [norm_pow]
      exact pow_le_pow_left₀ (norm_nonneg _) ((norm_sub_le _ _).trans
        (add_le_add (hB _) (abs_heaviside_le _))) 2
    · refine ae_of_all _ fun x => ?_
      simpa using ((hpt (z x)).sub_const (heaviside (z x - t))).pow 2
  rw [integral_zero] at hlim
  obtain ⟨s, hs⟩ := (hlim.eventually_lt_const (pow_pos hδ 2)).exists
  refine ⟨s, -(s * t) + √s, fun h => ?_⟩
  refine lt_of_pow_lt_pow_left₀ 2 hδ.le ?_
  rw [← MemLp.toLp_sub, norm_toLp_sq]
  refine lt_of_eq_of_lt (integral_congr_ae (ae_of_all _ fun x => ?_)) hs
  simp only [Pi.sub_apply]
  ring_nf

end L2

/-- **Barron's theorem** (Barron 1993, Theorem 1). Let `f` be a real function on the ball of radius
`r` with `f x - f 0 = ∫ (e^{i⟨ω,x⟩} - 1) h(ω) dF(ω)` there, where `∫ |ω| |h(ω)| dF(ω) ≤ C`. The
measure `F` and the density `h` describe the complex measure `F̃ = h F` of the source; for `f` with
an integrable Fourier transform one takes the Lebesgue measure and the transform. For every bounded
measurable sigmoidal `φ`, every probability measure `μ` on the ball, and every `n ≥ 1` there is a
network with one hidden layer of `n` units with activation `φ`, output bias `f 0`, and output
weights of total size at most `2 r C`, whose squared error in `L²(μ)` is at most `(2 r C)² / n`. -/
theorem barron_sigmoidal_l2_rate {d n : ℕ} (hn : 1 ≤ n) {φ : ℝ → ℝ} (hφ : IsSigmoidal φ)
    (hφm : Measurable φ) (hφb : ∃ B, ∀ t, |φ t| ≤ B) {r C : ℝ} (hr : 0 ≤ r)
    {f : (Fin d → ℝ) → ℝ} (F : Measure (Fin d → ℝ)) [SFinite F] (h : (Fin d → ℝ) → ℂ)
    (hh : AEStronglyMeasurable h F) (hint : Integrable (fun ω => eucNorm ω * ‖h ω‖) F)
    (hC : ∫ ω, eucNorm ω * ‖h ω‖ ∂F ≤ C)
    (hf : ∀ x, eucNorm x ≤ r → ((f x - f 0 : ℝ) : ℂ) =
      ∫ ω, (Complex.exp (Complex.I * ((∑ i, ω i * x i : ℝ) : ℂ)) - 1) * h ω ∂F)
    (μ : Measure (Fin d → ℝ)) [IsProbabilityMeasure μ] (hμ : ∀ᵐ x ∂μ, eucNorm x ≤ r) :
    ∃ (netW : Fin n → Fin d → ℝ) (netB netC : Fin n → ℝ),
      let net : Layer d 1 :=
        Layer.dense netW netB ⨟ Layer.act φ ⨟ Layer.dense (fun _ => netC) (fun _ => f 0)
      net.depth = 1 ∧ net.width = n ∧ ∑ i, |netC i| ≤ 2 * r * C ∧
      ∫ x, (f x - net.eval x 0) ^ 2 ∂μ ≤ (2 * r * C) ^ 2 / n := by
  obtain ⟨B, hB⟩ := hφb
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hC0 : 0 ≤ C :=
    (integral_nonneg fun ω => mul_nonneg (eucNorm_nonneg _) (norm_nonneg _)).trans hC
  set M : ℝ := 2 * r * C with hMdef
  have hM : 0 ≤ M := by positivity
  let z : (Fin d → ℝ) → (Fin d → ℝ) → ℝ := fun ω x => ∑ i, ω i * x i
  have hz : ∀ ω, Measurable (z ω) := fun ω => by fun_prop
  have hz2 : Continuous fun p : (Fin d → ℝ) × (Fin d → ℝ) => z p.2 p.1 := by fun_prop
  -- the integrand and its bound
  let W : (Fin d → ℝ) → (Fin d → ℝ) → ℂ := fun x ω => (Complex.exp (Complex.I * z ω x) - 1) * h ω
  have hW : ∀ x ω, eucNorm x ≤ r → ‖W x ω‖ ≤ r * (eucNorm ω * ‖h ω‖) := by
    intro x ω hx
    rw [norm_mul, ← mul_assoc]
    refine mul_le_mul_of_nonneg_right ?_ (norm_nonneg _)
    refine (Real.norm_exp_I_mul_ofReal_sub_one_le).trans ?_
    rw [Real.norm_eq_abs, mul_comm r]
    exact (abs_dot_le_eucNorm_mul ω x).trans (mul_le_mul_of_nonneg_left hx (eucNorm_nonneg _))
  have hWm : AEStronglyMeasurable (fun p : (Fin d → ℝ) × (Fin d → ℝ) => W p.1 p.2) (μ.prod F) :=
    (by fun_prop : Continuous fun p : (Fin d → ℝ) × (Fin d → ℝ) =>
      Complex.exp (Complex.I * z p.2 p.1) - 1).aestronglyMeasurable.mul hh.comp_snd
  have hWi : ∀ x, eucNorm x ≤ r → Integrable (W x) F := fun x hx =>
    (hint.const_mul r).mono' ((by fun_prop : Continuous fun ω =>
      Complex.exp (Complex.I * z ω x) - 1).aestronglyMeasurable.mul hh)
      (ae_of_all _ fun ω => hW x ω hx)
  have hfre : ∀ x, eucNorm x ≤ r → f x - f 0 = ∫ ω, (W x ω).re ∂F := by
    intro x hx
    have := congrArg Complex.re (hf x hx)
    rw [Complex.ofReal_re] at this
    rw [this]
    exact (integral_re (hWi x hx)).symm
  -- the function as an element of `L²`
  have hfm : AEStronglyMeasurable (fun x => f x - f 0) μ := by
    refine (Complex.continuous_re.comp_aestronglyMeasurable hWm).integral_prod_right'.congr ?_
    exact hμ.mono fun x hx => (hfre x hx).symm
  have hfb : ∀ᵐ x ∂μ, |f x - f 0| ≤ r * C := hμ.mono fun x hx => by
    rw [hfre x hx]
    have hb : ∀ ω, ‖(W x ω).re‖ ≤ r * (eucNorm ω * ‖h ω‖) := fun ω =>
      (Complex.abs_re_le_norm _).trans (hW x ω hx)
    refine (norm_integral_le_of_norm_le (hint.const_mul r) (ae_of_all _ hb)).trans ?_
    rw [integral_const_mul]
    exact mul_le_mul_of_nonneg_left hC hr
  have hfL : MemLp (fun x => f x - f 0) 2 μ := memLp_of_le hfm hfb
  let St : (Fin d → ℝ) → ℝ → Lp ℝ 2 μ := fun ω t => (memLp_heaviside (hz ω) t).toLp _
  let G : Set (Lp ℝ 2 μ) := {y | ∃ (c : ℝ) (ω : Fin d → ℝ) (t : ℝ), |c| ≤ M ∧ y = c • St ω t}
  have hSt : ∀ ω t, ‖St ω t‖ ≤ 1 := by
    intro ω t
    refine le_of_sq_le_sq ?_ zero_le_one
    rw [norm_toLp_sq, one_pow]
    refine (integral_mono_of_nonneg (ae_of_all _ fun x => sq_nonneg _) (integrable_const 1)
      (ae_of_all _ fun x => ?_)).trans (by simp)
    exact (sq_le_one_iff_abs_le_one _).2 (abs_heaviside_le _)
  have hG : ∀ y ∈ G, ‖y‖ ≤ M := by
    rintro _ ⟨c, ω, t, hc, rfl⟩
    rw [norm_smul]
    exact (mul_le_mul hc (hSt ω t) (norm_nonneg _) hM).trans (mul_one M).le
  -- the function lies in the closed convex hull of the multiples of half-space indicators
  have hhull : hfL.toLp _ ∈ closure (convexHull ℝ G) := by
    by_contra hnot
    obtain ⟨ℓ, u, hℓ, hu⟩ := geometric_hahn_banach_closed_point
      (convex_convexHull ℝ G).closure isClosed_closure hnot
    have hℓG : ∀ y ∈ G, ℓ y < u := fun y hy => hℓ y (subset_closure (subset_convexHull ℝ G hy))
    let g : Lp ℝ 2 μ := (InnerProductSpace.toDual ℝ _).symm ℓ
    have hg : ∀ y, ℓ y = inner ℝ g y := fun y => (InnerProductSpace.toDual_symm_apply).symm
    have hgi : Integrable g μ := (Lp.memLp g).integrable one_le_two
    have hinner : ∀ {v : (Fin d → ℝ) → ℝ} (hv : MemLp v 2 μ),
        ℓ (hv.toLp v) = ∫ x, g x * v x ∂μ := by
      intro v hv
      rw [hg, L2.inner_def]
      refine integral_congr_ae (hv.coeFn_toLp.mono fun x hx => ?_)
      simp [hx, mul_comm]
    obtain ⟨β, hβ, hβu⟩ : ∃ β, (∀ ω t, |ℓ (St ω t)| ≤ β) ∧ M * β ≤ u := by
      rcases hM.eq_or_lt with h0 | hpos
      · refine ⟨‖ℓ‖, fun ω t => (ℓ.le_opNorm _).trans
          (mul_le_of_le_one_right (norm_nonneg _) (hSt ω t)), ?_⟩
        have := hℓG 0 ⟨0, 0, 0, by simpa using hM, by simp⟩
        rw [← h0, zero_mul]
        simpa using this.le
      · refine ⟨u / M, fun ω t => ?_, by rw [mul_div_cancel₀ _ hpos.ne']⟩
        have hp := hℓG _ ⟨M, ω, t, (abs_of_pos hpos).le, rfl⟩
        have hq := hℓG _ ⟨-M, ω, t, by rw [abs_neg, abs_of_pos hpos], rfl⟩
        rw [map_smul, smul_eq_mul] at hp hq
        rw [le_div_iff₀ hpos]
        rcases abs_cases (ℓ (St ω t)) with ⟨h', -⟩ | ⟨h', -⟩ <;> rw [h'] <;> linarith
    have hfub : Integrable (Function.uncurry fun x ω => g x * (W x ω).re) (μ.prod F) := by
      refine (hgi.norm.mul_prod (hint.const_mul r)).mono'
        (hgi.1.comp_fst.mul (Complex.continuous_re.comp_aestronglyMeasurable hWm)) ?_
      have : ∀ᵐ p ∂(μ.prod F), eucNorm p.1 ≤ r := Measure.quasiMeasurePreserving_fst.ae hμ
      filter_upwards [this] with p hp
      rw [Function.uncurry_def, norm_mul]
      exact mul_le_mul_of_nonneg_left ((Complex.abs_re_le_norm _).trans (hW _ _ hp)) (norm_nonneg _)
    have hle : ℓ (hfL.toLp _) ≤ M * β := by
      rw [hinner hfL]
      calc ∫ x, g x * (f x - f 0) ∂μ = ∫ x, ∫ ω, g x * (W x ω).re ∂F ∂μ :=
            integral_congr_ae (hμ.mono fun x hx => by
              dsimp only; rw [hfre x hx, integral_const_mul])
        _ = ∫ ω, ∫ x, g x * (W x ω).re ∂μ ∂F := integral_integral_swap hfub
        _ ≤ ∫ ω, 2 * r * β * (eucNorm ω * ‖h ω‖) ∂F := by
            refine integral_mono hfub.integral_prod_right (hint.const_mul _) fun ω => ?_
            have hzb : ∀ᵐ x ∂μ, |z ω x| ≤ eucNorm ω * r := hμ.mono fun x hx =>
              (abs_dot_le_eucNorm_mul ω x).trans
                (mul_le_mul_of_nonneg_left hx (eucNorm_nonneg _))
            have hneg : ∀ x, -z ω x = z (-ω) x := fun x => by simp [z]
            refine (le_abs_self _).trans ((integral_wave_le hgi (hz ω)
              (mul_nonneg (eucNorm_nonneg _) hr) hzb (h ω) (β := β) (fun t => ?_)
              (fun t => ?_)).trans (le_of_eq (by ring)))
            · rw [← hinner (memLp_heaviside (hz ω) t)]; exact hβ ω t
            · simp_rw [hneg]
              rw [← hinner (memLp_heaviside (hz (-ω)) t)]; exact hβ (-ω) t
        _ = 2 * r * β * ∫ ω, eucNorm ω * ‖h ω‖ ∂F := integral_const_mul _ _
        _ ≤ 2 * r * β * C := mul_le_mul_of_nonneg_left hC
            (mul_nonneg (by positivity) ((abs_nonneg _).trans (hβ 0 0)))
        _ = M * β := by rw [hMdef]; ring
    linarith
  -- the network with units `φ (s i * z (a i) x + b i)` and weights `c i`
  have hnet : ∀ (s b c : Fin n → ℝ) (a : Fin n → Fin d → ℝ) (x : Fin d → ℝ),
      (Layer.dense (fun i k => s i * a i k) b ⨟ Layer.act φ ⨟
        Layer.dense (fun _ => c) (fun _ => f 0) : Layer d 1).eval x 0 =
      ∑ i, c i * φ (s i * z (a i) x + b i) + f 0 := by
    intro s b c a x
    simp [Layer.eval_seq, Layer.eval_dense, Layer.eval_act, z, Finset.mul_sum, mul_assoc]
  by_cases hf0 : hfL.toLp _ = 0
  · refine ⟨fun i k => 0 * (0 : Fin d → ℝ) k, fun _ => 0, fun _ => 0, rfl, by simp [Layer.width],
      by simpa using hM, ?_⟩
    have e := norm_toLp_sq hfL
    rw [hf0, norm_zero] at e
    refine (le_of_eq ?_).trans (div_nonneg (sq_nonneg M) hn0.le)
    rw [zero_pow two_ne_zero] at e
    refine Eq.trans ?_ e.symm
    refine integral_congr_ae (ae_of_all _ fun x => ?_)
    dsimp only
    rw [hnet (fun _ => 0) (fun _ => 0) (fun _ => 0) (fun _ => 0) x]
    simp
  obtain ⟨e, heG, he⟩ := maurey_closure hM hG hhull hf0 hn
  choose c a t hc hea using heG
  obtain ⟨δ, hδ, hδ'⟩ : ∃ δ > 0, ‖hfL.toLp _ - (1 / (n : ℝ)) • ∑ i, e i‖ + M * δ ≤ M / √n := by
    refine ⟨(M / √n - ‖hfL.toLp _ - (1 / (n : ℝ)) • ∑ i, e i‖) / (M + 1),
      div_pos (sub_pos.2 he) (by linarith), ?_⟩
    have : M * ((M / √n - ‖hfL.toLp _ - (1 / (n : ℝ)) • ∑ i, e i‖) / (M + 1)) ≤
        M / √n - ‖hfL.toLp _ - (1 / (n : ℝ)) • ∑ i, e i‖ := by
      rw [mul_div_assoc', div_le_iff₀ (by linarith)]
      nlinarith [sub_pos.2 he]
    linarith
  choose s b hsb using fun i => exists_sigmoidal_near (μ := μ) hφ hφm hB (hz (a i)) (t i) hδ
  have hu : ∀ i, MemLp (fun x => φ (s i * z (a i) x + b i)) 2 μ := fun i =>
    memLp_of_le (hφm.comp (((hz (a i)).const_mul _).add_const _)).aestronglyMeasurable
      (ae_of_all _ fun x => hB _)
  refine ⟨fun i k => s i * a i k, b, fun i => 1 / (n : ℝ) * c i, rfl, by simp [Layer.width], ?_, ?_⟩
  · calc ∑ i, |1 / (n : ℝ) * c i| ≤ ∑ _i : Fin n, 1 / (n : ℝ) * M := Finset.sum_le_sum fun i _ => by
          rw [abs_mul, abs_of_pos (by positivity : 0 < 1 / (n : ℝ))]
          exact mul_le_mul_of_nonneg_left (hc i) (by positivity)
      _ = M := by simp; field_simp
  · let U : Fin n → Lp ℝ 2 μ := fun i => (hu i).toLp _
    have hsum : MemLp (fun x => f x - f 0 - ∑ i, 1 / (n : ℝ) * c i * φ (s i * z (a i) x + b i))
        2 μ := hfL.sub (memLp_finsetSum _ fun i _ => (hu i).const_mul _)
    have hLp : hsum.toLp _ = hfL.toLp _ - (1 / (n : ℝ)) • ∑ i, c i • U i := by
      apply Lp.ext
      have hU : ∀ᵐ x ∂μ, ∀ i, U i x = φ (s i * z (a i) x + b i) :=
        ae_all_iff.2 fun i => (hu i).coeFn_toLp
      have hcU : ∀ᵐ x ∂μ, ∀ i, (c i • U i : Lp ℝ 2 μ) x = c i * U i x :=
        ae_all_iff.2 fun i => Lp.coeFn_smul (c i) (U i)
      filter_upwards [hsum.coeFn_toLp, hfL.coeFn_toLp, hU, hcU,
        Lp.coeFn_sub (hfL.toLp _) ((1 / (n : ℝ)) • ∑ i, c i • U i),
        Lp.coeFn_smul (1 / (n : ℝ)) (∑ i, c i • U i),
        Lp.coeFn_finsetSum Finset.univ fun i => c i • U i] with x h1 h2 h3 h4 h5 h6 h7
      rw [h1, h5, Pi.sub_apply, h2, h6, Pi.smul_apply, h7]
      simp [h3, h4, Finset.mul_sum, mul_assoc]
    have hnorm : ‖hsum.toLp _‖ ≤ M / √n := by
      rw [hLp]
      refine le_trans ?_ hδ'
      have h1 : hfL.toLp _ - (1 / (n : ℝ)) • ∑ i, c i • U i =
          (hfL.toLp _ - (1 / (n : ℝ)) • ∑ i, e i) -
            (1 / (n : ℝ)) • ∑ i, c i • (U i - St (a i) (t i)) := by
        simp only [hea, smul_sub, Finset.sum_sub_distrib]
        abel
      rw [h1]
      refine (norm_sub_le _ _).trans (add_le_add le_rfl ?_)
      rw [norm_smul, Real.norm_of_nonneg (by positivity)]
      calc 1 / (n : ℝ) * ‖∑ i, c i • (U i - St (a i) (t i))‖
          ≤ 1 / (n : ℝ) * ∑ _i : Fin n, M * δ := by
            refine mul_le_mul_of_nonneg_left ((norm_sum_le _ _).trans
              (Finset.sum_le_sum fun i _ => ?_)) (by positivity)
            rw [norm_smul]
            exact mul_le_mul (hc i) (hsb i (hu i)).le (norm_nonneg _) hM
        _ = M * δ := by simp; field_simp
    have h2 := pow_le_pow_left₀ (norm_nonneg _) hnorm 2
    rw [norm_toLp_sq, div_pow, Real.sq_sqrt hn0.le] at h2
    refine (le_of_eq (integral_congr_ae (ae_of_all _ fun x => ?_))).trans h2
    rw [hnet]
    ring

end FNN
end RigorousNN
