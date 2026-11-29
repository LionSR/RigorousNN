/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.SimplicialApproximation
import RigorousNN.FNN.SmoothBallBump

/-!
# An adaptive lower bound for smooth feature recovery

The sample exponent of simplicial interpolation on a latent cube is optimal
even against a deterministic decoder that chooses new queries after observing
previous labels. The argument uses a globally Euclidean-smooth bump hidden
in an unqueried region. The noise lower bound is additive.
-/

namespace RigorousNN.FNN.SimplicialGrid
noncomputable section
open Set CubeRecovery
open scoped NNReal

/-- With fewer than `(m+1)^k` noisy evaluations, an arbitrary deterministic
adaptive procedure incurs error at least `η + K/(48m²)` somewhere in the
evaluation domain. The feature map need only cover the unit cube there, and
queries may use any point of the physical input space. -/
theorem adaptive_smooth_lower {X State : Type*} {k m N : ℕ} (hm : 0 < m)
    (hbudget : N < (m + 1) ^ k) (K : ℝ≥0) {η : ℝ} (hη : 0 ≤ η)
    (A : Set X) (E : X → Fin k → ℝ) (honto : SurjOn E A (cube k))
    (P : SamplingPolicy X State) (start : State) (read : State → X → ℝ) :
    ∃ (f : (Fin k → ℝ) → ℝ) (obs : X → ℝ) (x : X), x ∈ A ∧ EuclideanSmoothOn univ K f ∧
      (∀ z, |f (E z) - obs z| ≤ η) ∧
      η + (K : ℝ)/(48*(m:ℝ)^2) ≤ |read (P.run obs start N) x - f (E x)| := by
  classical
  let trajectory (t : ℕ) := P.run 0 start t
  let site (t : Fin N) := E (P.query (trajectory t.val))
  let S := Finset.univ.image site
  have hmem (t : Fin N) : site t ∈ S := Finset.mem_image_of_mem _ (Finset.mem_univ _)
  have hcard : S.card ≤ N := by
    simpa [S] using (Finset.card_image_le (s := Finset.univ) (f := site))
  obtain ⟨a, ha⟩ := vertex_hole hm S (hcard.trans_lt hbudget)
  let c := vertex a
  let r : ℝ := 1/(2*(m:ℝ))
  have hr : 0 < r := by dsimp [r]; positivity
  obtain ⟨bump, hreg, height, outside⟩ := exists_smooth_hole_bump c hr
  obtain ⟨x, hx, hex⟩ := honto (vertex_mem hm a)
  let answer := read (trajectory N) x
  have hh : (K : ℝ) * bump c = K/(48*(m:ℝ)^2) := by rw [height]; dsimp [r]; ring
  have hadversary : ∃ f, EuclideanSmoothOn univ K f ∧ (∀ z ∈ S, |f z| ≤ η) ∧
      η + (K : ℝ)/(48*(m:ℝ)^2) ≤ |answer-f c| := by
    by_cases h : answer ≤ 0
    · refine ⟨fun z => K * bump z + η, hreg.scale_shift K η K (abs_of_nonneg K.2), ?_, ?_⟩
      · intro z hz
        simp [outside z (ha z hz), abs_of_nonneg hη]
      · dsimp only
        rw [hh]
        linarith [neg_le_abs (answer - ((K : ℝ)/(48*(m:ℝ)^2) + η))]
    · refine ⟨fun z => -(K : ℝ) * bump z + -η,
        hreg.scale_shift (-K) (-η) K (by rw [abs_neg]; exact abs_of_nonneg K.2), ?_, ?_⟩
      · intro z hz
        simp [outside z (ha z hz), abs_of_nonneg hη]
      · dsimp only
        rw [neg_mul, hh]
        linarith [le_abs_self (answer - (-((K : ℝ)/(48*(m:ℝ)^2)) + -η))]
  obtain ⟨f, hreg', hS, hgap⟩ := hadversary
  let obs (z : X) := if E z ∈ S then 0 else f (E z)
  have hnoise (z : X) : |f (E z) - obs z| ≤ η := by
    by_cases hz : E z ∈ S
    · simpa [obs, hz] using hS _ hz
    · simpa [obs, hz] using hη
  have hrun (t : ℕ) (ht : t ≤ N) : P.run obs start t = trajectory t := by
    induction t with
    | zero => rfl
    | succ t ih =>
      have ht' : t < N := by omega
      change P.update _ _ = P.update (trajectory t) 0
      rw [ih ht'.le]
      have hs := hmem ⟨t, ht'⟩
      simp only [site] at hs
      simp [obs, hs]
  refine ⟨f, obs, x, hx, hreg', hnoise, ?_⟩
  rw [hrun N le_rfl, hex]
  exact hgap

/-- A `(m+1)^k`-query ReLU fit of depth `1 + ⌈log₂(k+1)⌉` and a lower bound
for every deterministic adaptive competitor below the next grid budget.
Both smoothness errors decay as `m⁻²` at fixed intrinsic dimension. -/
theorem adaptive_smooth_rate {d k m N : ℕ} (hm : 0 < m)
    (hused : (m + 1) ^ k ≤ N) (hbudget : N < (m + 2) ^ k) (K : ℝ≥0)
    {η : ℝ} (hη : 0 ≤ η) (A : Set (Fin d → ℝ)) (E : AffineParams d k)
    (himage : E.eval '' A = cube k) :
    (∃ (sites : (Fin k → Fin (m+1)) → Fin d → ℝ)
       (fit : ((Fin k → Fin (m+1)) → ℝ) → IndexedMLP d 1 (Nat.clog 2 (k+1)+1)),
       Fintype.card (Fin k → Fin (m+1)) ≤ N ∧ (∀ a, sites a ∈ A) ∧
       ∀ v, (fit v).hiddenUnits ≤ 12*(k+1)*(m+1)^k ∧
       ∀ f, EuclideanSmoothOn (cube k) K f → (∀ a, |v a - f (E.eval (sites a))| ≤ η) →
       ∀ x ∈ A, |(fit v).eval relu x 0 - f (E.eval x)| ≤ η + (K:ℝ)*k/(8*(m:ℝ)^2)) ∧
    (∀ {State : Type} (P : SamplingPolicy (Fin d → ℝ) State) (start : State)
      (read : State → (Fin d → ℝ) → ℝ),
      ∃ (f : (Fin k → ℝ) → ℝ) (obs : (Fin d → ℝ) → ℝ) (x : Fin d → ℝ),
        x ∈ A ∧ EuclideanSmoothOn univ K f ∧ (∀ z, |f (E.eval z) - obs z| ≤ η) ∧
        η + (K:ℝ)/(48*((m:ℝ)+1)^2) ≤ |read (P.run obs start N) x - f (E.eval x)|) := by
  have hsur : SurjOn E.eval A (cube k) := himage.ge
  constructor
  · choose sites hsites heval using fun a : Fin k → Fin (m+1) => hsur (vertex_mem hm a)
    choose fit hsize hfit using
      smooth_simplicial_uat (m := fun _ => m) (fun _ => hm) E
    refine ⟨sites, fit, by simpa using hused, hsites, fun v => ⟨by simpa using hsize v, ?_⟩⟩
    intro f hf hv x hx
    have hz : ∀ z, |v z - f (node (m := fun _ => m) z)| ≤ η := by
      intro z
      have he : node (m := fun _ => m) z = vertex z := by funext i; rfl
      rw [he, ← heval]
      exact hv z
    have hcube : E.eval x ∈ cube k := himage ▸ Set.mem_image_of_mem E.eval hx
    have hb := hfit v (fun _ => (K:ℝ)) (fun _ => K.2) f
      (hf.diagonalRemainder (convex_Icc 0 1)) η hz x hcube
    convert hb using 1
    simp
    ring
  · intro State P start read
    simpa only [Nat.cast_add_one] using
      adaptive_smooth_lower (Nat.zero_lt_succ m) hbudget K hη A E.eval hsur P start read

end
end RigorousNN.FNN.SimplicialGrid
