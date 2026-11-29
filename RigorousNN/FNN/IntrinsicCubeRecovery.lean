/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/

import RigorousNN.FNN.OptimalRecovery

/-!
# Sharp recovery on a latent cube

The optimal covering radius of the sup-norm unit cube for any budget between
`m ^ k` and `(m + 1) ^ k - 1` is exactly `1 / (2 * m)`. Center grids give an
explicit deep ReLU predictor for Lipschitz functions of known affine features.
The converse uses a separated vertex grid and permits queries outside the cube.
-/


namespace RigorousNN.FNN.CubeRecovery

noncomputable section
open scoped NNReal

/-- Unit cube in the sup norm. -/
def cube (k : ℕ) : Set (Fin k → ℝ) := Set.Icc 0 1

/-- Center of a product cell in the uniform grid with `m` cells per axis. -/
def center {k m : ℕ} (a : Fin k → Fin m) (i : Fin k) : ℝ :=
  ((a i).val + (1 : ℝ) / 2) / m

/-- Vertex in the product grid with `m` equal intervals per axis. -/
def vertex {k m : ℕ} (a : Fin k → Fin (m + 1)) (i : Fin k) : ℝ := (a i).val / (m : ℝ)

theorem center_injective {k m : ℕ} (hm : 0 < m) :
    Function.Injective (@center k m) := by
  intro a b hab
  funext i
  apply Fin.ext
  have e := congrFun hab i
  change (((a i).val : ℝ) + 1 / 2) / m = (((b i).val : ℝ) + 1 / 2) / m at e
  have hm' : (m : ℝ) ≠ 0 := by positivity
  field_simp [hm'] at e
  exact_mod_cast (by linarith : ((a i).val : ℝ) = (b i).val)

theorem center_mem {k m : ℕ} (hm : 0 < m) (a : Fin k → Fin m) : center a ∈ cube k := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  constructor
  · intro i
    change 0 ≤ (_ + 1 / 2) / (m : ℝ)
    positivity
  · intro i
    change (_ + 1 / 2) / (m : ℝ) ≤ 1
    rw [div_le_iff₀ hm', one_mul]
    have h : ((a i).val : ℝ) + 1 ≤ m := by exact_mod_cast (a i).isLt
    linarith

theorem vertex_mem {k m : ℕ} (hm : 0 < m) (a : Fin k → Fin (m + 1)) :
    vertex a ∈ cube k := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  constructor
  · intro i
    change 0 ≤ (_ : ℝ) / m
    positivity
  · intro i
    change (_ : ℝ) / m ≤ 1
    rw [div_le_iff₀ hm', one_mul]
    exact_mod_cast Nat.le_of_lt_succ (a i).isLt

/-- Each point of the closed unit interval belongs to a grid cell. -/
theorem cell_index {m : ℕ} (hm : 0 < m) {x : ℝ} (hx : 0 ≤ x) (hx' : x ≤ 1) :
    ∃ a : Fin m, a.val ≤ x * (m : ℝ) ∧ x * (m : ℝ) ≤ a.val + 1 := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  rcases lt_or_eq_of_le hx' with h | rfl
  · let y := x * m
    have hy := mul_nonneg hx hm'.le
    have hy' : y < m := by simpa [y] using mul_lt_mul_of_pos_right h hm'
    exact ⟨⟨⌊y⌋₊, (Nat.floor_lt' hm.ne').mpr hy'⟩, Nat.floor_le hy, (Nat.lt_floor_add_one y).le⟩
  · exact ⟨⟨m - 1, by omega⟩, by simp [Nat.cast_sub (show 1 ≤ m by omega)],
      by simp [Nat.cast_sub (show 1 ≤ m by omega)]⟩

/-- The center grid covers the entire cube at radius half a cell. -/
theorem center_cover {k m : ℕ} (hm : 0 < m) {x : Fin k → ℝ} (hx : x ∈ cube k) :
    ∃ a : Fin k → Fin m, dist x (center a) ≤ 1 / (2 * (m : ℝ)) := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  choose a hlo hhi using fun i => cell_index hm (hx.1 i) (hx.2 i)
  refine ⟨a, (dist_pi_le_iff (by positivity)).mpr fun i => ?_⟩
  rw [Real.dist_eq, center, abs_le]
  constructor
  · have h := hlo i
    field_simp
    linarith
  · have h := hhi i
    field_simp
    linarith

/-- Distinct grid vertices are separated by at least one full cell width. -/
theorem vertex_separation {k m : ℕ} (hm : 0 < m) {a b : Fin k → Fin (m + 1)}
    (hab : a ≠ b) : 1 / (m : ℝ) ≤ dist (vertex a) (vertex b) := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  obtain ⟨i, hi⟩ := Function.ne_iff.mp hab
  apply le_trans _ (dist_le_pi_dist (vertex a) (vertex b) i)
  rw [Real.dist_eq, vertex, vertex, ← sub_div, abs_div, abs_of_pos hm']
  apply (div_le_div_iff_of_pos_right hm').mpr
  have hval : (a i).val ≠ (b i).val := fun h => hi (Fin.ext h)
  rcases lt_or_gt_of_ne hval with h | h
  · have h' : ((a i).val : ℝ) + 1 ≤ (b i).val := by exact_mod_cast h
    linarith [neg_le_abs (((a i).val : ℝ) - (b i).val)]
  · have h' : ((b i).val : ℝ) + 1 ≤ (a i).val := by exact_mod_cast h
    linarith [le_abs_self (((a i).val : ℝ) - (b i).val)]

/-- Any strictly smaller cover must contain at least `(m+1)^k` sites.
The candidate sites can be anywhere in the ambient latent space. -/
theorem vertex_hole {k m : ℕ} (hm : 0 < m) (s : Finset (Fin k → ℝ))
    (hcard : s.card < (m + 1) ^ k) :
    ∃ a : Fin k → Fin (m + 1), ∀ y ∈ s, 1 / (2 * (m : ℝ)) ≤ dist (vertex a) y := by
  classical
  by_contra! h
  choose site hmem hdist using h
  let pick (a : Fin k → Fin (m + 1)) : s := ⟨site a, hmem a⟩
  have hinj : Function.Injective pick := by
    intro a b heq
    by_contra hne
    have hs : site a = site b := congrArg Subtype.val heq
    have ht := dist_triangle_right (vertex a) (vertex b) (site b)
    have ha := hdist a
    rw [hs] at ha
    have hsep := vertex_separation hm hne
    have hid : 1 / (m : ℝ) = 1 / (2 * m) + 1 / (2 * m) := by ring
    linarith [hdist b]
  have hc := Fintype.card_le_of_injective pick hinj
  simp at hc
  omega


/-- A network chosen solely from the grid labels realizes the sharp uniform
bound on the cube and is globally Lipschitz in the latent coordinates. -/
theorem center_relu_decoder {k m : ℕ} (hm : 0 < m) (K : ℝ≥0)
    (v : (Fin k → Fin m) → ℝ) :
    ∃ net : IndexedMLP k 1 (1 + Nat.clog 2 k + Nat.clog 2 (m ^ k)),
      net.hiddenUnits ≤ 48 * max 1 k * m ^ k ∧
      LipschitzWith K (fun x => net.eval relu x 0) ∧
      ∀ (g : (Fin k → ℝ) → ℝ) (η : ℝ), LipschitzOnWith K g (cube k) →
        (∀ a, |g (center a) - v a| ≤ η) → ∀ z ∈ cube k,
        |net.eval relu z 0 - g z| ≤ (K : ℝ) / (2 * m) + η := by
  classical
  let S : Finset (Fin k → ℝ) := Finset.univ.image (@center k m)
  have hc : S.card = m ^ k := by simp [S, Finset.card_image_of_injective _ (center_injective hm)]
  have hn : S.Nonempty := Finset.card_pos.mp (hc ▸ pow_pos hm k)
  let labels := Function.extend (@center k m) v 0
  have hsub : (S : Set _) ⊆ cube k := by
    intro z hz
    obtain ⟨a, _, rfl⟩ := Finset.mem_image.mp hz
    exact center_mem hm a
  have hcover (x) (hx : x ∈ cube k) : ∃ z ∈ S, dist x z ≤ 1 / (2 * (m : ℝ)) := by
    obtain ⟨a, ha⟩ := center_cover hm hx
    exact ⟨center a, Finset.mem_image_of_mem _ (Finset.mem_univ _), ha⟩
  have hdecoder := LipschitzRecovery.finite_cover_uat hn hsub hcover K labels
  rw [hc] at hdecoder
  obtain ⟨net, hsize, hlip, heval⟩ := hdecoder
  refine ⟨net, hsize, hlip, fun g η hg hv z hz => ?_⟩
  have hlabels (x) (hx : x ∈ S) : |g x - labels x| ≤ η := by
    obtain ⟨a, _, rfl⟩ := Finset.mem_image.mp hx
    simpa [labels, (center_injective hm).extend_apply] using hv a
  simpa [div_eq_mul_inv] using heval g η hg hlabels z hz

/-- A known affine encoder incurs zero extra hidden units or depth. Its feature
error is charged to the Lipschitz constant, including outside the latent cube. -/
theorem affine_feature_recovery {d k m : ℕ} (hm : 0 < m) (K : ℝ≥0)
    (E : AffineParams d k) (v : (Fin k → Fin m) → ℝ) :
    ∃ net : IndexedMLP d 1 (1 + Nat.clog 2 k + Nat.clog 2 (m ^ k)),
      net.hiddenUnits ≤ 48 * max 1 k * m ^ k ∧
      ∀ (g : (Fin k → ℝ) → ℝ) (η : ℝ), LipschitzOnWith K g (cube k) →
        (∀ a, |g (center a) - v a| ≤ η) → ∀ x z, z ∈ cube k →
        |net.eval relu x 0 - g z| ≤ (K : ℝ) / (2 * m) + η + K * dist (E.eval x) z := by
  obtain ⟨p, hp, hlip, heval⟩ := center_relu_decoder hm K v
  refine ⟨p.comp (.affine E), ?_, fun g η hg hv x z hz => ?_⟩
  · simpa [IndexedMLP.hiddenUnits_comp, IndexedMLP.hiddenUnits] using hp
  rw [IndexedMLP.eval_comp, IndexedMLP.eval_affine]
  have hl := hlip.dist_le_mul (E.eval x) z
  rw [Real.dist_eq] at hl
  have ht := abs_sub_le (p.eval relu (E.eval x) 0) (p.eval relu z 0) (g z)
  linarith [heval g η hg hv z hz]


/-- A deterministic adaptive observation policy. The state can include the
entire history. The policy and its state space have no continuity restriction. -/
structure SamplingPolicy (X State : Type*) where
  query : State → X
  update : State → ℝ → State

/-- State after a prescribed number of adaptive queries to an observation oracle. -/
def SamplingPolicy.run {X State : Type*} (P : SamplingPolicy X State)
    (obs : X → ℝ) (start : State) : ℕ → State
  | 0 => start
  | t + 1 => P.update (P.run obs start t) (obs (P.query (P.run obs start t)))

/-- No deterministic adaptive strategy with fewer than `(m+1)^k` observations
can improve the center-grid guarantee. Only surjectivity onto the latent cube
is needed. Queries may be made outside the evaluation domain, and the final
estimator may be arbitrary. The observation error is bounded everywhere. -/
theorem adaptive_feature_lower {X State : Type*} {k m N : ℕ} (hm : 0 < m)
    (hN : 0 < N) (hbudget : N < (m + 1) ^ k) (K : ℝ≥0) {η : ℝ} (hη : 0 ≤ η)
    (A : Set X) (E : X → Fin k → ℝ) (honto : Set.SurjOn E A (cube k))
    (P : SamplingPolicy X State) (start : State) (read : State → X → ℝ) :
    ∃ (g : (Fin k → ℝ) → ℝ) (obs : X → ℝ) (x : X), x ∈ A ∧ LipschitzWith K g ∧
      (∀ z, |g (E z) - obs z| ≤ η) ∧
      (K : ℝ) / (2 * m) + η ≤ |read (P.run obs start N) x - g (E x)| := by
  classical
  let trajectory (t : ℕ) := P.run 0 start t
  let site (t : Fin N) := E (P.query (trajectory t.val))
  let S := Finset.univ.image site
  have hmem (t : Fin N) : site t ∈ S := Finset.mem_image_of_mem _ (Finset.mem_univ _)
  have hne : (S : Set (Fin k → ℝ)).Nonempty := Finset.coe_nonempty.mpr ⟨_, hmem ⟨0, hN⟩⟩
  have hcard : S.card ≤ N := by
    simpa [S] using (Finset.card_image_le (s := Finset.univ) (f := site))
  obtain ⟨a, ha⟩ := vertex_hole hm S (hcard.trans_lt hbudget)
  obtain ⟨x, hx, hex⟩ := honto (vertex_mem hm a)
  have hdist : 1 / (2 * (m : ℝ)) ≤ Metric.infDist (vertex a) (S : Set _) :=
    (Metric.le_infDist hne).mpr fun y hy => ha y hy
  obtain ⟨g, hg, hgS, hgap⟩ := LipschitzRecovery.sampling_lower_bound (S : Set _) K hη
    (fun _ _ => read (trajectory N) x) (vertex a)
  let obs (z : X) : ℝ := if E z ∈ S then 0 else g (E z)
  have hnoise (z : X) : |g (E z) - obs z| ≤ η := by
    by_cases hz : E z ∈ S
    · simpa [obs, hz] using hgS _ hz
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
  refine ⟨g, obs, x, hx, hg, hnoise, ?_⟩
  rw [hrun N le_rfl, hex]
  apply le_trans _ hgap
  rw [div_eq_mul_inv]
  gcongr
  simpa only [one_div] using hdist


/-- For any physical domain projecting onto exactly the latent cube, the
nonadaptive grid uses at most the budget and achieves the exact adaptive
worst-case error. The fitted network receives only the table of observed values. -/
theorem intrinsic_minimax {d k m N : ℕ} (hm : 0 < m)
    (hused : m ^ k ≤ N) (hbudget : N < (m + 1) ^ k) (K : ℝ≥0) {η : ℝ} (hη : 0 ≤ η)
    (A : Set (Fin d → ℝ)) (E : AffineParams d k) (himage : E.eval '' A = cube k) :
    (∃ (sites : (Fin k → Fin m) → Fin d → ℝ)
       (fit : ((Fin k → Fin m) → ℝ) → IndexedMLP d 1 (1 + Nat.clog 2 k + Nat.clog 2 (m ^ k))),
       Fintype.card (Fin k → Fin m) ≤ N ∧ Function.Injective sites ∧
       (∀ a, sites a ∈ A) ∧ ∀ v, (fit v).hiddenUnits ≤ 48 * max 1 k * m ^ k ∧
       ∀ g, LipschitzOnWith K g (cube k) → (∀ a, |g (E.eval (sites a)) - v a| ≤ η) →
       ∀ x ∈ A, |(fit v).eval relu x 0 - g (E.eval x)| ≤ (K : ℝ) / (2 * m) + η) ∧
    (∀ {State : Type} (P : SamplingPolicy (Fin d → ℝ) State) (start : State)
       (read : State → (Fin d → ℝ) → ℝ),
       ∃ (g : (Fin k → ℝ) → ℝ) (obs : (Fin d → ℝ) → ℝ) (x : Fin d → ℝ),
       x ∈ A ∧ LipschitzWith K g ∧ (∀ z, |g (E.eval z) - obs z| ≤ η) ∧
       (K : ℝ) / (2 * m) + η ≤ |read (P.run obs start N) x - g (E.eval x)|) := by
  classical
  have hsur : Set.SurjOn E.eval A (cube k) := himage.ge
  constructor
  · choose sites hsite he using fun a : Fin k → Fin m => hsur (center_mem hm a)
    choose fit hsize hfit using affine_feature_recovery hm K E
    refine ⟨sites, fit, by simpa using hused, ?_, hsite, fun v => ⟨hsize v, ?_⟩⟩
    · intro a b hab
      exact center_injective hm ((he a).symm.trans ((congrArg E.eval hab).trans (he b)))
    intro g hg hv x hx
    have hx' : E.eval x ∈ cube k := himage ▸ Set.mem_image_of_mem E.eval hx
    have hv' (a) := hv a
    simp only [he] at hv'
    simpa using hfit v g η hg hv' x (E.eval x) hx'
  · intro State P start read
    exact adaptive_feature_lower hm ((pow_pos hm k).trans_le hused) hbudget K hη A E.eval
      hsur P start read

end
end RigorousNN.FNN.CubeRecovery
