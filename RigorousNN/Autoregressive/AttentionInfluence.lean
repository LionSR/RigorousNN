/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SoftmaxMargin
public import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Dilution of a single-token change in bounded causal softmax stacks

A causal layer mixes its current state and its full-prefix softmax summaries
through a Lipschitz local update. Scores, values and their Lipschitz constants
are uniformly bounded on the chosen state space. Positions may enter all maps.
The layer sensitivity obeys a positive causal averaging inequality. A discrete
Hardy estimate then controls the propagation of a change in the first token.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Influence

variable {X : Type*} [PseudoMetricSpace X]

/-- One scalar value coordinate of a head. A shared distribution for several
value coordinates is the special case in which their score functions coincide. -/
structure Head (X : Type*) [PseudoMetricSpace X] where
  score : ℕ → ℕ → X → X → ℝ
  value : ℕ → X → ℝ
  scoreBound : ℝ
  valBound : ℝ
  scoreLip : ℝ
  valLip : ℝ
  valBound_nonneg : 0 ≤ valBound
  scoreLip_nonneg : 0 ≤ scoreLip
  valLip_nonneg : 0 ≤ valLip
  score_bounded : ∀ i j a b, |score i j a b| ≤ scoreBound
  val_bounded : ∀ j a, |value j a| ≤ valBound
  score_lipschitz : ∀ i j a a' b b',
    |score i j a b - score i j a' b'| ≤ scoreLip * (dist a a' + dist b b')
  val_lipschitz : ∀ j a b, |value j a - value j b| ≤ valLip * dist a b

/-- A conventional learned dot-product head with coordinatewise bounded and
Lipschitz query, key and scalar value maps. All maps may depend on position. -/
structure DotParameters (X : Type*) [PseudoMetricSpace X] (d : ℕ) where
  query : ℕ → X → Fin d → ℝ
  key : ℕ → X → Fin d → ℝ
  value : ℕ → X → ℝ
  queryBound : ℝ
  keyBound : ℝ
  valueBound : ℝ
  queryLip : ℝ
  keyLip : ℝ
  valueLip : ℝ
  nonneg : 0 ≤ queryBound ∧ 0 ≤ keyBound ∧ 0 ≤ valueBound ∧
    0 ≤ queryLip ∧ 0 ≤ keyLip ∧ 0 ≤ valueLip
  query_bound : ∀ i x r, |query i x r| ≤ queryBound
  key_bound : ∀ j x r, |key j x r| ≤ keyBound
  value_bound : ∀ j x, |value j x| ≤ valueBound
  query_lip : ∀ i x y r, |query i x r - query i y r| ≤ queryLip * dist x y
  key_lip : ∀ j x y r, |key j x r - key j y r| ≤ keyLip * dist x y
  value_lip : ∀ j x y, |value j x - value j y| ≤ valueLip * dist x y

/-- The causal influence bounds apply directly to an ordinary finite-width
dot-product attention head. Scaling by 1/sqrt(d) can be absorbed in either projection. -/
noncomputable def DotParameters.head {d : ℕ} (p : DotParameters X d) : Head X where
  score := fun i j a b => ∑ r, p.query i a r * p.key j b r
  value := p.value
  scoreBound := d * (p.queryBound * p.keyBound)
  valBound := p.valueBound
  scoreLip := d * (p.queryLip * p.keyBound + p.queryBound * p.keyLip)
  valLip := p.valueLip
  valBound_nonneg := p.nonneg.2.2.1
  scoreLip_nonneg := by
    obtain ⟨hQ, hK, _, hLQ, hLK, _⟩ := p.nonneg
    positivity
  valLip_nonneg := p.nonneg.2.2.2.2.2
  score_bounded := by
    intro i j a b
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ _r : Fin d, p.queryBound * p.keyBound := Finset.sum_le_sum fun r _ => by
        rw [abs_mul]
        exact mul_le_mul (p.query_bound i a r) (p.key_bound j b r) (abs_nonneg _) p.nonneg.1
      _ = _ := by simp
  val_bounded := p.value_bound
  score_lipschitz := by
    intro i j a a' b b'
    obtain ⟨hQ, hK, _, hLQ, hLK, _⟩ := p.nonneg
    rw [← Finset.sum_sub_distrib]
    let D := dist a a' + dist b b'
    let L := p.queryLip * p.keyBound + p.queryBound * p.keyLip
    calc
      _ ≤ ∑ r, |p.query i a r * p.key j b r - p.query i a' r * p.key j b' r| :=
        Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _r : Fin d, L * D := Finset.sum_le_sum fun r _ => by
        rw [show p.query i a r * p.key j b r - p.query i a' r * p.key j b' r =
          (p.query i a r - p.query i a' r) * p.key j b r +
            p.query i a' r * (p.key j b r - p.key j b' r) by ring]
        apply (abs_add_le ..).trans
        simp only [abs_mul]
        have h₁ := mul_le_mul (p.query_lip i a a' r) (p.key_bound j b r)
          (abs_nonneg _) (mul_nonneg hLQ dist_nonneg)
        have h₂ := mul_le_mul (p.query_bound i a' r) (p.key_lip j b b' r)
          (abs_nonneg _) hQ
        dsimp [L, D]
        nlinarith only [h₁, h₂,
          mul_nonneg (mul_nonneg hLQ hK) (dist_nonneg (x := b) (y := b')),
          mul_nonneg (mul_nonneg hQ hLK) (dist_nonneg (x := a) (y := a'))]
      _ = _ := by simp [L, D, mul_assoc]
  val_lipschitz := p.value_lip

/-- Evaluate this coordinate on the inclusive prefix ending at position `t`. -/
noncomputable def Head.eval (h : Head X) (seq : ℕ → X) (t : ℕ) : ℝ :=
  softmaxAverage (fun j : Fin (t + 1) => h.score t j.val (seq t) (seq j.val))
    (fun j => h.value j.val (seq j.val))

/-- The scalar amplification factor in the one-layer influence inequality. -/
noncomputable def Head.gain (h : Head X) : ℝ :=
  (Real.exp h.scoreBound / Real.exp (-h.scoreBound)) * (h.valLip + 2 * h.valBound * h.scoreLip)

theorem Head.gain_nonneg (h : Head X) : 0 ≤ h.gain := by
  unfold gain
  positivity [h.valLip_nonneg, h.valBound_nonneg, h.scoreLip_nonneg]

/-- Average distance between the two prefixes, including their last position. -/
noncomputable def meanDistance (s u : ℕ → X) (t : ℕ) : ℝ :=
  (∑ j : Fin (t + 1), dist (s j.val) (u j.val)) / (t + 1 : ℕ)

theorem meanDistance_nonneg (s u : ℕ → X) (t : ℕ) : 0 ≤ meanDistance s u t := by
  exact div_nonneg (Finset.sum_nonneg fun _ _ => dist_nonneg) (by positivity)

private theorem abs_exp_sub {a b B : ℝ} (ha : a ≤ B) (hb : b ≤ B) :
    |Real.exp a - Real.exp b| ≤ Real.exp B * |a - b| := by
  have mono (x y : ℝ) (hxy : x ≤ y) (hy : y ≤ B) :
      Real.exp y - Real.exp x ≤ Real.exp B * (y - x) := by
    have h₁ := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (x - y)) (Real.exp_pos y).le
    rw [← Real.exp_add, add_sub_cancel] at h₁
    have h₂ := mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr hy) (sub_nonneg.mpr hxy)
    linarith only [h₁, h₂]
  rcases le_total a b with h | h
  · rw [abs_of_nonpos (sub_nonpos.mpr (Real.exp_le_exp.mpr h)), abs_of_nonpos (sub_nonpos.mpr h),
      neg_sub, neg_sub]
    exact mono a b h hb
  · rw [abs_of_nonneg (sub_nonneg.mpr (Real.exp_le_exp.mpr h)), abs_of_nonneg (sub_nonneg.mpr h)]
    exact mono b a h ha

private theorem centered (n : ℕ) (w v : Fin (n + 1) → ℝ) (hw : 0 < ∑ j, w j) :
    ∑ j, w j * (v j - (∑ i, w i * v i) / ∑ i, w i) = 0 := by
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
  field_simp
  simp

/-- A normalized softmax coordinate can react to its current query and to the
average change across the visible prefix, with explicit constants. -/
theorem Head.influence (h : Head X) (s u : ℕ → X) (t : ℕ) :
    |h.eval s t - h.eval u t| ≤ h.gain * (dist (s t) (u t) + meanDistance s u t) := by
  let ds := dist (s t) (u t)
  let d (j : Fin (t + 1)) := dist (s j) (u j)
  let score (seq : ℕ → X) (j : Fin (t + 1)) := h.score t j (seq t) (seq j)
  let wt (seq : ℕ → X) (j : Fin (t + 1)) := Real.exp (score seq j)
  let v (seq : ℕ → X) (j : Fin (t + 1)) := h.value j (seq j)
  let Z (seq : ℕ → X) := ∑ j, wt seq j
  let y (seq : ℕ → X) := (∑ j, wt seq j * v seq j) / Z seq
  let A := Real.exp h.scoreBound
  let a := Real.exp (-h.scoreBound)
  let L := h.valLip + 2 * h.valBound * h.scoreLip
  let N : ℝ := (t + 1 : ℕ)
  have hw (seq : ℕ → X) (j : Fin (t + 1)) : 0 < wt seq j := Real.exp_pos _
  have hb (seq : ℕ → X) (j : Fin (t + 1)) : a ≤ wt seq j ∧ wt seq j ≤ A := by
    have hs := abs_le.mp (h.score_bounded t j (seq t) (seq j))
    exact ⟨Real.exp_le_exp.mpr hs.1, Real.exp_le_exp.mpr hs.2⟩
  have hZ (seq : ℕ → X) : 0 < Z seq :=
    Finset.sum_pos (fun j _ => hw seq j) Finset.univ_nonempty
  have ha : 0 < a := Real.exp_pos _
  have hN : 0 < N := by dsimp [N]; positivity
  have hden : N * a ≤ Z s := by
    calc
      _ = ∑ _j : Fin (t + 1), a := by simp [N]
      _ ≤ _ := Finset.sum_le_sum fun j _ => (hb s j).1
  have hy : |y u| ≤ h.valBound := by
    rw [show y u = _ from rfl, abs_div, abs_of_pos (hZ u), div_le_iff₀ (hZ u)]
    calc
      _ ≤ ∑ j, |wt u j * v u j| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ j, wt u j * h.valBound := Finset.sum_le_sum fun j _ => by
        rw [abs_mul, abs_of_pos (hw u j)]
        exact mul_le_mul_of_nonneg_left (h.val_bounded ..) (hw u j).le
      _ = _ := by rw [← Finset.sum_mul, mul_comm]
  have hwt (j : Fin (t + 1)) : |wt s j - wt u j| ≤ A * (h.scoreLip * (ds + d j)) := by
    refine (abs_exp_sub (abs_le.mp (h.score_bounded t j (s t) (s j))).2
      (abs_le.mp (h.score_bounded t j (u t) (u j))).2).trans ?_
    exact mul_le_mul_of_nonneg_left (h.score_lipschitz ..) (Real.exp_pos _).le
  let term j := wt s j * (v s j - v u j) + (wt s j - wt u j) * (v u j - y u)
  have ht (j : Fin (t + 1)) : |term j| ≤ A * L * (ds + d j) := by
    have hd : d j ≤ ds + d j := le_add_of_nonneg_left dist_nonneg
    have hδ : 0 ≤ ds + d j := add_nonneg dist_nonneg dist_nonneg
    have hv : |v s j - v u j| ≤ h.valLip * (ds + d j) :=
      (h.val_lipschitz ..).trans (mul_le_mul_of_nonneg_left hd h.valLip_nonneg)
    have hcenter : |v u j - y u| ≤ 2 * h.valBound :=
      (abs_sub _ _).trans (by linarith [h.val_bounded j (u j)])
    calc
      _ ≤ |wt s j * (v s j - v u j)| + |(wt s j - wt u j) * (v u j - y u)| := abs_add_le ..
      _ ≤ A * (h.valLip * (ds + d j)) + (A * (h.scoreLip * (ds + d j))) * (2 * h.valBound) := by
        simp only [abs_mul, abs_of_pos (hw s j)]
        exact add_le_add (mul_le_mul (hb s j).2 hv (abs_nonneg _) (Real.exp_pos _).le)
          (mul_le_mul (hwt j) hcenter (abs_nonneg _)
            (mul_nonneg (Real.exp_pos _).le (mul_nonneg h.scoreLip_nonneg hδ)))
      _ = _ := by dsimp [L]; ring
  have hid : Z s * (y s - y u) = ∑ j, term j := by
    have he (j : Fin (t + 1)) : term j = wt s j * (v s j - y u) - wt u j * (v u j - y u) := by
      dsimp [term]; ring
    rw [Finset.sum_congr rfl (fun j _ => he j), Finset.sum_sub_distrib,
      show ∑ j, wt u j * (v u j - y u) = 0 from centered t (wt u) (v u) (hZ u), sub_zero]
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
    congr 1
    change Z s * ((∑ j, wt s j * v s j) / Z s) = _
    field_simp [(hZ s).ne']
  have hnum : Z s * |y s - y u| ≤ A * L * (N * ds + ∑ j, d j) := by
    calc
      _ = |∑ j, term j| := by rw [← hid, abs_mul, abs_of_pos (hZ s)]
      _ ≤ ∑ j, |term j| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ j, A * L * (ds + d j) := Finset.sum_le_sum fun j _ => ht j
      _ = _ := by simp [← Finset.mul_sum, Finset.sum_add_distrib, N]
  have hres := (mul_le_mul_of_nonneg_right hden (abs_nonneg (y s - y u))).trans hnum
  change |y s - y u| ≤ (A / a) * L * (ds + (∑ j, d j) / N)
  calc
    _ ≤ (A * L * (N * ds + ∑ j, d j)) / (N * a) := (le_div_iff₀ (mul_pos hN ha)).mpr
      (by rwa [mul_comm] at hres)
    _ = _ := by field_simp [ha.ne', hN.ne']



/-- A full-prefix causal multihead block, including its residual path and
position-dependent local feedforward map. For each finite head vector the
local update is Lipschitz in the coordinate maximum norm. -/
structure Layer (X : Type*) [PseudoMetricSpace X] where
  channels : ℕ
  heads : Fin channels → Head X
  combine : ℕ → X → (Fin channels → ℝ) → X
  headBound : ℝ
  combineLip : ℝ
  headBound_nonneg : 0 ≤ headBound
  combineLip_nonneg : 0 ≤ combineLip
  gain_le : ∀ h, (heads h).gain ≤ headBound
  combine_lipschitz : ∀ i a b v w δ, 0 ≤ δ → (∀ h, |v h - w h| ≤ δ) →
    dist (combine i a v) (combine i b w) ≤ combineLip * (dist a b + δ)

noncomputable def Layer.eval (layer : Layer X) (seq : ℕ → X) (t : ℕ) : X :=
  layer.combine t (seq t) (fun h => (layer.heads h).eval seq t)

def Layer.gain (layer : Layer X) : ℝ := layer.combineLip * (1 + layer.headBound)

theorem Layer.gain_nonneg (layer : Layer X) : 0 ≤ layer.gain := by
  unfold gain
  positivity [layer.combineLip_nonneg, layer.headBound_nonneg]

theorem Layer.influence (layer : Layer X) (s u : ℕ → X) (t : ℕ) :
    dist (layer.eval s t) (layer.eval u t) ≤
      layer.gain * (dist (s t) (u t) + meanDistance s u t) := by
  let D := dist (s t) (u t) + meanDistance s u t
  have hD : 0 ≤ D := add_nonneg dist_nonneg (meanDistance_nonneg ..)
  have hr := layer.combine_lipschitz t (s t) (u t)
    (fun h => (layer.heads h).eval s t) (fun h => (layer.heads h).eval u t)
    (layer.headBound * D) (mul_nonneg layer.headBound_nonneg hD) fun h =>
      ((layer.heads h).influence s u t).trans (mul_le_mul_of_nonneg_right (layer.gain_le h) hD)
  refine hr.trans ?_
  rw [gain, mul_assoc]
  apply mul_le_mul_of_nonneg_left _ layer.combineLip_nonneg
  rw [add_mul, one_mul]
  dsimp [D]; linarith [meanDistance_nonneg s u t]

/-- Ordinary causal layers evaluated in the specified order up to depth D. -/
noncomputable def stack (layers : ℕ → Layer X) (seq : ℕ → X) : ℕ → ℕ → X
  | 0 => seq
  | d + 1 => (layers d).eval (stack layers seq d)

private theorem inv_sqrt_step (j : ℕ) :
    1 / Real.sqrt (j + 1 : ℕ) ≤ 2 * (Real.sqrt (j + 1 : ℕ) - Real.sqrt j) := by
  let y := Real.sqrt (j + 1 : ℕ)
  let x := Real.sqrt j
  have hy : 0 < y := Real.sqrt_pos.mpr (by positivity)
  have hxy : x ≤ y := Real.sqrt_le_sqrt (by exact_mod_cast Nat.le_succ j)
  have hs : (y - x) * (y + x) = 1 := by
    have hs₁ := Real.sq_sqrt (show (0 : ℝ) ≤ (j + 1 : ℕ) by positivity)
    have hs₂ := Real.sq_sqrt (show (0 : ℝ) ≤ j by positivity)
    push_cast at hs₁
    dsimp [x, y]; push_cast; nlinarith only [hs₁, hs₂]
  change 1 / y ≤ 2 * (y - x)
  rw [div_le_iff₀ hy, ← hs]
  nlinarith only [mul_le_mul_of_nonneg_left hxy (sub_nonneg.mpr hxy)]

private theorem sum_inv_sqrt (n : ℕ) :
    (∑ j ∈ Finset.range n, 1 / Real.sqrt (j + 1 : ℕ)) ≤ 2 * Real.sqrt n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ]
    linarith only [ih, inv_sqrt_step n]

private theorem meanDistance_le {s u : ℕ → X} {E : ℝ} (hE : 0 ≤ E)
    (he : ∀ j, dist (s j) (u j) ≤ E / Real.sqrt (j + 1 : ℕ)) (t : ℕ) :
    meanDistance s u t ≤ (2 * E) / Real.sqrt (t + 1 : ℕ) := by
  let N : ℝ := t + 1
  have hn : 0 < N := by dsimp [N]; positivity
  have hs := Real.sq_sqrt hn.le
  have hs' := Real.sqrt_pos.mpr hn
  have hsum : (∑ j : Fin (t + 1), dist (s j) (u j)) ≤ E * (2 * Real.sqrt N) := by
    calc
      _ ≤ ∑ j : Fin (t + 1), E * (1 / Real.sqrt (j.val + 1 : ℕ)) :=
        Finset.sum_le_sum fun j _ => (he j.val).trans_eq (by ring)
      _ = E * ∑ j ∈ Finset.range (t + 1), 1 / Real.sqrt (j + 1 : ℕ) := by
        rw [← Finset.mul_sum, Fin.sum_univ_eq_sum_range (fun j => 1 / Real.sqrt (j + 1 : ℕ))]
      _ ≤ _ := mul_le_mul_of_nonneg_left (by simpa [N] using sum_inv_sqrt (t + 1)) hE
  change (∑ j : Fin (t + 1), dist (s j) (u j)) / ((t + 1 : ℕ) : ℝ) ≤ _
  push_cast
  change _ / N ≤ (2 * E) / Real.sqrt N
  rw [div_le_div_iff₀ hn hs']
  calc
    _ ≤ (E * (2 * Real.sqrt N)) * Real.sqrt N := mul_le_mul_of_nonneg_right hsum hs'.le
    _ = _ := by rw [show E * (2 * Real.sqrt N) * Real.sqrt N = 2 * E * (Real.sqrt N)^2 by ring, hs]

/-- Changing the first token by distance E changes any depth-D output at
position t by at most E times (3K)^D / sqrt(t+1), provided all layer gains
are bounded by K. All later input embeddings may depend on position. -/
theorem stack_single_token_influence (layers : ℕ → Layer X) {K : ℝ} (hK : 0 ≤ K)
    (depth : ℕ) (hg : ∀ l < depth, (layers l).gain ≤ K) (s u : ℕ → X)
    (hsame : ∀ j, j ≠ 0 → s j = u j) (t : ℕ) :
    dist (stack layers s depth t) (stack layers u depth t) ≤
      dist (s 0) (u 0) * (3 * K) ^ depth / Real.sqrt (t + 1 : ℕ) := by
  induction depth generalizing t with
  | zero =>
    by_cases ht : t = 0
    · simp [ht, stack]
    · simp [stack, hsame t ht, div_nonneg dist_nonneg (Real.sqrt_nonneg _)]
  | succ depth ih =>
    let E := dist (s 0) (u 0) * (3 * K) ^ depth
    have hE : 0 ≤ E := mul_nonneg dist_nonneg (pow_nonneg (by linarith) _)
    have ha (j : ℕ) : dist (stack layers s depth j) (stack layers u depth j) ≤
        E / Real.sqrt (j + 1 : ℕ) := ih (fun l hl => hg l (by omega)) j
    have hb := meanDistance_le hE ha t
    have hn := add_nonneg (dist_nonneg (x := stack layers s depth t) (y := stack layers u depth t))
      (meanDistance_nonneg (stack layers s depth) (stack layers u depth) t)
    calc
      _ ≤ _ := (layers depth).influence (stack layers s depth) (stack layers u depth) t
      _ ≤ K * (E / Real.sqrt (t + 1 : ℕ) + (2 * E) / Real.sqrt (t + 1 : ℕ)) :=
        mul_le_mul (hg depth (by omega)) (add_le_add (ha t) hb) hn hK
      _ = _ := by dsimp [E]; rw [pow_succ]; ring


/-- A fixed positive output separation forces depth to grow at least
logarithmically in context length when the layer gains stay bounded. -/
theorem log_depth_required (layers : ℕ → Layer X) {K margin : ℝ} (hK : 1 < 3 * K)
    (depth : ℕ) (hg : ∀ l < depth, (layers l).gain ≤ K) (s u : ℕ → X)
    (hsame : ∀ j, j ≠ 0 → s j = u j) (t : ℕ) (hm : 0 < margin) (he : 0 < dist (s 0) (u 0))
    (hout : margin ≤ dist (stack layers s depth t) (stack layers u depth t)) :
    Real.log (margin * Real.sqrt (t + 1 : ℕ) / dist (s 0) (u 0)) / Real.log (3 * K) ≤ depth := by
  have hs : 0 < Real.sqrt (t + 1 : ℕ) := Real.sqrt_pos.mpr (by positivity)
  have hi := (le_div_iff₀ hs).mp
    (hout.trans (stack_single_token_influence layers (by linarith) depth hg s u hsame t))
  have hratio : margin * Real.sqrt (t + 1 : ℕ) / dist (s 0) (u 0) ≤ (3 * K) ^ depth :=
    (div_le_iff₀ he).mpr (by linarith only [hi])
  rw [div_le_iff₀ (Real.log_pos hK), ← Real.log_pow]
  exact Real.log_le_log (div_pos (mul_pos hm hs) he) hratio

end RigorousNN.Autoregressive.Influence
