/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Evidence.CollisionStack
import RigorousNN.FNN.FeatureInterpolation

/-!
# Exact query observables under within-class permutation symmetry

The collision obstruction in `CollisionStack` is complete for binary payloads.
A single native full-mask linear or softmax attention head exposes the histogram
of every public class. A common native nonlinear feature bank with one feature
per possible histogram then interpolates every accessible real-valued observable,
varying only the linear readout. This number is necessary for any fixed dictionary
whose linear readouts realize all such labels. The width lower bound allows an
arbitrary fixed feature extractor and applies only to simultaneous interpolation
by changing the linear coefficients.
-/

namespace RigorousNN.Autoregressive.Evidence.HistogramRepresentation

open scoped BigOperators
open CollisionStack

variable {k N : ℕ}

/-- Query embedding with constant score channel. -/
def query (k : ℕ) : Fin (k + 1) → ℝ := Fin.cases 1 (fun _ => 0)

/-- Class-tagged Boolean record embedding. -/
def record (g : Fin k) (b : Bool) : Fin (k + 1) → ℝ :=
  Fin.cases 1 (fun j => if j = g ∧ b = true then 1 else 0)

/-- Read the constant channel for scores and all class features as values. -/
def countHead (k : ℕ) : NN.AttentionHead (k + 1) 1 k where
  WQ := fun _ i => if i = 0 then 1 else 0
  WK := fun _ i => if i = 0 then 1 else 0
  WV := fun j i => if j.succ = i then 1 else 0

/-- A full-mask linear attention layer with one head. -/
def countLayer (k N : ℕ) : NN.SeqLayer (N + 1) (k + 1) (k + 1) :=
  .linearAttention (NN.fullMask _) (fun _ : Fin 1 => countHead k)
    (fun i _ j => if i = j.succ then 1 else 0)

/-- Every position sees the same full mask. -/
theorem countLayer_equivariant : (countLayer k N).IsPermEquivariant := rfl

private lemma score_eq (u v : Fin (k + 1) → ℝ) (hu : u 0 = 1) (hv : v 0 = 1) :
    (countHead k).score u v = 1 := by
  simp [countHead, NN.AttentionHead.score, hu, hv]

private lemma value_eq (u : Fin (k + 1) → ℝ) (j : Fin k) :
    (countHead k).value u j = u j.succ := by
  simp [countHead, NN.AttentionHead.value]

variable (n : Fin k → ℕ) (e : ((g : Fin k) × Fin (n g)) ≃ Fin N)

private lemma encode_zero_coord (x : Document n) (t : Fin (N + 1)) :
    encode n e (query k) record x t 0 = 1 := by
  refine Fin.cases ?_ (fun i => ?_) t <;> simp [encode, query, record]

/-- A single full-mask raw-score head returns every class count, at every token.
The first channel supplies the constant score; each of the other channels stores
one ordinary integer count as a real. -/
theorem countLayer_eval (x : Document n) (t : Fin (N + 1)) (j : Fin k) :
    (countLayer k N).eval (encode n e (query k) record x) t j.succ =
    ((counts n x j).val : ℝ) := by
  simp only [countLayer, NN.SeqLayer.eval_linearAttention, Fin.sum_univ_one,
    Fin.succ_inj, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true,
    NN.AttentionHead.attendLinear, NN.fullMask,
    score_eq _ _ (encode_zero_coord n e x _) (encode_zero_coord n e x _),
    value_eq]
  rw [Fin.sum_univ_succ]
  simp only [encode, Fin.cases_zero, Fin.cases_succ, query, zero_add, record]
  let f (a : (g : Fin k) × Fin (n g)) : ℝ := if j = a.1 ∧ x a.1 a.2 = true then 1 else 0
  change (∑ i, f (e.symm i)) = _
  rw [Equiv.sum_comp e.symm, Fintype.sum_sigma]
  change (∑ g, ∑ i : Fin (n g), (if j = g ∧ x g i = true then 1 else 0 : ℝ)) = _
  rw [Finset.sum_eq_single j]
  · simp [counts]
  · intro b _ hbj
    simp [Ne.symm hbj]
  · simp

/-- The real-valued histogram present in the output channels. -/
def countVector (n : Fin k → ℕ) : ((g : Fin k) → Fin (n g + 1)) ↪ (Fin (k + 1) → ℝ) where
  toFun a := Fin.cases 0 fun j => (a j).val
  inj' := by
    intro a b h
    funext j
    apply Fin.ext
    have hj : ((a j).val : ℝ) = ((b j).val : ℝ) := congrFun h j.succ
    exact_mod_cast hj

/-- The full output vector coincides with the encoded class histogram. -/
theorem countLayer_state (x : Document n) (t : Fin (N + 1)) :
    (countLayer k N).eval (encode n e (query k) record x) t = countVector n (counts n x) := by
  funext j
  refine Fin.cases ?_ (fun i => countLayer_eval n e x t i) j
  change (countLayer k N).eval _ t 0 = 0
  simp [countLayer, NN.SeqLayer.eval_linearAttention, Ne.symm (Fin.succ_ne_zero _)]

/-- A zero-score softmax variant uses the uniform distribution. Since the
sequence length is fixed, its output projection rescales the mean into a sum. -/
def softCountLayer (k N : ℕ) : NN.SeqLayer (N + 1) (k + 1) (k + 1) :=
  .attention (NN.fullMask _)
    (fun _ : Fin 1 => { countHead k with WQ := fun _ _ => 0 })
    (fun i _ j => if i = j.succ then (N : ℝ) + 1 else 0)

/-- Softmax attention produces exactly the same histogram vector. -/
theorem softCountLayer_state (x : Document n) (t : Fin (N + 1)) :
    (softCountLayer k N).eval (encode n e (query k) record x) t = countVector n (counts n x) := by
  rw [← countLayer_state n e x t]
  funext i
  have hden : (N : ℝ) + 1 ≠ 0 := by positivity
  refine Fin.cases ?_ (fun j => ?_) i
  · simp [softCountLayer, countLayer, NN.SeqLayer.eval_attention, NN.SeqLayer.eval_linearAttention,
      Ne.symm (Fin.succ_ne_zero _)]
  · simp only [softCountLayer, countLayer, NN.SeqLayer.eval_attention,
      NN.SeqLayer.eval_linearAttention, Fin.sum_univ_one, Fin.succ_inj, ite_mul, zero_mul,
      one_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true, NN.AttentionHead.attend,
      NN.AttentionHead.attendLinear, NN.AttentionHead.weight, NN.fullMask]
    simp only [NN.AttentionHead.score, Finset.sum_const_zero, zero_mul, Real.exp_zero,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one, Nat.cast_add,
      Nat.cast_one]
    simp only [countHead, Fin.sum_univ_one, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true, encode_zero_coord n e x, one_mul]
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro a _
    field_simp
    rfl

/-- Every tuple of allowable class counts occurs. -/
theorem counts_surjective : Function.Surjective (counts n) := by
  classical
  intro a
  have ex (g : Fin k) : ∃ s : Finset (Fin (n g)), s.card = (a g).val := by
    obtain ⟨s, _, h⟩ := Finset.exists_subset_card_eq (s := (Finset.univ : Finset (Fin (n g))))
      (n := (a g).val) (by simpa using Nat.lt_succ_iff.mp (a g).isLt)
    exact ⟨s, h⟩
  choose s hs using ex
  refine ⟨fun g j => decide (j ∈ s g), funext fun g => Fin.ext ?_⟩
  simpa [counts] using hs g

/-- A scalar observable is accessible to the query iff it is constant on class
histograms. One fixed full-mask linear head and one fixed nonlinear feature bank
suffice for *all* accessible observables; only the linear output weights vary.
The feature count equals the number of histograms. -/
theorem native_fixed_dictionary {σ : ℝ → ℝ} (hσ : Continuous σ)
    (hnp : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t) :
    ∃ (w : Fin (∏ g, (n g + 1)) → Fin (k + 1) → ℝ) (b : Fin (∏ g, (n g + 1)) → ℝ),
      ∀ f : Document n → ℝ,
        (∀ x y, counts n x = counts n y → f x = f y) ↔
          ∃! c : Fin (∏ g, (n g + 1)) → ℝ, ∀ x,
            (NN.SeqLayer.seq (countLayer k N) (.pointwise (NN.Layer.shallowScalar σ w b c))).eval
              (encode n e (query k) record x) 0 0 = f x := by
  classical
  have hcard : Fintype.card ((g : Fin k) → Fin (n g + 1)) = ∏ g, (n g + 1) := by
    simp only [Fintype.card_pi, Fintype.card_fin]
  rw [← hcard]
  obtain ⟨w, b, hw⟩ := FNN.exact_interpolation_fixed_features hσ hnp (countVector n)
  refine ⟨w, b, fun f => ⟨fun hf => ?_, fun h x y hxy => ?_⟩⟩
  · let rep := (counts_surjective n).hasRightInverse.choose
    have hr : Function.RightInverse rep (counts n) :=
      (counts_surjective n).hasRightInverse.choose_spec
    obtain ⟨c, hc, hu⟩ := hw (fun a => f (rep a))
    refine ⟨c, fun x => ?_, fun d hd => hu d (fun a => ?_)⟩
    · change (NN.Layer.shallowScalar σ w b c).eval
        ((countLayer k N).eval (encode n e (query k) record x) 0) 0 = f x
      rw [countLayer_state, hc]
      exact hf _ _ (hr _)
    · have hd' := hd (rep a)
      change (NN.Layer.shallowScalar σ w b d).eval
        ((countLayer k N).eval (encode n e (query k) record (rep a)) 0) 0 = _ at hd'
      rwa [countLayer_state, hr a] at hd'
  · obtain ⟨c, hc, _⟩ := h
    rw [← hc x, ← hc y]
    change (NN.Layer.shallowScalar σ w b c).eval
      ((countLayer k N).eval (encode n e (query k) record x) 0) 0 = _
    simp only [NN.SeqLayer.eval, countLayer_state, hxy]

/-- The number of distinct histograms is necessary for a common fixed feature
map with arbitrary linear readouts to fit all invariant labelings. -/
theorem common_features_width_lower {m : ℕ} (feature : Fin m → Document n → ℝ)
    (h : ∀ f : Document n → ℝ, (∀ x y, counts n x = counts n y → f x = f y) →
      ∃ c : Fin m → ℝ, ∀ x, ∑ j, c j * feature j x = f x) :
    ∏ g, (n g + 1) ≤ m := by
  classical
  let rep := (counts_surjective n).hasRightInverse.choose
  have hr : Function.RightInverse rep (counts n) :=
      (counts_surjective n).hasRightInverse.choose_spec
  have hfit : ∀ y : ((g : Fin k) → Fin (n g + 1)) → ℝ, ∃ c : Fin m → ℝ,
      ∀ a, ∑ j, c j * feature j (rep a) = y a := by
    intro y
    obtain ⟨c, hc⟩ := h (fun x => y (counts n x)) (fun _ _ hxy => congrArg y hxy)
    exact ⟨c, fun a => (hc (rep a)).trans (congrArg y (hr a))⟩
  simpa only [Fintype.card_pi, Fintype.card_fin] using
    FNN.width_least_for_fixed_features (fun j a => feature j (rep a)) hfit

/-- Full-mask equivariant stacks of any width and loop count, with a native
pointwise scalar readout, realize exactly the class-histogram observables. -/
theorem native_observable_iff (f : Document n → ℝ) :
    (∃ (d T : ℕ) (q : Fin d → ℝ) (tok : Fin k → Bool → Fin d → ℝ)
      (l : NN.SeqLayer (N + 1) d d) (out : NN.Layer d 1), l.IsPermEquivariant ∧
      ∀ x, out.eval (l.eval^[T] (encode n e q tok x) 0) 0 = f x) ↔
      ∀ x y, counts n x = counts n y → f x = f y := by
  constructor
  · rintro ⟨d, T, q, tok, l, out, hl, h⟩ x y hxy
    rw [← h x, ← h y, query_state_eq n e q tok l hl T x y hxy]
  · intro hf
    have hnp : ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, NN.relu t = p.eval t := by
      rintro ⟨p, hp⟩
      have hsub : Set.Iio (0 : ℝ) ⊆ {x | p.IsRoot x} := by
        intro x hx
        exact (hp x).symm.trans (max_eq_right hx.le)
      have hz := p.eq_zero_of_infinite_isRoot (Set.Infinite.mono hsub (Set.Iio_infinite 0))
      simpa [hz, NN.relu] using hp 1
    obtain ⟨w, b, hw⟩ := native_fixed_dictionary n e NN.continuous_relu hnp
    obtain ⟨c, hc, _⟩ := (hw f).mp hf
    exact ⟨k + 1, 1, query k, record, countLayer k N, NN.Layer.shallowScalar NN.relu w b c,
      countLayer_equivariant, fun x => by
        simpa only [Function.iterate_one, NN.SeqLayer.eval_seq, NN.SeqLayer.eval_pointwise]
          using hc x⟩

end RigorousNN.Autoregressive.Evidence.HistogramRepresentation
