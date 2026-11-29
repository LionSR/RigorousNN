/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.IndexedMLP
import RigorousNN.FNN.LipschitzEnvelopes

/-!
# Optimal recovery by deep ReLU networks

Finite maxima and minima of affine functions are realized by ordinary
feedforward ReLU networks. This realizes the optimal Lipschitz recovery rule
for the sup norm in any input dimension.
-/

namespace RigorousNN.FNN

open scoped BigOperators NNReal
noncomputable section

/-- Put two affine layers side by side, with zero weights between branches. -/
def AffineParams.block {a b c d : ℕ} (u : AffineParams a b) (v : AffineParams c d) :
    AffineParams (a + c) (b + d) where
  weights := Fin.append (fun j => Fin.append (u.weights j) (fun _ => 0))
    (fun j => Fin.append (fun _ => 0) (v.weights j))
  biases := Fin.append u.biases v.biases

lemma AffineParams.eval_block {a b c d : ℕ} (u : AffineParams a b) (v : AffineParams c d)
    (x : Fin a → ℝ) (y : Fin c → ℝ) :
    (u.block v).eval (Fin.append x y) = Fin.append (u.eval x) (v.eval y) := by
  ext j
  refine Fin.addCases (fun i => ?_) (fun i => ?_) j <;>
    simp [AffineParams.eval_eq, AffineParams.block, Fin.sum_univ_add]

/-- Evaluate two networks of equal depth in parallel. -/
def IndexedMLP.block {a b c d L : ℕ} :
    IndexedMLP a b L → IndexedMLP c d L → IndexedMLP (a + c) (b + d) L
  | .affine u, .affine v => .affine (u.block v)
  | .cons u p, .cons v q => .cons (u.block v) (p.block q)

lemma IndexedMLP.eval_block {a b c d L : ℕ} (σ : ℝ → ℝ)
    (p : IndexedMLP a b L) (q : IndexedMLP c d L) (x : Fin a → ℝ) (y : Fin c → ℝ) :
    (p.block q).eval σ (Fin.append x y) = Fin.append (p.eval σ x) (q.eval σ y) := by
  induction L generalizing a b c d with
  | zero =>
    cases p with
    | affine u =>
      cases q with
      | affine v => exact u.eval_block v x y
  | succ k ih =>
    cases p with
    | cons u p =>
      cases q with
      | cons v q =>
        simp only [IndexedMLP.block, IndexedMLP.eval_cons, AffineParams.eval_block]
        rw [← ih p q]
        congr 1
        ext j
        refine Fin.addCases (fun i => ?_) (fun i => ?_) j <;> simp

/-- A single affine layer can duplicate all its input coordinates. -/
private def duplicate (d : ℕ) : AffineParams d (d + d) where
  weights := Fin.append (fun j i => if i = j then 1 else 0)
    (fun j i => if i = j then 1 else 0)
  biases := fun _ => 0

private lemma eval_duplicate {d : ℕ} (x : Fin d → ℝ) :
    (duplicate d).eval x = Fin.append x x := by
  ext j
  refine Fin.addCases (fun i => ?_) (fun i => ?_) j <;>
    simp only [duplicate, AffineParams.eval_eq, Fin.append_left, Fin.append_right, ite_mul,
      one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true, add_zero]

theorem IndexedMLP.hiddenUnits_comp {a b c L M : ℕ} (p : IndexedMLP b c M) (q : IndexedMLP a b L) :
    (p.comp q).hiddenUnits = p.hiddenUnits + q.hiddenUnits := by
  induction q with
  | affine v => cases p <;> simp [IndexedMLP.comp, IndexedMLP.hiddenUnits]
  | cons v q ih => simp [IndexedMLP.comp, IndexedMLP.hiddenUnits, ih]; omega

theorem IndexedMLP.hiddenUnits_block {a b c d L : ℕ} (p : IndexedMLP a b L) (q : IndexedMLP c d L) :
    (p.block q).hiddenUnits = p.hiddenUnits + q.hiddenUnits := by
  induction L generalizing a b c d with
  | zero => cases p; cases q; rfl
  | succ k ih =>
    cases p with
    | cons u p =>
      cases q with
      | cons v q => simp [IndexedMLP.block, IndexedMLP.hiddenUnits, ih]; omega

/-- Two equal-depth branches can read the same input. -/
def IndexedMLP.fork {a b c L : ℕ} (p : IndexedMLP a b L) (q : IndexedMLP a c L) :
    IndexedMLP a (b + c) L := (p.block q).comp (.affine (duplicate a))

theorem IndexedMLP.eval_fork {a b c L : ℕ} (p : IndexedMLP a b L) (q : IndexedMLP a c L)
    (x : Fin a → ℝ) : (p.fork q).eval relu x = Fin.append (p.eval relu x) (q.eval relu x) := by
  rw [IndexedMLP.fork, IndexedMLP.eval_comp, IndexedMLP.eval_affine,
    eval_duplicate, IndexedMLP.eval_block]

theorem IndexedMLP.hiddenUnits_fork {a b c L : ℕ} (p : IndexedMLP a b L) (q : IndexedMLP a c L) :
    (p.fork q).hiddenUnits = p.hiddenUnits + q.hiddenUnits := by
  simp [IndexedMLP.fork, IndexedMLP.hiddenUnits_comp, IndexedMLP.hiddenUnits_block,
    IndexedMLP.hiddenUnits]

/-- Exact scalar realization at a specified depth with a hidden-unit budget. -/
def ReLUWithBudget (d L B : ℕ) (f : (Fin d → ℝ) → ℝ) : Prop :=
  ∃ net : IndexedMLP d 1 L, net.hiddenUnits ≤ B ∧ ∀ x, net.eval relu x 0 = f x

namespace ReLUWithBudget

variable {d L B C : ℕ} {f g : (Fin d → ℝ) → ℝ}

/-- Every indexed realization yields an ordinary native ReLU MLP with the
same depth, neuron budget and scalar output. -/
theorem native_realization (hf : ReLUWithBudget d L B f) :
    ∃ p : NN.Layer d 1, p.IsReLUMLP ∧ p.depth = L ∧ p.numNeurons ≤ B ∧
      ∀ x, p.eval x 0 = f x := by
  obtain ⟨p, hsize, hp⟩ := hf
  exact ⟨p.toLayer relu, p.toLayer_isReLUMLP, p.toLayer_depth relu,
    (p.toLayer_numNeurons relu).trans_le hsize, hp⟩

/-- A readout rescaling and shift cost no hidden neurons. -/
theorem affine₁ (hf : ReLUWithBudget d L B f) (a b : ℝ) :
    ReLUWithBudget d L B (fun x => a * f x + b) := by
  obtain ⟨p, hsize, hp⟩ := hf
  let out : AffineParams 1 1 := ⟨fun _ _ => a, fun _ => b⟩
  suffices ReLUWithBudget d (0 + L) B (fun x => a * f x + b) by simpa using this
  refine ⟨(IndexedMLP.affine out).comp p, ?_, fun x => ?_⟩
  · simpa only [IndexedMLP.hiddenUnits_comp, IndexedMLP.hiddenUnits, zero_add] using hsize
  · simp [IndexedMLP.eval_comp, IndexedMLP.eval_affine, AffineParams.eval_eq, out, hp]

/-- An affine readout of two parallel branches adds their hidden-unit counts. -/
theorem affine₂ (hf : ReLUWithBudget d L B f) (hg : ReLUWithBudget d L C g) (a b c : ℝ) :
    ReLUWithBudget d L (B + C) (fun x => a * f x + b * g x + c) := by
  obtain ⟨p, hsp, hp⟩ := hf
  obtain ⟨q, hsq, hq⟩ := hg
  let out : AffineParams (1+1) 1 := ⟨fun _ => Fin.append (fun _ => a) (fun _ => b), fun _ => c⟩
  suffices ReLUWithBudget d (0 + L) (B + C) (fun x => a * f x + b * g x + c) by simpa using this
  refine ⟨(IndexedMLP.affine out).comp (p.fork q), ?_, fun x => ?_⟩
  · simpa only [IndexedMLP.hiddenUnits_comp, IndexedMLP.hiddenUnits, IndexedMLP.hiddenUnits_fork,
      zero_add]
      using Nat.add_le_add hsp hsq
  · rw [IndexedMLP.eval_comp, IndexedMLP.eval_affine, IndexedMLP.eval_fork]
    simp only [out, AffineParams.eval_eq, Fin.sum_univ_add, Fin.append_left, Fin.append_right,
      Fin.sum_univ_one, hp, hq]

private def maximumGate : IndexedMLP 2 1 1 :=
  .cons ⟨![![1, -1], ![0, 1], ![0, -1]], fun _ => 0⟩
    (.affine ⟨fun _ => ![1, 1, -1], fun _ => 0⟩)

private theorem eval_maximumGate (x : Fin 2 → ℝ) :
    maximumGate.eval relu x 0 = max (x 0) (x 1) := by
  suffices relu (x 0 + -x 1) + relu (x 1) + -relu (-x 1) = max (x 0) (x 1) by
    simpa [maximumGate, IndexedMLP.eval_affine, IndexedMLP.eval_cons, AffineParams.eval_eq,
      Fin.sum_univ_two, Fin.sum_univ_three] using this
  have h (z : ℝ) : relu z - relu (-z) = z := by
    rcases le_total 0 z with hz | hz
    · simp [relu, max_eq_left hz, max_eq_right (neg_nonpos.mpr hz)]
    · simp [relu, max_eq_right hz, max_eq_left (neg_nonneg.mpr hz)]
  rcases le_total (x 0) (x 1) with hle | hle
  · rw [max_eq_right hle, show relu (x 0 + -x 1) = 0 from max_eq_right (by linarith)]
    linarith [h (x 1)]
  · rw [max_eq_left hle, show relu (x 0 + -x 1) = _ from max_eq_left (by linarith)]
    linarith [h (x 1)]

/-- One three-unit comparator computes the maximum of the two outputs. -/
theorem max (hf : ReLUWithBudget d L B f) (hg : ReLUWithBudget d L C g) :
    ReLUWithBudget d (L + 1) (B + C + 3) (fun x => max (f x) (g x)) := by
  obtain ⟨p, hsp, hp⟩ := hf
  obtain ⟨q, hsq, hq⟩ := hg
  suffices ReLUWithBudget d (1 + L) (B + C + 3) (fun x => Max.max (f x) (g x)) by
    rwa [Nat.add_comm L 1]
  refine ⟨maximumGate.comp (p.fork q), ?_, fun x => ?_⟩
  · simp only [IndexedMLP.hiddenUnits_comp, maximumGate, IndexedMLP.hiddenUnits,
      IndexedMLP.hiddenUnits_fork]
    omega
  · rw [IndexedMLP.eval_comp, eval_maximumGate, IndexedMLP.eval_fork]
    change Max.max (p.eval relu x 0) (q.eval relu x 0) = _
    rw [hp, hq]

/-- Number of units for a balanced tree over `2^k` branch networks with at
most `B` units each and a three-unit maximum at each internal node. -/
def treeUnits (B : ℕ) : ℕ → ℕ
  | 0 => B
  | k + 1 => treeUnits B k + treeUnits B k + 3

theorem treeUnits_add_three (B k : ℕ) : treeUnits B k + 3 = (B + 3) * 2 ^ k := by
  induction k with
  | zero => simp [treeUnits]
  | succ k ih =>
    simp only [treeUnits, pow_succ, ← Nat.mul_assoc, ← ih]
    omega

/-- Reduce a list of `2^k` branches by `k` successive layers of pairwise maxima. -/
private theorem binaryMax (k : ℕ) (f : (Fin k → Bool) → (Fin d → ℝ) → ℝ)
    (hf : ∀ u, ReLUWithBudget d L B (f u)) :
    ∃ F, ReLUWithBudget d (L + k) (treeUnits B k) F ∧ (∀ u x, f u x ≤ F x) ∧
      ∀ x, ∃ u, F x = f u x := by
  induction k with
  | zero =>
    refine ⟨f Fin.elim0, hf _, fun u x => ?_, fun _ => ⟨_, rfl⟩⟩
    rw [Subsingleton.elim u Fin.elim0]
  | succ k ih =>
    obtain ⟨a, ha, hla, hwa⟩ := ih (fun u => f (Fin.cons false u)) (fun u => hf _)
    obtain ⟨b, hb, hlb, hwb⟩ := ih (fun u => f (Fin.cons true u)) (fun u => hf _)
    refine ⟨fun x => Max.max (a x) (b x), ha.max hb, fun u x => ?_, fun x => ?_⟩
    · cases hbit : u 0 with
      | false =>
        calc f u x = f (Fin.cons false (Fin.tail u)) x := by rw [← hbit, Fin.cons_self_tail]
             _ ≤ a x := hla _ x
             _ ≤ _ := le_max_left _ _
      | true =>
        calc f u x = f (Fin.cons true (Fin.tail u)) x := by rw [← hbit, Fin.cons_self_tail]
             _ ≤ b x := hlb _ x
             _ ≤ _ := le_max_right _ _
    · rcases le_total (a x) (b x) with hle | hle
      · obtain ⟨u, hu⟩ := hwb x
        exact ⟨Fin.cons true u, (max_eq_right hle).trans hu⟩
      · obtain ⟨u, hu⟩ := hwa x
        exact ⟨Fin.cons false u, (max_eq_left hle).trans hu⟩

/-- A finite maximum increases depth by at most the ceiling of the binary
logarithm of the number of branches. -/
theorem finiteSup {ι : Type*} {s : Finset ι} (hs : s.Nonempty)
    (f : ι → (Fin d → ℝ) → ℝ) (hf : ∀ a ∈ s, ReLUWithBudget d L B (f a)) :
    ReLUWithBudget d (L + Nat.clog 2 s.card) (treeUnits B (Nat.clog 2 s.card))
      (fun x => s.sup' hs fun a => f a x) := by
  classical
  let k := Nat.clog 2 s.card
  let _ : Nonempty s := ⟨⟨_, hs.choose_spec⟩⟩
  have hcard : Fintype.card s ≤ Fintype.card (Fin k → Bool) := by
    simpa [k] using Nat.le_pow_clog (b := 2) (by decide) s.card
  let e : s ↪ (Fin k → Bool) := (Fintype.equivFin s).toEmbedding.trans
    ((Fin.castLEEmb hcard).trans (Fintype.equivFin (Fin k → Bool)).symm.toEmbedding)
  let p := Function.invFun e
  obtain ⟨F, hF, hub, hatt⟩ := binaryMax k (fun u => f (p u)) (fun u => hf _ (p u).2)
  have hEq : F = fun x => s.sup' hs (fun a => f a x) := by
    ext x
    apply le_antisymm
    · obtain ⟨u, hu⟩ := hatt x
      rw [hu]
      exact Finset.le_sup' (fun a => f a x) (p u).2
    · apply Finset.sup'_le
      intro a ha
      obtain ⟨u, hu⟩ := Function.invFun_surjective e.injective (⟨a, ha⟩ : s)
      simpa only [p, hu] using hub u x
  rwa [← hEq]

/-- Changing the sign gives a finite minimum with the same depth bound. -/
theorem finiteInf {ι : Type*} {s : Finset ι} (hs : s.Nonempty)
    (f : ι → (Fin d → ℝ) → ℝ) (hf : ∀ a ∈ s, ReLUWithBudget d L B (f a)) :
    ReLUWithBudget d (L + Nat.clog 2 s.card) (treeUnits B (Nat.clog 2 s.card))
      (fun x => s.inf' hs fun a => f a x) := by
  have hn (a) (ha : a ∈ s) : ReLUWithBudget d L B (fun x => -f a x) := by
    simpa using (hf a ha).affine₁ (-1) 0
  have h := finiteSup hs (fun a x => -f a x) hn
  have h' := h.affine₁ (-1) 0
  convert h' using 1
  ext x
  simp only [neg_one_mul, add_zero]
  obtain ⟨i, hi, hmin⟩ := s.exists_mem_eq_inf' hs (fun a => f a x)
  obtain ⟨j, hj, hmax⟩ := s.exists_mem_eq_sup' hs (fun a => -f a x)
  have h₁ := Finset.inf'_le (fun a => f a x) hj
  have h₂ := Finset.le_sup' (fun a => -f a x) hi
  rw [hmin] at h₁
  rw [hmax] at h₂
  rw [hmin, hmax, neg_neg]
  exact le_antisymm h₁ (neg_le_neg_iff.mp h₂)

/-- The sup-norm distance to one site is a balanced maximum of absolute
affine coordinates. -/
theorem distPoint (a : Fin d → ℝ) :
    ReLUWithBudget d (1 + Nat.clog 2 d) (treeUnits 3 (Nat.clog 2 d)) (fun x => dist x a) := by
  classical
  cases d with
  | zero =>
    let z : IndexedMLP 0 1 1 := .cons (dMid := 0) ⟨Fin.elim0, Fin.elim0⟩
      (.affine ⟨fun _ => Fin.elim0, fun _ => 0⟩)
    have h : ReLUWithBudget 0 1 3 (fun x => dist x a) := by
      refine ⟨z, by decide, fun x => ?_⟩
      simp [z, IndexedMLP.eval_affine, IndexedMLP.eval_cons, AffineParams.eval_eq,
        Subsingleton.elim x a]
    simpa [treeUnits] using h
  | succ n =>
    have hcoord (i : Fin (n + 1)) :
        ReLUWithBudget (n + 1) 1 3 (fun x => |x i - a i|) := by
      let pos : AffineParams (n+1) 1 := ⟨fun _ j => if j = i then 1 else 0, fun _ => -a i⟩
      let neg : AffineParams (n+1) 1 := ⟨fun _ j => if j = i then -1 else 0, fun _ => a i⟩
      have hp : ReLUWithBudget (n+1) 0 0 (fun x => x i - a i) :=
        ⟨.affine pos, le_rfl,
         by simp [pos, IndexedMLP.eval_affine, AffineParams.eval_eq, ite_mul, sub_eq_add_neg]⟩
      have hn : ReLUWithBudget (n+1) 0 0 (fun x => -(x i - a i)) :=
        ⟨.affine neg, le_rfl,
         by simp [neg, IndexedMLP.eval_affine, AffineParams.eval_eq, ite_mul,
             sub_eq_add_neg, add_comm]⟩
      simpa [abs_eq_max_neg] using hp.max hn
    have h := finiteSup Finset.univ_nonempty (fun i x => |x i - a i|)
      (fun i _ => hcoord i)
    simp only [Finset.card_univ, Fintype.card_fin] at h
    convert h using 1
    ext x
    apply le_antisymm
    · apply dist_pi_le_iff'.mpr
      intro i
      rw [Real.dist_eq]
      exact Finset.le_sup' (fun j => |x j - a j|) (Finset.mem_univ i)
    · apply Finset.sup'_le
      intro i _
      simpa only [Real.dist_eq] using dist_le_pi_dist x a i

end ReLUWithBudget

namespace LipschitzRecovery

variable {d : ℕ} {s : Finset (Fin d → ℝ)}

/-- An ordinary ReLU network realizes the upper envelope exactly everywhere. -/
theorem relu_upper (hs : s.Nonempty) (K : ℝ≥0) (v : (Fin d → ℝ) → ℝ) :
    ReLUWithBudget d (1 + Nat.clog 2 d + Nat.clog 2 s.card)
      (ReLUWithBudget.treeUnits (ReLUWithBudget.treeUnits 3 (Nat.clog 2 d)) (Nat.clog 2 s.card))
      (upper hs K v) := by
  apply ReLUWithBudget.finiteInf hs (fun a x => v a + (K : ℝ) * dist x a)
  intro a _
  have h := ReLUWithBudget.distPoint a
  simpa [add_comm] using h.affine₁ (K : ℝ) (v a)

/-- The same depth bound computes the minimax midpoint exactly, using the two
envelopes in parallel and an affine readout. -/
theorem relu_midpoint (hs : s.Nonempty) (K : ℝ≥0) (v : (Fin d → ℝ) → ℝ) :
    ReLUWithBudget d (1 + Nat.clog 2 d + Nat.clog 2 s.card)
      (12 * 2 ^ Nat.clog 2 d * 2 ^ Nat.clog 2 s.card) (midpoint hs K v) := by
  have h := (relu_upper hs K (fun z => -v z)).affine₂ (relu_upper hs K v) (-1/2) (1/2) 0
  obtain ⟨net, hsize, heval⟩ := h
  refine ⟨net, ?_, fun x => ?_⟩
  · have h₁ := ReLUWithBudget.treeUnits_add_three 3 (Nat.clog 2 d)
    have h₂ := ReLUWithBudget.treeUnits_add_three
      (ReLUWithBudget.treeUnits 3 (Nat.clog 2 d)) (Nat.clog 2 s.card)
    rw [h₁] at h₂
    have hdouble : 12 * 2 ^ Nat.clog 2 d * 2 ^ Nat.clog 2 s.card =
        2 * ((3 + 3) * 2 ^ Nat.clog 2 d * 2 ^ Nat.clog 2 s.card) := by ring
    rw [hdouble]
    omega
  · rw [heval]
    unfold midpoint lower
    ring

private lemma padded_card_le (n : ℕ) : 2 ^ Nat.clog 2 n ≤ 2 * Max.max 1 n := by
  rcases le_or_gt n 1 with h | h
  · rw [Nat.clog_of_right_le_one h, max_eq_left h]
    decide
  · have hp := Nat.clog_pos (b := 2) (by decide) h
    have hk : Nat.clog 2 n = (Nat.clog 2 n).pred + 1 :=
      (Nat.succ_pred_eq_of_pos hp).symm
    rw [hk, pow_succ, max_eq_right h.le, Nat.mul_comm 2 n]
    exact Nat.mul_le_mul_right 2 (Nat.pow_pred_clog_lt_self (b := 2) (by decide) h).le

/-- A single network selected from the sites, observations and Lipschitz
constant works simultaneously for every compatible target and every query. -/
theorem optimal_relu_recovery (hs : s.Nonempty) (K : ℝ≥0) (v : (Fin d → ℝ) → ℝ) :
    ∃ net : IndexedMLP d 1 (1 + Nat.clog 2 d + Nat.clog 2 s.card),
      net.hiddenUnits ≤ 48 * Max.max 1 d * s.card ∧
      LipschitzWith K (fun x => net.eval relu x 0) ∧
      ∀ (f : (Fin d → ℝ) → ℝ) (η : ℝ), LipschitzWith K f →
        (∀ a ∈ s, |f a - v a| ≤ η) → ∀ x,
          |net.eval relu x 0 - f x| ≤ (K : ℝ) * Metric.infDist x (s : Set _) + η := by
  obtain ⟨net, hsize, heval⟩ := relu_midpoint hs K v
  refine ⟨net, ?_, ?_, fun f η hf hv x => ?_⟩
  · calc net.hiddenUnits ≤ _ := hsize
         _ ≤ 12 * (2 * Max.max 1 d) * (2 * Max.max 1 s.card) := by gcongr <;> apply padded_card_le
         _ = _ := by
           rw [show Max.max 1 s.card = s.card from max_eq_right (Finset.card_pos.mpr hs)]
           ring
  · simpa only [heval] using lipschitz_midpoint hs K v
  · rw [heval]
    exact midpoint_error hs hf hv x

/-- Uniform approximation on any region covered by the samples, even when
the target is only Lipschitz on that region. -/
theorem finite_cover_uat {A : Set (Fin d → ℝ)} (hs : s.Nonempty) (hsub : (s : Set _) ⊆ A)
    {r : ℝ} (hcover : ∀ x ∈ A, ∃ a ∈ s, dist x a ≤ r)
    (K : ℝ≥0) (v : (Fin d → ℝ) → ℝ) :
    ∃ net : IndexedMLP d 1 (1 + Nat.clog 2 d + Nat.clog 2 s.card),
      net.hiddenUnits ≤ 48 * Max.max 1 d * s.card ∧
      LipschitzWith K (fun x => net.eval relu x 0) ∧
      ∀ (f : (Fin d → ℝ) → ℝ) (η : ℝ), LipschitzOnWith K f A →
        (∀ a ∈ s, |f a - v a| ≤ η) → ∀ x ∈ A,
          |net.eval relu x 0 - f x| ≤ (K : ℝ) * r + η := by
  obtain ⟨net, hsize, hlip, hnet⟩ := optimal_relu_recovery hs K v
  refine ⟨net, hsize, hlip, fun f η hf hv x hx => ?_⟩
  obtain ⟨g, hg, heq⟩ := hf.extend_real
  obtain ⟨a, ha, har⟩ := hcover x hx
  rw [heq hx]
  apply (hnet g η hg (fun z hz => by simpa only [← heq (hsub hz)] using hv z hz) x).trans
  have hdist : Metric.infDist x (s : Set _) ≤ r := (Metric.infDist_le_dist_of_mem ha).trans har
  gcongr

end LipschitzRecovery


end
end RigorousNN.FNN
