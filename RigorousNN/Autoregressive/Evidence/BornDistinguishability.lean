/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Evidence.BornCopy
import Mathlib.Analysis.SpecialFunctions.Complex.CircleAddChar

/-!
# Independent stochastic readouts require multiplicative Born cut rank

For a finite channel with entries `T y x = P(y | x)`, its distinguishability
is the sum over observations of the largest conditional likelihood. Dividing
by the number of equiprobable input messages gives the optimal probability of
recovering the whole message, with arbitrary stochastic decoding.

This quantity is the exponential of finite-alphabet maximal leakage (Issa,
Wagner and Kamath, *An Operational Approach to Information Leakage*, 2020,
https://arxiv.org/abs/1807.07878). We use its tensorization and data
processing to turn independent neural readouts into a robust bond lower bound
for a single cut of a Born tensor train. A partial Fourier matrix attains the
exact worst-input copy threshold at every rank budget and alphabet size. This
attainment concerns one cut. Realizing an entire train also imposes rank
constraints on its other cuts.
-/

namespace RigorousNN.Autoregressive.BornCopy

open Matrix
open scoped BigOperators Matrix

section FiniteChannel

variable {X Y Z : Type*} [Fintype X] [Nonempty X] [Fintype Y] [Fintype Z]

private noncomputable def bestInput (T : Y → X → ℝ) (y : Y) : X :=
  Classical.choose (Finset.exists_max_image Finset.univ (T y) Finset.univ_nonempty)

omit [Fintype Y] in
private theorem le_bestInput (T : Y → X → ℝ) (y : Y) (x : X) :
    T y x ≤ T y (bestInput T y) :=
  (Classical.choose_spec (Finset.exists_max_image Finset.univ (T y) Finset.univ_nonempty)).2 x
    (Finset.mem_univ x)

/-- Sum of the largest conditional probability for each possible observation.
The definition also applies to subdistributions, including zero Born columns. -/
noncomputable def distinguishability (T : Y → X → ℝ) : ℝ :=
  ∑ y, T y (bestInput T y)

theorem selected_mass_le_distinguishability (T : Y → X → ℝ) (read : Y → X) :
    (∑ y, T y (read y)) ≤ distinguishability T :=
  Finset.sum_le_sum fun y _ => le_bestInput T y (read y)

/-- For a uniform message, the numerator of optimal exact-recovery probability
is the distinguishability. Every stochastic decision rule obeys the upper bound
and a deterministic rule attains it. -/
theorem optimal_recovery_mass (T : Y → X → ℝ) :
    (∀ (decode : X → Y → ℝ), (∀ x y, 0 ≤ decode x y) → (∀ y, ∑ x, decode x y = 1) →
      (∑ y, ∑ x, decode x y * T y x) ≤ distinguishability T) ∧
      ∃ read : Y → X, (∑ y, T y (read y)) = distinguishability T := by
  refine ⟨?_, bestInput T, rfl⟩
  intro decode hn hs
  apply Finset.sum_le_sum
  intro y _
  calc
    _ ≤ ∑ x, decode x y * T y (bestInput T y) := Finset.sum_le_sum fun x _ =>
      mul_le_mul_of_nonneg_left (le_bestInput T y x) (hn x y)
    _ = _ := by rw [← Finset.sum_mul, hs, one_mul]

/-- An input-independent stochastic readout cannot increase distinguishability,
even when the entire continuation is available to it. -/
theorem distinguishability_postprocess_le (T : Y → X → ℝ) (K : Z → Y → ℝ)
    (hn : ∀ z y, 0 ≤ K z y) (hs : ∀ y, ∑ z, K z y = 1) :
    distinguishability (fun z x => ∑ y, K z y * T y x) ≤ distinguishability T := by
  unfold distinguishability
  calc
    _ ≤ ∑ z, ∑ y, K z y * T y (bestInput T y) := by
      exact Finset.sum_le_sum fun z _ => Finset.sum_le_sum fun y _ =>
        mul_le_mul_of_nonneg_left (le_bestInput T y _) (hn z y)
    _ = _ := by rw [Finset.sum_comm]; simp_rw [← Finset.sum_mul, hs, one_mul]

/-- Relabelling or restricting the inputs cannot increase the certificate. -/
theorem distinguishability_precompose_le {U : Type*} [Fintype U] [Nonempty U]
    (T : Y → X → ℝ) (encode : U → X) :
    distinguishability (fun y u => T y (encode u)) ≤ distinguishability T :=
  Finset.sum_le_sum fun y _ => le_bestInput T y _

/-- A one-sided perturbation bound summed over inputs. No lower bound on any
Born normalization denominator is needed. -/
theorem distinguishability_stable (T S : Y → X → ℝ) :
    distinguishability T ≤ distinguishability S + ∑ x, ∑ y, max (T y x - S y x) 0 := by
  classical
  let e (y : Y) (x : X) := max (T y x - S y x) 0
  have h (y : Y) : T y (bestInput T y) ≤ S y (bestInput S y) + ∑ x, e y x := by
    have h₁ := le_bestInput S y (bestInput T y)
    have h₂ := le_max_left (T y (bestInput T y) - S y (bestInput T y)) (0 : ℝ)
    have h₃ : e y (bestInput T y) ≤ ∑ x, e y x :=
      Finset.single_le_sum (fun x _ => le_max_right (T y x - S y x) 0) (Finset.mem_univ _)
    dsimp [e] at h₃ ⊢
    linarith
  simpa [distinguishability, Finset.sum_add_distrib, Finset.sum_comm (s := Finset.univ (α := Y))
    (t := Finset.univ (α := X)), e] using Finset.sum_le_sum (s := Finset.univ) (fun y _ => h y)

/-- On two equal-mass columns the positive discrepancy is exactly total variation. -/
theorem positive_discrepancy_eq_totalVariation (p q : Y → ℝ) (h : ∑ y, p y = ∑ y, q y) :
    (∑ y, max (p y - q y) 0) = (∑ y, |p y - q y|) / 2 := by
  have point (y : Y) : 2 * max (p y - q y) 0 = |p y - q y| + (p y - q y) := by
    rcases le_total (p y) (q y) with hl | hl
    · simp [max_eq_right (sub_nonpos.mpr hl), abs_of_nonpos (sub_nonpos.mpr hl)]
    · rw [max_eq_left (sub_nonneg.mpr hl), abs_of_nonneg (sub_nonneg.mpr hl)]
      ring
  have hsum := Finset.sum_congr (s₁ := Finset.univ) rfl (fun y _ => point y)
  rw [← Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_sub_distrib, h, sub_self, add_zero]
    at hsum
  linarith

/-- An average total-variation error of `ε` costs at most `card X * ε` in the
distinguishability certificate. Equal column masses suffice. -/
theorem distinguishability_le_of_meanTV (T S : Y → X → ℝ)
    (hm : ∀ x, ∑ y, T y x = ∑ y, S y x) (ε : ℝ)
    (he : (∑ x, (∑ y, |T y x - S y x|) / 2) ≤ Fintype.card X * ε) :
    distinguishability T - Fintype.card X * ε ≤ distinguishability S := by
  have h := distinguishability_stable T S
  simp_rw [fun x => positive_discrepancy_eq_totalVariation (fun y => T y x) (fun y => S y x)
    (hm x)] at h
  linarith

/-- Unnormalized success mass when each observation names a list of acceptable
messages. With a uniform prior this equals success probability times alphabet size. -/
noncomputable def listRecoveryMass (T : Y → X → ℝ) (list : Y → Finset X) : ℝ :=
  ∑ y, ∑ x ∈ list y, T y x

theorem listRecoveryMass_le (T : Y → X → ℝ) (hn : ∀ y x, 0 ≤ T y x)
    (list : Y → Finset X) (v : ℕ) (hv : ∀ y, (list y).card ≤ v) :
    listRecoveryMass T list ≤ v * distinguishability T := by
  unfold listRecoveryMass distinguishability
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro y _
  calc
    _ ≤ ∑ _x ∈ list y, T y (bestInput T y) :=
      Finset.sum_le_sum fun x _ => le_bestInput T y x
    _ = (list y).card * T y (bestInput T y) := by simp
    _ ≤ _ := mul_le_mul_of_nonneg_right (by exact_mod_cast hv y) (hn y _)

omit [Nonempty X] in
/-- Total positive discrepancy controls the loss of any list decoder, with no
factor for list size in the approximation error. -/
theorem listRecoveryMass_stable (T S : Y → X → ℝ) (list : Y → Finset X) :
    listRecoveryMass T list ≤ listRecoveryMass S list + ∑ x, ∑ y, max (T y x - S y x) 0 := by
  classical
  have one (y : Y) : (∑ x ∈ list y, T y x) ≤
      (∑ x ∈ list y, S y x) + ∑ x, max (T y x - S y x) 0 := by
    calc
      _ ≤ ∑ x ∈ list y, (S y x + max (T y x - S y x) 0) :=
        Finset.sum_le_sum fun x _ => by linarith [le_max_left (T y x - S y x) 0]
      _ ≤ _ := by
        rw [Finset.sum_add_distrib]
        exact add_le_add le_rfl (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
          fun x _ _ => le_max_right _ _)
  simpa [listRecoveryMass, Finset.sum_add_distrib, Finset.sum_comm (s := Finset.univ (α := Y))
    (t := Finset.univ (α := X))] using Finset.sum_le_sum (s := Finset.univ) (fun y _ => one y)

end FiniteChannel

section ObservedCut

variable {U V : Type*} [Fintype V] {n D : ℕ}

/-- Encode the message as a physical prefix, sample the Born continuation, then
apply an input-independent stochastic decoder to that continuation. -/
noncomputable def observedCut (mps : OpenMPS n D) (k : ℕ)
    (encode : U → (↥(prefixCut n k) → Fin 2))
    (K : V → (↥((prefixCut n k)ᶜ) → Fin 2) → ℝ) (v : V) (u : U) : ℝ :=
  ∑ z, K v z * conditionalProb (RBM.bipartitionMatrix (prefixCut n k) mps.eval)ᵀ z (encode u)

/-- Stochastic postprocessing of the complete physical suffix preserves the
bond obstruction, for every choice of input messages. -/
theorem observedCut_distinguishability_le [Fintype U] [Nonempty U] (mps : OpenMPS n D) (k : ℕ)
    (encode : U → (↥(prefixCut n k) → Fin 2))
    (K : V → (↥((prefixCut n k)ᶜ) → Fin 2) → ℝ)
    (hK : ∀ v z, 0 ≤ K v z) (hKs : ∀ z, ∑ v, K v z = 1) :
    distinguishability (observedCut mps k encode K) ≤ D := by
  let A := (RBM.bipartitionMatrix (prefixCut n k) mps.eval)ᵀ
  calc
    _ ≤ distinguishability (fun z u => conditionalProb A z (encode u)) :=
      distinguishability_postprocess_le _ K hK hKs
    _ ≤ distinguishability (conditionalProb A) := distinguishability_precompose_le _ encode
    _ ≤ D := openMPS_conditional_mass_le mps k _

/-- With positive Born mass on the encoded prefixes, the observed channel is
normalized. This is the hypothesis under which half the `ℓ¹` distance equals TV. -/
theorem observedCut_sum (mps : OpenMPS n D) (k : ℕ)
    (encode : U → (↥(prefixCut n k) → Fin 2))
    (K : V → (↥((prefixCut n k)ᶜ) → Fin 2) → ℝ)
    (hKs : ∀ z, ∑ v, K v z = 1)
    (hpos : ∀ u, 0 < ∑ z, ‖(RBM.bipartitionMatrix (prefixCut n k) mps.eval)ᵀ z (encode u)‖ ^ 2)
    (u : U) : ∑ v, observedCut mps k encode K v u = 1 := by
  unfold observedCut
  rw [Finset.sum_comm]
  simp_rw [← Finset.sum_mul, hKs, one_mul, conditionalProb]
  rw [← Finset.sum_div, div_self (hpos u).ne']

/-- Approximation of a stochastic channel which admits successful list decoding
forces a large Born bond. The allowed list size multiplies the bond, while the
TV approximation error enters additively in success probability. -/
theorem list_bond_lower_of_meanTV [Fintype U] [Nonempty U] (mps : OpenMPS n D) (k : ℕ)
    (encode : U → (↥(prefixCut n k) → Fin 2))
    (K : V → (↥((prefixCut n k)ᶜ) → Fin 2) → ℝ)
    (hK : ∀ v z, 0 ≤ K v z) (hKs : ∀ z, ∑ v, K v z = 1)
    (hpos : ∀ u, 0 < ∑ z, ‖(RBM.bipartitionMatrix (prefixCut n k) mps.eval)ᵀ z (encode u)‖ ^ 2)
    (T : V → U → ℝ) (hs : ∀ u, ∑ v, T v u = 1) (list : V → Finset U)
    (v : ℕ) (hv : ∀ y, (list y).card ≤ v)
    (ε : ℝ) (he : (∑ u, (∑ y, |T y u - observedCut mps k encode K y u|) / 2)
      ≤ Fintype.card U * ε) :
    listRecoveryMass T list - Fintype.card U * ε ≤ (v : ℝ) * D := by
  let S := observedCut mps k encode K
  have hm u : ∑ y, T y u = ∑ y, S y u :=
    (hs u).trans (observedCut_sum mps k encode K hKs hpos u).symm
  have hdiff := listRecoveryMass_stable T S list
  simp_rw [fun u => positive_discrepancy_eq_totalVariation (fun y => T y u) (fun y => S y u)
    (hm u)] at hdiff
  have hn y u : 0 ≤ S y u := Finset.sum_nonneg fun z _ =>
    mul_nonneg (hK y z) (conditionalProb_mem_unit _ _ _).1
  have hbound := (listRecoveryMass_le S hn list v hv).trans (mul_le_mul_of_nonneg_left
    (observedCut_distinguishability_le mps k encode K hK hKs) (Nat.cast_nonneg v))
  change (∑ u, (∑ y, |T y u - S y u|) / 2) ≤ Fintype.card U * ε at he
  linarith

end ObservedCut

section IndependentReadouts

variable {I : Type*} [Fintype I] [DecidableEq I] {X Y : I → Type*}
  [∀ i, Fintype (X i)] [∀ i, Nonempty (X i)] [∀ i, Fintype (Y i)]

/-- Independent conditional generation given the coordinatewise messages. -/
noncomputable def independentReadout (T : ∀ i, Y i → X i → ℝ)
    (ys : ∀ i, Y i) (xs : ∀ i, X i) : ℝ :=
  ∏ i, T i (ys i) (xs i)

/-- Independent channels tensorize exactly, even with different alphabets and
noise levels at each coordinate. -/
theorem distinguishability_independent (T : ∀ i, Y i → X i → ℝ)
    (hn : ∀ i y x, 0 ≤ T i y x) :
    distinguishability (independentReadout T) = ∏ i, distinguishability (T i) := by
  classical
  let read (ys : ∀ i, Y i) (i : I) := bestInput (T i) (ys i)
  have eqmax (ys : ∀ i, Y i) : independentReadout T ys (bestInput (independentReadout T) ys) =
      ∏ i, T i (ys i) (read ys i) := by
    apply le_antisymm
    · apply Finset.prod_le_prod₀
      · exact fun i _ => hn i _ _
      · exact fun i _ => le_bestInput (T i) _ _
    · exact le_bestInput (independentReadout T) ys (read ys)
  unfold distinguishability
  simp_rw [eqmax]
  exact (Fintype.prod_sum (fun i y => T i y (bestInput (T i) y))).symm

/-- A joint readout of one Born tensor-train cut may use any deterministic
prefix encoding and any stochastic decoder of the sampled suffix. Approximating
independent target channels still requires a bond at least the product of their
distinguishabilities, less the total positive discrepancy across messages. -/
theorem independent_readout_bond_lower {n D : ℕ} (mps : OpenMPS n D) (k : ℕ)
    (encode : (∀ i, X i) → (↥(prefixCut n k) → Fin 2))
    (K : (∀ i, Y i) → (↥((prefixCut n k)ᶜ) → Fin 2) → ℝ)
    (hK : ∀ ys z, 0 ≤ K ys z) (hKs : ∀ z, ∑ ys, K ys z = 1)
    (T : ∀ i, Y i → X i → ℝ) (hn : ∀ i y x, 0 ≤ T i y x)
    (budget : ℝ)
    (he : (∑ xs, ∑ ys, max (independentReadout T ys xs - observedCut mps k encode K ys xs) 0)
      ≤ budget) :
    (∏ i, distinguishability (T i)) - budget ≤ D := by
  have h := distinguishability_stable (independentReadout T) (observedCut mps k encode K)
  rw [distinguishability_independent T hn] at h
  linarith [observedCut_distinguishability_le mps k encode K hK hKs]

/-- For independent normalized targets and positive-mass physical prefixes,
approximation in mean per-message TV forces a multiplicative bond lower bound. -/
theorem independent_readout_bond_lower_of_meanTV {n D : ℕ} (mps : OpenMPS n D) (k : ℕ)
    (encode : (∀ i, X i) → (↥(prefixCut n k) → Fin 2))
    (K : (∀ i, Y i) → (↥((prefixCut n k)ᶜ) → Fin 2) → ℝ)
    (hK : ∀ ys z, 0 ≤ K ys z) (hKs : ∀ z, ∑ ys, K ys z = 1)
    (hpos : ∀ xs, 0 < ∑ z, ‖(RBM.bipartitionMatrix (prefixCut n k) mps.eval)ᵀ z (encode xs)‖ ^ 2)
    (T : ∀ i, Y i → X i → ℝ) (hn : ∀ i y x, 0 ≤ T i y x) (hs : ∀ i x, ∑ y, T i y x = 1)
    (ε : ℝ) (he : (∑ xs, (∑ ys, |independentReadout T ys xs - observedCut mps k encode K ys xs|)
      / 2) ≤ Fintype.card (∀ i, X i) * ε) :
    (∏ i, distinguishability (T i)) - Fintype.card (∀ i, X i) * ε ≤ D := by
  have mass xs : ∑ ys, independentReadout T ys xs = ∑ ys, observedCut mps k encode K ys xs := by
    rw [observedCut_sum mps k encode K hKs hpos]
    unfold independentReadout
    rw [← Fintype.prod_sum (fun i y => T i y (xs i))]
    simp [hs]
  have h := distinguishability_le_of_meanTV (independentReadout T) _ mass ε he
  rw [distinguishability_independent T hn] at h
  exact h.trans (observedCut_distinguishability_le mps k encode K hK hKs)

end IndependentReadouts

/-- Width-two positional softmax attention supplies an explicit single-message
factor in the product theorem, valid at every alphabet size and positive gain. -/
theorem positional_distinguishability_lower {q : ℕ} [NeZero q] (g : ℝ) (hg : 0 < g) :
    (q : ℝ) * (1 / (1 + 2 * (Real.exp (-g) / (1 - Real.exp (-g))))) ≤
      distinguishability (fun y x => Attention.softmax (Attention.positionalScores q g) x y) := by
  have h := (Finset.sum_le_sum (s := Finset.univ)
    (fun (x : Fin q) _ => Attention.positional_diagonal_uniform g hg x)).trans
    (selected_mass_le_distinguishability
      (fun y x => Attention.softmax (Attention.positionalScores q g) x y) id)
  simpa using h

/-- A partial Fourier dictionary realizes the optimal copy probability on every label:
for every finite alphabet and every positive bond dimension at most the alphabet size,
its factorization through that bond attains the ratio of the two sizes on every input. -/
theorem exists_uniform_optimal_copy (X : Type*) [Fintype X] [Nonempty X] (D : ℕ)
    (hD : 0 < D) (hDX : D ≤ Fintype.card X) :
    ∃ F : Matrix X (Fin D) ℂ, (F * Fᴴ).rank = D ∧
      (∀ x, 0 < ∑ y, ‖(F * Fᴴ) y x‖ ^ 2) ∧
      ∀ x, conditionalProb (F * Fᴴ) x x = (D : ℝ) / Fintype.card X := by
  classical
  let N := Fintype.card X
  let : NeZero N := ⟨Fintype.card_ne_zero⟩
  let e : X ≃ ZMod N := (Fintype.equivFin X).trans (ZMod.finEquiv N).toEquiv
  let k : Fin D ↪ ZMod N := (Fin.castLEEmb hDX).trans (ZMod.finEquiv N).toEquiv.toEmbedding
  let F : Matrix X (Fin D) ℂ := Matrix.of fun x j => ZMod.stdAddChar (e x * k j)
  let A := F * Fᴴ
  have phase (z : ZMod N) : star (ZMod.stdAddChar z) = ZMod.stdAddChar (-z) := by
    simp only [Complex.star_def, ZMod.stdAddChar_apply, AddChar.map_neg_eq_inv]
    exact (Circle.coe_inv_eq_conj _).symm
  have gram : Fᴴ * F = (N : ℂ) • (1 : Matrix (Fin D) (Fin D) ℂ) := by
    ext i j
    simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, F, Matrix.of_apply, phase,
      ← AddChar.map_add_eq_mul]
    have combine (x : X) : -(e x * k i) + e x * k j = e x * (k j - k i) := by ring
    simp_rw [combine]
    rw [Fintype.sum_equiv e (fun x => ZMod.stdAddChar (e x * (k j - k i)))
      (fun z => ZMod.stdAddChar (z * (k j - k i))) (fun _ => rfl),
      AddChar.sum_mulShift _ (ZMod.isPrimitive_stdAddChar N)]
    by_cases hij : i = j
    · simp [hij, ZMod.card]
    · simp [sub_eq_zero, Ne.symm hij, hij]
  have diag (x : X) : A x x = (D : ℂ) := by
    simp only [A, Matrix.mul_apply, Matrix.conjTranspose_apply, F, Matrix.of_apply, phase,
      ← AddChar.map_add_eq_mul, add_neg_cancel, AddChar.map_zero_eq_one]
    simp
  have square : Aᴴ * A = (N : ℂ) • A := by
    change (F * Fᴴ)ᴴ * (F * Fᴴ) = _
    rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose, Matrix.mul_assoc,
      ← Matrix.mul_assoc Fᴴ F, gram, Matrix.smul_mul, Matrix.one_mul, Matrix.mul_smul]
  have mass (x : X) : (∑ y, ‖A y x‖ ^ 2) = (N : ℝ) * D := by
    have he := congrArg (fun M : Matrix X X ℂ => M x x) square
    simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, Complex.star_def, Complex.conj_mul',
      Matrix.smul_apply, smul_eq_mul, diag] at he
    exact_mod_cast he
  have posN : 0 < (N : ℝ) := by exact_mod_cast Fintype.card_pos (α := X)
  have posD : 0 < (D : ℝ) := by exact_mod_cast hD
  have diagonal (x : X) : conditionalProb A x x = (D : ℝ) / N := by
    rw [conditionalProb, diag, mass]
    simp only [Complex.norm_natCast]
    field_simp
  have upper : A.rank ≤ D := by
    simpa [A] using (Matrix.rank_mul_le_left F Fᴴ).trans F.rank_le_card_width
  have lower := conditional_mass_le_rank A id
  simp only [id_eq, diagonal, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at lower
  change (N : ℝ) * ((D : ℝ) / N) ≤ A.rank at lower
  have cancel : (N : ℝ) * ((D : ℝ) / N) = D := by field_simp
  rw [cancel] at lower
  exact ⟨F, le_antisymm upper (by exact_mod_cast lower), fun x => (mass x) ▸ mul_pos posN posD,
    diagonal⟩

/-- The minimax one-shot copy probability for a Born factorization through a bond
of size `D` is exactly `D / card X`. This holds for every alphabet size. -/
theorem uniform_copy_through_bond_iff (X : Type*) [Fintype X] [Nonempty X] (D : ℕ)
    (hD : 0 < D) (hDX : D ≤ Fintype.card X) (p : ℝ) :
    (∃ (L : Matrix X (Fin D) ℂ) (R : Matrix (Fin D) X ℂ),
      ∀ x, p ≤ conditionalProb (L * R) x x) ↔ p ≤ (D : ℝ) / Fintype.card X := by
  constructor
  · rintro ⟨L, R, h⟩
    have bound := (Finset.sum_le_sum (s := Finset.univ) (fun x _ => h x)).trans
      (factored_conditional_mass_le L R id)
    simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Fintype.card_fin] at bound
    apply (le_div_iff₀ (show 0 < (Fintype.card X : ℝ) by exact_mod_cast Fintype.card_pos)).mpr
    simpa only [mul_comm p] using bound
  · intro hp
    obtain ⟨F, _, _, h⟩ := exists_uniform_optimal_copy X D hD hDX
    exact ⟨F, Fᴴ, fun x => (h x) ▸ hp⟩

/-- For a positive-mass Born column, the total variation from a perfect copy
equals the probability of sampling an incorrect label. -/
theorem totalVariation_copy_eq {X : Type*} [Fintype X] [DecidableEq X]
    (A : Matrix X X ℂ) (x : X) (hpos : 0 < ∑ y, ‖A y x‖ ^ 2) :
    (∑ y, |(if y = x then (1 : ℝ) else 0) - conditionalProb A y x|) / 2 =
      1 - conditionalProb A x x := by
  have normed : ∑ y, conditionalProb A y x = 1 := by
    simp only [conditionalProb, ← Finset.sum_div, div_self hpos.ne']
  have point (y : X) :
      |(if y = x then (1 : ℝ) else 0) - conditionalProb A y x| =
      conditionalProb A y x + (if y = x then 1 - 2 * conditionalProb A x x else 0) := by
    by_cases hy : y = x
    · subst y
      simp [abs_of_nonneg (sub_nonneg.mpr (conditionalProb_mem_unit A x x).2)]
      ring
    · simp [hy, abs_of_nonneg (conditionalProb_mem_unit A y x).1]
  simp_rw [point]
  rw [Finset.sum_add_distrib, normed]
  simp
  ring

/-- At any positive rank budget, the smallest worst-prefix total variation from
the exact copy channel is `1 - min D (card X) / card X`. Every allowed tolerance
above this value is achieved by a normalized Born channel. -/
theorem uniform_copy_TV_iff (X : Type*) [Fintype X] [Nonempty X] [DecidableEq X]
    (D : ℕ) (ε : ℝ) :
    (∃ A : Matrix X X ℂ, A.rank ≤ D ∧ (∀ x, 0 < ∑ y, ‖A y x‖ ^ 2) ∧
      ∀ x, (∑ y, |(if y = x then (1 : ℝ) else 0) - conditionalProb A y x|) / 2 ≤ ε) ↔
        0 < D ∧ 1 - ((min D (Fintype.card X) : ℕ) : ℝ) / Fintype.card X ≤ ε := by
  classical
  have posN : 0 < (Fintype.card X : ℝ) := by exact_mod_cast Fintype.card_pos
  constructor
  · rintro ⟨A, hRank, hPos, hTV⟩
    have nonzero : 0 < D := by
      let x : X := Classical.choice ‹Nonempty X›
      have bound := conditional_mass_le_rank A (fun _ => x)
      simp only [conditionalProb, ← Finset.sum_div, div_self (hPos x).ne'] at bound
      have hr : 1 ≤ A.rank := by exact_mod_cast bound
      omega
    refine ⟨nonzero, ?_⟩
    have point (x : X) : 1 - ε ≤ conditionalProb A x x := by
      have h := hTV x
      rw [totalVariation_copy_eq A x (hPos x)] at h
      linarith
    have h := (Finset.sum_le_sum (s := Finset.univ) (fun x _ => point x)).trans
      (conditional_mass_le_rank A id)
    simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at h
    have hcard : A.rank ≤ min D (Fintype.card X) := le_min hRank A.rank_le_card_width
    have hmin : (1 - ε) ≤ ((min D (Fintype.card X) : ℕ) : ℝ) / Fintype.card X := by
      apply (le_div_iff₀ posN).mpr
      rw [mul_comm]
      exact h.trans (by exact_mod_cast hcard)
    linarith
  · rintro ⟨hD, h⟩
    let d := min D (Fintype.card X)
    have hd : 0 < d := lt_min hD Fintype.card_pos
    obtain ⟨F, hr, hp, hf⟩ := exists_uniform_optimal_copy X d hd (min_le_right ..)
    refine ⟨F * Fᴴ, hr.le.trans (min_le_left ..), hp, fun x => ?_⟩
    rw [totalVariation_copy_eq _ x (hp x), hf]
    exact h

end RigorousNN.Autoregressive.BornCopy
