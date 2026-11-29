/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Transformer

/-!
# One Attention Head Suffices

This file sharpens the head counts of `RigorousNN.Autoregressive.Transformer`.

1. **Universality with one head** (`arState_exact_oneHead_transformer`,
   `normalized_state_exact_oneHead_transformer`): because the readout of a
   `CausalTransformerQS` is an arbitrary normalized function of the context, a single
   uniform-attention head with key dimension `0` already represents every autoregressive
   state, hence every normalized `n`-qubit state. Head counts are therefore meaningful
   only for a prescribed readout.
2. **Zero heads give product states** (`zeroHead_eval_mul`): a transformer with no
   attention head satisfies the product-state identity on every pair of sites, for every
   readout.
3. **Graph states with one head and the phase readout**
   (`quadraticPhase_exact_oneHead_transformer`, `graphState_exact_oneHead_transformer`):
   the phase readout `2^{-1/2} exp(i π s y)` is `2`-periodic on integer contexts, so the
   data head with shift `2` needs no baseline head. By `quadraticPhase_not_zeroHead`
   one head is optimal.
4. **Volume law with one head** (`oneHead_transformer_volumeLaw_exceeds_mps`,
   `oneHead_transformer_volumeLaw_exceeds_linearRNN`).
5. **Stabilizer states with one head and the parity-and-phase readout**
   (`stabilizer_exact_oneHead_parityPhase_transformer`): one head carries both causal
   `𝔽₂` functionals of the stabilizer normal form in different digits of its output.
   The same holds for one linear-attention head
   (`stabilizer_exact_oneHead_linear_transformer`).
-/

open scoped BigOperators

namespace RigorousNN
namespace Autoregressive

open RigorousNN.NN
open RigorousNN.RBM
open RigorousNN.Stabilizer

/-! ## Universality with one uniform-attention head -/

/-- The binary value `∑ j, pref j * 2 ^ j` of a prefix. -/
def prefixCode {i : ℕ} (pref : Fin i → Fin 2) : ℕ :=
  ∑ j : Fin i, (pref j : ℕ) * 2 ^ (j : ℕ)

lemma prefixCode_injective (i : ℕ) : Function.Injective (prefixCode (i := i)) := by
  intro p q h
  apply finFunctionFinEquiv.injective
  apply Fin.ext
  rw [finFunctionFinEquiv_apply, finFunctionFinEquiv_apply]
  exact h

/-- The uniform-attention head with key dimension `0` whose value at token `(j, b)` is
`b * 2 ^ j`: at step `i` it outputs `prefixCode pref / (i + 1)`. -/
noncomputable def codeHead (n : ℕ) : AttentionHead (1 + (n + n)) 0 1 :=
  tableHead (fun _ d => d.elim0) (fun d => d.elim0) (fun _ _ d => d.elim0) 0
    (fun j b => (b : ℕ) * 2 ^ (j : ℕ))

lemma codeHead_eval {n : ℕ} (i : Fin n) (v : Fin n → Fin 2) :
    (codeHead n).attend (causalMask (n + 1)) (embedSeq v) i.castSucc 0 =
      (prefixCode (fun j : Fin i => v ⟨j.1, lt_trans j.2 i.2⟩) : ℝ) / ((i : ℕ) + 1) := by
  refine (tableHead_attend _ _ _ _ _ v i).trans ?_
  simp only [Finset.univ_eq_empty, Finset.sum_empty, Real.exp_zero, one_mul,
    mul_zero, zero_add, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_one]
  unfold prefixCode
  push_cast
  rw [add_comm]

/-- **Universality with one head.** Every autoregressive state is realized identically by
a 1-layer standard-softmax causal Transformer with a single attention head, key dimension
`0` and feature dimension `1`. -/
theorem arState_exact_oneHead_transformer {n : ℕ} (ar : ARState n) :
    ∃ tr : CausalTransformerQS n 1 0 1, ∀ v : Fin n → Fin 2, tr.eval v = ar.eval v := by
  classical
  let tr : CausalTransformerQS n 1 0 1 :=
    { heads := fun _ => codeHead n
      outWeight := fun _ _ => 1
      readout := fun i y s =>
        if h : ∃ pref : Fin i → Fin 2, (prefixCode pref : ℝ) / ((i : ℕ) + 1) = y 0 then
          ar.cond i h.choose s
        else if s = 0 then 1 else 0
      readout_norm_sq := fun i y => by
        by_cases h : ∃ pref : Fin i → Fin 2, (prefixCode pref : ℝ) / ((i : ℕ) + 1) = y 0
        · simp only [h, ↓reduceDIte]
          exact ar.cond_norm_sq i h.choose
        · simp only [h, ↓reduceDIte]
          rw [Fin.sum_univ_two]
          simp }
  have hread : ∀ (i : Fin n) (pref : Fin i → Fin 2) (y : Fin 1 → ℝ) (s : Fin 2),
      (prefixCode pref : ℝ) / ((i : ℕ) + 1) = y 0 → tr.readout i y s = ar.cond i pref s := by
    intro i pref y s hy
    have hex : ∃ p : Fin i → Fin 2, (prefixCode p : ℝ) / ((i : ℕ) + 1) = y 0 := ⟨pref, hy⟩
    have hchoose : hex.choose = pref := by
      apply prefixCode_injective
      have hspec := hex.choose_spec.trans hy.symm
      have hpos : ((i : ℕ) : ℝ) + 1 ≠ 0 := by positivity
      exact_mod_cast (div_left_inj' hpos).mp hspec
    simp only [tr, hex, ↓reduceDIte, hchoose]
  refine ⟨tr, fun v => ?_⟩
  unfold CausalTransformerQS.eval ARState.eval
  refine Finset.prod_congr rfl fun i _ => ?_
  have hctx : (prefixCode (fun j : Fin i => v ⟨j.1, lt_trans j.2 i.2⟩) : ℝ) / ((i : ℕ) + 1) =
      tr.context v i 0 := by
    rw [CausalTransformerQS.context_apply]
    simp only [tr, Finset.univ_unique, Finset.sum_singleton, one_mul]
    exact (codeHead_eval i v).symm
  exact hread i _ _ (v i) hctx

/-- **Every normalized state is a one-head Transformer state.** -/
theorem normalized_state_exact_oneHead_transformer {n : ℕ} (hn : 0 < n)
    (ψ : (Fin n → Fin 2) → ℂ) (hψ : (∑ v : Fin n → Fin 2, ‖ψ v‖ ^ 2) = 1) :
    ∃ tr : CausalTransformerQS n 1 0 1, ∀ v : Fin n → Fin 2, tr.eval v = ψ v := by
  obtain ⟨ar, har⟩ := exists_exact_ar_representation hn ψ hψ
  obtain ⟨tr, htr⟩ := arState_exact_oneHead_transformer ar
  exact ⟨tr, fun v => (htr v).trans (har v)⟩

/-! ## Zero heads give product states -/

/-- A transformer with no attention head evaluates to a product of single-site factors. -/
theorem zeroHead_eval_eq_prod {n dk m : ℕ} (tr : CausalTransformerQS n 0 dk m)
    (v : Fin n → Fin 2) :
    tr.eval v = ∏ i : Fin n, tr.readout i (fun _ => 0) (v i) := by
  unfold CausalTransformerQS.eval
  refine Finset.prod_congr rfl fun i _ => ?_
  have hctx : tr.context v i = fun _ => 0 := by
    funext r
    rw [CausalTransformerQS.context_apply]
    simp
  rw [hctx]

/-- The configuration with bit `s` at site `a`, bit `t` at site `b`, and `0` elsewhere. -/
def pairConfig {n : ℕ} (a b : Fin n) (s t : Fin 2) : Fin n → Fin 2 :=
  fun i => if i = a then s else if i = b then t else 0

/-- **Zero heads cannot entangle.** A transformer with no attention head satisfies the
product-state identity on every pair of distinct sites, whatever its readout. -/
theorem zeroHead_eval_mul {n dk m : ℕ} (tr : CausalTransformerQS n 0 dk m) {a b : Fin n}
    (hab : a ≠ b) :
    tr.eval (pairConfig a b 0 0) * tr.eval (pairConfig a b 1 1) =
      tr.eval (pairConfig a b 1 0) * tr.eval (pairConfig a b 0 1) := by
  simp only [zeroHead_eval_eq_prod, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun i _ => ?_
  by_cases hia : i = a
  · subst hia
    simp [pairConfig, mul_comm]
  · by_cases hib : i = b
    · subst hib
      simp [pairConfig, hia]
    · simp [pairConfig, hia, hib]

/-! ## One head with the phase readout: quadratic-phase and graph states -/

private lemma zmodMatrix_bounds {n : ℕ} (A : Fin n → Fin n → ZMod 2) {c Z : ℝ} (hc : 1 ≤ c)
    (hZ : (c + 1) * (n : ℝ) < Z) :
    0 < Z ∧
      (∀ i j : Fin n, j < i → 0 < ((A i j).val : ℝ) + c) ∧
      (∀ i : Fin n, (i.val : ℝ) < Z) ∧
      (∀ i : Fin n, (∑ j : Fin i, (((A i ⟨j.1, lt_trans j.2 i.2⟩).val : ℝ) + c)) < Z) := by
  have hn : (0 : ℝ) ≤ (n : ℝ) := Nat.cast_nonneg n
  have hcn : 0 ≤ c * (n : ℝ) := mul_nonneg (by linarith) hn
  refine ⟨by nlinarith, ?_, ?_, ?_⟩
  · intro i j _
    have h0 : (0 : ℝ) ≤ ((A i j).val : ℝ) := Nat.cast_nonneg _
    linarith
  · intro i
    have hi : (i.val : ℝ) < (n : ℝ) := Nat.cast_lt.mpr i.isLt
    nlinarith
  · intro i
    have hle : (∑ j : Fin i, (((A i ⟨j.1, lt_trans j.2 i.2⟩).val : ℝ) + c)) ≤
        ∑ _j : Fin i, (c + 1) := by
      refine Finset.sum_le_sum fun j _ => ?_
      have hlt : (A i ⟨j.1, lt_trans j.2 i.2⟩).val < 2 := ZMod.val_lt _
      have hle1 : ((A i ⟨j.1, lt_trans j.2 i.2⟩).val : ℝ) ≤ 1 := by
        exact_mod_cast (Nat.lt_succ_iff.mp hlt)
      linarith
    have hsum : (∑ _j : Fin i, (c + 1)) = (c + 1) * (i.val : ℝ) := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      ring
    have hi : (i.val : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr i.isLt.le
    have hc1 : 0 ≤ c + 1 := by linarith
    have := mul_le_mul_of_nonneg_left hi hc1
    linarith

/-- Explicit 1-layer, **1-head** standard-softmax Causal Transformer with the phase readout
realizing any normalized quadratic-phase state. The head computes
`∑_{j < i} (Q j i + 2) v_j`, which agrees modulo `2` with `∑_{j < i} Q j i v_j`. -/
noncomputable def oneHeadQuadraticPhaseTransformer {n : ℕ} (Q : Fin n → Fin n → ZMod 2) :
    CausalTransformerQS n 1 (n + 1) 1 where
  heads := fun _ => shiftedDataHead (fun i j => ((Q j i).val : ℝ)) 2 (3 * (n : ℝ) + 1)
  outWeight := fun _ _ => 3 * (n : ℝ) + 1
  readout _ y s :=
    Complex.invSqrtTwo * Complex.exp (((((s : ℕ) : ℝ) * y 0 : ℝ) : ℂ) * (Real.pi * Complex.I))
  readout_norm_sq i y := (quadraticPhaseTransformer Q).readout_norm_sq i y

lemma oneHeadQuadraticPhaseTransformer_context {n : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (v : Fin n → Fin 2) (i : Fin n) :
    (oneHeadQuadraticPhaseTransformer Q).context v i 0 =
      (quadraticPhaseTransformer Q).context v i 0 +
        2 * ((∑ j : Fin i, (v ⟨j.1, lt_trans j.2 i.2⟩ : ℕ) : ℕ) : ℝ) := by
  have hb1 := zmodMatrix_bounds (fun i j => Q j i) (c := 1) (Z := 2 * (n : ℝ) + 1) le_rfl
    (by linarith)
  have hb2 := zmodMatrix_bounds (fun i j => Q j i) (c := 2) (Z := 3 * (n : ℝ) + 1)
    (by norm_num) (by linarith)
  have hold : (quadraticPhaseTransformer Q).context v i 0 =
      ∑ j : Fin i, ((Q ⟨j.1, lt_trans j.2 i.2⟩ i).val : ℝ) *
        ((v ⟨j.1, lt_trans j.2 i.2⟩ : ℕ) : ℝ) := by
    rw [CausalTransformerQS.context_apply, Fin.sum_univ_two]
    unfold quadraticPhaseTransformer
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Fin.isValue, ↓reduceIte,
      Fin.one_eq_zero_iff, Nat.reduceEqDiff]
    have hlin := twoHead_exact_causal_linear_of_bounds
      (fun i j => ((Q j i).val : ℝ)) hb1.1 hb1.2.1 hb1.2.2.1 hb1.2.2.2 i v
    simp only [mul_one] at hlin
    rw [hlin]
  have hnew : (oneHeadQuadraticPhaseTransformer Q).context v i 0 =
      ∑ j : Fin i, (((Q ⟨j.1, lt_trans j.2 i.2⟩ i).val : ℝ) + 2) *
        ((v ⟨j.1, lt_trans j.2 i.2⟩ : ℕ) : ℝ) := by
    rw [CausalTransformerQS.context_apply]
    unfold oneHeadQuadraticPhaseTransformer
    simp only [Finset.univ_unique, Finset.sum_singleton]
    rw [shiftedDataHead_eval _ i (hb2.2.1 i) (hb2.2.2.2 i) v]
    exact mul_div_cancel₀ _ hb2.1.ne'
  rw [hold, hnew]
  push_cast
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- The one-head and two-head quadratic-phase transformers define the same state. -/
theorem oneHeadQuadraticPhaseTransformer_eval_eq {n : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (v : Fin n → Fin 2) :
    (oneHeadQuadraticPhaseTransformer Q).eval v = (quadraticPhaseTransformer Q).eval v := by
  unfold CausalTransformerQS.eval
  refine Finset.prod_congr rfl fun i _ => ?_
  change Complex.invSqrtTwo * Complex.exp (((((v i : ℕ) : ℝ) *
      (oneHeadQuadraticPhaseTransformer Q).context v i 0 : ℝ) : ℂ) * (Real.pi * Complex.I)) =
    Complex.invSqrtTwo * Complex.exp (((((v i : ℕ) : ℝ) *
      (quadraticPhaseTransformer Q).context v i 0 : ℝ) : ℂ) * (Real.pi * Complex.I))
  rw [oneHeadQuadraticPhaseTransformer_context, exp_phase_add_even]

/-- **One head suffices for quadratic-phase states.** Every `n`-qubit normalized
quadratic-phase state is realized identically by a 1-layer, 1-head standard-softmax Causal
Transformer whose readout is the fixed phase readout `s ↦ 2^{-1/2} exp(i π s y)`. -/
theorem quadraticPhase_exact_oneHead_transformer {n : ℕ} (Q : Fin n → Fin n → ZMod 2) :
    ∃ tr : CausalTransformerQS n 1 (n + 1) 1,
      (∀ (i : Fin n) (y : Fin 1 → ℝ) (s : Fin 2), tr.readout i y s =
        Complex.invSqrtTwo *
          Complex.exp (((((s : ℕ) : ℝ) * y 0 : ℝ) : ℂ) * (Real.pi * Complex.I))) ∧
      ∀ v : Fin n → Fin 2,
        tr.eval v =
          Complex.invSqrtTwo ^ n *
            ∏ i : Fin n, ∏ j : Fin n with i < j,
              (-1 : ℂ) ^ ((Q i j).val * (v i : ℕ) * (v j : ℕ)) :=
  ⟨oneHeadQuadraticPhaseTransformer Q, fun _ _ _ => rfl, fun v => by
    rw [oneHeadQuadraticPhaseTransformer_eval_eq, quadraticPhaseTransformer_eval]⟩

/-- **One head suffices for graph states**, with the fixed phase readout. -/
theorem graphState_exact_oneHead_transformer {n : ℕ} (edges : List (Fin n × Fin n))
    (hloopless : ∀ e ∈ edges, e.1 ≠ e.2) :
    ∃ tr : CausalTransformerQS n 1 (n + 1) 1,
      (∀ (i : Fin n) (y : Fin 1 → ℝ) (s : Fin 2), tr.readout i y s =
        Complex.invSqrtTwo *
          Complex.exp (((((s : ℕ) : ℝ) * y 0 : ℝ) : ℂ) * (Real.pi * Complex.I))) ∧
      ∀ v : Fin n → Fin 2, tr.eval v = Complex.invSqrtTwo ^ n * graphState edges v := by
  rcases graphState_eq_quadraticPhase edges hloopless with ⟨Q, hQ⟩
  rcases quadraticPhase_exact_oneHead_transformer Q with ⟨tr, hread, htr⟩
  exact ⟨tr, hread, fun v => by rw [htr v, hQ v]⟩

/-! ## Zero heads do not suffice: the head count `1` is tight -/

/-- The quadratic-phase amplitude on a two-site configuration is the phase of that pair. -/
lemma quadraticPhase_pairConfig {n : ℕ} (Q : Fin n → Fin n → ZMod 2) {a b : Fin n}
    (hab : a < b) (s t : Fin 2) :
    (∏ i : Fin n, ∏ j : Fin n with i < j,
      (-1 : ℂ) ^ ((Q i j).val * (pairConfig a b s t i : ℕ) * (pairConfig a b s t j : ℕ))) =
      (-1 : ℂ) ^ ((Q a b).val * (s : ℕ) * (t : ℕ)) := by
  have hba : b ≠ a := hab.ne'
  rw [Finset.prod_eq_single a]
  · rw [Finset.prod_eq_single b]
    · simp [pairConfig, hba]
    · intro j hj hjb
      have hja : j ≠ a := ((Finset.mem_filter.mp hj).2).ne'
      simp [pairConfig, hja, hjb]
    · intro h
      exact absurd (Finset.mem_filter.mpr ⟨Finset.mem_univ b, hab⟩) h
  · intro i _ hia
    refine Finset.prod_eq_one fun j hj => ?_
    have hij : i < j := (Finset.mem_filter.mp hj).2
    by_cases hib : i = b
    · have hja : j ≠ a := fun h => by
        rw [hib, h] at hij
        exact absurd hij (not_lt.mpr hab.le)
      have hjb : j ≠ b := fun h => by
        rw [hib, h] at hij
        exact lt_irrefl _ hij
      simp [pairConfig, hja, hjb]
    · simp [pairConfig, hia, hib]
  · intro h
    exact absurd (Finset.mem_univ a) h

/-- **Zero heads do not suffice.** If the quadratic form `Q` couples some pair of sites,
no transformer without attention heads represents the quadratic-phase state of `Q`,
whatever its readout. Together with `quadraticPhase_exact_oneHead_transformer`, exactly
one head is necessary and sufficient. -/
theorem quadraticPhase_not_zeroHead {n dk m : ℕ} (Q : Fin n → Fin n → ZMod 2) {a b : Fin n}
    (hab : a < b) (hQ : Q a b = 1) (tr : CausalTransformerQS n 0 dk m) :
    ¬ ∀ v : Fin n → Fin 2,
      tr.eval v =
        Complex.invSqrtTwo ^ n *
          ∏ i : Fin n, ∏ j : Fin n with i < j,
            (-1 : ℂ) ^ ((Q i j).val * (v i : ℕ) * (v j : ℕ)) := by
  intro h
  have hmul := zeroHead_eval_mul tr hab.ne
  rw [h, h, h, h, quadraticPhase_pairConfig Q hab, quadraticPhase_pairConfig Q hab,
    quadraticPhase_pairConfig Q hab, quadraticPhase_pairConfig Q hab, hQ] at hmul
  have hc : Complex.invSqrtTwo ^ n ≠ 0 :=
    pow_ne_zero n (Complex.invSqrt_ne_zero (by norm_num : (0 : ℝ) < 2))
  have hval : (1 : ZMod 2).val = 1 := rfl
  simp only [hval, Fin.val_zero, Fin.val_one, mul_zero, mul_one, pow_zero, pow_one] at hmul
  have hsq : (Complex.invSqrtTwo ^ n) * (Complex.invSqrtTwo ^ n) = 0 := by
    linear_combination (-1 / 2 : ℂ) * hmul
  rcases mul_self_eq_zero.mp hsq with h0
  exact hc h0

/-! ## Volume-law separations with one head -/

/-- **One-head volume-law separation from periodic MPS.** Whenever `D ^ 2 < 2 ^ L`, a
1-layer, 1-head standard-softmax Causal Transformer on `2 L` qubits with the phase readout
is not a multiple of any periodic MPS of bond dimension `D`. -/
theorem oneHead_transformer_volumeLaw_exceeds_mps {L D : ℕ} (hDL : D ^ 2 < 2 ^ L) :
    ∃ tr : CausalTransformerQS (2 * L) 1 (2 * L + 1) 1,
      ∀ (T : MPSTensor 2 D) (c : ℂ),
        ∃ v : Fin (2 * L) → Fin 2, tr.eval v ≠ c * T.mpv v := by
  refine ⟨oneHeadQuadraticPhaseTransformer (pairingMatrix L), fun T c => ?_⟩
  have hne : Complex.invSqrtTwo ^ (2 * L) ≠ 0 :=
    pow_ne_zero (2 * L) (Complex.invSqrt_ne_zero (by norm_num : (0 : ℝ) < 2))
  rcases volumeLawRBM_not_mps hDL T (c / Complex.invSqrtTwo ^ (2 * L)) with ⟨v, hv⟩
  refine ⟨v, fun heq => hv ?_⟩
  have heval : (oneHeadQuadraticPhaseTransformer (pairingMatrix L)).eval v =
      (volumeLawTransformer L).eval v := oneHeadQuadraticPhaseTransformer_eval_eq _ v
  rw [heval, volumeLawTransformer_eval] at heq
  exact mul_left_cancel₀ hne (by rw [heq, ← mul_assoc, mul_div_cancel₀ _ hne])

/-- **One-head volume-law separation from open-boundary MPS and linear tensorial RNNs.** -/
theorem oneHead_transformer_volumeLaw_exceeds_linearRNN {L D : ℕ} (hDL : D < 2 ^ L) :
    ∃ tr : CausalTransformerQS (2 * L) 1 (2 * L + 1) 1,
      ∀ (rnn : LinearTensorialRNN (2 * L) D) (c : ℂ),
        ∃ v : Fin (2 * L) → Fin 2, tr.eval v ≠ c * rnn.eval v := by
  refine ⟨oneHeadQuadraticPhaseTransformer (pairingMatrix L), fun rnn c => ?_⟩
  have hne : Complex.invSqrtTwo ^ (2 * L) ≠ 0 :=
    pow_ne_zero (2 * L) (Complex.invSqrt_ne_zero (by norm_num : (0 : ℝ) < 2))
  rcases rbm_volumeLaw_exceeds_linearRNN hDL rnn (c / Complex.invSqrtTwo ^ (2 * L)) with
    ⟨v, hv⟩
  refine ⟨v, fun heq => hv ?_⟩
  have heval : (oneHeadQuadraticPhaseTransformer (pairingMatrix L)).eval v =
      (volumeLawTransformer L).eval v := oneHeadQuadraticPhaseTransformer_eval_eq _ v
  rw [heval, volumeLawTransformer_eval] at heq
  exact mul_left_cancel₀ hne (by rw [heq, ← mul_assoc, mul_div_cancel₀ _ hne])

/-! ## Stabilizer states -/

/-- The single softmax head used for stabilizer states. It stores the two causal `𝔽₂`
functionals `A` and `B` in different digits of one real number: its attention weights are
proportional to `A i j + 2 n · B i j + 4 n`. -/
noncomputable def stabilizerHead {n : ℕ} (A B : Fin n → Fin n → ZMod 2) :
    AttentionHead (1 + (n + n)) (n + 1) 1 :=
  shiftedDataHead (fun i j => ((A i j).val : ℝ) + 2 * (n : ℝ) * ((B i j).val : ℝ))
    (4 * (n : ℝ)) (6 * (n : ℝ) ^ 2 + (n : ℝ) + 1)

/-- Closed form of the stabilizer head: up to the normalization `Z = 6 n² + n + 1` it outputs
`a + 2 n · b + 4 n · w`, where `a`, `b` are the two causal functionals and `w` is the prefix
weight. -/
lemma stabilizerHead_eval {n : ℕ} (A B : Fin n → Fin n → ZMod 2) (i : Fin n)
    (v : Fin n → Fin 2) :
    (6 * (n : ℝ) ^ 2 + (n : ℝ) + 1) *
        (stabilizerHead A B).attend (causalMask (n + 1)) (embedSeq v) i.castSucc 0 =
      ((∑ j : Fin i, (A i ⟨j.1, lt_trans j.2 i.2⟩).val *
          (v ⟨j.1, lt_trans j.2 i.2⟩ : ℕ) : ℕ) : ℝ) +
        2 * (n : ℝ) *
          ((∑ j : Fin i, (B i ⟨j.1, lt_trans j.2 i.2⟩).val *
            (v ⟨j.1, lt_trans j.2 i.2⟩ : ℕ) : ℕ) : ℝ) +
        4 * (n : ℝ) * ((∑ j : Fin i, (v ⟨j.1, lt_trans j.2 i.2⟩ : ℕ) : ℕ) : ℝ) := by
  have hn : (1 : ℝ) ≤ (n : ℝ) := by exact_mod_cast i.pos
  have hval : ∀ z : ZMod 2, ((z.val : ℕ) : ℝ) ≤ 1 := fun z => by
    exact_mod_cast Nat.lt_succ_iff.mp (ZMod.val_lt z)
  have hval0 : ∀ z : ZMod 2, (0 : ℝ) ≤ ((z.val : ℕ) : ℝ) := fun z => Nat.cast_nonneg _
  have hpos : ∀ j : Fin n, j < i →
      0 < ((A i j).val : ℝ) + 2 * (n : ℝ) * ((B i j).val : ℝ) + 4 * (n : ℝ) := by
    intro j _
    have h1 := hval0 (A i j)
    have h2 := hval0 (B i j)
    have h3 : 0 ≤ 2 * (n : ℝ) * ((B i j).val : ℝ) := by positivity
    linarith
  have hZ : (∑ j : Fin i, (((A i ⟨j.1, lt_trans j.2 i.2⟩).val : ℝ) +
      2 * (n : ℝ) * ((B i ⟨j.1, lt_trans j.2 i.2⟩).val : ℝ) + 4 * (n : ℝ))) <
      6 * (n : ℝ) ^ 2 + (n : ℝ) + 1 := by
    have hle : (∑ j : Fin i, (((A i ⟨j.1, lt_trans j.2 i.2⟩).val : ℝ) +
        2 * (n : ℝ) * ((B i ⟨j.1, lt_trans j.2 i.2⟩).val : ℝ) + 4 * (n : ℝ))) ≤
        ∑ _j : Fin i, (6 * (n : ℝ) + 1) := by
      refine Finset.sum_le_sum fun j _ => ?_
      have h1 := hval (A i ⟨j.1, lt_trans j.2 i.2⟩)
      have h2 := hval (B i ⟨j.1, lt_trans j.2 i.2⟩)
      have h3 : 2 * (n : ℝ) * ((B i ⟨j.1, lt_trans j.2 i.2⟩).val : ℝ) ≤ 2 * (n : ℝ) * 1 :=
        mul_le_mul_of_nonneg_left h2 (by positivity)
      linarith
    have hsum : (∑ _j : Fin i, (6 * (n : ℝ) + 1)) = (6 * (n : ℝ) + 1) * (i.val : ℝ) := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      ring
    have hi : (i.val : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr i.isLt.le
    have hmul : (6 * (n : ℝ) + 1) * (i.val : ℝ) ≤ (6 * (n : ℝ) + 1) * (n : ℝ) :=
      mul_le_mul_of_nonneg_left hi (by positivity)
    nlinarith
  have hZne : (6 * (n : ℝ) ^ 2 + (n : ℝ) + 1) ≠ 0 := by positivity
  unfold stabilizerHead
  rw [shiftedDataHead_eval _ i hpos hZ v, mul_div_cancel₀ _ hZne]
  push_cast
  simp_rw [Finset.mul_sum]
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- A causal `𝔽₂` functional of a prefix of length `i < n` is smaller than `n`. -/
private lemma causal_sum_lt {n : ℕ} (A : Fin n → Fin n → ZMod 2) (i : Fin n)
    (pref : Fin i → Fin 2) :
    (∑ j : Fin i, (A i ⟨j.1, lt_trans j.2 i.2⟩).val * (pref j : ℕ)) < n := by
  have hle : (∑ j : Fin i, (A i ⟨j.1, lt_trans j.2 i.2⟩).val * (pref j : ℕ)) ≤
      ∑ _j : Fin i, 1 := by
    refine Finset.sum_le_sum fun j _ => ?_
    exact le_trans (Nat.mul_le_mul (Nat.lt_succ_iff.mp (ZMod.val_lt _))
      (Nat.lt_succ_iff.mp (pref j).isLt)) (by norm_num)
  have hcard : (∑ _j : Fin i, 1) = i.val := by simp
  have := i.isLt
  omega

/-- **Digit decoding.** The parity-and-phase readout cannot distinguish the context
`(h, h / (2 n))` with `h = a + 2 n · b + 4 n · w` and `a < n` from the context `(a, b)`. -/
lemma parityPhaseReadout_digits {n : ℕ} (isPivot : Fin n → Bool)
    (pivotConst : Fin n → ZMod 2) (lin : Fin n → ZMod 4) (phase₀ : ℂ) (i : Fin n) (s : Fin 2)
    {a b w : ℕ} (ha : a < n) {y : Fin 2 → ℝ}
    (hy0 : y 0 = (a : ℝ) + 2 * (n : ℝ) * (b : ℝ) + 4 * (n : ℝ) * (w : ℝ))
    (hy1 : y 1 =
      ((a : ℝ) + 2 * (n : ℝ) * (b : ℝ) + 4 * (n : ℝ) * (w : ℝ)) / (2 * (n : ℝ))) :
    parityPhaseReadout isPivot pivotConst lin phase₀ i y s =
      parityPhaseReadout isPivot pivotConst lin phase₀ i ![(a : ℝ), (b : ℝ)] s := by
  have hnpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast i.pos
  have hn0 : (n : ℝ) ≠ 0 := hnpos.ne'
  apply parityPhaseReadout_congr
  · refine ⟨n * b + 2 * n * w, ?_⟩
    rw [hy0]
    change _ = (a : ℝ) + _
    push_cast
    ring
  · refine ⟨(w : ℤ), ?_⟩
    rw [hy1]
    change Int.floor (_ + 1 / 2) = Int.floor ((b : ℝ) + 1 / 2) + 2 * (w : ℤ)
    rw [floor_natCast_add_half, Int.floor_eq_iff]
    have hX : ((a : ℝ) + 2 * (n : ℝ) * (b : ℝ) + 4 * (n : ℝ) * (w : ℝ)) / (2 * (n : ℝ)) =
        (a : ℝ) / (2 * (n : ℝ)) + (b : ℝ) + 2 * (w : ℝ) := by
      field_simp
      ring
    have h0 : 0 ≤ (a : ℝ) / (2 * (n : ℝ)) := by positivity
    have h1 : (a : ℝ) / (2 * (n : ℝ)) < 1 / 2 := by
      rw [div_lt_iff₀ (by linarith)]
      have : (a : ℝ) < (n : ℝ) := by exact_mod_cast ha
      linarith
    rw [hX]
    constructor <;> push_cast <;> linarith

/-- **One head with the parity-and-phase readout for every stabilizer state.** Every
`n`-qubit Pauli stabilizer state is realized identically by a 1-layer, **1-head**
standard-softmax Causal Transformer whose readout is the `O(n)`-parameter
`parityPhaseReadout`: a uniform magnitude or a deterministic parity bit, times a phase
`exp(i π s y₀)`. The single head carries both causal `𝔽₂` functionals of the stabilizer
normal form in different digits of its output; the two context coordinates are that output
at two different scales. This removes two of the three heads of
`stabilizer_exact_threeHead_transformer` without changing the readout. -/
theorem stabilizer_exact_oneHead_parityPhase_transformer {n : ℕ} (C : CliffordCircuit n) :
    ∃ (isPivot : Fin n → Bool) (pivotConst : Fin n → ZMod 2) (lin : Fin n → ZMod 4)
      (phase₀ : ℂ) (tr : CausalTransformerQS n 1 (n + 1) 2),
      tr.readout = parityPhaseReadout isPivot pivotConst lin phase₀ ∧
      ∀ v : Fin n → Fin 2, tr.eval v = C.eval v := by
  classical
  cases n with
  | zero =>
    let tr0 : CausalTransformerQS 0 1 1 2 :=
      { heads := fun _ => stabilizerHead (fun _ _ => 0) (fun _ _ => 0)
        outWeight := 0
        readout := parityPhaseReadout (fun _ => false) (fun _ => 0) (fun _ => 0) 1
        readout_norm_sq := parityPhaseReadout_norm_sq _ _ _ norm_one }
    refine ⟨fun _ => false, fun _ => 0, fun _ => 0, 1, tr0, rfl, fun v => ?_⟩
    cases C with
    | nil =>
      simp [CausalTransformerQS.eval, CliffordCircuit.eval, plusState]
    | cons g _ =>
      cases g with
      | H q => exact Fin.elim0 q
      | S q => exact Fin.elim0 q
      | CZ q _ _ => exact Fin.elim0 q
  | succ m =>
    obtain ⟨A, B, isPivot, pivotConst, lin, phase₀, hph, hprod⟩ :=
      stabilizer_parity_phase_readout C
    let n : ℕ := m + 1
    let Z : ℝ := 6 * (n : ℝ) ^ 2 + (n : ℝ) + 1
    let tr : CausalTransformerQS n 1 (n + 1) 2 :=
      { heads := fun _ => stabilizerHead A B
        outWeight := ![fun _ => Z, fun _ => Z / (2 * (n : ℝ))]
        readout := parityPhaseReadout isPivot pivotConst lin phase₀
        readout_norm_sq := parityPhaseReadout_norm_sq _ _ _ hph }
    refine ⟨isPivot, pivotConst, lin, phase₀, tr, rfl, fun v => ?_⟩
    rw [← hprod v]
    unfold CausalTransformerQS.eval
    refine Finset.prod_congr rfl fun i _ => ?_
    change parityPhaseReadout isPivot pivotConst lin phase₀ i
      (tr.context v i) (v i) = _
    have hev := stabilizerHead_eval A B i v
    generalize ha : (∑ j : Fin i, (A i ⟨j.1, lt_trans j.2 i.2⟩).val *
      (v ⟨j.1, lt_trans j.2 i.2⟩ : ℕ) : ℕ) = a at hev ⊢
    generalize (∑ j : Fin i, (B i ⟨j.1, lt_trans j.2 i.2⟩).val *
      (v ⟨j.1, lt_trans j.2 i.2⟩ : ℕ) : ℕ) = b at hev ⊢
    generalize (∑ j : Fin i, (v ⟨j.1, lt_trans j.2 i.2⟩ : ℕ) : ℕ) = w at hev
    have ha_lt : a < n := by
      rw [← ha]
      exact causal_sum_lt A i (fun j => v ⟨j.1, lt_trans j.2 i.2⟩)
    have hctx0 : tr.context v i 0 =
        (a : ℝ) + 2 * (n : ℝ) * (b : ℝ) + 4 * (n : ℝ) * (w : ℝ) := by
      rw [CausalTransformerQS.context_apply]
      dsimp only [tr]
      simp only [Finset.univ_unique, Finset.sum_singleton, Matrix.cons_val_zero]
      exact hev
    have hctx1 : tr.context v i 1 =
        ((a : ℝ) + 2 * (n : ℝ) * (b : ℝ) + 4 * (n : ℝ) * (w : ℝ)) / (2 * (n : ℝ)) := by
      rw [CausalTransformerQS.context_apply]
      dsimp only [tr]
      simp only [Finset.univ_unique, Finset.sum_singleton]
      change Z / (2 * (n : ℝ)) *
        (stabilizerHead A B).attend (causalMask (n + 1)) (embedSeq v) i.castSucc 0 = _
      rw [div_mul_eq_mul_div]
      exact congrArg (· / (2 * (n : ℝ))) hev
    exact parityPhaseReadout_digits _ _ _ _ i (v i) ha_lt hctx0 hctx1

/-- The single linear-attention head used for stabilizer states: its query at site `i` is
`A i · + 2 n · B i ·` against one-hot positional keys. -/
noncomputable def stabilizerLinearHead {n : ℕ} (A B : Fin n → Fin n → ZMod 2) :
    AttentionHead (1 + (n + n)) n 1 :=
  tableHead (fun i d => ((A i d).val : ℝ) + 2 * (n : ℝ) * ((B i d).val : ℝ)) 0
    (fun j _ d => if d = j then 1 else 0) 0 (fun _ b => (b.val : ℝ))

/-- Closed form of the linear stabilizer head: `a + 2 n · b`. -/
lemma stabilizerLinearHead_eval {n : ℕ} (A B : Fin n → Fin n → ZMod 2) (i : Fin n)
    (v : Fin n → Fin 2) :
    (stabilizerLinearHead A B).attendLinear (causalMask (n + 1)) (embedSeq v) i.castSucc 0 =
      ((∑ j : Fin i, (A i ⟨j.1, lt_trans j.2 i.2⟩).val *
          (v ⟨j.1, lt_trans j.2 i.2⟩ : ℕ) : ℕ) : ℝ) +
        2 * (n : ℝ) *
          ((∑ j : Fin i, (B i ⟨j.1, lt_trans j.2 i.2⟩).val *
            (v ⟨j.1, lt_trans j.2 i.2⟩ : ℕ) : ℕ) : ℝ) := by
  refine (tableHead_attendLinear _ _ _ v i).trans ?_
  simp only [mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  push_cast
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- **One linear-attention head for every stabilizer state.** Every `n`-qubit Pauli
stabilizer state is realized identically by a 1-layer, **1-head** causal linear-attention
Transformer with key dimension `n`, feature dimension `2` and the `parityPhaseReadout`. -/
theorem stabilizer_exact_oneHead_linear_transformer {n : ℕ} (C : CliffordCircuit n) :
    ∃ (isPivot : Fin n → Bool) (pivotConst : Fin n → ZMod 2) (lin : Fin n → ZMod 4)
      (phase₀ : ℂ) (tr : CausalLinearTransformerQS n 1 n 2),
      tr.readout = parityPhaseReadout isPivot pivotConst lin phase₀ ∧
      ∀ v : Fin n → Fin 2, tr.eval v = C.eval v := by
  classical
  cases n with
  | zero =>
    let tr0 : CausalLinearTransformerQS 0 1 0 2 :=
      { heads := fun _ => stabilizerLinearHead (fun _ _ => 0) (fun _ _ => 0)
        outWeight := 0
        readout := parityPhaseReadout (fun _ => false) (fun _ => 0) (fun _ => 0) 1
        readout_norm_sq := parityPhaseReadout_norm_sq _ _ _ norm_one }
    refine ⟨fun _ => false, fun _ => 0, fun _ => 0, 1, tr0, rfl, fun v => ?_⟩
    cases C with
    | nil =>
      simp [CausalLinearTransformerQS.eval, CliffordCircuit.eval, plusState]
    | cons g _ =>
      cases g with
      | H q => exact Fin.elim0 q
      | S q => exact Fin.elim0 q
      | CZ q _ _ => exact Fin.elim0 q
  | succ m =>
    obtain ⟨A, B, isPivot, pivotConst, lin, phase₀, hph, hprod⟩ :=
      stabilizer_parity_phase_readout C
    let n : ℕ := m + 1
    let tr : CausalLinearTransformerQS n 1 n 2 :=
      { heads := fun _ => stabilizerLinearHead A B
        outWeight := ![fun _ => 1, fun _ => 1 / (2 * (n : ℝ))]
        readout := parityPhaseReadout isPivot pivotConst lin phase₀
        readout_norm_sq := parityPhaseReadout_norm_sq _ _ _ hph }
    refine ⟨isPivot, pivotConst, lin, phase₀, tr, rfl, fun v => ?_⟩
    rw [← hprod v]
    unfold CausalLinearTransformerQS.eval
    refine Finset.prod_congr rfl fun i _ => ?_
    change parityPhaseReadout isPivot pivotConst lin phase₀ i
      (tr.context v i) (v i) = _
    have hev := stabilizerLinearHead_eval A B i v
    generalize ha : (∑ j : Fin i, (A i ⟨j.1, lt_trans j.2 i.2⟩).val *
      (v ⟨j.1, lt_trans j.2 i.2⟩ : ℕ) : ℕ) = a at hev ⊢
    generalize (∑ j : Fin i, (B i ⟨j.1, lt_trans j.2 i.2⟩).val *
      (v ⟨j.1, lt_trans j.2 i.2⟩ : ℕ) : ℕ) = b at hev ⊢
    have hev' : (stabilizerLinearHead A B).attendLinear (causalMask (n + 1)) (embedSeq v)
        i.castSucc 0 = (a : ℝ) + 2 * (n : ℝ) * (b : ℝ) := hev
    have ha_lt : a < n := by
      rw [← ha]
      exact causal_sum_lt A i (fun j => v ⟨j.1, lt_trans j.2 i.2⟩)
    have hctx0 : tr.context v i 0 =
        (a : ℝ) + 2 * (n : ℝ) * (b : ℝ) + 4 * (n : ℝ) * ((0 : ℕ) : ℝ) := by
      rw [CausalLinearTransformerQS.context_apply]
      dsimp only [tr]
      simp only [Finset.univ_unique, Finset.sum_singleton]
      change 1 * (stabilizerLinearHead A B).attendLinear (causalMask (n + 1)) (embedSeq v)
        i.castSucc 0 = _
      rw [one_mul, hev', Nat.cast_zero, mul_zero, add_zero]
    have hctx1 : tr.context v i 1 =
        ((a : ℝ) + 2 * (n : ℝ) * (b : ℝ) + 4 * (n : ℝ) * ((0 : ℕ) : ℝ)) /
          (2 * (n : ℝ)) := by
      rw [CausalLinearTransformerQS.context_apply]
      dsimp only [tr]
      simp only [Finset.univ_unique, Finset.sum_singleton]
      change 1 / (2 * (n : ℝ)) * (stabilizerLinearHead A B).attendLinear (causalMask (n + 1))
        (embedSeq v) i.castSucc 0 = _
      rw [hev', Nat.cast_zero, mul_zero, add_zero, one_div_mul_eq_div]
    exact parityPhaseReadout_digits _ _ _ _ i (v i) ha_lt hctx0 hctx1

/-- **One head for every stabilizer state (decoding readout).** With an unrestricted
readout, key dimension `0` and a one-dimensional context already suffice; this follows from
one-head universality, so the readout decodes the prefix from the context. -/
theorem stabilizer_exact_oneHead_transformer {n : ℕ} (C : CliffordCircuit n) :
    ∃ tr : CausalTransformerQS n 1 0 1, ∀ v : Fin n → Fin 2, tr.eval v = C.eval v := by
  obtain ⟨tr₃, h₃⟩ := stabilizer_exact_threeHead_transformer C
  obtain ⟨tr, htr⟩ := arState_exact_oneHead_transformer tr₃.toARState
  exact ⟨tr, fun v => by rw [htr v, CausalTransformerQS.toARState_eval, h₃ v]⟩

end Autoregressive
end RigorousNN
