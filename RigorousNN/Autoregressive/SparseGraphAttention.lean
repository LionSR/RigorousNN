/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.SparseAddressHead

/-!
# Sparse graph phases with width-two ordinary attention heads

One head reads each earlier neighbor's bit, with the zero-valued BOS token used
for unused slots. Queries carry the prescribed neighbor addresses. The output
projection is the identity. The same scalar two-ReLU clip is applied to each
head, and one position-independent normalized phase readout uses their sum.
-/

namespace RigorousNN.Autoregressive

/-- The earlier sites joined to the current site in the quadratic phase. -/
def earlierNeighbors {n : ℕ} (Q : Fin n → Fin n → ZMod 2) (i : Fin n) : Finset (Fin n) :=
  Finset.univ.filter fun j => j < i ∧ (Q j i).val = 1

private noncomputable def neighborSlot {n H : ℕ} (Q : Fin n → Fin n → ZMod 2) (i : Fin n)
    (bound : (earlierNeighbors Q i).card ≤ H) : earlierNeighbors Q i ↪ Fin H :=
  ((earlierNeighbors Q i).orderIsoOfFin rfl).symm.toEquiv.toEmbedding.trans (Fin.castLEEmb bound)

private def neighborAddress {n : ℕ} {Q : Fin n → Fin n → ZMod 2} {i : Fin n}
    (j : earlierNeighbors Q i) : Fin (i.val + 1) :=
  (⟨j.val.val, (Finset.mem_filter.mp j.property).2.1⟩ : Fin i).succ

/-- Each head addresses one distinct earlier neighbor at this query site.
Unused slots address the zero-valued sentinel at the beginning of the prefix. -/
noncomputable def graphAddress {n H : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (hdeg : ∀ i, (earlierNeighbors Q i).card ≤ H) (h : Fin H) (i : Fin n) : Fin (i.val + 1) :=
  Function.extend (neighborSlot Q i (hdeg i)) neighborAddress (fun _ => 0) h

private theorem sum_addresses {n H : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (hdeg : ∀ i, (earlierNeighbors Q i).card ≤ H) (v : Fin n → Fin 2) (i : Fin n) :
    (∑ h, ((addressedBit (fun j : Fin i => v ⟨j.val, j.isLt.trans i.isLt⟩)
      (graphAddress Q hdeg h i)).val : ℕ)) =
      ∑ j ∈ earlierNeighbors Q i, (v j).val := by
  classical
  let S := earlierNeighbors Q i
  let emb : S ↪ Fin H := neighborSlot Q i (hdeg i)
  let bit (h : Fin H) := (addressedBit (fun j : Fin i => v ⟨j.val, j.isLt.trans i.isLt⟩)
    (graphAddress Q hdeg h i)).val
  have hhit (j : S) : bit (emb j) = (v j.val).val := by
    change (addressedBit _ (Function.extend emb neighborAddress (fun _ => 0) (emb j))).val = _
    rw [emb.injective.extend_apply]
    exact congrArg Fin.val (addressedBit_succ _ _)
  have hmiss (h : Fin H) (hh : h ∉ Finset.univ.map emb) : bit h = 0 := by
    have hn : ¬ ∃ j : S, emb j = h := by simpa using hh
    change (addressedBit _ (Function.extend emb neighborAddress (fun _ => 0) h)).val = _
    rw [Function.extend_apply' _ _ _ hn]
    rfl
  change ∑ h, bit h = _
  calc
    _ = ∑ h ∈ Finset.univ.map emb, bit h := (Finset.sum_subset (Finset.subset_univ _)
      (fun h _ hh => hmiss h hh)).symm
    _ = ∑ j : S, (v j.val).val := by rw [Finset.sum_map]; simp_rw [hhit]
    _ = _ := Finset.sum_coe_sort S (fun j => (v j).val)

/-- The two-ReLU clip is constant below one third and above two thirds. -/
noncomputable def sparseGraphClip (x : ℝ) : ℝ := bitRamp (3 * x / 2 - 1 / 4)

private theorem sparseGraphClip_exact (x : ℝ) (b : Fin 2)
    (hx : |x - (b.val : ℝ)| ≤ 1 / 3) : sparseGraphClip x = b.val := by
  have h0 : b.val = 0 ∨ b.val = 1 := by have := b.isLt; omega
  rcases h0 with hb | hb
  · rw [hb, Nat.cast_zero] at hx ⊢
    apply bitRamp_of_le_quarter
    linarith [(abs_le.mp hx).2]
  · rw [hb, Nat.cast_one] at hx ⊢
    apply bitRamp_of_three_quarters_le
    linarith [(abs_le.mp hx).1]

/-- Shared normalized complex readout for every sparse graph. Its only real
nonlinearity on the head outputs is the coordinatewise two-ReLU bit ramp. -/
noncomputable def sparsePhaseReadout {H : ℕ} (y : Fin H → ℝ) (s : Fin 2) : ℂ :=
  Complex.invSqrtTwo * Complex.exp
    (((((s.val : ℝ) * ∑ h, sparseGraphClip (y h) : ℝ) : ℂ)) * (Real.pi * Complex.I))

private theorem sparsePhaseReadout_norm {H : ℕ} (y : Fin H → ℝ) :
    ∑ s, ‖sparsePhaseReadout y s‖ ^ 2 = 1 := by
  have hθ (θ : ℝ) : ‖Complex.exp ((θ : ℂ) * (Real.pi * Complex.I))‖ = 1 := by
    simp [Complex.norm_exp, Complex.mul_re]
  have hr : ‖Complex.invSqrtTwo‖ ^ 2 = 1 / 2 := by
    simpa [Complex.invSqrtTwo] using Complex.norm_invSqrt_sq (by norm_num : (0 : ℝ) ≤ 2)
  rw [Fin.sum_univ_two]
  simp only [sparsePhaseReadout, norm_mul, hθ, mul_one, hr]
  norm_num


/-- Concrete sparse-graph model. Its shared phase readout and identity projection
are independent of adjacency; the graph determines only the addresses in the queries. -/
noncomputable def sparseGraphAttention {n H : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (hdeg : ∀ i, (earlierNeighbors Q i).card ≤ H) : CausalTransformerQS n H 2 H where
  heads h := (sparseAddressHead (graphAddress Q hdeg h)).toHead
  outWeight r h := if r = h then 1 else 0
  readout _ := sparsePhaseReadout
  readout_norm_sq _ := sparsePhaseReadout_norm

theorem sparseGraphAttention_readout {n H : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (hdeg : ∀ i, (earlierNeighbors Q i).card ≤ H) (i : Fin n) :
    (sparseGraphAttention Q hdeg).readout i = sparsePhaseReadout := rfl

private theorem sparse_context {n H : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (hdeg : ∀ i, (earlierNeighbors Q i).card ≤ H) (i : Fin n) (p : Fin i → Fin 2) (h : Fin H) :
    (sparseGraphAttention Q hdeg).prefixContext i p h =
      (sparseAddressHead (graphAddress Q hdeg h)).eval i p := by
  simp [CausalTransformerQS.prefixContext, CausalTransformerQS.context_apply, sparseGraphAttention,
    SoftmaxHeadTable.toHead_attend, prefixOf_padPrefix, ite_mul]

/-- Perturbing the raw scalar average at any address by up to 1/12 leaves
its decoded bit exact, independently of prefix length. -/
theorem sparseGraphClip_robust {n : ℕ} (addr : (i : Fin n) → Fin (i.val + 1))
    (i : Fin n) (p : Fin i → Fin 2) (x : ℝ)
    (herr : |x - (sparseAddressHead addr).eval i p| ≤ 1 / 12) :
    sparseGraphClip x = (addressedBit p (addr i)).val := by
  apply sparseGraphClip_exact
  have ht := abs_sub_le x ((sparseAddressHead addr).eval i p) ((addressedBit p (addr i)).val : ℝ)
  linarith only [ht, herr, sparseAddressHead_eval_abs_le addr i p]

/-- Each factor contributes the phase of precisely the earlier incident edges. -/
theorem sparseGraphAttention_conditional {n H : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (hdeg : ∀ i, (earlierNeighbors Q i).card ≤ H) (v : Fin n → Fin 2) (i : Fin n) :
    (sparseGraphAttention Q hdeg).condAmp i (fun j => v ⟨j.val, j.isLt.trans i.isLt⟩) (v i) =
      Complex.invSqrtTwo * ∏ j ∈ earlierNeighbors Q i, (-1 : ℂ) ^ ((v j).val * (v i).val) := by
  let p (j : Fin i) := v ⟨j.val, j.isLt.trans i.isLt⟩
  let S := earlierNeighbors Q i
  have hsum : (∑ h, sparseGraphClip ((sparseGraphAttention Q hdeg).prefixContext i p h)) =
      ((∑ j ∈ S, (v j).val : ℕ) : ℝ) := by
    have hclip (h : Fin H) :=
      sparseGraphClip_robust (graphAddress Q hdeg h) i p _ (by simp :
        |(sparseAddressHead (graphAddress Q hdeg h)).eval i p -
          (sparseAddressHead (graphAddress Q hdeg h)).eval i p| ≤ 1 / 12)
    simp only [sparse_context, hclip]
    exact_mod_cast sum_addresses Q hdeg v i
  change sparsePhaseReadout ((sparseGraphAttention Q hdeg).prefixContext i p) (v i) = _
  unfold sparsePhaseReadout
  rw [hsum, ← Nat.cast_mul, Complex.ofReal_natCast, Stabilizer.exp_nat_mul_pi_I]
  congr 1
  rw [Finset.mul_sum, ← Finset.prod_pow_eq_pow_sum]
  exact Finset.prod_congr rfl fun j _ => by rw [Nat.mul_comm]

/-- Evaluation in the graph-phase convention of the repository. Exactly H
ordinary width-two softmax heads reproduce the standard normalized graph state. -/
theorem sparseGraphAttention_eval {n H : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (hdeg : ∀ i, (earlierNeighbors Q i).card ≤ H) (v : Fin n → Fin 2) :
    (sparseGraphAttention Q hdeg).eval v = (quadraticPhaseTransformer Q).eval v := by
  rw [quadraticPhaseTransformer_eval]
  rw [CausalTransformerQS.eval_eq_prod_condAmp]
  simp_rw [sparseGraphAttention_conditional, Finset.prod_mul_distrib]
  simp only [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  congr 1
  simp only [earlierNeighbors, Finset.prod_filter]
  rw [Finset.prod_comm]
  refine Finset.prod_congr rfl fun j _ => Finset.prod_congr rfl fun i _ => ?_
  by_cases hji : j < i
  · by_cases he : (Q j i).val = 1
    · simp [hji, he]
    · have hz : (Q j i).val = 0 := by have := ZMod.val_lt (Q j i); omega
      simp [hji, hz]
  · simp [hji]

/-- Every quadratic phase with at most H earlier neighbors at each site admits
a normalized causal transformer with H heads of key/query dimension two. -/
theorem sparse_graph_attention_exact {n H : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (hdeg : ∀ i : Fin n, (Finset.univ.filter fun j : Fin n => j < i ∧ (Q j i).val = 1).card ≤ H) :
    ∃ tr : CausalTransformerQS n H 2 H, ∀ v : Fin n → Fin 2,
      tr.eval v = (quadraticPhaseTransformer Q).eval v :=
  ⟨sparseGraphAttention Q hdeg, sparseGraphAttention_eval Q hdeg⟩


/-- With computed head coordinates supplied at each causal prefix, apply the
same normalized conditional phase readout to obtain the global amplitude. -/
noncomputable def computedSparseState {n H : ℕ}
    (y : (i : Fin n) → (Fin i → Fin 2) → Fin H → ℝ) (v : Fin n → Fin 2) : ℂ :=
  ∏ i, sparsePhaseReadout (y i (fun j => v ⟨j.val, j.isLt.trans i.isLt⟩)) (v i)

/-- Simultaneous independent 1/12 perturbations to all head averages at all
prefixes preserve every amplitude exactly. This includes the empty-prefix and
zero-head cases. -/
theorem sparseGraphAttention_robust {n H : ℕ} (Q : Fin n → Fin n → ZMod 2)
    (hdeg : ∀ i, (earlierNeighbors Q i).card ≤ H)
    (y : (i : Fin n) → (Fin i → Fin 2) → Fin H → ℝ)
    (herr : ∀ i p h, |y i p h - (sparseGraphAttention Q hdeg).prefixContext i p h| ≤ 1 / 12)
    (v : Fin n → Fin 2) : computedSparseState y v = (quadraticPhaseTransformer Q).eval v := by
  rw [← sparseGraphAttention_eval Q hdeg]
  rw [CausalTransformerQS.eval_eq_prod_condAmp]
  unfold computedSparseState
  simp only [CausalTransformerQS.condAmp]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [sparseGraphAttention_readout]
  unfold sparsePhaseReadout
  congr 5
  apply Finset.sum_congr rfl
  intro h _
  let p (j : Fin i) := v ⟨j.val, j.isLt.trans i.isLt⟩
  have he := herr i p h
  rw [sparse_context] at he
  have h₁ := sparseGraphClip_robust (graphAddress Q hdeg h) i p _ he
  have h₂ := sparseGraphClip_robust (graphAddress Q hdeg h) i p
    ((sparseAddressHead (graphAddress Q hdeg h)).eval i p) (by simp)
  change sparseGraphClip (y i p h) =
    sparseGraphClip ((sparseGraphAttention Q hdeg).prefixContext i p h)
  rw [sparse_context]
  exact h₁.trans h₂.symm

end RigorousNN.Autoregressive
