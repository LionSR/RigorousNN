/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Stabilizer.Clifford
import RigorousNN.Stabilizer.Hypergraph

/-!
# Regular XS-Stabilizer Cubic Normal Form and Pauli-Stabilizer Bridge

Following Lu, Gao & Duan (PRB 2019, `arXiv:1810.02352`, Theorem 2) and
Ni, Buerschaper & Van den Nest (2015), this file formalizes:

1. `quadPhaseGadgetRBM` & `csGadgetRBM` — a single-hidden-unit binary RBM
   realizing an arbitrary complex quadratic phase `exp(J v_a v_b)` (and in
   particular the controlled-`S` phase `i^{v_a v_b}`).
2. `XSNormalForm` & `XSNormalForm.exists_efficient_rbm` — the regular
   XS-stabilizer cubic normal form with `ZMod 8` linear phases, `ZMod 4`
   quadratic phases, `ZMod 2` cubic phases, and `R` affine parity constraints,
   realized identically by a binary RBM with at most
   `2 * n.choose 3 + n.choose 2 + n` hidden units.
3. `PauliString`, `CliffordCircuit.stabilizerGenerator`, and
   `cliffordCircuit_unique_stabilizer_state` — exact Pauli conjugation under
   `H`, `S`, and `CZ`, showing that the `n` commuting involutive stabilizer
   generators uniquely determine the Clifford circuit state up to a global scalar.
-/

open scoped BigOperators

namespace RigorousNN
namespace Stabilizer

open RigorousNN.RBM

/-! ### Arbitrary complex quadratic phase 1-hidden-unit gadget -/

/-- A single-hidden-unit binary RBM realizing the arbitrary complex quadratic
phase `exp(J * v_a * v_b)` for any `a b : Fin n` and `J : ℂ` (works uniformly
even when `a = b`). -/
noncomputable def quadPhaseGadgetRBM {n : ℕ} (a b : Fin n) (J : ℂ) : BinaryRBM n 1 :=
  let w : ℂ := (exists_add_inv_eq (2 * Complex.exp (J / 2))).choose
  let u : ℂ := Complex.log w
  let d : ℂ := J / 2 - u
  { scale := -J / 2 - Complex.log 2 + u
    visBias := fun i => (if i = a then d else 0) + (if i = b then d else 0)
    hidBias := fun _ => -2 * u
    weights := fun _ i => (if i = a then 2 * u else 0) + (if i = b then 2 * u else 0) }

/-- Exact evaluation of `quadPhaseGadgetRBM`: `exp(J * v_a * v_b)` with `1`
hidden unit. -/
theorem quadPhaseGadgetRBM_eval {n : ℕ} (a b : Fin n) (J : ℂ) (v : Fin n → Fin 2) :
    (quadPhaseGadgetRBM a b J).eval v =
      Complex.exp (J * bitVal (v a) * bitVal (v b)) := by
  let w : ℂ := (exists_add_inv_eq (2 * Complex.exp (J / 2))).choose
  have hw_spec := (exists_add_inv_eq (2 * Complex.exp (J / 2))).choose_spec
  have hw_ne : w ≠ 0 := hw_spec.1
  have hw_sum : w + w⁻¹ = 2 * Complex.exp (J / 2) := hw_spec.2
  let u : ℂ := Complex.log w
  let d : ℂ := J / 2 - u
  have hexp_u : Complex.exp u = w := Complex.exp_log hw_ne
  have hexp_neg_u : Complex.exp (-u) = w⁻¹ := by rw [Complex.exp_neg, hexp_u]
  have hexp_2u : Complex.exp (2 * u) = w * w := by
    rw [show 2 * u = u + u by ring, Complex.exp_add, hexp_u]
  have hexp_neg_2u : Complex.exp (-2 * u) = w⁻¹ * w⁻¹ := by
    rw [show -2 * u = -u + -u by ring, Complex.exp_add, hexp_neg_u]
  have hexp_log2 : Complex.exp (-Complex.log 2) = (2 : ℂ)⁻¹ := by
    rw [Complex.exp_neg, Complex.exp_log (by norm_num : (2 : ℂ) ≠ 0)]
  rw [BinaryRBM.eval_eq_prod, Fin.prod_univ_one]
  have hvis : ∑ i : Fin n, (quadPhaseGadgetRBM a b J).visBias i * bitVal (v i) =
      d * (bitVal (v a) + bitVal (v b)) := by
    simp only [quadPhaseGadgetRBM, d, u, w, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    ring
  have htheta : (quadPhaseGadgetRBM a b J).theta v 0 =
      -2 * u + 2 * u * (bitVal (v a) + bitVal (v b)) := by
    simp only [BinaryRBM.theta, quadPhaseGadgetRBM, u, w, add_mul, Finset.sum_add_distrib,
      ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    ring
  rw [hvis, htheta]
  change Complex.exp ((-J / 2 - Complex.log 2 + u) + d * (bitVal (v a) + bitVal (v b))) *
      (1 + Complex.exp (-2 * u + 2 * u * (bitVal (v a) + bitVal (v b)))) =
    Complex.exp (J * bitVal (v a) * bitVal (v b))
  rcases fin2_cases (v a) with ha | ha <;> rcases fin2_cases (v b) with hb | hb <;>
    rw [ha, hb]
  · -- (0, 0)
    simp only [bitVal_zero, add_zero, mul_zero, Complex.exp_zero]
    rw [show -J / 2 - Complex.log 2 + u = -(J / 2) + -Complex.log 2 + u by ring,
      Complex.exp_add, Complex.exp_add, Complex.exp_neg, hexp_log2, hexp_u, hexp_neg_2u]
    have hmul : w * (1 + w⁻¹ * w⁻¹) = w + w⁻¹ := by
      field_simp [hw_ne]
    calc
      (Complex.exp (J / 2))⁻¹ * (2 : ℂ)⁻¹ * w * (1 + w⁻¹ * w⁻¹)
          = (Complex.exp (J / 2))⁻¹ * (2 : ℂ)⁻¹ * (w * (1 + w⁻¹ * w⁻¹)) := by ring
      _ = (Complex.exp (J / 2))⁻¹ * (2 : ℂ)⁻¹ * (w + w⁻¹) := by rw [hmul]
      _ = (Complex.exp (J / 2))⁻¹ * (2 : ℂ)⁻¹ * (2 * Complex.exp (J / 2)) := by rw [hw_sum]
      _ = 1 := by
        have he := Complex.exp_ne_zero (J / 2)
        field_simp [he]
  · -- (0, 1)
    simp only [bitVal_zero, bitVal_one, zero_add, mul_one, mul_zero, Complex.exp_zero]
    have h1 : -J / 2 - Complex.log 2 + u + d = -Complex.log 2 := by dsimp [d]; ring
    have h2 : -2 * u + 2 * u = 0 := by ring
    rw [h1, h2, hexp_log2, Complex.exp_zero]
    norm_num
  · -- (1, 0)
    simp only [bitVal_zero, bitVal_one, add_zero, mul_one, mul_zero, Complex.exp_zero]
    have h1 : -J / 2 - Complex.log 2 + u + d = -Complex.log 2 := by dsimp [d]; ring
    have h2 : -2 * u + 2 * u = 0 := by ring
    rw [h1, h2, hexp_log2, Complex.exp_zero]
    norm_num
  · -- (1, 1)
    simp only [bitVal_one, mul_one]
    have h1 : -J / 2 - Complex.log 2 + u + d * (1 + 1) =
        J / 2 + -Complex.log 2 + -u := by dsimp [d]; ring
    have h2 : -2 * u + 2 * u * (1 + 1) = 2 * u := by ring
    rw [h1, h2, Complex.exp_add, Complex.exp_add, hexp_log2, hexp_neg_u, hexp_2u]
    have hmul : w⁻¹ * (1 + w * w) = w + w⁻¹ := by
      field_simp [hw_ne]
      ring
    calc
      Complex.exp (J / 2) * (2 : ℂ)⁻¹ * w⁻¹ * (1 + w * w)
          = Complex.exp (J / 2) * (2 : ℂ)⁻¹ * (w⁻¹ * (1 + w * w)) := by ring
      _ = Complex.exp (J / 2) * (2 : ℂ)⁻¹ * (w + w⁻¹) := by rw [hmul]
      _ = Complex.exp (J / 2) * (2 : ℂ)⁻¹ * (2 * Complex.exp (J / 2)) := by rw [hw_sum]
      _ = Complex.exp (J / 2) * Complex.exp (J / 2) := by ring
      _ = Complex.exp (J / 2 + J / 2) := (Complex.exp_add _ _).symm
      _ = Complex.exp J := by congr 1; ring

/-- A single-hidden-unit binary RBM realizing the controlled-`S` phase `i^(v_a * v_b)`. -/
noncomputable def csGadgetRBM {n : ℕ} (a b : Fin n) : BinaryRBM n 1 :=
  quadPhaseGadgetRBM a b (Complex.I * Real.pi / 2)

/-- Exact evaluation of `csGadgetRBM`: `i^(v_a * v_b)` with `1` hidden unit. -/
theorem csGadgetRBM_eval {n : ℕ} (a b : Fin n) (v : Fin n → Fin 2) :
    (csGadgetRBM a b).eval v = Complex.I ^ ((v a : ℕ) * (v b : ℕ)) := by
  rw [csGadgetRBM, quadPhaseGadgetRBM_eval]
  have hexpI : Complex.exp (Complex.I * Real.pi / 2) = Complex.I := by
    rw [show Complex.I * Real.pi / 2 = (Real.pi / 2 : ℂ) * Complex.I by ring,
      Complex.exp_mul_I]
    simp [Complex.cos_pi_div_two, Complex.sin_pi_div_two]
  rcases fin2_cases (v a) with ha | ha <;> rcases fin2_cases (v b) with hb | hb <;>
    rw [ha, hb] <;> simp [hexpI]

/-! ### Regular XS-Stabilizer Cubic Normal Form (Lu, Gao & Duan 2019, Theorem 2) -/

/-- Regular XS-stabilizer cubic normal form on `n` qubits with `R` affine parity
constraints (Lu, Gao & Duan 2019, Eq. (4); Ni, Buerschaper & Van den Nest 2015):
`Ψ(v) = scale · exp((iπ/4) ∑ l_a v_a) · exp((iπ/2) ∑_{a<b} q_{ab} v_a v_b) ·
        (-1)^{∑_{a<b<c} c_{abc} v_a v_b v_c} · ∏_r δ(L_r(v) = 0)`. -/
structure XSNormalForm (n R : ℕ) where
  scale : ℂ
  hscale : scale ≠ 0
  lin : Fin n → ZMod 8
  quad : Fin n → Fin n → ZMod 4
  cubic : Fin n → Fin n → Fin n → ZMod 2
  constraints : Fin R → ParityConstraint n

/-- Evaluate a regular XS-stabilizer normal form on a computational basis
configuration `v : Fin n → Fin 2`. -/
noncomputable def XSNormalForm.eval {n R : ℕ} (nf : XSNormalForm n R)
    (v : Fin n → Fin 2) : ℂ :=
  nf.scale *
    (∏ a : Fin n,
      Complex.exp ((Complex.I * Real.pi / 4) * ((nf.lin a).val : ℂ) * bitVal (v a))) *
    (∏ a : Fin n, ∏ b : Fin n with a < b,
      Complex.exp ((Complex.I * Real.pi / 2) * ((nf.quad a b).val : ℂ) *
        bitVal (v a) * bitVal (v b))) *
    (∏ a : Fin n, ∏ b : Fin n with a < b, ∏ c : Fin n with b < c,
      (-1 : ℂ) ^ ((nf.cubic a b c).val * (v a).val * (v b).val * (v c).val)) *
    (∏ r : Fin R, (nf.constraints r).indicator v)

/-- The number of strictly ordered triples `(a, b, c)` in `Fin n` with
`a < b ∧ b < c` equals `n.choose 3`. -/
lemma orderedTriples_card (n : ℕ) :
    ((Finset.univ ×ˢ (Finset.univ ×ˢ Finset.univ)).filter
      fun t : Fin n × Fin n × Fin n => t.1 < t.2.1 ∧ t.2.1 < t.2.2).card =
      n.choose 3 := by
  classical
  have hbij :
      ((Finset.univ ×ˢ (Finset.univ ×ˢ Finset.univ)).filter
        fun t : Fin n × Fin n × Fin n => t.1 < t.2.1 ∧ t.2.1 < t.2.2).card =
      (Finset.powersetCard 3 (Finset.univ : Finset (Fin n))).card := by
    refine Finset.card_bij (fun t _ => ({t.1, t.2.1, t.2.2} : Finset (Fin n))) ?_ ?_ ?_
    · intro t ht
      have hlt := (Finset.mem_filter.mp ht).2
      have h12 : t.1 ≠ t.2.1 := ne_of_lt hlt.1
      have h23 : t.2.1 ≠ t.2.2 := ne_of_lt hlt.2
      have h13 : t.1 ≠ t.2.2 := ne_of_lt (lt_trans hlt.1 hlt.2)
      rw [Finset.mem_powersetCard]
      refine ⟨Finset.subset_univ _, ?_⟩
      rw [Finset.card_insert_of_notMem, Finset.card_pair h23]
      simp [h12, h13]
    · intro t₁ ht₁ t₂ ht₂ heq
      have h1 := (Finset.mem_filter.mp ht₁).2
      have h2 := (Finset.mem_filter.mp ht₂).2
      have ha1 : t₁.1 ∈ ({t₂.1, t₂.2.1, t₂.2.2} : Finset (Fin n)) := by
        rw [← heq]; simp
      have hb1 : t₁.2.1 ∈ ({t₂.1, t₂.2.1, t₂.2.2} : Finset (Fin n)) := by
        rw [← heq]; simp
      have hc1 : t₁.2.2 ∈ ({t₂.1, t₂.2.1, t₂.2.2} : Finset (Fin n)) := by
        rw [← heq]; simp
      have ha2 : t₂.1 ∈ ({t₁.1, t₁.2.1, t₁.2.2} : Finset (Fin n)) := by
        rw [heq]; simp
      have hb2 : t₂.2.1 ∈ ({t₁.1, t₁.2.1, t₁.2.2} : Finset (Fin n)) := by
        rw [heq]; simp
      have hc2 : t₂.2.2 ∈ ({t₁.1, t₁.2.1, t₁.2.2} : Finset (Fin n)) := by
        rw [heq]; simp
      simp only [Finset.mem_insert, Finset.mem_singleton] at ha1 hb1 hc1 ha2 hb2 hc2
      have hv1 : t₁.1.val < t₁.2.1.val ∧ t₁.2.1.val < t₁.2.2.val := ⟨h1.1, h1.2⟩
      have hv2 : t₂.1.val < t₂.2.1.val ∧ t₂.2.1.val < t₂.2.2.val := ⟨h2.1, h2.2⟩
      have ha1' : t₁.1.val = t₂.1.val ∨ t₁.1.val = t₂.2.1.val ∨ t₁.1.val = t₂.2.2.val := by
        rcases ha1 with h | h | h <;> simp [h]
      have hb1' : t₁.2.1.val = t₂.1.val ∨ t₁.2.1.val = t₂.2.1.val ∨ t₁.2.1.val = t₂.2.2.val := by
        rcases hb1 with h | h | h <;> simp [h]
      have hc1' : t₁.2.2.val = t₂.1.val ∨ t₁.2.2.val = t₂.2.1.val ∨ t₁.2.2.val = t₂.2.2.val := by
        rcases hc1 with h | h | h <;> simp [h]
      have ha2' : t₂.1.val = t₁.1.val ∨ t₂.1.val = t₁.2.1.val ∨ t₂.1.val = t₁.2.2.val := by
        rcases ha2 with h | h | h <;> simp [h]
      have hc2' : t₂.2.2.val = t₁.1.val ∨ t₂.2.2.val = t₁.2.1.val ∨ t₂.2.2.val = t₁.2.2.val := by
        rcases hc2 with h | h | h <;> simp [h]
      have h1v : t₁.1.val = t₂.1.val := by omega
      have h3v : t₁.2.2.val = t₂.2.2.val := by omega
      have h2v : t₁.2.1.val = t₂.2.1.val := by omega
      exact Prod.ext (Fin.ext h1v) (Prod.ext (Fin.ext h2v) (Fin.ext h3v))
    · intro s hs
      rw [Finset.mem_powersetCard] at hs
      let f : Fin 3 ↪o Fin n := s.orderEmbOfFin hs.2
      refine ⟨(f 0, f 1, f 2), ?_, ?_⟩
      · refine Finset.mem_filter.mpr
          ⟨Finset.mem_product.mpr ⟨Finset.mem_univ _,
            Finset.mem_product.mpr ⟨Finset.mem_univ _, Finset.mem_univ _⟩⟩,
            f.strictMono (by decide), f.strictMono (by decide)⟩
      · ext x
        simp only [Finset.mem_insert, Finset.mem_singleton]
        constructor
        · rintro (rfl | rfl | rfl) <;> exact Finset.orderEmbOfFin_mem s hs.2 _
        · intro hx
          have hmem : x ∈ Set.range f := by
            rw [Finset.range_orderEmbOfFin s hs.2]; exact hx
          rcases hmem with ⟨k, rfl⟩
          fin_cases k <;> simp
  rw [hbij, Finset.card_powersetCard, Finset.card_univ, Fintype.card_fin]

private lemma list_quadPhase_rbm {n : ℕ} (quad : Fin n → Fin n → ZMod 4) :
    ∀ pairs : List (Fin n × Fin n),
      ∃ rbm : BinaryRBM n pairs.length,
        ∀ v : Fin n → Fin 2,
          rbm.eval v =
            (pairs.map fun p =>
              Complex.exp ((Complex.I * Real.pi / 2) * ((quad p.1 p.2).val : ℂ) *
                bitVal (v p.1) * bitVal (v p.2))).prod
  | [] => ⟨BinaryRBM.one n, fun v => by simp⟩
  | p :: rest => by
    rcases list_quadPhase_rbm quad rest with ⟨rbmRest, hRest⟩
    refine ⟨rbmRest.mul
      (quadPhaseGadgetRBM p.1 p.2 ((Complex.I * Real.pi / 2) * ((quad p.1 p.2).val : ℂ))),
      fun v => ?_⟩
    rw [BinaryRBM.eval_mul, hRest v, quadPhaseGadgetRBM_eval, List.map_cons, List.prod_cons,
      mul_comm]

/-- **XS-Stabilizer-to-RBM Theorem (Lu, Gao & Duan 2019, Theorem 2)**:
every consistent regular XS-stabilizer cubic normal form on `n` qubits is
realized identically by a binary RBM with at most
`2 * n.choose 3 + n.choose 2 + n` hidden units. -/
theorem XSNormalForm.exists_efficient_rbm {n R : ℕ} (nf : XSNormalForm n R)
    (hnonzero : ∃ v₀ : Fin n → Fin 2, nf.eval v₀ ≠ 0) :
    ∃ (m : ℕ) (rbm : BinaryRBM n m),
      m ≤ 2 * n.choose 3 + n.choose 2 + n ∧
        ∀ v : Fin n → Fin 2, rbm.eval v = nf.eval v := by
  classical
  -- 1. Linear ZMod 8 phase + global scale (`0` hidden units).
  let rbmLin : BinaryRBM n 0 :=
    { scale := Complex.log nf.scale
      visBias := fun a => (Complex.I * Real.pi / 4) * ((nf.lin a).val : ℂ)
      hidBias := Fin.elim0
      weights := Fin.elim0 }
  have hLin : ∀ v : Fin n → Fin 2,
      rbmLin.eval v = nf.scale * ∏ a : Fin n,
        Complex.exp ((Complex.I * Real.pi / 4) * ((nf.lin a).val : ℂ) * bitVal (v a)) := by
    intro v
    rw [BinaryRBM.eval_eq_prod]
    simp only [rbmLin, Finset.univ_eq_empty, Finset.prod_empty, mul_one, Complex.exp_add,
      Complex.exp_log nf.hscale, Complex.exp_sum]
  -- 2. Quadratic ZMod 4 phase (`n.choose 2` hidden units).
  let allPairs : Finset (Fin n × Fin n) :=
    (Finset.univ ×ˢ Finset.univ).filter fun p : Fin n × Fin n => p.1 < p.2
  have hPairsCard : allPairs.toList.length = n.choose 2 := by
    rw [Finset.length_toList, orderedPairs_card]
  rcases list_quadPhase_rbm nf.quad allPairs.toList with ⟨rbmQuad, hQuad⟩
  have hQuad_eval : ∀ v : Fin n → Fin 2,
      rbmQuad.eval v = ∏ a : Fin n, ∏ b : Fin n with a < b,
        Complex.exp ((Complex.I * Real.pi / 2) * ((nf.quad a b).val : ℂ) *
          bitVal (v a) * bitVal (v b)) := by
    intro v
    rw [hQuad v]
    have hlist :
        (allPairs.toList.map fun p =>
          Complex.exp ((Complex.I * Real.pi / 2) * ((nf.quad p.1 p.2).val : ℂ) *
            bitVal (v p.1) * bitVal (v p.2))).prod =
        ∏ p ∈ allPairs,
          Complex.exp ((Complex.I * Real.pi / 2) * ((nf.quad p.1 p.2).val : ℂ) *
            bitVal (v p.1) * bitVal (v p.2)) := by
      rw [Finset.prod_eq_multiset_prod, ← Finset.coe_toList allPairs, Multiset.map_coe,
        Multiset.prod_coe]
    rw [hlist]
    unfold allPairs
    rw [Finset.prod_filter, Finset.prod_product]
    refine Finset.prod_congr rfl fun a _ => ?_
    rw [Finset.prod_filter]
  -- 3. Cubic ZMod 2 phase (`≤ 2 * n.choose 3` hidden units via `hypergraph3State_rbm`).
  let allTriples : Finset (Fin n × Fin n × Fin n) :=
    (Finset.univ ×ˢ (Finset.univ ×ˢ Finset.univ)).filter
      fun t : Fin n × Fin n × Fin n => t.1 < t.2.1 ∧ t.2.1 < t.2.2
  let activeTriples : Finset (Fin n × Fin n × Fin n) :=
    allTriples.filter fun t => nf.cubic t.1 t.2.1 t.2.2 ≠ 0
  have hTriples_le : activeTriples.toList.length ≤ n.choose 3 := by
    rw [Finset.length_toList]
    calc
      activeTriples.card ≤ allTriples.card := Finset.card_le_card (Finset.filter_subset _ _)
      _ = n.choose 3 := orderedTriples_card n
  rcases hypergraph3State_rbm activeTriples.toList with ⟨rbmCub, hCub⟩
  have hCub_eval : ∀ v : Fin n → Fin 2,
      rbmCub.eval v = ∏ a : Fin n, ∏ b : Fin n with a < b, ∏ c : Fin n with b < c,
        (-1 : ℂ) ^ ((nf.cubic a b c).val * (v a).val * (v b).val * (v c).val) := by
    intro v
    rw [hCub v, hypergraph3State]
    have hlist :
        (activeTriples.toList.map fun e =>
          (-1 : ℂ) ^ ((v e.1 : ℕ) * (v e.2.1 : ℕ) * (v e.2.2 : ℕ))).prod =
        ∏ t ∈ activeTriples,
          (-1 : ℂ) ^ ((v t.1 : ℕ) * (v t.2.1 : ℕ) * (v t.2.2 : ℕ)) := by
      rw [Finset.prod_eq_multiset_prod, ← Finset.coe_toList activeTriples, Multiset.map_coe,
        Multiset.prod_coe]
    rw [hlist]
    have htriple :
        (∏ a : Fin n, ∏ b : Fin n with a < b, ∏ c : Fin n with b < c,
          (-1 : ℂ) ^ ((nf.cubic a b c).val * (v a).val * (v b).val * (v c).val)) =
        ∏ t ∈ allTriples,
          (-1 : ℂ) ^ ((nf.cubic t.1 t.2.1 t.2.2).val * (v t.1).val * (v t.2.1).val *
            (v t.2.2).val) := by
      unfold allTriples
      rw [Finset.prod_filter, Finset.prod_product]
      refine Finset.prod_congr rfl fun a _ => ?_
      rw [Finset.prod_product, Finset.prod_filter]
      refine Finset.prod_congr rfl fun b _ => ?_
      by_cases hab : a < b
      · rw [ite_eq_left hab, Finset.prod_filter]
        refine Finset.prod_congr rfl fun c _ => by simp [hab]
      · rw [ite_eq_right hab]
        symm
        exact Finset.prod_eq_one fun c _ => by simp [hab]
    rw [htriple]
    symm
    rw [← Finset.prod_subset
      (Finset.filter_subset (fun t => nf.cubic t.1 t.2.1 t.2.2 ≠ 0) allTriples)]
    · refine Finset.prod_congr rfl fun t ht => ?_
      have hne : nf.cubic t.1 t.2.1 t.2.2 ≠ 0 := (Finset.mem_filter.mp ht).2
      have h1 : nf.cubic t.1 t.2.1 t.2.2 = 1 := by
        rcases zmod2_cases (nf.cubic t.1 t.2.1 t.2.2) with h0 | h1
        · exact absurd h0 hne
        · exact h1
      have hv1 : (1 : ZMod 2).val = 1 := rfl
      rw [h1, hv1, one_mul]
    · intro t ht hnot
      have h0 : nf.cubic t.1 t.2.1 t.2.2 = 0 := by
        by_contra hne
        exact hnot (Finset.mem_filter.mpr ⟨ht, hne⟩)
      simp [h0]
  -- 4. Parity constraints compressed to `≤ n` hidden units.
  rcases hnonzero with ⟨v₀, hv₀⟩
  have hv₀_cs : ∀ pc ∈ List.ofFn nf.constraints, pc.evalMod2 v₀ = 0 := by
    intro pc hpc
    rw [List.mem_ofFn] at hpc
    rcases hpc with ⟨r, rfl⟩
    by_contra hne
    apply hv₀
    unfold XSNormalForm.eval
    have hprod0 : (∏ s : Fin R, (nf.constraints s).indicator v₀) = 0 :=
      Finset.prod_eq_zero (Finset.mem_univ r) (by simp [ParityConstraint.indicator, hne])
    rw [hprod0, mul_zero]
  rcases compressParityConstraints (List.ofFn nf.constraints) v₀ hv₀_cs with
    ⟨cs', hcs'_len, hcs'_eq⟩
  have hCs_eval : ∀ v : Fin n → Fin 2,
      (constraintsToRBM cs').eval v = ∏ r : Fin R, (nf.constraints r).indicator v := by
    intro v
    rw [constraintsToRBM_eval, hcs'_eq v, List.map_ofFn, List.prod_ofFn]
    rfl
  refine ⟨(((0 + allPairs.toList.length) + 2 * activeTriples.toList.length) + cs'.length),
    ((rbmLin.mul rbmQuad).mul rbmCub).mul (constraintsToRBM cs'), ?_, fun v => ?_⟩
  · omega
  · rw [BinaryRBM.eval_mul, BinaryRBM.eval_mul, BinaryRBM.eval_mul,
      hLin v, hQuad_eval v, hCub_eval v, hCs_eval v]
    rfl

/-! ### Pauli-Stabilizer Group and Unique-Eigenstate Bridge -/

/-- An `n`-qubit Pauli string `i^{phase} Z^{zMask} X^{xMask}` represented by
its phase in `ZMod 4` and binary `X`/`Z` bitmasks in `Fin n → ZMod 2`. -/
structure PauliString (n : ℕ) where
  phase : ZMod 4
  xMask : Fin n → ZMod 2
  zMask : Fin n → ZMod 2

/-- Action of a `PauliString` on an `n`-qubit state vector `ψ : (Fin n → Fin 2) → ℂ`:
`(i^p Z^z X^x ψ)(v) = i^p (-1)^{z · v} ψ(v ⊕ x)`. -/
def PauliString.act {n : ℕ} (P : PauliString n) (ψ : (Fin n → Fin 2) → ℂ)
    (v : Fin n → Fin 2) : ℂ :=
  powI P.phase * (-1 : ℂ) ^ (∑ i : Fin n, (P.zMask i).val * (v i).val) *
    ψ (fun i => if P.xMask i = 0 then v i else 1 - v i)

/-- Single-qubit Pauli `X` operator on qubit `k : Fin n`. -/
def PauliString.singleX {n : ℕ} (k : Fin n) : PauliString n where
  phase := 0
  xMask := fun i => if i = k then 1 else 0
  zMask := 0

/-- Exact conjugation `U P U†` of a `PauliString` by an elementary Clifford gate
(`H`, `S`, or `CZ`). -/
def CliffordGate.conjPauli {n : ℕ} (gate : CliffordGate n) (P : PauliString n) :
    PauliString n :=
  match gate with
  | .H q =>
    { phase := P.phase + twoMul (P.xMask q * P.zMask q)
      xMask := Function.update P.xMask q (P.zMask q)
      zMask := Function.update P.zMask q (P.xMask q) }
  | .S q =>
    { phase := P.phase + 3 * lift4 (P.xMask q)
      xMask := P.xMask
      zMask := fun i => P.zMask i + if i = q then P.xMask q else 0 }
  | .CZ q₁ q₂ _ =>
    { phase := P.phase + twoMul (P.xMask q₁ * P.xMask q₂)
      xMask := P.xMask
      zMask := fun i =>
        P.zMask i + (if i = q₁ then P.xMask q₂ else 0) + (if i = q₂ then P.xMask q₁ else 0) }

private lemma neg_one_pow_eq_powI (k : ℕ) :
    (-1 : ℂ) ^ k = powI (twoMul (k : ZMod 2)) := by
  rw [powI_twoMul, ZMod.val_natCast]
  have hdiv := Nat.div_add_mod k 2
  conv_lhs => rw [← hdiv, pow_add, pow_mul]
  norm_num

private lemma pauliString_act_eq_powI {n : ℕ} (P : PauliString n)
    (ψ : (Fin n → Fin 2) → ℂ) (v : Fin n → Fin 2) :
    P.act ψ v =
      powI (P.phase + twoMul (∑ i : Fin n, P.zMask i * bit2 (v i))) *
        ψ (fun i => if P.xMask i = 0 then v i else 1 - v i) := by
  unfold PauliString.act
  rw [neg_one_pow_eq_powI, ← powI_add]
  have hcast : ((∑ i : Fin n, (P.zMask i).val * (v i).val : ℕ) : ZMod 2) =
      ∑ i : Fin n, P.zMask i * bit2 (v i) := by
    push_cast
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [ZMod.natCast_zmod_val, bit2]
  rw [hcast]

private lemma phaseShift_two_eq (b : Fin 2) :
    QuantumCircuit.Qubit.phaseShift 2 b b = powI (bit4 b) := by
  simp only [QuantumCircuit.Qubit.phaseShift, Matrix.diagonal_apply_eq]
  rcases fin2_cases b with rfl | rfl
  · simp [bit4]
  · have harg : 2 * (Real.pi : ℂ) * Complex.I * ((1 : Fin 2).val : ℂ) / (2 : ℂ) ^ 2 =
        (Real.pi / 2 : ℂ) * Complex.I := by
      simp only [Fin.val_one, Nat.cast_one]
      ring
    rw [harg, Complex.exp_mul_I]
    simp [Complex.cos_pi_div_two, Complex.sin_pi_div_two, bit4]

private lemma controlled_phaseShift_one_eq (a b : Fin 2) :
    QuantumCircuit.Qubit.controlled (QuantumCircuit.Qubit.phaseShift 1) (a, b) (a, b) =
      powI (twoMul (bit2 a * bit2 b)) := by
  simp only [QuantumCircuit.Qubit.controlled_phaseShift, QuantumCircuit.Qudit.controlledPhase,
    Matrix.diagonal_apply_eq]
  rcases fin2_cases a with rfl | rfl <;> rcases fin2_cases b with rfl | rfl
  · simp [bit2, twoMul]
  · simp [bit2, twoMul]
  · simp [bit2, twoMul]
  · have harg : 2 * (Real.pi : ℂ) * Complex.I * (((1 : Fin 2).val : ℂ) * ((1 : Fin 2).val : ℂ)) /
        ((2 : ℕ) : ℂ) ^ 1 = Real.pi * Complex.I := by
      simp only [Fin.val_one, Nat.cast_one, Nat.cast_ofNat, pow_one]
      ring
    have h1 : bit2 1 * bit2 1 = 1 := by decide
    have h2 : twoMul 1 = 2 := by decide
    rw [harg, Complex.exp_pi_mul_I, h1, h2, powI_two]

private lemma hadamard_eq_powI (a b : Fin 2) :
    QuantumCircuit.Qubit.hadamard a b =
      Complex.invSqrtTwo * powI (twoMul (bit2 a * bit2 b)) := by
  rw [QuantumCircuit.Qubit.hadamard_apply]
  congr 1
  rcases fin2_cases a with rfl | rfl <;> rcases fin2_cases b with rfl | rfl <;>
    simp [bit2, twoMul]

/-- Exact Pauli conjugation under any elementary Clifford gate:
`U (P ψ) = (U P U†) (U ψ)`. -/
theorem CliffordGate.apply_act {n : ℕ} (gate : CliffordGate n) (P : PauliString n)
    (ψ : (Fin n → Fin 2) → ℂ) :
    gate.apply (P.act ψ) = (gate.conjPauli P).act (gate.apply ψ) := by
  funext v
  cases gate with
  | S q =>
    simp only [CliffordGate.apply, phaseShift_two_eq, pauliString_act_eq_powI,
      CliffordGate.conjPauli]
    rw [← mul_assoc, ← powI_add, ← mul_assoc, ← powI_add]
    congr 2
    have hsum : (∑ i : Fin n, (P.zMask i + if i = q then P.xMask q else 0) * bit2 (v i)) =
        (∑ i : Fin n, P.zMask i * bit2 (v i)) + P.xMask q * bit2 (v q) := by
      simp only [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
        Finset.mem_univ, ↓reduceIte]
    rw [hsum, twoMul_add]
    have hlocal : ∀ (x : ZMod 2) (b : Fin 2),
        bit4 b = 3 * lift4 x + twoMul (x * bit2 b) + bit4 (if x = 0 then b else 1 - b) := by
      intro x b; revert x b; decide
    have hq := hlocal (P.xMask q) (v q)
    calc
      bit4 (v q) + (P.phase + twoMul (∑ i : Fin n, P.zMask i * bit2 (v i)))
          = (3 * lift4 (P.xMask q) + twoMul (P.xMask q * bit2 (v q)) +
              bit4 (if P.xMask q = 0 then v q else 1 - v q)) +
            (P.phase + twoMul (∑ i : Fin n, P.zMask i * bit2 (v i))) := by rw [← hq]
      _ = P.phase + 3 * lift4 (P.xMask q) +
            (twoMul (∑ i : Fin n, P.zMask i * bit2 (v i)) + twoMul (P.xMask q * bit2 (v q))) +
            bit4 (if P.xMask q = 0 then v q else 1 - v q) := by ring
  | CZ q₁ q₂ hne =>
    simp only [CliffordGate.apply, controlled_phaseShift_one_eq, pauliString_act_eq_powI,
      CliffordGate.conjPauli]
    rw [← mul_assoc, ← powI_add, ← mul_assoc, ← powI_add]
    congr 2
    have hsum :
        (∑ i : Fin n,
          (P.zMask i + (if i = q₁ then P.xMask q₂ else 0) +
            (if i = q₂ then P.xMask q₁ else 0)) * bit2 (v i)) =
        (∑ i : Fin n, P.zMask i * bit2 (v i)) +
          P.xMask q₂ * bit2 (v q₁) + P.xMask q₁ * bit2 (v q₂) := by
      simp only [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
        Finset.mem_univ, ↓reduceIte]
    rw [hsum, twoMul_add, twoMul_add]
    have hlocal : ∀ (x₁ x₂ : ZMod 2) (b₁ b₂ : Fin 2),
        bit2 b₁ * bit2 b₂ =
          x₁ * x₂ + x₂ * bit2 b₁ + x₁ * bit2 b₂ +
            bit2 (if x₁ = 0 then b₁ else 1 - b₁) * bit2 (if x₂ = 0 then b₂ else 1 - b₂) := by
      intro x₁ x₂ b₁ b₂; revert x₁ x₂ b₁ b₂; decide
    have hq := congrArg twoMul (hlocal (P.xMask q₁) (P.xMask q₂) (v q₁) (v q₂))
    simp only [twoMul_add] at hq
    calc
      twoMul (bit2 (v q₁) * bit2 (v q₂)) + (P.phase + twoMul (∑ i : Fin n, P.zMask i * bit2 (v i)))
          = (twoMul (P.xMask q₁ * P.xMask q₂) + twoMul (P.xMask q₂ * bit2 (v q₁)) +
              twoMul (P.xMask q₁ * bit2 (v q₂)) +
              twoMul (bit2 (if P.xMask q₁ = 0 then v q₁ else 1 - v q₁) *
                bit2 (if P.xMask q₂ = 0 then v q₂ else 1 - v q₂))) +
            (P.phase + twoMul (∑ i : Fin n, P.zMask i * bit2 (v i))) := by rw [← hq]
      _ = P.phase + twoMul (P.xMask q₁ * P.xMask q₂) +
            (twoMul (∑ i : Fin n, P.zMask i * bit2 (v i)) +
              twoMul (P.xMask q₂ * bit2 (v q₁)) + twoMul (P.xMask q₁ * bit2 (v q₂))) +
            twoMul (bit2 (if P.xMask q₁ = 0 then v q₁ else 1 - v q₁) *
              bit2 (if P.xMask q₂ = 0 then v q₂ else 1 - v q₂)) := by ring
  | H q =>
    simp only [CliffordGate.apply, pauliString_act_eq_powI, CliffordGate.conjPauli]
    rw [Finset.mul_sum]
    let flip : Fin 2 ≃ Fin 2 :=
      { toFun := fun b => if P.xMask q = 0 then b else 1 - b
        invFun := fun b => if P.xMask q = 0 then b else 1 - b
        left_inv := fun b => by
          rcases zmod2_cases (P.xMask q) with hx | hx <;>
            rcases fin2_cases b with rfl | rfl <;> simp [hx]
        right_inv := fun b => by
          rcases zmod2_cases (P.xMask q) with hx | hx <;>
            rcases fin2_cases b with rfl | rfl <;> simp [hx] }
    conv_rhs => rw [← Fintype.sum_equiv flip _ _ (fun _ => rfl)]
    refine Finset.sum_congr rfl fun b _ => ?_
    have harg : (fun i => if P.xMask i = 0 then Function.update v q b i
        else 1 - Function.update v q b i) =
        Function.update
          (fun i => if Function.update P.xMask q (P.zMask q) i = 0 then v i else 1 - v i)
          q (flip b) := by
      ext i
      by_cases hi : i = q
      · subst hi; simp [flip]
      · simp [hi]
    rw [harg, hadamard_eq_powI, hadamard_eq_powI]
    have hmul_lhs :
        Complex.invSqrtTwo * powI (twoMul (bit2 (v q) * bit2 b)) *
          (powI (P.phase + twoMul (∑ i : Fin n, P.zMask i * bit2 (Function.update v q b i))) *
            ψ (Function.update
              (fun i => if Function.update P.xMask q (P.zMask q) i = 0 then v i else 1 - v i)
              q (flip b))) =
        Complex.invSqrtTwo *
          powI (P.phase + twoMul (bit2 (v q) * bit2 b +
            ∑ i : Fin n, P.zMask i * bit2 (Function.update v q b i))) *
          ψ (Function.update
            (fun i => if Function.update P.xMask q (P.zMask q) i = 0 then v i else 1 - v i)
            q (flip b)) := by
      rw [twoMul_add, powI_add, powI_add, powI_add]
      ring
    have hmul_rhs :
        powI (P.phase + twoMul (P.xMask q * P.zMask q) +
            twoMul (∑ i : Fin n, Function.update P.zMask q (P.xMask q) i * bit2 (v i))) *
          (Complex.invSqrtTwo *
            powI (twoMul (bit2 (if Function.update P.xMask q (P.zMask q) q = 0
              then v q else 1 - v q) * bit2 (flip b))) *
            ψ (Function.update
              (fun i => if Function.update P.xMask q (P.zMask q) i = 0 then v i else 1 - v i)
              q (flip b))) =
        Complex.invSqrtTwo *
          powI (P.phase + twoMul (P.xMask q * P.zMask q +
            (∑ i : Fin n, Function.update P.zMask q (P.xMask q) i * bit2 (v i)) +
            bit2 (if P.zMask q = 0 then v q else 1 - v q) * bit2 (flip b))) *
          ψ (Function.update
            (fun i => if Function.update P.xMask q (P.zMask q) i = 0 then v i else 1 - v i)
            q (flip b)) := by
      simp only [Function.update_self]
      rw [twoMul_add, twoMul_add, powI_add, powI_add, powI_add, powI_add, powI_add]
      ring
    rw [hmul_lhs, hmul_rhs]
    congr 3
    have hsplit1 : (∑ i : Fin n, P.zMask i * bit2 (Function.update v q b i)) =
        P.zMask q * bit2 b + ∑ i ∈ Finset.univ.erase q, P.zMask i * bit2 (v i) := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ q), Function.update_self]
      congr 1
      refine Finset.sum_congr rfl fun i hi => by simp [(Finset.mem_erase.mp hi).1]
    have hsplit2 : (∑ i : Fin n, Function.update P.zMask q (P.xMask q) i * bit2 (v i)) =
        P.xMask q * bit2 (v q) + ∑ i ∈ Finset.univ.erase q, P.zMask i * bit2 (v i) := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ q), Function.update_self]
      congr 1
      refine Finset.sum_congr rfl fun i hi => by simp [(Finset.mem_erase.mp hi).1]
    rw [hsplit1, hsplit2]
    have hlocal : ∀ (xq zq : ZMod 2) (vq b : Fin 2),
        bit2 vq * bit2 b + zq * bit2 b =
          xq * zq + xq * bit2 vq +
            bit2 (if zq = 0 then vq else 1 - vq) * bit2 (if xq = 0 then b else 1 - b) := by
      intro xq zq vq b; revert xq zq vq b; decide
    have hq := hlocal (P.xMask q) (P.zMask q) (v q) b
    change P.phase + twoMul (bit2 (v q) * bit2 b +
        (P.zMask q * bit2 b + ∑ i ∈ Finset.univ.erase q, P.zMask i * bit2 (v i))) =
      P.phase + twoMul (P.xMask q * P.zMask q +
        (P.xMask q * bit2 (v q) + ∑ i ∈ Finset.univ.erase q, P.zMask i * bit2 (v i)) +
        bit2 (if P.zMask q = 0 then v q else 1 - v q) *
          bit2 (if P.xMask q = 0 then b else 1 - b))
    congr 2
    calc
      bit2 (v q) * bit2 b + (P.zMask q * bit2 b + ∑ i ∈ Finset.univ.erase q, P.zMask i * bit2 (v i))
          = (bit2 (v q) * bit2 b + P.zMask q * bit2 b) +
              ∑ i ∈ Finset.univ.erase q, P.zMask i * bit2 (v i) := by ring
      _ = (P.xMask q * P.zMask q + P.xMask q * bit2 (v q) +
            bit2 (if P.zMask q = 0 then v q else 1 - v q) *
              bit2 (if P.xMask q = 0 then b else 1 - b)) +
            ∑ i ∈ Finset.univ.erase q, P.zMask i * bit2 (v i) := by rw [hq]
      _ = P.xMask q * P.zMask q +
            (P.xMask q * bit2 (v q) + ∑ i ∈ Finset.univ.erase q, P.zMask i * bit2 (v i)) +
            bit2 (if P.zMask q = 0 then v q else 1 - v q) *
              bit2 (if P.xMask q = 0 then b else 1 - b) := by ring

/-- Apply a `CliffordCircuit` to an arbitrary `n`-qubit state vector `ψ`. -/
noncomputable def CliffordCircuit.apply {n : ℕ} :
    CliffordCircuit n → ((Fin n → Fin 2) → ℂ) → (Fin n → Fin 2) → ℂ
  | [], ψ => ψ
  | g :: rest, ψ => g.apply (CliffordCircuit.apply rest ψ)

lemma CliffordCircuit.eval_eq_apply {n : ℕ} (C : CliffordCircuit n) :
    C.eval = C.apply (plusState n) := by
  induction C with
  | nil => rfl
  | cons g rest ih => simp only [CliffordCircuit.eval, CliffordCircuit.apply, ih]

/-- Conjugate a `PauliString` sequentially through a `CliffordCircuit`. -/
def CliffordCircuit.conjPauli {n : ℕ} : CliffordCircuit n → PauliString n → PauliString n
  | [], P => P
  | g :: rest, P => g.conjPauli (CliffordCircuit.conjPauli rest P)

/-- Exact Pauli conjugation under an arbitrary `CliffordCircuit`. -/
theorem CliffordCircuit.apply_act {n : ℕ} (C : CliffordCircuit n) (P : PauliString n)
    (ψ : (Fin n → Fin 2) → ℂ) :
    C.apply (P.act ψ) = (C.conjPauli P).act (C.apply ψ) := by
  induction C with
  | nil => rfl
  | cons g rest ih =>
    simp only [CliffordCircuit.apply, CliffordCircuit.conjPauli, ih, g.apply_act]

/-- Inverse action `U†` of an elementary Clifford gate. -/
noncomputable def CliffordGate.applyInv {n : ℕ} (gate : CliffordGate n)
    (ψ : (Fin n → Fin 2) → ℂ) (v : Fin n → Fin 2) : ℂ :=
  match gate with
  | .H q => (CliffordGate.H q).apply ψ v
  | .S q => (-Complex.I) ^ (v q).val * ψ v
  | .CZ q₁ q₂ hne => (CliffordGate.CZ q₁ q₂ hne).apply ψ v

private lemma invSqrtTwo_mul_self :
    Complex.invSqrtTwo * Complex.invSqrtTwo = (2 : ℂ)⁻¹ := by
  have hinv : Complex.invSqrtTwo = ((Real.sqrt 2 : ℂ))⁻¹ := by
    simp [Complex.invSqrtTwo, Complex.invSqrt]
  have hsq2 : (Real.sqrt 2 : ℂ) * (Real.sqrt 2 : ℂ) = 2 := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt (by norm_num)]
    norm_num
  rw [hinv, ← mul_inv, hsq2]

private lemma CliffordGate.apply_H_invol {n : ℕ} (q : Fin n) (ψ : (Fin n → Fin 2) → ℂ) :
    (CliffordGate.H q).apply ((CliffordGate.H q).apply ψ) = ψ := by
  funext v
  simp only [CliffordGate.apply, Fin.sum_univ_two, QuantumCircuit.Qubit.hadamard_apply]
  have hupd : ∀ a b : Fin 2, Function.update (Function.update v q a) q b = Function.update v q b :=
    fun a b => Function.update_idem ..
  simp_rw [hupd, Function.update_self]
  rcases fin2_cases (v q) with hv | hv
  · have hv0 : Function.update v q 0 = v := Function.update_eq_self_iff.mpr hv.symm
    rw [hv, hv0]
    calc
      Complex.invSqrtTwo * (-1) ^ (0 * 0) *
          (Complex.invSqrtTwo * (-1) ^ (0 * 0) * ψ v +
            Complex.invSqrtTwo * (-1) ^ (0 * 1) * ψ (Function.update v q 1)) +
        Complex.invSqrtTwo * (-1) ^ (0 * 1) *
          (Complex.invSqrtTwo * (-1) ^ (1 * 0) * ψ v +
            Complex.invSqrtTwo * (-1) ^ (1 * 1) * ψ (Function.update v q 1))
          = (Complex.invSqrtTwo * Complex.invSqrtTwo) * (2 * ψ v) := by ring
      _ = (2 : ℂ)⁻¹ * (2 * ψ v) := by rw [invSqrtTwo_mul_self]
      _ = ψ v := by ring
  · have hv1 : Function.update v q 1 = v := Function.update_eq_self_iff.mpr hv.symm
    rw [hv, hv1]
    calc
      Complex.invSqrtTwo * (-1) ^ (1 * 0) *
          (Complex.invSqrtTwo * (-1) ^ (0 * 0) * ψ (Function.update v q 0) +
            Complex.invSqrtTwo * (-1) ^ (0 * 1) * ψ v) +
        Complex.invSqrtTwo * (-1) ^ (1 * 1) *
          (Complex.invSqrtTwo * (-1) ^ (1 * 0) * ψ (Function.update v q 0) +
            Complex.invSqrtTwo * (-1) ^ (1 * 1) * ψ v)
          = (Complex.invSqrtTwo * Complex.invSqrtTwo) * (2 * ψ v) := by ring
      _ = (2 : ℂ)⁻¹ * (2 * ψ v) := by rw [invSqrtTwo_mul_self]
      _ = ψ v := by ring

lemma CliffordGate.apply_applyInv {n : ℕ} (gate : CliffordGate n) (ψ : (Fin n → Fin 2) → ℂ) :
    gate.apply (gate.applyInv ψ) = ψ := by
  cases gate with
  | H q => exact apply_H_invol q ψ
  | S q =>
    funext v
    simp only [CliffordGate.apply, CliffordGate.applyInv, phaseShift_two_eq]
    rcases fin2_cases (v q) with hv | hv <;> rw [hv]
    · simp [bit4]
    · simp only [bit4, Fin.val_one, Nat.cast_one, powI_one, pow_one, ← mul_assoc]
      have hI : Complex.I * -Complex.I = 1 := by
        rw [mul_neg, Complex.I_mul_I, neg_neg]
      rw [hI, one_mul]
  | CZ q₁ q₂ hne =>
    funext v
    simp only [CliffordGate.apply, CliffordGate.applyInv, controlled_phaseShift_one_eq, ← mul_assoc,
      ← powI_add]
    have h0 : twoMul (bit2 (v q₁) * bit2 (v q₂)) + twoMul (bit2 (v q₁) * bit2 (v q₂)) = 0 := by
      rw [← twoMul_add, zmod2_add_self, twoMul_zero]
    rw [h0, powI_zero, one_mul]

lemma CliffordGate.applyInv_apply {n : ℕ} (gate : CliffordGate n) (ψ : (Fin n → Fin 2) → ℂ) :
    gate.applyInv (gate.apply ψ) = ψ := by
  cases gate with
  | H q => exact apply_H_invol q ψ
  | S q =>
    funext v
    simp only [CliffordGate.apply, CliffordGate.applyInv, phaseShift_two_eq]
    rcases fin2_cases (v q) with hv | hv <;> rw [hv]
    · simp [bit4]
    · simp only [bit4, Fin.val_one, Nat.cast_one, powI_one, pow_one, ← mul_assoc]
      have hI : -Complex.I * Complex.I = 1 := by
        rw [neg_mul, Complex.I_mul_I, neg_neg]
      rw [hI, one_mul]
  | CZ q₁ q₂ hne =>
    exact (CliffordGate.CZ q₁ q₂ hne).apply_applyInv ψ

lemma CliffordGate.apply_smul {n : ℕ} (gate : CliffordGate n) (c : ℂ)
    (ψ : (Fin n → Fin 2) → ℂ) :
    gate.apply (fun v => c * ψ v) = fun v => c * gate.apply ψ v := by
  funext v
  cases gate with
  | H q =>
    simp only [CliffordGate.apply, Finset.mul_sum]
    refine Finset.sum_congr rfl fun b _ => by ring
  | S q => simp only [CliffordGate.apply]; ring
  | CZ q₁ q₂ _ => simp only [CliffordGate.apply]; ring

/-- Inverse action `C†` of a `CliffordCircuit`. -/
noncomputable def CliffordCircuit.applyInv {n : ℕ} :
    CliffordCircuit n → ((Fin n → Fin 2) → ℂ) → (Fin n → Fin 2) → ℂ
  | [], ψ => ψ
  | g :: rest, ψ => CliffordCircuit.applyInv rest (g.applyInv ψ)

lemma CliffordCircuit.apply_applyInv {n : ℕ} (C : CliffordCircuit n)
    (ψ : (Fin n → Fin 2) → ℂ) :
    C.apply (C.applyInv ψ) = ψ := by
  induction C generalizing ψ with
  | nil => rfl
  | cons g rest ih =>
    simp only [CliffordCircuit.apply, CliffordCircuit.applyInv, ih, g.apply_applyInv]

lemma CliffordCircuit.applyInv_apply {n : ℕ} (C : CliffordCircuit n)
    (ψ : (Fin n → Fin 2) → ℂ) :
    C.applyInv (C.apply ψ) = ψ := by
  induction C generalizing ψ with
  | nil => rfl
  | cons g rest ih =>
    simp only [CliffordCircuit.apply, CliffordCircuit.applyInv, g.applyInv_apply, ih]

lemma CliffordCircuit.apply_smul {n : ℕ} (C : CliffordCircuit n) (c : ℂ)
    (ψ : (Fin n → Fin 2) → ℂ) :
    C.apply (fun v => c * ψ v) = fun v => c * C.apply ψ v := by
  induction C with
  | nil => rfl
  | cons g rest ih =>
    simp only [CliffordCircuit.apply, ih, g.apply_smul]

/-- The `k`-th Pauli stabilizer generator `U X_k U†` of a Clifford circuit `C`. -/
def CliffordCircuit.stabilizerGenerator {n : ℕ} (C : CliffordCircuit n) (k : Fin n) :
    PauliString n :=
  C.conjPauli (PauliString.singleX k)

private lemma singleX_act_apply {n : ℕ} (k : Fin n) (ψ : (Fin n → Fin 2) → ℂ)
    (v : Fin n → Fin 2) :
    (PauliString.singleX k).act ψ v = ψ (Function.update v k (1 - v k)) := by
  simp only [PauliString.act, PauliString.singleX, powI_zero, Pi.zero_apply, ZMod.val_zero,
    zero_mul, Finset.sum_const_zero, pow_zero, one_mul]
  congr 1
  ext i
  by_cases hi : i = k
  · subst hi; simp
  · simp [hi]

private lemma singleX_act_invol {n : ℕ} (k : Fin n) (ψ : (Fin n → Fin 2) → ℂ) :
    (PauliString.singleX k).act ((PauliString.singleX k).act ψ) = ψ := by
  funext v
  rw [singleX_act_apply, singleX_act_apply, Function.update_self, Function.update_idem]
  have h1 : 1 - (1 - v k) = v k := by rcases fin2_cases (v k) with h | h <;> simp [h]
  rw [h1, Function.update_eq_self]

private lemma singleX_act_comm {n : ℕ} (j k : Fin n) (ψ : (Fin n → Fin 2) → ℂ) :
    (PauliString.singleX j).act ((PauliString.singleX k).act ψ) =
      (PauliString.singleX k).act ((PauliString.singleX j).act ψ) := by
  funext v
  rw [singleX_act_apply, singleX_act_apply, singleX_act_apply, singleX_act_apply]
  by_cases hjk : j = k
  · subst hjk; rfl
  · congr 1
    ext i
    by_cases hij : i = j
    · subst hij; simp [hjk]
    · by_cases hik : i = k
      · subst hik; simp [Ne.symm hjk]
      · simp [hij, hik]

/-- Every Clifford circuit state `C.eval` is a `+1` eigenstate of all `n`
stabilizer generators `C.stabilizerGenerator k`. -/
theorem cliffordCircuit_stabilized {n : ℕ} (C : CliffordCircuit n) (k : Fin n) :
    (C.stabilizerGenerator k).act C.eval = C.eval := by
  rw [CliffordCircuit.stabilizerGenerator, C.eval_eq_apply, ← C.apply_act]
  congr 1
  funext v
  rw [singleX_act_apply]
  rfl

/-- Every stabilizer generator of a Clifford circuit is an involution. -/
theorem cliffordCircuit_generators_involution {n : ℕ} (C : CliffordCircuit n) (k : Fin n)
    (ψ : (Fin n → Fin 2) → ℂ) :
    (C.stabilizerGenerator k).act ((C.stabilizerGenerator k).act ψ) = ψ := by
  have hconj : ∀ φ : (Fin n → Fin 2) → ℂ,
      (C.stabilizerGenerator k).act φ = C.apply ((PauliString.singleX k).act (C.applyInv φ)) := by
    intro φ
    conv_lhs => rw [← C.apply_applyInv φ]
    rw [CliffordCircuit.stabilizerGenerator, ← C.apply_act]
  rw [hconj, hconj, C.applyInv_apply, singleX_act_invol, C.apply_applyInv]

/-- Any two stabilizer generators of a Clifford circuit commute. -/
theorem cliffordCircuit_generators_commute {n : ℕ} (C : CliffordCircuit n) (j k : Fin n)
    (ψ : (Fin n → Fin 2) → ℂ) :
    (C.stabilizerGenerator j).act ((C.stabilizerGenerator k).act ψ) =
      (C.stabilizerGenerator k).act ((C.stabilizerGenerator j).act ψ) := by
  have hconj : ∀ (r : Fin n) (φ : (Fin n → Fin 2) → ℂ),
      (C.stabilizerGenerator r).act φ = C.apply ((PauliString.singleX r).act (C.applyInv φ)) := by
    intro r φ
    conv_lhs => rw [← C.apply_applyInv φ]
    rw [CliffordCircuit.stabilizerGenerator, ← C.apply_act]
  rw [hconj j, hconj k, C.applyInv_apply, hconj k, hconj j, C.applyInv_apply, singleX_act_comm]

private lemma const_of_singleX_fixed {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ)
    (hfix : ∀ k : Fin n, (PauliString.singleX k).act ψ = ψ) :
    ∀ v : Fin n → Fin 2, ψ v = ψ 0 := by
  have hstep : ∀ (v : Fin n → Fin 2) (k : Fin n), ψ (Function.update v k 0) = ψ v := by
    intro v k
    rcases fin2_cases (v k) with h0 | h1
    · rw [Function.update_eq_self_iff.mpr h0.symm]
    · have h := congrFun (hfix k) v
      rw [singleX_act_apply, h1] at h
      simpa using h
  -- Zero out coordinates `0, 1, ..., m - 1` by induction on `m ≤ n`.
  have hzero : ∀ (m : ℕ) (hm : m ≤ n) (v : Fin n → Fin 2),
      ψ (fun i => if i.val < m then 0 else v i) = ψ v := by
    intro m
    induction m with
    | zero => intro _ v; simp
    | succ m ih =>
      intro hm v
      let w : Fin n → Fin 2 := fun i => if i.val < m then 0 else v i
      have hw : ψ w = ψ v := ih (Nat.le_of_succ_le hm) v
      let k : Fin n := ⟨m, hm⟩
      have hupd : Function.update w k 0 = fun i => if i.val < m + 1 then 0 else v i := by
        ext i
        by_cases hik : i = k
        · subst hik; simp [k]
        · have hne : i.val ≠ m := fun h => hik (Fin.ext h)
          have hiff : (i.val < m + 1) ↔ (i.val < m) := by omega
          simp [w, hik, hiff]
      rw [← hupd, hstep w k, hw]
  intro v
  have h := hzero n le_rfl v
  have h0 : (fun i : Fin n => if i.val < n then (0 : Fin 2) else v i) = 0 := by
    ext i; simp [i.isLt]
  rw [h0] at h
  exact h.symm

/-- **Pauli-Stabilizer Unique-Eigenstate Theorem**: any `n`-qubit state `φ`
stabilized by all `n` generators `C.stabilizerGenerator k` of a Clifford circuit
`C` is a scalar multiple of `C.eval`. -/
theorem cliffordCircuit_unique_stabilizer_state {n : ℕ} (C : CliffordCircuit n)
    (φ : (Fin n → Fin 2) → ℂ)
    (hstab : ∀ k : Fin n, (C.stabilizerGenerator k).act φ = φ) :
    ∃ c : ℂ, ∀ v : Fin n → Fin 2, φ v = c * C.eval v := by
  let ψ' := C.applyInv φ
  have hfix : ∀ k : Fin n, (PauliString.singleX k).act ψ' = ψ' := by
    intro k
    have h1 := congrArg C.applyInv (hstab k)
    have h2 : (C.stabilizerGenerator k).act φ = C.apply ((PauliString.singleX k).act ψ') := by
      conv_lhs => rw [← C.apply_applyInv φ]
      rw [CliffordCircuit.stabilizerGenerator, ← C.apply_act]
    rw [h2, C.applyInv_apply] at h1
    exact h1
  have hconst : ∀ v : Fin n → Fin 2, ψ' v = ψ' 0 := const_of_singleX_fixed ψ' hfix
  have hinv_ne : (Complex.invSqrtTwo ^ n : ℂ) ≠ 0 :=
    pow_ne_zero n (Complex.invSqrt_ne_zero (by norm_num : (0 : ℝ) < 2))
  let c : ℂ := ψ' 0 / (Complex.invSqrtTwo ^ n)
  refine ⟨c, fun v => ?_⟩
  have hψ' : ψ' = fun w => c * plusState n w := by
    funext w
    rw [hconst w]
    simp only [c, plusState]
    exact (div_mul_cancel₀ _ hinv_ne).symm
  have hφ : φ = C.apply ψ' := (C.apply_applyInv φ).symm
  rw [hφ, hψ', C.apply_smul, C.eval_eq_apply]

end Stabilizer
end RigorousNN
