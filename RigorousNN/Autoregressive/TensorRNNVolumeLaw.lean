/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import QICLean.Entropy.VonNeumann.EntropyContinuity
import RigorousNN.Autoregressive.TensorRNNAreaLaw

/-!
# MPS-RNNs with volume-law entanglement

Wu, Rossi, Vicentini, and Carleo (2023, `arXiv:2206.12363`, [Wu2023]) state that the entanglement
entropy of a 2D MPS-RNN with memories in `ℂ^χ` grows at most logarithmically in the length `L` of
the rows, because it is a 1D MPS-RNN with memories in `ℂ^(L χ)`. This is false. The bond dimension
bounds the entropy of an MPS, and not that of a network whose conditional probabilities have free
weights.

The networks here have `χ = 3`, no vector term, and all weights equal to `1`. One coordinate `x` of
the memory is a stack: the first `m` steps push the spin by `x ↦ σ + ε x`, and the last `m` steps
choose the spin `1` with a probability close to `x² / (x² + (1 - x)²)` and pop it by
`x ↦ (x - σ) / ε`. For `ε → 0` the wave function tends to `2^(-m/2)` if the second half is the
reverse of the first one, and to `0` otherwise. The entropy of the first half tends to `m log 2`.

* `TensorRNN.oneRow_volumeLaw`: 1D MPS-RNNs on `2 m` spins.
* `TensorRNN.twoDim_volumeLaw`: 2D MPS-RNNs on the `L × L` lattice with `L` even.
-/

open scoped BigOperators ComplexOrder
open ConditionalMovement Filter Topology

namespace RigorousNN.Autoregressive.TensorRNN

/-! ### Reduced density matrices -/

section Reduced

variable {n : ℕ} (ψ : (Fin n → Fin 2) → ℂ) (k : ℕ)

lemma reducedDensity_posSemidef : (reducedDensity ψ k).PosSemidef := by
  let A : Matrix ({t : Fin n // (t : ℕ) < k} → Fin 2) ({t : Fin n // ¬ (t : ℕ) < k} → Fin 2) ℂ :=
    fun a b => ψ ((Equiv.piEquivPiSubtypeProd _ _).symm (a, b))
  have h : reducedDensity ψ k = A * A.conjTranspose := by
    ext a a'
    rfl
  rw [h]
  exact Matrix.posSemidef_self_mul_conjTranspose A

lemma reducedDensity_trace : (reducedDensity ψ k).trace = ((∑ v, ‖ψ v‖ ^ 2 : ℝ) : ℂ) := by
  rw [← (Equiv.piEquivPiSubtypeProd (fun t : Fin n => (t : ℕ) < k) fun _ => Fin 2).symm.sum_comp,
    Fintype.sum_prod_type]
  simp only [Matrix.trace, Matrix.diag, reducedDensity, Complex.ofReal_sum, Complex.ofReal_pow]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
  exact Complex.mul_conj' _

open scoped Matrix.Norms.L2Operator in
/-- The entropy is continuous on states. -/
lemma tendsto_traceEntropy {X m : Type*} [Fintype m] [DecidableEq m] {l : Filter X}
    {ρ : X → Matrix m m ℂ} {ρ₀ : Matrix m m ℂ} (h : ∀ x, (ρ x).PosSemidef)
    (h1 : ∀ x, (ρ x).trace = 1) (h0 : ρ₀.PosSemidef) (h01 : ρ₀.trace = 1)
    (hlim : ∀ i j, Tendsto (fun x => ρ x i j) l (𝓝 (ρ₀ i j))) :
    Tendsto (fun x => QuantumSSA.traceEntropy (ρ x)) l (𝓝 (QuantumSSA.traceEntropy ρ₀)) := by
  have hspec : ∀ {A : Matrix m m ℂ}, A.PosSemidef → A.trace = 1 →
      spectrum ℝ A ⊆ Set.Icc 0 1 := fun {A} hA hA1 => by
    rw [hA.isHermitian.spectrum_real_eq_range_eigenvalues]
    rintro _ ⟨i, rfl⟩
    refine ⟨hA.eigenvalues_nonneg i, ?_⟩
    have htr : ∑ i, hA.isHermitian.eigenvalues i = 1 := by
      have := hA.isHermitian.trace_eq_sum_eigenvalues
      rw [hA1] at this
      exact Complex.ofReal_injective (by simpa using this.symm)
    rw [← htr]
    exact Finset.single_le_sum (fun i _ => hA.eigenvalues_nonneg i) (Finset.mem_univ i)
  have hρ : Tendsto ρ l (𝓝 ρ₀) := tendsto_pi_nhds.2 fun i => tendsto_pi_nhds.2 fun j => hlim i j
  have := hρ.cfc isCompact_Icc Real.negMulLog (Eventually.of_forall fun x => hspec (h x) (h1 x))
    (Eventually.of_forall fun x => (h x).isHermitian.isSelfAdjoint) (hspec h0 h01)
    h0.isHermitian.isSelfAdjoint Real.continuous_negMulLog.continuousOn
  exact (Complex.continuous_re.comp continuous_id.matrix_trace).continuousAt.tendsto.comp this

end Reduced

/-! ### The network -/

/-- The spin as a real number. -/
def spin (σ : Fin 2) : ℝ := (σ : ℕ)

/-- The 1D MPS-RNN with a stack. The coordinates of the memory are proportional to `1`, to the
stack, and to a number that is used only for the conditional probabilities. -/
noncomputable def stackNet (n m : ℕ) (ε : ℝ) : TensorRNN n (Fin 3) where
  T := 0
  Mx t σ := (if t < m then !![ε ^ 2, 0, 0; ε ^ 2 * spin σ, ε ^ 3, 0; 1, 0, 0]
    else !![ε ^ 2, 0, 0; -(ε * spin σ), ε, 0; 1 - spin σ, 2 * spin σ - 1, 0]).map Complex.ofReal
  My := 0
  bias := 0
  η _ _ := 1
  w := 0
  c _ _ := 1

/-- The stack before step `t`. -/
noncomputable def stack (m : ℕ) (ε : ℝ) (v : ℕ → Fin 2) : ℕ → ℝ
  | 0 => 1
  | t + 1 => if t < m then spin (v t) + ε * stack m ε v t else (stack m ε v t - spin (v t)) / ε

/-- The conditional probabilities up to a common factor, as a function of the stack. -/
noncomputable def stackWeight (m : ℕ) (ε : ℝ) (t : ℕ) (x : ℝ) (σ : Fin 2) : ℝ :=
  if t < m then 1 + ε ^ 4 + ε ^ 4 * (spin σ + ε * x) ^ 2
  else ε ^ 4 + ε ^ 2 * (x - spin σ) ^ 2 + (1 - spin σ + (2 * spin σ - 1) * x) ^ 2

lemma stackWeight_pos {ε : ℝ} (hε : 0 < ε) (m t : ℕ) (x : ℝ) (σ : Fin 2) :
    0 < stackWeight m ε t x σ := by
  unfold stackWeight; split_ifs <;> positivity

variable {n m : ℕ} {ε : ℝ} {N : (Fin 2 → Fin 3 → ℂ) → ℝ}

/-- The update of a memory whose first two coordinates are proportional to `1` and the stack. -/
lemma stackNet_raw (hε : 0 < ε) (v : ℕ → Fin 2) {t : ℕ} {C : ℂ}
    (h0 : (stackNet n m ε).left N v t 0 = C) {x : ℝ} (h1 : (stackNet n m ε).left N v t 1 = C * x)
    (σ : Fin 2) :
    (stackNet n m ε).raw N v t σ 0 = C * (ε ^ 2 : ℝ) ∧
    (stackNet n m ε).raw N v t σ 1 =
      C * (ε ^ 2 : ℝ) * ((if t < m then spin σ + ε * x else (x - spin σ) / ε : ℝ) : ℂ) ∧
    ∑ s, (stackNet n m ε).η t s * ‖(stackNet n m ε).raw N v t σ s‖ ^ 2 =
      ‖C‖ ^ 2 * stackWeight m ε t x σ := by
  have hraw : ∀ s, (stackNet n m ε).raw N v t σ s =
      ((stackNet n m ε).Mx t σ).mulVec ((stackNet n m ε).left N v t) s := fun s => by
    simp [raw, update, stackNet]
  have hn : ∀ a : ℝ, ‖C * a‖ ^ 2 = ‖C‖ ^ 2 * a ^ 2 := fun a => by
    rw [norm_mul, mul_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs]
  have e0 : (stackNet n m ε).raw N v t σ 0 = C * (ε ^ 2 : ℝ) := by
    rw [hraw, Matrix.mulVec, dotProduct, Fin.sum_univ_three, h0, h1]
    by_cases h : t < m <;> simp [stackNet, h, mul_comm]
  have e1 : (stackNet n m ε).raw N v t σ 1 =
      C * (ε ^ 2 * (if t < m then spin σ + ε * x else (x - spin σ) / ε) : ℝ) := by
    rw [hraw, Matrix.mulVec, dotProduct, Fin.sum_univ_three, h0, h1]
    have hε' : (ε : ℂ) ≠ 0 := Complex.ofReal_ne_zero.2 hε.ne'
    by_cases h : t < m
    · simp [stackNet, h]; ring
    · simp [stackNet, h]; field_simp; ring
  have e2 : (stackNet n m ε).raw N v t σ 2 =
      C * (if t < m then 1 else 1 - spin σ + (2 * spin σ - 1) * x : ℝ) := by
    rw [hraw, Matrix.mulVec, dotProduct, Fin.sum_univ_three, h0, h1]
    by_cases h : t < m
    · simp [stackNet, h]
    · simp [stackNet, h]; ring
  refine ⟨e0, by rw [e1]; push_cast; ring, ?_⟩
  have hη : ∀ s, (stackNet n m ε).η t s = 1 := fun _ => rfl
  simp only [Fin.sum_univ_three, hη, one_mul, e0, e1, e2, hn, stackWeight]
  split_ifs
  · ring
  · field_simp

/-- The memories: up to a factor the first two coordinates are `1` and the stack. -/
lemma stackNet_left (hε : 0 < ε) (hN : ∀ g ≠ 0, N g ≠ 0) (v : ℕ → Fin 2) : ∀ t < n,
    ∃ C : ℂ, C ≠ 0 ∧ (stackNet n m ε).left N v t 0 = C ∧
      (stackNet n m ε).left N v t 1 = C * stack m ε v t
  | 0, _ => ⟨1, one_ne_zero, by simp [left], by simp [left, stack]⟩
  | t + 1, ht => by
    obtain ⟨C, hC, h0, h1⟩ := stackNet_left hε hN v t (by omega)
    have h := fun σ => stackNet_raw (N := N) hε v h0 h1 σ
    have hε2 : ((ε ^ 2 : ℝ) : ℂ) ≠ 0 := Complex.ofReal_ne_zero.2 (by positivity)
    have hne : (stackNet n m ε).raw N v t ≠ 0 := fun h' => by
      have := (h 0).1
      rw [h'] at this
      exact mul_ne_zero hC hε2 this.symm
    have hl : (stackNet n m ε).left N v (t + 1) = (stackNet n m ε).memory N v t := by
      rw [left, Nat.mod_eq_of_lt ht, ite_eq_right (by omega), Nat.add_sub_cancel]
    refine ⟨C * (ε ^ 2 : ℝ) / N ((stackNet n m ε).raw N v t), div_ne_zero (mul_ne_zero hC hε2)
      (Complex.ofReal_ne_zero.2 (hN _ hne)), ?_, ?_⟩
    · rw [hl, memory_eq]
      exact congrArg (· / _) (h (v t)).1
    · rw [hl, memory_eq, stack, ← mul_div_right_comm]
      exact congrArg (· / _) (h (v t)).2.1

/-- The wave function in terms of the stack. It does not depend on the normalization of the
memories. -/
lemma stackNet_amplitude (hε : 0 < ε) (hN : ∀ g ≠ 0, N g ≠ 0) (v : ℕ → Fin 2) :
    (stackNet n m ε).amplitude N n v = ((∏ t ∈ Finset.range n,
      √(stackWeight m ε t (stack m ε v t) (v t) / ∑ σ, stackWeight m ε t (stack m ε v t) σ) : ℝ) :
        ℂ) := by
  rw [amplitude, Complex.ofReal_prod]
  refine Finset.prod_congr rfl fun t ht => ?_
  obtain ⟨C, hC, h0, h1⟩ := stackNet_left (m := m) hε hN v t (Finset.mem_range.1 ht)
  have hw : ∀ σ, (stackNet n m ε).weight N v t σ = ‖C‖ ^ 2 * stackWeight m ε t (stack m ε v t) σ :=
    fun σ => (stackNet_raw hε v h0 h1 σ).2.2
  have hp : (stackNet n m ε).phase N v t = 1 := by simp [phase, stackNet]
  have hC' : ‖C‖ ^ 2 ≠ 0 := by positivity
  simp only [hw, hp, Complex.arg_one, Complex.ofReal_zero, zero_mul, Complex.exp_zero, mul_one,
    ← Finset.mul_sum, mul_div_mul_left _ _ hC']

/-! ### The limit -/

/-- The conditional probability of the network at step `t`. -/
noncomputable def stackProb (m : ℕ) (ε : ℝ) (v : ℕ → Fin 2) (t : ℕ) : ℝ :=
  stackWeight m ε t (stack m ε v t) (v t) / ∑ σ, stackWeight m ε t (stack m ε v t) σ

lemma stackProb_nonneg (hε : 0 < ε) (v : ℕ → Fin 2) (t : ℕ) : 0 ≤ stackProb m ε v t :=
  div_nonneg (stackWeight_pos hε _ _ _ _).le
    (Finset.sum_nonneg fun _ _ => (stackWeight_pos hε _ _ _ _).le)

lemma stackProb_le_one (hε : 0 < ε) (v : ℕ → Fin 2) (t : ℕ) : stackProb m ε v t ≤ 1 :=
  div_le_one_of_le₀ (Finset.single_le_sum (fun σ _ => (stackWeight_pos hε m t _ σ).le)
    (Finset.mem_univ _)) (Finset.sum_nonneg fun _ _ => (stackWeight_pos hε _ _ _ _).le)

lemma stack_congr {v v' : ℕ → Fin 2} : ∀ t, (∀ j < t, v j = v' j) → stack m ε v t = stack m ε v' t
  | 0, _ => rfl
  | t + 1, h => by
    rw [stack, stack, stack_congr t fun j hj => h j (by omega), h t (by omega)]

/-- The squares of the amplitudes sum to `1`. -/
lemma sum_prod_stackProb (hε : 0 < ε) (n : ℕ) :
    ∑ v : Fin n → Fin 2, ∏ t ∈ Finset.range n, stackProb m ε (extend v) t = 1 := by
  let ar : ARState n :=
    { cond := fun k pref s => (√(stackWeight m ε k (stack m ε (extend pref) k) s /
        ∑ σ, stackWeight m ε k (stack m ε (extend pref) k) σ) : ℝ)
      cond_norm_sq := fun k pref => by
        have hpos : 0 < ∑ σ, stackWeight m ε k (stack m ε (extend pref) k) σ :=
          Finset.sum_pos (fun σ _ => stackWeight_pos hε _ _ _ σ) Finset.univ_nonempty
        simp only [Complex.norm_real, Real.norm_eq_abs, sq_abs]
        simp only [Real.sq_sqrt (div_nonneg (stackWeight_pos hε _ _ _ _).le hpos.le),
          ← Finset.sum_div, div_self hpos.ne'] }
  rw [← ar.norm_sq_eq_one]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [ARState.eval, norm_prod, ← Finset.prod_pow, Finset.prod_range]
  refine Finset.prod_congr rfl fun k _ => ?_
  have h : stack m ε (extend (ARState.prefixOf v k)) k = stack m ε (extend v) k :=
    stack_congr _ fun j hj => by simp [extend, ARState.prefixOf, hj, hj.trans k.2]
  change _ = ‖((√_ : ℝ) : ℂ)‖ ^ 2
  rw [Complex.norm_real, Real.norm_eq_abs, sq_abs, h]
  have := stackProb_nonneg (m := m) hε (extend v) k
  simp only [stackProb, extend_val] at this ⊢
  rw [Real.sq_sqrt this]

/-- The top of the stack is close to the last spin. -/
lemma tendsto_stack_push (v : ℕ → Fin 2) : ∀ t < m,
    Tendsto (fun ε => stack m ε v (t + 1)) (𝓝[>] 0) (𝓝 (spin (v t))) := by
  have h : ∀ t ≤ m, ∃ a, Tendsto (fun ε => stack m ε v t) (𝓝[>] 0) (𝓝 a) ∧
      ∀ s, t = s + 1 → a = spin (v s) := by
    intro t
    induction t with
    | zero => exact fun _ => ⟨1, tendsto_const_nhds, by simp⟩
    | succ t ih =>
      intro ht
      obtain ⟨a, ha, -⟩ := ih (by omega)
      refine ⟨spin (v t), ?_, fun s hs => by rw [Nat.succ_injective hs]⟩
      have h0 : Tendsto (fun ε : ℝ => ε) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
      have := (tendsto_const_nhds (x := spin (v t))).add (h0.mul ha)
      simp only [zero_mul, add_zero] at this
      refine this.congr fun ε => ?_
      rw [stack, ite_eq_left (by omega)]
  intro t ht
  obtain ⟨a, ha, h'⟩ := h (t + 1) ht
  rwa [h' t rfl] at ha

/-- Popping the right spins restores the stack. -/
lemma stack_pop (hε : 0 < ε) (v : ℕ → Fin 2) : ∀ j ≤ m, (∀ i < j, v (m + i) = v (m - 1 - i)) →
    stack m ε v (m + j) = stack m ε v (m - j)
  | 0, _, _ => rfl
  | j + 1, hj, h => by
    rw [← add_assoc, stack, ite_eq_right (by omega),
      stack_pop hε v j (by omega) fun i hi => h i (by omega), h j (by omega),
      show m - j = m - 1 - j + 1 by omega, stack, ite_eq_left (by omega),
      show m - (j + 1) = m - 1 - j by omega]
    field_simp
    ring

/-- The first `m` spins are uniform in the limit. -/
lemma tendsto_stackProb_push (v : ℕ → Fin 2) {t : ℕ} (ht : t < m) :
    Tendsto (fun ε => stackProb m ε v t) (𝓝[>] 0) (𝓝 (1 / 2)) := by
  obtain ⟨a, ha⟩ : ∃ a, Tendsto (fun ε => stack m ε v t) (𝓝[>] 0) (𝓝 a) := by
    rcases t with - | t
    · exact ⟨1, tendsto_const_nhds⟩
    · exact ⟨_, tendsto_stack_push v t (by omega)⟩
  have h0 : Tendsto (fun ε : ℝ => ε) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
  have hw : ∀ σ, Tendsto (fun ε => stackWeight m ε t (stack m ε v t) σ) (𝓝[>] 0) (𝓝 1) :=
      fun σ => by
    have := ((tendsto_const_nhds (x := (1 : ℝ))).add (h0.pow 4)).add
      ((h0.pow 4).mul (((tendsto_const_nhds (x := spin σ)).add (h0.mul ha)).pow 2))
    simpa [stackWeight, ht] using this
  have := (hw (v t)).div (tendsto_finsetSum Finset.univ fun σ _ => hw σ) (by simp)
  simpa [stackProb, Pi.div_def] using this

/-- After the right spins, the next one is determined in the limit. -/
lemma tendsto_stackProb_pop (v : ℕ → Fin 2) {j : ℕ} (hj : j < m)
    (h : ∀ i < j, v (m + i) = v (m - 1 - i)) :
    Tendsto (fun ε => stackProb m ε v (m + j)) (𝓝[>] 0)
      (𝓝 (if v (m + j) = v (m - 1 - j) then 1 else 0)) := by
  have ha : Tendsto (fun ε => stack m ε v (m + j)) (𝓝[>] 0) (𝓝 (spin (v (m - 1 - j)))) := by
    refine (tendsto_stack_push (m := m) v (m - 1 - j) (by omega)).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with ε hε
    rw [stack_pop (m := m) hε v j hj.le h, show m - j = m - 1 - j + 1 by omega]
  have h0 : Tendsto (fun ε : ℝ => ε) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
  have hw : ∀ σ, Tendsto (fun ε => stackWeight m ε (m + j) (stack m ε v (m + j)) σ) (𝓝[>] 0)
      (𝓝 (if σ = v (m - 1 - j) then 1 else 0)) := fun σ => by
    have := ((h0.pow 4).add ((h0.pow 2).mul ((ha.sub_const (spin σ)).pow 2))).add
      (((tendsto_const_nhds (x := 1 - spin σ)).add (ha.const_mul (2 * spin σ - 1))).pow 2)
    have e : (0 : ℝ) ^ 4 + 0 ^ 2 * (spin (v (m - 1 - j)) - spin σ) ^ 2 +
        (1 - spin σ + (2 * spin σ - 1) * spin (v (m - 1 - j))) ^ 2 =
          if σ = v (m - 1 - j) then 1 else 0 := by
      generalize v (m - 1 - j) = τ
      fin_cases σ <;> fin_cases τ <;> norm_num [spin]
    rw [e] at this
    simpa [stackWeight] using this
  have := (hw (v (m + j))).div (tendsto_finsetSum Finset.univ fun σ _ => hw σ) (by simp)
  simpa [stackProb, Pi.div_def] using this

/-- The limit of the wave functions: the second half is the reverse of the first one. -/
noncomputable def mirrorState (m : ℕ) (v : ℕ → Fin 2) : ℝ :=
  if ∀ j < m, v (m + j) = v (m - 1 - j) then √(1 / 2) ^ m else 0

lemma tendsto_prod_stackProb (m : ℕ) (v : ℕ → Fin 2) :
    Tendsto (fun ε => ∏ t ∈ Finset.range (2 * m), √(stackProb m ε v t)) (𝓝[>] 0)
      (𝓝 (mirrorState m v)) := by
  unfold mirrorState
  split_ifs with h
  · have h1 : Tendsto (fun ε => ∏ t ∈ Finset.range m, √(stackProb m ε v t)) (𝓝[>] 0)
        (𝓝 (∏ _t ∈ Finset.range m, √(1 / 2))) := tendsto_finsetProd _ fun t ht =>
      (tendsto_stackProb_push v (Finset.mem_range.1 ht)).sqrt
    have h2 : Tendsto (fun ε => ∏ j ∈ Finset.range m, √(stackProb m ε v (m + j))) (𝓝[>] 0)
        (𝓝 (∏ _j ∈ Finset.range m, 1)) := tendsto_finsetProd _ fun j hj => by
      have hj' := Finset.mem_range.1 hj
      have := (tendsto_stackProb_pop v hj' fun i hi => h i (hi.trans hj')).sqrt
      rwa [ite_eq_left (h j hj'), Real.sqrt_one] at this
    simpa [two_mul, Finset.prod_range_add] using h1.mul h2
  · push Not at h
    classical
    let j := Nat.find h
    obtain ⟨hj, hne⟩ := Nat.find_spec h
    have hlt : ∀ i < j, v (m + i) = v (m - 1 - i) := fun i hi => by
      have := Nat.find_min h hi
      push Not at this
      exact this (hi.trans hj)
    have h1 := (tendsto_stackProb_pop v hj hlt).sqrt
    rw [ite_eq_right hne, Real.sqrt_zero] at h1
    refine squeeze_zero' (Eventually.of_forall fun ε => Finset.prod_nonneg fun _ _ =>
      Real.sqrt_nonneg _) ?_ h1
    filter_upwards [self_mem_nhdsWithin] with ε hε
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_range.2 (show m + j < 2 * m by omega))]
    exact mul_le_of_le_one_right (Real.sqrt_nonneg _) (Finset.prod_le_one₀
      (fun _ _ => Real.sqrt_nonneg _) fun t _ => Real.sqrt_le_one.2 (stackProb_le_one hε v t))

/-- The first half of the limit state is maximally mixed. -/
lemma mirrorState_reducedDensity (m : ℕ) :
    reducedDensity (fun v : Fin (2 * m) → Fin 2 => (mirrorState m (extend v) : ℂ)) m =
      (((1 / 2 : ℝ) ^ m : ℝ) : ℂ) • 1 := by
  let rev : ({t : Fin (2 * m) // (t : ℕ) < m} → Fin 2) →
      {t : Fin (2 * m) // ¬ (t : ℕ) < m} → Fin 2 :=
    fun a t => a ⟨⟨2 * m - 1 - t.1, by omega⟩, by have := t.2; simp only; omega⟩
  have hψ : ∀ a b, mirrorState m (extend ((Equiv.piEquivPiSubtypeProd
      (fun t : Fin (2 * m) => (t : ℕ) < m) fun _ => Fin 2).symm (a, b))) =
        if b = rev a then √(1 / 2) ^ m else 0 := fun a b => by
    unfold mirrorState
    refine if_congr ⟨fun h => funext fun t => ?_, fun h j hj => ?_⟩ rfl rfl
    · have ht := t.2
      have ht' := t.1.2
      have := h (t.1 - m) (by omega)
      rw [extend, dite_eq_left (by omega), extend, dite_eq_left (by omega)] at this
      simp only [Equiv.piEquivPiSubtypeProd_symm_apply] at this
      rw [dite_eq_right (by omega), dite_eq_left (by omega)] at this
      convert this using 2
      · exact Subtype.ext (Fin.ext (by simp only; omega))
      · exact Subtype.ext (Fin.ext (by simp only; omega))
    · subst h
      rw [extend, dite_eq_left (by omega), extend, dite_eq_left (by omega)]
      simp only [Equiv.piEquivPiSubtypeProd_symm_apply]
      rw [dite_eq_right (by omega), dite_eq_left (by omega)]
      exact congrArg a (Subtype.ext (Fin.ext (by simp only; omega)))
  have hrev : rev.Injective := fun a a' h => funext fun t => by
    have ht := t.2
    have := congrFun h ⟨⟨2 * m - 1 - t.1, by omega⟩, by simp only; omega⟩
    simp only [rev] at this
    convert this using 2 <;> exact Subtype.ext (Fin.ext (by simp only; omega))
  ext a a'
  have h2 : √(1 / 2 : ℝ) ^ m * √(1 / 2) ^ m = (1 / 2) ^ m := by
    rw [← mul_pow, Real.mul_self_sqrt (by norm_num)]
  simp only [reducedDensity, hψ, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
  rw [Finset.sum_eq_single (rev a) (fun b _ hb => by simp [hb]) (by simp)]
  by_cases h : a = a'
  · subst h
    rw [ite_eq_left rfl, ite_eq_left rfl, mul_one, ← h2]
    simp
  · simp [h, hrev.ne h]

lemma mirrorState_entropy (m : ℕ) :
    (reducedDensity (fun v : Fin (2 * m) → Fin 2 => (mirrorState m (extend v) : ℂ)) m).trace = 1 ∧
      QuantumSSA.traceEntropy (reducedDensity (fun v : Fin (2 * m) → Fin 2 =>
        (mirrorState m (extend v) : ℂ)) m) = m * Real.log 2 := by
  have htr : (reducedDensity (fun v : Fin (2 * m) → Fin 2 => (mirrorState m (extend v) : ℂ))
      m).trace = 1 := by
    have h : Fintype.card {t : Fin (2 * m) // (t : ℕ) < m} = m := by
      rw [Fintype.card_subtype, Fin.card_filter_val_lt, min_eq_right (by omega)]
    rw [mirrorState_reducedDensity, Matrix.trace_smul, Matrix.trace_one, Fintype.card_fun, h,
      Fintype.card_fin, smul_eq_mul]
    push_cast
    rw [← mul_pow]
    norm_num
  refine ⟨htr, ?_⟩
  rw [traceEntropy_of_sq (reducedDensity_posSemidef _ _).isHermitian (c := (1 / 2) ^ m) ?_ htr,
    Real.log_pow, one_div, Real.log_inv]
  · ring
  · rw [mirrorState_reducedDensity]
    simp

/-! ### The theorems -/

/-- **1D MPS-RNNs with volume-law entanglement.** For every `m` there are 1D MPS-RNNs on `2 m` spins
with memories in `ℂ³`, without vector term and with all weights equal to `1`, for which the entropy
of the first half is as close to `m log 2` as desired. The memories may be normalized or not. -/
theorem oneRow_volumeLaw {n m : ℕ} (hn : n = 2 * m) {N : (Fin 2 → Fin 3 → ℂ) → ℝ}
    (hN : ∀ g ≠ 0, N g ≠ 0) {δ : ℝ} (hδ : 0 < δ) : ∃ net : TensorRNN n (Fin 3),
      net.T = 0 ∧ net.My = 0 ∧ net.bias = 0 ∧ net.η = 1 ∧
        let ρ := reducedDensity (fun v : Fin n → Fin 2 => net.amplitude N n (extend v)) m
        ρ.IsHermitian ∧ ρ.trace = 1 ∧ m * Real.log 2 - δ < QuantumSSA.traceEntropy ρ := by
  subst hn
  let ψ : Set.Ioi (0 : ℝ) → (Fin (2 * m) → Fin 2) → ℂ := fun ε v =>
    ((∏ t ∈ Finset.range (2 * m), √(stackProb m ε (extend v) t) : ℝ) : ℂ)
  have hψ : ∀ ε : Set.Ioi (0 : ℝ), (fun v : Fin (2 * m) → Fin 2 =>
      (stackNet (2 * m) m ε).amplitude N (2 * m) (extend v)) = ψ ε := fun ε =>
    funext fun v => stackNet_amplitude ε.2 hN _
  have htr : ∀ ε, (reducedDensity (ψ ε) m).trace = 1 := fun ε => by
    rw [reducedDensity_trace, ← Complex.ofReal_one, ← sum_prod_stackProb (m := m) ε.2 (2 * m)]
    congr 1
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [Complex.norm_real, Real.norm_eq_abs, sq_abs, ← Finset.prod_pow]
    exact Finset.prod_congr rfl fun t _ => Real.sq_sqrt (stackProb_nonneg ε.2 _ _)
  have hlim : ∀ v, Tendsto (fun ε => ψ ε v) (comap Subtype.val (𝓝[>] 0))
      (𝓝 (mirrorState m (extend v) : ℂ)) := fun v =>
    (Complex.continuous_ofReal.tendsto _).comp
      ((tendsto_prod_stackProb m (extend v)).comp tendsto_comap)
  have h := tendsto_traceEntropy (fun ε => reducedDensity_posSemidef (ψ ε) m) htr
    (reducedDensity_posSemidef _ m) (mirrorState_entropy m).1 fun a a' =>
      tendsto_finsetSum _ fun b _ => (hlim _).mul (hlim _).star
  rw [(mirrorState_entropy m).2] at h
  have : (comap (Subtype.val : Set.Ioi (0 : ℝ) → ℝ) (𝓝[>] 0)).NeBot := by
    refine (inferInstance : (𝓝[>] (0 : ℝ)).NeBot).comap_of_range_mem ?_
    rw [Subtype.range_val]
    exact self_mem_nhdsWithin
  obtain ⟨ε, hε⟩ := (h.eventually (lt_mem_nhds (sub_lt_self _ hδ))).exists
  refine ⟨stackNet (2 * m) m ε, rfl, rfl, rfl, rfl, ?_⟩
  rw [hψ ε]
  exact ⟨(reducedDensity_posSemidef _ _).isHermitian, htr ε, hε⟩

/-- **2D MPS-RNNs with volume-law entanglement.** On the `L × L` lattice with `L` even there are 2D
MPS-RNNs with memories in `ℂ³` for which the entropy of the first `L / 2` rows is as close to
`(L² / 2) log 2` as desired. The memories may be normalized or not. Wu, Rossi, Vicentini, and Carleo
(2023) state that the entropy is `O(log L)` for fixed `χ`. -/
theorem twoDim_volumeLaw {L : ℕ} (hL : 0 < L) (hL2 : Even L) {N : (Fin 2 → Fin 3 → ℂ) → ℝ}
    (hN : ∀ g ≠ 0, N g ≠ 0) {δ : ℝ} (hδ : 0 < δ) :
    ∃ net : TensorRNN L (Fin 3), net.T = 0 ∧ net.bias = 0 ∧ net.η = 1 ∧
      let ρ := reducedDensity (fun v : Fin (L * L) → Fin 2 =>
        net.amplitude N (L * L) (extend v)) (L * (L / 2))
      ρ.IsHermitian ∧ ρ.trace = 1 ∧
        (L ^ 2 / 2 : ℝ) * Real.log 2 - δ < QuantumSSA.traceEntropy ρ := by
  obtain ⟨r, rfl⟩ := hL2
  have hr : (r + r) / 2 = r := by omega
  obtain ⟨net, -, -, hb, hη, hρ⟩ := oneRow_volumeLaw (n := (r + r) * (r + r)) (m := (r + r) * r)
    (by ring) hN hδ
  obtain ⟨net', hT, hb', hη', hamp⟩ := net.exists_snake_of_oneRow hL N
  refine ⟨net', hT, hb'.trans hb, hη'.trans hη, ?_⟩
  rw [hr]
  simp only [hamp]
  refine ⟨hρ.1, hρ.2.1, lt_of_eq_of_lt ?_ hρ.2.2⟩
  push_cast
  ring

end RigorousNN.Autoregressive.TensorRNN
