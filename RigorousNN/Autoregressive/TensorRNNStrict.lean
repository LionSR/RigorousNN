/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TensorRNN

/-!
# The inclusions between MPS-RNNs and tensor-RNNs are strict

Wu, Rossi, Vicentini, and Carleo (2023, `arXiv:2206.12363`, [Wu2023]) state that 1D MPS-RNNs are a
strict subset of 2D MPS-RNNs, and these a strict subset of tensor-RNNs, with memories of the same
dimension. The source gives no proof. `TensorRNNStrictDim` treats memories of every dimension that
are not normalized, and `TensorRNNStrictNormalized` normalized memories. Here are two states on the
`2 × 2` lattice, whose sites in the snake ordering are `0, 1, 2, 3`, for memories in `ℂ`.

* `TensorRNN.exists_twoDim_ne_oneRow`: the state in which the second row repeats the first one is a
  2D MPS-RNN and not a 1D MPS-RNN.
* `TensorRNN.exists_tensorRNN_ne_twoDim`: the state with `v₂ = v₁` and `v₃ = v₀ v₁` is a tensor-RNN
  and not a 2D MPS-RNN.

The update of a memory in `ℂ` is an affine function, which vanishes at one point or everywhere. So
the condition `v₂ = v₁` forces the memory of site `1` to forget `v₀` (`eq_of_copy`). A 1D MPS-RNN
then cannot recover `v₀`. In a 2D MPS-RNN site `3` reads an affine function of a number that depends
on `v₁` and a number that depends on `v₀`, and such a function cannot vanish at exactly three of the
four pairs.
-/

open scoped BigOperators

namespace RigorousNN.Autoregressive.TensorRNN

variable {L : ℕ}

/-- The update at step `t` depends only on the earlier spins. -/
lemma raw_congr {ι : Type*} [Fintype ι] (net : TensorRNN L ι) (N : (Fin 2 → ι → ℂ) → ℝ)
    {v v' : ℕ → Fin 2} (t : ℕ) (h : ∀ j < t, v j = v' j) : net.raw N v t = net.raw N v' t := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  have hm : ∀ j < t, net.memory N v j = net.memory N v' j := fun j hj => by
    rw [memory_eq, memory_eq, ih j hj fun i hi => h i (hi.trans hj), h j hj]
  have hl : net.left N v t = net.left N v' t := by
    unfold left
    split_ifs with h1 h2
    · rfl
    · rfl
    · exact hm _ (Nat.sub_lt (Nat.pos_of_ne_zero fun h0 => h1 (by simp [h0])) one_pos)
  have hu : net.up N v t = net.up N v' t := by
    unfold up
    split_ifs with h1
    · exact hm _ (by omega)
    · rfl
  funext σ
  rw [raw, raw, hl, hu]

/-- With memories in `ℂ` the zeros of the wave function are the zeros of the updates. -/
lemma amplitude_eq_zero_iff (net : TensorRNN L (Fin 1)) (N : (Fin 2 → Fin 1 → ℂ) → ℝ) (n : ℕ)
    (v : ℕ → Fin 2) : net.amplitude N n v = 0 ↔
      ∃ t < n, net.η t 0 = 0 ∨ net.raw N v t (v t) 0 = 0 := by
  rw [amplitude, Finset.prod_eq_zero_iff]
  simp only [Finset.mem_range]
  refine exists_congr fun t => and_congr_right fun _ => ?_
  rw [mul_eq_zero, or_iff_left (Complex.exp_ne_zero _), Complex.ofReal_eq_zero]
  simp only [weight, Fin.sum_univ_one, ← Finset.mul_sum]
  by_cases hη : net.η t 0 = 0
  · simp [hη]
  · rw [mul_div_mul_left _ _ hη, Real.sqrt_eq_zero (by positivity), div_eq_zero_iff]
    simp only [hη, false_or]
    constructor
    · rintro (h | h)
      · simpa using h
      · have := (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => by positivity).1 h (v t)
          (Finset.mem_univ _)
        simpa using this
    · intro h
      simp [h]

/-- Let `x a b` be the memory of site `1`, and let the updates of sites `2` and `3` be affine
functions of the memory before. If site `2` must copy `b` and site `3` has one possible spin
`φ a b`, then `x a b` does not depend on `a`. -/
lemma eq_of_copy {x : Fin 2 → Fin 2 → ℂ} {g k α : Fin 2 → ℂ} {β : Fin 2 → Fin 2 → ℂ}
    {M : ℂ → Fin 2 → ℂ} {φ : Fin 2 → Fin 2 → Fin 2} (h2 : ∀ a b, g b * x a b + k b ≠ 0)
    (h3 : ∀ a b, α (φ a b) * M (x a b) b + β a (φ a b) ≠ 0)
    (h : ∀ a b c d, ¬ (c = b ∧ d = φ a b) →
      g c * x a b + k c = 0 ∨ α d * M (x a b) c + β a d = 0)
    (hα : ∀ d, α d ≠ 0) (b : Fin 2) : x 0 b = x 1 b := by
  obtain ⟨c, hc⟩ : ∃ c : Fin 2, c ≠ b := exists_ne b
  have h0 : ∀ a, g c * x a b + k c = 0 := fun a => by
    by_contra hne
    have hz : ∀ d, α d * M (x a b) c + β a d = 0 := fun d =>
      (h a b c d fun h' => hc h'.1).resolve_left hne
    obtain ⟨d, hd⟩ : ∃ d, d ≠ φ a b := exists_ne _
    have h1 := (h a b b d fun h' => hd h'.2).resolve_left (h2 a b)
    have : M (x a b) c = M (x a b) b := mul_left_cancel₀ (hα d) (by linear_combination hz d - h1)
    exact h3 a b (this ▸ hz (φ a b))
  have hg : g c ≠ 0 := fun hg => by
    have := h0 0
    have h' := h2 0 c
    rw [hg, zero_mul, zero_add] at this h'
    exact h' this
  exact mul_left_cancel₀ hg (by linear_combination h0 0 - h0 1)

/-- A state on four spins that is `1 / 2` if the third spin copies the second one and the last spin
is `φ v₀ v₁`, and `0` otherwise. -/
noncomputable def copyState (φ : Fin 2 → Fin 2 → Fin 2) (v : Fin 4 → Fin 2) : ℂ :=
  if v 2 = v 1 ∧ v 3 = φ (v 0) (v 1) then 1 / 2 else 0

/-- What it means for the updates that the wave function is `copyState φ`. -/
lemma raw_of_copyState (net : TensorRNN L (Fin 1)) (N : (Fin 2 → Fin 1 → ℂ) → ℝ)
    {φ : Fin 2 → Fin 2 → Fin 2} (h : ∀ v, net.amplitude N 4 (extend v) = copyState φ v)
    (a b : Fin 2) : net.raw N (extend ![a, b, b, 0]) 2 b 0 ≠ 0 ∧
      net.raw N (extend ![a, b, b, 0]) 3 (φ a b) 0 ≠ 0 ∧
        ∀ c d, ¬ (c = b ∧ d = φ a b) → net.raw N (extend ![a, b, b, 0]) 2 c 0 = 0 ∨
          net.raw N (extend ![a, b, c, 0]) 3 d 0 = 0 := by
  have e : ∀ a b c d : Fin 2, extend ![a, b, c, d] 0 = a ∧ extend ![a, b, c, d] 1 = b ∧
      extend ![a, b, c, d] 2 = c ∧ extend ![a, b, c, d] 3 = d := fun a b c d => by simp [extend]
  have hz : ∀ c d, (∃ t < 4, net.η t 0 = 0 ∨ net.raw N (extend ![a, b, c, d]) t
      (extend ![a, b, c, d] t) 0 = 0) ↔ ¬ (c = b ∧ d = φ a b) := fun c d => by
    rw [← amplitude_eq_zero_iff, h, copyState]
    simp
  have hr : ∀ c d t, t < 4 → (∀ j < t, extend ![a, b, c, d] j = extend ![a, b, b, φ a b] j) →
      net.raw N (extend ![a, b, c, d]) t = net.raw N (extend ![a, b, b, φ a b]) t :=
    fun c d t _ hj => raw_congr net N t hj
  have hne := (hz b (φ a b)).not.2 (by simp)
  push Not at hne
  have r2 : ∀ c d, net.raw N (extend ![a, b, c, d]) 2 = net.raw N (extend ![a, b, b, 0]) 2 :=
    fun c d => raw_congr net N 2 fun j hj => by
      interval_cases j <;> simp [e]
  have r3 : ∀ c d, net.raw N (extend ![a, b, c, d]) 3 = net.raw N (extend ![a, b, c, 0]) 3 :=
    fun c d => raw_congr net N 3 fun j hj => by
      interval_cases j <;> simp [e]
  refine ⟨?_, ?_, fun c d hcd => ?_⟩
  · have := (hne 2 (by norm_num)).2
    rwa [r2, (e _ _ _ _).2.2.1] at this
  · have := (hne 3 (by norm_num)).2
    rwa [r3, (e _ _ _ _).2.2.2] at this
  · obtain ⟨t, ht, h1⟩ := (hz c d).2 hcd
    have h2 := h1.resolve_left (hne t ht).1
    interval_cases t
    · refine absurd h2 ?_
      have := (hne 0 (by norm_num)).2
      rwa [hr c d 0 (by norm_num) (by simp), (e _ _ _ _).1, ← (e a b b (φ a b)).1]
    · refine absurd h2 ?_
      have := (hne 1 (by norm_num)).2
      rwa [hr c d 1 (by norm_num) (fun j hj => by interval_cases j; simp [e]), (e _ _ _ _).2.1,
        ← (e a b b (φ a b)).2.1]
    · rw [r2, (e _ _ _ _).2.2.1] at h2
      exact .inl h2
    · rw [r3, (e _ _ _ _).2.2.2] at h2
      exact .inr h2

/-- The update for memories in `ℂ` without the tensor term. -/
lemma raw_fin_one (net : TensorRNN L (Fin 1)) (N : (Fin 2 → Fin 1 → ℂ) → ℝ) (v : ℕ → Fin 2) (t : ℕ)
    (hT : net.T = 0 ∨ net.up N v t = 0) (σ : Fin 2) :
    net.raw N v t σ 0 = net.Mx t σ 0 0 * net.left N v t 0 + net.My t σ 0 0 * net.up N v t 0 +
      net.bias t σ 0 := by
  rcases hT with h | h <;> simp [raw, update, h, Matrix.mulVec, dotProduct]

/-- **The state in which the second row repeats the first one is not a 1D MPS-RNN** with memories in
`ℂ`, with any normalization of the memories. -/
theorem oneRow_ne_copyState (net : TensorRNN 4 (Fin 1)) (N : (Fin 2 → Fin 1 → ℂ) → ℝ) :
    ∃ v, net.amplitude N 4 (extend v) ≠ copyState (fun a _ => a) v := by
  by_contra! h
  have hraw := raw_of_copyState net N h
  have hup : ∀ v, ∀ t < 4, net.up N v t = 0 := fun v t ht => by
    rw [up, ite_eq_right (by omega)]
  have hleft : ∀ v t, 0 < t → t < 4 → net.left N v t = net.memory N v (t - 1) := fun v t h0 ht => by
    rw [left, Nat.mod_eq_of_lt ht, ite_eq_right h0.ne']
  let x : Fin 2 → Fin 2 → ℂ := fun a b => net.memory N (extend ![a, b, b, 0]) 1 0
  let M : ℂ → Fin 2 → ℂ := fun y c => (net.Mx 2 c 0 0 * y + net.bias 2 c 0) /
    N fun σ _ => net.Mx 2 σ 0 0 * y + net.bias 2 σ 0
  have e2 : ∀ a b c, net.raw N (extend ![a, b, b, 0]) 2 c 0 =
      net.Mx 2 c 0 0 * x a b + net.bias 2 c 0 := fun a b c => by
    rw [raw_fin_one _ _ _ _ (.inr (hup _ 2 (by norm_num))), hup _ 2 (by norm_num),
      hleft _ 2 (by norm_num) (by norm_num)]
    simp [x]
  have e3 : ∀ a b c d, net.raw N (extend ![a, b, c, 0]) 3 d 0 =
      net.Mx 3 d 0 0 * M (x a b) c + net.bias 3 d 0 := fun a b c d => by
    have h2 : net.raw N (extend ![a, b, c, 0]) 2 =
        fun σ _ => net.Mx 2 σ 0 0 * x a b + net.bias 2 σ 0 := by
      rw [raw_congr net N 2 (v' := extend ![a, b, b, 0]) fun j hj => by
        interval_cases j <;> simp [extend]]
      funext σ s
      rw [Subsingleton.elim s 0, e2]
    rw [raw_fin_one _ _ _ _ (.inr (hup _ 3 (by norm_num))), hup _ 3 (by norm_num),
      hleft _ 3 (by norm_num) (by norm_num), memory_eq, h2]
    simp [M, extend]
  simp only [e2, e3] at hraw
  have hd : ∀ a b, ∀ d ≠ a, net.Mx 3 d 0 0 * M (x a b) b + net.bias 3 d 0 = 0 := fun a b d hd =>
    ((hraw a b).2.2 b d (by simp [hd])).resolve_left (hraw a b).1
  have hα : ∀ d, net.Mx 3 d 0 0 ≠ 0 := fun d h0 => by
    obtain ⟨a, ha⟩ : ∃ a : Fin 2, a ≠ d := exists_ne d
    have h1 := hd a 0 d ha.symm
    have h2 := (hraw d 0).2.1
    rw [h0, zero_mul, zero_add] at h1 h2
    exact h2 h1
  have hx := eq_of_copy (x := x) (β := fun _ d => net.bias 3 d 0) (φ := fun a _ => a)
    (fun a b => (hraw a b).1) (fun a b => (hraw a b).2.1) (fun a b => (hraw a b).2.2) hα 0
  have h1 := hd 1 0 0 (by simp)
  rw [← hx] at h1
  exact (hraw 0 0).2.1 h1

/-- **The state with `v₂ = v₁` and `v₃ = v₀ v₁` is not a 2D MPS-RNN** with memories in `ℂ` on the
`2 × 2` lattice, with any normalization of the memories. -/
theorem twoDim_ne_copyState (net : TensorRNN 2 (Fin 1)) (hT : net.T = 0)
    (N : (Fin 2 → Fin 1 → ℂ) → ℝ) :
    ∃ v, net.amplitude N 4 (extend v) ≠ copyState (fun a b => a * b) v := by
  by_contra! h
  have hraw := raw_of_copyState net N h
  let x : Fin 2 → Fin 2 → ℂ := fun a b => net.memory N (extend ![a, b, b, 0]) 1 0
  let q : Fin 2 → ℂ := fun a => net.memory N (extend ![a, 0, 0, 0]) 0 0
  let M : ℂ → Fin 2 → ℂ := fun y c => (net.My 2 c 0 0 * y + net.bias 2 c 0) /
    N fun σ _ => net.My 2 σ 0 0 * y + net.bias 2 σ 0
  have e2 : ∀ a b c, net.raw N (extend ![a, b, b, 0]) 2 c 0 =
      net.My 2 c 0 0 * x a b + net.bias 2 c 0 := fun a b c => by
    rw [raw_fin_one _ _ _ _ (.inl hT)]
    simp [left, up, x]
  have hq : ∀ a b c, net.memory N (extend ![a, b, c, 0]) 0 0 = q a := fun a b c => by
    simp only [q, memory_eq]
    rw [raw_congr net N 0 (v' := extend ![a, 0, 0, 0]) (by simp)]
    simp [extend]
  have e3 : ∀ a b c d, net.raw N (extend ![a, b, c, 0]) 3 d 0 =
      net.Mx 3 d 0 0 * M (x a b) c + (net.My 3 d 0 0 * q a + net.bias 3 d 0) := fun a b c d => by
    have h2 : net.raw N (extend ![a, b, c, 0]) 2 =
        fun σ _ => net.My 2 σ 0 0 * x a b + net.bias 2 σ 0 := by
      rw [raw_congr net N 2 (v' := extend ![a, b, b, 0]) fun j hj => by
        interval_cases j <;> simp [extend]]
      funext σ s
      rw [Subsingleton.elim s 0, e2]
    have hl : net.left N (extend ![a, b, c, 0]) 3 0 = M (x a b) c := by
      simp only [left, Nat.reduceMod, one_ne_zero, ite_false, Nat.reduceSub, memory_eq, h2]
      simp [M, extend]
    have hu : net.up N (extend ![a, b, c, 0]) 3 0 = q a := by
      rw [← hq a b c]
      simp [up]
    rw [raw_fin_one _ _ _ _ (.inl hT), hl, hu, add_assoc]
  simp only [e2, e3] at hraw
  have hd : ∀ a b, ∀ d ≠ a * b, net.Mx 3 d 0 0 * M (x a b) b +
      (net.My 3 d 0 0 * q a + net.bias 3 d 0) = 0 := fun a b d hd =>
    ((hraw a b).2.2 b d (by simp [hd])).resolve_left (hraw a b).1
  have hα : ∀ d, net.Mx 3 d 0 0 ≠ 0 := fun d h0 => by
    -- For `a = 1` the last spin is `b`.
    obtain ⟨b, hb⟩ : ∃ b : Fin 2, b ≠ d := exists_ne d
    have h1 := hd 1 b d (by rw [one_mul]; exact hb.symm)
    have h2 := (hraw 1 d).2.1
    rw [one_mul] at h2
    rw [h0, zero_mul, zero_add] at h1 h2
    exact h2 h1
  have hx := eq_of_copy (x := x) (β := fun a d => net.My 3 d 0 0 * q a + net.bias 3 d 0)
    (φ := fun a b => a * b) (fun a b => (hraw a b).1) (fun a b => (hraw a b).2.1)
    (fun a b => (hraw a b).2.2) hα
  have h00 := hd 0 0 1 (by simp)
  have h01 := hd 0 1 1 (by simp)
  have h10 := hd 1 0 1 (by simp)
  have h11 := (hraw 1 1).2.1
  rw [hx] at h00 h01
  exact h11 (by simp only [mul_one]; linear_combination h01 + h10 - h00)

/-! ### The networks -/

/-- `1` for the spin `0` and `-1` for the spin `1`. -/
def sgn (σ : Fin 2) : ℝ := if σ = 0 then 1 else -1

/-- The networks for the two states. The first row stores its spins, and site `2` copies the spin of
site `1` from the memory above. Site `3` has the coefficients `T`, `Mx`, `My`, `v`. -/
noncomputable def copyNet (T Mx My v : Fin 2 → ℝ) : TensorRNN 2 (Fin 1) where
  T t σ _ _ _ := if t = 3 then T σ else 0
  Mx t σ _ _ := if t = 3 then Mx σ else 0
  My t σ _ _ := if t = 3 then My σ else √(1 / 2)
  bias t σ _ := if t < 2 then √(1 / 2) * sgn σ else if t = 2 then sgn σ / 2 else v σ
  η _ _ := 1
  w := 0
  c _ _ := 1

/-- The wave function of `copyNet` if site `3` has one possible spin. -/
lemma copyNet_amplitude {T Mx My v : Fin 2 → ℝ} {φ : Fin 2 → Fin 2 → Fin 2}
    (h : ∀ a b d, T d * sgn b * (√(1 / 2) * sgn a) + Mx d * sgn b + My d * (√(1 / 2) * sgn a) +
      v d = if d = φ a b then 1 else 0)
    {N : (Fin 2 → Fin 1 → ℂ) → ℝ} (hN : ∀ g, ∑ σ, ∑ s, ‖g σ s‖ ^ 2 = 1 → N g = 1)
    (u : Fin 4 → Fin 2) : (copyNet T Mx My v).amplitude N 4 (extend u) = copyState φ u := by
  set net := copyNet T Mx My v with hnet
  have hs : √(1 / 2 : ℝ) * √(1 / 2) = 1 / 2 := Real.mul_self_sqrt (by norm_num)
  have hs' : ((√(1 / 2 : ℝ) : ℝ) : ℂ) * (√(1 / 2 : ℝ) : ℝ) = 1 / 2 := by
    rw [← Complex.ofReal_mul, hs]; norm_num
  have hsg : ∀ σ, ‖((√(1 / 2) * sgn σ : ℝ) : ℂ)‖ ^ 2 = 1 / 2 := fun σ => by
    rw [Complex.norm_real, Real.norm_eq_abs, sq_abs, mul_pow, Real.sq_sqrt (by norm_num)]
    unfold sgn; split_ifs <;> norm_num
  have e : ∀ t : Fin 4, extend u t = u t := extend_val u
  have r01 : ∀ t < 2, ∀ σ, net.raw N (extend u) t σ 0 = ((√(1 / 2) * sgn σ : ℝ) : ℂ) :=
      fun t ht σ => by
    have hup : net.up N (extend u) t = 0 := by rw [up, ite_eq_right (by omega)]
    rw [raw_fin_one _ _ _ _ (.inr hup), hup]
    simp [hnet, copyNet, show t ≤ 1 by omega, show t ≠ 3 by omega]
  have n01 : ∀ t < 2, N (net.raw N (extend u) t) = 1 := fun t ht => hN _ <| by
    simp only [Fin.sum_univ_one, r01 t ht, hsg]
    norm_num
  have m01 : ∀ t < 2, net.memory N (extend u) t 0 = ((√(1 / 2) * sgn (extend u t) : ℝ) : ℂ) :=
    fun t ht => by simp only [memory_eq, r01 t ht, n01 t ht, Complex.ofReal_one, div_one]
  have r2 : ∀ σ, net.raw N (extend u) 2 σ 0 = if σ = u 1 then (sgn (u 1) : ℂ) else 0 := fun σ => by
    have hu : net.up N (extend u) 2 0 = ((√(1 / 2) * sgn (u 1) : ℝ) : ℂ) := by
      have : net.up N (extend u) 2 0 = net.memory N (extend u) 1 0 := by simp [up]
      rw [this, m01 1 (by norm_num)]
      exact congrArg (fun x => ((√(1 / 2) * sgn x : ℝ) : ℂ)) (e 1)
    have : net.raw N (extend u) 2 σ 0 = ((√(1 / 2) : ℝ) : ℂ) * ((√(1 / 2) * sgn (u 1) : ℝ) : ℂ) +
        (sgn σ / 2 : ℂ) := by
      rw [← hu]
      simp [raw, update, hnet, copyNet, Matrix.mulVec, dotProduct]
    rw [this, Complex.ofReal_mul, ← mul_assoc, hs']
    generalize u 1 = b
    fin_cases σ <;> fin_cases b <;> norm_num [sgn]
  have hsgn : ∀ b, ‖(sgn b : ℂ)‖ ^ 2 = 1 := fun b => by
    unfold sgn; split_ifs <;> simp
  have w2 : ∑ σ, ‖net.raw N (extend u) 2 σ 0‖ ^ 2 = 1 := by
    simp only [r2]
    rw [Finset.sum_eq_single (u 1) (fun σ _ hσ => by simp [hσ]) (by simp), ite_eq_left rfl, hsgn]
  have hp : ∀ t, net.phase N (extend u) t = 1 := fun t => by simp [phase, hnet, copyNet]
  have hη : ∀ t s, net.η t s = 1 := fun _ _ => rfl
  have hw : ∀ t σ, net.weight N (extend u) t σ = ‖net.raw N (extend u) t σ 0‖ ^ 2 := fun t σ => by
    simp [weight, hη]
  have e1 : extend u 1 = u 1 := e 1
  have e2 : extend u 2 = u 2 := e 2
  have e3 : extend u 3 = u 3 := e 3
  simp only [amplitude, Finset.prod_range_succ, Finset.prod_range_zero, hp, hw, one_mul, e2, e3,
    Complex.arg_one, Complex.ofReal_zero, zero_mul, Complex.exp_zero, mul_one, w2,
    r01 0 (by norm_num), r01 1 (by norm_num), hsg, copyState]
  by_cases h1 : u 2 = u 1
  · have n2 : N (net.raw N (extend u) 2) = 1 := hN _ (by simpa using w2)
    have r3 : ∀ σ, net.raw N (extend u) 3 σ 0 = if σ = φ (u 0) (u 1) then 1 else 0 := fun σ => by
      have hl : net.left N (extend u) 3 0 = (sgn (u 1) : ℂ) := by
        have : net.left N (extend u) 3 = net.memory N (extend u) 2 := by simp [left]
        rw [this]
        simp only [memory_eq, n2, r2, e2, h1, ite_true, Complex.ofReal_one, div_one]
      have hu : net.up N (extend u) 3 0 = ((√(1 / 2) * sgn (u 0) : ℝ) : ℂ) := by
        have : net.up N (extend u) 3 0 = net.memory N (extend u) 0 0 := by simp [up]
        rw [this, m01 0 (by norm_num)]
        exact congrArg (fun x => ((√(1 / 2) * sgn x : ℝ) : ℂ)) (e 0)
      have h3 := congrArg Complex.ofReal (h (u 0) (u 1) σ)
      rw [apply_ite Complex.ofReal, Complex.ofReal_one, Complex.ofReal_zero] at h3
      rw [← h3, raw, update]
      simp only [Fin.sum_univ_one, Matrix.mulVec, dotProduct, hl, hu]
      simp [hnet, copyNet]
    have w3 : ∑ σ, ‖net.raw N (extend u) 3 σ 0‖ ^ 2 = 1 := by
      simp only [r3]
      rw [Finset.sum_eq_single (φ (u 0) (u 1)) (fun σ _ hσ => by simp [hσ]) (by simp)]
      simp
    rw [w3, r2, r3, h1, ite_eq_left rfl, hsgn]
    have h4 : √((1 / 2 : ℝ) / ∑ _σ : Fin 2, 1 / 2) = √(1 / 2) := by norm_num
    simp only [h4, hs']
    by_cases h5 : u 3 = φ (u 0) (u 1) <;> simp [h5]
  · rw [r2, ite_eq_right h1]
    simp [h1]

lemma l2Scale_eq_one {g : Fin 2 → Fin 1 → ℂ} (h : ∑ σ, ∑ s, ‖g σ s‖ ^ 2 = 1) : l2Scale g = 1 := by
  rw [l2Scale, h, Real.sqrt_one]

/-- **2D MPS-RNNs are more general than 1D MPS-RNNs.** On four spins there is a state that is a 2D
MPS-RNN on the `2 × 2` lattice with memories in `ℂ`, normalized or not, and that is not a 1D MPS-RNN
with memories in `ℂ`. -/
theorem exists_twoDim_ne_oneRow : ∃ ψ : (Fin 4 → Fin 2) → ℂ,
    (∃ net : TensorRNN 2 (Fin 1), net.T = 0 ∧ (∀ t s, 0 < net.η t s) ∧
      ∀ v, net.amplitude l2Scale 4 (extend v) = ψ v ∧ net.amplitude noScale 4 (extend v) = ψ v) ∧
    ∀ (net : TensorRNN 4 (Fin 1)) (N : (Fin 2 → Fin 1 → ℂ) → ℝ),
      ∃ v, net.amplitude N 4 (extend v) ≠ ψ v := by
  have hs : √(1 / 2 : ℝ) * √(1 / 2) = 1 / 2 := Real.mul_self_sqrt (by norm_num)
  refine ⟨copyState fun a _ => a, ⟨copyNet 0 0 (fun σ => √(1 / 2) * sgn σ) fun _ => 1 / 2, ?_,
    fun _ _ => one_pos, fun v => ⟨copyNet_amplitude ?_ (fun _ => l2Scale_eq_one) v,
      copyNet_amplitude ?_ (fun _ _ => rfl) v⟩⟩, oneRow_ne_copyState⟩
  · ext; simp [copyNet]
  all_goals
    intro a b d
    have e : (0 : Fin 2 → ℝ) d * sgn b * (√(1 / 2) * sgn a) + (0 : Fin 2 → ℝ) d * sgn b +
        √(1 / 2) * sgn d * (√(1 / 2) * sgn a) + 1 / 2 =
          √(1 / 2) * √(1 / 2) * (sgn d * sgn a) + 1 / 2 := by
      rw [Pi.zero_apply]; ring
    rw [e, hs]
    fin_cases a <;> fin_cases d <;> norm_num [sgn]

/-- **Tensor-RNNs are more general than 2D MPS-RNNs.** On the `2 × 2` lattice there is a state that
is a tensor-RNN with memories in `ℂ`, normalized or not, and that is not a 2D MPS-RNN with memories
in `ℂ`. -/
theorem exists_tensorRNN_ne_twoDim : ∃ ψ : (Fin 4 → Fin 2) → ℂ,
    (∃ net : TensorRNN 2 (Fin 1), (∀ t s, 0 < net.η t s) ∧
      ∀ v, net.amplitude l2Scale 4 (extend v) = ψ v ∧ net.amplitude noScale 4 (extend v) = ψ v) ∧
    ∀ net : TensorRNN 2 (Fin 1), net.T = 0 → ∀ N : (Fin 2 → Fin 1 → ℂ) → ℝ,
      ∃ v, net.amplitude N 4 (extend v) ≠ ψ v := by
  have hs : √(1 / 2 : ℝ) * √(1 / 2) = 1 / 2 := Real.mul_self_sqrt (by norm_num)
  refine ⟨copyState fun a b => a * b, ⟨copyNet (fun σ => -(√(1 / 2) * sgn σ / 2))
    (fun σ => sgn σ / 4) (fun σ => √(1 / 2) * sgn σ / 2) fun σ => 1 / 2 + sgn σ / 4,
    fun _ _ => one_pos, fun v => ⟨copyNet_amplitude ?_ (fun _ => l2Scale_eq_one) v,
      copyNet_amplitude ?_ (fun _ _ => rfl) v⟩⟩, fun net hT N => twoDim_ne_copyState net hT N⟩
  all_goals
    intro a b d
    have e : -(√(1 / 2) * sgn d / 2) * sgn b * (√(1 / 2) * sgn a) + sgn d / 4 * sgn b +
        √(1 / 2) * sgn d / 2 * (√(1 / 2) * sgn a) + (1 / 2 + sgn d / 4) =
        √(1 / 2) * √(1 / 2) * (sgn d * sgn a * (1 - sgn b) / 2) + sgn d * sgn b / 4 + 1 / 2 +
          sgn d / 4 := by ring
    rw [e, hs]
    fin_cases a <;> fin_cases b <;> fin_cases d <;> norm_num [sgn]

end RigorousNN.Autoregressive.TensorRNN
