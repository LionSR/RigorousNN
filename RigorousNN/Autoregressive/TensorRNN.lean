/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TensorialRNN
import QICLean.Channel.PartialTrace.PartialTrace

/-!
# Tensor Recurrent Networks on a Lattice

Formalizes the networks of Wu, Rossi, Vicentini, and Carleo (*From tensor-network quantum states to
tensorial recurrent neural networks*, Phys. Rev. Research 5, L032001, 2023, `arXiv:2206.12363`,
[Wu2023]). The sites of a lattice are visited in the snake ordering. Each site has a memory in
`ℂ^ι`, which depends on the memories of the previous site in the row and of the site above by a
bilinear map, two linear maps, and a vector, and which is then normalized (`TensorRNN.memory`). The
memories determine the conditional probabilities and the local phases of the wave function
(`TensorRNN.amplitude`). If the bilinear map is `0`, the network is a 2D MPS-RNN. If there is only
one row, it is a 1D MPS-RNN.

* `TensorRNN.exists_snake_of_oneRow`: a 1D MPS-RNN is a 2D MPS-RNN of the same dimension.
* `TensorRNN.toOneRow_amplitude`: a 2D MPS-RNN of dimension `χ` with rows of length `L` is a 1D
  MPS-RNN of dimension `L χ`, if the memories are not normalized.

`OpenMPSTensorRNN` represents every matrix product state, and `TensorRNNAreaLaw` contains the area
law.
-/

open scoped BigOperators

namespace RigorousNN.Autoregressive

/-- The column of step `t` in the snake ordering of a lattice with rows of length `L`: even rows run
from left to right and odd rows from right to left. The row is `t / L`. -/
def snakeColumn (L t : ℕ) : ℕ := if Even (t / L) then t % L else L - 1 - t % L

lemma snakeColumn_mul_add {L r : ℕ} (y : ℕ) (hr : r < L) :
    snakeColumn L (L * y + r) = if Even y then r else L - 1 - r := by
  rw [snakeColumn, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hr, Nat.mul_add_mod,
    Nat.mod_eq_of_lt hr, add_zero]

lemma snakeColumn_lt {L : ℕ} (hL : 0 < L) (t : ℕ) : snakeColumn L t < L := by
  have := Nat.mod_lt t hL
  unfold snakeColumn
  split_ifs <;> omega

/-- The step `t - 1 - 2 (t % L)` is at the site above that of step `t`. -/
lemma snakeColumn_up {L t : ℕ} (hL : 0 < L) (ht : L ≤ t) :
    snakeColumn L (t - 1 - 2 * (t % L)) = snakeColumn L t := by
  obtain ⟨y, r, hr, rfl⟩ : ∃ y r, r < L ∧ t = L * (y + 1) + r := by
    refine ⟨t / L - 1, t % L, Nat.mod_lt t hL, ?_⟩
    rw [Nat.sub_add_cancel (Nat.div_pos ht hL), Nat.div_add_mod]
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hr, mul_add, mul_one,
    show L * y + L + r - 1 - 2 * r = L * y + (L - 1 - r) by omega, ← Nat.mul_succ,
    snakeColumn_mul_add _ hr, snakeColumn_mul_add _ (by omega)]
  by_cases h : Even y <;> simp [h, Nat.even_add_one]
  omega

/-- The column of step `t` does not occur between the step above and `t`. -/
lemma snakeColumn_ne {L t j : ℕ} (hL : 0 < L) (hj : j < t) (h : L ≤ t → t - 1 - 2 * (t % L) < j) :
    snakeColumn L j ≠ snakeColumn L t := by
  obtain ⟨y, r, hr, rfl⟩ : ∃ y r, r < L ∧ t = L * y + r :=
    ⟨t / L, t % L, Nat.mod_lt t hL, (Nat.div_add_mod t L).symm⟩
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hr] at h
  rw [snakeColumn_mul_add _ hr]
  by_cases h1 : L * y ≤ j
  · obtain ⟨s, rfl⟩ := Nat.exists_eq_add_of_le h1
    rw [snakeColumn_mul_add _ (by omega)]
    split_ifs <;> omega
  · obtain ⟨z, rfl⟩ : ∃ z, y = z + 1 := ⟨y - 1, by
      rcases y with - | y
      · omega
      · omega⟩
    rw [mul_add, mul_one] at h h1 hj
    have h2 := h (by omega)
    obtain ⟨s, rfl⟩ := Nat.exists_eq_add_of_le (show L * z ≤ j by omega)
    rw [snakeColumn_mul_add _ (by omega)]
    by_cases hz : Even z <;> simp [hz, Nat.even_add_one] <;> omega

/-- The parameters of the **tensor-RNN** of Wu, Rossi, Vicentini, and Carleo (2023) for a lattice
with rows of length `L`, with memories in `ℂ^ι`. The sites are numbered by the steps of the snake
ordering. If `T = 0` this is the 2D MPS-RNN. If there is only one row, it is the 1D MPS-RNN. -/
structure TensorRNN (L : ℕ) (ι : Type*) where
  /-- The tensors `T_σ` of the memory update. -/
  T : ℕ → Fin 2 → ι → ι → ι → ℂ
  /-- The matrices for the previous memory in the row. -/
  Mx : ℕ → Fin 2 → Matrix ι ι ℂ
  /-- The matrices for the memory above. -/
  My : ℕ → Fin 2 → Matrix ι ι ℂ
  /-- The vector term of the update. -/
  bias : ℕ → Fin 2 → ι → ℂ
  /-- The weights of the conditional probabilities. -/
  η : ℕ → ι → ℝ
  /-- The linear part of the local phase. -/
  w : ℕ → Fin 2 → ι → ℂ
  /-- The constant part of the local phase. -/
  c : ℕ → Fin 2 → ℂ

namespace TensorRNN

variable {L : ℕ} {ι : Type*} [Fintype ι]

/-- The memory update `T_σ hx hy + Mx_σ hx + My_σ hy + v_σ`. -/
def update (net : TensorRNN L ι) (t : ℕ) (σ : Fin 2) (hx hy : ι → ℂ) : ι → ℂ := fun s =>
  ∑ i, ∑ j, net.T t σ s i j * hx i * hy j + (net.Mx t σ).mulVec hx s +
    (net.My t σ).mulVec hy s + net.bias t σ s

/-- The memory after step `t`. The update uses the previous memory in the same row and the memory at
the site above. The first is `1` at the first step and `0` at the beginning of the other rows, and
the second is `0` in the first row. The new memory is divided by a number `N` that may depend on the
updates for both values of the spin. -/
noncomputable def memory (net : TensorRNN L ι) (N : (Fin 2 → ι → ℂ) → ℝ) (v : ℕ → Fin 2) (t : ℕ) :
    ι → ℂ :=
  let hx : ι → ℂ := if t % L = 0 then (if t = 0 then 1 else 0) else memory net N v (t - 1)
  let hy : ι → ℂ := if 0 < L ∧ L ≤ t then memory net N v (t - 1 - 2 * (t % L)) else 0
  fun s => net.update t (v t) hx hy s / N fun σ => net.update t σ hx hy
termination_by t
decreasing_by
  · rename_i h
    rcases t with - | t
    · simp at h
    · omega
  · omega

/-- The memory that enters step `t` from the same row. -/
noncomputable def left (net : TensorRNN L ι) (N : (Fin 2 → ι → ℂ) → ℝ) (v : ℕ → Fin 2) (t : ℕ) :
    ι → ℂ := if t % L = 0 then (if t = 0 then 1 else 0) else net.memory N v (t - 1)

/-- The memory that enters step `t` from the row above. -/
noncomputable def up (net : TensorRNN L ι) (N : (Fin 2 → ι → ℂ) → ℝ) (v : ℕ → Fin 2) (t : ℕ) :
    ι → ℂ := if 0 < L ∧ L ≤ t then net.memory N v (t - 1 - 2 * (t % L)) else 0

/-- The update at step `t` for the spin `σ`, before the division by `N`. -/
noncomputable def raw (net : TensorRNN L ι) (N : (Fin 2 → ι → ℂ) → ℝ) (v : ℕ → Fin 2) (t : ℕ)
    (σ : Fin 2) : ι → ℂ := net.update t σ (net.left N v t) (net.up N v t)

lemma memory_eq (net : TensorRNN L ι) (N : (Fin 2 → ι → ℂ) → ℝ) (v : ℕ → Fin 2) (t : ℕ) :
    net.memory N v t = fun s => net.raw N v t (v t) s / N (net.raw N v t) := by
  rw [memory]; rfl

/-- The unnormalized conditional probability of the spin `σ` at step `t`. The number `N` is the same
for both spins and is left out. -/
noncomputable def weight (net : TensorRNN L ι) (N : (Fin 2 → ι → ℂ) → ℝ) (v : ℕ → Fin 2) (t : ℕ)
    (σ : Fin 2) : ℝ := ∑ s, net.η t s * ‖net.raw N v t σ s‖ ^ 2

/-- The number whose argument is the local phase at step `t`. -/
noncomputable def phase (net : TensorRNN L ι) (N : (Fin 2 → ι → ℂ) → ℝ) (v : ℕ → Fin 2) (t : ℕ) :
    ℂ := ∑ s, net.w t (v t) s * net.memory N v t s + net.c t (v t)

/-- The wave function on `n` spins: the product of the square roots of the conditional probabilities
and of the local phases. -/
noncomputable def amplitude (net : TensorRNN L ι) (N : (Fin 2 → ι → ℂ) → ℝ) (n : ℕ)
    (v : ℕ → Fin 2) : ℂ :=
  ∏ t ∈ Finset.range n, (√(net.weight N v t (v t) / ∑ σ, net.weight N v t σ) : ℂ) *
    Complex.exp (Complex.arg (net.phase N v t) * Complex.I)

/-- The normalization of the source: `N` is the norm of the updates for both spins together. -/
noncomputable def l2Scale (g : Fin 2 → ι → ℂ) : ℝ := √(∑ σ, ∑ s, ‖g σ s‖ ^ 2)

/-- The update without normalization. -/
def noScale (_ : Fin 2 → ι → ℂ) : ℝ := 1

lemma l2Scale_pos {g : Fin 2 → ι → ℂ} (hg : g ≠ 0) : 0 < l2Scale g := by
  obtain ⟨σ, hσ⟩ := Function.ne_iff.1 hg
  obtain ⟨s, hs⟩ := Function.ne_iff.1 hσ
  refine Real.sqrt_pos.2 (Finset.sum_pos' (fun _ _ => by positivity) ⟨σ, Finset.mem_univ _,
    Finset.sum_pos' (fun _ _ => by positivity) ⟨s, Finset.mem_univ _, ?_⟩⟩)
  have : 0 < ‖g σ s‖ := norm_pos_iff.2 hs
  positivity

/-- A configuration of the first `n` spins, continued by `0`. -/
def extend {n : ℕ} (v : Fin n → Fin 2) (t : ℕ) : Fin 2 := if h : t < n then v ⟨t, h⟩ else 0

lemma extend_val {n : ℕ} (v : Fin n → Fin 2) (t : Fin n) : extend v t = v t := by
  simp [extend]

/-- **A 1D MPS-RNN is a 2D MPS-RNN** with memories of the same dimension, on the same sites in the
snake ordering. The matrices act on the memory above at the beginning of a row and on the previous
memory of the row elsewhere. -/
theorem exists_snake_of_oneRow {n : ℕ} (net : TensorRNN n ι) (hL : 0 < L)
    (N : (Fin 2 → ι → ℂ) → ℝ) : ∃ net' : TensorRNN L ι, net'.T = 0 ∧
      net'.bias = net.bias ∧ net'.η = net.η ∧
        ∀ v, net'.amplitude N n v = net.amplitude N n v := by
  let net' : TensorRNN L ι :=
    { net with
      T := 0
      Mx := fun t σ => if t = 0 ∨ t % L ≠ 0 then net.Mx t σ else 0
      My := fun t σ => if t % L = 0 then net.Mx t σ else 0 }
  refine ⟨net', rfl, rfl, rfl, fun v => ?_⟩
  have hraw : ∀ t < n, net'.raw N v t = net.raw N v t := by
    intro t
    induction t using Nat.strong_induction_on with
    | _ t ih =>
    intro ht
    have hmem : ∀ j < t, net'.memory N v j = net.memory N v j := fun j hj => by
      rw [memory_eq, memory_eq, ih j hj (by omega)]
    have hup : net.up N v t = 0 := by rw [up, ite_eq_right (by omega)]
    have hleft : net.left N v t = if t = 0 then 1 else net.memory N v (t - 1) := by
      rw [left, Nat.mod_eq_of_lt ht]
      split_ifs <;> rfl
    have hMx : ∀ σ, net'.Mx t σ = if t = 0 ∨ t % L ≠ 0 then net.Mx t σ else 0 := fun _ => rfl
    have hMy : ∀ σ, net'.My t σ = if t % L = 0 then net.Mx t σ else 0 := fun _ => rfl
    have hT : net'.T = 0 := rfl
    have hb : net'.bias = net.bias := rfl
    funext σ s
    simp only [raw, update, hup, hT, hMx, hMy, hb, Pi.zero_apply, zero_mul, mul_zero,
      Finset.sum_const_zero, zero_add, Matrix.mulVec_zero, add_zero]
    congr 1
    by_cases h0 : t = 0
    · subst h0
      simp [left, up, hL.ne']
    · by_cases hr : t % L = 0
      · have hLt : L ≤ t := Nat.le_of_dvd (by omega) (Nat.dvd_of_mod_eq_zero hr)
        have hu : net'.up N v t = net.memory N v (t - 1) := by
          rw [up, ite_eq_left ⟨hL, hLt⟩, hr, mul_zero, Nat.sub_zero, hmem _ (by omega)]
        simp [h0, hr, hu, hleft]
      · have hl : net'.left N v t = net.memory N v (t - 1) := by
          rw [left, ite_eq_right hr, hmem _ (by omega)]
        simp [h0, hr, hl, hleft]
  refine Finset.prod_congr rfl fun t ht => ?_
  have h := hraw t (Finset.mem_range.1 ht)
  have hw : ∀ σ, net'.weight N v t σ = net.weight N v t σ := fun σ => by
    rw [weight, weight, h]
  have hp : net'.phase N v t = net.phase N v t := by
    rw [phase, phase, memory_eq, memory_eq, h]
  simp only [hw, hp]

/-! ### Simulation of a 2D MPS-RNN by a 1D MPS-RNN -/

variable [DecidableEq ι]

/-- The 1D MPS-RNN with memories `(h_x)_x`, one for each column, that simulates a 2D MPS-RNN. -/
def toOneRow (net : TensorRNN L ι) (n : ℕ) : TensorRNN n (Fin L × ι) where
  T := 0
  Mx t σ := fun p q =>
    if (p.1 : ℕ) = snakeColumn L t then
      (if (q.1 : ℕ) = snakeColumn L t ∧ L ≤ t then net.My t σ p.2 q.2 else 0) +
      (if t = 0 ∧ (q.1 : ℕ) = 0 ∨ t % L ≠ 0 ∧ (q.1 : ℕ) = snakeColumn L (t - 1) then
        net.Mx t σ p.2 q.2 else 0)
    else if t ≠ 0 ∧ p = q then 1 else 0
  My := 0
  bias t σ := fun p => if (p.1 : ℕ) = snakeColumn L t then net.bias t σ p.2 else 0
  η t := fun p => if (p.1 : ℕ) = snakeColumn L t then net.η t p.2 else 0
  w t σ := fun p => if (p.1 : ℕ) = snakeColumn L t then net.w t σ p.2 else 0
  c := net.c

omit [Fintype ι] in
lemma toOneRow_η (net : TensorRNN L ι) (n t : ℕ) (p : Fin L × ι) :
    (net.toOneRow n).η t p = if (p.1 : ℕ) = snakeColumn L t then net.η t p.2 else 0 := rfl

omit [Fintype ι] in
lemma toOneRow_w (net : TensorRNN L ι) (n t : ℕ) (σ : Fin 2) (p : Fin L × ι) :
    (net.toOneRow n).w t σ p = if (p.1 : ℕ) = snakeColumn L t then net.w t σ p.2 else 0 := rfl

omit [DecidableEq ι] in
lemma sum_column {R : Type*} [AddCommMonoid R] {x : ℕ} (hx : x < L) (f : Fin L × ι → R) :
    ∑ q : Fin L × ι, (if (q.1 : ℕ) = x then f q else 0) = ∑ s, f (⟨x, hx⟩, s) := by
  rw [Fintype.sum_prod_type, Finset.sum_eq_single_of_mem ⟨x, hx⟩ (Finset.mem_univ _)]
  · simp
  · intro i _ hi
    exact Finset.sum_eq_zero fun s _ => ite_eq_right fun h => hi (Fin.ext h)

/-- The memories of the one-row network are those of the last visits to the columns. -/
lemma toOneRow_raw (net : TensorRNN L ι) (hT : net.T = 0) (hL : 0 < L) (v : ℕ → Fin 2) {n : ℕ} :
    ∀ t < n, (∀ σ s, (net.toOneRow n).raw noScale v t σ
        (⟨snakeColumn L t, snakeColumn_lt hL t⟩, s) = net.raw noScale v t σ s) ∧
      ∀ σ (p : Fin L × ι), (p.1 : ℕ) ≠ snakeColumn L t → (net.toOneRow n).raw noScale v t σ p =
        if t = 0 then 0 else (net.toOneRow n).memory noScale v (t - 1) p := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro ht
  have hmem : ∀ j < t, ∀ s, (net.toOneRow n).memory noScale v j
      (⟨snakeColumn L j, snakeColumn_lt hL j⟩, s) = net.memory noScale v j s := fun j hj s => by
    simp only [memory_eq, (ih j hj (by omega)).1, noScale]
  have hkeep : ∀ j < t, ∀ p : Fin L × ι, (p.1 : ℕ) ≠ snakeColumn L j →
      (net.toOneRow n).memory noScale v j p =
        if j = 0 then 0 else (net.toOneRow n).memory noScale v (j - 1) p := fun j hj p hp => by
    conv_lhs => rw [memory_eq]
    simp only [(ih j hj (by omega)).2 _ p hp, noScale, Complex.ofReal_one, div_one]
  have hup0 : (net.toOneRow n).up noScale v t = 0 := by
    rw [up, ite_eq_right (by omega)]
  have hleft : (net.toOneRow n).left noScale v t =
      if t = 0 then 1 else (net.toOneRow n).memory noScale v (t - 1) := by
    rw [left, Nat.mod_eq_of_lt ht]
    split_ifs <;> rfl
  have hraw : ∀ σ p, (net.toOneRow n).raw noScale v t σ p =
      ((net.toOneRow n).Mx t σ).mulVec ((net.toOneRow n).left noScale v t) p +
        (net.toOneRow n).bias t σ p := fun σ p => by
    rw [raw, update, hup0]
    simp [toOneRow]
  constructor
  · intro σ s
    -- The memory of the column before this step is the one from the row above.
    have habove : ∀ i, L ≤ t → (net.toOneRow n).memory noScale v (t - 1)
        (⟨snakeColumn L t, snakeColumn_lt hL t⟩, i) = net.up noScale v t i := fun i hLt => by
      rw [up, ite_eq_left ⟨hL, hLt⟩]
      have hmod := Nat.mod_lt t hL
      have hmul : 2 * (t % L) + 1 ≤ t := by
        have h1 := Nat.div_add_mod t L
        have h2 : L * 1 ≤ L * (t / L) := Nat.mul_le_mul_left _ (Nat.div_pos hLt hL)
        omega
      have key : ∀ k, t - 1 - 2 * (t % L) + k < t →
          (net.toOneRow n).memory noScale v (t - 1 - 2 * (t % L) + k)
            (⟨snakeColumn L t, snakeColumn_lt hL t⟩, i) =
            net.memory noScale v (t - 1 - 2 * (t % L)) i := by
        intro k
        induction k with
        | zero =>
          intro hk
          have := hmem _ (by simpa using hk) i
          simpa only [add_zero, snakeColumn_up hL hLt] using this
        | succ k ihk =>
          intro hk
          rw [hkeep _ hk _ (snakeColumn_ne hL hk fun _ => by omega).symm, ite_eq_right (by omega)]
          exact ihk (by omega)
      have := key (2 * (t % L)) (by omega)
      rwa [show t - 1 - 2 * (t % L) + 2 * (t % L) = t - 1 by omega] at this
    rw [hraw, raw, update, hT]
    generalize (net.toOneRow n).left noScale v t = g at hleft ⊢
    simp only [toOneRow, Matrix.mulVec, dotProduct, ite_true, Pi.zero_apply, zero_mul,
      Finset.sum_const_zero, zero_add]
    congr 1
    simp only [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul]
    rw [add_comm]
    congr 1
    · -- the memory in the row
      by_cases h0 : t = 0
      · subst h0
        simp only [true_and, Nat.zero_mod, ne_eq, not_true_eq_false, false_and, or_false]
        rw [sum_column hL fun q => net.Mx 0 σ s q.2 * g q, hleft]
        simp [left]
      · by_cases hr : t % L = 0
        · simp [h0, hr, left]
        · simp only [h0, false_and, false_or, ne_eq, hr, not_false_eq_true, true_and]
          rw [sum_column (snakeColumn_lt hL (t - 1))
            fun q => net.Mx t σ s q.2 * g q, hleft,
            ite_eq_right h0, left, ite_eq_right hr]
          exact Finset.sum_congr rfl fun i _ => by rw [hmem (t - 1) (by omega)]
    · -- the memory from the row above
      by_cases hLt : L ≤ t
      · simp only [hLt, and_true]
        rw [sum_column (snakeColumn_lt hL t)
          fun q => net.My t σ s q.2 * g q, hleft,
          ite_eq_right (by omega)]
        exact Finset.sum_congr rfl fun i _ => by rw [habove i hLt]
      · simp [hLt, up]
  · intro σ p hp
    rw [hraw, hleft]
    simp only [toOneRow, Matrix.mulVec, dotProduct, hp, ite_false, add_zero]
    split_ifs with h0
    · simp [h0]
    · simp [h0]

/-- **A 2D MPS-RNN is a 1D MPS-RNN of dimension `L χ`** (Wu, Rossi, Vicentini, and Carleo 2023,
Supplemental Material). The memories are not normalized. -/
theorem toOneRow_amplitude (net : TensorRNN L ι) (hT : net.T = 0) (hL : 0 < L) (n : ℕ)
    (v : ℕ → Fin 2) :
    (net.toOneRow n).amplitude noScale n v = net.amplitude noScale n v := by
  refine Finset.prod_congr rfl fun t ht => ?_
  have h := (net.toOneRow_raw hT hL v t (Finset.mem_range.1 ht)).1
  have hw : ∀ σ, (net.toOneRow n).weight noScale v t σ = net.weight noScale v t σ := fun σ => by
    simp only [weight, toOneRow_η, ite_mul, zero_mul]
    rw [sum_column (snakeColumn_lt hL t)
      fun q => net.η t q.2 * ‖(net.toOneRow n).raw noScale v t σ q‖ ^ 2]
    exact Finset.sum_congr rfl fun s _ => by rw [h]
  have hp : (net.toOneRow n).phase noScale v t = net.phase noScale v t := by
    simp only [phase, toOneRow_w, ite_mul, zero_mul]
    rw [sum_column (snakeColumn_lt hL t)
      fun q => net.w t (v t) q.2 * (net.toOneRow n).memory noScale v t q]
    refine congrArg₂ _ (Finset.sum_congr rfl fun s _ => ?_) rfl
    simp only [memory_eq, h, noScale]
  simp only [hw, hp]

end TensorRNN
end RigorousNN.Autoregressive
