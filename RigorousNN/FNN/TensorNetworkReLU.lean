/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.DepthSeparation

/-!
# Exact Deep ReLU Networks for Matrix-Product Recurrences

A matrix-product state amplitude `ψ(v) = s₀ A₀^{v₀} A₁^{v₁} ⋯ A_{n-1}^{v_{n-1}} R` is the
output of a linear recurrence whose transfer matrix at site `k` is selected by the bit
`v_k`. This file shows that every such bit-controlled linear recurrence is computed
**exactly** on Boolean inputs by a standard deep ReLU network, with one hidden layer per
site and width `n + 2 D`.

1. **Recurrence** (`bitAt`, `ctrlState`): `s_{k+1} = s_k W_k + x_k · s_k Δ_k`, which for
   `W_k = A_k^0` and `Δ_k = A_k^1 - A_k^0` is the matrix-product recurrence
   (`ctrlState_succ_of_bit`).
2. **ReLU gating**: for a bit `β ∈ {0, 1}` and `|u| ≤ K`, the product `β · u` equals
   `relu (u - K + 2 K β) - K β` (`decode_of_relu`).
3. **Network** (`ctrlNet`, `ctrlNet_eval`, `ctrlNet_width`): hidden layers hold the `n`
   input bits and `2 D` neurons encoding the current state.
4. **Main theorem** (`bit_recurrence_exact_relu`): for every recurrence there is a ReLU
   network with `r + 1` hidden layers of width at most `n + 2 D` whose output on every
   Boolean input equals `∑ j, R j * s_{r+1} j`.
-/

open scoped BigOperators

namespace RigorousNN
namespace FNN

open RigorousNN.NN
open scoped RigorousNN.NN.Layer

/-! ## Bit-controlled linear recurrences -/

/-- The input coordinate with index `k`, or `0` if `k ≥ n`. -/
def bitAt {n : ℕ} (x : Fin n → ℝ) (k : ℕ) : ℝ :=
  ∑ i : Fin n, if (i : ℕ) = k then x i else 0

/-- The bit-controlled linear recurrence `s_{k+1} = s_k W_k + x_k · s_k Δ_k` started at
`s₀`. With `W_k = A_k^0` and `Δ_k = A_k^1 - A_k^0` this is the left-to-right contraction
of a matrix-product state. -/
def ctrlState {n D : ℕ} (s0 : Fin D → ℝ) (W Δ : ℕ → Fin D → Fin D → ℝ) (x : Fin n → ℝ) :
    ℕ → Fin D → ℝ
  | 0 => s0
  | k + 1 => fun j =>
      (∑ i : Fin D, W k i j * ctrlState s0 W Δ x k i) +
        bitAt x k * ∑ i : Fin D, Δ k i j * ctrlState s0 W Δ x k i

lemma bitAt_of_lt {n : ℕ} (x : Fin n → ℝ) {k : ℕ} (hk : k < n) : bitAt x k = x ⟨k, hk⟩ := by
  unfold bitAt
  rw [Finset.sum_eq_single (⟨k, hk⟩ : Fin n)]
  · simp
  · intro i _ hi
    rw [ite_eq_right_iff]
    intro h
    exact absurd (Fin.ext h) hi
  · intro h
    exact absurd (Finset.mem_univ _) h

lemma bitAt_of_not_lt {n : ℕ} (x : Fin n → ℝ) {k : ℕ} (hk : ¬ k < n) : bitAt x k = 0 := by
  unfold bitAt
  refine Finset.sum_eq_zero fun i _ => ?_
  rw [ite_eq_right_iff]
  intro h
  exact absurd (lt_of_eq_of_lt h.symm i.isLt) hk

lemma bitAt_bool {n : ℕ} {x : Fin n → ℝ} (hx : ∀ i, x i = 0 ∨ x i = 1) (k : ℕ) :
    bitAt x k = 0 ∨ bitAt x k = 1 := by
  by_cases hk : k < n
  · rw [bitAt_of_lt x hk]
    exact hx _
  · exact Or.inl (bitAt_of_not_lt x hk)

/-- On a set bit the recurrence applies `W_k + Δ_k`, on a cleared bit it applies `W_k`:
with `W_k = A_k^0` and `Δ_k = A_k^1 - A_k^0` the transfer matrix is `A_k^{x_k}`. -/
lemma ctrlState_succ_of_bit {n D : ℕ} (s0 : Fin D → ℝ) (A0 A1 : ℕ → Fin D → Fin D → ℝ)
    (x : Fin n → ℝ) (k : ℕ) (j : Fin D) :
    (bitAt x k = 0 → ctrlState s0 A0 (fun k i j => A1 k i j - A0 k i j) x (k + 1) j =
      ∑ i : Fin D, A0 k i j * ctrlState s0 A0 (fun k i j => A1 k i j - A0 k i j) x k i) ∧
    (bitAt x k = 1 → ctrlState s0 A0 (fun k i j => A1 k i j - A0 k i j) x (k + 1) j =
      ∑ i : Fin D, A1 k i j * ctrlState s0 A0 (fun k i j => A1 k i j - A0 k i j) x k i) := by
  constructor
  · intro h
    change (∑ i : Fin D, A0 k i j * ctrlState s0 A0 (fun k i j => A1 k i j - A0 k i j) x k i) +
      bitAt x k * ∑ i : Fin D, (A1 k i j - A0 k i j) *
        ctrlState s0 A0 (fun k i j => A1 k i j - A0 k i j) x k i = _
    rw [h, zero_mul, add_zero]
  · intro h
    change (∑ i : Fin D, A0 k i j * ctrlState s0 A0 (fun k i j => A1 k i j - A0 k i j) x k i) +
      bitAt x k * ∑ i : Fin D, (A1 k i j - A0 k i j) *
        ctrlState s0 A0 (fun k i j => A1 k i j - A0 k i j) x k i = _
    rw [h, one_mul, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring

/-! ## Block-structured hidden layers -/

section Blocks

variable {n D : ℕ}

/-- A vector indexed by `n + (D + D)` assembled from a block of size `n` and two blocks of
size `D`. -/
def blocks {α : Type*} (a : Fin n → α) (b c : Fin D → α) : Fin (n + (D + D)) → α :=
  Fin.append a (Fin.append b c)

lemma blocks_bits {α : Type*} (a : Fin n → α) (b c : Fin D → α) (i : Fin n) :
    blocks a b c (Fin.castAdd (D + D) i) = a i :=
  Fin.append_left _ _ i

lemma blocks_P {α : Type*} (a : Fin n → α) (b c : Fin D → α) (j : Fin D) :
    blocks a b c (Fin.natAdd n (Fin.castAdd D j)) = b j := by
  unfold blocks
  rw [Fin.append_right, Fin.append_left]

lemma blocks_G {α : Type*} (a : Fin n → α) (b c : Fin D → α) (j : Fin D) :
    blocks a b c (Fin.natAdd n (Fin.natAdd D j)) = c j := by
  unfold blocks
  rw [Fin.append_right, Fin.append_right]

/-- The first block (the `n` carried input bits) of a hidden vector. -/
def hBits (h : Fin (n + (D + D)) → ℝ) : Fin n → ℝ := fun i => h (Fin.castAdd (D + D) i)

/-- The second block of a hidden vector. -/
def hP (h : Fin (n + (D + D)) → ℝ) : Fin D → ℝ :=
  fun j => h (Fin.natAdd n (Fin.castAdd D j))

/-- The third block of a hidden vector. -/
def hG (h : Fin (n + (D + D)) → ℝ) : Fin D → ℝ :=
  fun j => h (Fin.natAdd n (Fin.natAdd D j))

lemma sum_blocks_row (a : Fin n → ℝ) (b c : Fin D → ℝ) (h : Fin (n + (D + D)) → ℝ) :
    ∑ q : Fin (n + (D + D)), blocks a b c q * h q =
      (∑ i : Fin n, a i * hBits h i) +
        ((∑ j : Fin D, b j * hP h j) + ∑ j : Fin D, c j * hG h j) := by
  rw [Fin.sum_univ_add, Fin.sum_univ_add]
  simp only [blocks_bits, blocks_P, blocks_G]
  rfl

lemma sum_ite_bit (a : ℝ) (x : Fin n → ℝ) (κ : ℕ) :
    ∑ q : Fin n, (if (q : ℕ) = κ then a else 0) * x q = a * bitAt x κ := by
  unfold bitAt
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun q _ => ?_
  split_ifs <;> simp

lemma sum_two_ite_bit (a b : ℝ) (x : Fin n → ℝ) (κ k : ℕ) :
    ∑ q : Fin n, ((if (q : ℕ) = κ then a else 0) + (if (q : ℕ) = k then b else 0)) * x q =
      a * bitAt x κ + b * bitAt x k := by
  rw [← sum_ite_bit a x κ, ← sum_ite_bit b x k, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun q _ => by ring

/-- The state encoded by a hidden vector produced with gating bit `κ` and offset `K`. -/
def decode (K : ℝ) (κ : ℕ) (h : Fin (n + (D + D)) → ℝ) (j : Fin D) : ℝ :=
  hP h j - K + hG h j - K * bitAt (hBits h) κ

lemma decode_sum (K β : ℝ) (p g c : Fin D → ℝ) :
    ∑ i : Fin D, c i * (p i - K + g i - K * β) =
      (∑ i : Fin D, c i * p i) + (∑ i : Fin D, c i * g i) - K * (1 + β) * ∑ i : Fin D, c i := by
  have h : ∀ i : Fin D, c i * (p i - K + g i - K * β) =
      c i * p i + c i * g i - K * (1 + β) * c i := fun i => by ring
  rw [Finset.sum_congr rfl fun i _ => h i, Finset.sum_sub_distrib, Finset.sum_add_distrib,
    ← Finset.mul_sum]

/-- **ReLU gating.** If the second block holds `relu (w + K)` and the third block holds
`relu (u - K + 2 K β)` for a bit `β ∈ {0, 1}` and `|w|, |u| ≤ K`, the decoded state is
`w + β u`. -/
lemma decode_of_relu (K : ℝ) (k : ℕ) (h' : Fin (n + (D + D)) → ℝ) (j : Fin D) (w u β : ℝ)
    (hβ : β = 0 ∨ β = 1) (hw : |w| ≤ K) (hu : |u| ≤ K) (hbit : bitAt (hBits h') k = β)
    (hPj : hP h' j = relu (w + K)) (hGj : hG h' j = relu (u - K + 2 * K * β)) :
    decode K k h' j = w + β * u := by
  have hw' := abs_le.mp hw
  have hu' := abs_le.mp hu
  have hwK : 0 ≤ w + K := by linarith
  unfold decode
  rw [hPj, hGj, hbit, relu_of_nonneg hwK]
  rcases hβ with h0 | h1
  · have hnp : u - K + 2 * K * β ≤ 0 := by rw [h0]; linarith
    rw [relu_of_nonpos hnp, h0]
    ring
  · have hnn : 0 ≤ u - K + 2 * K * β := by rw [h1]; linarith
    rw [relu_of_nonneg hnn, h1]
    ring

/-! ## Layers -/

/-- Hidden-to-hidden layer for a site with matrices `W`, `Δ`, previous gating bit `κ` and
current gating bit `k`. -/
noncomputable def ctrlStepLayer (K : ℝ) (W Δ : Fin D → Fin D → ℝ) (κ k : ℕ) :
    Layer (n + (D + D)) (n + (D + D)) :=
  .dense
    (blocks
    (fun i' : Fin n => blocks (fun i : Fin n => if i = i' then (1 : ℝ) else 0)
      (fun _ : Fin D => (0 : ℝ)) (fun _ : Fin D => (0 : ℝ)))
    (fun j : Fin D => blocks
      (fun q : Fin n => if (q : ℕ) = κ then -K * ∑ i : Fin D, W i j else 0)
      (fun i : Fin D => W i j) (fun i : Fin D => W i j))
    (fun j : Fin D => blocks
      (fun q : Fin n => (if (q : ℕ) = κ then -K * ∑ i : Fin D, Δ i j else 0) +
        (if (q : ℕ) = k then 2 * K else 0))
      (fun i : Fin D => Δ i j) (fun i : Fin D => Δ i j)))
    (blocks (fun _ : Fin n => (0 : ℝ)) (fun j : Fin D => K - K * ∑ i : Fin D, W i j)
    (fun j : Fin D => -K - K * ∑ i : Fin D, Δ i j))

lemma ctrlStepLayer_eval_bits (K : ℝ) (W Δ : Fin D → Fin D → ℝ) (κ k : ℕ)
    (h : Fin (n + (D + D)) → ℝ) (i' : Fin n) :
    (ctrlStepLayer K W Δ κ k).eval h (Fin.castAdd (D + D) i') = hBits h i' := by
  simp only [ctrlStepLayer, Layer.eval_dense, blocks_bits]
  rw [sum_blocks_row]
  simp

lemma ctrlStepLayer_eval_P (K : ℝ) (W Δ : Fin D → Fin D → ℝ) (κ k : ℕ)
    (h : Fin (n + (D + D)) → ℝ) (j : Fin D) :
    (ctrlStepLayer K W Δ κ k).eval h (Fin.natAdd n (Fin.castAdd D j)) =
      (∑ i : Fin D, W i j * decode K κ h i) + K := by
  simp only [ctrlStepLayer, Layer.eval_dense, blocks_P, decode]
  rw [sum_blocks_row, sum_ite_bit, decode_sum]
  ring

lemma ctrlStepLayer_eval_G (K : ℝ) (W Δ : Fin D → Fin D → ℝ) (κ k : ℕ)
    (h : Fin (n + (D + D)) → ℝ) (j : Fin D) :
    (ctrlStepLayer K W Δ κ k).eval h (Fin.natAdd n (Fin.natAdd D j)) =
      (∑ i : Fin D, Δ i j * decode K κ h i) - K + 2 * K * bitAt (hBits h) k := by
  simp only [ctrlStepLayer, Layer.eval_dense, blocks_G, decode]
  rw [sum_blocks_row, sum_two_ite_bit, decode_sum]
  ring

/-- One hidden layer advances the encoded state by one step of the recurrence and carries
the input bits. -/
lemma ctrlStep_spec (K : ℝ) (W Δ : Fin D → Fin D → ℝ) (κ k : ℕ) (h : Fin (n + (D + D)) → ℝ)
    (hnn : ∀ i, 0 ≤ hBits h i) (hβ : bitAt (hBits h) k = 0 ∨ bitAt (hBits h) k = 1)
    (hw : ∀ j, |∑ i : Fin D, W i j * decode K κ h i| ≤ K)
    (hu : ∀ j, |∑ i : Fin D, Δ i j * decode K κ h i| ≤ K) :
    hBits (fun q => relu ((ctrlStepLayer K W Δ κ k).eval h q)) = hBits h ∧
      ∀ j, decode K k (fun q => relu ((ctrlStepLayer K W Δ κ k).eval h q)) j =
        (∑ i : Fin D, W i j * decode K κ h i) +
          bitAt (hBits h) k * ∑ i : Fin D, Δ i j * decode K κ h i := by
  have hB : hBits (fun q => relu ((ctrlStepLayer K W Δ κ k).eval h q)) = hBits h := by
    funext i
    change relu ((ctrlStepLayer K W Δ κ k).eval h (Fin.castAdd (D + D) i)) = hBits h i
    rw [ctrlStepLayer_eval_bits, relu_of_nonneg (hnn i)]
  refine ⟨hB, fun j => ?_⟩
  refine decode_of_relu K k _ j _ _ _ hβ (hw j) (hu j) (by rw [hB]) ?_ ?_
  · change relu ((ctrlStepLayer K W Δ κ k).eval h (Fin.natAdd n (Fin.castAdd D j))) = _
    rw [ctrlStepLayer_eval_P]
  · change relu ((ctrlStepLayer K W Δ κ k).eval h (Fin.natAdd n (Fin.natAdd D j))) = _
    rw [ctrlStepLayer_eval_G]

/-- Input layer: carries the bits and performs the first step of the recurrence, whose
ungated and gated parts `w`, `u` are constants. -/
noncomputable def ctrlInLayer (K : ℝ) (w u : Fin D → ℝ) : Layer n (n + (D + D)) :=
  .dense
    (blocks
    (fun i' : Fin n => fun i : Fin n => if i = i' then (1 : ℝ) else 0)
    (fun _ : Fin D => fun _ : Fin n => (0 : ℝ))
    (fun _ : Fin D => fun q : Fin n => if (q : ℕ) = 0 then 2 * K else 0))
    (blocks (fun _ : Fin n => (0 : ℝ)) (fun j : Fin D => w j + K)
    (fun j : Fin D => u j - K))

lemma ctrlInLayer_eval_bits (K : ℝ) (w u : Fin D → ℝ) (x : Fin n → ℝ) (i' : Fin n) :
    (ctrlInLayer K w u).eval x (Fin.castAdd (D + D) i') = x i' := by
  simp only [ctrlInLayer, Layer.eval_dense, blocks_bits]
  simp

lemma ctrlInLayer_eval_P (K : ℝ) (w u : Fin D → ℝ) (x : Fin n → ℝ) (j : Fin D) :
    (ctrlInLayer K w u).eval x (Fin.natAdd n (Fin.castAdd D j)) = w j + K := by
  simp only [ctrlInLayer, Layer.eval_dense, blocks_P]
  simp

lemma ctrlInLayer_eval_G (K : ℝ) (w u : Fin D → ℝ) (x : Fin n → ℝ) (j : Fin D) :
    (ctrlInLayer K w u).eval x (Fin.natAdd n (Fin.natAdd D j)) =
      u j - K + 2 * K * bitAt x 0 := by
  simp only [ctrlInLayer, Layer.eval_dense, blocks_G]
  rw [sum_ite_bit]
  ring

lemma ctrlIn_spec (K : ℝ) (w u : Fin D → ℝ) (x : Fin n → ℝ) (hnn : ∀ i, 0 ≤ x i)
    (hβ : bitAt x 0 = 0 ∨ bitAt x 0 = 1) (hw : ∀ j, |w j| ≤ K) (hu : ∀ j, |u j| ≤ K) :
    hBits (fun q => relu ((ctrlInLayer K w u).eval x q)) = x ∧
      ∀ j, decode K 0 (fun q => relu ((ctrlInLayer K w u).eval x q)) j =
        w j + bitAt x 0 * u j := by
  have hB : hBits (fun q => relu ((ctrlInLayer K w u).eval x q)) = x := by
    funext i
    change relu ((ctrlInLayer K w u).eval x (Fin.castAdd (D + D) i)) = x i
    rw [ctrlInLayer_eval_bits, relu_of_nonneg (hnn i)]
  refine ⟨hB, fun j => ?_⟩
  refine decode_of_relu K 0 _ j _ _ _ hβ (hw j) (hu j) (by rw [hB]) ?_ ?_
  · change relu ((ctrlInLayer K w u).eval x (Fin.natAdd n (Fin.castAdd D j))) = _
    rw [ctrlInLayer_eval_P]
  · change relu ((ctrlInLayer K w u).eval x (Fin.natAdd n (Fin.natAdd D j))) = _
    rw [ctrlInLayer_eval_G]

/-- Output layer: the readout `∑ j, R j * s j` of the encoded state. -/
noncomputable def ctrlOutLayer (K : ℝ) (R : Fin D → ℝ) (κ : ℕ) :
    Layer (n + (D + D)) 1 :=
  .dense
    (fun _ => blocks
    (fun q : Fin n => if (q : ℕ) = κ then -K * ∑ i : Fin D, R i else 0) R R)
    (fun _ => -K * ∑ i : Fin D, R i)

lemma ctrlOutLayer_eval (K : ℝ) (R : Fin D → ℝ) (κ : ℕ) (h : Fin (n + (D + D)) → ℝ) :
    (ctrlOutLayer K R κ).eval h 0 = ∑ i : Fin D, R i * decode K κ h i := by
  simp only [ctrlOutLayer, Layer.eval_dense, decode]
  rw [sum_blocks_row, sum_ite_bit, decode_sum]
  ring

end Blocks

/-! ## The network -/

/-- The network after the hidden layer with gating bit `κ`: `r` further hidden layers and
the readout. -/
noncomputable def ctrlTail {n D : ℕ} (K : ℝ) (W Δ : ℕ → Fin D → Fin D → ℝ)
    (R : Fin D → ℝ) : ℕ → ℕ → Layer (n + (D + D)) 1
  | κ, 0 => ctrlOutLayer K R κ
  | κ, r + 1 =>
      ctrlStepLayer K (W (κ + 1)) (Δ (κ + 1)) κ (κ + 1) ⨟ Layer.relu ⨟
        ctrlTail K W Δ R (κ + 1) r

/-- The deep ReLU network of a bit-controlled recurrence: `r + 1` hidden layers of width
`n + 2 D`. -/
noncomputable def ctrlNet {n D : ℕ} (K : ℝ) (s0 : Fin D → ℝ)
    (W Δ : ℕ → Fin D → Fin D → ℝ) (R : Fin D → ℝ) (r : ℕ) : Layer n 1 :=
  ctrlInLayer K (fun j => ∑ i : Fin D, W 0 i j * s0 i)
    (fun j => ∑ i : Fin D, Δ 0 i j * s0 i) ⨟ Layer.relu ⨟ ctrlTail K W Δ R 0 r

lemma ctrlTail_eval {n D : ℕ} (K : ℝ) (s0 : Fin D → ℝ) (W Δ : ℕ → Fin D → Fin D → ℝ)
    (R : Fin D → ℝ) (x : Fin n → ℝ) (hx : ∀ i, x i = 0 ∨ x i = 1) (N : ℕ)
    (hb : ∀ k, k ≤ N → ∀ j, |∑ i : Fin D, W k i j * ctrlState s0 W Δ x k i| ≤ K ∧
      |∑ i : Fin D, Δ k i j * ctrlState s0 W Δ x k i| ≤ K) (r : ℕ) :
    ∀ (κ : ℕ) (h : Fin (n + (D + D)) → ℝ), κ + r ≤ N → hBits h = x →
      (∀ j, decode K κ h j = ctrlState s0 W Δ x (κ + 1) j) →
        (ctrlTail K W Δ R κ r).eval h 0 =
          ∑ j : Fin D, R j * ctrlState s0 W Δ x (κ + r + 1) j := by
  induction r with
  | zero =>
    intro κ h _ _ hdec
    change (ctrlOutLayer K R κ).eval h 0 = ∑ j : Fin D, R j * ctrlState s0 W Δ x (κ + 1) j
    rw [ctrlOutLayer_eval]
    exact Finset.sum_congr rfl fun j _ => by rw [hdec j]
  | succ r ih =>
    intro κ h hκ hbits hdec
    have hκ1 : κ + 1 ≤ N := by omega
    have e1 : ∀ j, (∑ i : Fin D, W (κ + 1) i j * decode K κ h i) =
        ∑ i : Fin D, W (κ + 1) i j * ctrlState s0 W Δ x (κ + 1) i :=
      fun j => Finset.sum_congr rfl fun i _ => by rw [hdec i]
    have e2 : ∀ j, (∑ i : Fin D, Δ (κ + 1) i j * decode K κ h i) =
        ∑ i : Fin D, Δ (κ + 1) i j * ctrlState s0 W Δ x (κ + 1) i :=
      fun j => Finset.sum_congr rfl fun i _ => by rw [hdec i]
    have hw : ∀ j, |∑ i : Fin D, W (κ + 1) i j * decode K κ h i| ≤ K := by
      intro j
      rw [e1 j]
      exact (hb (κ + 1) hκ1 j).1
    have hu : ∀ j, |∑ i : Fin D, Δ (κ + 1) i j * decode K κ h i| ≤ K := by
      intro j
      rw [e2 j]
      exact (hb (κ + 1) hκ1 j).2
    have hβ : bitAt (hBits h) (κ + 1) = 0 ∨ bitAt (hBits h) (κ + 1) = 1 := by
      rw [hbits]
      exact bitAt_bool hx (κ + 1)
    have hnn : ∀ i, 0 ≤ hBits h i := by
      rw [hbits]
      intro i
      rcases hx i with h0 | h1
      · rw [h0]
      · rw [h1]
        exact zero_le_one
    obtain ⟨hb', hd'⟩ := ctrlStep_spec K (W (κ + 1)) (Δ (κ + 1)) κ (κ + 1) h hnn hβ hw hu
    have hd'' : ∀ j, decode K (κ + 1)
        (fun q => relu ((ctrlStepLayer K (W (κ + 1)) (Δ (κ + 1)) κ (κ + 1)).eval h q)) j =
          ctrlState s0 W Δ x (κ + 1 + 1) j := by
      intro j
      rw [hd' j, e1 j, e2 j, hbits]
      rfl
    have key := ih (κ + 1)
      (fun q => relu ((ctrlStepLayer K (W (κ + 1)) (Δ (κ + 1)) κ (κ + 1)).eval h q))
      (by omega) (hb'.trans hbits) hd''
    have hidx : κ + 1 + r + 1 = κ + (r + 1) + 1 := by omega
    rw [hidx] at key
    exact key

lemma ctrlTail_width {n D : ℕ} (K : ℝ) (W Δ : ℕ → Fin D → Fin D → ℝ) (R : Fin D → ℝ)
    (r : ℕ) : ∀ κ : ℕ, (ctrlTail (n := n) K W Δ R κ r).width ≤ n + (D + D) := by
  induction r with
  | zero => exact fun _ => Nat.zero_le _
  | succ r ih =>
    intro κ
    have h := ih (κ + 1)
    change max (max 0 (n + (D + D))) (ctrlTail (n := n) K W Δ R (κ + 1) r).width ≤ n + (D + D)
    omega

lemma ctrlTail_depth {n D : ℕ} (K : ℝ) (W Δ : ℕ → Fin D → Fin D → ℝ) (R : Fin D → ℝ)
    (r : ℕ) : ∀ κ : ℕ, (ctrlTail (n := n) K W Δ R κ r).depth = r := by
  induction r with
  | zero => exact fun _ => rfl
  | succ r ih =>
    intro κ
    change (0 + 1) + (ctrlTail (n := n) K W Δ R (κ + 1) r).depth = r + 1
    rw [ih (κ + 1)]
    omega

lemma ctrlTail_isReLUMLP {n D : ℕ} (K : ℝ) (W Δ : ℕ → Fin D → Fin D → ℝ) (R : Fin D → ℝ)
    (r : ℕ) : ∀ κ : ℕ, (ctrlTail (n := n) K W Δ R κ r).IsReLUMLP := by
  induction r with
  | zero => exact fun _ => trivial
  | succ r ih => exact fun κ => ⟨⟨trivial, rfl⟩, ih (κ + 1)⟩

/-- The network has width `n + 2 D`. -/
theorem ctrlNet_width {n D : ℕ} (K : ℝ) (s0 : Fin D → ℝ) (W Δ : ℕ → Fin D → Fin D → ℝ)
    (R : Fin D → ℝ) (r : ℕ) : (ctrlNet (n := n) K s0 W Δ R r).width ≤ n + (D + D) := by
  have h := ctrlTail_width (n := n) K W Δ R r 0
  change max (max 0 (n + (D + D))) (ctrlTail (n := n) K W Δ R 0 r).width ≤ n + (D + D)
  omega

/-- The network has `r + 1` hidden layers. -/
theorem ctrlNet_depth {n D : ℕ} (K : ℝ) (s0 : Fin D → ℝ) (W Δ : ℕ → Fin D → Fin D → ℝ)
    (R : Fin D → ℝ) (r : ℕ) : (ctrlNet (n := n) K s0 W Δ R r).depth = r + 1 := by
  change (0 + 1) + (ctrlTail (n := n) K W Δ R 0 r).depth = r + 1
  rw [ctrlTail_depth]
  omega

/-- The network is a ReLU multilayer perceptron. -/
theorem ctrlNet_isReLUMLP {n D : ℕ} (K : ℝ) (s0 : Fin D → ℝ) (W Δ : ℕ → Fin D → Fin D → ℝ)
    (R : Fin D → ℝ) (r : ℕ) : (ctrlNet (n := n) K s0 W Δ R r).IsReLUMLP :=
  ⟨⟨trivial, rfl⟩, ctrlTail_isReLUMLP K W Δ R r 0⟩

/-- **Correctness of the recurrence network.** On a Boolean input for which all ungated
and gated pre-activations of the first `r + 1` sites are bounded by `K`, the network
outputs the readout of the recurrence after `r + 1` steps. -/
theorem ctrlNet_eval {n D : ℕ} (K : ℝ) (s0 : Fin D → ℝ) (W Δ : ℕ → Fin D → Fin D → ℝ)
    (R : Fin D → ℝ) (x : Fin n → ℝ) (hx : ∀ i, x i = 0 ∨ x i = 1) (r : ℕ)
    (hb : ∀ k, k ≤ r → ∀ j, |∑ i : Fin D, W k i j * ctrlState s0 W Δ x k i| ≤ K ∧
      |∑ i : Fin D, Δ k i j * ctrlState s0 W Δ x k i| ≤ K) :
    (ctrlNet K s0 W Δ R r).eval x 0 =
      ∑ j : Fin D, R j * ctrlState s0 W Δ x (r + 1) j := by
  have hnn : ∀ i, 0 ≤ x i := by
    intro i
    rcases hx i with h0 | h1
    · rw [h0]
    · rw [h1]
      exact zero_le_one
  obtain ⟨hB, hd⟩ := ctrlIn_spec K (fun j => ∑ i : Fin D, W 0 i j * s0 i)
    (fun j => ∑ i : Fin D, Δ 0 i j * s0 i) x hnn (bitAt_bool hx 0)
    (fun j => (hb 0 (Nat.zero_le r) j).1) (fun j => (hb 0 (Nat.zero_le r) j).2)
  have key := ctrlTail_eval K s0 W Δ R x hx r hb r 0
    (fun q => relu ((ctrlInLayer K (fun j => ∑ i : Fin D, W 0 i j * s0 i)
      (fun j => ∑ i : Fin D, Δ 0 i j * s0 i)).eval x q))
    (by omega) hB (fun j => (hd j).trans rfl)
  have hidx : 0 + r + 1 = r + 1 := by omega
  rw [hidx] at key
  exact key

/-! ## Main theorem -/

/-- The quantity bounding both pre-activations of site `k` and coordinate `j`. -/
private noncomputable def bndTerm {n D : ℕ} (s0 : Fin D → ℝ) (W Δ : ℕ → Fin D → Fin D → ℝ)
    (x : Fin n → ℝ) (k : ℕ) (j : Fin D) : ℝ :=
  |∑ i : Fin D, W k i j * ctrlState s0 W Δ x k i| +
    |∑ i : Fin D, Δ k i j * ctrlState s0 W Δ x k i|

private lemma bndTerm_nonneg {n D : ℕ} (s0 : Fin D → ℝ) (W Δ : ℕ → Fin D → Fin D → ℝ)
    (x : Fin n → ℝ) (k : ℕ) (j : Fin D) : 0 ≤ bndTerm s0 W Δ x k j :=
  add_nonneg (abs_nonneg _) (abs_nonneg _)

private lemma abs_le_bndTerm {n D : ℕ} (s0 : Fin D → ℝ) (W Δ : ℕ → Fin D → Fin D → ℝ)
    (x : Fin n → ℝ) (k : ℕ) (j : Fin D) :
    |∑ i : Fin D, W k i j * ctrlState s0 W Δ x k i| ≤ bndTerm s0 W Δ x k j ∧
      |∑ i : Fin D, Δ k i j * ctrlState s0 W Δ x k i| ≤ bndTerm s0 W Δ x k j := by
  unfold bndTerm
  exact ⟨le_add_of_nonneg_right (abs_nonneg _), le_add_of_nonneg_left (abs_nonneg _)⟩

/-- **Exact deep ReLU networks for matrix-product recurrences.** For every bit-controlled
linear recurrence on `ℝ^D` (in particular every real matrix-product state with bond
dimension `D`) and every number `r + 1` of sites, there is a ReLU network with `r + 1`
hidden layers of width at most `n + 2 D` whose output on every Boolean input
`v ∈ {0, 1}^n` is exactly the readout `∑ j, R j * s_{r+1}(v) j`. -/
theorem bit_recurrence_exact_relu {n D : ℕ} (s0 : Fin D → ℝ) (W Δ : ℕ → Fin D → Fin D → ℝ)
    (R : Fin D → ℝ) (r : ℕ) :
    ∃ net : Layer n 1, net.IsReLUMLP ∧ net.depth = r + 1 ∧ net.width ≤ n + (D + D) ∧
      ∀ v : Fin n → Fin 2,
        net.eval (fun i => ((v i : ℕ) : ℝ)) 0 =
          ∑ j : Fin D, R j * ctrlState s0 W Δ (fun i => ((v i : ℕ) : ℝ)) (r + 1) j := by
  obtain ⟨K, hK⟩ : ∃ K : ℝ, K = ∑ v : Fin n → Fin 2, ∑ k ∈ Finset.range (r + 1),
      ∑ j : Fin D, bndTerm s0 W Δ (fun i => ((v i : ℕ) : ℝ)) k j := ⟨_, rfl⟩
  have hle : ∀ (v : Fin n → Fin 2) (k : ℕ), k ≤ r → ∀ j : Fin D,
      bndTerm s0 W Δ (fun i => ((v i : ℕ) : ℝ)) k j ≤ K := by
    intro v k hk j
    have h1 : bndTerm s0 W Δ (fun i => ((v i : ℕ) : ℝ)) k j ≤
        ∑ j' : Fin D, bndTerm s0 W Δ (fun i => ((v i : ℕ) : ℝ)) k j' :=
      Finset.single_le_sum (f := fun j' : Fin D =>
        bndTerm s0 W Δ (fun i => ((v i : ℕ) : ℝ)) k j')
        (fun j' _ => bndTerm_nonneg s0 W Δ _ k j') (Finset.mem_univ j)
    have h2 : (∑ j' : Fin D, bndTerm s0 W Δ (fun i => ((v i : ℕ) : ℝ)) k j') ≤
        ∑ k' ∈ Finset.range (r + 1),
          ∑ j' : Fin D, bndTerm s0 W Δ (fun i => ((v i : ℕ) : ℝ)) k' j' :=
      Finset.single_le_sum (f := fun k' : ℕ =>
        ∑ j' : Fin D, bndTerm s0 W Δ (fun i => ((v i : ℕ) : ℝ)) k' j')
        (fun k' _ => Finset.sum_nonneg fun j' _ => bndTerm_nonneg s0 W Δ _ k' j')
        (Finset.mem_range.mpr (by omega))
    have h3 : (∑ k' ∈ Finset.range (r + 1),
        ∑ j' : Fin D, bndTerm s0 W Δ (fun i => ((v i : ℕ) : ℝ)) k' j') ≤ K := by
      rw [hK]
      exact Finset.single_le_sum (f := fun v' : Fin n → Fin 2 =>
        ∑ k' ∈ Finset.range (r + 1),
          ∑ j' : Fin D, bndTerm s0 W Δ (fun i => ((v' i : ℕ) : ℝ)) k' j')
        (fun v' _ => Finset.sum_nonneg fun k' _ => Finset.sum_nonneg fun j' _ =>
          bndTerm_nonneg s0 W Δ _ k' j')
        (Finset.mem_univ v)
    exact h1.trans (h2.trans h3)
  refine ⟨ctrlNet K s0 W Δ R r, ctrlNet_isReLUMLP K s0 W Δ R r, ctrlNet_depth K s0 W Δ R r,
    ctrlNet_width K s0 W Δ R r, fun v => ?_⟩
  refine ctrlNet_eval K s0 W Δ R _ (fun i => ?_) r (fun k hk j => ?_)
  · have hlt := (v i).isLt
    have h2 : (v i : ℕ) = 0 ∨ (v i : ℕ) = 1 := by omega
    rcases h2 with h | h
    · left
      rw [h]
      exact Nat.cast_zero
    · right
      rw [h]
      exact Nat.cast_one
  · have h := abs_le_bndTerm s0 W Δ (fun i => ((v i : ℕ) : ℝ)) k j
    exact ⟨h.1.trans (hle v k hk j), h.2.trans (hle v k hk j)⟩

end FNN
end RigorousNN
