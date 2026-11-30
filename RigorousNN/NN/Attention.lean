/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.NN.Layer
import RigorousNN.NN.Recurrent

/-!
# Attention, convolutions, recurrences, and sequence layers

Native sequence-to-sequence modules in the style of `torch.nn` (`MultiheadAttention`,
`Conv1d`, `RNN`, `GRU`, `LSTM`, `TransformerEncoderLayer`) and `flax.nnx` / `flax.linen`.
A sequence of `T` tokens with `d` features is a function `Fin T → Fin d → ℝ`.

## Main definitions

* `AttentionHead` — query, key and value matrices of one dot-product attention head.
* `applyRoPE` — split-half rotary positional embedding (Su et al. 2021) with exact
  orthogonality, group composition, and relative-position inner product.
* `AttentionHead.attend`, `AttentionHead.attendLinear`, `AttentionHead.rotaryAttend` —
  masked softmax, linear, and rotary attention; `causalMask` and `fullMask`.
* `SeqLayer` — single native inductive family of sequence layers: token-wise `Layer`,
  multi-head softmax/linear/grouped-query/rotary attention, causal and circular 1D
  convolutions, native recurrent layers (`RNN`, `GRU`, `LSTM`), positional embeddings,
  sequential composition, and skip connections.
* `SeqLayer.transformerBlock`, `SeqLayer.preNormBlock`, `SeqLayer.postNormBlock`,
  `SeqLayer.llamaBlock`, `SeqLayer.stack` — native Transformer architectures.
* `globalAvgPool`, `globalMaxPool`, `shift1D` — sequence pooling and cyclic shifts.

## Main results

* `applyRoPE_sum_sq`, `applyRoPE_inner` — RoPE preserves Euclidean norms and reduces
  query-key dot products strictly to relative positions.
* `SeqLayer.eval_causal` — **universal autoregressive property**: holds automatically for
  any stack mixing causal attention, causal GQA, causal RoPE attention, causal 1D
  convolutions, and recurrent (`RNN`, `GRU`, `LSTM`) layers.
* `SeqLayer.eval_perm` — **permutation equivariance** for full-mask attention/GQA stacks.
* `SeqLayer.eval_shift` — **cyclic translation equivariance** for circular 1D convolutions
  and full-mask attention stacks.
* `globalAvgPool_seqLayer_perm_inv`, `globalAvgPool_seqLayer_shift_inv` — Deep Sets
  permutation invariance and CNN translation invariance.
-/

open scoped BigOperators

namespace RigorousNN
namespace NN

/-- One dot-product attention head on `d`-dimensional tokens, with key dimension `dk` and
value dimension `dv`. -/
structure AttentionHead (d dk dv : ℕ) where
  /-- Query matrix. -/
  WQ : Fin dk → Fin d → ℝ
  /-- Key matrix. -/
  WK : Fin dk → Fin d → ℝ
  /-- Value matrix. -/
  WV : Fin dv → Fin d → ℝ

/-- The causal mask: position `t` attends to positions `s ≤ t`. -/
def causalMask (T : ℕ) : Fin T → Finset (Fin T) := fun t => Finset.Iic t

/-- The full mask: every position attends to every position. -/
def fullMask (T : ℕ) : Fin T → Finset (Fin T) := fun _ => Finset.univ

lemma mem_causalMask {T : ℕ} {s t : Fin T} : s ∈ causalMask T t ↔ s ≤ t := Finset.mem_Iic

lemma self_mem_causalMask {T : ℕ} (t : Fin T) : t ∈ causalMask T t :=
  mem_causalMask.mpr le_rfl

namespace AttentionHead

variable {d dk dv T : ℕ}

/-- The attention score `⟨W_Q x, W_K y⟩` of a query token `x` against a key token `y`. -/
def score (h : AttentionHead d dk dv) (x y : Fin d → ℝ) : ℝ :=
  ∑ k, (∑ i, h.WQ k i * x i) * (∑ i, h.WK k i * y i)

/-- The value vector `W_V y` of a token. -/
def value (h : AttentionHead d dk dv) (y : Fin d → ℝ) : Fin dv → ℝ :=
  fun r => ∑ i, h.WV r i * y i

/-- The softmax attention weight that position `t` puts on position `s`. -/
noncomputable def weight (h : AttentionHead d dk dv) (mask : Fin T → Finset (Fin T))
    (X : Fin T → Fin d → ℝ) (t s : Fin T) : ℝ :=
  Real.exp (h.score (X t) (X s)) / ∑ u ∈ mask t, Real.exp (h.score (X t) (X u))

/-- Masked softmax attention: the output at position `t` is the weighted average of the
value vectors of the positions in `mask t`. -/
noncomputable def attend (h : AttentionHead d dk dv) (mask : Fin T → Finset (Fin T))
    (X : Fin T → Fin d → ℝ) : Fin T → Fin dv → ℝ :=
  fun t r => ∑ s ∈ mask t, h.weight mask X t s * h.value (X s) r

lemma weight_nonneg (h : AttentionHead d dk dv) (mask : Fin T → Finset (Fin T))
    (X : Fin T → Fin d → ℝ) (t s : Fin T) : 0 ≤ h.weight mask X t s :=
  div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)

/-- Attention weights over a nonempty mask sum to one. -/
theorem sum_weight (h : AttentionHead d dk dv) (mask : Fin T → Finset (Fin T))
    (X : Fin T → Fin d → ℝ) (t : Fin T) (hne : (mask t).Nonempty) :
    ∑ s ∈ mask t, h.weight mask X t s = 1 := by
  unfold weight
  rw [← Finset.sum_div]
  exact div_self (Finset.sum_pos (fun _ _ => Real.exp_pos _) hne).ne'

/-- **Locality of attention.** The output at position `t` depends only on token `t` and on
the tokens in `mask t`. -/
theorem attend_congr (h : AttentionHead d dk dv) (mask : Fin T → Finset (Fin T))
    {X X' : Fin T → Fin d → ℝ} {t : Fin T} (ht : X t = X' t)
    (hs : ∀ s ∈ mask t, X s = X' s) : h.attend mask X t = h.attend mask X' t := by
  funext r
  unfold attend weight
  have hden : ∑ u ∈ mask t, Real.exp (h.score (X t) (X u)) =
      ∑ u ∈ mask t, Real.exp (h.score (X' t) (X' u)) :=
    Finset.sum_congr rfl fun u hu => by rw [ht, hs u hu]
  rw [hden]
  exact Finset.sum_congr rfl fun s hs' => by rw [ht, hs s hs']

/-- With zero query matrix, attention is the plain average of the value vectors. -/
theorem attend_uniform (h : AttentionHead d dk dv) (hQ : h.WQ = 0)
    (mask : Fin T → Finset (Fin T)) (X : Fin T → Fin d → ℝ) (t : Fin T) (r : Fin dv) :
    h.attend mask X t r = (∑ s ∈ mask t, h.value (X s) r) / ((mask t).card : ℝ) := by
  have hscore : ∀ x y : Fin d → ℝ, h.score x y = 0 := by
    intro x y
    simp [score, hQ]
  unfold attend weight
  simp only [hscore, Real.exp_zero, Finset.sum_const, nsmul_eq_mul, mul_one]
  rw [Finset.sum_div]
  exact Finset.sum_congr rfl fun s _ => by ring

/-- **Permutation equivariance of full self-attention.** -/
theorem attend_perm (h : AttentionHead d dk dv) (π : Equiv.Perm (Fin T))
    (X : Fin T → Fin d → ℝ) :
    h.attend (fullMask T) (fun t => X (π t)) = fun t => h.attend (fullMask T) X (π t) := by
  funext t r
  unfold attend weight fullMask
  have hden : ∑ u, Real.exp (h.score (X (π t)) (X (π u))) =
      ∑ u, Real.exp (h.score (X (π t)) (X u)) :=
    Equiv.sum_comp π fun u => Real.exp (h.score (X (π t)) (X u))
  rw [hden]
  exact Equiv.sum_comp π fun s =>
    Real.exp (h.score (X (π t)) (X s)) / (∑ u, Real.exp (h.score (X (π t)) (X u))) *
      h.value (X s) r

/-! ### Linear attention -/

/-- Masked linear attention: the output at position `t` is the sum of the value vectors of
the positions in `mask t`, weighted by the raw attention scores (no softmax). -/
def attendLinear (h : AttentionHead d dk dv) (mask : Fin T → Finset (Fin T))
    (X : Fin T → Fin d → ℝ) : Fin T → Fin dv → ℝ :=
  fun t r => ∑ s ∈ mask t, h.score (X t) (X s) * h.value (X s) r

/-- **Locality of linear attention.** The output at position `t` depends only on token `t`
and on the tokens in `mask t`. -/
theorem attendLinear_congr (h : AttentionHead d dk dv) (mask : Fin T → Finset (Fin T))
    {X X' : Fin T → Fin d → ℝ} {t : Fin T} (ht : X t = X' t)
    (hs : ∀ s ∈ mask t, X s = X' s) :
    h.attendLinear mask X t = h.attendLinear mask X' t := by
  funext r
  unfold attendLinear
  exact Finset.sum_congr rfl fun s hs' => by rw [ht, hs s hs']

/-- **Permutation equivariance of full linear self-attention.** -/
theorem attendLinear_perm (h : AttentionHead d dk dv) (π : Equiv.Perm (Fin T))
    (X : Fin T → Fin d → ℝ) :
    h.attendLinear (fullMask T) (fun t => X (π t)) =
      fun t => h.attendLinear (fullMask T) X (π t) := by
  funext t r
  unfold attendLinear fullMask
  exact Equiv.sum_comp π fun s => h.score (X (π t)) (X s) * h.value (X s) r

end AttentionHead

/-! ## Rotary positional embeddings (RoPE) -/

/-- Split-half rotary positional embedding (Su et al. 2021): rotates each coordinate pair
`(x_k, x_{m+k})` by angle `pos · freqs k`. -/
noncomputable def applyRoPE {m : ℕ} (freqs : Fin m → ℝ) (pos : ℝ) (x : Fin (m + m) → ℝ) :
    Fin (m + m) → ℝ :=
  Fin.append
    (fun k => x (Fin.castAdd m k) * Real.cos (pos * freqs k) -
      x (Fin.natAdd m k) * Real.sin (pos * freqs k))
    (fun k => x (Fin.castAdd m k) * Real.sin (pos * freqs k) +
      x (Fin.natAdd m k) * Real.cos (pos * freqs k))

/-- RoPE at position `0` is the identity. -/
lemma applyRoPE_zero {m : ℕ} (freqs : Fin m → ℝ) (x : Fin (m + m) → ℝ) :
    applyRoPE freqs 0 x = x := by
  funext i
  refine Fin.addCases (fun k => ?_) (fun k => ?_) i
  · simp only [applyRoPE, Fin.append_left, zero_mul, Real.cos_zero, Real.sin_zero, mul_one,
      mul_zero, sub_zero]
  · simp only [applyRoPE, Fin.append_right, zero_mul, Real.cos_zero, Real.sin_zero, mul_one,
      mul_zero, zero_add]

/-- **Group law of RoPE.** Applying position `q` then position `p` equals applying `p + q`. -/
theorem applyRoPE_add {m : ℕ} (freqs : Fin m → ℝ) (p q : ℝ) (x : Fin (m + m) → ℝ) :
    applyRoPE freqs p (applyRoPE freqs q x) = applyRoPE freqs (p + q) x := by
  funext i
  refine Fin.addCases (fun k => ?_) (fun k => ?_) i
  · simp only [applyRoPE, Fin.append_left, Fin.append_right, add_mul, Real.cos_add, Real.sin_add]
    ring
  · simp only [applyRoPE, Fin.append_left, Fin.append_right, add_mul, Real.cos_add, Real.sin_add]
    ring

/-- **Orthogonality of RoPE.** Rotating a vector preserves its squared Euclidean norm. -/
theorem applyRoPE_sum_sq {m : ℕ} (freqs : Fin m → ℝ) (p : ℝ) (x : Fin (m + m) → ℝ) :
    ∑ i : Fin (m + m), (applyRoPE freqs p x i) ^ 2 = ∑ i : Fin (m + m), (x i) ^ 2 := by
  simp only [Fin.sum_univ_add, applyRoPE, Fin.append_left, Fin.append_right]
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  have hc := Real.cos_sq_add_sin_sq (p * freqs k)
  linear_combination ((x (Fin.castAdd m k)) ^ 2 + (x (Fin.natAdd m k)) ^ 2) * hc

/-- **Relative-position inner product of RoPE.** The inner product of rotated query and key
vectors depends only on their position difference `p - r`. -/
theorem applyRoPE_inner {m : ℕ} (freqs : Fin m → ℝ) (p r : ℝ) (q k : Fin (m + m) → ℝ) :
    ∑ i : Fin (m + m), applyRoPE freqs p q i * applyRoPE freqs r k i =
      ∑ i : Fin (m + m), applyRoPE freqs (p - r) q i * k i := by
  simp only [Fin.sum_univ_add, applyRoPE, Fin.append_left, Fin.append_right]
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hcos : Real.cos ((p - r) * freqs j) =
      Real.cos (p * freqs j) * Real.cos (r * freqs j) +
      Real.sin (p * freqs j) * Real.sin (r * freqs j) := by
    rw [sub_mul, Real.cos_sub]
  have hsin : Real.sin ((p - r) * freqs j) =
      Real.sin (p * freqs j) * Real.cos (r * freqs j) -
      Real.cos (p * freqs j) * Real.sin (r * freqs j) := by
    rw [sub_mul, Real.sin_sub]
  rw [hcos, hsin]
  ring

namespace AttentionHead

variable {d m dv T : ℕ}

/-- Rotary attention score `⟨RoPE(pt, W_Q x), RoPE(ps, W_K y)⟩`. -/
noncomputable def rotaryScore (h : AttentionHead d (m + m) dv) (freqs : Fin m → ℝ)
    (pt ps : ℝ) (x y : Fin d → ℝ) : ℝ :=
  ∑ k : Fin (m + m),
    applyRoPE freqs pt (fun i => ∑ a, h.WQ i a * x a) k *
      applyRoPE freqs ps (fun i => ∑ a, h.WK i a * y a) k

/-- Rotary attention scores depend only on the relative displacement `pt - ps`. -/
theorem rotaryScore_eq_relative (h : AttentionHead d (m + m) dv) (freqs : Fin m → ℝ)
    (pt ps : ℝ) (x y : Fin d → ℝ) :
    h.rotaryScore freqs pt ps x y = h.rotaryScore freqs (pt - ps) 0 x y := by
  unfold rotaryScore
  rw [applyRoPE_inner, applyRoPE_zero]

/-- Masked rotary softmax attention weight. -/
noncomputable def rotaryWeight (h : AttentionHead d (m + m) dv) (freqs : Fin m → ℝ)
    (mask : Fin T → Finset (Fin T)) (X : Fin T → Fin d → ℝ) (t s : Fin T) : ℝ :=
  Real.exp (h.rotaryScore freqs (t.1 : ℝ) (s.1 : ℝ) (X t) (X s)) /
    ∑ u ∈ mask t, Real.exp (h.rotaryScore freqs (t.1 : ℝ) (u.1 : ℝ) (X t) (X u))

/-- Masked rotary softmax attention output. -/
noncomputable def rotaryAttend (h : AttentionHead d (m + m) dv) (freqs : Fin m → ℝ)
    (mask : Fin T → Finset (Fin T)) (X : Fin T → Fin d → ℝ) : Fin T → Fin dv → ℝ :=
  fun t r => ∑ s ∈ mask t, h.rotaryWeight freqs mask X t s * h.value (X s) r

/-- **Locality of rotary attention.** The output at position `t` depends only on token `t`
and on the tokens in `mask t`. -/
theorem rotaryAttend_congr (h : AttentionHead d (m + m) dv) (freqs : Fin m → ℝ)
    (mask : Fin T → Finset (Fin T)) {X X' : Fin T → Fin d → ℝ} {t : Fin T}
    (ht : X t = X' t) (hs : ∀ s ∈ mask t, X s = X' s) :
    h.rotaryAttend freqs mask X t = h.rotaryAttend freqs mask X' t := by
  funext r
  unfold rotaryAttend rotaryWeight
  have hden : ∑ u ∈ mask t, Real.exp (h.rotaryScore freqs (t.1 : ℝ) (u.1 : ℝ) (X t) (X u)) =
      ∑ u ∈ mask t, Real.exp (h.rotaryScore freqs (t.1 : ℝ) (u.1 : ℝ) (X' t) (X' u)) :=
    Finset.sum_congr rfl fun u hu => by rw [ht, hs u hu]
  rw [hden]
  exact Finset.sum_congr rfl fun s hs' => by rw [ht, hs s hs']

end AttentionHead

/-! ## Cyclic shifts and global sequence pooling -/

/-- Cyclic shift of a length-`T` sequence by offset `s`. -/
def shift1D {T d : ℕ} (s : ℕ) (X : Fin T → Fin d → ℝ) : Fin T → Fin d → ℝ :=
  fun t => X ⟨(t.1 + s) % T, Nat.mod_lt _ (Fin.pos t)⟩

/-- Cyclic shift by `s` as a permutation of `Fin T`. -/
def shiftPerm (T s : ℕ) : Equiv.Perm (Fin T) where
  toFun t := ⟨(t.1 + s) % T, Nat.mod_lt _ (Fin.pos t)⟩
  invFun t := ⟨(t.1 + (T - s % T)) % T, Nat.mod_lt _ (Fin.pos t)⟩
  left_inv t := by
    ext
    dsimp only
    have hT : 0 < T := Fin.pos t
    have hmod : s % T < T := Nat.mod_lt s hT
    have hdiv := Nat.div_add_mod s T
    calc ((t.1 + s) % T + (T - s % T)) % T
        = (t.1 + s + (T - s % T)) % T := Nat.mod_add_mod _ _ _
      _ = (t.1 + T + T * (s / T)) % T := by congr 1; omega
      _ = (t.1 + T) % T := Nat.add_mul_mod_self_left _ _ _
      _ = t.1 % T := Nat.add_mod_right _ _
      _ = t.1 := Nat.mod_eq_of_lt t.2
  right_inv t := by
    ext
    dsimp only
    have hT : 0 < T := Fin.pos t
    have hmod : s % T < T := Nat.mod_lt s hT
    have hdiv := Nat.div_add_mod s T
    calc ((t.1 + (T - s % T)) % T + s) % T
        = (t.1 + (T - s % T) + s) % T := Nat.mod_add_mod _ _ _
      _ = (t.1 + T + T * (s / T)) % T := by congr 1; omega
      _ = (t.1 + T) % T := Nat.add_mul_mod_self_left _ _ _
      _ = t.1 % T := Nat.add_mod_right _ _
      _ = t.1 := Nat.mod_eq_of_lt t.2

lemma shift1D_eq_perm {T d : ℕ} (s : ℕ) (X : Fin T → Fin d → ℝ) :
    shift1D s X = fun t => X (shiftPerm T s t) := rfl

/-- Global average pooling across sequence positions (`AdaptiveAvgPool1d(1)`). -/
noncomputable def globalAvgPool {T d : ℕ} (X : Fin T → Fin d → ℝ) : Fin d → ℝ :=
  fun c => (∑ t : Fin T, X t c) / (T : ℝ)

/-- Global max pooling across sequence positions (`AdaptiveMaxPool1d(1)`). -/
def globalMaxPool {T d : ℕ} [NeZero T] (X : Fin T → Fin d → ℝ) : Fin d → ℝ :=
  fun c => Finset.univ.sup' Finset.univ_nonempty fun t : Fin T => X t c

/-- Global average pooling is permutation invariant. -/
lemma globalAvgPool_perm {T d : ℕ} (π : Equiv.Perm (Fin T)) (X : Fin T → Fin d → ℝ) :
    globalAvgPool (fun t => X (π t)) = globalAvgPool X := by
  funext c
  unfold globalAvgPool
  rw [Equiv.sum_comp π (fun t => X t c)]

/-- Global max pooling is permutation invariant. -/
lemma globalMaxPool_perm {T d : ℕ} [NeZero T] (π : Equiv.Perm (Fin T)) (X : Fin T → Fin d → ℝ) :
    globalMaxPool (fun t => X (π t)) = globalMaxPool X := by
  funext c
  unfold globalMaxPool
  apply le_antisymm
  · refine Finset.sup'_le _ _ fun t _ => Finset.le_sup' (fun u : Fin T => X u c) (Finset.mem_univ _)
  · refine Finset.sup'_le _ _ fun t _ => ?_
    have h := Finset.le_sup' (f := fun u : Fin T => X (π u) c) (Finset.mem_univ (π.symm t))
    simpa only [Equiv.apply_symm_apply] using h

/-- Global average pooling is cyclic-shift invariant. -/
lemma globalAvgPool_shift {T d : ℕ} (s : ℕ) (X : Fin T → Fin d → ℝ) :
    globalAvgPool (shift1D s X) = globalAvgPool X :=
  globalAvgPool_perm (shiftPerm T s) X

/-- Global max pooling is cyclic-shift invariant. -/
lemma globalMaxPool_shift {T d : ℕ} [NeZero T] (s : ℕ) (X : Fin T → Fin d → ℝ) :
    globalMaxPool (shift1D s X) = globalMaxPool X :=
  globalMaxPool_perm (shiftPerm T s) X

/-- Token embedding lookup (`nn.Embedding`, `nn.Embed`). -/
def embedding {V : Type*} {d T : ℕ} (E : V → Fin d → ℝ) (tokens : Fin T → V) :
    Fin T → Fin d → ℝ :=
  fun t => E (tokens t)

/-- A native sequence-to-sequence module on sequences of length `T`, mapping `d`-dimensional
tokens to `e`-dimensional tokens. -/
inductive SeqLayer (T : ℕ) : ℕ → ℕ → Type
  /-- Apply a feedforward layer to every token separately. -/
  | pointwise {d e : ℕ} (l : Layer d e) : SeqLayer T d e
  /-- Multi-head attention: `H` heads followed by an output projection `WO`. -/
  | attention {d dk dv e H : ℕ} (mask : Fin T → Finset (Fin T))
      (heads : Fin H → AttentionHead d dk dv) (WO : Fin e → Fin H → Fin dv → ℝ) :
      SeqLayer T d e
  /-- Multi-head linear attention (raw scores as weights, no softmax): `H` heads followed
  by an output projection `WO`. -/
  | linearAttention {d dk dv e H : ℕ} (mask : Fin T → Finset (Fin T))
      (heads : Fin H → AttentionHead d dk dv) (WO : Fin e → Fin H → Fin dv → ℝ) :
      SeqLayer T d e
  /-- Grouped-query attention (`H` query heads sharing `G` key/value heads via `groupOf`,
  Ainslie et al. 2023; `G = 1` is multi-query attention). -/
  | gqa {d dk dv e H G : ℕ} (mask : Fin T → Finset (Fin T)) (groupOf : Fin H → Fin G)
      (WQ : Fin H → Fin dk → Fin d → ℝ) (WK : Fin G → Fin dk → Fin d → ℝ)
      (WV : Fin G → Fin dv → Fin d → ℝ) (WO : Fin e → Fin H → Fin dv → ℝ) :
      SeqLayer T d e
  /-- Multi-head rotary dot-product attention (RoPE, Su et al. 2021). -/
  | rotaryAttention {d m dv e H : ℕ} (mask : Fin T → Finset (Fin T)) (freqs : Fin m → ℝ)
      (heads : Fin H → AttentionHead d (m + m) dv) (WO : Fin e → Fin H → Fin dv → ℝ) :
      SeqLayer T d e
  /-- 1D convolution (`nn.Conv1d`, `flax.nnx.Conv`): causal zero-padded when `causal = true`,
  circular translation-equivariant when `causal = false`. -/
  | conv1D {d e k : ℕ} (causal : Bool) (W : Fin e → Fin d → Fin k → ℝ) (bias : Fin e → ℝ) :
      SeqLayer T d e
  /-- Native recurrent sequence layer (`nn.RNN`, `nn.GRU`, `nn.LSTM`, `flax.linen.scan`). -/
  | recurrent {d h : ℕ} (cell : RecurrentCell d h) (init : cell.State) : SeqLayer T d h
  /-- Add a positional embedding. -/
  | addPos {d : ℕ} (P : Fin T → Fin d → ℝ) : SeqLayer T d d
  /-- Sequential composition. -/
  | seq {d e f : ℕ} (l₁ : SeqLayer T d e) (l₂ : SeqLayer T e f) : SeqLayer T d f
  /-- Skip connection. -/
  | residual {d : ℕ} (l : SeqLayer T d d) : SeqLayer T d d

namespace SeqLayer

variable {T : ℕ}

@[inherit_doc] scoped infixl:65 " ⨟ " => SeqLayer.seq

/-- The sequence map computed by a sequence layer. -/
noncomputable def eval : {d e : ℕ} → SeqLayer T d e → (Fin T → Fin d → ℝ) →
    (Fin T → Fin e → ℝ)
  | _, _, .pointwise l, X => fun t => l.eval (X t)
  | _, _, .attention mask heads WO, X =>
      fun t j => ∑ h, ∑ r, WO j h r * (heads h).attend mask X t r
  | _, _, .linearAttention mask heads WO, X =>
      fun t j => ∑ h, ∑ r, WO j h r * (heads h).attendLinear mask X t r
  | _, _, .gqa mask groupOf WQ WK WV WO, X =>
      fun t j => ∑ h, ∑ r,
        WO j h r * (AttentionHead.mk (WQ h) (WK (groupOf h)) (WV (groupOf h))).attend mask X t r
  | _, _, .rotaryAttention mask freqs heads WO, X =>
      fun t j => ∑ h, ∑ r, WO j h r * (heads h).rotaryAttend freqs mask X t r
  | _, _, .conv1D true W bias, X =>
      fun t o => (∑ c, ∑ r, if h : r.1 ≤ t.1 then W o c r * X ⟨t.1 - r.1, by omega⟩ c else 0) +
        bias o
  | _, _, .conv1D false W bias, X =>
      fun t o => (∑ c, ∑ r, W o c r * X ⟨(t.1 + r.1) % T, Nat.mod_lt _ (Fin.pos t)⟩ c) + bias o
  | _, _, .recurrent cell init, X => (cell.unroll init X).2
  | _, _, .addPos P, X => fun t j => X t j + P t j
  | _, _, .seq l₁ l₂, X => l₂.eval (l₁.eval X)
  | _, _, .residual l, X => fun t j => X t j + l.eval X t j

@[simp] lemma eval_pointwise {d e : ℕ} (l : Layer d e) (X : Fin T → Fin d → ℝ) (t : Fin T) :
    (pointwise l : SeqLayer T d e).eval X t = l.eval (X t) := rfl

lemma eval_attention {d dk dv e H : ℕ} (mask : Fin T → Finset (Fin T))
    (heads : Fin H → AttentionHead d dk dv) (WO : Fin e → Fin H → Fin dv → ℝ)
    (X : Fin T → Fin d → ℝ) (t : Fin T) (j : Fin e) :
    (attention mask heads WO).eval X t j =
      ∑ h, ∑ r, WO j h r * (heads h).attend mask X t r := rfl

lemma eval_linearAttention {d dk dv e H : ℕ} (mask : Fin T → Finset (Fin T))
    (heads : Fin H → AttentionHead d dk dv) (WO : Fin e → Fin H → Fin dv → ℝ)
    (X : Fin T → Fin d → ℝ) (t : Fin T) (j : Fin e) :
    (linearAttention mask heads WO).eval X t j =
      ∑ h, ∑ r, WO j h r * (heads h).attendLinear mask X t r := rfl

/-- Grouped-query attention evaluates identically to standard multi-head attention with
repeated key/value heads. -/
lemma eval_gqa_eq_attention {d dk dv e H G : ℕ} (mask : Fin T → Finset (Fin T))
    (groupOf : Fin H → Fin G) (WQ : Fin H → Fin dk → Fin d → ℝ)
    (WK : Fin G → Fin dk → Fin d → ℝ) (WV : Fin G → Fin dv → Fin d → ℝ)
    (WO : Fin e → Fin H → Fin dv → ℝ) :
    (gqa mask groupOf WQ WK WV WO).eval =
      (attention mask (fun h => ⟨WQ h, WK (groupOf h), WV (groupOf h)⟩) WO).eval := rfl

@[simp] lemma eval_recurrent {d h : ℕ} (cell : RecurrentCell d h) (init : cell.State)
    (X : Fin T → Fin d → ℝ) :
    (recurrent cell init : SeqLayer T d h).eval X = (cell.unroll init X).2 := rfl

@[simp] lemma eval_seq {d e f : ℕ} (l₁ : SeqLayer T d e) (l₂ : SeqLayer T e f)
    (X : Fin T → Fin d → ℝ) : (seq l₁ l₂).eval X = l₂.eval (l₁.eval X) := rfl

@[simp] lemma eval_residual {d : ℕ} (l : SeqLayer T d d) (X : Fin T → Fin d → ℝ)
    (t : Fin T) (j : Fin d) : (residual l).eval X t j = X t j + l.eval X t j := rfl

@[simp] lemma eval_addPos {d : ℕ} (P : Fin T → Fin d → ℝ) (X : Fin T → Fin d → ℝ)
    (t : Fin T) (j : Fin d) : (addPos P).eval X t j = X t j + P t j := rfl

/-- A kernel-size-1 convolution (causal or circular) equals a pointwise dense layer. -/
theorem eval_conv1D_kernelOne {d e : ℕ} (causal : Bool) (W : Fin e → Fin d → Fin 1 → ℝ)
    (bias : Fin e → ℝ) (X : Fin T → Fin d → ℝ) :
    (conv1D causal W bias : SeqLayer T d e).eval X =
      (pointwise (Layer.dense (fun o c => W o c 0) bias)).eval X := by
  cases causal
  · funext t o
    simp [eval, Nat.mod_eq_of_lt t.2]
  · funext t o
    simp [eval]

/-! ## Native builders (stacks, convolutions, recurrences, Transformer blocks) -/

/-- Causal 1D convolution (`nn.Conv1d` with left zero padding). -/
def causalConv1D {d e k : ℕ} (W : Fin e → Fin d → Fin k → ℝ) (bias : Fin e → ℝ) :
    SeqLayer T d e := conv1D true W bias

/-- Circular translation-equivariant 1D convolution. -/
def circularConv1D {d e k : ℕ} (W : Fin e → Fin d → Fin k → ℝ) (bias : Fin e → ℝ) :
    SeqLayer T d e := conv1D false W bias

/-- Multi-query attention (Shazeer 2019): `G = 1` shared key/value head across `H` queries. -/
def mqa {d dk dv e H : ℕ} (mask : Fin T → Finset (Fin T))
    (WQ : Fin H → Fin dk → Fin d → ℝ) (WK : Fin dk → Fin d → ℝ)
    (WV : Fin dv → Fin d → ℝ) (WO : Fin e → Fin H → Fin dv → ℝ) : SeqLayer T d e :=
  gqa mask (fun _ => (0 : Fin 1)) WQ (fun _ => WK) (fun _ => WV) WO

/-- Native Elman RNN sequence layer (`nn.RNN`). -/
def rnn {d h : ℕ} (Wih : Fin h → Fin d → ℝ) (Whh : Fin h → Fin h → ℝ) (b : Fin h → ℝ)
    (h₀ : Fin h → ℝ := 0) : SeqLayer T d h :=
  recurrent (.rnn Wih Whh b) h₀

/-- Native GRU sequence layer (`nn.GRU`). -/
def gru {d h : ℕ}
    (WzX : Fin h → Fin d → ℝ) (WzH : Fin h → Fin h → ℝ) (bz : Fin h → ℝ)
    (WrX : Fin h → Fin d → ℝ) (WrH : Fin h → Fin h → ℝ) (br : Fin h → ℝ)
    (WnX : Fin h → Fin d → ℝ) (WnH : Fin h → Fin h → ℝ) (bn : Fin h → ℝ)
    (h₀ : Fin h → ℝ := 0) : SeqLayer T d h :=
  recurrent (.gru WzX WzH bz WrX WrH br WnX WnH bn) h₀

/-- Native LSTM sequence layer (`nn.LSTM`). -/
def lstm {d h : ℕ}
    (WiX : Fin h → Fin d → ℝ) (WiH : Fin h → Fin h → ℝ) (bi : Fin h → ℝ)
    (WfX : Fin h → Fin d → ℝ) (WfH : Fin h → Fin h → ℝ) (bf : Fin h → ℝ)
    (WgX : Fin h → Fin d → ℝ) (WgH : Fin h → Fin h → ℝ) (bg : Fin h → ℝ)
    (WoX : Fin h → Fin d → ℝ) (WoH : Fin h → Fin h → ℝ) (bo : Fin h → ℝ)
    (init : (Fin h → ℝ) × (Fin h → ℝ) := (0, 0)) : SeqLayer T d h :=
  recurrent (.lstm WiX WiH bi WfX WfH bf WgX WgH bg WoX WoH bo) init

/-- Sequential stack of sequence layers (`nn.ModuleList` / `nn.TransformerEncoder`). -/
def stack {d : ℕ} : List (SeqLayer T d d) → SeqLayer T d d
  | [] => pointwise Layer.identity
  | l :: ls => seq l (stack ls)

/-- The standard Transformer block: residual multi-head attention followed by a residual
position-wise feedforward layer. -/
def transformerBlock {d dk dv H : ℕ} (mask : Fin T → Finset (Fin T))
    (heads : Fin H → AttentionHead d dk dv) (WO : Fin d → Fin H → Fin dv → ℝ)
    (ffn : Layer d d) : SeqLayer T d d :=
  seq (residual (attention mask heads WO)) (residual (pointwise ffn))

/-- Pre-Norm Transformer block (`TransformerEncoderLayer(norm_first=True)`, GPT-2 style). -/
def preNormBlock {d dk dv H : ℕ} (mask : Fin T → Finset (Fin T))
    (γ₁ β₁ γ₂ β₂ : Fin d → ℝ) (ε : ℝ)
    (heads : Fin H → AttentionHead d dk dv) (WO : Fin d → Fin H → Fin dv → ℝ)
    (ffn : Layer d d) : SeqLayer T d d :=
  seq (residual (seq (pointwise (Layer.layerNorm γ₁ β₁ ε)) (attention mask heads WO)))
    (residual (seq (pointwise (Layer.layerNorm γ₂ β₂ ε)) (pointwise ffn)))

/-- Post-Norm Transformer block (`TransformerEncoderLayer(norm_first=False)`, Vaswani style). -/
def postNormBlock {d dk dv H : ℕ} (mask : Fin T → Finset (Fin T))
    (γ₁ β₁ γ₂ β₂ : Fin d → ℝ) (ε : ℝ)
    (heads : Fin H → AttentionHead d dk dv) (WO : Fin d → Fin H → Fin dv → ℝ)
    (ffn : Layer d d) : SeqLayer T d d :=
  seq (seq (residual (attention mask heads WO)) (pointwise (Layer.layerNorm γ₁ β₁ ε)))
    (seq (residual (pointwise ffn)) (pointwise (Layer.layerNorm γ₂ β₂ ε)))

/-- Modern LLaMA-style block: Pre-RMSNorm + RoPE Attention + Residual, followed by
Pre-RMSNorm + SwiGLU FFN + Residual, natively a `SeqLayer T d d`. -/
noncomputable def llamaBlock {d m dv H h : ℕ} (mask : Fin T → Finset (Fin T))
    (γ₁ γ₂ : Fin d → ℝ) (ε : ℝ) (freqs : Fin m → ℝ)
    (heads : Fin H → AttentionHead d (m + m) dv) (WO : Fin d → Fin H → Fin dv → ℝ)
    (Wgate Wup : Fin h → Fin d → ℝ) (Wdown : Fin d → Fin h → ℝ) : SeqLayer T d d :=
  seq (residual (seq (pointwise (Layer.rmsNorm γ₁ ε)) (rotaryAttention mask freqs heads WO)))
    (residual (seq (pointwise (Layer.rmsNorm γ₂ ε))
      (pointwise (Layer.gatedFFN NN.silu Wgate Wup Wdown))))

/-- Number of real parameters of a sequence layer. -/
def numParams : {d e : ℕ} → SeqLayer T d e → ℕ
  | _, _, .pointwise l => l.numParams
  | d, e, @SeqLayer.attention _ _ dk dv _ H _ _ _ => H * (2 * dk * d + dv * d) + e * H * dv
  | d, e, @SeqLayer.linearAttention _ _ dk dv _ H _ _ _ =>
      H * (2 * dk * d + dv * d) + e * H * dv
  | d, e, @SeqLayer.gqa _ _ dk dv _ H G _ _ _ _ _ _ =>
      H * dk * d + G * (dk * d + dv * d) + e * H * dv
  | d, e, @SeqLayer.rotaryAttention _ _ m dv _ H _ _ _ _ =>
      H * (2 * (m + m) * d + dv * d) + e * H * dv
  | d, e, @SeqLayer.conv1D _ _ _ k _ _ _ => e * d * k + e
  | _, _, .recurrent cell _ => cell.numParams
  | d, _, .addPos _ => T * d
  | _, _, .seq l₁ l₂ => l₁.numParams + l₂.numParams
  | _, _, .residual l => l.numParams

/-- When `G < H` and `d, dk + dv > 0`, grouped-query attention uses strictly fewer parameters
than standard multi-head attention with the same query/output dimensions. -/
theorem numParams_gqa_lt_attention {d dk dv e H G : ℕ} (hGH : G < H)
    (hd : 0 < d) (hkv : 0 < dk + dv)
    (mask : Fin T → Finset (Fin T)) (groupOf : Fin H → Fin G)
    (WQ : Fin H → Fin dk → Fin d → ℝ) (WK : Fin G → Fin dk → Fin d → ℝ)
    (WV : Fin G → Fin dv → Fin d → ℝ) (WO : Fin e → Fin H → Fin dv → ℝ) :
    (gqa mask groupOf WQ WK WV WO).numParams <
      (attention mask (fun h => ⟨WQ h, WK (groupOf h), WV (groupOf h)⟩) WO).numParams := by
  simp only [numParams]
  have hkv_d : 0 < dk * d + dv * d := by
    rw [← Nat.add_mul]
    exact Nat.mul_pos hkv hd
  have hmul : G * (dk * d + dv * d) < H * (dk * d + dv * d) :=
    Nat.mul_lt_mul_of_pos_right hGH hkv_d
  have hsplit : H * (2 * dk * d + dv * d) = H * dk * d + H * (dk * d + dv * d) := by ring
  omega

/-! ## Causality -/

/-- Every attention mask looks backwards, every convolution is causal, and recurrent layers
are inherently causal. -/
def IsCausal : {d e : ℕ} → SeqLayer T d e → Prop
  | _, _, .pointwise _ => True
  | _, _, .attention mask _ _ => ∀ t, mask t ⊆ Finset.Iic t
  | _, _, .linearAttention mask _ _ => ∀ t, mask t ⊆ Finset.Iic t
  | _, _, .gqa mask _ _ _ _ _ => ∀ t, mask t ⊆ Finset.Iic t
  | _, _, .rotaryAttention mask _ _ _ => ∀ t, mask t ⊆ Finset.Iic t
  | _, _, .conv1D causal _ _ => causal = true
  | _, _, .recurrent _ _ => True
  | _, _, .addPos _ => True
  | _, _, .seq l₁ l₂ => l₁.IsCausal ∧ l₂.IsCausal
  | _, _, .residual l => l.IsCausal

/-- **Autoregressive property.** For a causally masked stack of sequence layers (mixing
attention, GQA, RoPE, causal convolutions, and RNN/GRU/LSTM cells), the output at position
`t` depends only on the input tokens at positions `≤ t`. -/
theorem eval_causal {d e : ℕ} (l : SeqLayer T d e) (h : l.IsCausal) :
    ∀ {X X' : Fin T → Fin d → ℝ} (t : Fin T), (∀ s ≤ t, X s = X' s) →
      l.eval X t = l.eval X' t := by
  induction l with
  | pointwise l =>
    intro X X' t hX
    exact congrArg l.eval (hX t le_rfl)
  | attention mask heads WO =>
    intro X X' t hX
    have hmask : ∀ t, mask t ⊆ Finset.Iic t := h
    funext j
    change ∑ h, ∑ r, WO j h r * (heads h).attend mask X t r =
      ∑ h, ∑ r, WO j h r * (heads h).attend mask X' t r
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [(heads k).attend_congr mask (hX t le_rfl)
      (fun s hs => hX s (Finset.mem_Iic.mp (hmask t hs)))]
  | linearAttention mask heads WO =>
    intro X X' t hX
    have hmask : ∀ t, mask t ⊆ Finset.Iic t := h
    funext j
    change ∑ h, ∑ r, WO j h r * (heads h).attendLinear mask X t r =
      ∑ h, ∑ r, WO j h r * (heads h).attendLinear mask X' t r
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [(heads k).attendLinear_congr mask (hX t le_rfl)
      (fun s hs => hX s (Finset.mem_Iic.mp (hmask t hs)))]
  | gqa mask groupOf WQ WK WV WO =>
    intro X X' t hX
    have hmask : ∀ t, mask t ⊆ Finset.Iic t := h
    funext j
    change ∑ h, ∑ r, WO j h r *
        (AttentionHead.mk (WQ h) (WK (groupOf h)) (WV (groupOf h))).attend mask X t r =
      ∑ h, ∑ r, WO j h r *
        (AttentionHead.mk (WQ h) (WK (groupOf h)) (WV (groupOf h))).attend mask X' t r
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [(AttentionHead.mk (WQ k) (WK (groupOf k)) (WV (groupOf k))).attend_congr mask (hX t le_rfl)
      (fun s hs => hX s (Finset.mem_Iic.mp (hmask t hs)))]
  | rotaryAttention mask freqs heads WO =>
    intro X X' t hX
    have hmask : ∀ t, mask t ⊆ Finset.Iic t := h
    funext j
    change ∑ h, ∑ r, WO j h r * (heads h).rotaryAttend freqs mask X t r =
      ∑ h, ∑ r, WO j h r * (heads h).rotaryAttend freqs mask X' t r
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [(heads k).rotaryAttend_congr freqs mask (hX t le_rfl)
      (fun s hs => hX s (Finset.mem_Iic.mp (hmask t hs)))]
  | conv1D causal W bias =>
    intro X X' t hX
    have hc : causal = true := h
    subst hc
    funext o
    simp only [eval]
    congr 1
    refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun r _ => ?_
    split_ifs with hrt
    · have hle : (⟨t.1 - r.1, by omega⟩ : Fin T) ≤ t := Fin.le_def.mpr (Nat.sub_le t.1 r.1)
      rw [hX _ hle]
    · rfl
  | recurrent cell init =>
    intro X X' t hX
    exact cell.unroll_causal init t hX
  | addPos P =>
    intro X X' t hX
    funext j
    change X t j + P t j = X' t j + P t j
    rw [hX t le_rfl]
  | seq l₁ l₂ ih₁ ih₂ =>
    intro X X' t hX
    exact ih₂ h.2 t fun s hs => ih₁ h.1 s fun u hu => hX u (hu.trans hs)
  | residual l ih =>
    intro X X' t hX
    funext j
    change X t j + l.eval X t j = X' t j + l.eval X' t j
    rw [hX t le_rfl, ih h t hX]

/-- A Transformer block with the causal mask is causal. -/
lemma transformerBlock_isCausal {d dk dv H : ℕ} (heads : Fin H → AttentionHead d dk dv)
    (WO : Fin d → Fin H → Fin dv → ℝ) (ffn : Layer d d) :
    (transformerBlock (causalMask T) heads WO ffn).IsCausal :=
  ⟨fun _ => Finset.Subset.refl _, trivial⟩

lemma preNormBlock_isCausal {d dk dv H : ℕ} (γ₁ β₁ γ₂ β₂ : Fin d → ℝ) (ε : ℝ)
    (heads : Fin H → AttentionHead d dk dv) (WO : Fin d → Fin H → Fin dv → ℝ)
    (ffn : Layer d d) :
    (preNormBlock (causalMask T) γ₁ β₁ γ₂ β₂ ε heads WO ffn).IsCausal :=
  ⟨⟨trivial, fun _ => Finset.Subset.refl _⟩, ⟨trivial, trivial⟩⟩

lemma postNormBlock_isCausal {d dk dv H : ℕ} (γ₁ β₁ γ₂ β₂ : Fin d → ℝ) (ε : ℝ)
    (heads : Fin H → AttentionHead d dk dv) (WO : Fin d → Fin H → Fin dv → ℝ)
    (ffn : Layer d d) :
    (postNormBlock (causalMask T) γ₁ β₁ γ₂ β₂ ε heads WO ffn).IsCausal :=
  ⟨⟨fun _ => Finset.Subset.refl _, trivial⟩, ⟨trivial, trivial⟩⟩

lemma llamaBlock_isCausal {d m dv H h : ℕ} (γ₁ γ₂ : Fin d → ℝ) (ε : ℝ) (freqs : Fin m → ℝ)
    (heads : Fin H → AttentionHead d (m + m) dv) (WO : Fin d → Fin H → Fin dv → ℝ)
    (Wgate Wup : Fin h → Fin d → ℝ) (Wdown : Fin d → Fin h → ℝ) :
    (llamaBlock (causalMask T) γ₁ γ₂ ε freqs heads WO Wgate Wup Wdown).IsCausal :=
  ⟨⟨trivial, fun _ => Finset.Subset.refl _⟩, ⟨trivial, trivial⟩⟩

lemma isCausal_stack {d : ℕ} {ls : List (SeqLayer T d d)} (h : ∀ l ∈ ls, l.IsCausal) :
    (stack ls).IsCausal := by
  induction ls with
  | nil => trivial
  | cons l ls ih =>
    exact ⟨h l List.mem_cons_self, ih fun l' hl' => h l' (List.mem_cons_of_mem _ hl')⟩

/-! ## Permutation equivariance -/

/-- Every attention/GQA mask is full and every positional embedding is constant. -/
def IsPermEquivariant : {d e : ℕ} → SeqLayer T d e → Prop
  | _, _, .pointwise _ => True
  | _, _, .attention mask _ _ => mask = fullMask T
  | _, _, .linearAttention mask _ _ => mask = fullMask T
  | _, _, .gqa mask _ _ _ _ _ => mask = fullMask T
  | _, _, .rotaryAttention _ _ _ _ => False
  | _, _, .conv1D _ _ _ => False
  | _, _, .recurrent _ _ => False
  | _, _, .addPos P => ∀ t t', P t = P t'
  | _, _, .seq l₁ l₂ => l₁.IsPermEquivariant ∧ l₂.IsPermEquivariant
  | _, _, .residual l => l.IsPermEquivariant

/-- **Permutation equivariance.** A stack of sequence layers with full attention masks and
no position-dependent embedding commutes with every permutation of the tokens. -/
theorem eval_perm {d e : ℕ} (l : SeqLayer T d e) (h : l.IsPermEquivariant)
    (π : Equiv.Perm (Fin T)) :
    ∀ X : Fin T → Fin d → ℝ, l.eval (fun t => X (π t)) = fun t => l.eval X (π t) := by
  induction l with
  | pointwise l => intro X; rfl
  | attention mask heads WO =>
    intro X
    have hmask : mask = fullMask T := h
    subst hmask
    funext t j
    change ∑ h, ∑ r, WO j h r * (heads h).attend (fullMask T) (fun t => X (π t)) t r =
      ∑ h, ∑ r, WO j h r * (heads h).attend (fullMask T) X (π t) r
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [(heads k).attend_perm π X]
  | linearAttention mask heads WO =>
    intro X
    have hmask : mask = fullMask T := h
    subst hmask
    funext t j
    change ∑ h, ∑ r, WO j h r *
        (heads h).attendLinear (fullMask T) (fun t => X (π t)) t r =
      ∑ h, ∑ r, WO j h r * (heads h).attendLinear (fullMask T) X (π t) r
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [(heads k).attendLinear_perm π X]
  | gqa mask groupOf WQ WK WV WO =>
    intro X
    have hmask : mask = fullMask T := h
    subst hmask
    funext t j
    change ∑ h, ∑ r, WO j h r *
        (AttentionHead.mk (WQ h) (WK (groupOf h)) (WV (groupOf h))).attend
          (fullMask T) (fun t => X (π t)) t r =
      ∑ h, ∑ r, WO j h r *
        (AttentionHead.mk (WQ h) (WK (groupOf h)) (WV (groupOf h))).attend
          (fullMask T) X (π t) r
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [(AttentionHead.mk (WQ k) (WK (groupOf k)) (WV (groupOf k))).attend_perm π X]
  | rotaryAttention _ _ _ _ => exact absurd h id
  | conv1D _ _ _ => exact absurd h id
  | recurrent _ _ => exact absurd h id
  | addPos P =>
    intro X
    have hP : ∀ t t', P t = P t' := h
    funext t j
    change X (π t) j + P t j = X (π t) j + P (π t) j
    rw [hP t (π t)]
  | seq l₁ l₂ ih₁ ih₂ =>
    intro X
    change l₂.eval (l₁.eval fun t => X (π t)) = fun t => l₂.eval (l₁.eval X) (π t)
    rw [ih₁ h.1 X]
    exact ih₂ h.2 (l₁.eval X)
  | residual l ih =>
    intro X
    funext t j
    change X (π t) j + l.eval (fun t => X (π t)) t j = X (π t) j + l.eval X (π t) j
    rw [ih h X]

/-- A Transformer block with the full mask is permutation equivariant. -/
lemma transformerBlock_isPermEquivariant {d dk dv H : ℕ}
    (heads : Fin H → AttentionHead d dk dv) (WO : Fin d → Fin H → Fin dv → ℝ)
    (ffn : Layer d d) : (transformerBlock (fullMask T) heads WO ffn).IsPermEquivariant :=
  ⟨rfl, trivial⟩

lemma preNormBlock_isPermEquivariant {d dk dv H : ℕ} (γ₁ β₁ γ₂ β₂ : Fin d → ℝ) (ε : ℝ)
    (heads : Fin H → AttentionHead d dk dv) (WO : Fin d → Fin H → Fin dv → ℝ)
    (ffn : Layer d d) :
    (preNormBlock (fullMask T) γ₁ β₁ γ₂ β₂ ε heads WO ffn).IsPermEquivariant :=
  ⟨⟨trivial, rfl⟩, ⟨trivial, trivial⟩⟩

lemma isPermEquivariant_stack {d : ℕ} {ls : List (SeqLayer T d d)}
    (h : ∀ l ∈ ls, l.IsPermEquivariant) : (stack ls).IsPermEquivariant := by
  induction ls with
  | nil => trivial
  | cons l ls ih =>
    exact ⟨h l List.mem_cons_self, ih fun l' hl' => h l' (List.mem_cons_of_mem _ hl')⟩

/-! ## Cyclic translation equivariance -/

/-- Every convolution is circular, every attention/GQA mask is full, and every positional
embedding is constant. -/
def IsShiftEquivariant : {d e : ℕ} → SeqLayer T d e → Prop
  | _, _, .pointwise _ => True
  | _, _, .attention mask _ _ => mask = fullMask T
  | _, _, .linearAttention mask _ _ => mask = fullMask T
  | _, _, .gqa mask _ _ _ _ _ => mask = fullMask T
  | _, _, .rotaryAttention _ _ _ _ => False
  | _, _, .conv1D causal _ _ => causal = false
  | _, _, .recurrent _ _ => False
  | _, _, .addPos P => ∀ t t', P t = P t'
  | _, _, .seq l₁ l₂ => l₁.IsShiftEquivariant ∧ l₂.IsShiftEquivariant
  | _, _, .residual l => l.IsShiftEquivariant

/-- **Cyclic translation equivariance.** Circular 1D convolutions, full-mask attention,
and their compositions with pointwise layers and skip connections commute with cyclic
shifts `shift1D`. -/
theorem eval_shift {d e : ℕ} (l : SeqLayer T d e) (h : l.IsShiftEquivariant) (s : ℕ) :
    ∀ X : Fin T → Fin d → ℝ, l.eval (shift1D s X) = shift1D s (l.eval X) := by
  induction l with
  | pointwise l => intro X; rfl
  | attention mask heads WO =>
    intro X
    exact eval_perm (attention mask heads WO) h (shiftPerm T s) X
  | linearAttention mask heads WO =>
    intro X
    exact eval_perm (linearAttention mask heads WO) h (shiftPerm T s) X
  | gqa mask groupOf WQ WK WV WO =>
    intro X
    exact eval_perm (gqa mask groupOf WQ WK WV WO) h (shiftPerm T s) X
  | rotaryAttention _ _ _ _ => exact absurd h id
  | conv1D causal W bias =>
    intro X
    have hc : causal = false := h
    subst hc
    funext t o
    simp only [eval, shift1D]
    congr 1
    refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun r _ => ?_
    congr 2
    ext
    dsimp only
    rw [Nat.mod_add_mod, Nat.mod_add_mod, Nat.add_right_comm]
  | recurrent _ _ => exact absurd h id
  | addPos P =>
    intro X
    exact eval_perm (addPos P) h (shiftPerm T s) X
  | seq l₁ l₂ ih₁ ih₂ =>
    intro X
    change l₂.eval (l₁.eval (shift1D s X)) = shift1D s (l₂.eval (l₁.eval X))
    rw [ih₁ h.1 X, ih₂ h.2 (l₁.eval X)]
  | residual l ih =>
    intro X
    funext t j
    change shift1D s X t j + l.eval (shift1D s X) t j =
      shift1D s X t j + shift1D s (l.eval X) t j
    rw [ih h X]

end SeqLayer

/-! ## Global pooling invariances (Deep Sets and CNNs) -/

/-- **Deep Sets / Set Transformer invariance:** any permutation-equivariant sequence stack
followed by global average pooling is strictly permutation invariant. -/
theorem globalAvgPool_seqLayer_perm_inv {T d e : ℕ} (l : SeqLayer T d e)
    (h : l.IsPermEquivariant) (π : Equiv.Perm (Fin T)) (X : Fin T → Fin d → ℝ) :
    globalAvgPool (l.eval (fun t => X (π t))) = globalAvgPool (l.eval X) := by
  rw [l.eval_perm h π X, globalAvgPool_perm]

/-- Any permutation-equivariant sequence stack followed by global max pooling is strictly
permutation invariant. -/
theorem globalMaxPool_seqLayer_perm_inv {T d e : ℕ} [NeZero T] (l : SeqLayer T d e)
    (h : l.IsPermEquivariant) (π : Equiv.Perm (Fin T)) (X : Fin T → Fin d → ℝ) :
    globalMaxPool (l.eval (fun t => X (π t))) = globalMaxPool (l.eval X) := by
  rw [l.eval_perm h π X, globalMaxPool_perm]

/-- **CNN translation invariance:** any shift-equivariant sequence stack (such as circular
1D convolutions with pointwise activations and skip connections) followed by global average
pooling is strictly translation invariant. -/
theorem globalAvgPool_seqLayer_shift_inv {T d e : ℕ} (l : SeqLayer T d e)
    (h : l.IsShiftEquivariant) (s : ℕ) (X : Fin T → Fin d → ℝ) :
    globalAvgPool (l.eval (shift1D s X)) = globalAvgPool (l.eval X) := by
  rw [l.eval_shift h s X, globalAvgPool_shift]

/-- Any shift-equivariant sequence stack followed by global max pooling is strictly
translation invariant. -/
theorem globalMaxPool_seqLayer_shift_inv {T d e : ℕ} [NeZero T] (l : SeqLayer T d e)
    (h : l.IsShiftEquivariant) (s : ℕ) (X : Fin T → Fin d → ℝ) :
    globalMaxPool (l.eval (shift1D s X)) = globalMaxPool (l.eval X) := by
  rw [l.eval_shift h s X, globalMaxPool_shift]

end NN
end RigorousNN
