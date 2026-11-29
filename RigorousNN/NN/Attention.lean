/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.NN.Layer

/-!
# Attention and sequence layers

Sequence-to-sequence modules in the style of `torch.nn.MultiheadAttention` and
`flax.linen.MultiHeadDotProductAttention`. A sequence of `T` tokens with `d` features is a
function `Fin T → Fin d → ℝ`.

## Main definitions

* `AttentionHead` — query, key and value matrices of one dot-product attention head. The
  usual temperature `1 / sqrt dk` is absorbed into the query matrix.
* `AttentionHead.attend` — masked softmax attention; `causalMask` and `fullMask` are the
  two standard masks.
* `AttentionHead.attendLinear` — masked linear attention: the raw scores are used as
  weights, without a softmax.
* `SeqLayer` — sequence layers: position-wise application of a `Layer`, multi-head softmax
  or linear attention with an output projection, positional embeddings, sequential
  composition and skip connections; `SeqLayer.transformerBlock` is the usual attention +
  feedforward block.
* `embedding` — token embedding lookup.

## Main results

* `AttentionHead.sum_weight` — attention weights are nonnegative and sum to one.
* `AttentionHead.attend_congr`, `AttentionHead.attendLinear_congr` — the output at
  position `t` depends only on token `t` and the tokens in its mask.
* `SeqLayer.eval_causal` — **autoregressive property**: for a causally masked stack, the
  output at position `t` depends only on the tokens at positions `≤ t`.
* `SeqLayer.eval_perm` — **permutation equivariance**: a stack with full attention masks
  and position-independent embeddings commutes with every permutation of the tokens.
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

/-- Token embedding lookup (`nn.Embedding`, `nn.Embed`). -/
def embedding {V : Type*} {d T : ℕ} (E : V → Fin d → ℝ) (tokens : Fin T → V) :
    Fin T → Fin d → ℝ :=
  fun t => E (tokens t)

/-- A sequence-to-sequence module on sequences of length `T`, mapping `d`-dimensional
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
  /-- Add a positional embedding. -/
  | addPos {d : ℕ} (P : Fin T → Fin d → ℝ) : SeqLayer T d d
  /-- Sequential composition. -/
  | seq {d e f : ℕ} (l₁ : SeqLayer T d e) (l₂ : SeqLayer T e f) : SeqLayer T d f
  /-- Skip connection. -/
  | residual {d : ℕ} (l : SeqLayer T d d) : SeqLayer T d d

namespace SeqLayer

variable {T : ℕ}

/-- The sequence map computed by a sequence layer. -/
noncomputable def eval : {d e : ℕ} → SeqLayer T d e → (Fin T → Fin d → ℝ) →
    (Fin T → Fin e → ℝ)
  | _, _, .pointwise l, X => fun t => l.eval (X t)
  | _, _, .attention mask heads WO, X =>
      fun t j => ∑ h, ∑ r, WO j h r * (heads h).attend mask X t r
  | _, _, .linearAttention mask heads WO, X =>
      fun t j => ∑ h, ∑ r, WO j h r * (heads h).attendLinear mask X t r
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

@[simp] lemma eval_seq {d e f : ℕ} (l₁ : SeqLayer T d e) (l₂ : SeqLayer T e f)
    (X : Fin T → Fin d → ℝ) : (seq l₁ l₂).eval X = l₂.eval (l₁.eval X) := rfl

@[simp] lemma eval_residual {d : ℕ} (l : SeqLayer T d d) (X : Fin T → Fin d → ℝ)
    (t : Fin T) (j : Fin d) : (residual l).eval X t j = X t j + l.eval X t j := rfl

@[simp] lemma eval_addPos {d : ℕ} (P : Fin T → Fin d → ℝ) (X : Fin T → Fin d → ℝ)
    (t : Fin T) (j : Fin d) : (addPos P).eval X t j = X t j + P t j := rfl

/-- The standard Transformer block: residual multi-head attention followed by a residual
position-wise feedforward layer. -/
def transformerBlock {d dk dv H : ℕ} (mask : Fin T → Finset (Fin T))
    (heads : Fin H → AttentionHead d dk dv) (WO : Fin d → Fin H → Fin dv → ℝ)
    (ffn : Layer d d) : SeqLayer T d d :=
  seq (residual (attention mask heads WO)) (residual (pointwise ffn))

/-- Number of real parameters of a sequence layer. -/
def numParams : {d e : ℕ} → SeqLayer T d e → ℕ
  | _, _, .pointwise l => l.numParams
  | d, e, @SeqLayer.attention _ _ dk dv _ H _ _ _ => H * (2 * dk * d + dv * d) + e * H * dv
  | d, e, @SeqLayer.linearAttention _ _ dk dv _ H _ _ _ =>
      H * (2 * dk * d + dv * d) + e * H * dv
  | d, _, .addPos _ => T * d
  | _, _, .seq l₁ l₂ => l₁.numParams + l₂.numParams
  | _, _, .residual l => l.numParams

/-! ## Causality -/

/-- Every attention mask only looks backwards: `mask t ⊆ {s | s ≤ t}`. -/
def IsCausal : {d e : ℕ} → SeqLayer T d e → Prop
  | _, _, .pointwise _ => True
  | _, _, .attention mask _ _ => ∀ t, mask t ⊆ Finset.Iic t
  | _, _, .linearAttention mask _ _ => ∀ t, mask t ⊆ Finset.Iic t
  | _, _, .addPos _ => True
  | _, _, .seq l₁ l₂ => l₁.IsCausal ∧ l₂.IsCausal
  | _, _, .residual l => l.IsCausal

/-- **Autoregressive property.** For a causally masked stack of sequence layers, the
output at position `t` depends only on the input tokens at positions `≤ t`. -/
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

/-! ## Permutation equivariance -/

/-- Every attention mask is full and every positional embedding is constant in the
position. -/
def IsPermEquivariant : {d e : ℕ} → SeqLayer T d e → Prop
  | _, _, .pointwise _ => True
  | _, _, .attention mask _ _ => mask = fullMask T
  | _, _, .linearAttention mask _ _ => mask = fullMask T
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

end SeqLayer

end NN
end RigorousNN
