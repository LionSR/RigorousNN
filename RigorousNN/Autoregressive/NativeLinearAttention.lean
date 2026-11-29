/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.NN.Attention
import RigorousNN.Autoregressive.AttentionSquaring

/-!
# Matrix products from the native signed attention layer

Full-mask linear attention is the projected matrix product used by the
regression and tied-iteration results. Three coordinate projections on packed
tokens also realize rectangular query, key and value arrays with one native head.
-/

namespace RigorousNN.Autoregressive.ParallelIteration

open NN Finset

/-- Applying a native linear head to a full sequence first projects all token
rows to queries, keys and values, then contracts their two matrix products. -/
theorem attendLinear_eq_rawHead {T d k o : ℕ} (h : AttentionHead d k o)
    (X : Fin T → Fin d → ℝ) :
    h.attendLinear (fullMask T) X = rawHead
      (Matrix.of fun i a => ∑ b, h.WQ a b * X i b)
      (Matrix.of fun i a => ∑ b, h.WK a b * X i b)
      (Matrix.of fun i a => ∑ b, h.WV a b * X i b) := by
  funext i r
  simp [AttentionHead.attendLinear, fullMask, AttentionHead.score, AttentionHead.value,
    rawHead, Matrix.mul_apply]

/-- Put query, key and value coordinates in consecutive blocks of a token. -/
def packQKV {dk dv : ℕ} (query key : Fin dk → ℝ) (value : Fin dv → ℝ) :
    Fin (dk + (dk + dv)) → ℝ :=
  Fin.append query (Fin.append key value)

/-- A single fixed head selects the three coordinate blocks. Its weights are
zero and one, irrespective of the number or contents of the tokens. -/
def projectionHead (k o : ℕ) : AttentionHead (k + (k + o)) k o where
  WQ a := packQKV (fun b => if a = b then 1 else 0) 0 0
  WK a := packQKV 0 (fun b => if a = b then 1 else 0) 0
  WV r := packQKV 0 0 (fun b => if r = b then 1 else 0)

/-- On aligned rows all three projections can share the same token sequence. -/
theorem packed_native_read {n k o : ℕ} (Q K : Matrix (Fin n) (Fin k) ℝ)
    (V : Matrix (Fin n) (Fin o) ℝ) :
    (projectionHead k o).attendLinear (fullMask n)
      (fun j => packQKV (Q j) (K j) (V j)) = rawHead Q K V := by
  funext i r
  simp [AttentionHead.attendLinear, fullMask, AttentionHead.score, AttentionHead.value,
    projectionHead, packQKV, Fin.sum_univ_add, ite_mul, rawHead, Matrix.mul_apply]

/-- Rebuilding the query and value blocks from the current iterate and retaining
the positional identity key block implements all tied squaring rounds. -/
theorem tied_native_square {n : ℕ} (M : Matrix (Fin n) (Fin n) ℝ) (t : ℕ) :
    (fun A : Matrix (Fin n) (Fin n) ℝ => (projectionHead n n).attendLinear (fullMask n)
      (fun j => packQKV (A j) ((1 : Matrix (Fin n) (Fin n) ℝ) j) (A j)))^[t] M =
      M ^ (2 ^ t) := by
  simp only [packed_native_read]
  exact tied_squareHead M t

/-- Fit separate query and data rows into one full-mask self-attention pass.
Query rows carry zero values and keys. The readout at every query row is
exactly the rectangular matrix product, even for empty key or feature axes. -/
theorem rectangular_native_read {m n k o : ℕ} (Q : Matrix (Fin m) (Fin k) ℝ)
    (K : Matrix (Fin n) (Fin k) ℝ) (V : Matrix (Fin n) (Fin o) ℝ) (i : Fin m) :
    (projectionHead k o).attendLinear (fullMask (m + n))
      (Fin.append (fun j => packQKV (Q j) 0 0) (fun j => packQKV 0 (K j) (V j)))
      (i.castAdd n) = rawHead Q K V i := by
  funext r
  simp [AttentionHead.attendLinear, fullMask, AttentionHead.score, AttentionHead.value,
    projectionHead, packQKV, Fin.sum_univ_add, ite_mul, rawHead, Matrix.mul_apply]

end RigorousNN.Autoregressive.ParallelIteration
