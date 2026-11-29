/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.UniformRetrieval
public import Mathlib.Data.Nat.Log

/-!
# Shared softmax layers for data-dependent pointer jumping

Each token stores a pointer in binary. A linear combination of its current bits
forms the next query address. All output bits use one attention distribution.
The same two-coordinate head and coordinatewise two-ReLU readout can be reused
for any number of rounds. Its keys are the fixed pairs (position, position²).
-/

@[expose] public section

namespace RigorousNN.Autoregressive.PointerJump

open scoped BigOperators
open Matrix

/-- Least-significant bit first, as in the positional base-two expansion. -/
def digits {n b : ℕ} (hsize : n ≤ 2 ^ b) (a : Fin n) : Fin b → Fin 2 :=
  finFunctionFinEquiv.symm (a.castLE hsize)

/-- Positionwise linear decoding of an address from real bit coordinates. -/
noncomputable def address {b : ℕ} (v : Fin b → ℝ) : ℝ :=
  ∑ k, v k * 2 ^ k.val

theorem address_digits {n b : ℕ} (hsize : n ≤ 2 ^ b) (a : Fin n) :
    address (fun k => ((digits hsize a k).val : ℝ)) = a.val := by
  have h := finFunctionFinEquiv_apply (digits hsize a)
  rw [digits, Equiv.apply_symm_apply] at h
  have hnat : (∑ k, (digits hsize a k).val * 2 ^ k.val) = a.val := h.symm
  simpa only [address, Nat.cast_sum, Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat] using
    congrArg (fun z : ℕ => (z : ℝ)) hnat

/-- Dense dot-product score matrix of a single bidirectional head. Its query
depends affinely on the current token's pointer coordinates. -/
noncomputable def scores {n b : ℕ} (state : Fin n → Fin b → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  (Matrix.of fun i => ![2 * Real.log 7 * address (state i), -Real.log 7]) *
    (Matrix.of fun j : Fin n => ![(j.val : ℝ), (j.val : ℝ)^2]).transpose

/-- The same row of normalized weights is applied to every value channel. -/
noncomputable def raw {n b : ℕ} {κ : Type*} (state : Fin n → Fin b → ℝ)
    (value : Fin n → κ → ℝ) (i : Fin n) (c : κ) : ℝ :=
  ∑ j, Attention.softmax (scores state) i j * value j c

/-- Two ReLU hinges, constant on the regions below 1/3 and above 2/3. -/
noncomputable def clip (x : ℝ) : ℝ := bitRamp (3 * x / 2 - 1 / 4)

/-- A shared positionwise readout. The perturbation can depend on the token,
the value channel and the entire input to this round. -/
noncomputable def route {n b : ℕ} {κ : Type*} (state : Fin n → Fin b → ℝ)
    (value err : Fin n → κ → ℝ) (i : Fin n) (c : κ) : ℝ :=
  clip (raw state value i c + err i c)

/-- Real binary representation of an entire arbitrary finite successor map. -/
noncomputable def encode {n b : ℕ} (hsize : n ≤ 2 ^ b) (f : Fin n → Fin n)
    (i : Fin n) (k : Fin b) : ℝ := (digits hsize (f i) k).val

theorem scores_encode {n b : ℕ} (hsize : n ≤ 2 ^ b) (f : Fin n → Fin n) (i j : Fin n) :
    scores (encode hsize f) i j = Attention.positionalScores n (Real.log 7) (f i) j := by
  have ha : address (encode hsize f i) = (f i).val := address_digits _ _
  simp only [scores, Attention.positionalScores, Matrix.mul_apply, Matrix.of_apply, ha]

/-- The scalar average in each bit channel is an actual positional softmax
read whose requested row is chosen by the input pointer. -/
theorem raw_encode {n b : ℕ} {κ : Type*} (hsize : n ≤ 2 ^ b) (f : Fin n → Fin n)
    (v : Fin n → κ → Fin 2) (i : Fin n) (c : κ) :
    raw (encode hsize f) (fun j t => ((v j t).val : ℝ)) i c =
      Attention.bitRead (fun j => decide (v j c = 1)) (f i) := by
  have hv (j : Fin n) : (if decide (v j c = 1) then (1 : ℝ) else 0) = (v j c).val := by
    have h : v j c = 0 ∨ v j c = 1 := by omega
    rcases h with h | h <;> simp [h]
  simp only [raw, Attention.bitRead, Matrix.mulVec, dotProduct, Attention.softmax, scores_encode,
    Matrix.of_apply, hv]

/-- Uniform geometric concentration and the two hinge plateaus correct a
perturbation of size 1/12 in a bit-valued softmax read. -/
theorem clip_corrects_noise {n : ℕ} (v : Fin n → Fin 2) (a : Fin n) (e : ℝ)
    (he : |e| ≤ 1 / 12) :
    clip (Attention.bitRead (fun j => decide (v j = 1)) a + e) = (v a).val := by
  unfold clip
  let bits := fun j => decide (v j = 1)
  have hm := Attention.bitRead_margin bits a
  obtain ⟨hlo, hhi⟩ := abs_le.mp he
  change bitRamp (3 * (Attention.bitRead bits a + e) / 2 - 1 / 4) = _
  have hbit : v a = 0 ∨ v a = 1 := by omega
  rcases hbit with h | h
  · have hb : bits a = false := by simp [bits, h]
    simp only [h, Fin.val_zero, Nat.cast_zero]
    exact bitRamp_of_le_quarter (by linarith [hm.2 hb])
  · have hb : bits a = true := by simp [bits, h]
    simp only [h, Fin.val_one, Nat.cast_one]
    exact bitRamp_of_three_quarters_le (by linarith [hm.1 hb])

/-- One softmax distribution routes arbitrarily many binary value coordinates.
Any coordinatewise error of at most 1/12 in the raw averages is corrected. -/
theorem route_exact {n b : ℕ} {κ : Type*} (hsize : n ≤ 2 ^ b) (f : Fin n → Fin n)
    (v : Fin n → κ → Fin 2) (err : Fin n → κ → ℝ) (herr : ∀ i c, |err i c| ≤ 1 / 12) :
    route (encode hsize f) (fun j c => ((v j c).val : ℝ)) err =
      fun i c => ((v (f i) c).val : ℝ) := by
  funext i c
  unfold route
  rw [raw_encode]
  exact clip_corrects_noise (fun j => v j c) (f i) _ (herr i c)

/-- One parallel pointer-jumping layer. Its unprojected values are precisely
the input pointer bits. -/
noncomputable def layer {n b : ℕ} (state err : Fin n → Fin b → ℝ) :=
  route state state err

theorem layer_square {n b : ℕ} (hsize : n ≤ 2 ^ b) (f : Fin n → Fin n)
    (err : Fin n → Fin b → ℝ) (herr : ∀ i c, |err i c| ≤ 1 / 12) :
    layer (encode hsize f) err = encode hsize (f ∘ f) :=
  route_exact hsize f (fun j => digits hsize (f j)) err herr

/-- Reuse the same layer, allowing independent perturbations in each round. -/
noncomputable def run {n b : ℕ} (initial : Fin n → Fin b → ℝ)
    (err : ℕ → Fin n → Fin b → ℝ) : ℕ → Fin n → Fin b → ℝ
  | 0 => initial
  | r + 1 => layer (run initial err r) (err r)

/-- After r tied layers every token holds its 2^r-th successor. There is
no assumption of acyclicity and no accumulation of the admitted errors. -/
theorem run_doubles {n b : ℕ} (hsize : n ≤ 2 ^ b) (f : Fin n → Fin n)
    (err : ℕ → Fin n → Fin b → ℝ) (herr : ∀ t i c, |err t i c| ≤ 1 / 12) (r : ℕ) :
    run (encode hsize f) err r = encode hsize (f^[2 ^ r]) := by
  induction r with
  | zero => simp [run]
  | succ r ih =>
    rw [run, ih, layer_square hsize _ _ (herr r), pow_succ, Nat.mul_two, Function.iterate_add]

/-- If every node reaches a fixed root by time h, all roots are available in
parallel after ceil(log2 h) rounds, including h=0 and h=1. -/
theorem forest_roots {n b h : ℕ} (hsize : n ≤ 2 ^ b) (f root : Fin n → Fin n)
    (hroot : ∀ i, f^[h] i = root i) (hfixed : ∀ i, f (root i) = root i)
    (err : ℕ → Fin n → Fin b → ℝ) (herr : ∀ t i c, |err t i c| ≤ 1 / 12) :
    run (encode hsize f) err (Nat.clog 2 h) = encode hsize root := by
  rw [run_doubles hsize f err herr]
  congr 1
  funext i
  have hh := Nat.le_pow_clog (by decide : 1 < 2) h
  obtain ⟨extra, he⟩ := Nat.exists_eq_add_of_le hh
  rw [he, Nat.add_comm h extra, Function.iterate_add_apply, hroot,
    Function.iterate_fixed (hfixed i)]

end RigorousNN.Autoregressive.PointerJump
