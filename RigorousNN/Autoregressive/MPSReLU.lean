/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TensorialRNN
import RigorousNN.FNN.TensorNetworkReLU

/-!
# Matrix Product States as Exact Deep ReLU Networks

This file connects the open-boundary matrix product states of
`RigorousNN.Autoregressive.TensorialRNN` to the deep ReLU networks of
`RigorousNN.FNN.TensorNetworkReLU`.

1. **Realification** (`realify`, `realMat`, `realMat_sum`): a complex row vector in `ℂ^D`
   is stored as a real vector in `ℝ^{2D}`, and right multiplication by a complex matrix
   becomes a real linear map.
2. **Recurrence** (`ctrlState_openMPS`): the bit-controlled real recurrence with matrices
   `A_k^0` and `A_k^1 - A_k^0` reproduces the realified prefix vectors of the MPS.
3. **Main theorem** (`openMPS_exact_relu`): the real and imaginary parts of the amplitudes
   of every open-boundary MPS on `r + 1` qubits with bond dimension `D` are computed
   exactly, on all basis states, by standard deep ReLU networks with `r + 1` hidden layers
   of width at most `(r + 1) + 4 D`.
4. **Periodic MPS** (`periodicMPS_exact_relu`): the same holds for periodic
   translation-invariant MPS, with `D` replaced by `D^2`.
-/

open scoped BigOperators Matrix

namespace RigorousNN
namespace Autoregressive

open RigorousNN.NN

open FNN

/-! ## Realification -/

/-- A complex vector stored as its real parts followed by its imaginary parts. -/
def realify {D : ℕ} (c : Fin D → ℂ) : Fin (D + D) → ℝ :=
  Fin.append (fun i => (c i).re) (fun i => (c i).im)

/-- The real `2D × 2D` matrix of right multiplication of row vectors by a complex
`D × D` matrix, in the source-row / target-column convention of `ctrlState`. -/
def realMat {D : ℕ} (A : Matrix (Fin D) (Fin D) ℂ) : Fin (D + D) → Fin (D + D) → ℝ :=
  Fin.append (fun i => Fin.append (fun j => (A i j).re) (fun j => (A i j).im))
    (fun i => Fin.append (fun j => -(A i j).im) (fun j => (A i j).re))

lemma vecMul_re {D : ℕ} (c : Fin D → ℂ) (A : Matrix (Fin D) (Fin D) ℂ) (j : Fin D) :
    ((c ᵥ* A) j).re =
      (∑ i : Fin D, (A i j).re * (c i).re) + ∑ i : Fin D, -(A i j).im * (c i).im := by
  change (∑ i : Fin D, c i * A i j).re = _
  rw [Complex.re_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by rw [Complex.mul_re]; ring

lemma vecMul_im {D : ℕ} (c : Fin D → ℂ) (A : Matrix (Fin D) (Fin D) ℂ) (j : Fin D) :
    ((c ᵥ* A) j).im =
      (∑ i : Fin D, (A i j).im * (c i).re) + ∑ i : Fin D, (A i j).re * (c i).im := by
  change (∑ i : Fin D, c i * A i j).im = _
  rw [Complex.im_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by rw [Complex.mul_im]; ring

/-- Realification intertwines complex right multiplication with the real matrix. -/
lemma realMat_sum {D : ℕ} (A : Matrix (Fin D) (Fin D) ℂ) (c : Fin D → ℂ)
    (q : Fin (D + D)) :
    ∑ p : Fin (D + D), realMat A p q * realify c p = realify (c ᵥ* A) q := by
  rw [Fin.sum_univ_add]
  induction q using Fin.addCases with
  | left j =>
    simp only [realMat, realify, Fin.append_left, Fin.append_right]
    exact (vecMul_re c A j).symm
  | right j =>
    simp only [realMat, realify, Fin.append_left, Fin.append_right]
    exact (vecMul_im c A j).symm

lemma readout_re {D : ℕ} (h R : Fin D → ℂ) :
    ∑ q : Fin (D + D),
      (Fin.append (fun j => (R j).re) (fun j => -(R j).im) : Fin (D + D) → ℝ) q *
        realify h q = (dotProduct h R).re := by
  rw [Fin.sum_univ_add]
  simp only [realify, Fin.append_left, Fin.append_right]
  change _ = (∑ j : Fin D, h j * R j).re
  rw [Complex.re_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => by rw [Complex.mul_re]; ring

lemma readout_im {D : ℕ} (h R : Fin D → ℂ) :
    ∑ q : Fin (D + D),
      (Fin.append (fun j => (R j).im) (fun j => (R j).re) : Fin (D + D) → ℝ) q *
        realify h q = (dotProduct h R).im := by
  rw [Fin.sum_univ_add]
  simp only [realify, Fin.append_left, Fin.append_right]
  change _ = (∑ j : Fin D, h j * R j).im
  rw [Complex.im_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => by rw [Complex.mul_im]; ring

/-! ## The MPS recurrence -/

/-- The realified site matrix `A_k^b` of an open-boundary MPS, extended by zero to all
`k : ℕ`. -/
noncomputable def mpsW {n D : ℕ} (mps : OpenMPS n D) (b : Fin 2) (k : ℕ) :
    Fin (D + D) → Fin (D + D) → ℝ :=
  if h : k < n then realMat (mps.tensors ⟨k, h⟩ b) else fun _ _ => 0

/-- The bit-controlled recurrence with matrices `A_k^0` and `A_k^1 - A_k^0` computes the
realified prefix vectors of the MPS. -/
theorem ctrlState_openMPS {n D : ℕ} (mps : OpenMPS n D) (v : Fin n → Fin 2) :
    ∀ (k : ℕ) (hk : k ≤ n),
      ctrlState (realify mps.leftVec) (mpsW mps 0)
        (fun k i j => mpsW mps 1 k i j - mpsW mps 0 k i j)
        (fun i => ((v i : ℕ) : ℝ)) k = realify (mps.prefixVec v k hk)
  | 0, _ => rfl
  | k + 1, hk => by
    have hlt : k < n := hk
    have ih := ctrlState_openMPS mps v k (Nat.le_of_succ_le hk)
    funext q
    have hbit : bitAt (fun i => ((v i : ℕ) : ℝ)) k = ((v ⟨k, hlt⟩ : ℕ) : ℝ) :=
      bitAt_of_lt _ hlt
    have hval : (v ⟨k, hlt⟩ : ℕ) = 0 ∨ (v ⟨k, hlt⟩ : ℕ) = 1 := by
      have := (v ⟨k, hlt⟩).isLt
      omega
    have hstep := ctrlState_succ_of_bit (realify mps.leftVec) (mpsW mps 0) (mpsW mps 1)
      (fun i => ((v i : ℕ) : ℝ)) k q
    have hpre : mps.prefixVec v (k + 1) hk =
        mps.prefixVec v k (Nat.le_of_succ_le hk) ᵥ* mps.tensors ⟨k, hlt⟩ (v ⟨k, hlt⟩) := rfl
    rw [hpre, ← realMat_sum]
    rcases hval with h0 | h1
    · have hv : v ⟨k, hlt⟩ = 0 := Fin.ext h0
      rw [hstep.1 (by simp [hbit, h0]), ih, hv]
      simp [mpsW, hlt]
    · have hv : v ⟨k, hlt⟩ = 1 := Fin.ext h1
      rw [hstep.2 (by simp [hbit, h1]), ih, hv]
      simp [mpsW, hlt]

/-! ## Main theorem -/

/-- **Matrix product states are exact deep ReLU networks.** For every open-boundary MPS
on `r + 1` qubits with bond dimension `D` there are ReLU networks with `r + 1` hidden
layers of width at most `(r + 1) + 4 D` whose outputs on every computational basis state
`v` are exactly the real and the imaginary part of the amplitude `ψ(v)`. -/
theorem openMPS_exact_relu {r D : ℕ} (mps : OpenMPS (r + 1) D) :
    ∃ netRe netIm : Layer (r + 1) 1,
      (netRe.IsReLUMLP ∧ netRe.depth = r + 1 ∧ netRe.width ≤ (r + 1) + ((D + D) + (D + D))) ∧
      (netIm.IsReLUMLP ∧ netIm.depth = r + 1 ∧ netIm.width ≤ (r + 1) + ((D + D) + (D + D))) ∧
      ∀ v : Fin (r + 1) → Fin 2,
        netRe.eval (fun i => ((v i : ℕ) : ℝ)) 0 = (mps.eval v).re ∧
        netIm.eval (fun i => ((v i : ℕ) : ℝ)) 0 = (mps.eval v).im := by
  obtain ⟨netRe, hrRe, hdRe, hwRe, hRe⟩ := bit_recurrence_exact_relu (n := r + 1)
    (realify mps.leftVec) (mpsW mps 0) (fun k i j => mpsW mps 1 k i j - mpsW mps 0 k i j)
    (Fin.append (fun j => (mps.rightVec j).re) (fun j => -(mps.rightVec j).im)) r
  obtain ⟨netIm, hrIm, hdIm, hwIm, hIm⟩ := bit_recurrence_exact_relu (n := r + 1)
    (realify mps.leftVec) (mpsW mps 0) (fun k i j => mpsW mps 1 k i j - mpsW mps 0 k i j)
    (Fin.append (fun j => (mps.rightVec j).im) (fun j => (mps.rightVec j).re)) r
  refine ⟨netRe, netIm, ⟨hrRe, hdRe, hwRe⟩, ⟨hrIm, hdIm, hwIm⟩, fun v => ⟨?_, ?_⟩⟩
  · rw [hRe v, ctrlState_openMPS mps v (r + 1) le_rfl]
    exact readout_re _ _
  · rw [hIm v, ctrlState_openMPS mps v (r + 1) le_rfl]
    exact readout_im _ _

/-- **Periodic matrix product states are exact deep ReLU networks.** For every periodic
`TNLean` MPS tensor `T : MPSTensor 2 D` on `r + 1` sites there are ReLU networks with
`r + 1` hidden layers of width at most `(r + 1) + 4 D^2` whose outputs on every
computational basis state are exactly the real and the imaginary part of the amplitude. -/
theorem periodicMPS_exact_relu (r D : ℕ) (T : MPSTensor 2 D) :
    ∃ netRe netIm : Layer (r + 1) 1,
      (netRe.IsReLUMLP ∧ netRe.depth = r + 1 ∧
        netRe.width ≤ (r + 1) + ((D * D + D * D) + (D * D + D * D))) ∧
      (netIm.IsReLUMLP ∧ netIm.depth = r + 1 ∧
        netIm.width ≤ (r + 1) + ((D * D + D * D) + (D * D + D * D))) ∧
      ∀ v : Fin (r + 1) → Fin 2,
        netRe.eval (fun i => ((v i : ℕ) : ℝ)) 0 = (T.mpv v).re ∧
        netIm.eval (fun i => ((v i : ℕ) : ℝ)) 0 = (T.mpv v).im := by
  obtain ⟨rnn, _, hrnn⟩ := periodicMPS_to_linearTensorialRNN (r + 1) D T
  obtain ⟨netRe, netIm, hwRe, hwIm, h⟩ :=
    openMPS_exact_relu ((openMPSLinearRNNEquiv (r + 1) (D * D)).symm rnn)
  refine ⟨netRe, netIm, hwRe, hwIm, fun v => ?_⟩
  have he : ((openMPSLinearRNNEquiv (r + 1) (D * D)).symm rnn).eval v = T.mpv v := by
    rw [← openMPSLinearRNNEquiv_eval, Equiv.apply_symm_apply, hrnn v]
  rw [← he]
  exact h v

end Autoregressive
end RigorousNN
