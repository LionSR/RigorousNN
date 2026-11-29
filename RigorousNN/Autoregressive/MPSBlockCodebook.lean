/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.MPSCodebookLower

/-! # Simultaneous length and bond-dimension lower bounds for MPS compression -/

namespace RigorousNN.Autoregressive.MPSPrecision

open Matrix Finset MPSPreparation
open ManyBody (interval mem_interval)
open scoped BigOperators Matrix

noncomputable section

variable {d D n k b : ℕ}

/-- A boundary entry of a product of square site tensors has an open MPS
representation with the same cap. Each prefix unfolding factors through the bond. -/
private theorem rep_eval_entry (A : MPSChainTensor d D n) (hn : 0 < n) (z : Fin D) :
    HasOBCRep D (fun w => MPSChainTensor.eval A w z z) := by
  apply (hasOBCRep_iff_cutRank_le hn (Nat.zero_lt_of_lt z.isLt)).mpr
  intro k
  have hk : k.val ≤ n := Nat.le_of_lt_succ k.isLt
  let L (σ : ManyBody.RegionConfig (fun _ : Fin n => Fin d) (interval n 0 k)) :=
    (List.ofFn fun p : Fin k.val => A (p.castLE hk)
      (σ ⟨p.castLE hk, mem_interval.mpr ⟨Nat.zero_le _, p.isLt⟩⟩)).prod
  let R (τ : ManyBody.ComplConfig (fun _ : Fin n => Fin d) (interval n 0 k)) :=
    (List.ofFn fun q : Fin (n - k.val) => A ⟨k.val + q.val, by omega⟩
      (τ ⟨⟨k.val + q.val, by omega⟩, fun h => by have := (mem_interval.mp h).2; simp at this⟩)).prod
  change (ManyBody.cutMatrix _ _).rank ≤ D
  have he : ManyBody.cutMatrix (interval n 0 k) (fun w => MPSChainTensor.eval A w z z) =
      Matrix.of (fun u i => L u z i) * Matrix.of (fun i v => R v i z) := by
    ext u v
    rw [ManyBody.cutMatrix_apply, eval_cutEquiv_symm _ hk]
    rfl
  rw [he]
  exact (Matrix.rank_mul_le_left _ _).trans
    ((Matrix.rank_le_card_width _).trans_eq (Fintype.card_fin D))

private theorem eval_append (A : MPSChainTensor d D n) (B : MPSChainTensor d D k)
    (u : Fin n → Fin d) (v : Fin k → Fin d) :
    MPSChainTensor.eval (Fin.append A B) (Fin.append u v) =
    MPSChainTensor.eval A u * MPSChainTensor.eval B v := by
  have h : (fun j => Fin.append A B j (Fin.append u v j)) =
      Fin.append (fun i => A i (u i)) (fun i => B i (v i)) := by
    funext i
    refine Fin.addCases (fun _ => ?_) (fun _ => ?_) i <;> simp
  simp only [MPSChainTensor.eval_eq_prod_ofFn, h, List.ofFn_fin_append, List.prod_append]

/-- Juxtaposing two open chains multiplies coefficients and keeps the bond cap. -/
theorem exists_append_chain (A : OBCChainTensor d D n) (B : OBCChainTensor d D (k + 1)) :
    ∃ S : OBCChainTensor d D (n + (k + 1)), ∀ u v,
      S.coeff (Fin.append u v) = A.coeff u * B.coeff v := by
  let z : Fin D := ⟨0, A.bondBound_pos⟩
  obtain ⟨S, hS⟩ := rep_eval_entry (Fin.append A.zeroPad B.zeroPad) (by omega) z
  refine ⟨S, fun u v => ?_⟩
  rw [← hS, A.coeff_eq_eval_zeroPad, B.coeff_eq_eval_zeroPad]
  change MPSChainTensor.eval (Fin.append A.zeroPad B.zeroPad) (Fin.append u v) z z = _
  rw [eval_append, Matrix.mul_apply, sum_eq_single z]
  · intro j _ hj
    suffices h : MPSChainTensor.eval B.zeroPad v j z = 0 by rw [h, mul_zero]
    rw [MPSChainTensor.eval_succ, Matrix.mul_apply]
    apply sum_eq_zero
    intro l _
    apply mul_eq_zero_of_left
    apply Matrix.zeroPad_apply_eq_zero
    intro hl
    have : j.val < B.bondDim 0 := hl.1
    rw [B.left_dim] at this
    exact hj (Fin.ext (Nat.lt_one_iff.mp this))
  · simp

private def blocks (d k : ℕ) : (b : ℕ) →
    (Fin b → Fin k → Fin d) ≃ (Fin (k * b) → Fin d)
  | 0 => by rw [Nat.mul_zero]; exact Equiv.ofUnique _ _
  | b + 1 => ((Fin.snocEquiv (fun _ : Fin (b + 1) => Fin k → Fin d)).symm.trans
      (Equiv.prodComm _ _)).trans
      ((Equiv.prodCongr (blocks d k b) (Equiv.refl _)).trans (Fin.appendEquiv _ _))

private theorem block_product (k b : ℕ) (hD : 0 < D)
    (T : Fin b → OBCChainTensor d D (k + 1)) :
    ∃ S : OBCChainTensor d D ((k + 1) * b), ∀ w,
      S.coeff (blocks d (k + 1) b w) = ∏ i, (T i).coeff (w i) := by
  induction b with
  | zero =>
    let S : OBCChainTensor d D 0 := {
      bondDim := fun _ => 1
      bondDim_le := fun _ => hD
      left_dim := rfl
      right_dim := rfl
      tensor := fun i => i.elim0 }
    exact ⟨S, fun _ => by simp⟩
  | succ b ih =>
    obtain ⟨A, hA⟩ := ih (fun i => T i.castSucc)
    obtain ⟨B, hB⟩ := exists_append_chain A (T (Fin.last b))
    refine ⟨B, fun w => ?_⟩
    change B.coeff (Fin.append (blocks d (k + 1) b (Fin.init w)) (w (Fin.last b))) = _
    rw [hB, hA, Fin.prod_univ_castSucc]
    rfl

private theorem bond_one_eval (A : MPSChainTensor d 1 n) (w : Fin n → Fin d) :
    MPSChainTensor.eval A w 0 0 = ∏ i, A i (w i) 0 0 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [MPSChainTensor.eval_succ, Matrix.mul_apply, Fin.sum_univ_one, Fin.prod_univ_succ, ih]

/-- Replacing every coarse symbol by a block of `k+1` fine sites realizes
every coarse bond-one MPS at fine bond cap `d^((k+1)/2)`. -/
private theorem ungroup_product [NeZero d] {p : ℕ} (e : Fin (p + 1) ≃ (Fin (k + 1) → Fin d))
    (hD : d ^ ((k + 1) / 2) ≤ D) (B : OBCChainTensor (p + 1) 1 b) :
    ∃ S : OBCChainTensor d D ((k + 1) * b), ∀ w : Fin b → Fin (p + 1),
      S.coeff (blocks d (k + 1) b (fun i => e (w i))) = B.coeff w := by
  have hpos : 0 < D := (pow_pos (NeZero.pos d) _).trans_le hD
  let ψ (i : Fin b) (v : Fin (k + 1) → Fin d) := B.zeroPad i (e.symm v) 0 0
  have hrep (i : Fin b) : HasOBCRep D (ψ i) :=
    (hasOBCRep_iff_cutRank_le (Nat.succ_pos _) hpos).mpr fun j =>
      (cutRank_le_pow_half _ j.val).trans hD
  choose T hT using hrep
  obtain ⟨S, hS⟩ := block_product k b hpos T
  refine ⟨S, fun w => ?_⟩
  rw [hS, B.coeff_eq_eval_zeroPad]
  change _ = MPSChainTensor.eval B.zeroPad w 0 0
  rw [bond_one_eval]
  apply prod_congr rfl
  intro i _
  simpa [ψ] using (congrFun (hT i).symm (e (w i)))

/-- For `b` blocks of `k+1` sites, the exponent of the codebook lower
bound grows as `b*(d^(k+1)-1)` whenever `D ≥ d^((k+1)/2)`. The centers may
be arbitrary complex amplitude functions. -/
theorem block_codebook_volume_lower {p : ℕ} (d D k b : ℕ) [NeZero d]
    (hp : p + 1 = d ^ (k + 1)) (hD : d ^ ((k + 1) / 2) ≤ D) {ε : ℝ} (hε : 0 ≤ ε)
    (C : Finset ((Fin ((k + 1) * b) → Fin d) → ℂ))
    (hC : ∀ B : OBCChainTensor d D ((k + 1) * b), star B.coeff ⬝ᵥ B.coeff = 1 →
      ∃ f ∈ C, (∑ w, ‖f w - B.coeff w‖ ^ 2) ≤ ε ^ 2) :
    (1 / 2 : ℝ) ^ (b * p) ≤ (C.card : ℝ) * (2 * ε) ^ (b * p) := by
  classical
  let e := (Fintype.equivFinOfCardEq (α := Fin (k + 1) → Fin d) (show _ = p + 1 by simp [hp])).symm
  let E := (Equiv.piCongrRight (fun _ : Fin b => e)).trans (blocks d (k + 1) b)
  let lift (f : (Fin ((k + 1) * b) → Fin d) → ℂ) (w : Fin b → Fin (p + 1)) := f (E w)
  have hc (B : OBCChainTensor (p + 1) 1 b) (hB : star B.coeff ⬝ᵥ B.coeff = 1) :
      ∃ f ∈ C.image lift, (∑ w, ‖f w - B.coeff w‖ ^ 2) ≤ ε ^ 2 := by
    obtain ⟨S, hS⟩ := ungroup_product e hD B
    have he (w) : S.coeff (E w) = B.coeff w := hS w
    have hnorm : star S.coeff ⬝ᵥ S.coeff = 1 := by
      unfold dotProduct
      rw [← E.sum_comp (fun w => star S.coeff w * S.coeff w)]
      simpa only [dotProduct, Pi.star_apply, he] using hB
    obtain ⟨f, hf, herr⟩ := hC S hnorm
    refine ⟨lift f, mem_image_of_mem _ hf, ?_⟩
    rw [← E.sum_comp (fun w => ‖f w - S.coeff w‖ ^ 2)] at herr
    simpa only [he, lift] using herr
  have h := product_codebook_volume_lower p 1 b zero_lt_one hε (C.image lift) hc
  exact h.trans (mul_le_mul_of_nonneg_right (by exact_mod_cast card_image_le) (by positivity))

/-- A codebook for amplitude error `1/(4*2^r)` on the block construction
requires at least `r*b*(d^(k+1)-1)` bits in any fixed-length binary encoding. -/
theorem block_codebook_bits {p : ℕ} (d D k b r bits : ℕ) [NeZero d]
    (hp : p + 1 = d ^ (k + 1)) (hD : d ^ ((k + 1) / 2) ≤ D)
    (C : Finset ((Fin ((k + 1) * b) → Fin d) → ℂ)) (hsize : C.card ≤ 2 ^ bits)
    (hC : ∀ B : OBCChainTensor d D ((k + 1) * b), star B.coeff ⬝ᵥ B.coeff = 1 →
      ∃ f ∈ C, (∑ w, ‖f w - B.coeff w‖ ^ 2) ≤ (1 / (4 * (2 : ℝ) ^ r)) ^ 2) :
    r * (b * p) ≤ bits := by
  have h := block_codebook_volume_lower d D k b hp hD (by positivity) C hC
  have he : (1 / 2 : ℝ) ^ (b * p) =
      (2 : ℝ) ^ (r * (b * p)) * (2 * (1 / (4 * (2 : ℝ) ^ r))) ^ (b * p) := by
    rw [pow_mul (2 : ℝ) r (b * p), ← mul_pow]
    congr 1
    field_simp
    norm_num
  rw [he] at h
  have hr : (2 : ℝ) ^ (r * (b * p)) ≤ C.card :=
    le_of_mul_le_mul_right h (by positivity)
  have hn : (2 : ℕ) ^ (r * (b * p)) ≤ C.card := by exact_mod_cast hr
  exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp (hn.trans hsize)

/-- At squared amplitude error `(1/128)^2`, a universal fixed-length code for
63-qubit bond-eight open MPS must store at least 5715 bits. -/
theorem storage_bits_qubits_63 (bits : ℕ) (C : Finset ((Fin 63 → Fin 2) → ℂ))
    (hsize : C.card ≤ 2 ^ bits)
    (hC : ∀ B : OBCChainTensor 2 8 63, star B.coeff ⬝ᵥ B.coeff = 1 →
      ∃ f ∈ C, (∑ w, ‖f w - B.coeff w‖ ^ 2) ≤ (1 / 128 : ℝ) ^ 2) :
    5715 ≤ bits := by
  apply block_codebook_bits (p := 127) 2 8 6 9 5 bits (by decide) (by decide) C hsize
  norm_num at hC ⊢
  exact hC

end
end RigorousNN.Autoregressive.MPSPrecision
