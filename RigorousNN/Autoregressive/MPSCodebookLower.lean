/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.MPSCodebookVolume

/-! # Storage lower bounds from normalized bond-one product states -/

namespace RigorousNN.Autoregressive.MPSPrecision

open Finset Matrix
open scoped BigOperators Matrix

noncomputable section

variable {d n m D : ℕ}

private def bondOne (hD : 0 < D) (v : Fin n → Fin d → ℝ) : OBCChainTensor d D n where
  bondDim _ := 1
  bondDim_le _ := hD
  left_dim := rfl
  right_dim := rfl
  tensor p a _ _ := v p a

private def amp (v : Fin n → Fin d → ℝ) (w : Fin n → Fin d) : ℝ := ∏ i, v i (w i)

private theorem bondOne_coeff (hD : 0 < D) (v : Fin n → Fin d → ℝ) (w : Fin n → Fin d) :
    (bondOne hD v).coeff w = (amp v w : ℂ) := by
  change (∑ _ : Fin (n + 1) → Fin 1, ∏ i, (v i (w i) : ℂ)) = _
  rw [Fintype.sum_unique]
  simp [amp]

private theorem overlap_factor (u v : Fin n → Fin d → ℝ) :
    (∑ w, amp u w * amp v w) = ∏ i, ∑ j, u i j * v i j := by
  simp only [amp, ← prod_mul_distrib]
  exact (Fintype.prod_sum (fun i j => u i j * v i j)).symm

private theorem amp_unit (v : Fin n → Fin d → ℝ) (hv : ∀ i, ∑ j, v i j ^ 2 = 1) :
    ∑ w, amp v w ^ 2 = 1 := by
  simp_rw [sq, overlap_factor, ← sq, hv, prod_const_one]

private theorem bondOne_normalized (hD : 0 < D) (v : Fin n → Fin d → ℝ)
    (hv : ∀ i, ∑ j, v i j ^ 2 = 1) :
    star (bondOne hD v).coeff ⬝ᵥ (bondOne hD v).coeff = 1 := by
  simp only [dotProduct, Pi.star_apply, bondOne_coeff, Complex.star_def, Complex.conj_ofReal,
    ← sq]
  exact_mod_cast amp_unit v hv

private theorem squared_diff {ι : Type*} [Fintype ι] (f g : ι → ℝ)
    (hf : ∑ i, f i ^ 2 = 1) (hg : ∑ i, g i ^ 2 = 1) :
    ∑ i, (f i - g i) ^ 2 = 2 - 2 * ∑ i, f i * g i := by
  simp_rw [show ∀ i, (f i - g i) ^ 2 = f i ^ 2 + g i ^ 2 - 2 * (f i * g i) by intro i; ring]
  rw [sum_sub_distrib, sum_add_distrib, ← mul_sum, hf, hg]
  ring

private theorem site_le_wave {u v : Fin n → Fin d → ℝ}
    (hu : ∀ i, ∑ j, u i j ^ 2 = 1) (hv : ∀ i, ∑ j, v i j ^ 2 = 1)
    (hc₀ : ∀ i, 0 ≤ ∑ j, u i j * v i j) (p : Fin n) :
    (∑ j, (u p j - v p j) ^ 2) ≤ ∑ w, (amp u w - amp v w) ^ 2 := by
  let c (i : Fin n) := ∑ j, u i j * v i j
  have h₁ (i) : c i ≤ 1 := by
    have h := squared_diff (u i) (v i) (hu i) (hv i)
    have h' : 0 ≤ ∑ j, (u i j - v i j) ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
    dsimp [c]
    linarith
  have hp : ∏ i, c i ≤ c p := by
    simpa using prod_le_prod_of_subset_of_le_one₀ (s := {p}) (t := univ)
      (subset_univ _) (fun i _ => hc₀ i) (fun i _ _ => h₁ i)
  rw [squared_diff _ _ (hu p) (hv p)]
  rw [squared_diff _ _ (amp_unit u hu) (amp_unit v hv), overlap_factor]
  dsimp [c] at hp
  linarith

private theorem coordinate_le_wave {u v : Fin n → Fin d → ℝ}
    (hu : ∀ i, ∑ j, u i j ^ 2 = 1) (hv : ∀ i, ∑ j, v i j ^ 2 = 1)
    (hu₀ : ∀ i j, 0 ≤ u i j) (hv₀ : ∀ i j, 0 ≤ v i j) (p : Fin n) (s : Fin d) :
    (u p s - v p s) ^ 2 ≤ ∑ w, (amp u w - amp v w) ^ 2 :=
  (single_le_sum (fun j _ => sq_nonneg (u p j - v p j)) (mem_univ s)).trans
    (site_le_wave hu hv (fun i => sum_nonneg fun j _ => mul_nonneg (hu₀ i j) (hv₀ i j)) p)

private def localVector (s : ℝ) (x : Fin d → Fin (m + 1)) : Fin (d + 1) → ℝ :=
  Fin.lastCases (Real.sqrt (1 - ∑ j, ((x j).val * s) ^ 2)) (fun j => (x j).val * s)

private theorem local_unit (s : ℝ) (hs : 0 ≤ s) (hf : d * ((m : ℝ) * s) ^ 2 ≤ 1)
    (x : Fin d → Fin (m + 1)) : ∑ j, localVector s x j ^ 2 = 1 := by
  have h : ∑ j, ((x j).val * s) ^ 2 ≤ 1 := by
    apply le_trans _ hf
    calc
      _ ≤ ∑ _ : Fin d, ((m : ℝ) * s) ^ 2 := sum_le_sum fun j _ =>
        pow_le_pow_left₀ (by positivity) (mul_le_mul_of_nonneg_right
          (by exact_mod_cast (Nat.le_of_lt_succ (x j).isLt)) hs) 2
      _ = _ := by simp
  rw [Fin.sum_univ_castSucc]
  simp [localVector, Real.sq_sqrt (sub_nonneg.mpr h)]

private theorem local_nonneg (s : ℝ) (hs : 0 ≤ s) (x : Fin d → Fin (m + 1)) (j) :
    0 ≤ localVector s x j := by
  refine Fin.lastCases ?_ (fun k => ?_) j
  · simp [localVector, Real.sqrt_nonneg]
  · simpa [localVector] using mul_nonneg (Nat.cast_nonneg (α := ℝ) (x k).val) hs

private def waveVec {ι : Type*} [Fintype ι] (f : ι → ℂ) : EuclideanSpace ℂ ι :=
  WithLp.toLp 2 f

private theorem waveVec_dist_sq {ι : Type*} [Fintype ι] (f g : ι → ℂ) :
    dist (waveVec f) (waveVec g) ^ 2 = ∑ i, ‖f i - g i‖ ^ 2 := by
  simp [dist_eq_norm, EuclideanSpace.norm_sq_eq, waveVec]

/-- Every amplitude-error codebook for all bond-one product states needs
at least `(m+1)^(n*d)` centers at physical dimension `d+1`, when each local
coordinate can carry `m+1` levels with spacing above twice the radius. -/
theorem product_codebook_card_lower (d D n m : ℕ) (hD : 0 < D) {ε s : ℝ}
    (hε : 0 ≤ ε) (hsep : 2 * ε < s) (hfit : d * ((m : ℝ) * s) ^ 2 ≤ 1)
    (C : Finset ((Fin n → Fin (d + 1)) → ℂ))
    (hC : ∀ B : OBCChainTensor (d + 1) D n, star B.coeff ⬝ᵥ B.coeff = 1 →
      ∃ f ∈ C, (∑ w, ‖f w - B.coeff w‖ ^ 2) ≤ ε ^ 2) :
    (m + 1) ^ (n * d) ≤ C.card := by
  classical
  let X := Fin n → Fin d → Fin (m + 1)
  let v (x : X) (i : Fin n) := localVector s (x i)
  let R (x : X) := bondOne hD (v x)
  have hs : 0 < s := by linarith
  have hu (x : X) (i) : ∑ j, v x i j ^ 2 = 1 := local_unit s hs.le hfit _
  have hv (x : X) (i j) : 0 ≤ v x i j := local_nonneg s hs.le _ _
  choose f hf herr using fun x : X => hC (R x) (bondOne_normalized hD _ (hu x))
  let enc (x : X) : C := ⟨f x, hf x⟩
  have hrad (x : X) : dist (waveVec (f x)) (waveVec (R x).coeff) ≤ ε := by
    apply (sq_le_sq₀ dist_nonneg hε).mp
    simpa only [waveVec_dist_sq] using herr x
  have hinj : Function.Injective enc := by
    intro x y heq
    have he : f x = f y := congrArg Subtype.val heq
    have hd : dist (waveVec (R x).coeff) (waveVec (R y).coeff) ≤ 2 * ε := by
      calc
        _ ≤ dist (waveVec (R x).coeff) (waveVec (f x)) +
            dist (waveVec (f x)) (waveVec (R y).coeff) := dist_triangle _ _ _
        _ ≤ _ := by rw [dist_comm (waveVec (R x).coeff), he]; linarith [he ▸ hrad x, hrad y]
    have hd₂ := pow_le_pow_left₀ dist_nonneg hd 2
    rw [waveVec_dist_sq] at hd₂
    simp only [R, bondOne_coeff, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs,
      sq_abs] at hd₂
    funext i j
    have hcoord := (coordinate_le_wave (hu x) (hu y) (hv x) (hv y) i j.castSucc).trans hd₂
    simp only [v, localVector, Fin.lastCases_castSucc] at hcoord
    apply Fin.ext
    by_contra hne
    have hgap (a b : ℕ) (hab : a < b) : (a : ℝ) * s + s ≤ b * s := by
      simpa [add_mul] using mul_le_mul_of_nonneg_right
        (show (a : ℝ) + 1 ≤ b by exact_mod_cast hab) hs.le
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · nlinarith [hgap _ _ hlt, sq_nonneg ((y i j).val * s - (x i j).val * s - s),
        mul_self_lt_mul_self (by linarith : 0 ≤ 2 * ε) hsep]
    · nlinarith [hgap _ _ hgt, sq_nonneg ((x i j).val * s - (y i j).val * s - s),
        mul_self_lt_mul_self (by linarith : 0 ≤ 2 * ε) hsep]
  simpa [X, Fintype.card_pi_const, ← pow_mul, Nat.mul_comm] using
    Fintype.card_le_of_injective enc hinj

private abbrev SiteCoords (d : ℕ) := EuclideanSpace ℝ (Fin d)

private def anchored (x : SiteCoords d) : Fin (d + 1) → ℝ :=
  Fin.lastCases (Real.sqrt (1 - ‖x‖ ^ 2)) (fun j => x j)

private theorem anchored_unit (x : SiteCoords d) (hx : ‖x‖ ≤ 1 / 2) :
    ∑ j, anchored x j ^ 2 = 1 := by
  rw [Fin.sum_univ_castSucc]
  simp only [anchored, Fin.lastCases_castSucc, Fin.lastCases_last, ← EuclideanSpace.real_norm_sq_eq,
    Real.sq_sqrt (by nlinarith [norm_nonneg x] : 0 ≤ 1 - ‖x‖ ^ 2)]
  ring

private theorem anchored_overlap (x y : SiteCoords d) (hx : ‖x‖ ≤ 1 / 2) (hy : ‖y‖ ≤ 1 / 2) :
    0 ≤ ∑ j, anchored x j * anchored y j := by
  have hs (z : SiteCoords d) (hz : ‖z‖ ≤ 1 / 2) : 1 / 2 ≤ Real.sqrt (1 - ‖z‖ ^ 2) := by
    apply (sq_le_sq₀ (by norm_num) (Real.sqrt_nonneg _)).mp
    rw [Real.sq_sqrt (by nlinarith [norm_nonneg z])]
    nlinarith [norm_nonneg z]
  have hsum : -(‖x‖ ^ 2 + ‖y‖ ^ 2) ≤ 2 * ∑ j, x j * y j := by
    rw [EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq,
      ← sum_add_distrib, ← sum_neg_distrib, mul_sum]
    exact sum_le_sum fun j _ => by nlinarith [sq_nonneg (x j + y j)]
  rw [Fin.sum_univ_castSucc]
  simp only [anchored, Fin.lastCases_castSucc, Fin.lastCases_last]
  have hxy := mul_le_mul (hs x hx) (hs y hy) (by norm_num : (0 : ℝ) ≤ 1 / 2)
    (Real.sqrt_nonneg _)
  nlinarith [norm_nonneg x, norm_nonneg y]

/-- Any finite codebook for normalized open MPS, including arbitrary complex
centers, needs at least `(1/(4ε))^(n*d)` centers at physical dimension `d+1`.
The proof uses only varying bond-one product states. -/
theorem product_codebook_volume_lower (d D n : ℕ) (hD : 0 < D) {ε : ℝ} (hε : 0 ≤ ε)
    (C : Finset ((Fin n → Fin (d + 1)) → ℂ))
    (hC : ∀ B : OBCChainTensor (d + 1) D n, star B.coeff ⬝ᵥ B.coeff = 1 →
      ∃ f ∈ C, (∑ w, ‖f w - B.coeff w‖ ^ 2) ≤ ε ^ 2) :
    (1 / 2 : ℝ) ^ (n * d) ≤ (C.card : ℝ) * (2 * ε) ^ (n * d) := by
  classical
  let E := Fin n → SiteCoords d
  let R (x : E) := bondOne hD (fun i => anchored (x i))
  let Near (c : (Fin n → Fin (d + 1)) → ℂ) (x : E) :=
    ‖x‖ ≤ 1 / 2 ∧ dist (waveVec (R x).coeff) (waveVec c) ≤ ε
  let rep (c) : E := if h : ∃ x, Near c x then h.choose else 0
  have hrep (c) (h : ∃ x, Near c x) : Near c (rep c) := by simpa [rep, h] using h.choose_spec
  have hloc (x : E) (hx : ‖x‖ ≤ 1 / 2) (i) : ‖x i‖ ≤ 1 / 2 := (norm_le_pi_norm x i).trans hx
  have hunit (x : E) (hx : ‖x‖ ≤ 1 / 2) (i) := anchored_unit (x i) (hloc x hx i)
  have hc (x : E) (hx : ‖x‖ ≤ 1 / 2) : ∃ c ∈ C, dist x (rep c) ≤ 2 * ε := by
    obtain ⟨c, hc, hw⟩ := hC (R x) (bondOne_normalized hD _ (hunit x hx))
    have hcx : Near c x := ⟨hx, (sq_le_sq₀ dist_nonneg hε).mp (by
      rw [dist_comm, waveVec_dist_sq]
      exact hw)⟩
    obtain ⟨hy, hcy⟩ := hrep c ⟨x, hcx⟩
    let y := rep c
    have hd : dist (waveVec (R x).coeff) (waveVec (R y).coeff) ≤ 2 * ε := by
      have htri := dist_triangle (waveVec (R x).coeff) (waveVec c) (waveVec (R y).coeff)
      rw [dist_comm (waveVec c)] at htri
      linarith [hcx.2]
    have hg := pow_le_pow_left₀ dist_nonneg hd 2
    rw [waveVec_dist_sq] at hg
    simp only [R, bondOne_coeff, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs,
      sq_abs] at hg
    refine ⟨c, hc, (dist_pi_le_iff (by linarith)).mpr fun i => ?_⟩
    apply (sq_le_sq₀ dist_nonneg (by linarith : 0 ≤ 2 * ε)).mp
    have hi := (site_le_wave (hunit x hx) (hunit y hy) (fun j =>
      anchored_overlap _ _ (hloc x hx j) (hloc y hy j)) i).trans hg
    rw [Fin.sum_univ_castSucc] at hi
    simp only [anchored, Fin.lastCases_castSucc, Fin.lastCases_last] at hi
    rw [dist_eq_norm, EuclideanSpace.real_norm_sq_eq]
    simpa only [PiLp.sub_apply] using
      (le_add_of_nonneg_right (sq_nonneg _)).trans hi
  have hdim : Module.finrank ℝ E = n * d := by
    simp [E, SiteCoords, Module.finrank_pi_fintype]
  simpa only [hdim] using finite_ball_cover_volume C rep (by norm_num) (by linarith) hc

end
end RigorousNN.Autoregressive.MPSPrecision
