/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedKernel
import Mathlib.Data.Fin.Tuple.Sort

/-!
# A robust obstruction to one-coordinate positional keys

One full-attention scalar head with positional scalar keys cannot transfer
every remote bounded scalar value with fixed positive noise tolerance as
the number of designated source positions increases. Both queries and
decoders may see the destination position and its own token; decoders may be
arbitrary functions. The two-coordinate tape construction handles these
local copy rules at all widths.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape

private theorem median_mass {n m : ℕ} (key : Fin n → ℝ) (source : Fin (2 * m + 1) ↪ Fin n) :
    ∃ j, ∀ q : ℝ, ((m:ℝ)+1)*Real.exp (q*key (source j)) ≤ ∑ k : Fin n, Real.exp (q*key k) := by
  let perm := Tuple.sort (key ∘ source)
  let mid : Fin (2 * m + 1) := ⟨m,by omega⟩
  have hm := Tuple.monotone_sort (key ∘ source)
  refine ⟨perm mid, fun q => ?_⟩
  let t (lo : ℕ) (h : lo+m < 2 * m + 1) : Fin (m + 1) ↪ Fin (2 * m + 1) :=
    ⟨fun j => ⟨lo+j.val,by omega⟩,fun _ _ he => Fin.ext (Nat.add_left_cancel (congrArg Fin.val he))⟩
  have sum (k : Fin (m + 1) ↪ Fin (2 * m + 1))
      (hle : ∀ j, q*key (source (perm mid)) ≤ q*key (source (perm (k j)))) :
      ((m:ℝ)+1)*Real.exp (q*key (source (perm mid))) ≤ ∑ j : Fin n, Real.exp (q*key j) := by
    let f := (k.trans perm.toEmbedding).trans source
    have hsum : (∑ _j : Fin (m + 1), Real.exp (q*key (source (perm mid)))) ≤
        ∑ j : Fin n, Real.exp (q*key j) :=
      Finset.sum_le_sum_of_injOn f f.injective.injOn (Finset.subset_univ _)
        (fun j _ => Real.exp_le_exp.mpr (hle j)) (fun j _ _ => (Real.exp_pos _).le)
    simpa [nsmul_eq_mul] using hsum
  by_cases hq : 0 ≤ q
  · apply sum (t m (by omega))
    intro j
    exact mul_le_mul_of_nonneg_left (hm (show mid ≤ t m (by omega) j from Nat.le_add_right _ _)) hq
  · apply sum (t 0 (by omega))
    intro j
    have hle : t 0 (by omega) j ≤ mid := by change 0+j.val ≤ m; omega
    exact mul_le_mul_of_nonpos_left (hm hle) (le_of_not_ge hq)

/-- A single normalized scalar read; tokens influence values and the caller
may select its query from the destination's own token. -/
noncomputable def scalarKeyRead {n : ℕ} (key : Fin n → ℝ) (q : ℝ)
    (value : Fin n → Bool → ℝ) (bits : Fin n → Bool) : ℝ :=
  softmaxAverage (fun j => q*key j) (fun j => value j (bits j))

private theorem flip_effect {n : ℕ} (key : Fin n → ℝ) (q : ℝ)
    (v : Fin n → Bool → ℝ) (p : Fin n) :
    scalarKeyRead key q v (fun j => decide (j=p)) - scalarKeyRead key q v (fun _ => false) =
      Real.exp (q*key p) * (v p true - v p false) / ∑ j : Fin n, Real.exp (q*key j) := by
  rw [scalarKeyRead, scalarKeyRead, softmaxAverage, softmaxAverage, ← sub_div,
    ← Finset.sum_sub_distrib, Finset.sum_eq_single p]
  · simp [mul_sub]
  · intro j _ hj
    simp [hj]
  · simp

/-- Among `2m + 1` designated source bits there is a remote copy request and a
permitted perturbation of at most `1/(2(m + 1))` on which any decoder errs.
The source positions are distinct. Extra visible sites, arbitrary scalar queries
conditioned on the receiver's bit, position-specific value maps into `[0,1]`,
and an unrestricted position/bit skip to the output are allowed. -/
theorem scalar_key_robust_copy_obstruction {n m : ℕ} (key : Fin n → ℝ)
    (source : Fin (2 * m + 1) ↪ Fin n) (receiver : Fin (2 * m + 1) → Fin n)
    (remote : ∀ k, receiver k ≠ source k) (query : Fin n → Bool → ℝ)
    (v : Fin n → Bool → ℝ) (hv : ∀ j b, v j b ∈ Set.Icc 0 1)
    (decoder : Fin n → Bool → ℝ → Bool) :
    ∃ (k : Fin (2 * m + 1)) (bits : Fin n → Bool) (u : ℝ),
      |u - scalarKeyRead key (query (receiver k) (bits (receiver k))) v bits| ≤
        1 / (2 * ((m : ℝ) + 1)) ∧ decoder (receiver k) (bits (receiver k)) u ≠ bits (source k) := by
  obtain ⟨k,hm⟩ := median_mass key source
  let p := source k
  let i := receiver k
  let q := query i false
  let zero : Fin n → Bool := fun _ => false
  let one : Fin n → Bool := fun j => decide (j=p)
  let y := scalarKeyRead key q v zero
  let z := scalarKeyRead key q v one
  let D := ∑ j, Real.exp (q*key j)
  let β := Real.exp (q*key p)
  have hD : 0 < D :=
    lt_of_lt_of_le (Real.exp_pos (q*key p)) (Finset.single_le_sum
      (fun j _ => (Real.exp_pos (q*key j)).le) (Finset.mem_univ p))
  have hβ : 0 ≤ β := (Real.exp_pos _).le
  have hb : β / D ≤ 1 / ((m:ℝ)+1) := by
    rw [div_le_div_iff₀ hD (by positivity)]
    linarith [hm q]
  have hflip : z-y = β*(v p true - v p false)/D := flip_effect key q v p
  have hsmall : |z-y| ≤ 1 / ((m:ℝ)+1) := by
    rw [hflip, abs_div, abs_mul, abs_of_pos hD, abs_of_nonneg hβ]
    apply le_trans _ hb
    apply div_le_div_of_nonneg_right _ hD.le
    apply mul_le_of_le_one_right hβ
    exact abs_le.mpr ⟨by linarith [(hv p true).1,(hv p false).2],
      by linarith [(hv p true).2,(hv p false).1]⟩
  let u := (z+y)/2
  have hrad : 1/((m:ℝ)+1) = 2*(1/(2 * ((m : ℝ) + 1))) := by field_simp
  have hzero : |u-y| ≤ 1 / (2 * ((m : ℝ) + 1)) := by
    obtain ⟨hl,hr⟩ := abs_le.mp hsmall
    dsimp [u]
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  have hone : |u-z| ≤ 1 / (2 * ((m : ℝ) + 1)) := by
    obtain ⟨hl,hr⟩ := abs_le.mp hsmall
    dsimp [u]
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  have hi : one i = false := by simp [one, i, p, remote k]
  have hp : one p = true := by simp [one]
  cases hd : decoder i false u with
  | false =>
    refine ⟨k,one,u,?_,?_⟩
    · change |u - scalarKeyRead key (query i (one i)) v one| ≤ _
      rw [hi]
      exact hone
    · change decoder i (one i) u ≠ one p
      simp [hi,hp,hd]
  | true => exact ⟨k,zero,u,hzero,by simpa only [zero] using Bool.ne_false_of_eq_true hd⟩

end RigorousNN.Autoregressive.LoopedTape
