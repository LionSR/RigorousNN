/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.RawAttentionDepth
public import Mathlib.LinearAlgebra.Lagrange
public import Mathlib.Combinatorics.Pigeonhole
public import Mathlib.Algebra.Polynomial.Degree.IsMonicOfDegree

/-!
# Uniform approximation at a fixed polynomial piece budget

An arbitrary selector may switch infinitely often between its M polynomial
candidates. For a monic polynomial of degree m, the best uniform error on
[0,1] with candidates of degree less than m is of order M^(-m) at fixed m.
The lower bound uses separated nodes rather than any regularity of the selector.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.ParallelIteration.RawDepth

open Polynomial Finset
open scoped Polynomial BigOperators

/-- A monic degree-m polynomial cannot be uniformly small on m + 1 nodes
separated by δ. This is the leading coefficient identity in Lagrange form. -/
theorem separated_nodes {ι : Type*} (s : Finset ι) (x : ι → ℝ)
    (p : ℝ[X]) (m : ℕ) (hp : IsMonicOfDegree p m) (hs : s.card = m + 1) (δ ε : ℝ)
    (hδ : 0 < δ) (hε : 0 ≤ ε)
    (hsep : ∀ i ∈ s, ∀ j ∈ s, i ≠ j → δ ≤ |x i - x j|)
    (hsmall : ∀ i ∈ s, |p.eval (x i)| ≤ ε) : δ^m ≤ (m + 1 : ℕ) * ε := by
  classical
  have hinj : Set.InjOn x ↑s := by
    intro i hi j hj he
    by_contra hn
    have h := hsep i hi j hj hn
    rw [he, sub_self, abs_zero] at h
    linarith
  have hdegree : p.degree < s.card := by
    rw [degree_eq_natDegree hp.monic.ne_zero, hp.natDegree_eq, hs]
    exact_mod_cast Nat.lt_succ_self m
  let den (i : ι) := ∏ j ∈ s.erase i, (x i - x j)
  have hden (i : ι) (hi : i ∈ s) : δ^m ≤ |den i| := by
    have hc : (s.erase i).card = m := by rw [card_erase_of_mem hi, hs]; omega
    calc
      δ^m = ∏ _j ∈ s.erase i, δ := by simp [hc]
      _ ≤ ∏ j ∈ s.erase i, |x i - x j| := prod_le_prod₀ (fun _ _ => hδ.le) fun j hj =>
        hsep i hi j (mem_of_mem_erase hj) (mem_erase.mp hj).1.symm
      _ = _ := by simp [den, abs_prod]
  have hcoef := Lagrange.coeff_eq_sum hinj hdegree
  have h1 : (1 : ℝ) = ∑ i ∈ s, p.eval (x i) / den i := by
    have htop : p.coeff m = 1 := (isMonicOfDegree_iff p m).mp hp |>.2
    simpa [hs, htop, den] using hcoef
  have hδm := pow_pos hδ m
  have hterms (i : ι) (hi : i ∈ s) : |p.eval (x i)/den i| ≤ ε/δ^m := by
    rw [abs_div]
    exact div_le_div₀ hε (hsmall i hi) hδm (hden i hi)
  have hle : (1 : ℝ) ≤ ((m + 1 : ℕ) : ℝ)*ε/δ^m := by
    calc
      1 = |∑ i ∈ s, p.eval (x i)/den i| := by rw [←h1, abs_one]
      _ ≤ ∑ i ∈ s, |p.eval (x i)/den i| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i ∈ s, ε/δ^m := sum_le_sum hterms
      _ = _ := by simp [hs, mul_div_assoc]
  exact (by simpa using (le_div_iff₀ hδm).mp hle)

private theorem grid_gap {N : ℕ} {i j : Fin (N + 1)} (h : i ≠ j) :
    1 / (N : ℝ) ≤ |(i.val : ℝ)/N - (j.val : ℝ)/N| := by
  have hN : 0 < N := by omega
  have hpos : (0 : ℝ) < N := by exact_mod_cast hN
  rw [← sub_div, abs_div, abs_of_pos hpos]
  apply (div_le_div_iff_of_pos_right hpos).mpr
  rcases lt_or_gt_of_ne (fun he => h (Fin.ext he) : i.val ≠ j.val) with hij | hji
  · have hs : (i.val : ℝ) + 1 ≤ j.val := by exact_mod_cast Nat.succ_le_of_lt hij
    rw [abs_of_nonpos (by linarith)]
    linarith
  · have hs : (j.val : ℝ) + 1 ≤ i.val := by exact_mod_cast Nat.succ_le_of_lt hji
    rw [abs_of_nonneg (by linarith)]
    linarith

/-- M candidates of degree below m require a uniform error of at least
(1/(mM))^m /(m + 1), even with an arbitrary discontinuous selector. -/
theorem uniform_piece_lower (p : ℝ[X]) (m : ℕ) (hm : 0 < m) (hp : IsMonicOfDegree p m)
    (C : Finset ℝ[X]) (hC : C.Nonempty) (hdeg : ∀ q ∈ C, q.natDegree < m)
    (ε : ℝ) (hε : 0 ≤ ε)
    (hfit : ∀ x ∈ Set.Icc (0 : ℝ) 1, ∃ q ∈ C, |p.eval x - q.eval x| ≤ ε) :
    (1 / ((C.card * m : ℕ) : ℝ))^m ≤ (m + 1 : ℕ) * ε := by
  classical
  let N := C.card*m
  have hN : 0 < N := Nat.mul_pos hC.card_pos hm
  have hr : (0 : ℝ) < N := by exact_mod_cast hN
  let x (i : Fin (N + 1)) : ℝ := i.val / (N : ℝ)
  have hgrid (i : Fin (N + 1)) : x i ∈ Set.Icc 0 1 := by
    refine ⟨div_nonneg (Nat.cast_nonneg _) hr.le, (div_le_one hr).mpr ?_⟩
    exact_mod_cast Nat.le_of_lt_succ i.isLt
  choose q hq herr using fun i => hfit (x i) (hgrid i)
  have hc : C.card*m < (univ : Finset (Fin (N + 1))).card := by simp [N]
  obtain ⟨q₀,hq₀,hfiber⟩ := exists_lt_card_fiber_of_mul_lt_card_of_maps_to
    (s := univ) (t := C) (f := q) (fun i _ => hq i) hc
  obtain ⟨U,hU,hUs⟩ := exists_subset_card_eq (Nat.succ_le_of_lt hfiber)
  have hmon : IsMonicOfDegree (p-q₀) m := by
    rw [isMonicOfDegree_iff]
    obtain ⟨hpdeg,hptop⟩ := (isMonicOfDegree_iff ..).mp hp
    exact ⟨(natDegree_sub_le ..).trans (max_le hpdeg (hdeg _ hq₀).le),
      by rw [coeff_sub,hptop,coeff_eq_zero_of_natDegree_lt (hdeg _ hq₀),sub_zero]⟩
  apply separated_nodes U x (p-q₀) m hmon hUs _ ε (one_div_pos.mpr hr) hε
  · intro i _ j _ hij
    exact grid_gap hij
  · intro i hi
    have he := (mem_filter.mp (hU hi)).2
    simpa only [eval_sub, ← he] using herr i

private theorem center_near (M : ℕ) (hM : 0 < M) (x : ℝ) (hx : x ∈ Set.Icc 0 1) :
    ∃ j : Fin M, |x - ((j.val : ℝ)+1/2)/M| ≤ (1/2 : ℝ)/M := by
  let u := x*(M : ℝ)
  have hMr : (0 : ℝ) < M := by exact_mod_cast hM
  have hu : 0 ≤ u := mul_nonneg hx.1 hMr.le
  have hum : u ≤ M := by simpa [u] using mul_le_mul_of_nonneg_right hx.2 hMr.le
  let k := min ⌊u⌋₊ (M-1)
  have hkm : k ≤ M-1 := min_le_right ..
  let j : Fin M := ⟨k,by omega⟩
  have hlo : (k : ℝ) ≤ u := (Nat.cast_le.mpr (min_le_left ..)).trans (Nat.floor_le hu)
  have hhi : u ≤ (k : ℝ)+1 := by
    by_cases h : ⌊u⌋₊ ≤ M-1
    · simpa [k,min_eq_left h] using (Nat.lt_floor_add_one u).le
    · have hpred : (M-1).succ = M := by omega
      have hk : k = M-1 := min_eq_right (le_of_not_ge h)
      rw [hk, ← Nat.cast_succ, hpred]
      exact hum
  have hmid : |u-((k : ℝ)+1/2)| ≤ 1/2 := abs_le.mpr ⟨by linarith, by linarith⟩
  refine ⟨j, ?_⟩
  change |x-((k : ℝ)+1/2)/M| ≤ _
  have he : x-((k : ℝ)+1/2)/M = (u-((k : ℝ)+1/2))/M := by
    dsimp [u]
    field_simp
  rw [he,abs_div,abs_of_pos hMr]
  exact div_le_div_of_nonneg_right hmid hMr.le

/-- A matching M^(-m) upper rate. On each equal cell with midpoint a, the
candidate p(X) - (X-a)^m has degree strictly smaller than m. -/
theorem uniform_piece_upper (p : ℝ[X]) (m : ℕ) (hm : 0 < m) (hp : IsMonicOfDegree p m)
    (M : ℕ) (hM : 0 < M) : ∃ P : Fin M → ℝ[X], (∀ j, (P j).natDegree < m) ∧
    ∀ x ∈ Set.Icc (0 : ℝ) 1, ∃ j, |p.eval x - (P j).eval x| ≤ ((1/2 : ℝ)/M)^m := by
  let center (j : Fin M) : ℝ := ((j.val : ℝ) + 1/2)/M
  let P (j : Fin M) := p - (X-C (center j))^m
  refine ⟨P, ?_, ?_⟩
  · intro j
    apply hp.natDegree_sub_lt hm.ne'
    exact ⟨by simp, (monic_X_sub_C _).pow _⟩
  · intro x hx
    obtain ⟨j,hj⟩ := center_near M hM x hx
    refine ⟨j, ?_⟩
    simpa [P, center, eval_sub, abs_pow] using
      pow_le_pow_left₀ (abs_nonneg _) hj m

/-- At attention depth t, the first monic degree beyond exact representability
has approximants with M lower-degree polynomial branches at that same depth. -/
theorem depth_piece_upper (keys : Keys) (t : ℕ) (p : ℝ[X])
    (hp : IsMonicOfDegree p (keys.arity ^ t + 1)) (M : ℕ) (hM : 0 < M) :
    ∃ P : Fin M → ℝ[X], (∀ j, Circuit keys t (fun x => (P j).eval x)) ∧
    ∀ x ∈ Set.Icc (0 : ℝ) 1, ∃ j,
      |p.eval x - (P j).eval x| ≤ ((1/2 : ℝ)/M)^(keys.arity ^ t + 1) := by
  obtain ⟨P, hd, he⟩ := uniform_piece_upper p _ (Nat.succ_pos _) hp M hM
  exact ⟨P, fun j => (polynomial_exact_iff keys t (P j)).mpr (Nat.le_of_lt_succ (hd j)), he⟩

private theorem three_point_square {a b x y z δ ε : ℝ} (hδ : 0 < δ)
    (hxy : δ ≤ y - x) (hyz : δ ≤ z - y) (hx : |x ^ 2 - (a * x + b)| ≤ ε)
    (hy : |y ^ 2 - (a * y + b)| ≤ ε) (hz : |z ^ 2 - (a * z + b)| ≤ ε) : δ^2 ≤ 2*ε := by
  let u := y-x
  let v := z-y
  let R (t : ℝ) := t^2 - (a*t+b)
  have hu : δ ≤ u := hxy
  have hv : δ ≤ v := hyz
  have huv : 0 < u+v := by linarith
  have hl : v*R x + u*R z - (u+v)*R y = u*v*(u+v) := by dsimp [R,u,v]; ring
  have hle : u*v*(u+v) ≤ (2*ε)*(u+v) := by
    rw [←hl]
    have hx' := mul_le_mul_of_nonneg_left (abs_le.mp hx).2 (hδ.le.trans hv)
    have hy' := mul_le_mul_of_nonneg_left (abs_le.mp hy).1 huv.le
    have hz' := mul_le_mul_of_nonneg_left (abs_le.mp hz).2 (hδ.le.trans hu)
    dsimp [R]
    nlinarith only [hx',hy',hz']
  exact (show δ^2 ≤ u*v by
    simpa [sq] using mul_le_mul hu hv hδ.le (hδ.le.trans hu)).trans
    ((mul_le_mul_iff_left₀ huv).mp hle)

/-- The 2M+1 equally spaced points already force the sharp quadratic error
for M affine candidates, no matter how the selector assigns the points. -/
theorem quadratic_grid_lower (M : ℕ) (hM : 0 < M) (a b : Fin M → ℝ) (ε : ℝ)
    (hfit : ∀ i : Fin (2*M+1), ∃ j,
      |((i.val : ℝ)/(2*M))^2 - (a j * ((i.val : ℝ)/(2*M)) + b j)| ≤ ε) :
    1 / (8 * (M : ℝ)^2) ≤ ε := by
  classical
  let x (i : Fin (2*M+1)) : ℝ := i.val/(2*M)
  choose c hc using hfit
  have hp : (univ : Finset (Fin M)).card * 2 < (univ : Finset (Fin (2*M+1))).card := by
    simp [Nat.mul_comm]
  obtain ⟨j,_,hfib⟩ := exists_lt_card_fiber_of_mul_lt_card_of_maps_to
    (s := univ) (t := univ) (f := c) (fun i _ => mem_univ _) hp
  obtain ⟨s, hs, hcard⟩ := exists_subset_card_eq (Nat.succ_le_of_lt hfib)
  let e : Fin 3 ↪o Fin (2*M+1) := s.orderEmbOfFin hcard
  have he (i : Fin 3) : c (e i) = j := (mem_filter.mp (hs (s.orderEmbOfFin_mem hcard i))).2
  have herror (i : Fin 3) : |(x (e i))^2-(a j*x (e i)+b j)| ≤ ε := by
    simpa only [x, he] using hc (e i)
  have hMr : (0 : ℝ) < M := by exact_mod_cast hM
  have hden : (0 : ℝ) < 2*M := by positivity
  have hgap {i k : Fin 3} (hik : i < k) : 1/(2*(M : ℝ)) ≤ x (e k) - x (e i) := by
    simp only [x, ←sub_div]
    apply (div_le_div_iff_of_pos_right hden).mpr
    have h : ((e i).val : ℝ)+1 ≤ (e k).val := by
      exact_mod_cast Nat.succ_le_of_lt (e.strictMono hik : (e i).val < (e k).val)
    linarith
  have h := three_point_square (one_div_pos.mpr hden)
    (hgap (show (0 : Fin 3) < 1 by decide)) (hgap (show (1 : Fin 3) < 2 by decide))
    (herror 0) (herror 1) (herror 2)
  calc
    1 / (8 * (M : ℝ)^2) = (1/(2*(M : ℝ)))^2/2 := by field_simp; ring
    _ ≤ ε := by linarith

/-- Exact minimax tolerance for approximating x² by M affine functions on
[0,1] with arbitrary switching. A constant-key head computes x² in one layer. -/
theorem quadratic_minimax (M : ℕ) (hM : 0 < M) (ε : ℝ) :
    (∃ a b : Fin M → ℝ, ∀ x ∈ Set.Icc (0 : ℝ) 1, ∃ j,
      |x^2 - (a j*x+b j)| ≤ ε) ↔ 1/(8*(M : ℝ)^2) ≤ ε := by
  have hMr : (0 : ℝ) < M := by exact_mod_cast hM
  constructor
  · rintro ⟨a,b,hfit⟩
    apply quadratic_grid_lower M hM a b ε
    intro i
    apply hfit
    refine ⟨by positivity, (div_le_one (by positivity)).mpr ?_⟩
    exact_mod_cast Nat.le_of_lt_succ i.isLt
  · intro hε
    let mid (j : Fin M) : ℝ := ((j.val : ℝ)+1/2)/M
    let e : ℝ := 1/(8*(M : ℝ)^2)
    refine ⟨fun j => 2*mid j, fun j => e-(mid j)^2, ?_⟩
    intro x hx
    obtain ⟨j,hj⟩ := center_near M hM x hx
    have hsq : (x-mid j)^2 ≤ ((1/2 : ℝ)/M)^2 := by
      simpa [mid, sq_abs] using pow_le_pow_left₀ (abs_nonneg _) hj 2
    have hc : ((1/2 : ℝ)/M)^2 = 2*e := by dsimp [e]; field_simp; ring
    rw [hc] at hsq
    have herr : |x^2 - (2*mid j*x + (e-(mid j)^2))| ≤ e :=
      abs_le.mpr ⟨by nlinarith [sq_nonneg (x-mid j)], by nlinarith⟩
    exact ⟨j,herr.trans hε⟩

end RigorousNN.Autoregressive.ParallelIteration.RawDepth
