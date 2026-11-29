/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SoftmaxMargin
import Mathlib.Data.Fintype.Pigeonhole
import Mathlib.Data.List.OfFn
import Mathlib.Logic.Function.Iterate
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-!
# A deterministic streaming memory lower bound for uniform attention

Even one uniform attention head over scalar bits cannot be approximated with
arbitrarily long context by a fixed finite-state deterministic stream update.
The two colliding streams have the same length, so the readout may see a free
clock. The update itself is time-homogeneous. The argument pumps separate runs
of zeros and ones by a common multiple of their eventual periods.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Streaming

private theorem unary_cycle {S : Type*} [Fintype S] (f : S → S) (x : S) :
    ∃ a r : ℕ, a < Fintype.card S ∧ 0 < r ∧ r ≤ Fintype.card S ∧
      ∀ m : ℕ, f^[a + r * m] x = f^[a] x := by
  let P := Fintype.card S
  let orbit (i : Fin (P + 1)) := f^[i.val] x
  obtain ⟨u, v, huv, he⟩ := Fintype.exists_ne_map_eq_of_card_lt orbit (by simp [P])
  have pair : ∃ a b : Fin (P + 1), a < b ∧ orbit a = orbit b := by
    rcases lt_or_gt_of_ne huv with h | h
    · exact ⟨u, v, h, he⟩
    · exact ⟨v, u, h, he.symm⟩
  obtain ⟨a, b, hab, heq⟩ := pair
  have hab' : a.val < b.val := hab
  have hb := b.isLt
  refine ⟨a, b.val - a.val, by dsimp [P] at *; omega, by omega, by dsimp [P] at *; omega, ?_⟩
  let r := b.val - a.val
  have hfix : f^[r] (f^[a.val] x) = f^[a.val] x := by
    rw [← Function.iterate_add_apply, show r + a.val = b.val by dsimp [r]; omega]
    exact heq.symm
  intro m
  change f^[a.val + r * m] x = _
  rw [Nat.add_comm, Function.iterate_add_apply, Function.iterate_mul]
  exact Function.iterate_fixed hfix m

/-- Uniform finite-temperature attention on scalar Boolean values. -/
noncomputable def uniformBitRead (w : List Bool) : ℝ :=
  softmaxAverage (ι := Fin w.length) (fun _ => 0) (fun i => if w.get i then 1 else 0)

private theorem ones_sum (w : List Bool) :
    (w.map (fun b => if b then (1 : ℝ) else 0)).sum = w.count true := by
  induction w with
  | nil => simp
  | cons a w ih => cases a <;> simp [ih, Nat.cast_add, add_comm]

theorem uniformBitRead_eq (w : List Bool) : uniformBitRead w = (w.count true : ℝ) / w.length := by
  unfold uniformBitRead softmaxAverage
  simp only [Real.exp_zero, one_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one]
  congr 1
  rw [← List.sum_ofFn, ← ones_sum]
  exact congrArg List.sum (List.ofFn_getElem_eq_map w (fun b => if b then (1 : ℝ) else 0))

/-- A time-homogeneous cache run from a specified initial state. -/
def binaryRun {S : Type*} (update : S → Bool → S) (x : S) (w : List Bool) : S :=
  w.foldl update x

private theorem run_rep {S : Type*} (update : S → Bool → S) (x : S) (b : Bool) (n : ℕ) :
    binaryRun update x (List.replicate n b) = (fun s => update s b)^[n] x := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    rw [List.replicate_succ, Function.iterate_succ_apply]
    exact ih _

/-- Equal-length histories can produce equal states while their attention
outputs differ by a fraction arbitrarily close to one. The witness length is
quadratic in the number of states for each fixed amplification. -/
theorem finite_cache_collision {S : Type*} [Fintype S] (update : S → Bool → S)
    (init : S) (A : ℕ) (hA : 0 < A) :
    let P := Fintype.card S
    ∃ u v : List Bool, 0 < u.length ∧ u.length = v.length ∧
      u.length ≤ 2 * P + A * (P + P ^ 2) ∧ binaryRun update init u = binaryRun update init v ∧
      (A : ℝ) / (A + 2) ≤ uniformBitRead v - uniformBitRead u := by
  let P := Fintype.card S
  let f (s : S) := update s false
  let g (s : S) := update s true
  obtain ⟨a, r, ha, hr, hrP, hf⟩ := unary_cycle f init
  obtain ⟨b, s, hb, hs, hsP, hg⟩ := unary_cycle g (f^[a] init)
  change a < P at ha
  change b < P at hb
  change r ≤ P at hrP
  change s ≤ P at hsP
  let D := r * s
  let m := P / D + 1
  let K := A * (m * D)
  have hD : 0 < D := Nat.mul_pos hr hs
  have hDp : D ≤ P ^ 2 := by simpa [D, pow_two] using Nat.mul_le_mul hrP hsP
  have hm : P < m * D := by
    dsimp [m]
    have hm' := Nat.mod_lt P hD
    have he := Nat.mod_add_div P D
    rw [Nat.succ_mul, Nat.mul_comm (P / D) D]
    omega
  have hm' : m * D ≤ P + D := by
    dsimp [m]
    rw [Nat.succ_mul]
    exact Nat.add_le_add_right (Nat.div_mul_le_self ..) _
  have hK : A * P ≤ K := Nat.mul_le_mul_left _ hm.le
  have hK' : K ≤ A * (P + P ^ 2) :=
    Nat.mul_le_mul_left _ (hm'.trans (Nat.add_le_add_left hDp _))
  have hKp : 0 < K := Nat.mul_pos hA (by omega)
  have hrfix : f^[a + K] init = f^[a] init := by
    rw [show K = r * (A * m * s) by dsimp [K, D]; ring]
    exact hf _
  have hsfix : g^[b + K] (f^[a] init) = g^[b] (f^[a] init) := by
    rw [show K = s * (A * m * r) by dsimp [K, D]; ring]
    exact hg _
  let u := List.replicate (a + K) false ++ List.replicate b true
  let v := List.replicate a false ++ List.replicate (b + K) true
  have hu : u.length = a + b + K := by simp [u]; omega
  have hv : v.length = a + b + K := by simp [v]; omega
  have hlen : u.length ≤ 2 * P + A * (P + P ^ 2) := by rw [hu]; omega
  refine ⟨u, v, by rw [hu]; omega, hu.trans hv.symm, hlen, ?_, ?_⟩
  · unfold u v binaryRun
    rw [List.foldl_append, List.foldl_append]
    change binaryRun update (binaryRun update init _) _ =
      binaryRun update (binaryRun update init _) _
    simp only [run_rep]
    change g^[b] (f^[a + K] init) = g^[b + K] (f^[a] init)
    rw [hrfix, hsfix]
  · have huc : u.count true = b := by simp [u, List.count_replicate]
    have hvc : v.count true = b + K := by simp [v, List.count_replicate]
    rw [uniformBitRead_eq, uniformBitRead_eq, huc, hvc, hu, hv]
    push_cast
    have hden : (0 : ℝ) < a + b + K := by exact_mod_cast (show 0 < a + b + K by omega)
    have hmain : A * (a + b) ≤ 2 * K := by
      calc
        _ ≤ A * (P + P) := Nat.mul_le_mul_left _ (by omega)
        _ ≤ 2 * K := by rw [Nat.mul_add]; omega
    have hm' : (A : ℝ) * (a + b) ≤ 2 * K := by exact_mod_cast hmain
    field_simp [hden, show (0 : ℝ) < A + 2 by positivity]
    nlinarith

/-- Any finite deterministic cache, even with a position-aware readout, incurs
at least 3/8 absolute error on a nonempty prefix of length ≤ 8P + 6P². -/
theorem uniform_attention_memory_lower {S : Type*} [Fintype S] (update : S → Bool → S)
    (init : S) (read : ℕ → S → ℝ) :
    let P := Fintype.card S
    ∃ w : List Bool, 0 < w.length ∧ w.length ≤ 8 * P + 6 * P ^ 2 ∧
      3 / 8 ≤ |read w.length (binaryRun update init w) - uniformBitRead w| := by
  obtain ⟨u, v, hpos, hlen, hbound, hstate, hgap⟩ :=
    finite_cache_collision update init 6 (by decide)
  norm_num at hgap
  have hub : u.length ≤ 8 * Fintype.card S + 6 * Fintype.card S ^ 2 := by omega
  by_cases h : 3 / 8 ≤ |read u.length (binaryRun update init u) - uniformBitRead u|
  · exact ⟨u, hpos, hub, h⟩
  · refine ⟨v, hlen ▸ hpos, hlen ▸ hub, le_of_not_gt fun h' => ?_⟩
    rw [← hlen, ← hstate] at h'
    have hu := abs_lt.mp (lt_of_not_ge h)
    have hv := abs_lt.mp h'
    linarith [hu.1, hu.2, hv.1, hv.2]

end RigorousNN.Autoregressive.Streaming
