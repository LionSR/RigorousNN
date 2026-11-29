/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TensorialRNN
import RigorousNN.Autoregressive.ConditionalAngles

/-!
# From finite streaming attention to matrix product states

The deterministic state of a streaming decoder indexes the MPS bond.
Transitions may depend on the site. A binary conditional distribution is
represented by real amplitudes (cos θ, sin θ), with θ in the first quadrant.
A uniform prefix angle error ε gives squared wavefunction error at most nε².
-/

namespace RigorousNN.Autoregressive.Streaming

variable {S : Type*}

/-- Read a weighted deterministic automaton in site order. -/
def weightedRun {F : Type*} [Monoid F] (step : ℕ → S → Bit → S)
    (amp : ℕ → S → Bit → F)
    (i : ℕ) (s : S) : List Bit → S × F
  | [] => (s, 1)
  | b :: w =>
    let tail := weightedRun step amp (i + 1) (step i s b) w
    (tail.1, amp i s b * tail.2)

theorem weightedRun_append {F : Type*} [Monoid F] (step : ℕ → S → Bit → S) (amp : ℕ → S → Bit → F)
    (i : ℕ) (s : S) (u v : List Bit) :
    weightedRun step amp i s (u ++ v) =
      let a := weightedRun step amp i s u
      let b := weightedRun step amp (i + u.length) a.1 v
      (b.1, a.2 * b.2) := by
  induction u generalizing i s with
  | nil => simp [weightedRun]
  | cons x u ih =>
    simp only [List.cons_append, weightedRun, ih, List.length_cons]
    rw [show i + 1 + u.length = i + (u.length + 1) by omega, mul_assoc]

/-- Actual open-boundary MPS with one bond index for each cache state. -/
noncomputable def complexMachineMPS [Fintype S] (n : ℕ) (init : S) (step : ℕ → S → Bit → S)
    (amp : ℕ → S → Bit → ℂ) : OpenMPS n (Fintype.card S) := by
  let ix := Fintype.equivFin S
  exact ⟨fun a => if a = ix init then 1 else 0,
    fun i b => Matrix.of fun a c => if c = ix (step i (ix.symm a) b) then amp i (ix.symm a) b
      else 0, fun _ => 1⟩

private def wordPrefix {n : ℕ} (v : Fin n → Bit) (k : ℕ) (hk : k ≤ n) : List Bit :=
  List.ofFn (fun j : Fin k => v ⟨j.val, lt_of_lt_of_le j.isLt hk⟩)

private theorem wordPrefix_succ {n : ℕ} (v : Fin n → Bit) (k : ℕ) (hk : k + 1 ≤ n) :
    wordPrefix v (k + 1) hk = wordPrefix v k (by omega) ++ [v ⟨k, hk⟩] := by
  rw [wordPrefix, List.ofFn_succ', List.concat_eq_append]; rfl

theorem complexMachineMPS_eval [Fintype S] (n : ℕ) (init : S) (step : ℕ → S → Bit → S)
    (amp : ℕ → S → Bit → ℂ) (v : Fin n → Bit) :
    (complexMachineMPS n init step amp).eval v = (weightedRun step amp 0 init (List.ofFn v)).2 := by
  classical
  let ix := Fintype.equivFin S
  let m := complexMachineMPS n init step amp
  have hp (k : ℕ) (hk : k ≤ n) (a : Fin (Fintype.card S)) :
      m.prefixVec v k hk a =
        let st := weightedRun step amp 0 init (wordPrefix v k hk)
        if a = ix st.1 then st.2 else 0 := by
    induction k generalizing a with
    | zero => simp [m, complexMachineMPS, OpenMPS.prefixVec, wordPrefix, weightedRun, ix]
    | succ k ih =>
      simp only [OpenMPS.prefixVec, Matrix.vecMul, dotProduct, ih, wordPrefix_succ,
        weightedRun_append, weightedRun, mul_one]
      change (∑ x, (if x = ix _ then _ else 0) *
        (if a = ix (step k (ix.symm x) _) then _ else 0)) = _
      simp only [ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte,
        Equiv.symm_apply_apply]
      simp [ix, wordPrefix, mul_ite]
  change (∑ a, m.prefixVec v n le_rfl a * 1) = _
  simp only [hp, mul_one, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  rfl

/-- Real-emission specialization of the same tensor compiler. -/
noncomputable def machineMPS [Fintype S] (n : ℕ) (init : S) (step : ℕ → S → Bit → S)
    (amp : ℕ → S → Bit → ℝ) : OpenMPS n (Fintype.card S) :=
  complexMachineMPS n init step (fun i s b => (amp i s b : ℂ))

theorem machineMPS_eval [Fintype S] (n : ℕ) (init : S) (step : ℕ → S → Bit → S)
    (amp : ℕ → S → Bit → ℝ) (v : Fin n → Bit) :
    (machineMPS n init step amp).eval v = ((weightedRun step amp 0 init (List.ofFn v)).2 : ℂ) := by
  rw [machineMPS, complexMachineMPS_eval]
  have castRun (w : List Bit) (i : ℕ) (s : S) :
      (weightedRun step (fun i s b => (amp i s b : ℂ)) i s w).2 =
        ((weightedRun step amp i s w).2 : ℂ) := by
    induction w generalizing i s with
    | nil => simp [weightedRun]
    | cons b w ih => simp [weightedRun, ih]
  exact castRun _ _ _

/-- Reachable cache on a newest-first prefix. Absolute site is available to
the transition, as it is to a site-dependent MPS core. -/
def reached (init : S) (step : ℕ → S → Bit → S) : Prefix → S
  | [] => init
  | b :: p => step p.length (reached init step p) b

theorem machineMPS_angle [Fintype S] (n : ℕ) (init : S) (step : ℕ → S → Bit → S)
    (read : ℕ → S → ℝ) :
    let φ (p : Prefix) := read p.length (reached init step p)
    (machineMPS n init step (fun i s b => angleEntry (read i s) b)).eval = angleState φ n := by
  let φ (p : Prefix) := read p.length (reached init step p)
  have hr (p w : List Bit) :
      (weightedRun step (fun i s b => angleEntry (read i s) b) p.length (reached init step p) w).2 =
        anglePath φ p w := by
    induction w generalizing p with
    | nil => rfl
    | cons b w ih => simp only [weightedRun, anglePath]; rw [← ih]; rfl
  funext v
  rw [machineMPS_eval]
  exact congrArg (fun x : ℝ => (x : ℂ)) (hr [] _)

/-- Whole-state bridge from a uniform scalar streaming approximation. -/
theorem finite_cache_angle_mps_normalized [Fintype S] (n : ℕ) (init : S) (step : ℕ → S → Bit → S)
    (read : ℕ → S → ℝ) (θ : Prefix → ℝ) (ε : ℝ)
    (hA : ∀ p : Prefix, p.length < n → 0 ≤ θ p ∧ θ p ≤ Real.pi / 2)
    (hB : ∀ p : Prefix, p.length < n →
      0 ≤ read p.length (reached init step p) ∧ read p.length (reached init step p) ≤ Real.pi / 2)
    (hε : ∀ p : Prefix, p.length < n → |θ p - read p.length (reached init step p)| ≤ ε) :
    ∃ m : OpenMPS n (Fintype.card S), (∑ v, ‖m.eval v‖^2) = 1 ∧
      ∑ v, ‖angleState θ n v - m.eval v‖^2 ≤ n * ε ^ 2 := by
  refine ⟨machineMPS n init step (fun i s b => angleEntry (read i s) b), ?_⟩
  rw [machineMPS_angle]
  constructor
  · simpa only [angleState, Complex.norm_real, Real.norm_eq_abs, sq_abs] using
      anglePath_normalized (fun p => read p.length (reached init step p)) [] n
  · exact angleState_error θ _ n ε hA hB hε

/-- Whole-state bridge from a uniform scalar streaming approximation. -/
theorem finite_cache_angle_mps [Fintype S] (n : ℕ) (init : S) (step : ℕ → S → Bit → S)
    (read : ℕ → S → ℝ) (θ : Prefix → ℝ) (ε : ℝ)
    (hA : ∀ p : Prefix, p.length < n → 0 ≤ θ p ∧ θ p ≤ Real.pi / 2)
    (hB : ∀ p : Prefix, p.length < n →
      0 ≤ read p.length (reached init step p) ∧ read p.length (reached init step p) ≤ Real.pi / 2)
    (hε : ∀ p : Prefix, p.length < n → |θ p - read p.length (reached init step p)| ≤ ε) :
    ∃ m : OpenMPS n (Fintype.card S), ∑ v, ‖angleState θ n v - m.eval v‖^2 ≤ n * ε ^ 2 := by
  obtain ⟨m, _, he⟩ := finite_cache_angle_mps_normalized n init step read θ ε hA hB hε
  exact ⟨m, he⟩

end RigorousNN.Autoregressive.Streaming
