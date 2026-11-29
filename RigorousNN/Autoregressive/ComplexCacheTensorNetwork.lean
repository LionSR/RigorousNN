/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.CacheTensorNetwork

/-!
# Complex phases in finite-memory autoregressive tensor states

An arbitrary phase can accompany each binary conditional amplitude. Uniform
local phase errors can add coherently over the generation path, giving a
linear horizon cost in amplitude distance, in addition to the square-root
horizon cost for the real conditional angles.
-/

namespace RigorousNN.Autoregressive.Streaming

def phaseAlong (γ : Prefix → Bit → ℝ) (p : Prefix) : List Bit → ℝ
  | [] => 0
  | b :: w => γ p b + phaseAlong γ (b :: p) w

noncomputable def phaseFactor (x : ℝ) : ℂ := Complex.exp (Complex.I * x)

theorem phaseFactor_norm (x : ℝ) : ‖phaseFactor x‖ = 1 := by
  simp [phaseFactor, Complex.norm_exp]

theorem phaseFactor_add (x y : ℝ) : phaseFactor (x + y) = phaseFactor x * phaseFactor y := by
  simp [phaseFactor, mul_add, Complex.exp_add]

theorem phaseFactor_error (x y : ℝ) : ‖phaseFactor x - phaseFactor y‖ ≤ |x - y| := by
  have h : phaseFactor x - phaseFactor y = (phaseFactor (x - y) - 1) * phaseFactor y := by
    rw [sub_mul, one_mul, ← phaseFactor_add, sub_add_cancel]
  rw [h, norm_mul, phaseFactor_norm, mul_one]
  exact Real.norm_exp_I_mul_ofReal_sub_one_le

/-- Complex wavefunction with conditional phases. -/
noncomputable def phasedState (θ : Prefix → ℝ) (γ : Prefix → Bit → ℝ) (n : ℕ)
    (v : Fin n → Bit) : ℂ :=
  phaseFactor (phaseAlong γ [] (List.ofFn v)) * angleState θ n v

theorem phasedState_normalized (θ : Prefix → ℝ) (γ : Prefix → Bit → ℝ) (n : ℕ) :
    ∑ v : Fin n → Bit, ‖phasedState θ γ n v‖^2 = 1 := by
  simpa only [phasedState, norm_mul, phaseFactor_norm, one_mul, angleState, Complex.norm_real,
    Real.norm_eq_abs, sq_abs] using anglePath_normalized θ [] n

private theorem phaseAlong_error (γ δ : Prefix → Bit → ℝ) (η : ℝ) (p w : List Bit)
    (h : ∀ t : Prefix, t.length < p.length + w.length → ∀ b, |γ t b - δ t b| ≤ η) :
    |phaseAlong γ p w - phaseAlong δ p w| ≤ w.length * η := by
  induction w generalizing p with
  | nil => simp [phaseAlong]
  | cons b w ih =>
    have hi := ih (b :: p) (fun t ht a => h t
      (by simp only [List.length_cons] at ht ⊢; omega) a)
    have hb := h p (by simp) b
    simp only [phaseAlong, List.length_cons, Nat.cast_add, Nat.cast_one, add_mul, one_mul]
    rw [show γ p b + phaseAlong γ (b :: p) w - (δ p b + phaseAlong δ (b :: p) w) =
      (γ p b - δ p b) + (phaseAlong γ (b :: p) w - phaseAlong δ (b :: p) w) by ring]
    exact (abs_add_le ..).trans (by linarith)

theorem phasedState_error (θ φ : Prefix → ℝ) (γ δ : Prefix → Bit → ℝ) (n : ℕ) (ε η : ℝ)
    (hA : ∀ p : Prefix, p.length < n → 0 ≤ θ p ∧ θ p ≤ Real.pi / 2)
    (hB : ∀ p : Prefix, p.length < n → 0 ≤ φ p ∧ φ p ≤ Real.pi / 2)
    (hε : ∀ p : Prefix, p.length < n → |θ p - φ p| ≤ ε)
    (hph : ∀ p : Prefix, p.length < n → ∀ b, |γ p b - δ p b| ≤ η) :
    ∑ v : Fin n → Bit, ‖phasedState θ γ n v - phasedState φ δ n v‖^2 ≤
      2 * (n * ε ^ 2 + (n * η) ^ 2) := by
  let A := angleState θ n
  let B := angleState φ n
  have point (v : Fin n → Bit) : ‖phasedState θ γ n v - phasedState φ δ n v‖^2 ≤
      2 * (‖A v - B v‖^2 + (n * η) ^ 2 * ‖B v‖^2) := by
    let a := phaseAlong γ [] (List.ofFn v)
    let b := phaseAlong δ [] (List.ofFn v)
    have hp : |a - b| ≤ n * η := by
      simpa [a,b] using phaseAlong_error γ δ η [] (List.ofFn v) (by simpa using hph)
    have hx : phasedState θ γ n v - phasedState φ δ n v =
        phaseFactor a * (A v - B v) + (phaseFactor a - phaseFactor b) * B v := by
      unfold phasedState; dsimp [A,B,a,b]; ring
    have he : ‖phasedState θ γ n v - phasedState φ δ n v‖ ≤
        ‖A v - B v‖ + (n * η)*‖B v‖ := by
      rw [hx]
      apply (norm_add_le ..).trans
      rw [norm_mul, norm_mul, phaseFactor_norm, one_mul]
      exact add_le_add le_rfl
        (mul_le_mul_of_nonneg_right ((phaseFactor_error a b).trans hp) (norm_nonneg _))
    have hs := pow_le_pow_left₀ (norm_nonneg _) he 2
    nlinarith [sq_nonneg (‖A v - B v‖ - (n * η)*‖B v‖)]
  have hsum := Finset.sum_le_sum (s := Finset.univ) (fun v _ => point v)
  simp only [← Finset.mul_sum, Finset.sum_add_distrib] at hsum
  have hb : (∑ v, ‖B v‖^2) = 1 := by
    simpa only [B, angleState, Complex.norm_real, Real.norm_eq_abs, sq_abs] using
      anglePath_normalized φ [] n
  rw [hb, mul_one] at hsum
  have ha := angleState_error θ φ n ε hA hB hε
  exact hsum.trans (mul_le_mul_of_nonneg_left (add_le_add ha le_rfl) (by norm_num : (0 : ℝ) ≤ 2))

/-- Finite cached conditional angles and phases compile into the same bond
state, using complex MPS core entries. -/
theorem finite_cache_phased_mps {S : Type*} [Fintype S] (n : ℕ) (init : S)
    (step : ℕ → S → Bit → S) (read : ℕ → S → ℝ) (phase : ℕ → S → Bit → ℝ)
    (θ : Prefix → ℝ) (γ : Prefix → Bit → ℝ) (ε η : ℝ)
    (hA : ∀ p : Prefix, p.length < n → 0 ≤ θ p ∧ θ p ≤ Real.pi / 2)
    (hB : ∀ p : Prefix, p.length < n →
      0 ≤ read p.length (reached init step p) ∧ read p.length (reached init step p) ≤ Real.pi / 2)
    (hε : ∀ p : Prefix, p.length < n → |θ p - read p.length (reached init step p)| ≤ ε)
    (hph : ∀ p : Prefix, p.length < n → ∀ b,
      |γ p b - phase p.length (reached init step p) b| ≤ η) :
    ∃ m : OpenMPS n (Fintype.card S), (∑ v, ‖m.eval v‖^2) = 1 ∧
      ∑ v, ‖phasedState θ γ n v - m.eval v‖^2 ≤
      2 * (n * ε ^ 2 + (n * η) ^ 2) := by
  let φ (p : Prefix) := read p.length (reached init step p)
  let δ (p : Prefix) (b : Bit) := phase p.length (reached init step p) b
  let amp i s b := phaseFactor (phase i s b) * (angleEntry (read i s) b : ℂ)
  let m := complexMachineMPS n init step amp
  have run (p w : List Bit) :
      (weightedRun step amp p.length (reached init step p) w).2 =
        phaseFactor (phaseAlong δ p w) * (anglePath φ p w : ℂ) := by
    induction w generalizing p with
    | nil => simp [weightedRun, phaseAlong, phaseFactor, anglePath]
    | cons b w ih =>
      simp only [weightedRun, anglePath, phaseAlong, phaseFactor_add, Complex.ofReal_mul]
      change _ * (weightedRun step amp (b :: p).length (reached init step (b :: p)) w).2 = _
      rw [ih]
      dsimp [amp, δ, φ]
      ring
  have heq : m.eval = phasedState φ δ n := by
    funext v
    rw [show m = complexMachineMPS n init step amp from rfl, complexMachineMPS_eval]
    exact run [] _
  refine ⟨m, ?_⟩
  rw [heq]
  exact ⟨phasedState_normalized φ δ n, phasedState_error θ φ γ δ n ε η hA hB hε hph⟩

end RigorousNN.Autoregressive.Streaming
