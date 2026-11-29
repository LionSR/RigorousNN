/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.LoopedRadixTape

/-!
# Executable scalar feedback with an explicit perturbation margin

Interior positions use three probes of a rational vector to evaluate the true
rounded head. An explicit four-hinge plateau for each neighborhood evaluates
the MLP on rational inputs. The arithmetic agrees with the real network on
all rational registers, whether or not they are valid tape encodings.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.LoopedTape.Scalar.Execution

variable {A : Type*} {w m : ℕ}

/-- A three-probe normalized attention read at interior sites. The two boundary
sites take the full finite sum to preserve behavior on arbitrary registers. -/
def average (m : ℕ) (i : Fin w) (X : Vector ℚ w) : ℚ :=
  if h : 0 < i.val ∧ i.val + 1 < w then
    ((m:ℚ)^2 * X[i.val] + m * X[i.val + 1] + X[i.val-1]) / scale m
  else
    (∑ j : Fin w, (radixUnits m i.val j.val : ℚ) * X[j.val]) /
      ∑ j : Fin w, (radixUnits m i.val j.val : ℚ)

private theorem average_cast (m : ℕ) (i : Fin w) (X : Vector ℚ w) :
    (average m i X : ℝ) = stencilRead m i (fun j => (X[j.val] : ℝ)) := by
  unfold average
  split
  · rename_i h
    let l : Fin w := ⟨i.val-1, by omega⟩
    let r : Fin w := ⟨i.val+1, h.2⟩
    rw [stencil_interior l i r (by dsimp [l]; omega) rfl]
    push_cast
    rfl
  · simp [stencilRead]

/-- Compute a plateau from two affine ReLUs at each edge. -/
def pulseQ (s x : ℚ) : ℚ :=
  let ramp u := (max (u-s) 0 - max (u-(1-s)) 0)/(1-2*s)
  ramp (x+1) - ramp x

private theorem pulseQ_cast (s x : ℚ) : (pulseQ s x : ℝ) = tunedPulse (s:ℝ) (x:ℝ) := by
  simp [pulseQ, tunedPulse, tunedRamp]

/-- Evaluate the full scalar block, including nonzero read perturbations. -/
def step [Fintype A] (e : A ↪ Fin m) (rule : A → A → A → A)
    (δ : ℚ) (noise : Fin (w + 2) → ℚ) (X : Vector ℚ (w + 2)) : Vector ℚ (w + 2) :=
  Vector.ofFn fun i =>
    let u := (intervals m : ℚ) * (average m i X + noise i) + radixGuard m w i
    ∑ t : A × A × A, ((e (rule t.1 t.2.1 t.2.2)).val : ℚ) / (m - 1 : ℕ) *
      pulseQ (δ * intervals m) (u - packed e t)

/-- Exact agreement of the rational implementation and the normalized real
rounded-attention block on all inputs. -/
theorem step_spec [Fintype A] (e : A ↪ Fin m) (rule : A → A → A → A) (δ : ℚ)
    (noise : Fin (w + 2) → ℚ) (X : Vector ℚ (w + 2)) (i : Fin (w + 2)) :
    ((step e rule δ noise X)[i.val] : ℝ) =
      radixBlock e rule (δ:ℝ) (fun j => (noise j : ℝ)) (fun j => (X[j.val]:ℝ)) i := by
  simp only [step, Vector.getElem_ofFn, radixBlock]
  push_cast
  simp [pulseQ_cast, average_cast]

/-- Evaluate the tied numerical loop, caching one scalar per physical tape site. -/
def run [Fintype A] (e : A ↪ Fin m) (rule : A → A → A → A) (δ : ℚ)
    (noise : ℕ → Fin (w + 2) → ℚ) (X : Vector ℚ (w + 2)) : ℕ → Vector ℚ (w + 2)
  | 0 => X
  | t+1 => step e rule δ (noise t) (run e rule δ noise X t)

theorem run_spec [Fintype A] (e : A ↪ Fin m) (rule : A → A → A → A) (δ : ℚ)
    (noise : ℕ → Fin (w + 2) → ℚ) (X : Vector ℚ (w + 2)) (t : ℕ) :
    (fun i : Fin (w + 2) => ((run e rule δ noise X t)[i.val] : ℝ)) =
      radixRun e rule (δ:ℝ) (fun u j => (noise u j : ℝ)) (fun j => (X[j.val]:ℝ)) t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    funext i
    change ((step _ _ _ _ _)[i.val] : ℝ) = _
    rw [step_spec, ih]
    rfl

end RigorousNN.Autoregressive.LoopedTape.Scalar.Execution
