/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.SoftmaxMargin
public import RigorousNN.Autoregressive.LinearMachine
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Data.Fin.Tuple.Basic
public import Mathlib.Logic.Function.Iterate
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Scalar positional softmax realizes recurrent updates with continuous feedback

The initial value has softmax weight one. Successive emitted tokens have
unnormalized weights `1, 2, 4, …`, so each new token has as much weight as
its entire preceding context. A shared value-emission map can therefore
implement any recurrent update available to it. This model feeds real-valued
tokens back into the next step and permits unbounded positional logits.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.GeometricFeedback

/-- Unit scalar queries and these scalar positional keys give the required logits. -/
noncomputable def positionScore (j : ℕ) : ℝ := ((j - 1 : ℕ) : ℝ) * Real.log 2

theorem exp_positionScore (j : ℕ) : Real.exp (positionScore j) = (2 : ℝ) ^ (j - 1) := by
  rw [positionScore, Real.exp_nat_mul, Real.exp_log (by norm_num)]

/-- The total unnormalized mass after `t` generated tokens is exactly `2^t`. -/
theorem partition (t : ℕ) :
    ∑ j : Fin (t + 1), Real.exp (positionScore j.val) = (2 : ℝ) ^ t := by
  induction t with
  | zero => simp [exp_positionScore]
  | succ t ih =>
    rw [Fin.sum_univ_castSucc]
    change (∑ j : Fin (t + 1), Real.exp (positionScore j.val)) +
      Real.exp (positionScore (t + 1)) = _
    rw [ih, exp_positionScore, Nat.add_sub_cancel, pow_succ]
    ring

/-- One softmax distribution shared by every coordinate of the vector values. -/
noncomputable def read {ι : Type*} {t : ℕ} (history : Fin (t + 1) → ι → ℝ) : ι → ℝ :=
  fun i => softmaxAverage (fun j => positionScore j.val) (fun j => history j i)

/-- Every new value receives exactly half of the available attention mass. -/
theorem read_snoc {ι : Type*} {t : ℕ} (history : Fin (t + 1) → ι → ℝ) (v : ι → ℝ) (i : ι) :
    read (Fin.snoc history v) i = (read history i + v i) / 2 := by
  simp only [read, softmaxAverage, partition]
  rw [Fin.sum_univ_castSucc]
  simp only [Fin.val_castSucc, Fin.snoc_castSucc, Fin.val_last, Fin.snoc_last,
    exp_positionScore, Nat.add_sub_cancel, pow_succ]
  field_simp

/-- The first token stores the input vector. Later tokens are emitted by applying
the single fixed map `x ↦ 2F(x) − x` to the observed softmax context. -/
noncomputable def history {ι : Type*} (F : (ι → ℝ) → (ι → ℝ)) (input : ι → ℝ) :
    (t : ℕ) → Fin (t + 1) → ι → ℝ
  | 0 => fun _ => input
  | t + 1 =>
    let prev := history F input t
    let x := read prev
    Fin.snoc prev (fun i => 2 * F x i - x i)

/-- One scalar positional head with continuous feedback reproduces the complete
trajectory of its fixed update map. -/
theorem read_history {ι : Type*} (F : (ι → ℝ) → (ι → ℝ)) (input : ι → ℝ) (t : ℕ) :
    read (history F input t) = F^[t] input := by
  induction t with
  | zero =>
    funext i
    simp [history, read, softmaxAverage, Function.iterate_zero,
      exp_positionScore]
  | succ t ih =>
    funext i
    simp only [history, read_snoc, ih, Function.iterate_succ_apply']
    ring

open Turing RationalStacks

/-- The same finite rational ReLU expressions, interpreted on real head outputs. -/
noncomputable def evalReal {ι : Type*} (x : ι → ℝ) : Circuit ι → ℝ
  | .input i => x i
  | .const c => c
  | .add f g => evalReal x f + evalReal x g
  | .scale c f => (c : ℝ) * evalReal x f
  | .relu f => max (evalReal x f) 0

theorem evalReal_cast {ι : Type*} (x : ι → ℚ) (f : Circuit ι) :
    evalReal (fun i => (x i : ℝ)) f = (f.eval x : ℝ) := by
  induction f <;> simp_all [evalReal, Circuit.eval, Rat.cast_max]

variable {Γ Λ : Type*} [Inhabited Γ] [Inhabited Λ] [DecidableEq Γ] [DecidableEq Λ]
  [Fintype Γ] [Fintype Λ]

/-- One shared update circuit per coordinate of the recurrent state. -/
noncomputable def realStep (M : TM0.Machine Γ Λ) (x : Register Γ Λ → ℝ)
    (i : Register Γ Λ) : ℝ := evalReal x (nextCircuit M i)

omit [Inhabited Γ] in
/-- The actual continuous value emitted for the next context is a finite
rational ReLU expression in the preceding softmax read. -/
theorem emitted_value_is_circuit (M : TM0.Machine Γ Λ) (x : Register Γ Λ → ℝ)
    (i : Register Γ Λ) :
    2 * realStep M x i - x i =
      evalReal x (.add (.scale 2 (nextCircuit M i)) (.scale (-1) (.input i))) := by
  simp [evalReal, realStep]
  ring

/-- The attention context equals the encoding of the complete Turing configuration
at every time, using fixed circuits and scalar positional queries and keys. -/
theorem softmax_simulates (M : TM0.Machine Γ Λ) (word : List Γ) (t : ℕ) :
    read (history (realStep M) (fun i => (encode (TM0.init word) i : ℝ)) t) =
      fun i => (encode (tmAt M word t) i : ℝ) := by
  rw [read_history]
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [Function.iterate_succ_apply', ih]
    funext i
    rw [realStep, evalReal_cast, nextCircuit_correct, act_eq_step]
    rfl

/-- The fixed halt circuit applied to the head's last context detects exactly
the times when the simulated machine has halted. -/
theorem softmax_halt_iff (M : TM0.Machine Γ Λ) (word : List Γ) (t : ℕ) :
    evalReal (read (history (realStep M) (fun i => (encode (TM0.init word) i : ℝ)) t))
      (haltCircuit M) = 1 ↔ TM0.step M (tmAt M word t) = none := by
  rw [softmax_simulates, evalReal_cast]
  have hh := rollout_halt_iff M word t
  rw [rollout_exact] at hh
  exact_mod_cast hh

end RigorousNN.Autoregressive.GeometricFeedback
