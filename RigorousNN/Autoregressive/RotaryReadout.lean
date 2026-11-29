/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.RotaryAttention

/-!
# Position decoding with noisy rotary scores

For a bank of score probes with independent bounded absolute errors, a
classifier exists exactly when different labels have disjoint uncertainty
boxes. Rotary recurrence then obstructs every decoder on sufficiently distant
offsets, even if the decoder is nonlinear and can inspect all the probes.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Rotary

/-- Every observation consistent with the error budget must be labeled correctly. -/
def robustDecoder {S H Y : Type*} (F : S → H → ℝ) (y : S → Y) (η : ℝ)
    (decide : (H → ℝ) → Y) : Prop :=
  ∀ s z, (∀ h, |z h - F s h| ≤ η) → decide z = y s

/-- Independent additive score errors require a strict margin even at the boundary.
The unrestricted classifier may return any label outside the uncertainty boxes. -/
theorem robust_decoder_iff {S H Y : Type*} [Nonempty Y]
    (F : S → H → ℝ) (y : S → Y) (η : ℝ) :
    (∃ decode, robustDecoder F y η decode) ↔
      ∀ s t, y s ≠ y t → ∃ h, 2 * η < |F s h - F t h| := by
  classical
  constructor
  · rintro ⟨decode, hd⟩ s t hne
    by_contra! no
    let mid h := (F s h + F t h) / 2
    have hs : ∀ h, |mid h - F s h| ≤ η := by
      intro h
      apply abs_le.mpr
      obtain ⟨ha,hb⟩ := abs_le.mp (no h)
      dsimp [mid]
      constructor <;> linarith
    have ht : ∀ h, |mid h - F t h| ≤ η := by
      intro h
      apply abs_le.mpr
      obtain ⟨ha,hb⟩ := abs_le.mp (no h)
      dsimp [mid]
      constructor <;> linarith
    exact hne ((hd s mid hs).symm.trans (hd t mid ht))
  · intro sep
    let possible (z : H → ℝ) (s : S) := ∀ h, |z h - F s h| ≤ η
    refine ⟨fun z => if e : ∃ s, possible z s then y e.choose else Classical.choice inferInstance,
      fun s z hs => ?_⟩
    have e : ∃ t, possible z t := ⟨s, hs⟩
    simp only [dite_eq_left e]
    by_contra hn
    obtain ⟨h, hm⟩ := sep _ _ hn
    have h1 := abs_le.mp (e.choose_spec h)
    have h2 := abs_le.mp (hs h)
    exact hm.not_ge (abs_le.mpr ⟨by linarith, by linarith⟩)

/-- Simultaneous multihead position probes with common rotary frequencies. -/
noncomputable def probes {H : Type*} {d : ℕ} (f : Fin d → ℝ)
    (q k : H → Fin d → ℂ) (j : ℤ) : H → ℝ := fun h => score f (q h) (k h) j

/-- No score-only decoder can assign distinct labels to the two offsets with
the stated worst-case tolerance. The offset is uniform in the content probes,
decoder, and starting position. Queries and base keys remain fixed across
the comparison. There is no restriction on the number of probes. -/
theorem noisy_position_collision {K d : ℕ} (hK : 0 < K) (f : Fin d → ℝ) (L : ℕ) :
    ∃ p : ℕ, L ≤ p ∧ p ≤ L * K^d ∧ ∀ {H Y : Type} [Nonempty Y]
      (q k : H → Fin d → ℂ) (j : ℤ) (y : Bool → Y) (η : ℝ),
      y false ≠ y true →
      (∀ h, (2 * Real.pi / K) * ‖WithLp.toLp 2 (q h)‖ * ‖WithLp.toLp 2 (k h)‖ ≤ 2 * η) →
      ¬ ∃ decode, robustDecoder (fun b => probes f q k (if b then j+p else j)) y η decode := by
  obtain ⟨p, hlo, hhi, hp⟩ := score_return hK f L
  refine ⟨p, hlo, hhi, ?_⟩
  intro H Y _ q k j y η hne hn he
  obtain ⟨h, hh⟩ := (robust_decoder_iff ..).mp he false true hne
  change 2 * η < |score f (q h) (k h) j - score f (q h) (k h) (j+p)| at hh
  rw [abs_sub_comm] at hh
  exact hh.not_ge ((hp _ _ j).trans (hn h))

end RigorousNN.Autoregressive.Rotary
