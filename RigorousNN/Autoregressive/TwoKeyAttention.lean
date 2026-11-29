/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.GroupedQueryDimension
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Identifying bilinear attention from observed scalar outputs

A singleton prompt reveals the effective linear value map of a head. With
two keys, one the zero vector, the nonzero value then identifies a binary
softmax probability. This recovers the entire bilinear score even along
directions where the value itself vanishes.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Attention

open Matrix Finset

/-- Probability of the second key when its score exceeds the first by `z`. -/
noncomputable def secondKeyProb (z : ℝ) : ℝ := Real.exp z / (1 + Real.exp z)

/-- Exact output on two scalar-valued keys, expressed in their score difference. -/
noncomputable def twoKeyRead (z v₀ v₁ : ℝ) : ℝ :=
  (1 - secondKeyProb z) * v₀ + secondKeyProb z * v₁

theorem secondKeyProb_injective : Function.Injective secondKeyProb := by
  intro a b h
  unfold secondKeyProb at h
  have hh := (div_eq_div_iff (by positivity : 1 + Real.exp a ≠ 0)
    (by positivity : 1 + Real.exp b ≠ 0)).mp h
  exact Real.exp_injective (by linarith)

theorem secondKeyProb_mem (z : ℝ) : 0 < secondKeyProb z ∧ secondKeyProb z < 1 := by
  unfold secondKeyProb
  exact ⟨by positivity,(div_lt_one (by positivity)).mpr (by linarith)⟩

theorem twoKeyRead_softmax (s₀ s₁ v₀ v₁ : ℝ) :
    twoKeyRead (s₁ - s₀) v₀ v₁ =
      ∑ j : Fin 2, softmax (Matrix.of fun (_ : Fin 1) => ![s₀, s₁]) 0 j * ![v₀, v₁] j := by
  simp [twoKeyRead, secondKeyProb, softmax, Fin.sum_univ_two, Real.exp_sub]
  field_simp
  ring

/-- Summing two heads with opposite score differences and the same endpoints
erases all dependence on the scores on every two-key prompt. -/
theorem opposite_pair_sum (z v₀ v₁ : ℝ) :
    twoKeyRead z v₀ v₁ + twoKeyRead (-z) v₀ v₁ = v₀ + v₁ := by
  have h : secondKeyProb (-z) = 1 - secondKeyProb z := by
    unfold secondKeyProb
    rw [Real.exp_neg]
    field_simp [(Real.exp_pos z).ne']
    ring
  rw [twoKeyRead,twoKeyRead,h]
  ring

/-- Unrestricted linear query and key projections combine to one bilinear form. -/
def bilinearScore {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) (q : Fin m → ℝ) (x : Fin n → ℝ) :
    ℝ := q ⬝ᵥ A.mulVec x

/-- Observable head output on a singleton prompt. -/
def singletonOutput {n : ℕ} (v x : Fin n → ℝ) : ℝ := v ⬝ᵥ x

/-- Observable head output on two keys with a common scalar linear value map.
The query is an independently supplied vector and there are no positional biases. -/
noncomputable def pairOutput {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) (v : Fin n → ℝ)
    (q : Fin m → ℝ) (x y : Fin n → ℝ) : ℝ :=
  twoKeyRead (bilinearScore A q y - bilinearScore A q x) (v ⬝ᵥ x) (v ⬝ᵥ y)

/-- Singleton and two-key outputs identify all score coefficients of any head
with a nonzero effective scalar value map, even when the candidate refits that map. -/
theorem one_two_key_identify {m n : ℕ} (A B : Matrix (Fin m) (Fin n) ℝ)
    (v w : Fin n → ℝ) (hv : v ≠ 0)
    (one : ∀ x, singletonOutput v x = singletonOutput w x)
    (two : ∀ q x, pairOutput A v q 0 x = pairOutput B w q 0 x) : A = B ∧ v = w := by
  have hvalue : v = w := funext fun j => by simpa [singletonOutput] using one (Pi.single j 1)
  subst w
  have nonzero_case (q x) (hx : v ⬝ᵥ x ≠ 0) : bilinearScore A q x = bilinearScore B q x := by
    apply secondKeyProb_injective
    apply mul_right_cancel₀ hx
    simpa [pairOutput,twoKeyRead,bilinearScore] using two q x
  obtain ⟨j,hj⟩ : ∃ j, v j ≠ 0 := by
    by_contra! h
    exact hv (funext h)
  let u : Fin n → ℝ := Pi.single j 1
  have hu : v ⬝ᵥ u ≠ 0 := by simpa [u] using hj
  have all (q x) : bilinearScore A q x = bilinearScore B q x := by
    by_cases hx : v ⬝ᵥ x = 0
    · have hsum : v ⬝ᵥ (x+u) ≠ 0 := by rwa [dotProduct_add,hx,zero_add]
      have h := nonzero_case q (x+u) hsum
      have h' := nonzero_case q u hu
      simp only [bilinearScore, Matrix.mulVec_add, dotProduct_add] at h h' ⊢
      linarith
    · exact nonzero_case q x hx
  refine ⟨?_,rfl⟩
  ext i j
  simpa [bilinearScore,Matrix.mulVec,single_dotProduct,dotProduct_single] using
    all (Pi.single i 1) (Pi.single j 1)

/-- The stacked score rank is both achieved and necessary for lossless
shared-key representation of *outputs* on all singleton and two-key prompts.
Each head is observable separately and has a nonzero effective linear value. -/
theorem multiQuery_output_min_width {H m n : ℕ} (A : Fin H → Matrix (Fin m) (Fin n) ℝ)
    (v : Fin H → Fin n → ℝ) (hv : ∀ h, v h ≠ 0) :
    let width := (stackHeads A).rank
    (∃ (Q : Fin H → Matrix (Fin m) (Fin width) ℝ) (K : Matrix (Fin n) (Fin width) ℝ),
      ∀ h, Q h * K.transpose = A h) ∧
    ∀ (r : ℕ) (Q : Fin H → Matrix (Fin m) (Fin r) ℝ) (K : Matrix (Fin n) (Fin r) ℝ)
      (u : Fin H → Fin n → ℝ),
      (∀ h x, singletonOutput (v h) x = singletonOutput (u h) x) →
      (∀ h q x, pairOutput (A h) (v h) q 0 x = pairOutput (Q h * K.transpose) (u h) q 0 x) →
      width ≤ r := by
  constructor
  · obtain ⟨U,K,h⟩ := exists_query_key_factorization (stackHeads A)
    refine ⟨headRows U,K,fun i => ?_⟩
    rw [← headRows_mul, h, headRows_stackHeads]
  · intro r Q K u hone htwo
    have ident (h) := (one_two_key_identify (A h) (Q h * K.transpose) (v h) (u h)
      (hv h) (hone h) (htwo h)).1
    have he : stackHeads A = stackHeads Q * K.transpose := by
      ext i j
      obtain ⟨⟨h,a⟩,rfl⟩ := finProdFinEquiv.surjective i
      change headRows (stackHeads A) h a j = headRows (stackHeads Q * K.transpose) h a j
      rw [headRows_mul, headRows_stackHeads, headRows_stackHeads, ident]
    change (stackHeads A).rank ≤ r
    rw [he]
    exact (Matrix.rank_mul_le_left ..).trans (stackHeads Q).rank_le_width

end RigorousNN.Autoregressive.Attention
