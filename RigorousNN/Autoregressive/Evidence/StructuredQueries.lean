/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Evidence.FourierBound
import RigorousNN.Autoregressive.Evidence.LinearReread

/-!
# How a query distribution changes the value of rereading

After prefill the question is a parity mask sampled independently of the
context. A raw address read can shift a Fourier frequency by one coordinate.
The decoding advantage therefore depends on the greatest query probability
contained in any Hamming ball of the read radius.
-/

open scoped BigOperators
open RigorousNN.Autoregressive.Attention

namespace RigorousNN.Autoregressive.Evidence

/-- The real Walsh character associated to a binary query mask. -/
def character {n : ℕ} (x u : WalshIndex n) : ℝ :=
  (-1 : ℝ) ^ (∑ i, x i * u i).val

private theorem ofReal_character {n : ℕ} (x u : WalshIndex n) :
    (character x u : ℂ) = walshRows id x u := by
  simp [character, walshRows_eq_binary_dot]

private theorem character_eq_neg_sign {n : ℕ} (x u : WalshIndex n) :
    character x u = -sign (parity x u) := by
  have h := congrArg (fun A : Matrix (WalshIndex n) (WalshIndex n) ℂ => A x u) (signTable_parity n)
  change (sign (parity x u) : ℂ) = -(walshRows id x u) at h
  apply Complex.ofReal_injective
  simp [ofReal_character, h]

private theorem character_sq {n : ℕ} (x u : WalshIndex n) : character x u ^ 2 = 1 := by
  rw [character_eq_neg_sign]
  cases parity x u <;> norm_num [sign]

private theorem character_symm {n : ℕ} (x u : WalshIndex n) :
    character x u = character u x := by simp [character, mul_comm]

private theorem character_add {n : ℕ} (x u v : WalshIndex n) :
    character x (u + v) = character x u * character x v := by
  have h (a b : ZMod 2) : (-1 : ℝ) ^ (a + b).val = (-1 : ℝ) ^ a.val * (-1 : ℝ) ^ b.val := by
    have hh (a b : Fin 2) :
        (-1 : ℝ) ^ (a + b).val = (-1 : ℝ) ^ a.val * (-1 : ℝ) ^ b.val := by
      fin_cases a <;> fin_cases b <;> norm_num [Fin.add_def]
    exact hh a b
  simp [character, mul_add, Finset.sum_add_distrib, h]

private theorem character_orth {n : ℕ} (x y : WalshIndex n) :
    (∑ u, character x u * character y u) = if x = y then (2 : ℝ) ^ n else 0 := by
  simpa only [character_eq_neg_sign, neg_mul_neg] using sum_sign_parity_pair x y

/-- Coefficients use the uniform probability measure on contexts. -/
noncomputable def walshCoefficient {n : ℕ} (f : WalshIndex n → ℝ) (u : WalshIndex n) : ℝ :=
  (∑ x, f x * character x u) / (2 : ℝ) ^ n

/-- Parseval's bilinear identity for real functions on the binary cube. -/
theorem walshCoefficient_parseval {n : ℕ} (f g : WalshIndex n → ℝ) :
    (∑ u, walshCoefficient f u * walshCoefficient g u) =
      (∑ x, f x * g x) / (2 : ℝ) ^ n := by
  have hsum :
      (∑ u, (∑ x, f x * character x u) * ∑ y, g y * character y u) =
      ∑ x, ∑ y, f x * g y * (∑ u, character x u * character y u) := by
    simp_rw [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro x _
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro y _
    apply Finset.sum_congr rfl
    intro u _
    ring
  simp_rw [walshCoefficient, div_mul_div_comm, ← Finset.sum_div, hsum, character_orth,
    mul_ite, mul_zero]
  simp [← Finset.sum_mul]
  field_simp

private theorem walshCoefficient_shift {n : ℕ} (f : WalshIndex n → ℝ) (q u : WalshIndex n) :
    walshCoefficient (fun x => f x * character x q) u = walshCoefficient f (q + u) := by
  simp [walshCoefficient, character_add, mul_assoc]

private theorem walshCoefficient_const {n : ℕ} (c : ℝ) (u : WalshIndex n) (hu : u ≠ 0) :
    walshCoefficient (fun _ => c) u = 0 := by
  have h : (∑ x, character u x) = 0 := by
    simpa [character, Ne.symm hu] using character_orth (0 : WalshIndex n) u
  have hz : (∑ x, character x u) = 0 := by
    calc
      _ = ∑ x, character u x := Finset.sum_congr rfl fun x _ => character_symm x u
      _ = 0 := h
  simp [walshCoefficient, ← Finset.mul_sum, hz]

/-- A raw coordinate returns true when its field bit equals one. -/
def contextBit {n : ℕ} (x : WalshIndex n) (i : Fin n) : Bool := decide (x i ≠ 0)

private def unitMask {n : ℕ} (i : Fin n) : WalshIndex n :=
  fun j => if i = j then 1 else 0

private theorem character_unit {n : ℕ} (x : WalshIndex n) (i : Fin n) :
    character x (unitMask i) = if contextBit x i then -1 else 1 := by
  have h (v : ZMod 2) : (-1 : ℝ) ^ v.val = if v ≠ 0 then -1 else 1 := by
    have hh (a : Fin 2) : (-1 : ℝ) ^ a.val = if a ≠ 0 then -1 else 1 := by
      fin_cases a <;> norm_num
    exact hh v
  simp [character, unitMask, mul_ite, h, contextBit]

private theorem norm_unit {n : ℕ} (i : Fin n) : hammingNorm (unitMask i) = 1 := by
  classical
  have he : Finset.univ.filter (fun j : Fin n => i = j) = {i} := by ext; simp [eq_comm]
  simp [hammingNorm, unitMask, he]

private theorem unit_shift_dist {n : ℕ} (u : WalshIndex n) (i : Fin n) :
    hammingDist u (unitMask i + u) = 1 := by
  rw [hammingDist_eq_hammingNorm, add_comm (unitMask i), neg_add_cancel_left, norm_unit]

private theorem norm_add_eq_dist {n : ℕ} (u v : WalshIndex n) :
    hammingNorm (u + v) = hammingDist u v := by
  rw [hammingDist_eq_hammingNorm, ZModModule.neg_eq_self]

private theorem walshCoefficient_branch {n : ℕ} (i : Fin n) (f₀ f₁ : WalshIndex n → ℝ)
    (u : WalshIndex n) :
    walshCoefficient (fun x => if contextBit x i then f₁ x else f₀ x) u =
      (walshCoefficient f₀ u + walshCoefficient f₁ u +
        walshCoefficient f₀ (unitMask i + u) - walshCoefficient f₁ (unitMask i + u)) / 2 := by
  have he (x : WalshIndex n) : (if contextBit x i then f₁ x else f₀ x) =
      (f₀ x + f₁ x + f₀ x * character x (unitMask i) - f₁ x * character x (unitMask i)) / 2 := by
    rw [character_unit]
    cases contextBit x i <;> norm_num; ring
  rw [← walshCoefficient_shift, ← walshCoefficient_shift]
  simp [walshCoefficient, he, add_mul, sub_mul, div_mul_eq_mul_div,
    Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_div]
  ring

/-- Depth-r adaptive coordinate reads have no Fourier coefficient above
degree r, for arbitrary real codings of the leaf labels. -/
theorem ReadTree.walshCoefficient_eq_zero {n r : ℕ} {O : Type*}
    (tree : ReadTree (Fin n) O r) (out : O → ℝ) (u : WalshIndex n) (hu : r < hammingNorm u) :
    walshCoefficient (fun x => out (tree.run (contextBit x))) u = 0 := by
  induction tree generalizing u with
  | leaf value =>
    exact walshCoefficient_const (out value) u (hammingNorm_pos_iff.mp (Nat.zero_lt_of_lt hu))
  | @probe r i zero one ih₀ ih₁ =>
    have h₁ : r < hammingNorm (unitMask i + u) := by
      have ht := hammingDist_triangle u (unitMask i + u) 0
      rw [hammingDist_zero_right, unit_shift_dist, hammingDist_zero_right] at ht
      omega
    have h₀ : r < hammingNorm u := by omega
    have he (x : WalshIndex n) : out ((ReadTree.probe i zero one).run (contextBit x)) =
        if contextBit x i then out (one.run (contextBit x)) else out (zero.run (contextBit x)) := by
      cases h : contextBit x i <;> simp [ReadTree.run, h]
    simp only [he]
    rw [walshCoefficient_branch, ih₀ _ h₀, ih₁ _ h₀, ih₀ _ h₁, ih₁ _ h₁]
    norm_num

/-- A weighted family of unit coefficient vectors with prescribed support
has total correlation controlled by the largest mass meeting one coordinate. -/
private theorem local_frame {S Q U : Type*} [Fintype S] [Fintype Q] [Fintype U]
    (a : S → U → ℝ) (b : S → Q → U → ℝ) (w : Q → ℝ)
    (hw : ∀ q, 0 ≤ w q) (hw₁ : ∑ q, w q = 1)
    (hit : U → Q → Prop) [∀ u q, Decidable (hit u q)]
    (ha : ∑ s, ∑ u, (a s u) ^ 2 = 1) (hb : ∀ s q, ∑ u, (b s q u) ^ 2 = 1)
    (hsupp : ∀ s q u, ¬ hit u q → b s q u = 0)
    (M : ℝ) (hM : ∀ u, (∑ q, if hit u q then w q else 0) ≤ M) :
    (∑ s, ∑ q, ∑ u, w q * (a s u * b s q u)) ≤ Real.sqrt (M * Fintype.card S) := by
  classical
  let l (p : S × Q × U) := Real.sqrt (w p.2.1) * (if hit p.2.2 p.2.1 then a p.1 p.2.2 else 0)
  let z (p : S × Q × U) := Real.sqrt (w p.2.1) * b p.1 p.2.1 p.2.2
  have hlz (s : S) (q : Q) (u : U) : l (s,q,u) * z (s,q,u) = w q * (a s u * b s q u) := by
    by_cases h : hit u q
    · simp only [l, z, ite_eq_left h]
      rw [show Real.sqrt (w q) * a s u * (Real.sqrt (w q) * b s q u) =
          (Real.sqrt (w q))^2 * (a s u * b s q u) by ring, Real.sq_sqrt (hw q)]
    · simp [l, z, h, hsupp _ _ _ h]
  have hl (s : S) (q : Q) (u : U) : l (s,q,u)^2 =
      (a s u)^2 * (if hit u q then w q else 0) := by
    by_cases h : hit u q <;> simp [l, h, mul_pow, Real.sq_sqrt (hw q), mul_comm]
  have hz (s : S) (q : Q) (u : U) : z (s,q,u)^2 = w q * (b s q u)^2 := by
    simp [z, mul_pow, Real.sq_sqrt (hw q)]
  have hl₂ : (∑ p, l p ^ 2) ≤ M := by
    simp only [Fintype.sum_prod_type, hl]
    calc
      _ = ∑ s, ∑ u, (a s u)^2 * (∑ q, if hit u q then w q else 0) := by
        apply Finset.sum_congr rfl
        intro s _
        rw [Finset.sum_comm]
        simp [Finset.mul_sum]
      _ ≤ ∑ s, ∑ u, (a s u)^2 * M := by
        exact Finset.sum_le_sum fun s _ =>
          Finset.sum_le_sum fun u _ => mul_le_mul_of_nonneg_left (hM u) (sq_nonneg _)
      _ = M := by simp [← Finset.sum_mul, ha]
  have hz₂ : (∑ p, z p ^ 2) = Fintype.card S := by
    simp [Fintype.sum_prod_type, hz, ← Finset.mul_sum, hb, hw₁]
  have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (S × Q × U)) l z
  rw [hz₂] at h
  simp only [Fintype.sum_prod_type] at hl₂
  simp only [Fintype.sum_prod_type, hlz] at h
  apply Real.le_sqrt_of_sq_le
  exact h.trans (mul_le_mul_of_nonneg_right hl₂ (Nat.cast_nonneg _))

/-- The fraction of external queries within raw-read distance r of a frequency. -/
noncomputable def localQueryMass {n : ℕ} (w : WalshIndex n → ℝ) (r : ℕ)
    (u : WalshIndex n) : ℝ := ∑ q, if hammingDist u q ≤ r then w q else 0

/-- For an arbitrary finite cache and adaptive r-read policy, the prediction
bias is at most the square root of the cache-state count times the maximum
probability in a radius-r Hamming ball of the independent question law. -/
theorem adaptive_parity_le_of_local_mass {n r : ℕ} {S : Type*} [Fintype S]
    (encode : WalshIndex n → S) (policy : S → WalshIndex n → ReadTree (Fin n) Bool r)
    (w : WalshIndex n → ℝ) (hw : ∀ q, 0 ≤ w q) (hw₁ : ∑ q, w q = 1)
    (M : ℝ) (hM : ∀ u, localQueryMass w r u ≤ M) :
    weightedAgreement (fun _ : WalshIndex n => ((2 : ℝ)^n)⁻¹) w parity
      (fun x q => ((policy (encode x) q).run (contextBit x))) ≤
        1 / 2 + Real.sqrt (M * Fintype.card S) / 2 := by
  classical
  let N := (2 : ℝ)^n
  let cell (s : S) (x : WalshIndex n) : ℝ := if encode x = s then 1 else 0
  let guess (s : S) (q x : WalshIndex n) := -sign ((policy s q).run (contextBit x))
  let a (s : S) := walshCoefficient (cell s)
  let b (s : S) (q : WalshIndex n) := walshCoefficient (fun x => guess s q x * character x q)
  have hlo (s : S) (q u : WalshIndex n) (hu : ¬hammingDist u q ≤ r) : b s q u = 0 := by
    change walshCoefficient (fun x => guess s q x * character x q) u = 0
    rw [walshCoefficient_shift]
    apply (policy s q).walshCoefficient_eq_zero (fun z => -sign z)
    simpa [norm_add_eq_dist, hammingDist_comm q u] using Nat.lt_of_not_ge hu
  have ca (s : S) : (∑ u, a s u ^ 2) = (∑ x, cell s x) / N := by
    rw [show (∑ u, (a s u)^2) = ∑ u, a s u * a s u by simp [pow_two]]
    rw [show (∑ u, a s u * a s u) = _ from walshCoefficient_parseval (cell s) (cell s)]
    congr 1
    apply Finset.sum_congr rfl
    intro x _
    by_cases h : encode x = s <;> simp [cell, h]
  have ha : (∑ s, ∑ u, (a s u)^2) = 1 := by
    simp_rw [ca, ← Finset.sum_div]
    rw [Finset.sum_comm]
    simp [N, cell, WalshIndex]
  have cb (s : S) (q : WalshIndex n) : (∑ u, (b s q u)^2) = 1 := by
    rw [show (∑ u, (b s q u)^2) = ∑ u, b s q u * b s q u by simp [pow_two]]
    rw [show (∑ u, b s q u * b s q u) = _ from walshCoefficient_parseval _ _]
    have hg (x : WalshIndex n) :
        (guess s q x * character x q) * (guess s q x * character x q) = 1 := by
      have hg₀ : (guess s q x)^2 = 1 := by
        dsimp [guess]
        cases (policy s q).run (contextBit x) <;> norm_num [sign]
      rw [← pow_two, mul_pow, hg₀, character_sq, one_mul]
    simp [hg, WalshIndex]
  have hc := local_frame a b w hw hw₁ (fun u q => hammingDist u q ≤ r) ha cb hlo M hM
  let pred (x q : WalshIndex n) := (policy (encode x) q).run (contextBit x)
  have hn : (∑ _ : WalshIndex n, N⁻¹) = 1 := by simp [N, WalshIndex]
  have he := weightedAgreement_eq_correlation parity pred (fun _ => N⁻¹) w hn hw₁
  have hid (s : S) (q : WalshIndex n) :
      (∑ u, a s u * b s q u) = (∑ x, cell s x * (guess s q x * character x q)) / N :=
    walshCoefficient_parseval _ _
  have heq : (∑ s, ∑ q, ∑ u, w q * (a s u * b s q u)) =
      ∑ q, ∑ x, N⁻¹ * w q * (sign (parity x q) * sign (pred x q)) := by
    simp_rw [← Finset.mul_sum, hid, div_eq_inv_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro q _
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro x _
    simp [cell, guess, pred, character_eq_neg_sign, mul_ite, ite_mul, mul_comm, mul_assoc]
  rw [heq] at hc
  change weightedAgreement (fun _ => N⁻¹) w parity pred ≤ _
  rw [he]
  linarith

private theorem localQueryMass_uniform {n : ℕ} (Q : Finset (WalshIndex n)) (r : ℕ)
    (u : WalshIndex n) :
    localQueryMass (uniformOn Q) r u =
      ((Q.filter fun q => hammingDist u q ≤ r).card : ℝ) / Q.card := by
  classical
  let close := Q.filter fun q => hammingDist u q ≤ r
  have he (q : WalshIndex n) : (if hammingDist u q ≤ r then uniformOn Q q else 0) =
      if q ∈ close then (Q.card : ℝ)⁻¹ else 0 := by
    by_cases h : hammingDist u q ≤ r <;> simp [uniformOn, close, h]
  unfold localQueryMass
  simp_rw [he]
  change (∑ q, if q ∈ close then (Q.card : ℝ)⁻¹ else 0) = (close.card : ℝ) / Q.card
  simp [div_eq_mul_inv]

/-- For an external bank of equally likely questions, only the largest number
of bank members in a radius-r ball enters the numerator. -/
theorem adaptive_queryFamily_agreement_le {n r : ℕ} {S : Type*} [Fintype S]
    (encode : WalshIndex n → S) (policy : S → WalshIndex n → ReadTree (Fin n) Bool r)
    (Q : Finset (WalshIndex n)) (hQ : Q.Nonempty) (L : ℕ)
    (hL : ∀ u, (Q.filter fun q => hammingDist u q ≤ r).card ≤ L) :
    weightedAgreement (fun _ : WalshIndex n => ((2 : ℝ)^n)⁻¹) (uniformOn Q) parity
      (fun x q => ((policy (encode x) q).run (contextBit x))) ≤
        1 / 2 + Real.sqrt ((Fintype.card S : ℝ) * L / Q.card) / 2 := by
  have hQ₀ : (Q.card : ℝ) ≠ 0 := by exact_mod_cast hQ.card_ne_zero
  have h := adaptive_parity_le_of_local_mass encode policy (uniformOn Q)
    (by intro q; dsimp [uniformOn]; split_ifs <;> positivity)
    (by simp [uniformOn, hQ₀]) ((L : ℝ) / Q.card) (by
      intro u
      rw [localQueryMass_uniform]
      gcongr
      exact_mod_cast hL u)
  apply h.trans_eq
  rw [mul_comm ((L : ℝ) / Q.card), ← mul_div_assoc]

/-- Questions separated by strictly more than twice the read radius have
disjoint influence in the Fourier domain. The accuracy bound for this question
bank depends only on its size and on the number of cache states. -/
theorem adaptive_separated_agreement_le {n r : ℕ} {S : Type*} [Fintype S]
    (encode : WalshIndex n → S) (policy : S → WalshIndex n → ReadTree (Fin n) Bool r)
    (Q : Finset (WalshIndex n)) (hQ : Q.Nonempty)
    (hsep : (Q : Set (WalshIndex n)).Pairwise fun q q' => 2 * r < hammingDist q q') :
    weightedAgreement (fun _ : WalshIndex n => ((2 : ℝ)^n)⁻¹) (uniformOn Q) parity
      (fun x q => ((policy (encode x) q).run (contextBit x))) ≤
        1 / 2 + Real.sqrt ((Fintype.card S : ℝ) / Q.card) / 2 := by
  apply (adaptive_queryFamily_agreement_le encode policy Q hQ 1 ?_).trans_eq
  · simp
  · intro u
    apply Finset.card_le_one.mpr
    intro q hq z hz
    obtain ⟨hqQ, hqu⟩ := Finset.mem_filter.mp hq
    obtain ⟨hzQ, hzu⟩ := Finset.mem_filter.mp hz
    by_contra hne
    have h := hsep hqQ hzQ hne
    have ht := hammingDist_triangle q u z
    rw [hammingDist_comm q u] at ht
    omega

end RigorousNN.Autoregressive.Evidence
