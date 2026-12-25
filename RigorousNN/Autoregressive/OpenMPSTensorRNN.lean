/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TensorRNN

/-!
# Matrix Product States as Recurrent Networks

Every nonzero matrix product state of bond dimension `D` with open boundary, divided by its norm, is
the wave function of a 1D MPS-RNN with memories in `ℂ^D`
(`TensorRNN.exists_tensorRNN_of_openMPS`). This is the exact mapping of Wu, Rossi, Vicentini, and
Carleo (2023, `arXiv:2206.12363`, [Wu2023]). No canonical form is assumed. The conditional
probabilities are the quadratic forms `h† γ h` of the memory, where `γ` is the contraction of the
remaining sites with their conjugates (`TensorRNN.gammaMatrix`). In an orthonormal basis of
eigenvectors of `γ` they are weighted norms. The converse fails for `D = 1`
(`TensorRNN.exists_oneRow_ne_openMPS`).
-/

open scoped BigOperators Matrix ComplexOrder

namespace RigorousNN.Autoregressive.TensorRNN

/-! ### Matrix product states -/

/-- A positive semidefinite form is a weighted norm in an orthonormal basis. -/
lemma exists_diagonal_form {ι : Type*} [Fintype ι] [DecidableEq ι] {G : Matrix ι ι ℂ}
    (hG : G.PosSemidef) : ∃ (V : Matrix ι ι ℂ) (η : ι → ℝ), Vᴴ * V = 1 ∧ (∀ i, 0 ≤ η i) ∧
      ∀ h : ι → ℂ, star h ⬝ᵥ G *ᵥ h = ((∑ i, η i * ‖(V *ᵥ h) i‖ ^ 2 : ℝ) : ℂ) := by
  let U : Matrix ι ι ℂ := hG.1.eigenvectorUnitary
  have hU : U * Uᴴ = 1 := Unitary.coe_mul_star_self hG.1.eigenvectorUnitary
  refine ⟨Uᴴ, hG.1.eigenvalues, by rw [Matrix.conjTranspose_conjTranspose, hU],
    hG.eigenvalues_nonneg, fun h => ?_⟩
  have h1 : G = U * Matrix.diagonal (fun i => (hG.1.eigenvalues i : ℂ)) * Uᴴ := by
    have := hG.1.spectral_theorem
    rw [Unitary.conjStarAlgAut_apply] at this
    exact this
  conv_lhs => rw [h1]
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
    show star h ᵥ* U = star (Uᴴ *ᵥ h) by
      rw [Matrix.star_mulVec, Matrix.conjTranspose_conjTranspose]]
  simp only [dotProduct, Matrix.mulVec_diagonal, Pi.star_apply]
  push_cast
  refine Finset.sum_congr rfl fun i _ => ?_
  have h2 : star ((Uᴴ *ᵥ h) i) * (Uᴴ *ᵥ h) i = (‖(Uᴴ *ᵥ h) i‖ : ℂ) ^ 2 := Complex.conj_mul' _
  rw [← h2]
  ring

variable {n D : ℕ}

/-- The site matrices of an MPS, continued by `0`. -/
def siteMatrix (mps : OpenMPS n D) (t : ℕ) (σ : Fin 2) : Matrix (Fin D) (Fin D) ℂ :=
  if h : t < n then mps.tensors ⟨t, h⟩ σ else 0

/-- The matrices `γ` of the source: the contraction of the last `m` sites with their conjugates. -/
def gammaMatrix (mps : OpenMPS n D) : ℕ → Matrix (Fin D) (Fin D) ℂ
  | 0 => Matrix.vecMulVec (star mps.rightVec) mps.rightVec
  | m + 1 => ∑ σ, ((siteMatrix mps (n - 1 - m) σ)ᵀ)ᴴ * gammaMatrix mps m *
      (siteMatrix mps (n - 1 - m) σ)ᵀ

lemma gammaMatrix_posSemidef (mps : OpenMPS n D) : ∀ m, (gammaMatrix mps m).PosSemidef
  | 0 => Matrix.posSemidef_vecMulVec_star_self _
  | m + 1 => Matrix.posSemidef_sum _ fun _ _ =>
      (gammaMatrix_posSemidef mps m).conjTranspose_mul_mul_same _

/-- The contraction of the first `k` sites. -/
def prefixState (mps : OpenMPS n D) (v : ℕ → Fin 2) : ℕ → Fin D → ℂ
  | 0 => mps.leftVec
  | k + 1 => prefixState mps v k ᵥ* siteMatrix mps k (v k)

lemma prefixState_congr (mps : OpenMPS n D) {v v' : ℕ → Fin 2} :
    ∀ k, (∀ t < k, v t = v' t) → prefixState mps v k = prefixState mps v' k
  | 0, _ => rfl
  | k + 1, h => by
    rw [prefixState, prefixState, prefixState_congr mps k fun t ht => h t (by omega),
      h k (by omega)]

lemma prefixState_extend (mps : OpenMPS n D) (v : Fin n → Fin 2) :
    ∀ k (hk : k ≤ n), prefixState mps (extend v) k = mps.prefixVec v k hk
  | 0, _ => rfl
  | k + 1, hk => by
    rw [prefixState, OpenMPS.prefixVec, prefixState_extend mps v k (by omega), siteMatrix,
      dite_eq_left (by omega : k < n), extend, dite_eq_left (by omega : k < n)]

lemma prod_sqrt_div {S : ℕ → ℝ} (h0 : 0 < S 0) (hS : ∀ k, 0 ≤ S k) : ∀ m,
    (∀ k < m, S k = 0 → S (k + 1) = 0) →
      ∏ t ∈ Finset.range m, √(S (t + 1) / S t) = √(S m / S 0)
  | 0, _ => by simp [div_self h0.ne']
  | m + 1, hz => by
    rw [Finset.prod_range_succ, prod_sqrt_div h0 hS m fun k hk => hz k (by omega),
      ← Real.sqrt_mul (div_nonneg (hS _) (hS _))]
    rcases eq_or_ne (S m) 0 with h | h
    · simp [h, hz m (by omega) h]
    · congr 1
      field_simp

/-- **Every MPS is a 1D MPS-RNN with the same bond dimension** (Wu, Rossi, Vicentini, and Carleo
2023). The wave function of the network is that of the MPS divided by its norm. The memories may be
divided by any number that is positive for nonzero updates, such as `noScale` and `l2Scale`. -/
theorem exists_tensorRNN_of_openMPS (hn : 0 < n) (mps : OpenMPS n D) (hψ : ∃ v, mps.eval v ≠ 0)
    {N : (Fin 2 → Fin D → ℂ) → ℝ} (hN : ∀ g, g ≠ 0 → 0 < N g) :
    ∃ net : TensorRNN n (Fin D), net.T = 0 ∧ net.My = 0 ∧ (∀ t i, 0 ≤ net.η t i) ∧
      ∀ v : Fin n → Fin 2, net.amplitude N n (extend v) =
        mps.eval v / √(∑ u, ‖mps.eval u‖ ^ 2) := by
  choose V η hV hη hVη using fun m => exists_diagonal_form (gammaMatrix_posSemidef mps m)
  let A := siteMatrix mps
  -- The probability of the first sites, up to normalization.
  let Q : ℕ → (Fin D → ℂ) → ℝ := fun m h => ∑ i, η m i * ‖(V m *ᵥ h) i‖ ^ 2
  have hQ0 : ∀ m h, 0 ≤ Q m h := fun m h =>
    Finset.sum_nonneg fun i _ => mul_nonneg (hη m i) (by positivity)
  have hQlast : ∀ h, Q 0 h = ‖h ⬝ᵥ mps.rightVec‖ ^ 2 := fun h => by
    refine Complex.ofReal_injective ?_
    rw [← hVη 0 h, gammaMatrix, Matrix.vecMulVec_mulVec, Complex.ofReal_pow, ← Complex.conj_mul',
      dotProduct_comm mps.rightVec h, op_smul_eq_smul, dotProduct_smul, smul_eq_mul, mul_comm,
      ← Complex.star_def, ← Matrix.star_dotProduct_star, dotProduct_comm (star h)]
  have hQsucc : ∀ m h, Q (m + 1) h = ∑ σ, Q m (h ᵥ* A (n - 1 - m) σ) := fun m h => by
    refine Complex.ofReal_injective ?_
    rw [← hVη (m + 1) h, gammaMatrix, Matrix.sum_mulVec, dotProduct_sum, Complex.ofReal_sum]
    refine Finset.sum_congr rfl fun σ _ => ?_
    rw [← hVη m, ← Matrix.mulVec_transpose, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
      Matrix.dotProduct_mulVec, Matrix.star_mulVec]
  let net : TensorRNN n (Fin D) :=
    { T := 0
      Mx := fun t σ => if t = 0 then 0 else V (n - 1 - t) * (A t σ)ᵀ * (V (n - 1 - (t - 1)))ᴴ
      My := 0
      bias := fun t σ => if t = 0 then V (n - 1) *ᵥ (mps.leftVec ᵥ* A 0 σ) else 0
      η := fun t => η (n - 1 - t)
      w := fun t _ => if t = n - 1 then mps.rightVec ᵥ* (V 0)ᴴ else 0
      c := fun t _ => if t = n - 1 then 0 else 1 }
  have hnetM : ∀ t σ, net.Mx t σ =
      if t = 0 then 0 else V (n - 1 - t) * (A t σ)ᵀ * (V (n - 1 - (t - 1)))ᴴ := fun _ _ => rfl
  have hnetb : ∀ t σ, net.bias t σ =
      if t = 0 then V (n - 1) *ᵥ (mps.leftVec ᵥ* A 0 σ) else 0 := fun _ _ => rfl
  have hnetw : ∀ t σ, net.w t σ = if t = n - 1 then mps.rightVec ᵥ* (V 0)ᴴ else 0 := fun _ _ => rfl
  have hnetc : ∀ t σ, net.c t σ = if t = n - 1 then 0 else 1 := fun _ _ => rfl
  refine ⟨net, rfl, rfl, fun t i => hη _ i, fun v => ?_⟩
  -- The memories are positive multiples of the contractions, in the basis `V`.
  have hraw : ∀ t < n, (∃ r : ℝ, 0 < r ∧ ∀ σ, net.raw N (extend v) t σ =
      (r : ℂ) • V (n - 1 - t) *ᵥ (prefixState mps (extend v) t ᵥ* A t σ)) ∧
      ∃ r : ℝ, 0 < r ∧ net.memory N (extend v) t =
        (r : ℂ) • V (n - 1 - t) *ᵥ prefixState mps (extend v) (t + 1) := by
    have step : ∀ t, (∃ r : ℝ, 0 < r ∧ ∀ σ, net.raw N (extend v) t σ =
        (r : ℂ) • V (n - 1 - t) *ᵥ (prefixState mps (extend v) t ᵥ* A t σ)) →
        ∃ r : ℝ, 0 < r ∧ net.memory N (extend v) t =
          (r : ℂ) • V (n - 1 - t) *ᵥ prefixState mps (extend v) (t + 1) := by
      rintro t ⟨r, hr, hraw⟩
      by_cases h0 : net.raw N (extend v) t = 0
      · refine ⟨1, one_pos, ?_⟩
        have h1 := hraw (extend v t)
        rw [congrFun h0, eq_comm, Pi.zero_apply, smul_eq_zero_iff_right
          (by exact_mod_cast hr.ne')] at h1
        rw [memory_eq, h0, prefixState, h1]
        funext s
        simp
      · refine ⟨r / N (net.raw N (extend v) t), div_pos hr (hN _ h0), ?_⟩
        rw [memory_eq]
        funext s
        rw [hraw, prefixState]
        simp only [Pi.smul_apply, smul_eq_mul, Complex.ofReal_div]
        ring
    intro t
    induction t with
    | zero =>
      intro _
      refine (fun h => ⟨h, step 0 h⟩) ⟨1, one_pos, fun σ => ?_⟩
      funext s
      simp [raw, update, prefixState, net]
    | succ t ih =>
      intro ht
      obtain ⟨-, r, hr, hm⟩ := ih (by omega)
      refine (fun h => ⟨h, step (t + 1) h⟩) ⟨r, hr, fun σ => ?_⟩
      have hl : net.left N (extend v) (t + 1) = net.memory N (extend v) t := by
        rw [left, Nat.mod_eq_of_lt ht, ite_eq_right (by omega), Nat.add_sub_cancel]
      have h1 : net.raw N (extend v) (t + 1) σ =
          net.Mx (t + 1) σ *ᵥ net.memory N (extend v) t := by
        funext s
        simp [raw, update, hl, net]
      rw [h1, hm, hnetM, ite_eq_right (by omega), Nat.add_sub_cancel, Matrix.mulVec_smul,
        Matrix.mulVec_mulVec, Matrix.mul_assoc, hV, Matrix.mul_one, ← Matrix.mulVec_mulVec,
        Matrix.mulVec_transpose]
  -- The probability of the first `k` spins.
  let S : (ℕ → Fin 2) → ℕ → ℝ := fun v k => match k with
    | 0 => ∑ σ, Q (n - 1) (mps.leftVec ᵥ* A 0 σ)
    | k + 1 => Q (n - 1 - k) (prefixState mps v (k + 1))
  have hSnn : ∀ v k, 0 ≤ S v k := fun v k => by
    rcases k with - | k
    · exact Finset.sum_nonneg fun σ _ => hQ0 _ _
    · exact hQ0 _ _
  have hden : ∀ v, ∀ t < n, ∑ σ, Q (n - 1 - t) (prefixState mps v t ᵥ* A t σ) = S v t :=
      fun v t ht => by
    rcases t with - | t
    · rfl
    · have h1 := hQsucc (n - 1 - (t + 1)) (prefixState mps v (t + 1))
      rw [show n - 1 - (t + 1) + 1 = n - 1 - t by omega,
        show n - 1 - (n - 1 - (t + 1)) = t + 1 by omega] at h1
      exact h1.symm
  have hlast : ∀ u : Fin n → Fin 2, S (extend u) n = ‖mps.eval u‖ ^ 2 := fun u => by
    obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn.ne'
    change Q (m + 1 - 1 - m) (prefixState mps (extend u) (m + 1)) = _
    rw [Nat.add_sub_cancel, Nat.sub_self, hQlast, prefixState_extend mps u _ le_rfl]
    rfl
  have htotal : ∀ k ≤ n, ∑ a : Fin k → Fin 2, S (extend a) k = S 0 0 := by
    intro k
    induction k with
    | zero => intro _; rw [Fintype.sum_unique]
    | succ k ih =>
      intro hk
      rw [← ih (by omega), ← (Fin.snocEquiv fun _ : Fin (k + 1) => Fin 2).sum_comp,
        Fintype.sum_prod_type, Finset.sum_comm]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [← hden _ k (by omega)]
      refine Finset.sum_congr rfl fun σ _ => ?_
      change Q (n - 1 - k) (prefixState mps _ k ᵥ* A k (extend _ k)) = _
      have h1 : ∀ t < k, extend (Fin.snoc a σ : Fin (k + 1) → Fin 2) t = extend a t :=
        fun t ht => by
        simp [extend, ht, Nat.lt_succ_of_lt ht, Fin.snoc]
      have h2 : extend (Fin.snoc a σ : Fin (k + 1) → Fin 2) k = σ := by
        simp [extend, Fin.snoc]
      rw [← prefixState_congr mps k h1]
      exact congrArg (fun x => Q (n - 1 - k) (_ ᵥ* A k x)) h2
  have hS0 : S 0 0 = ∑ u, ‖mps.eval u‖ ^ 2 := by
    rw [← htotal n le_rfl]
    exact Finset.sum_congr rfl fun u _ => hlast u
  have hpos : 0 < S 0 0 := by
    obtain ⟨u, hu⟩ := hψ
    rw [hS0]
    exact Finset.sum_pos' (fun _ _ => by positivity) ⟨u, Finset.mem_univ _, by positivity⟩
  -- The conditional probabilities.
  have hprob : ∀ t < n, net.weight N (extend v) t (extend v t) /
      ∑ σ, net.weight N (extend v) t σ = S (extend v) (t + 1) / S (extend v) t := fun t ht => by
    obtain ⟨⟨r, hr, hraw⟩, -⟩ := hraw t ht
    have hw : ∀ σ, net.weight N (extend v) t σ =
        r ^ 2 * Q (n - 1 - t) (prefixState mps (extend v) t ᵥ* A t σ) := fun σ => by
      rw [weight, Finset.mul_sum]
      refine Finset.sum_congr rfl fun s _ => ?_
      rw [hraw, Pi.smul_apply, norm_smul, Complex.norm_real, Real.norm_of_nonneg hr.le]
      change η _ _ * _ = _
      ring
    simp only [hw, ← Finset.mul_sum, hden _ t ht]
    rw [mul_div_mul_left _ _ (by positivity)]
    rfl
  have hdec : ∀ k < n, S (extend v) k = 0 → S (extend v) (k + 1) = 0 := fun k hk h => by
    rw [← hden _ k hk, Finset.sum_eq_zero_iff_of_nonneg fun σ _ => hQ0 _ _] at h
    exact h (extend v k) (Finset.mem_univ _)
  -- The phase.
  have hphase : ∏ t ∈ Finset.range n, Complex.exp (Complex.arg (net.phase N (extend v) t) *
      Complex.I) = Complex.exp (Complex.arg (mps.eval v) * Complex.I) := by
    rw [Finset.prod_eq_single_of_mem (n - 1) (Finset.mem_range.2 (by omega))]
    · obtain ⟨-, r, hr, hm⟩ := hraw (n - 1) (by omega)
      have h1 : net.phase N (extend v) (n - 1) = (r : ℂ) * mps.eval v := by
        have h2 : net.phase N (extend v) (n - 1) = (mps.rightVec ᵥ* (V 0)ᴴ) ⬝ᵥ
            net.memory N (extend v) (n - 1) := by
          simp [phase, hnetw, hnetc, dotProduct]
        rw [h2, hm, Nat.sub_self, Nat.sub_add_cancel hn, dotProduct_smul,
          ← Matrix.dotProduct_mulVec,
          Matrix.mulVec_mulVec, hV, Matrix.one_mulVec, dotProduct_comm,
          prefixState_extend mps v _ le_rfl]
        rfl
      rw [h1, Complex.arg_real_mul _ hr]
    · intro t _ ht
      simp [phase, hnetw, hnetc, ht]
  rw [amplitude, Finset.prod_mul_distrib, hphase, ← Complex.ofReal_prod,
    Finset.prod_congr rfl fun t ht => by rw [hprob t (Finset.mem_range.1 ht)],
    prod_sqrt_div (S := S (extend v)) hpos (hSnn _) n hdec, hlast, show S (extend v) 0 =
      S 0 0 from rfl,
    hS0, Real.sqrt_div (by positivity), Real.sqrt_sq (norm_nonneg _), Complex.ofReal_div,
    div_mul_eq_mul_div, Complex.norm_mul_exp_arg_mul_I]

/-- **The inclusion is strict.** There is a 1D MPS-RNN with memories in `ℂ` on two spins whose wave
function is not that of an MPS of bond dimension `1`. -/
theorem exists_oneRow_ne_openMPS : ∃ net : TensorRNN 2 (Fin 1), net.T = 0 ∧ net.My = 0 ∧
    (∀ t i, 0 < net.η t i) ∧ ∀ mps : OpenMPS 2 1, ∃ v : Fin 2 → Fin 2,
      net.amplitude noScale 2 (extend v) ≠ mps.eval v := by
  let net : TensorRNN 2 (Fin 1) :=
    { T := 0
      Mx := fun t σ _ _ => if t = 1 ∧ σ = 1 then 1 else 0
      My := 0
      bias := fun t σ _ => if σ = 0 then 1 else if t = 0 then 2 else 0
      η := fun _ _ => 1
      w := 0
      c := fun _ _ => 1 }
  refine ⟨net, rfl, rfl, fun _ _ => one_pos, fun mps => ?_⟩
  by_contra! h
  have hraw0 : ∀ v σ, net.raw noScale v 0 σ 0 = if σ = 0 then 1 else 2 := fun v σ => by
    simp [raw, update, net, Matrix.mulVec, dotProduct]
  have hraw1 : ∀ v σ, net.raw noScale v 1 σ 0 =
      if σ = 0 then 1 else if v 0 = 0 then 1 else 2 := fun v σ => by
    have h1 : net.left noScale v 1 0 = if v 0 = 0 then 1 else 2 := by
      simp [left, memory_eq, hraw0, noScale]
    rw [raw, update]
    simp only [net, Matrix.mulVec, dotProduct, Fin.sum_univ_one, h1]
    fin_cases σ <;> simp
  have hw0 : ∀ v σ, net.weight noScale v 0 σ = if σ = 0 then 1 else 4 := fun v σ => by
    simp only [weight, Fin.sum_univ_one, hraw0]
    split_ifs <;> norm_num [net]
  have hw1 : ∀ v σ, net.weight noScale v 1 σ = if σ = 0 then 1 else if v 0 = 0 then 1 else 4 :=
      fun v σ => by
    simp only [weight, Fin.sum_univ_one, hraw1]
    split_ifs <;> norm_num [net]
  have hamp : ∀ v : ℕ → Fin 2, net.amplitude noScale 2 v =
      (√((if v 0 = 0 then 1 else 4) / 5) * √((if v 1 = 0 then 1 else if v 0 = 0 then 1 else 4) /
        (if v 0 = 0 then 2 else 5)) : ℝ) := fun v => by
    have hp : ∀ t, net.phase noScale v t = 1 := fun t => by simp [phase, net]
    simp only [amplitude, Finset.prod_range_succ, Finset.prod_range_zero, hp, hw0, hw1,
      Fin.sum_univ_two, Complex.arg_one, Complex.ofReal_zero, zero_mul, Complex.exp_zero, mul_one,
      one_mul, Complex.ofReal_mul]
    generalize v 0 = x
    generalize v 1 = y
    fin_cases x <;> fin_cases y <;> norm_num
  have hprod : mps.eval ![0, 0] * mps.eval ![1, 1] = mps.eval ![0, 1] * mps.eval ![1, 0] := by
    simp [OpenMPS.eval, OpenMPS.prefixVec, Matrix.vecMul, dotProduct]
    ring
  simp only [← h, hamp, ← Complex.ofReal_mul] at hprod
  have h2 := Complex.ofReal_injective hprod
  have e : ∀ x y : Fin 2, extend ![x, y] 0 = x ∧ extend ![x, y] 1 = y := fun x y => by
    simp [extend]
  simp only [e, ite_true, one_ne_zero, ite_false] at h2
  -- The two products differ by the factor `2`.
  have h4 : √(4 / 5 : ℝ) = 2 * √(1 / 5) := by
    rw [show (4 / 5 : ℝ) = 2 ^ 2 * (1 / 5) by norm_num, Real.sqrt_mul (by norm_num),
      Real.sqrt_sq (by norm_num)]
  have h5 : 0 < √(1 / 5 : ℝ) := by positivity
  have h6 : 0 < √(1 / 2 : ℝ) := by positivity
  rw [h4] at h2
  have : √(1 / 5 : ℝ) * √(1 / 2) * √(1 / 5) * √(1 / 5) = 0 := by linarith
  exact absurd this (by positivity)

end RigorousNN.Autoregressive.TensorRNN
