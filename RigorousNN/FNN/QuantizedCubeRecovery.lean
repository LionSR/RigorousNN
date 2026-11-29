/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.FNN.IntrinsicCubeRecovery

/-!
# Finite codebooks for Lipschitz approximation

Adjacent quantized samples differ by at most one level. A spanning tree of the
center grid therefore admits three possible increments at each non-root site.
Encoding these tables gives a finite ReLU codebook without a logarithmic factor
per sample. Separated binary labelings yield a converse for arbitrary codebooks.
-/

namespace RigorousNN.FNN.CubeRecovery
noncomputable section
open scoped NNReal BigOperators

/-- Unit-range, unit-Lipschitz target class on the latent cube. -/
def UnitClass (k : ℕ) (f : (Fin k → ℝ) → ℝ) : Prop :=
  LipschitzOnWith 1 f (cube k) ∧ ∀ x ∈ cube k, f x ∈ Set.Icc 0 1

private abbrev Cells (k m : ℕ) := Fin k → Fin m

private def root {k m : ℕ} (hm : 0 < m) : Cells k m := fun _ => ⟨0, hm⟩

private def mass {k m : ℕ} (a : Cells k m) := ∑ i, (a i).val

private theorem has_predecessor {k m : ℕ} (hm : 0 < m) {a : Cells k m}
    (ha : a ≠ root hm) :
    ∃ b : Cells k m, mass b < mass a ∧ dist (center a) (center b) ≤ 1 / (m : ℝ) := by
  classical
  obtain ⟨i, hi⟩ := Function.ne_iff.mp ha
  have hi' : 0 < (a i).val := by
    by_contra! h
    exact hi (Fin.ext (Nat.eq_zero_of_le_zero h))
  let b : Cells k m := Function.update a i ⟨(a i).val - 1, by have := (a i).isLt; omega⟩
  have hb : (b i).val + 1 = (a i).val := by simpa [b] using Nat.sub_add_cancel hi'
  have hrest (j : Fin k) (hj : j ≠ i) : b j = a j := Function.update_of_ne hj _ _
  refine ⟨b, ?_, ?_⟩
  · apply Finset.sum_lt_sum (fun j _ => ?_) ⟨i, Finset.mem_univ _, by omega⟩
    by_cases hj : j = i
    · subst j
      omega
    · rw [hrest j hj]
  · have hm' : (0 : ℝ) < m := by exact_mod_cast hm
    apply (dist_pi_le_iff (by positivity)).mpr
    intro j
    by_cases hj : j = i
    · subst j
      have he : ((b i).val : ℝ) + 1 = (a i).val := by exact_mod_cast hb
      rw [Real.dist_eq, center, center, ← sub_div, abs_div, abs_of_pos hm']
      simp [← he]
    · simp [center, hrest j hj]

private def parent {k m : ℕ} (hm : 0 < m) (a : Cells k m) : Cells k m :=
  if h : a = root hm then a else (has_predecessor hm h).choose

private theorem parent_spec {k m : ℕ} (hm : 0 < m) {a : Cells k m} (ha : a ≠ root hm) :
    mass (parent hm a) < mass a ∧ dist (center a) (center (parent hm a)) ≤ 1 / (m : ℝ) := by
  simpa [parent, ha] using (has_predecessor hm ha).choose_spec

/-- Nearest-integer sample level; `min` keeps the code finite on arbitrary inputs. -/
private def quantize (m : ℕ) (r : ℝ) : Fin (m + 1) :=
  ⟨min m ⌊m * r + 1 / 2⌋₊, by omega⟩

private theorem level_bounds {m : ℕ} {r : ℝ} (hr : r ∈ Set.Icc 0 1) :
    ((quantize m r).val : ℝ) ≤ m * r + 1 / 2 ∧
      m * r + 1 / 2 < (quantize m r).val + 1 := by
  have hr' : (0 : ℝ) ≤ m * r + 1 / 2 := by positivity [hr.1]
  have hu : m * r + 1 / 2 < (m + 1 : ℕ) := by
    push_cast
    linarith [mul_le_mul_of_nonneg_left hr.2 (Nat.cast_nonneg (α := ℝ) m)]
  have hq : ⌊(m : ℝ) * r + 1 / 2⌋₊ ≤ m := Nat.le_of_lt_succ ((Nat.floor_lt (by positivity)).mpr hu)
  simpa only [quantize, min_eq_right hq] using
    And.intro (Nat.floor_le hr') (Nat.lt_floor_add_one ((m : ℝ) * r + 1 / 2))

private theorem quantize_error {m : ℕ} (hm : 0 < m) {r : ℝ} (hr : r ∈ Set.Icc 0 1) :
    |r - (quantize m r).val / (m : ℝ)| ≤ 1 / (2 * m) := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  obtain ⟨hlo, hhi⟩ := level_bounds (m := m) hr
  rw [abs_le]
  constructor <;> field_simp <;> linarith

private theorem neighbor_levels {m : ℕ} (hm : 0 < m) {r t : ℝ}
    (hr : r ∈ Set.Icc 0 1) (ht : t ∈ Set.Icc 0 1) (hd : |r - t| ≤ 1 / (m : ℝ)) :
    (quantize m r).val ≤ (quantize m t).val + 1 ∧
      (quantize m t).val ≤ (quantize m r).val + 1 := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  have hrt := (le_div_iff₀ hm').mp (le_trans (le_abs_self _) hd)
  have htr := (le_div_iff₀ hm').mp (le_trans (neg_le_abs _) hd)
  obtain ⟨hr₁, hr₂⟩ := level_bounds (m := m) hr
  obtain ⟨ht₁, ht₂⟩ := level_bounds (m := m) ht
  constructor
  · have : ((quantize m r).val : ℝ) < (quantize m t).val + 2 := by nlinarith
    exact Nat.le_of_lt_succ (by exact_mod_cast this)
  · have : ((quantize m t).val : ℝ) < (quantize m r).val + 2 := by nlinarith
    exact Nat.le_of_lt_succ (by exact_mod_cast this)

private abbrev GridTable (k m : ℕ) (hm : 0 < m) :=
  {v : Cells k m → Fin (m + 1) // ∀ a, a ≠ root hm →
    (v a).val ≤ (v (parent hm a)).val + 1 ∧ (v (parent hm a)).val ≤ (v a).val + 1}

private def targetTable {k m : ℕ} (hm : 0 < m) {f : (Fin k → ℝ) → ℝ}
    (hf : UnitClass k f) : GridTable k m hm := by
  refine ⟨fun a => quantize m (f (center a)), fun a ha => ?_⟩
  obtain ⟨_, hd⟩ := parent_spec hm ha
  apply neighbor_levels hm (hf.2 _ (center_mem hm _)) (hf.2 _ (center_mem hm _))
  have hl := hf.1.dist_le_mul _ (center_mem hm a) _ (center_mem hm (parent hm a))
  simpa [Real.dist_eq] using (show dist (f (center a)) (f (center (parent hm a))) ≤ 1 / (m : ℝ)
    from hl.trans (by simpa using hd))


/-- Encode a unit step by its signed difference shifted into `{0,1,2}`. -/
private def increment {n : ℕ} (p c : Fin n) (h : c.val ≤ p.val + 1 ∧ p.val ≤ c.val + 1) :
    Fin 3 := ⟨c.val + 1 - p.val, by omega⟩

private theorem table_card {k m : ℕ} (hm : 0 < m) :
    Nat.card (GridTable k m hm) ≤ (m + 1) * 3 ^ (m ^ k - 1) := by
  classical
  let Nonroot := {a : Cells k m // a ≠ root hm}
  let code (v : GridTable k m hm) : Fin (m + 1) × (Nonroot → Fin 3) :=
    (v.val (root hm), fun a => increment (v.val (parent hm a.val)) (v.val a.val) (v.prop _ a.prop))
  have hinj : Function.Injective code := by
    intro u v huv
    apply Subtype.ext
    funext a
    induction h : mass a using Nat.strong_induction_on generalizing a with
    | h n ih =>
      by_cases ha : a = root hm
      · subst a
        exact congrArg Prod.fst huv
      · have hp := ih (mass (parent hm a)) (h ▸ (parent_spec hm ha).1) (parent hm a) rfl
        have he := congrArg (fun z : Fin (m + 1) × (Nonroot → Fin 3) => (z.2 ⟨a, ha⟩).val) huv
        change (u.val a).val + 1 - (u.val (parent hm a)).val =
          (v.val a).val + 1 - (v.val (parent hm a)).val at he
        rw [hp] at he
        have hu := (u.prop a ha).2
        rw [hp] at hu
        have hv := (v.prop a ha).2
        exact Fin.ext (by omega)
  have hcard : Fintype.card Nonroot = m ^ k - 1 := by
    dsimp [Nonroot]
    rw [Fintype.card_subtype_compl]
    simp [Cells]
  apply (Nat.card_le_card_of_injective code hinj).trans_eq
  rw [Nat.card_eq_fintype_card, Fintype.card_prod, Fintype.card_fun, hcard]
  simp

/-- A finite ReLU codebook simultaneously covers all unit-range, unit-Lipschitz
targets at error `1/m`. The code stores one initial level and a ternary step
per additional center. The network budget holds for every codeword. -/
theorem compressed_relu_codebook {k m : ℕ} (hm : 0 < m) :
    ∃ book : Finset (IndexedMLP k 1 (1 + Nat.clog 2 k + Nat.clog 2 (m ^ k))),
      book.card ≤ (m + 1) * 3 ^ (m ^ k - 1) ∧
      (∀ p ∈ book, p.hiddenUnits ≤ 48 * max 1 k * m ^ k ∧
        LipschitzWith 1 (fun x => p.eval relu x 0)) ∧
      ∀ f, UnitClass k f → ∃ p ∈ book, ∀ x ∈ cube k, |p.eval relu x 0 - f x| ≤ 1 / (m : ℝ) := by
  classical
  let : Fintype (GridTable k m hm) := Fintype.ofFinite _
  choose net hsize hlip heval using fun v : GridTable k m hm =>
    center_relu_decoder hm 1 (fun a => (v.val a).val / (m : ℝ))
  let book := Finset.univ.image net
  refine ⟨book, ?_, ?_, ?_⟩
  · apply Finset.card_image_le.trans
    simpa [Nat.card_eq_fintype_card] using (table_card (k := k) hm)
  · intro p hp
    obtain ⟨v, _, rfl⟩ := Finset.mem_image.mp hp
    exact ⟨hsize v, hlip v⟩
  · intro f hf
    let v := targetTable hm hf
    refine ⟨net v, Finset.mem_image_of_mem _ (Finset.mem_univ _), fun x hx => ?_⟩
    have h := heval v f (1 / (2 * (m : ℝ))) hf.1
      (fun a => quantize_error hm (hf.2 (center a) (center_mem hm a))) x hx
    norm_num at h
    convert h using 1
    ring


private theorem binary_vertex_extension {k m : ℕ} (hm : 0 < m)
    (bits : (Fin k → Fin (m + 1)) → Bool) :
    ∃ f, UnitClass k f ∧ ∀ a, f (vertex a) = if bits a then 1 / (m : ℝ) else 0 := by
  classical
  let label (a : Fin k → Fin (m + 1)) : ℝ := if bits a then 1 / (m : ℝ) else 0
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  have h₁ : 1 / (m : ℝ) ≤ 1 := (div_le_one hm').mpr (by exact_mod_cast hm)
  have h₀ : 0 ≤ 1 / (m : ℝ) := by positivity
  have hinj : Function.Injective (@vertex k m) := by
    intro a b e
    by_contra hne
    have h := vertex_separation hm hne
    rw [e, dist_self] at h
    exact (by positivity : 0 < 1 / (m : ℝ)).not_ge h
  let raw := Function.extend (@vertex k m) label 0
  have hraw (a : Fin k → Fin (m + 1)) : raw (vertex a) = label a := hinj.extend_apply _ _ _
  have hlip : LipschitzOnWith 1 raw (Set.range (@vertex k m)) := by
    apply LipschitzOnWith.of_dist_le_mul
    rintro _ ⟨a, rfl⟩ _ ⟨b, rfl⟩
    simp only [NNReal.coe_one, one_mul, hraw]
    by_cases hab : a = b
    · simp [hab]
    · refine le_trans ?_ (vertex_separation hm hab)
      rcases Bool.eq_false_or_eq_true (bits a) with ha | ha <;>
        rcases Bool.eq_false_or_eq_true (bits b) with hb | hb <;>
        simp [label, ha, hb, Real.dist_eq]
  obtain ⟨g, hg, heq⟩ := hlip.extend_real
  let f (x : Fin k → ℝ) := min (max (g x) 0) 1
  refine ⟨f, ⟨((hg.max_const 0).min_const 1).lipschitzOnWith, fun x _ => ?_⟩, fun a => ?_⟩
  · exact ⟨le_min (le_max_right _ _) zero_le_one, min_le_right _ _⟩
  · have h : g (vertex a) = label a := (heq (Set.mem_range_self a)).symm.trans (hraw a)
    rcases Bool.eq_false_or_eq_true (bits a) with ha | ha <;>
      simp [f, h, label, ha]
    simpa using h₁

/-- Any finite family, with arbitrary real-valued decoder, needs at least
`2^((m+1)^k)` distinct codewords for error strictly below `1/(2m)` on the
unit-Lipschitz class. -/
theorem codebook_card_lower {C : Type*} [Fintype C] {k m : ℕ} (hm : 0 < m)
    (decode : C → (Fin k → ℝ) → ℝ)
    (hcover : ∀ f, UnitClass k f → ∃ c, ∀ x ∈ cube k, |decode c x - f x| < 1 / (2 * m)) :
    2 ^ ((m + 1) ^ k) ≤ Fintype.card C := by
  classical
  choose f hf hlabel using @binary_vertex_extension k m hm
  choose enc henc using fun bits => hcover (f bits) (hf bits)
  have hinj : Function.Injective enc := by
    intro b c he
    funext a
    by_contra hne
    have h₁ := henc b (vertex a) (vertex_mem hm a)
    have h₂ := henc c (vertex a) (vertex_mem hm a)
    rw [he, hlabel] at h₁
    rw [hlabel] at h₂
    have hid : 1 / (m : ℝ) = 1 / (2 * m) + 1 / (2 * m) := by ring
    cases hb : b a <;> cases hc : c a <;> simp [hb, hc] at hne
    all_goals
      simp only [hb, hc, Bool.false_eq_true, ↓reduceIte] at h₁ h₂
      linarith [neg_le_abs (decode (enc c) (vertex a) - 1 / (m : ℝ)),
        le_abs_self (decode (enc c) (vertex a) - 0)]
  simpa using Fintype.card_le_of_injective enc hinj

/-- A `B`-bit representation subject to the strict error threshold requires
at least one independent bit per vertex, regardless of its decoder. -/
theorem bit_budget_lower {k m B : ℕ} (hm : 0 < m)
    (decode : (Fin B → Bool) → (Fin k → ℝ) → ℝ)
    (hcover : ∀ f, UnitClass k f → ∃ c, ∀ x ∈ cube k, |decode c x - f x| < 1 / (2 * m)) :
    (m + 1) ^ k ≤ B := by
  have h := codebook_card_lower hm decode hcover
  simp only [Fintype.card_fun, Fintype.card_bool, Fintype.card_fin] at h
  exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp h

end
end RigorousNN.FNN.CubeRecovery
