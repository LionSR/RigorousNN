/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.QuantizedStreamingAttention
import Mathlib.Data.Nat.Cast.Order.Field
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# A fixed integer cache for softmax with a linear recency bias

A rational discount p/q multiplies every old count and value counter. Rounding
each product down gives an executable integer recurrence. Its loss per counter
is bounded by the same geometric mass that lower-bounds the attention
denominator. Normalization thus has a uniform error bound independent of both
the number of tokens and the decay time. The storage size depends on q/(q−p).
Lists in this file are most-recent-first, so a stream update amounts to cons.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.Streaming

variable {T : Type*}

/-- True age-discounted sum, ordered from newest to oldest token. -/
def discounted (β : ℝ) (f : T → ℝ) : List T → ℝ
  | [] => 0
  | t :: old => f t + β * discounted β f old

theorem discounted_sum {n : ℕ} (β : ℝ) (f : T → ℝ) (history : Fin n → T) :
    discounted β f (List.ofFn history) = ∑ i, β ^ i.val * f (history i) := by
  induction n with
  | zero => simp [discounted]
  | succ n ih =>
    rw [List.ofFn_succ, discounted, ih, Fin.sum_univ_succ, Finset.mul_sum]
    simp [pow_succ, mul_comm β, mul_assoc]

theorem discounted_nonneg (β : ℝ) (hβ : 0 ≤ β) (f : T → ℝ) (w : List T)
    (hf : ∀ t ∈ w, 0 ≤ f t) : 0 ≤ discounted β f w := by
  induction w with
  | nil => rfl
  | cons t old ih =>
    exact add_nonneg (hf t List.mem_cons_self)
      (mul_nonneg hβ (ih (fun a ha => hf a (List.mem_cons_of_mem _ ha))))

theorem discounted_mono (β : ℝ) (hβ : 0 ≤ β) (f g : T → ℝ) (w : List T)
    (h : ∀ t ∈ w, f t ≤ g t) : discounted β f w ≤ discounted β g w := by
  induction w with
  | nil => rfl
  | cons t old ih =>
    exact add_le_add (h t List.mem_cons_self)
      (mul_le_mul_of_nonneg_left (ih (fun a ha => h a (List.mem_cons_of_mem _ ha))) hβ)

private theorem discounted_const_mul (β c : ℝ) (f : T → ℝ) (w : List T) :
    discounted β (fun t => c * f t) w = c * discounted β f w := by
  induction w with
  | nil => simp [discounted]
  | cons t old ih => simp only [discounted, ih]; ring

/-- Relative weight of a key i positions in the past is (p/q)^i. -/
noncomputable def rate (p q : ℕ) : ℝ := (p : ℝ) / q

/-- One rounded contraction. All arithmetic here is in the naturals. -/
def shrink (p q z : ℕ) : ℕ := p * z / q

theorem shrink_bounds (p q z : ℕ) (hq : 0 < q) :
    (shrink p q z : ℝ) ≤ rate p q * z ∧ rate p q * z ≤ (shrink p q z : ℝ) + 1 := by
  have hq' : (0 : ℝ) < q := by exact_mod_cast hq
  have hlo : (p * z / q) * q ≤ p * z := Nat.div_mul_le_self ..
  have hup : p * z < (p * z / q + 1) * q := by
    have hm := Nat.mod_lt (p * z) hq
    have he := Nat.mod_add_div (p * z) q
    rw [Nat.succ_mul, Nat.mul_comm (p * z / q) q]
    omega
  have lo : ((p * z / q : ℕ) : ℝ) * q ≤ (p : ℝ) * z := by exact_mod_cast hlo
  have hi : (p : ℝ) * z ≤ (((p * z / q : ℕ) : ℝ) + 1) * q := by exact_mod_cast hup.le
  unfold shrink rate
  constructor <;> field_simp [hq', hq'.ne'] <;> linarith

theorem shrink_mono (p q : ℕ) {a b : ℕ} (h : a ≤ b) : shrink p q a ≤ shrink p q b :=
  Nat.div_le_div_right (Nat.mul_le_mul_left _ h)

/-- Executable scalar fixed-point accumulator on a data-dependent stream. -/
def accumulated (p q : ℕ) (payload : T → ℕ) : List T → ℕ
  | [] => 0
  | t :: old => payload t + shrink p q (accumulated p q payload old)

theorem accumulated_mono (p q : ℕ) (f g : T → ℕ) (w : List T)
    (h : ∀ t ∈ w, f t ≤ g t) : accumulated p q f w ≤ accumulated p q g w := by
  induction w with
  | nil => rfl
  | cons t old ih =>
    exact Nat.add_le_add (h t List.mem_cons_self)
      (shrink_mono _ _ (ih (fun a ha => h a (List.mem_cons_of_mem _ ha))))

/-- Rounding loses at most one unit of geometric mass per counter. -/
theorem accumulated_error (p q : ℕ) (hq : 0 < q) (f : T → ℕ) (w : List T) :
    let exact := discounted (rate p q) (fun t => (f t : ℝ)) w
    let actual := (accumulated p q f w : ℝ)
    0 ≤ exact - actual ∧ exact - actual ≤ discounted (rate p q) (fun _ => 1) w := by
  have hβ : 0 ≤ rate p q := by unfold rate; positivity
  induction w with
  | nil => simp [discounted, accumulated]
  | cons t old ih =>
    dsimp only at ih ⊢
    simp only [discounted, accumulated, Nat.cast_add]
    have hs := shrink_bounds p q (accumulated p q f old) hq
    constructor
    · linarith [mul_nonneg hβ ih.1, hs.1]
    · linarith [mul_le_mul_of_nonneg_left ih.2 hβ, hs.2]

/-- Every counter remains bounded over infinite runtime. -/
theorem accumulated_bounded (p q L : ℕ) (hpq : p < q) (f : T → ℕ) (w : List T)
    (hf : ∀ t ∈ w, f t ≤ L) : (accumulated p q f w : ℝ) ≤ (L : ℝ) / (1 - rate p q) := by
  have hq : 0 < q := by omega
  have hβ : 0 ≤ rate p q := by unfold rate; positivity
  have hβ' : rate p q < 1 := by
    unfold rate
    exact (div_lt_one (by exact_mod_cast hq)).2 (by exact_mod_cast hpq)
  have hd := sub_pos.mpr hβ'
  induction w with
  | nil => simp only [accumulated, Nat.cast_zero]; positivity
  | cons t old ih =>
    have hi := ih (fun a ha => hf a (List.mem_cons_of_mem _ ha))
    have hs := (shrink_bounds p q (accumulated p q f old) hq).1
    have hl : (f t : ℝ) ≤ L := by exact_mod_cast hf t List.mem_cons_self
    simp only [accumulated, Nat.cast_add]
    calc
      _ ≤ (L : ℝ) + rate p q * ((L : ℝ) / (1 - rate p q)) :=
        add_le_add hl (hs.trans (mul_le_mul_of_nonneg_left hi hβ))
      _ = _ := by field_simp [hd.ne']; ring

/-- Integer state for a codebook, shared by every query and value channel. -/
structure DecayCache (B V : ℕ) where
  count : Fin B → ℕ
  total : Fin B → Fin V → ℕ

/-- Encoded input value lies between zero and a fixed per-token mass L. -/
abbrev DecayRecord (B V : ℕ) := Fin B × (Fin V → ℕ)

def DecayCache.empty {B V : ℕ} : DecayCache B V := ⟨0, 0⟩

/-- One token update. The previous state and the token suffice. -/
def DecayCache.step {B V : ℕ} (s : DecayCache B V) (p q L : ℕ) (r : DecayRecord B V) :
    DecayCache B V :=
  ⟨fun b => (if b = r.1 then L else 0) + shrink p q (s.count b),
   fun b j => (if b = r.1 then r.2 j else 0) + shrink p q (s.total b j)⟩

def decayRun {B V : ℕ} (p q L : ℕ) : List (DecayRecord B V) → DecayCache B V
  | [] => .empty
  | t :: old => (decayRun p q L old).step p q L t

theorem decayRun_count {B V : ℕ} (p q L : ℕ) (rs : List (DecayRecord B V)) (b : Fin B) :
    (decayRun p q L rs).count b =
      accumulated p q (fun r : DecayRecord B V => if b = r.1 then L else 0) rs := by
  induction rs with
  | nil => rfl
  | cons r rs ih => simp [decayRun, DecayCache.step, accumulated, ih]

theorem decayRun_total {B V : ℕ} (p q L : ℕ) (rs : List (DecayRecord B V)) (b : Fin B)
    (j : Fin V) : (decayRun p q L rs).total b j =
      accumulated p q (fun r : DecayRecord B V => if b = r.1 then r.2 j else 0) rs := by
  induction rs with
  | nil => rfl
  | cons r rs ih => simp [decayRun, DecayCache.step, accumulated, ih]

theorem decayRun_total_le_count {B V : ℕ} (p q L : ℕ) (rs : List (DecayRecord B V))
    (hv : ∀ r ∈ rs, ∀ j, r.2 j ≤ L) (b : Fin B) (j : Fin V) :
    (decayRun p q L rs).total b j ≤ (decayRun p q L rs).count b := by
  rw [decayRun_count, decayRun_total]
  apply accumulated_mono
  intro r hr
  by_cases he : b = r.1
  · simpa only [ite_eq_left he] using hv r hr j
  · simp [he]

/-- Every reachable cache fits this context-length-independent finite layout. -/
theorem decayRun_packable {B V : ℕ} (p q L : ℕ) (hpq : p < q)
    (rs : List (DecayRecord B V)) (hv : ∀ r ∈ rs, ∀ j, r.2 j ≤ L) :
    let C := ⌈(L : ℝ) / (1 - rate p q)⌉₊
    ∃ s : (Fin B → Fin (C + 1)) × (Fin B → Fin V → Fin (C + 1)),
      (∀ b, (s.1 b).val = (decayRun p q L rs).count b) ∧
        ∀ b j, (s.2 b j).val = (decayRun p q L rs).total b j := by
  let C := ⌈(L : ℝ) / (1 - rate p q)⌉₊
  have hc (b : Fin B) : (decayRun p q L rs).count b ≤ C := by
    rw [decayRun_count]
    have h := accumulated_bounded p q L hpq
      (fun r : DecayRecord B V => if b = r.1 then L else 0) rs (by grind)
    exact_mod_cast h.trans (Nat.le_ceil _)
  exact ⟨(fun b => ⟨_, Nat.lt_succ_of_le (hc b)⟩, fun b j => ⟨_,
    Nat.lt_succ_of_le ((decayRun_total_le_count p q L rs hv b j).trans (hc b))⟩),
    fun _ => rfl, fun _ _ => rfl⟩

/-- Sharp integer capacity obtained by rounding the geometric-series bound upward. -/
def counterCapacity (p q L : ℕ) : ℕ := ⌈(L : ℚ) / (1 - (p : ℚ) / q)⌉₊

/-- A finite cache type, with a machine-independent number of representable states. -/
abbrev FiniteDecayCache (B V C : ℕ) :=
  (Fin B → Fin (C + 1)) × (Fin B → Fin V → Fin (C + 1))

theorem finiteDecayCache_card (B V C : ℕ) :
    Fintype.card (FiniteDecayCache B V C) = (C + 1) ^ B * ((C + 1) ^ V) ^ B := by
  simp [FiniteDecayCache]

def decodeFinite {B V C : ℕ} (s : FiniteDecayCache B V C) : DecayCache B V :=
  ⟨fun b => s.1 b, fun b j => s.2 b j⟩

def saturate (C z : ℕ) : Fin (C + 1) := ⟨min C z, Nat.lt_succ_of_le (min_le_left ..)⟩

def packFinite {B V : ℕ} (C : ℕ) (s : DecayCache B V) : FiniteDecayCache B V C :=
  (fun b => saturate C (s.count b), fun b j => saturate C (s.total b j))

private theorem pack_reachable {B V : ℕ} (p q L : ℕ) (hpq : p < q)
    (rs : List (DecayRecord B V)) (hv : ∀ r ∈ rs, ∀ j, r.2 j ≤ L) :
    decodeFinite (packFinite (counterCapacity p q L) (decayRun p q L rs)) = decayRun p q L rs := by
  have hb : (L : ℝ) / (1 - rate p q) ≤ counterCapacity p q L := by
    unfold counterCapacity rate
    simpa using (Rat.cast_le (K := ℝ)).2 (Nat.le_ceil ((L : ℚ) / (1 - (p : ℚ) / q)))
  have hc (b : Fin B) : (decayRun p q L rs).count b ≤ counterCapacity p q L := by
    rw [decayRun_count]
    exact_mod_cast (accumulated_bounded p q L hpq
      (fun r : DecayRecord B V => if b = r.1 then L else 0) rs (by grind)).trans hb
  have ht (b : Fin B) (j : Fin V) := (decayRun_total_le_count p q L rs hv b j).trans (hc b)
  have back (C : ℕ) (z : DecayCache B V) (c : ∀ b, z.count b ≤ C)
      (t : ∀ b j, z.total b j ≤ C) : decodeFinite (packFinite C z) = z := by
    cases z with
    | mk count total =>
      change DecayCache.mk (fun b => min C (count b)) (fun b j => min C (total b j)) = _
      congr 1
      · exact funext (fun b => min_eq_right (c b))
      · exact funext (fun b => funext (fun j => min_eq_right (t b j)))
  exact back _ _ hc ht

/-- The actual finite-state transition. Saturation is unreachable on bounded inputs. -/
def finiteDecayStep {B V : ℕ} (p q L : ℕ) (s : FiniteDecayCache B V (counterCapacity p q L))
    (t : DecayRecord B V) : FiniteDecayCache B V (counterCapacity p q L) :=
  packFinite _ ((decodeFinite s).step p q L t)

def finiteDecayRun {B V : ℕ} (p q L : ℕ) : List (DecayRecord B V) →
    FiniteDecayCache B V (counterCapacity p q L)
  | [] => packFinite _ .empty
  | t :: old => finiteDecayStep p q L (finiteDecayRun p q L old) t

/-- Every step of this explicitly finite-state implementation matches the
unbounded-natural arithmetic used to establish the softmax error bounds. -/
theorem finiteDecayRun_exact {B V : ℕ} (p q L : ℕ) (hpq : p < q)
    (rs : List (DecayRecord B V)) (hv : ∀ r ∈ rs, ∀ j, r.2 j ≤ L) :
    decodeFinite (finiteDecayRun p q L rs) = decayRun p q L rs := by
  induction rs with
  | nil => exact pack_reachable p q L hpq [] hv
  | cons t old ih =>
    have hold := ih (fun r hr => hv r (List.mem_cons_of_mem _ hr))
    simp only [finiteDecayRun, finiteDecayStep, hold]
    exact pack_reachable p q L hpq (t :: old) hv

/-- Exact rational normalization of the integer state. -/
def DecayCache.read {B V : ℕ} (s : DecayCache B V) (weight : Fin B → ℕ) (j : Fin V) : ℚ :=
  (∑ b, (weight b : ℚ) * s.total b j) / ∑ b, (weight b : ℚ) * s.count b

private theorem discounted_weight_sum {B : ℕ} (β : ℝ) (w : Fin B → ℝ)
    (f : Fin B → T → ℕ) (rs : List T) :
    discounted β (fun t => ∑ b, w b * (f b t : ℝ)) rs =
      ∑ b, w b * discounted β (fun t => (f b t : ℝ)) rs := by
  induction rs with
  | nil => simp [discounted]
  | cons x rs ih =>
    simp only [discounted, ih, mul_add, Finset.sum_add_distrib, Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl (fun b _ => by ring)

private theorem aggregate_error {B : ℕ} (p q : ℕ) (hq : 0 < q) (w : Fin B → ℝ)
    (hw : ∀ b, 0 ≤ w b) (f : Fin B → T → ℕ) (rs : List T) :
    let β := rate p q
    let loss := discounted β (fun t => ∑ b, w b * (f b t : ℝ)) rs -
      ∑ b, w b * (accumulated p q (f b) rs : ℝ)
    0 ≤ loss ∧ loss ≤ (∑ b, w b) * discounted β (fun _ => 1) rs := by
  dsimp only
  rw [discounted_weight_sum, ← Finset.sum_sub_distrib, Finset.sum_mul]
  simp only [← mul_sub]
  exact ⟨Finset.sum_nonneg (fun b _ => mul_nonneg (hw b) (accumulated_error p q hq (f b) rs).1),
    Finset.sum_le_sum (fun b _ =>
      mul_le_mul_of_nonneg_left (accumulated_error p q hq (f b) rs).2 (hw b))⟩

private theorem ratio_loss {N D n d e : ℝ} (hd : 0 < d)
    (hn : 0 ≤ n) (hnd : n ≤ d) (hN : 0 ≤ N - n ∧ N - n ≤ e)
    (hden : 0 ≤ D - d ∧ D - d ≤ e) : |n / d - N / D| ≤ e / D := by
  have hD : 0 < D := by linarith
  have hread : 0 ≤ n / d ∧ n / d ≤ 1 := ⟨div_nonneg hn hd.le, (div_le_one hd).2 hnd⟩
  have hid : (n / d - N / D) * D = (n / d) * (D - d) - (N - n) := by
    field_simp
    ring
  rw [le_div_iff₀ hD, ← abs_of_pos hD, ← abs_mul, abs_of_pos hD, hid, abs_le]
  have hlo := mul_nonneg hread.1 hden.1
  have hhi := mul_le_of_le_one_left hden.1 hread.2
  constructor <;> linarith [hN.1, hN.2, hden.2]

/-- Absolute error for an integer dictionary read in [0,1]. A lower bound m on
the weights protects normalization. The normalized error has no dependence on
the age of the prefix or the decay factor. -/
theorem decayCache_error {B V : ℕ} (p q L : ℕ) (hq : 0 < q) (hL : 0 < L)
    (rs : List (DecayRecord B V)) (hne : rs ≠ []) (hv : ∀ r ∈ rs, ∀ j, r.2 j ≤ L)
    (w : Fin B → ℕ) (m : ℝ) (hm : 0 < m) (hw : ∀ b, m ≤ (w b : ℝ)) (j : Fin V) :
    let β := rate p q
    |((decayRun p q L rs).read w j : ℝ) -
      discounted β (fun r => (w r.1 : ℝ) * r.2 j) rs /
        discounted β (fun r => (w r.1 : ℝ) * L) rs| ≤ (∑ b, (w b : ℝ)) / (m * L) := by
  let β := rate p q
  let G := discounted β (fun _ => 1) rs
  let D := discounted β (fun r : DecayRecord B V => (w r.1 : ℝ) * L) rs
  let N := discounted β (fun r : DecayRecord B V => (w r.1 : ℝ) * r.2 j) rs
  let Z := decayRun p q L rs
  let d := ∑ b, (w b : ℝ) * (Z.count b : ℝ)
  let n := ∑ b, (w b : ℝ) * (Z.total b j : ℝ)
  let W := ∑ b, (w b : ℝ)
  have hL' : (0 : ℝ) < L := by exact_mod_cast hL
  have hβ : 0 ≤ β := by dsimp [β, rate]; positivity
  have hG : 0 < G := by
    cases rs with
    | nil => contradiction
    | cons r old =>
      exact add_pos_of_pos_of_nonneg zero_lt_one
        (mul_nonneg hβ (discounted_nonneg β hβ _ old (by simp)))
  have hDlow : m * L * G ≤ D := by
    unfold G D
    rw [← discounted_const_mul]
    apply discounted_mono β hβ
    intro r hr
    simpa only [mul_one] using mul_le_mul_of_nonneg_right (hw r.1) hL'.le
  have hD : 0 < D := (mul_pos (mul_pos hm hL') hG).trans_le hDlow
  have hd : 0 < d := by
    obtain ⟨r, old, rfl⟩ := List.exists_cons_of_ne_nil hne
    have hc : 0 < (decayRun p q L (r :: old)).count r.1 := by
      simp only [decayRun, DecayCache.step, ↓reduceIte]
      omega
    exact Finset.sum_pos' (fun i _ => by positivity) ⟨r.1, Finset.mem_univ _,
      mul_pos (hm.trans_le (hw _)) (by exact_mod_cast hc)⟩
  have hn : 0 ≤ n := Finset.sum_nonneg (fun b _ => by positivity)
  have hnd : n ≤ d := Finset.sum_le_sum fun b _ => mul_le_mul_of_nonneg_left
    (by exact_mod_cast decayRun_total_le_count p q L rs hv b j) (Nat.cast_nonneg _)
  have hden : 0 ≤ D - d ∧ D - d ≤ W * G := by
    have h := aggregate_error p q hq (fun b => (w b : ℝ)) (fun _ => Nat.cast_nonneg _)
      (fun b (r : DecayRecord B V) => if b = r.1 then L else 0) rs
    simpa [D, d, β, Z, W, G, decayRun_count, Nat.cast_ite, mul_ite] using h
  have hnum : 0 ≤ N - n ∧ N - n ≤ W * G := by
    have h := aggregate_error p q hq (fun b => (w b : ℝ)) (fun _ => Nat.cast_nonneg _)
      (fun b (r : DecayRecord B V) => if b = r.1 then r.2 j else 0) rs
    simpa [N, n, β, Z, W, G, decayRun_total, Nat.cast_ite, mul_ite] using h
  have hW : 0 ≤ W := Finset.sum_nonneg (fun _ _ => Nat.cast_nonneg _)
  have hfin : W * G / D ≤ W / (m * L) := by
    apply (div_le_div_iff₀ hD (mul_pos hm hL')).2
    nlinarith [mul_le_mul_of_nonneg_left hDlow hW]
  have h := (ratio_loss hd hn hnd hnum hden).trans hfin
  simpa [DecayCache.read, D, N, d, n, Z, W, β] using h

/-- An integer query-table read is a softmax head with an additive linear age
bias i log(p/q), applied to the accurately addressed quantized values. -/
theorem decayCache_softmax {B V n : ℕ} [Nonempty (Fin n)] (p q L : ℕ)
    (hp : 0 < p) (hq : 0 < q) (hL : 0 < L) (r : Fin n → DecayRecord B V)
    (hv : ∀ i j, (r i).2 j ≤ L) (w : Fin B → ℕ) (m : ℝ) (hm : 0 < m)
    (hw : ∀ b, m ≤ (w b : ℝ)) (j : Fin V) :
    |((decayRun p q L (List.ofFn r)).read w j : ℝ) -
      softmaxAverage (fun i => Real.log (w (r i).1 : ℝ) + (i.val : ℝ) * Real.log (rate p q))
        (fun i => ((r i).2 j : ℝ) / L)| ≤ (∑ b, (w b : ℝ)) / (m * L) := by
  have hβ : 0 < rate p q := by unfold rate; positivity
  have hpos (i : Fin n) := hm.trans_le (hw (r i).1)
  have hn : 0 < n := Fin.pos_iff_nonempty.mpr inferInstance
  have h := decayCache_error p q L hq hL (List.ofFn r) (by simpa using hn.ne')
    (by intro t ht j; obtain ⟨i, rfl⟩ := List.mem_ofFn.mp ht; exact hv i j) w m hm hw j
  dsimp only at h
  rw [discounted_sum, discounted_sum] at h
  have he (i : Fin n) :
      Real.exp (Real.log (w (r i).1 : ℝ) + (i.val : ℝ) * Real.log (rate p q)) =
        (rate p q) ^ i.val * w (r i).1 := by
    rw [Real.exp_add, Real.exp_log (hpos i), Real.exp_nat_mul, Real.exp_log hβ, mul_comm]
  convert h using 4
  simp only [softmaxAverage, he, div_eq_mul_inv, ← mul_assoc, ← Finset.sum_mul, mul_inv_rev]

end RigorousNN.Autoregressive.Streaming
