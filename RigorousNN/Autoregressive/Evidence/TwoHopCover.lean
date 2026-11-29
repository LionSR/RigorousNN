/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.Evidence.TwoHopRound
public import Mathlib.Data.Nat.Choose.Sum

/-!
# Covering constructions for two-hop parallel retrieval

In each document a candidate state specifies a translate of a fixed set of
k label addresses and a fallback bit. A hit is answered by the addressed
label. A miss uses the fallback. Prefill inspects the pointers and terminal
bits and selects a candidate from a common finite list.

A fixed pointer and terminal answer have K+k good row candidates among 2K
choices. Independent choices across rows give an exact binomial count of
templates meeting any prescribed error tolerance. Counting lists that miss
a particular input yields a worst-case covering guarantee.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.TwoHop

open scoped BigOperators

/-- A row candidate consists of a translation and a fallback bit. A row
instance stores its true pointer and terminal bit using the same product type. -/
abbrev Row (K : Type*) := K × Bool

/-- A translate hits the true pointer, or the fallback is already correct. -/
def rowGood {K : Type*} [AddGroup K] [DecidableEq K] (D : Finset K) (c v : Row K) : Prop :=
  v.1 - c.1 ∈ D ∨ c.2 = v.2

instance {K : Type*} [AddGroup K] [DecidableEq K] (D : Finset K) (c v : Row K) :
    Decidable (rowGood D c v) := by unfold rowGood; infer_instance

/-- For a fixed row instance, exactly K+k of the 2K candidates succeed. -/
theorem rowGood_card {K : Type*} [Fintype K] [AddCommGroup K] [DecidableEq K]
    (D : Finset K) (v : Row K) :
    (Finset.univ.filter (fun c => rowGood D c v)).card = Fintype.card K + D.card := by
  classical
  have row (j : K) : (∑ b : Bool, if rowGood D (j,b) v then 1 else 0) =
      1 + (if v.1 - j ∈ D then 1 else 0 : ℕ) := by
    rcases v with ⟨p,z⟩
    cases z <;> by_cases h : p-j ∈ D <;> simp [rowGood, h]
  let e : K ≃ K := (Equiv.subLeft v.1)
  have he : (∑ j : K, if v.1 - j ∈ D then 1 else 0 : ℕ) = D.card := by
    simpa [e] using e.sum_comp (fun j : K => if j ∈ D then (1 : ℕ) else 0)
  rw [Finset.card_filter, Fintype.sum_prod_type]
  simp only [row, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
    mul_one, he]
  rfl

private theorem rowBad_card {K : Type*} [Fintype K] [AddCommGroup K] [DecidableEq K]
    (D : Finset K) (v : Row K) :
    (Finset.univ.filter (fun c => ¬rowGood D c v)).card = Fintype.card K - D.card := by
  have h := (Finset.univ : Finset (Row K)).card_filter_add_card_filter_not
    (fun c => rowGood D c v)
  rw [rowGood_card] at h
  simp only [Finset.card_univ, Row, Fintype.card_prod, Fintype.card_bool] at h
  have h' : Fintype.card K + (D.card + (Finset.univ.filter (fun c => ¬rowGood D c v)).card) =
      Fintype.card K + Fintype.card K := by simpa only [Nat.add_assoc, Nat.mul_two] using h
  have hh := Nat.add_left_cancel h'
  rw [← hh, Nat.add_sub_cancel_left]

/-- Rows in which a candidate assignment misses and gives the wrong fallback. -/
def failedRows {I K : Type*} [Fintype I] [AddGroup K] [DecidableEq K]
    (D : Finset K) (c v : I → Row K) : Finset I :=
  Finset.univ.filter fun i => ¬rowGood D (c i) (v i)

private theorem pattern_card {I K : Type*} [Fintype I] [DecidableEq I] [Fintype K]
    [AddCommGroup K] [DecidableEq K] (D : Finset K) (v : I → Row K) (E : Finset I) :
    (Finset.univ.filter fun c => failedRows D c v = E).card =
      (Fintype.card K - D.card)^E.card * (Fintype.card K + D.card)^(Fintype.card I - E.card) := by
  classical
  let choose (i : I) : Finset (Row K) :=
    if i ∈ E then Finset.univ.filter (fun c => ¬rowGood D c (v i))
    else Finset.univ.filter (fun c => rowGood D c (v i))
  have he : (Finset.univ.filter fun c => failedRows D c v = E) = Fintype.piFinset choose := by
    ext c
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fintype.mem_piFinset]
    constructor
    · intro hall i
      have hi := Finset.ext_iff.mp hall i
      by_cases h : i ∈ E <;> simpa [choose, h, failedRows] using hi
    · intro hall
      ext i
      have hi := hall i
      by_cases h : i ∈ E <;> simp_all [choose, failedRows]
  have hcard (i : I) : (choose i).card =
      if i ∈ E then Fintype.card K - D.card else Fintype.card K + D.card := by
    by_cases hi : i ∈ E <;> simp [choose, hi, rowGood_card, rowBad_card]
  rw [he, Fintype.card_piFinset]
  simp only [hcard, Finset.prod_ite]
  have hcompl : Finset.univ.filter (fun i => i ∉ E) = Eᶜ := by ext; simp
  simp [hcompl, Finset.card_compl]

/-- The number of one-batch templates with at most e errors at a fixed
input, displayed as an unnormalized binomial lower tail. -/
def templateVolume (B K k e : ℕ) : ℕ :=
  ∑ j ∈ Finset.range (B+1),
    if j ≤ e then B.choose j * ((K-k)^j * (K+k)^(B-j)) else 0

/-- This volume is the same for every pointer and target vector. -/
theorem templateVolume_card {I K : Type*} [Fintype I] [DecidableEq I] [Fintype K]
    [AddCommGroup K] [DecidableEq K] (D : Finset K) (v : I → Row K) (e : ℕ) :
    (Finset.univ.filter (fun c => (failedRows D c v).card ≤ e)).card =
      templateVolume (Fintype.card I) (Fintype.card K) D.card e := by
  classical
  let good := Finset.univ.filter fun c => (failedRows D c v).card ≤ e
  have fiber (E : Finset I) : (good.filter fun c => failedRows D c v = E).card =
      if E.card ≤ e then (Fintype.card K-D.card)^E.card *
        (Fintype.card K+D.card)^(Fintype.card I-E.card) else 0 := by
    by_cases he : E.card ≤ e
    · rw [ite_eq_left he, ← pattern_card D v E]
      congr 1
      ext c
      simp only [good, Finset.mem_filter, Finset.mem_univ, true_and]
      exact ⟨And.right, fun hc => ⟨hc ▸ he, hc⟩⟩
    · rw [ite_eq_right he, Finset.card_eq_zero]
      ext c
      simp only [good, Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false]
      rintro ⟨hc, heq⟩
      exact he (heq ▸ hc)
  have h := Finset.card_eq_sum_card_fiberwise (s := good) (t := Finset.univ)
    (f := fun c => failedRows D c v) (fun _ _ => Finset.mem_univ _)
  simp only [fiber] at h
  have hs : Finset.univ = (Finset.univ : Finset I).powerset := by simp
  rw [hs, Finset.sum_powerset_apply_card (fun j => if j ≤ e then
    (Fintype.card K-D.card)^j * (Fintype.card K+D.card)^(Fintype.card I-j) else 0)] at h
  simpa [templateVolume, mul_ite] using h

/-- A uniform finite family of good candidates gives a deterministic cover
when the number of wholly unsuccessful candidate lists is less than the
total number of lists. -/
theorem exists_cover_of_volume {C V : Type*} [Fintype C] [Fintype V]
    (good : C → V → Prop) [∀ c v, Decidable (good c v)] (G T : ℕ)
    (hG : ∀ v, (Finset.univ.filter (fun c => good c v)).card = G)
    (hT : Fintype.card V * (Fintype.card C - G) ^ T < Fintype.card C ^ T) :
    ∃ book : Fin T → C, ∀ v, ∃ s, good (book s) v := by
  classical
  let bad (v : V) := Finset.univ.filter (fun c => ¬good c v)
  have hbad (v : V) : (bad v).card = Fintype.card C - G := by
    have h := (Finset.univ : Finset C).card_filter_add_card_filter_not (fun c => good c v)
    rw [hG v, Finset.card_univ] at h
    dsimp [bad]
    omega
  by_contra! no
  have hcover : (Finset.univ : Finset (Fin T → C)) ⊆
      Finset.univ.biUnion (fun v => Fintype.piFinset (fun _ : Fin T => bad v)) := by
    intro book _
    obtain ⟨v, hv⟩ := no book
    apply Finset.mem_biUnion.mpr
    exact ⟨v, Finset.mem_univ _, Fintype.mem_piFinset.mpr fun s =>
      Finset.mem_filter.mpr ⟨Finset.mem_univ _, hv s⟩⟩
  have h := (Finset.card_le_card hcover).trans Finset.card_biUnion_le
  simp [hbad] at h
  omega

/-- The k-address window obtained by translating a fixed finite set. -/
def translated {K : Type*} [AddCommGroup K] (D : Finset K) (x : K) : Finset K :=
  D.map (Equiv.addRight x).toEmbedding

private theorem mem_translated {K : Type*} [AddCommGroup K] (D : Finset K) (x p : K) :
    p ∈ translated D x ↔ p - x ∈ D := by
  simp [translated, Finset.mem_map_equiv, sub_eq_add_neg]

/-- The template's static translated pool and fallback bit define an ordinary
one-batch decoder. Each output reads only labels from its own document. -/
def templateReader {I K S : Type*} [AddCommGroup K] [DecidableEq K]
    (D : Finset K) (book : S → I → Row K) : ParallelReader I K S where
  pool s i := translated D (book s i).1
  decode s p z i :=
    if h : p i ∈ translated D (book s i).1 then z i ⟨p i, h⟩ else (book s i).2

private theorem template_error {I K S : Type*} [Fintype I] [AddCommGroup K] [DecidableEq K]
    (D : Finset K) (book : S → I → Row K) (s : S) (p : I → K) (y : I → K → Bool) :
    errorCount (templateReader D book) s p y =
      (failedRows D (book s) (fun i => (p i, y i (p i)))).card := by
  unfold errorCount
  apply congrArg Finset.card
  ext i
  have he := mem_translated D (book s i).1 (p i)
  by_cases hi : p i ∈ translated D (book s i).1
  · simp [failedRows, ParallelReader.eval, templateReader, terminal, rowGood, hi, he.mp hi]
  · simp [failedRows, ParallelReader.eval, templateReader, terminal, rowGood, hi,
      he.not.mp hi, eq_comm]

/-- The total number of templates and of effective input types. -/
def templateCount (B K : ℕ) : ℕ := (2*K)^B

/-- Finite worst-case lossy coding theorem. The list covers every effective
input, not just a sample from the product distribution. Its selection may be
expensive because prefill tests the jointly observed pointers and target bits. -/
theorem exists_parallel_uniform {I K : Type*} [Fintype I] [Fintype K]
    [AddCommGroup K] (D : Finset K) (T e : ℕ)
    (threshold : templateCount (Fintype.card I) (Fintype.card K) *
      (templateCount (Fintype.card I) (Fintype.card K) -
        templateVolume (Fintype.card I) (Fintype.card K) D.card e) ^ T <
        (templateCount (Fintype.card I) (Fintype.card K)) ^ T) :
    ∃ (reader : ParallelReader I K (Fin T)) (encode : (I → K) → (I → K → Bool) → Fin T),
      (∀ s i, (reader.pool s i).card = D.card) ∧
      ∀ p y, errorCount reader (encode p y) p y ≤ e := by
  classical
  have hc : Fintype.card (I → Row K) = templateCount (Fintype.card I) (Fintype.card K) := by
    simp [Row, templateCount, mul_comm]
  obtain ⟨book, hb⟩ := exists_cover_of_volume
    (fun c v : I → Row K => (failedRows D c v).card ≤ e) _ T (fun v => templateVolume_card D v e)
      (by simpa only [hc] using threshold)
  choose pick hp using hb
  refine ⟨templateReader D book, (fun p y => pick (fun i => (p i, y i (p i)))), ?_, ?_⟩
  · intros
    simp [templateReader, translated]
  · intro p y
    rw [template_error]
    exact hp _

@[simp] theorem templateVolume_zero (B K k : ℕ) : templateVolume B K k 0 = (K+k)^B := by
  simp [templateVolume]

/-- A logarithmic factor times the inverse volume fraction suffices for a
deterministic cover, by the elementary bound (1-x)^T ≤ exp(-Tx). -/
theorem template_count_threshold {C G T : ℕ} (hC : 0 < C) (hG : G ≤ C)
    (hT : Real.log (C : ℝ) < (T : ℝ) * G / C) :
    C * (C-G)^T < C^T := by
  have hC' : (0 : ℝ) < C := by exact_mod_cast hC
  have hG' : (G : ℝ) ≤ C := by exact_mod_cast hG
  let a := (G : ℝ) / C
  have ha : 0 ≤ 1-a := sub_nonneg.mpr ((div_le_one hC').mpr hG')
  have hpow : (1-a)^T ≤ Real.exp (-((T : ℝ)*a)) := by
    rw [← mul_neg, Real.exp_nat_mul]
    apply pow_le_pow_left₀ ha
    simpa [sub_eq_add_neg, add_comm] using Real.add_one_le_exp (-a)
  have hsmall : (C : ℝ) * Real.exp (-((T : ℝ)*a)) < 1 := by
    rw [← Real.exp_log hC', ← Real.exp_add, ← Real.exp_zero]
    apply Real.exp_lt_exp.mpr
    dsimp [a]
    linarith [show (T : ℝ) * ((G : ℝ)/C) = T * G / C by ring]
  have h := (mul_le_mul_of_nonneg_left hpow hC'.le).trans_lt hsmall
  have hd : 1-a = ((C:ℝ)-G) / C := by dsimp [a]; field_simp
  rw [hd, div_pow, mul_div_assoc', div_lt_one (pow_pos hC' _)] at h
  exact_mod_cast (show (C:ℝ) * ((C:ℝ)-G)^T < (C:ℝ)^T from h)

/-- The inverse-volume logarithmic covering criterion yields an actual prefill
and parallel reader at every tolerance. -/
theorem exists_parallel_of_log {I K : Type*} [Fintype I] [Fintype K]
    [AddCommGroup K] (D : Finset K) (T e : ℕ)
    (threshold : Real.log (templateCount (Fintype.card I) (Fintype.card K)) <
      (T : ℝ) * templateVolume (Fintype.card I) (Fintype.card K) D.card e /
        templateCount (Fintype.card I) (Fintype.card K)) :
    ∃ (reader : ParallelReader I K (Fin T)) (encode : (I → K) → (I → K → Bool) → Fin T),
      (∀ s i, (reader.pool s i).card = D.card) ∧ ∀ p y, errorCount reader (encode p y) p y ≤ e := by
  classical
  have hc : 0 < templateCount (Fintype.card I) (Fintype.card K) := by
    unfold templateCount
    exact pow_pos (Nat.mul_pos (by decide) Fintype.card_pos) _
  have hv : templateVolume (Fintype.card I) (Fintype.card K) D.card e ≤
      templateCount (Fintype.card I) (Fintype.card K) := by
    rw [← templateVolume_card D (fun _ : I => (0,false))]
    simpa [templateCount, Row, mul_comm] using Finset.card_le_univ
      (Finset.univ.filter fun c => (failedRows D c (fun _ : I => (0,false))).card ≤ e)
  exact exists_parallel_uniform D T e (template_count_threshold hc hv threshold)

/-- Worst-case exact two-hop coding at a logarithmic overhead in the
state count. The threshold is B log(2K) divided by the perfect probability
((K+k)/(2K))^B of one template. -/
theorem exists_exact_parallel {I K : Type*} [Fintype I] [Fintype K]
    [AddCommGroup K] (D : Finset K) (T : ℕ)
    (threshold : Fintype.card I * Real.log (2 * (Fintype.card K : ℝ)) <
      T * (((Fintype.card K : ℝ) + D.card) / (2 * Fintype.card K)) ^ Fintype.card I) :
    ∃ (reader : ParallelReader I K (Fin T)) (encode : (I → K) → (I → K → Bool) → Fin T),
      (∀ s i, (reader.pool s i).card = D.card) ∧
      ∀ p y i, reader.eval (encode p y) p y i = terminal p y i := by
  classical
  obtain ⟨reader, encode, hp, he⟩ := exists_parallel_of_log D T 0 (I := I) (by
    simpa only [templateCount, templateVolume_zero, Nat.cast_pow, Nat.cast_mul, Nat.cast_ofNat,
      Nat.cast_add, Real.log_pow, div_pow, mul_div_assoc] using threshold)
  refine ⟨reader, encode, hp, ?_⟩
  intro p y i
  have hz := Finset.card_eq_zero.mp (Nat.eq_zero_of_le_zero (he p y))
  by_contra h
  have hi : i ∈ Finset.univ.filter (fun j => terminal p y j ≠ reader.eval (encode p y) p y j) :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ _, Ne.symm h⟩
  rw [hz] at hi
  exact Finset.notMem_empty _ hi

/-- A small directly searchable codebook uses one common translation and
fallback across all documents. Each document rules out K-k candidates. If
their total number is less than 2K, one of the 2K candidates survives. -/
theorem shared_template_exact {I K : Type*} [Fintype I] [Fintype K]
    [AddCommGroup K] [DecidableEq K] (D : Finset K)
    (enough : Fintype.card I * (Fintype.card K - D.card) < 2 * Fintype.card K) :
    ∃ encode : (I → K) → (I → K → Bool) → Row K,
      ∀ p y i, (templateReader D (fun s (_ : I) => s)).eval (encode p y) p y i =
        terminal p y i := by
  classical
  have cover (v : I → Row K) : ∃ c : Row K, ∀ i, rowGood D c (v i) := by
    by_contra! no
    let bad (i : I) := Finset.univ.filter (fun c => ¬rowGood D c (v i))
    have hcover : (Finset.univ : Finset (Row K)) ⊆ Finset.univ.biUnion bad := by
      intro c _
      obtain ⟨i, hi⟩ := no c
      apply Finset.mem_biUnion.mpr
      exact ⟨i, Finset.mem_univ _, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hi⟩⟩
    have h := (Finset.card_le_card hcover).trans Finset.card_biUnion_le
    simp only [Finset.card_univ, Row, Fintype.card_prod, Fintype.card_bool, bad, rowBad_card,
      Finset.sum_const, nsmul_eq_mul] at h
    change Fintype.card K * 2 ≤ Fintype.card I * (Fintype.card K - D.card) at h
    exact Nat.not_lt_of_ge (by simpa only [Nat.mul_comm _ 2] using h) enough
  choose pick hp using cover
  refine ⟨fun p y => pick (fun i => (p i, y i (p i))), ?_⟩
  intro p y i
  let v (i : I) : Row K := (p i, y i (p i))
  change (templateReader D (fun s (_ : I) => s)).eval (pick v) p y i = _
  have h := hp v i
  by_cases hi : p i ∈ translated D (pick v).1
  · simp [ParallelReader.eval, templateReader, hi, terminal]
  · have hmiss := (mem_translated D (pick v).1 (p i)).not.mp hi
    have hf : (pick v).2 = y i (p i) := Or.resolve_left h hmiss
    simp [ParallelReader.eval, templateReader, hi, terminal, hf]

/-- Binomial probability of exactly i errors, as a function of the bit error rate. -/
noncomputable def binomialMass (n i : ℕ) (p : ℝ) : ℝ :=
  n.choose i * p^i * (1-p)^(n-i)

private theorem mass_step {n : ℕ} (p : ℝ) {i : ℕ} (hi : i < n) :
    binomialMass n (i+1) p * ((i+1 : ℕ) : ℝ) * (1-p) =
      binomialMass n i p * ((n-i : ℕ) : ℝ) * p := by
  have hchoose : (n.choose (i+1) : ℝ) * ((i+1 : ℕ) : ℝ) =
      (n.choose i : ℝ) * ((n-i : ℕ) : ℝ) := by exact_mod_cast Nat.choose_succ_right_eq n i
  have hn : n-i = n-(i+1)+1 := by omega
  unfold binomialMass
  rw [show (1-p)^(n-i) = (1-p)^(n-(i+1))*(1-p) from by rw [hn, pow_succ]]
  rw [pow_succ]
  linear_combination (p^i * p * (1-p)^(n-(i+1)) * (1-p)) * hchoose

/-- The binomial probability at an interior empirical mean is at least
one over the number of possible types. -/
theorem binomialMass_at_mean {n j : ℕ} (hj : 0 < j) (hjn : j < n) :
    ((n : ℝ)+1)⁻¹ ≤ binomialMass n j (j/(n : ℝ)) := by
  let p := j / (n : ℝ)
  have hn : (0 : ℝ) < n := by exact_mod_cast hj.trans hjn
  have hp : 0 < p := div_pos (by exact_mod_cast hj) hn
  have hp' : p < 1 := (div_lt_one hn).mpr (by exact_mod_cast hjn)
  have hnp : (n : ℝ)*p = j := by dsimp [p]; field_simp
  let w (i : ℕ) := binomialMass n i p
  have hnonneg (i : ℕ) : 0 ≤ w i := by dsimp [w, binomialMass]; positivity
  have up : MonotoneOn w (Set.Iic j) := by
    apply monotoneOn_of_le_succ Set.ordConnected_Iic
    intro i _ _ hi
    have hij : i+1 ≤ j := hi
    have hin : i < n := by omega
    have hr := mass_step p hin
    rw [Nat.cast_sub hin.le, Nat.cast_add_one] at hr
    change w (i+1) * (i+1) * (1-p) = w i * (n-i) * p at hr
    have ha : (i:ℝ)+1 ≤ j := by exact_mod_cast hij
    have hf : ((i:ℝ)+1)*(1-p) ≤ (n-i)*p := by nlinarith
    have hw := mul_le_mul_of_nonneg_left hf (hnonneg i)
    change w i ≤ w (i+1)
    apply (le_of_mul_le_mul_right _ (show 0 < ((i:ℝ)+1)*(1-p) by positivity))
    nlinarith
  have down : AntitoneOn w (Set.Icc j n) := by
    apply antitoneOn_of_succ_le Set.ordConnected_Icc
    intro i _ hi his
    have hij : j ≤ i := hi.1
    have hin : i < n := his.2
    have hr := mass_step p hin
    rw [Nat.cast_sub hin.le, Nat.cast_add_one] at hr
    change w (i+1) * (i+1) * (1-p) = w i * (n-i) * p at hr
    have ha : (j:ℝ) ≤ i := by exact_mod_cast hij
    have hf : (n-i)*p ≤ ((i:ℝ)+1)*(1-p) := by nlinarith
    have hw := mul_le_mul_of_nonneg_left hf (hnonneg i)
    change w (i+1) ≤ w i
    apply (le_of_mul_le_mul_right _ (show 0 < ((i:ℝ)+1)*(1-p) by positivity))
    nlinarith
  have htotal : (∑ i ∈ Finset.range (n+1), w i) = 1 := by
    have h := add_pow p (1-p) n
    simpa [w, binomialMass, mul_assoc, mul_comm, mul_left_comm] using h.symm
  have hm (i : ℕ) (hi : i ∈ Finset.range (n+1)) : w i ≤ w j := by
    have hin : i ≤ n := Nat.lt_succ_iff.mp (Finset.mem_range.mp hi)
    rcases le_total i j with h | h
    · exact up (Set.mem_Iic.mpr h) (Set.mem_Iic.mpr le_rfl) h
    · exact down ⟨le_rfl,hjn.le⟩ ⟨h,hin⟩ h
  have hs := Finset.sum_le_sum (s := Finset.range (n+1)) hm
  rw [htotal] at hs
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul, Nat.cast_add_one] at hs
  change ((n:ℝ)+1)⁻¹ ≤ w j
  rwa [inv_eq_one_div, div_le_iff₀ (by positivity), mul_comm]

private theorem log_mass_eq {n j : ℕ} (hjn : j ≤ n) (p : ℝ) (hp : 0 < p) (hp' : p < 1) :
    Real.log (binomialMass n j p) =
      Real.log (n.choose j) + j * Real.log p + ((n:ℝ)-j)*Real.log (1-p) := by
  have hc : (n.choose j : ℝ) ≠ 0 := by exact_mod_cast (Nat.choose_pos hjn).ne'
  rw [binomialMass, Real.log_mul (mul_ne_zero hc (pow_ne_zero _ hp.ne'))
    (pow_ne_zero _ (sub_pos.mpr hp').ne'), Real.log_mul hc (pow_ne_zero _ hp.ne'),
    Real.log_pow, Real.log_pow, Nat.cast_sub hjn]

/-- Single empirical-type bound. Its exponent is the binary relative entropy,
and the finite-block loss is at most a factor n+1. -/
theorem log_binomialMass_ge {n j : ℕ} (hj : 0 < j) (hjn : j < n) (q : ℝ)
    (hq : 0 < q) (hq' : q < 1) :
    -Real.log ((n:ℝ)+1) - n*binaryKL (j/(n:ℝ)) q ≤ Real.log (binomialMass n j q) := by
  let p := j / (n : ℝ)
  have hn : (0 : ℝ) < n := by exact_mod_cast hj.trans hjn
  have hp : 0 < p := div_pos (by exact_mod_cast hj) hn
  have hp' : p < 1 := (div_lt_one hn).mpr (by exact_mod_cast hjn)
  have hnp : (n : ℝ)*p = j := by dsimp [p]; field_simp
  have hm := Real.log_le_log (show 0 < ((n:ℝ)+1)⁻¹ by positivity) (binomialMass_at_mean hj hjn)
  rw [Real.log_inv] at hm
  change -Real.log (n+1 : ℝ) ≤ Real.log (binomialMass n j p) at hm
  rw [log_mass_eq hjn.le p hp hp'] at hm
  rw [log_mass_eq hjn.le q hq hq']
  change -Real.log (n+1 : ℝ) - n*binaryKL p q ≤ _
  rw [binaryKL, mul_add, ← mul_assoc (n:ℝ) p, hnp, ← mul_assoc (n:ℝ) (1-p),
    mul_sub, mul_one, hnp, Real.log_div hp.ne' hq.ne',
    Real.log_div (sub_pos.mpr hp').ne' (sub_pos.mpr hq').ne']
  linarith

/-- A single type contributes its binomial probability to the fraction of
templates meeting the allowed error radius. -/
theorem templateFraction_ge_binomialMass {B K k e : ℕ} (hK : 0 < K) (hk : k ≤ K) (he : e ≤ B) :
    binomialMass B e (missError K k) ≤
      (templateVolume B K k e : ℝ) / templateCount B K := by
  have hK' : 0 < (K : ℝ) := by exact_mod_cast hK
  have hbase : (2 * (K : ℝ)) ≠ 0 := by positivity
  have hq : missError K k = (K - k : ℕ) / (2 * (K : ℝ)) := by
    rw [missError, Nat.cast_sub hk]
    field_simp
  have hq' : 1 - missError K k = (K+k : ℕ) / (2 * (K : ℝ)) := by
    rw [missError, Nat.cast_add]
    field_simp
    ring
  have hs : B.choose e * ((K-k)^e * (K+k)^(B-e)) ≤ templateVolume B K k e := by
    unfold templateVolume
    have h := Finset.single_le_sum (f := fun j => if j ≤ e then
      B.choose j * ((K-k)^j * (K+k)^(B-j)) else 0) (s := Finset.range (B+1))
      (fun _ _ => Nat.zero_le _) (Finset.mem_range.mpr (Nat.lt_succ_of_le he))
    simpa only [le_refl, ↓reduceIte] using h
  have hm : binomialMass B e (missError K k) =
      (B.choose e * ((K-k)^e * (K+k)^(B-e)) : ℕ) / (templateCount B K : ℝ) := by
    rw [binomialMass, hq', hq, div_pow, div_pow]
    simp only [templateCount, Nat.cast_pow, Nat.cast_mul, Nat.cast_ofNat]
    rw [show (2*(K:ℝ))^B = (2*(K:ℝ))^e * (2*(K:ℝ))^(B-e) from by
      rw [← pow_add, Nat.add_sub_of_le he]]
    ring
  rw [hm]
  exact div_le_div_of_nonneg_right (by exact_mod_cast hs) (Nat.cast_nonneg _)

/-- The covering probability at a nonzero interior radius is at least
exp(-B·D(e/B || q))/(B+1), where q is the static reader's miss error. -/
theorem templateFraction_ge_kl {B K k e : ℕ} (hK : 0 < K) (hk : k < K)
    (he : 0 < e) (heB : e < B) :
    Real.exp (-((B : ℝ) * binaryKL (e / (B : ℝ)) (missError K k))) / (B+1 : ℝ) ≤
      (templateVolume B K k e : ℝ) / templateCount B K := by
  have hK' : 0 < (K : ℝ) := by exact_mod_cast hK
  have hq : 0 < missError K k := by
    unfold missError
    exact div_pos (sub_pos.mpr ((div_lt_one hK').mpr (by exact_mod_cast hk))) (by norm_num)
  have hq' : missError K k < 1 := by
    unfold missError
    have := div_nonneg (Nat.cast_nonneg k) hK'.le
    linarith
  have hm := log_binomialMass_ge he heB (missError K k) hq hq'
  have hm₀ : 0 < binomialMass B e (missError K k) :=
    mul_pos (mul_pos (by exact_mod_cast Nat.choose_pos heB.le) (pow_pos hq _))
      (pow_pos (sub_pos.mpr hq') _)
  have he' := Real.exp_le_exp.mpr hm
  rw [Real.exp_sub, Real.exp_neg, Real.exp_log (by positivity), Real.exp_log hm₀] at he'
  rw [Real.exp_neg, div_eq_mul_inv, mul_comm]
  change _ * (Real.exp _)⁻¹ ≤ _
  rw [← div_eq_mul_inv]
  exact he'.trans (templateFraction_ge_binomialMass hK hk.le heB.le)

/-- A finite list achieves worst-case error e once its size exceeds the
relative-entropy exponential times only the factors B+1 and B log(2K).
The prefill may inspect the full pointer and label tables. -/
theorem exists_parallel_at_kl {I K : Type*} [Fintype I] [Fintype K]
    [AddCommGroup K] (D : Finset K) (T e : ℕ)
    (hk : D.card < Fintype.card K) (he : 0 < e) (heB : e < Fintype.card I)
    (threshold : (Fintype.card I : ℝ) * Real.log (2 * (Fintype.card K : ℝ)) <
      T * (Real.exp (-(Fintype.card I * binaryKL (e / (Fintype.card I : ℝ))
        (missError (Fintype.card K) D.card))) / (Fintype.card I + 1 : ℝ))) :
    ∃ (reader : ParallelReader I K (Fin T)) (encode : (I → K) → (I → K → Bool) → Fin T),
      (∀ s i, (reader.pool s i).card = D.card) ∧ ∀ p y, errorCount reader (encode p y) p y ≤ e := by
  classical
  apply exists_parallel_of_log D T e
  have h := templateFraction_ge_kl Fintype.card_pos hk he heB
  have h' := threshold.trans_le (mul_le_mul_of_nonneg_left h (Nat.cast_nonneg T))
  simpa only [templateCount, Nat.cast_pow, Nat.cast_mul, Nat.cast_ofNat, Real.log_pow,
    mul_div_assoc] using h'

end RigorousNN.Autoregressive.TwoHop
