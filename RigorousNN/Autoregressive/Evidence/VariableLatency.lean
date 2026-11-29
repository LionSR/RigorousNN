/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Evidence.AdaptiveRead
import RigorousNN.Autoregressive.Evidence.FourierBound

/-!
# Coverage and actual reads of adaptive decoders

A decoder may abstain on some examples. Encode an abstention by zero and a
binary answer by its sign. The squared Frobenius norm counts answered examples.
For an orthogonal target, this gives a bound on how many examples an
error-free decoder can answer using a given read budget. Truncating any
exact decoder yields a bound on its actual per-example running time.
-/


open scoped BigOperators Matrix
open RigorousNN.Autoregressive.Attention

namespace RigorousNN.Autoregressive.Evidence

/-- A signed prediction with zero for abstention. -/
def selectiveSign : Option Bool → ℝ
  | none => 0
  | some b => sign b

/-- The mass counted by a decoder that returned an answer. -/
def answerIndicator : Option Bool → ℝ
  | none => 0
  | some _ => 1

/-- Correct answers count as one, errors as minus one, and abstentions as zero. -/
def answerCredit (target : Bool) (output : Option Bool) : ℝ :=
  sign target * selectiveSign output

private theorem selectiveSign_norm_sq (o : Option Bool) :
    ‖(selectiveSign o : ℂ)‖ ^ 2 = answerIndicator o := by
  rcases o with _ | b
  · norm_num [selectiveSign, answerIndicator]
  · cases b <;> norm_num [selectiveSign, answerIndicator, sign]

/-- The square of correct minus incorrect answers is bounded by the rank
budget times the query count times the number of answers issued. -/
theorem selective_credit_sq_le {X J : Type*} [Fintype X] [DecidableEq X] [Fintype J]
    (target : X → J → Bool) (predict : X → J → Option Bool)
    (horth : signTable target * (signTable target)ᴴ = (Fintype.card J : ℂ) • 1)
    (d : ℕ) (hrank : (Matrix.of fun x j => (selectiveSign (predict x j) : ℂ)).rank ≤ d) :
    (∑ j, ∑ x, answerCredit (target x j) (predict x j)) ^ 2 ≤
      Fintype.card J * (d : ℝ) * (∑ j, ∑ x, answerIndicator (predict x j)) := by
  classical
  let T := signTable target
  let D := Matrix.of fun x j => (selectiveSign (predict x j) : ℂ)
  let c : ℝ := ∑ j, ∑ x, answerCredit (target x j) (predict x j)
  have htrace : (c : ℂ) = (Tᴴ * D).trace := by
    simp [c, T, D, answerCredit, signTable, Matrix.trace, Matrix.mul_apply, Matrix.diag]
  have hnorm : ‖Matrix.toEuclid D‖ ^ 2 = ∑ j, ∑ x, answerIndicator (predict x j) := by
    rw [EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type, Finset.sum_comm]
    exact Finset.sum_congr rfl fun j _ =>
      Finset.sum_congr rfl fun x _ => selectiveSign_norm_sq _
  have h := RigorousNN.Autoregressive.flatCut_overlap_bound T D (Fintype.card J)
    (by simpa [T] using horth)
  rw [← htrace, Complex.norm_real, Real.norm_eq_abs, sq_abs] at h
  have hd : (D.rank : ℝ) ≤ d := by exact_mod_cast hrank
  exact (h.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hd (by positivity))
    (sq_nonneg _))).trans_eq (by rw [hnorm])

private theorem answerCredit_eq_issued_of_correct {a : Bool} {o : Option Bool}
    (hc : ∀ b, o = some b → a = b) : answerCredit a o = answerIndicator o := by
  cases o with
  | none => simp [answerCredit, answerIndicator, selectiveSign]
  | some b =>
    rw [hc b rfl]
    cases b <;> norm_num [sign, selectiveSign, answerCredit, answerIndicator]

/-- A partial predictor of rank at most `d` that never errs can issue at
most `|J| · d` answers across all context-query pairs. -/
theorem selective_exact_count_le {X J : Type*} [Fintype X] [DecidableEq X] [Fintype J]
    (target : X → J → Bool) (predict : X → J → Option Bool)
    (horth : signTable target * (signTable target)ᴴ = (Fintype.card J : ℂ) • 1)
    (d : ℕ) (hrank : (Matrix.of fun x j => (selectiveSign (predict x j) : ℂ)).rank ≤ d)
    (correct : ∀ x j b, predict x j = some b → target x j = b) :
    (∑ j, ∑ x, answerIndicator (predict x j)) ≤ Fintype.card J * (d : ℝ) := by
  let count : ℝ := ∑ j, ∑ x, answerIndicator (predict x j)
  have h := selective_credit_sq_le target predict horth d hrank
  have he (x : X) (j : J) :
      answerCredit (target x j) (predict x j) = answerIndicator (predict x j) :=
    answerCredit_eq_issued_of_correct (correct x j)
  simp only [he] at h
  change count ^ 2 ≤ (Fintype.card J : ℝ) * d * count at h
  change count ≤ _
  by_cases hc : 0 < count
  · exact le_of_mul_le_mul_right (by simpa only [pow_two] using h) hc
  · exact (le_of_not_gt hc).trans (by positivity)

/-- A partial decoder that makes no errors can issue at most `|J| · S · V`
answers across all context-query pairs. -/
theorem exact_coverage_count_le {X J S I : Type*} [Fintype X] [DecidableEq X] [Fintype J]
    [Fintype S] [Fintype I] {r : ℕ} (target : X → J → Bool)
    (horth : signTable target * (signTable target)ᴴ = (Fintype.card J : ℂ) • 1)
    (encode : X → S) (read : X → I → Bool) (protocol : S → J → ReadTree I (Option Bool) r)
    (correct : ∀ x j b, ((protocol (encode x) j).run (read x)) = some b → target x j = b) :
    (∑ j, ∑ x, answerIndicator ((protocol (encode x) j).run (read x))) ≤
      Fintype.card J * ((Fintype.card S * binaryVolume (Fintype.card I) r : ℕ) : ℝ) :=
  selective_exact_count_le target _ horth _
    (summary_probe_rank_le encode read protocol (fun o => (selectiveSign o : ℂ))) correct

/-- Number of addressed reads made on an actual execution. Repeated visits
count separately. -/
def ReadTree.reads {I O : Type*} {d : ℕ} (t : ReadTree I O d) (bits : I → Bool) : ℕ :=
  match t with
  | .leaf _ => 0
  | .probe i lo hi => (if bits i then hi.reads bits else lo.reads bits) + 1

/-- Stop after `r` reads and abstain if the original tree would continue. -/
def ReadTree.cutoff {I O : Type*} {d : ℕ} (t : ReadTree I O d) (r : ℕ) :
    ReadTree I (Option O) r :=
  match t, r with
  | .leaf y, _ => .leaf (some y)
  | .probe _ _ _, 0 => .leaf none
  | .probe i lo hi, k + 1 => .probe i (lo.cutoff k) (hi.cutoff k)

theorem ReadTree.run_cutoff {I O : Type*} {d : ℕ} (t : ReadTree I O d) (r : ℕ) (bits : I → Bool) :
    (t.cutoff r).run bits = if t.reads bits ≤ r then some (t.run bits) else none := by
  induction t generalizing r with
  | leaf => simp [ReadTree.cutoff, ReadTree.run, ReadTree.reads]
  | probe i lo hi ih₀ ih₁ =>
    cases r <;> cases hb : bits i <;>
      simp [ReadTree.cutoff, ReadTree.run, ReadTree.reads, hb, ih₀, ih₁]

/-- The fraction of uniform context-query pairs that finish in at most `budget` reads. -/
noncomputable def fastFraction {X J S I : Type*} [Fintype X] [Fintype J] {d : ℕ}
    (encode : X → S) (read : X → I → Bool) (protocol : S → J → ReadTree I Bool d)
    (budget : ℕ) : ℝ :=
  (∑ j, ∑ x, if (protocol (encode x) j).reads (read x) ≤ budget then (1 : ℝ) else 0) /
    ((Fintype.card X : ℝ) * Fintype.card J)

/-- The CDF of the actual read cost of an exact protocol. A protocol can
always continue after `budget`; the bound controls the fraction that finished. -/
theorem exact_fastFraction_le {X J S I : Type*} [Fintype X] [Nonempty X] [DecidableEq X]
    [Fintype J] [Nonempty J] [Fintype S] [Fintype I] {d : ℕ}
    (target : X → J → Bool)
    (horth : signTable target * (signTable target)ᴴ = (Fintype.card J : ℂ) • 1)
    (encode : X → S) (read : X → I → Bool) (protocol : S → J → ReadTree I Bool d)
    (correct : ∀ x j, (protocol (encode x) j).run (read x) = target x j) (r : ℕ) :
    fastFraction encode read protocol r ≤
      ((Fintype.card S * binaryVolume (Fintype.card I) r : ℕ) : ℝ) / Fintype.card X := by
  let cut (s : S) (j : J) := (protocol s j).cutoff r
  have hc (x : X) (j : J) (b : Bool) (h : (cut (encode x) j).run (read x) = some b) :
      target x j = b := by
    simp only [cut, ReadTree.run_cutoff, correct] at h
    split at h <;> simp_all
  have h := exact_coverage_count_le target horth encode read cut hc
  have he (x : X) (j : J) : answerIndicator ((cut (encode x) j).run (read x)) =
      if (protocol (encode x) j).reads (read x) ≤ r then (1 : ℝ) else 0 := by
    simp only [cut, ReadTree.run_cutoff]
    split <;> rfl
  simp only [he] at h
  have hx : 0 < (Fintype.card X : ℝ) := by exact_mod_cast Fintype.card_pos
  have hj : 0 < (Fintype.card J : ℝ) := by exact_mod_cast Fintype.card_pos
  unfold fastFraction
  apply (div_le_iff₀ (mul_pos hx hj)).2
  convert h using 1
  field_simp


theorem ReadTree.reads_le_budget {I O : Type*} {d : ℕ} (tree : ReadTree I O d) (bits : I → Bool) :
    tree.reads bits ≤ d := by
  induction tree with
  | leaf => simp [ReadTree.reads]
  | probe i lo hi h₀ h₁ =>
    cases h : bits i <;> simp [ReadTree.reads, h, h₀, h₁]

/-- Expected number of addressed reads under the uniform context and query. -/
noncomputable def meanReads {X J S I : Type*} [Fintype X] [Fintype J] {d : ℕ}
    (encode : X → S) (read : X → I → Bool) (protocol : S → J → ReadTree I Bool d) : ℝ :=
  (∑ j, ∑ x, ((protocol (encode x) j).reads (read x) : ℝ)) /
    ((Fintype.card X : ℝ) * Fintype.card J)

private theorem sum_read_tails {a cap : ℕ} (h : a ≤ cap) :
    (∑ r ∈ Finset.range cap, if a ≤ r then (0 : ℝ) else 1) = a := by
  have he (r : ℕ) : (if a ≤ r then (0 : ℝ) else 1) = if r < a then 1 else 0 := by
    by_cases hr : a ≤ r <;> simp_all
  have hf : (Finset.range cap).filter (fun r => r < a) = Finset.range a := by
    ext r; simp; omega
  simp_rw [he]
  rw [Finset.sum_boole, hf, Finset.card_range]

/-- The layer-cake identity for any natural-valued cost on a finite product. -/
theorem finite_mean_eq_tail {X J : Type*} [Fintype X] [Nonempty X] [Fintype J] [Nonempty J]
    (len : X → J → ℕ) (cap : ℕ) (hcap : ∀ x j, len x j ≤ cap) :
    (∑ j, ∑ x, (len x j : ℝ)) / ((Fintype.card X : ℝ) * Fintype.card J) =
      ∑ r ∈ Finset.range cap, (1 - (∑ j, ∑ x, if len x j ≤ r then (1 : ℝ) else 0) /
        ((Fintype.card X : ℝ) * Fintype.card J)) := by
  let total : ℝ := (Fintype.card X : ℝ) * Fintype.card J
  have htotal : total ≠ 0 := by dsimp [total]; positivity
  have hone : (∑ _j : J, ∑ _x : X, (1 : ℝ)) / total = 1 := by
    simp [total, mul_comm, htotal]
  have htail (r : ℕ) : 1 - (∑ j, ∑ x, if len x j ≤ r then (1 : ℝ) else 0) / total =
      (∑ j, ∑ x, if len x j ≤ r then (0 : ℝ) else 1) / total := by
    conv_lhs => lhs; rw [← hone]
    rw [← sub_div]
    simp_rw [← Finset.sum_sub_distrib]
    congr 1
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun x _ => by split <;> norm_num
  have hlen (x : X) (j : J) : (len x j : ℝ) =
      ∑ r ∈ Finset.range cap, if len x j ≤ r then (0 : ℝ) else 1 :=
    (sum_read_tails (hcap x j)).symm
  change (∑ j, ∑ x, (len x j : ℝ)) / total =
    ∑ r ∈ Finset.range cap, (1 - (∑ j, ∑ x, if len x j ≤ r then (1 : ℝ) else 0) / total)
  simp_rw [hlen, htail, ← Finset.sum_div]
  congr 1
  simp_rw [Finset.sum_comm (s := (Finset.univ : Finset X)) (t := Finset.range cap)]
  rw [Finset.sum_comm]

/-- The expected read count is the sum over cutoffs of the fractions of
executions that have another read to make. -/
theorem meanReads_eq_tail {X J S I : Type*} [Fintype X] [Nonempty X]
    [Fintype J] [Nonempty J] {d cap : ℕ} (hcap : d ≤ cap)
    (encode : X → S) (read : X → I → Bool) (protocol : S → J → ReadTree I Bool d) :
    meanReads encode read protocol =
      ∑ r ∈ Finset.range cap, (1 - fastFraction encode read protocol r) :=
  finite_mean_eq_tail (fun x j => (protocol (encode x) j).reads (read x)) cap
    (fun x j => ((protocol (encode x) j).reads_le_budget (read x)).trans hcap)

end RigorousNN.Autoregressive.Evidence
