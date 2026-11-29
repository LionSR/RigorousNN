/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Evidence.AdaptiveRead
import RigorousNN.Autoregressive.Evidence.FourierBound

/-!
# Post-query evidence budgets

A finite prefill state is available for free at query time. Further information
arrives only through point reads of a fixed binary table. The table may be
precomputed from the context. Addresses can depend on the state, the question,
and earlier replies. The target bit is the parity of the selected context bits.
-/


namespace RigorousNN.Autoregressive.Evidence

open scoped BigOperators
open RigorousNN.Autoregressive.Attention

/-- Use each original context bit as one addressable cell. -/
def rawBit {n : ℕ} (x : WalshIndex n) (i : Fin n) : Bool := decide (x i ≠ 0)

/-- A question arrives after the summary and evidence table have been fixed. -/
def predict {X S I J O : Type*} {r : ℕ} (encode : X → S) (cells : X → I → Bool)
    (decode : S → J → ReadTree I O r) (x : X) (j : J) : O :=
  (decode (encode x) j).run (cells x)

/-- Uniform accuracy for an arbitrary finite summary and an arbitrary fixed table.
The query can choose from all binary parities of the context. -/
theorem adaptive_parity_bound {n r : ℕ} {S I : Type*} [Fintype S] [Fintype I]
    (encode : WalshIndex n → S) (cells : WalshIndex n → I → Bool)
    (decode : S → WalshIndex n → ReadTree I Bool r) :
    agreement parity (predict encode cells decode) ≤ 1 / 2 +
      Real.sqrt (((Fintype.card S * binaryVolume (Fintype.card I) r : ℕ) : ℝ) / 2 ^ n) / 2 := by
  apply parity_agreement_le
  exact summary_probe_rank_le encode cells decode (fun b => (sign b : ℂ))

/-- Accuracy at least p forces an explicit product of free states and read supports. -/
theorem resources_of_accuracy {n r : ℕ} {S I : Type*} [Fintype S] [Fintype I]
    (encode : WalshIndex n → S) (cells : WalshIndex n → I → Bool)
    (decode : S → WalshIndex n → ReadTree I Bool r) (p : ℝ) (hp : 1 / 2 ≤ p)
    (hacc : p ≤ agreement parity (predict encode cells decode)) :
    (2 * p - 1) ^ 2 * (2 : ℝ) ^ n ≤ Fintype.card S * binaryVolume (Fintype.card I) r := by
  have h := hacc.trans (adaptive_parity_bound encode cells decode)
  let D : ℝ := (Fintype.card S : ℝ) * binaryVolume (Fintype.card I) r
  have hD : 0 ≤ D := by dsimp [D]; positivity
  have hle : 2 * p - 1 ≤ Real.sqrt (D / 2 ^ n) := by
    simp only [Nat.cast_mul] at h
    dsimp [D]
    linarith
  have hs := pow_le_pow_left₀ (show 0 ≤ 2 * p - 1 by linarith) hle 2
  rw [Real.sq_sqrt (by positivity)] at hs
  exact (le_div_iff₀ (by positivity : (0 : ℝ) < 2 ^ n)).mp hs

/-- Exact answers to every late parity need enough combined state and read capacity. -/
theorem exact_parity_states {n r : ℕ} {S I : Type*} [Fintype S] [Fintype I]
    (encode : WalshIndex n → S) (cells : WalshIndex n → I → Bool)
    (decode : S → WalshIndex n → ReadTree I Bool r)
    (hc : ∀ x q, predict encode cells decode x q = parity x q) :
    2 ^ n ≤ Fintype.card S * binaryVolume (Fintype.card I) r := by
  have ha : agreement parity (predict encode cells decode) = 1 := by
    simp [agreement, weightedAgreement, hc, WalshIndex]
  have hr := resources_of_accuracy encode cells decode 1 (by norm_num) ha.ge
  norm_num at hr
  exact_mod_cast hr

/-- With one raw binary read, all masks require at least a fraction 1/(n+1)
of the full context state count. -/
theorem one_read_state_bound {n : ℕ} {S : Type*} [Fintype S]
    (encode : WalshIndex n → S) (decode : S → WalshIndex n → ReadTree (Fin n) Bool 1)
    (hc : ∀ x q, predict encode rawBit decode x q = parity x q) :
    2 ^ n ≤ Fintype.card S * (n + 1) := by
  simpa [binaryVolume, Finset.sum_range_succ, Nat.add_comm] using
    exact_parity_states encode rawBit decode hc

/-- Bijections of public query labels preserve a uniform post-query workload.
In particular, any fixed sequence of permutation pointers may relabel the
terminal facts before a question is asked. -/
theorem relabelled_parity_bound {n r : ℕ} {S I : Type*} [Fintype S] [Fintype I]
    (walk : Equiv.Perm (WalshIndex n)) (encode : WalshIndex n → S)
    (cells : WalshIndex n → I → Bool) (decode : S → WalshIndex n → ReadTree I Bool r) :
    agreement (fun x q => parity x (walk q)) (predict encode cells decode) ≤ 1 / 2 +
      Real.sqrt (((Fintype.card S * binaryVolume (Fintype.card I) r : ℕ) : ℝ) / 2 ^ n) / 2 := by
  let translated := fun s q => decode s (walk.symm q)
  have heq : agreement (fun x q => parity x (walk q)) (predict encode cells decode) =
      agreement parity (predict encode cells translated) := by
    let mass := (Fintype.card (WalshIndex n) : ℝ)⁻¹
    let f := fun q : WalshIndex n => ∑ x : WalshIndex n,
      mass * mass * (if parity x q = predict encode cells translated x q then (1 : ℝ) else 0)
    calc
      _ = ∑ q, f (walk q) := by
        unfold agreement weightedAgreement
        apply Finset.sum_congr rfl
        intro q _
        dsimp only [f]
        apply Finset.sum_congr rfl
        intro x _
        by_cases he : parity x (walk q) = (decode (encode x) q).run (cells x) <;>
          simp [mass, translated, predict, he]
      _ = ∑ q, f q := Equiv.sum_comp walk f
      _ = _ := rfl
  rw [heq]
  exact adaptive_parity_bound encode cells translated

/-- Public graphs and shared random coins may choose the encoder, page contents,
query relabelling, and adaptive algorithm independently of the two random vectors. -/
theorem public_mixture_bound {n r : ℕ} {S I G : Type*}
    [Fintype S] [Fintype I] [Fintype G] (weight : G → ℝ)
    (hpos : ∀ g, 0 ≤ weight g) (hone : ∑ g, weight g = 1)
    (walk : G → Equiv.Perm (WalshIndex n)) (encode : G → WalshIndex n → S)
    (cells : G → WalshIndex n → I → Bool)
    (decode : G → S → WalshIndex n → ReadTree I Bool r) :
    (∑ g, weight g * agreement (fun x q => parity x (walk g q))
      (predict (encode g) (cells g) (decode g))) ≤ 1 / 2 +
      Real.sqrt (((Fintype.card S * binaryVolume (Fintype.card I) r : ℕ) : ℝ) / 2 ^ n) / 2 := by
  have h := Finset.sum_le_sum (s := Finset.univ) fun g _ =>
    mul_le_mul_of_nonneg_left (relabelled_parity_bound (walk g) (encode g) (cells g) (decode g))
      (hpos g)
  simpa only [← Finset.sum_mul, hone, one_mul] using h

/-- The same read budget covers a whole vector of independently requested
parities. The event scored is correctness of all coordinates. -/
theorem adaptive_batch_bound {n k r : ℕ} {S I : Type*} [Fintype S] [Fintype I]
    (encode : WalshIndex n → S) (cells : WalshIndex n → I → Bool)
    (decode : S → ((Fin n × Fin k) → ZMod 2) → ReadTree I (WalshIndex k) r) :
    agreement parityBatch (predict encode cells decode) ≤ ((2 : ℝ) ^ k)⁻¹ +
      (1 - ((2 : ℝ) ^ k)⁻¹) *
        Real.sqrt (((Fintype.card S * binaryVolume (Fintype.card I) r : ℕ) : ℝ) / 2 ^ n) := by
  apply parityBatch_agreement_le
  intro a _
  exact summary_probe_rank_le encode cells decode (fun y => (sign (parity y a) : ℂ))

end RigorousNN.Autoregressive.Evidence
