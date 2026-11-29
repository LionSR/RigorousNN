/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.BalancedGraphCuts
import RigorousNN.Autoregressive.GraphApproximation
import RigorousNN.Autoregressive.RectangularRankTail

/-!
# A graph state with high rank across every cut with two large sides

Each such cut contains a prescribed square of distinct undirected edges.
A single assignment to the edge slots makes all these squares high rank.
Taking the side-size threshold to be one third of the vertices supplies a
single witness for balanced edges of arbitrary binary tensor trees.
-/

namespace RigorousNN.Autoregressive

open RigorousNN.RBM

private abbrev LargeCut (n s : ℕ) :=
  {S : Finset (Fin n) // s ≤ S.card ∧ s ≤ Sᶜ.card}

private noncomputable def selectSites {n s : ℕ} (S : Finset (Fin n)) (hs : s ≤ S.card) :
    Fin s ↪ S :=
  Classical.choice (Function.Embedding.nonempty_iff_card_le.mpr (by simpa using hs))

private def selectedEdgeSlots {n a b : ℕ} (S : Finset (Fin n))
    (rows : Fin a ↪ ↥Sᶜ) (cols : Fin b ↪ ↥S) : (Fin a × Fin b) ↪ Fin n × Fin n where
  toFun ij := edgeSlot (rows ij.1) (cols ij.2)
  inj' := by
    rintro ⟨i, j⟩ ⟨k, l⟩ h
    rcases edgeSlot_eq h with ⟨hi, hj⟩ | ⟨hi, _⟩
    · exact Prod.ext (rows.injective (Subtype.ext hi)) (cols.injective (Subtype.ext hj))
    · exact False.elim ((Finset.mem_compl.mp (rows i).property) (hi ▸ (cols l).property))

private noncomputable def squareEdgeSlots {n s : ℕ} (S : LargeCut n s) :
    (Fin s × Fin s) ↪ Fin n × Fin n :=
  selectedEdgeSlots S.val (selectSites S.valᶜ S.property.2) (selectSites S.val S.property.1)

/-- One graph has binary crossing rank greater than `r` simultaneously across
all cuts with both sides of size at least `s`. The strict numerical hypothesis
covers all at most `2 ^ n` cuts. -/
theorem exists_graph_large_cuts {n s r : ℕ} (hr : r ≤ s) (h : n + 2 < (s - r) ^ 2) :
    ∃ Q : Fin n → Fin n → ZMod 2, ∀ S : Finset (Fin n),
      s ≤ S.card → s ≤ Sᶜ.card → r < (crossingAdjacency Q S).rank := by
  classical
  have hc : Fintype.card (LargeCut n s) ≤ 2 ^ n := by
    simpa using Fintype.card_subtype_le (fun S : Finset (Fin n) => s ≤ S.card ∧ s ≤ Sᶜ.card)
  have hcount : 4 * Fintype.card (LargeCut n s) < 2 ^ ((s - r) ^ 2) := by
    calc
      _ ≤ 4 * 2 ^ n := Nat.mul_le_mul_left _ hc
      _ = 2 ^ (n + 2) := by rw [pow_add]; ring
      _ < _ := Nat.pow_lt_pow_right (by decide) h
  obtain ⟨f, hf⟩ := exists_binary_robust_blocks_of_frame (Nat.sub_le s r) squareEdgeSlots hcount
  rw [Nat.sub_sub_self hr] at hf
  refine ⟨edgePhase f, fun S hS hSc => ?_⟩
  let c : LargeCut n s := ⟨S, hS, hSc⟩
  have hm : cutBlock (squareEdgeSlots c) f = (crossingAdjacency (edgePhase f) S).submatrix
      (selectSites Sᶜ hSc) (selectSites S hS) := by
    ext i j
    symm
    apply crossingAdjacency_apply_of_symmetric
    intro a b
    exact congrArg f (edgeSlot_comm a b)
  have hrank := hf c
  rw [hm] at hrank
  exact hrank.trans_le (Matrix.rank_submatrix_le _ _ _)

/-- On `6m` qubits, the same graph has crossing rank greater than `r` at every
cut between one third and two thirds of the sites. -/
theorem exists_graph_third_cuts {m r : ℕ} (hr : r ≤ 2 * m) (h : 6 * m + 2 < (2 * m - r) ^ 2) :
    ∃ Q : Fin (6 * m) → Fin (6 * m) → ZMod 2, ∀ S : Finset (Fin (6 * m)),
      2 * m ≤ S.card → 2 * m ≤ Sᶜ.card → r < (crossingAdjacency Q S).rank :=
  exists_graph_large_cuts hr h

/-- Both graph-state attention realizations have squared error at least
`1 - D / 2 ^ (r + 1)` against a candidate of rank at most `D` on even one of the
specified cuts. The candidate and the cut may both depend on the graph. -/
theorem exists_graph_third_cuts_error {m r : ℕ}
    (hr : r ≤ 2 * m) (h : 6 * m + 2 < (2 * m - r) ^ 2) :
    ∃ Q : Fin (6 * m) → Fin (6 * m) → ZMod 2, ∀ S : Finset (Fin (6 * m)),
      2 * m ≤ S.card → 2 * m ≤ Sᶜ.card → ∀ D : ℕ, ∀ ψ : (Fin (6 * m) → Fin 2) → ℂ,
        (bipartitionMatrix S ψ).rank ≤ D →
          (1 - (D : ℝ) / 2 ^ (r + 1) ≤ ∑ v, ‖(quadraticPhaseTransformer Q).eval v - ψ v‖ ^ 2) ∧
          (1 - (D : ℝ) / 2 ^ (r + 1) ≤
            ∑ v, ‖(quadraticPhaseLinearTransformer Q).eval v - ψ v‖ ^ 2) := by
  obtain ⟨Q, hQ⟩ := exists_graph_third_cuts hr h
  refine ⟨Q, fun S hS hSc D ψ hψ => ?_⟩
  have hden : (2 : ℝ) ^ (r + 1) ≤ 2 ^ (crossingAdjacency Q S).rank :=
    pow_le_pow_right₀ (by norm_num) (hQ S hS hSc)
  have hdiv := div_le_div_of_nonneg_left (show (0 : ℝ) ≤ D by positivity) (by positivity) hden
  exact ⟨(sub_le_sub_left hdiv 1).trans (quadraticPhaseTransformer_cut_error_ge Q S ψ hψ),
    (sub_le_sub_left hdiv 1).trans (quadraticPhaseLinearTransformer_cut_error_ge Q S ψ hψ)⟩

/-- A rectangular counting argument retains all cross-edges. The smaller-side
deficiency threshold is `s-r`, while the larger side supplies a second factor
`n-s-r` in the exponent. -/
theorem exists_graph_large_cuts_rect {n s r : ℕ} (hr : r ≤ s)
    (h : n + 2 < (s - r) * (n - s - r)) :
    ∃ Q : Fin n → Fin n → ZMod 2, ∀ S : Finset (Fin n),
      s ≤ S.card → s ≤ Sᶜ.card → r < (crossingAdjacency Q S).rank := by
  classical
  let U := Fin n × Fin n
  let bad (S : LargeCut n s) := (Finset.univ : Finset (U → ZMod 2)).filter
    fun f => (crossingAdjacency (edgePhase f) S.val).rank ≤ r
  have hsmall (S : LargeCut n s) : (bad S).card * 2 ^ (n + 1) ≤ 2 ^ Fintype.card U := by
    let rows := selectSites S.valᶜ (le_refl _)
    let cols := selectSites S.val (le_refl _)
    let pos := selectedEdgeSlots S.val rows cols
    let a := S.valᶜ.card
    let b := S.val.card
    have hbad (f : ↥(bad S)) : (rectBlock pos f.val).rank ≤ r := by
      have he : rectBlock pos f.val =
          (crossingAdjacency (edgePhase f.val) S.val).submatrix rows cols := by
        ext i j
        symm
        apply crossingAdjacency_apply_of_symmetric
        intro v w
        exact congrArg f.val (edgeSlot_comm v w)
      exact he ▸ (Matrix.rank_submatrix_le _ _ _).trans (Finset.mem_filter.mp f.property).2
    have hcard : (bad S).card ≤ Nat.card {f : U → ZMod 2 // (rectBlock pos f).rank ≤ r} := by
      simpa only [Nat.card_eq_fintype_card, Fintype.card_coe] using
        (Nat.card_le_card_of_injective (fun f : ↥(bad S) =>
          (⟨f.val, hbad f⟩ : {g : U → ZMod 2 // (rectBlock pos g).rank ≤ r}))
          (fun _ _ he => Subtype.ext (congrArg
            (fun x : {g : U → ZMod 2 // (rectBlock pos g).rank ≤ r} => x.val) he)))
    have ha : s ≤ a := S.property.2
    have hb : s ≤ b := S.property.1
    have hab : a + b = n := by
      change S.valᶜ.card + S.val.card = n
      simp
    have hexp : n + 3 ≤ (a - r) * (b - r) := by
      have he : (a - r) * (b - r) = (s - r) * (n - s - r) + (a - s) * (b - s) := by
        obtain ⟨t, ht⟩ := Nat.exists_eq_add_of_le hr
        obtain ⟨x, hx⟩ := Nat.exists_eq_add_of_le ha
        obtain ⟨y, hy⟩ := Nat.exists_eq_add_of_le hb
        have h₁ : a - r = t + x := by omega
        have h₂ : b - r = t + y := by omega
        have h₃ : n - s - r = t + x + y := by omega
        have h₄ : s - r = t := by omega
        have h₅ : a - s = x := by omega
        have h₆ : b - s = y := by omega
        rw [h₁, h₂, h₃, h₄, h₅, h₆]
        ring
      omega
    apply Nat.le_of_mul_le_mul_right (c := 4) _ (by decide)
    calc
      _ = (bad S).card * 2 ^ (n + 3) := by rw [show n + 3 = n + 1 + 2 by omega, pow_add]; ring
      _ ≤ (bad S).card * 2 ^ ((a - r) * (b - r)) :=
        Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) hexp)
      _ ≤ _ := (Nat.mul_le_mul_right _ hcard).trans
        (binary_rectBlock_lowRank_count pos (hr.trans ha) (hr.trans hb))
      _ = _ := Nat.mul_comm _ _
  have hcodes : Fintype.card (LargeCut n s) ≤ 2 ^ n := by
    simpa using Fintype.card_subtype_le (fun S : Finset (Fin n) => s ≤ S.card ∧ s ≤ Sᶜ.card)
  have hcount : (Finset.univ.biUnion bad).card < (Finset.univ : Finset (U → ZMod 2)).card := by
    have hs : (Finset.univ.biUnion bad).card * 2 ^ (n + 1) ≤ 2 ^ n * 2 ^ Fintype.card U := by
      calc
        _ ≤ (∑ S, (bad S).card) * 2 ^ (n + 1) := Nat.mul_le_mul_right _ Finset.card_biUnion_le
        _ = ∑ S, (bad S).card * 2 ^ (n + 1) := Finset.sum_mul _ _ _
        _ ≤ ∑ _S : LargeCut n s, 2 ^ Fintype.card U :=
          Finset.sum_le_sum fun S _ => hsmall S
        _ ≤ _ := by simpa using Nat.mul_le_mul_right (2 ^ Fintype.card U) hcodes
    simp only [Finset.card_univ, Fintype.card_fun, ZMod.card]
    by_contra! hge
    have hineq := (Nat.mul_le_mul_right (2 ^ (n + 1)) hge).trans hs
    have hpos : 0 < 2 ^ Fintype.card U := Nat.pow_pos (by decide)
    exact (Nat.pow_lt_pow_right (by decide : 1 < 2) (Nat.lt_succ_self n)).not_ge
      (Nat.le_of_mul_le_mul_right
        (by simpa only [Nat.mul_comm (2 ^ Fintype.card U)] using hineq) hpos)
  obtain ⟨f, _, hf⟩ := Finset.exists_mem_notMem_of_card_lt_card hcount
  refine ⟨edgePhase f, fun S hS hSc => ?_⟩
  by_contra! hbad
  exact hf (Finset.mem_biUnion.mpr ⟨⟨S,hS,hSc⟩, Finset.mem_univ _, Finset.mem_filter.mpr
    ⟨Finset.mem_univ _, hbad⟩⟩)

/-- A single graph on `6m` qubits has cut rank at least `2m-2` whenever
both sides contain at least `2m` vertices. At the smallest permitted side
the information-theoretic upper bound is `2m`. -/
theorem exists_graph_third_cuts_near_maximal {m : ℕ} (hm : 2 ≤ m) :
    ∃ Q : Fin (6 * m) → Fin (6 * m) → ZMod 2, ∀ S : Finset (Fin (6 * m)),
      2 * m ≤ S.card → 2 * m ≤ Sᶜ.card → 2 * m - 2 ≤ (crossingAdjacency Q S).rank := by
  have hr : 2 * m - 3 ≤ 2 * m := Nat.sub_le _ _
  have he : 6 * m + 2 < (2 * m - (2 * m - 3)) * (6 * m - 2 * m - (2 * m - 3)) := by
    rw [show 2 * m - (2 * m - 3) = 3 by omega,
      show 6 * m - 2 * m - (2 * m - 3) = 2 * m + 3 by omega]
    omega
  obtain ⟨Q, hQ⟩ := exists_graph_large_cuts_rect hr he
  refine ⟨Q, fun S hS hSc => ?_⟩
  have := hQ S hS hSc
  omega

end RigorousNN.Autoregressive
