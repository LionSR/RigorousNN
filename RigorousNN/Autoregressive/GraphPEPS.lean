/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.Transformer
import RigorousNN.DBM.TensorNetworks

/-!
# Bond-two PEPS for quadratic graph states

Each simple edge has one virtual bit. Its higher endpoint constrains that bit
to equal its physical qubit. Its lower endpoint applies the controlled phase
between its own physical bit and this virtual copy. Hence precisely one virtual
configuration contributes to each physical amplitude.
-/

namespace RigorousNN.Autoregressive.GraphPEPS

open TNLean.PEPS ManyBody Finset

variable {n : ℕ} (G : SimpleGraph (Fin n)) [DecidableRel G.Adj]
  (Q : Fin n → Fin n → ZMod 2)

/-- A local copy constraint for the higher endpoints, followed by the product
of phases for edges leaving the current vertex toward larger vertices. -/
noncomputable abbrev tensor : Tensor G 2 where
  bondDim _ := 2
  component v η x := if ∀ ie : IncidentEdge G v, ie.val.val.2 = v → η ie = x then
    Complex.invSqrtTwo * ∏ j : Fin n,
      if hj : v < j ∧ G.Adj v j then
        let e : Edge G := ⟨(v,j),hj⟩
        (-1 : ℂ) ^ ((Q v j).val * (x : ℕ) * (η ⟨e,Or.inl rfl⟩ : ℕ))
      else 1
    else 0

@[simp] theorem bond_dimension (e : Edge G) : (tensor G Q).bondDim e = 2 := rfl

/-- For each physical input, all copy constraints hold for its canonical
virtual assignment: the physical bit of the higher endpoint of each edge. -/
private def copyConfig (x : Fin n → Fin 2) : Edge G → Fin 2 :=
  fun e => x e.val.2

/-- Closed contraction formula for an arbitrary sparse support containing all
of the upper-triangular nonzero entries of `Q`. -/
theorem stateCoeff_eq
    (hsupp : ∀ i j, i < j → ¬ G.Adj i j → Q i j = 0) (x : Fin n → Fin 2) :
    stateCoeff (tensor G Q) x = (quadraticPhaseTransformer Q).eval x := by
  classical
  rw [stateCoeff, sum_eq_single (copyConfig G x)]
  · rw [quadraticPhaseTransformer_eval]
    have hc (v : Fin n) :
        (tensor G Q).component v (fun ie => copyConfig G x ie.val) (x v) =
          Complex.invSqrtTwo * ∏ j : Fin n with v < j,
            (-1 : ℂ) ^ ((Q v j).val * (x v : ℕ) * (x j : ℕ)) := by
      have hcopy (ie : IncidentEdge G v) (hv : ie.val.val.2 = v) :
          copyConfig G x ie.val = x v := by simp [copyConfig, hv]
      dsimp only [tensor]
      rw [ite_eq_left hcopy]
      apply congrArg (Complex.invSqrtTwo * ·)
      rw [prod_filter]
      apply prod_congr rfl
      intro j _
      by_cases hlt : v < j
      · by_cases ha : G.Adj v j
        · simp [hlt, ha, copyConfig]
        · simp [hlt, ha, hsupp v j hlt ha]
      · simp [hlt]
    calc
      _ = ∏ v : Fin n, (Complex.invSqrtTwo * ∏ j : Fin n with v < j,
            (-1 : ℂ) ^ ((Q v j).val * (x v : ℕ) * (x j : ℕ))) :=
        prod_congr rfl fun v _ => hc v
      _ = _ := by rw [prod_mul_distrib]; simp
  · intro η _ hη
    obtain ⟨e,he⟩ := Function.ne_iff.mp hη
    apply prod_eq_zero (mem_univ e.val.2)
    have hbad : ¬ ∀ ie : IncidentEdge G e.val.2, ie.val.val.2 = e.val.2 → η ie.val = x e.val.2 :=
      fun h => he (h ⟨e,Or.inr rfl⟩ rfl)
    dsimp only [tensor]
    split
    · contradiction
    · rfl
  · simp

/-- Exact bond-two PEPS on the given physical graph, at equal normalization
to the autoregressive graph-state transformer. -/
theorem exact_on_graph (hsupp : ∀ i j, i < j → ¬ G.Adj i j → Q i j = 0) :
    ∃ A : Tensor G 2, (∀ e, A.bondDim e = 2) ∧
      ∀ x, stateCoeff A x = (quadraticPhaseTransformer Q).eval x :=
  ⟨tensor G Q, bond_dimension G Q, stateCoeff_eq G Q hsupp⟩

/-- The undirected support of the upper triangle in the phase table. -/
def supportGraph (Q : Fin n → Fin n → ZMod 2) : SimpleGraph (Fin n) where
  Adj i j := (i < j ∧ Q i j ≠ 0) ∨ (j < i ∧ Q j i ≠ 0)
  symm := ⟨fun _ _ => Or.symm⟩
  loopless := ⟨fun i => by simp⟩

instance supportGraph_decidableAdj (Q : Fin n → Fin n → ZMod 2) :
    DecidableRel (supportGraph Q).Adj := fun i j =>
      inferInstanceAs (Decidable ((i < j ∧ Q i j ≠ 0) ∨ (j < i ∧ Q j i ≠ 0)))

/-- In particular every table has an exact PEPS on precisely its nonzero
upper-triangle interactions. Isolated vertices require no virtual legs. -/
theorem exact_on_support :
    ∃ A : Tensor (supportGraph Q) 2, (∀ e, A.bondDim e = 2) ∧
      ∀ x, stateCoeff A x = (quadraticPhaseTransformer Q).eval x := by
  apply exact_on_graph
  intro i j hij hbad
  by_contra hn
  exact hbad (Or.inl ⟨hij,hn⟩)

/-- Contracting the local factors through the existing PEPS compiler produces
the same graph-state amplitudes in a two-hidden-layer deep Boltzmann machine. -/
theorem dbm_on_graph {dMax : ℕ}
    (hsupp : ∀ i j, i < j → ¬ G.Adj i j → Q i j = 0)
    (hdeg : ∀ v, Fintype.card (IncidentEdge G v) ≤ dMax) :
    ∃ (m : ℕ) (dbm : DBM.DeepBM n m (Fintype.card (Edge G) + n)),
      m ≤ 8 * n * 2 ^ dMax ∧ ∀ x, dbm.eval x = (quadraticPhaseTransformer Q).eval x := by
  have h := DBM.peps_to_dbm (k := 1) G (tensor G Q) (fun _ => by simp) hdeg
  obtain ⟨m,dbm,hb,hd⟩ := h
  rw [← Nat.mul_one (Fintype.card (Edge G))]
  exact ⟨m,dbm,by simpa using hb,fun x => (hd x).trans (stateCoeff_eq G Q hsupp x)⟩

end RigorousNN.Autoregressive.GraphPEPS
