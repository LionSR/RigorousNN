/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Data.Nat.Log
import TNLean.PEPS.Tensor.SquareLattice.Basic
import RigorousNN.DBM.TensorNetworks

/-!
# Square-Lattice PEPS to Deep Boltzmann Machines

This file connects the native square-lattice PEPS approximation framework of
`TNLean.PEPS.Tensor.SquareLattice.Basic` (`HasPEPSApproximation`,
`PolynomialPEPSApproximation`, `pepsVector`, `IsSquareGroundState`) to the
general graph-PEPS DBM representation `RigorousNN.DBM.peps_to_dbm`.

## Main definitions

* `RigorousNN.DBM.squareVertexEquiv` — order-preserving row-major bijection
  `SquareLatticeVertex L L ≃ Fin (L * L)`.
* `RigorousNN.DBM.squareFinGraph` — the open `L × L` square-lattice graph
  transported to `Fin (L * L)`.
* `RigorousNN.DBM.squareGraphIso`, `RigorousNN.DBM.squareEdgeEquiv` — the
  canonical graph isomorphism and edge bijection between `squareLatticeGraph L L`
  and `squareFinGraph L`.
* `RigorousNN.DBM.transportSquarePEPS` — native transport of a square-lattice
  qubit PEPS tensor to `squareFinGraph L` preserving bond dimensions and exact
  state coefficients.
* `RigorousNN.DBM.dbmSquareVector` — Euclidean state vector on
  `Config (Qudits (SquareLatticeVertex L L) 2)` defined by a `DeepBM (L * L)`.
* `RigorousNN.DBM.HasDBMApproximation` — polynomial-size two-hidden-layer DBM
  approximation of a normalized square-lattice qubit state up to global phase.

## Main results

* `RigorousNN.DBM.squareFinGraph_degree_le_four`,
  `RigorousNN.DBM.squareFinGraph_card_edges_le` — combinatorial bounds `Δ ≤ 4`
  and `|E| ≤ 2 L²` for `squareFinGraph L`.
* `RigorousNN.DBM.stateCoeff_transportSquarePEPS` — exact invariance of PEPS
  amplitudes under `transportSquarePEPS`.
* `RigorousNN.DBM.squareLatticePEPS_to_dbm` — exact realization of any native
  square-lattice qubit PEPS with bond dimensions `≤ D` (`1 ≤ D`) by a
  two-hidden-layer DBM with `m₁ ≤ 8 L² (2^(⌈log₂ D⌉))⁴ ≤ 128 L² D⁴` hidden
  units and `m₂ ≤ 2 L² ⌈log₂ D⌉ + L²` deep units.
* `RigorousNN.DBM.hasDBMApproximation_of_hasPEPSApproximation` — converts any
  `HasPEPSApproximation C c L 2 Ω` into `HasDBMApproximation C c L Ω`.
* `RigorousNN.DBM.polynomialDBMApproximation_of_polynomialPEPSApproximation`,
  `RigorousNN.DBM.isSquareGroundState_hasDBMApproximation` — converts uniform
  `PolynomialPEPSApproximation` into uniform polynomial-size DBM approximation
  of unique gapped square-lattice qubit ground states.
-/

open scoped BigOperators Matrix.Norms.L2Operator

namespace RigorousNN
namespace DBM

open ManyBody (Config Qudits SquareLatticeVertex squareLatticeGraph Edge
  SquareInteraction IsGapped groundSpace)
open TNLean.PEPS
open TNLean.PEPS.Approximation

/-! ### Part 1: Order-Preserving Vertex Bijection and Graph Combinatorics -/

/-- Order-preserving row-major bijection between vertices of the `L × L` square
lattice and `Fin (L * L)`. -/
def squareVertexEquiv (L : ℕ) : SquareLatticeVertex L L ≃ Fin (L * L) :=
  finProdFinEquiv

/-- `squareVertexEquiv` strictly preserves the lexicographic order on
`SquareLatticeVertex L L`. -/
theorem squareVertexEquiv_lt_iff (L : ℕ) (v w : SquareLatticeVertex L L) :
    toLex v < toLex w ↔ squareVertexEquiv L v < squareVertexEquiv L w := by
  rcases v with ⟨x₁, y₁⟩
  rcases w with ⟨x₂, y₂⟩
  change toLex (x₁, y₁) < toLex (x₂, y₂) ↔ y₁.val + L * x₁.val < y₂.val + L * x₂.val
  rw [Prod.Lex.toLex_lt_toLex]
  simp only [Fin.lt_def, Fin.ext_iff]
  constructor
  · rintro (hx | ⟨hx, hy⟩)
    · have hmul : L * (x₁.val + 1) ≤ L * x₂.val := Nat.mul_le_mul_left L hx
      have hy₁ : y₁.val < L := y₁.isLt
      have hmul' : L * x₁.val + L ≤ L * x₂.val := by
        simpa [Nat.mul_add] using hmul
      omega
    · rw [hx]
      omega
  · intro hlt
    rcases lt_trichotomy x₁.val x₂.val with hx | hx | hx
    · exact Or.inl hx
    · exact Or.inr ⟨hx, by rw [hx] at hlt; omega⟩
    · have hmul : L * (x₂.val + 1) ≤ L * x₁.val := Nat.mul_le_mul_left L hx
      have hy₂ : y₂.val < L := y₂.isLt
      have hmul' : L * x₂.val + L ≤ L * x₁.val := by
        simpa [Nat.mul_add] using hmul
      omega

/-- The open `L × L` square-lattice graph transported to `Fin (L * L)` along
`squareVertexEquiv L`. -/
def squareFinGraph (L : ℕ) : SimpleGraph (Fin (L * L)) where
  Adj a b := (squareLatticeGraph L L).Adj
    ((squareVertexEquiv L).symm a) ((squareVertexEquiv L).symm b)
  symm := ⟨fun _ _ h => (squareLatticeGraph L L).symm.symm _ _ h⟩
  loopless := ⟨fun _ h => (squareLatticeGraph L L).loopless.irrefl _ h⟩

instance instDecidableRelSquareFinGraphAdj (L : ℕ) :
    DecidableRel (squareFinGraph L).Adj := by
  intro a b
  change Decidable ((squareLatticeGraph L L).Adj
    ((squareVertexEquiv L).symm a) ((squareVertexEquiv L).symm b))
  infer_instance

/-- Canonical graph isomorphism `squareLatticeGraph L L ≃g squareFinGraph L`. -/
def squareGraphIso (L : ℕ) : squareLatticeGraph L L ≃g squareFinGraph L where
  toEquiv := squareVertexEquiv L
  map_rel_iff' := by
    intro v w
    change (squareLatticeGraph L L).Adj
      ((squareVertexEquiv L).symm (squareVertexEquiv L v))
      ((squareVertexEquiv L).symm (squareVertexEquiv L w)) ↔
      (squareLatticeGraph L L).Adj v w
    simp

/-- Canonical bijection between oriented edges of `squareLatticeGraph L L` and
`squareFinGraph L`. -/
def squareEdgeEquiv (L : ℕ) :
    Edge (squareLatticeGraph L L) ≃ Edge (squareFinGraph L) :=
  Edge.equiv (squareGraphIso L)

private lemma squareLatticeGraph_degree_le_four (L : ℕ) (v : SquareLatticeVertex L L) :
    Fintype.card (IncidentEdge (squareLatticeGraph L L) v) ≤ 4 := by
  classical
  let dir : IncidentEdge (squareLatticeGraph L L) v → Fin 4 := fun ie =>
    if ManyBody.IsHorizontalSquareLatticeEdge ie.1 then
      if ie.1.1.1 = v then 0 else 1
    else
      if ie.1.1.1 = v then 2 else 3
  have hinj : Function.Injective dir := by
    intro ie₁ ie₂ hdir
    apply Subtype.ext
    apply Subtype.ext
    by_cases hh₁ : ManyBody.IsHorizontalSquareLatticeEdge ie₁.1 <;>
      by_cases hv₁ : ie₁.1.1.1 = v <;>
      by_cases hh₂ : ManyBody.IsHorizontalSquareLatticeEdge ie₂.1 <;>
      by_cases hv₂ : ie₂.1.1.1 = v <;>
      simp only [dir, hh₁, hh₂, hv₁, hv₂, ↓reduceIte] at hdir
    · have hc₁ := ManyBody.horizontalSquareLatticeEdge_coords ie₁.1 hh₁
      have hc₂ := ManyBody.horizontalSquareLatticeEdge_coords ie₂.1 hh₂
      have hfst : ie₁.1.1.1 = ie₂.1.1.1 := hv₁.trans hv₂.symm
      refine Prod.ext hfst (Prod.ext (Fin.ext ?_) ?_)
      · have hx : ie₁.1.1.1.1.1 = ie₂.1.1.1.1.1 := congrArg (fun p => p.1.1) hfst
        omega
      · exact hc₁.1.symm.trans ((congrArg Prod.snd hfst).trans hc₂.1)
    · exact absurd hdir (by decide)
    · exact absurd hdir (by decide)
    · exact absurd hdir (by decide)
    · exact absurd hdir (by decide)
    · have hr₁ : ie₁.1.1.2 = v := ie₁.2.resolve_left hv₁
      have hr₂ : ie₂.1.1.2 = v := ie₂.2.resolve_left hv₂
      have hc₁ := ManyBody.horizontalSquareLatticeEdge_coords ie₁.1 hh₁
      have hc₂ := ManyBody.horizontalSquareLatticeEdge_coords ie₂.1 hh₂
      have hsnd : ie₁.1.1.2 = ie₂.1.1.2 := hr₁.trans hr₂.symm
      refine Prod.ext (Prod.ext (Fin.ext ?_) ?_) hsnd
      · have hx : ie₁.1.1.2.1.1 = ie₂.1.1.2.1.1 := congrArg (fun p => p.1.1) hsnd
        omega
      · exact hc₁.1.trans ((congrArg Prod.snd hsnd).trans hc₂.1.symm)
    · exact absurd hdir (by decide)
    · exact absurd hdir (by decide)
    · exact absurd hdir (by decide)
    · exact absurd hdir (by decide)
    · have hvEdge₁ : ManyBody.IsVerticalSquareLatticeEdge ie₁.1 :=
        (ManyBody.squareLatticeEdge_horizontal_or_vertical ie₁.1).resolve_left hh₁
      have hvEdge₂ : ManyBody.IsVerticalSquareLatticeEdge ie₂.1 :=
        (ManyBody.squareLatticeEdge_horizontal_or_vertical ie₂.1).resolve_left hh₂
      have hc₁ := ManyBody.verticalSquareLatticeEdge_coords ie₁.1 hvEdge₁
      have hc₂ := ManyBody.verticalSquareLatticeEdge_coords ie₂.1 hvEdge₂
      have hfst : ie₁.1.1.1 = ie₂.1.1.1 := hv₁.trans hv₂.symm
      refine Prod.ext hfst (Prod.ext ?_ (Fin.ext ?_))
      · exact hc₁.1.symm.trans ((congrArg Prod.fst hfst).trans hc₂.1)
      · have hy : ie₁.1.1.1.2.1 = ie₂.1.1.1.2.1 := congrArg (fun p => p.2.1) hfst
        omega
    · exact absurd hdir (by decide)
    · exact absurd hdir (by decide)
    · exact absurd hdir (by decide)
    · exact absurd hdir (by decide)
    · have hr₁ : ie₁.1.1.2 = v := ie₁.2.resolve_left hv₁
      have hr₂ : ie₂.1.1.2 = v := ie₂.2.resolve_left hv₂
      have hvEdge₁ : ManyBody.IsVerticalSquareLatticeEdge ie₁.1 :=
        (ManyBody.squareLatticeEdge_horizontal_or_vertical ie₁.1).resolve_left hh₁
      have hvEdge₂ : ManyBody.IsVerticalSquareLatticeEdge ie₂.1 :=
        (ManyBody.squareLatticeEdge_horizontal_or_vertical ie₂.1).resolve_left hh₂
      have hc₁ := ManyBody.verticalSquareLatticeEdge_coords ie₁.1 hvEdge₁
      have hc₂ := ManyBody.verticalSquareLatticeEdge_coords ie₂.1 hvEdge₂
      have hsnd : ie₁.1.1.2 = ie₂.1.1.2 := hr₁.trans hr₂.symm
      refine Prod.ext (Prod.ext ?_ (Fin.ext ?_)) hsnd
      · exact hc₁.1.trans ((congrArg Prod.fst hsnd).trans hc₂.1.symm)
      · have hy : ie₁.1.1.2.2.1 = ie₂.1.1.2.2.1 := congrArg (fun p => p.2.1) hsnd
        omega
  simpa using Fintype.card_le_of_injective dir hinj

/-- Every vertex of `squareFinGraph L` has degree at most `4`. -/
theorem squareFinGraph_degree_le_four (L : ℕ) (v : Fin (L * L)) :
    Fintype.card (IncidentEdge (squareFinGraph L) v) ≤ 4 := by
  rw [Fintype.card_congr (IncidentEdge.equiv (squareGraphIso L).symm v)]
  exact squareLatticeGraph_degree_le_four L _

private lemma squareLatticeGraph_card_edges_le (L : ℕ) :
    Fintype.card (Edge (squareLatticeGraph L L)) ≤ 2 * (L * L) := by
  classical
  let enc : Edge (squareLatticeGraph L L) → SquareLatticeVertex L L × Fin 2 := fun e =>
    (e.1.1, if ManyBody.IsHorizontalSquareLatticeEdge e then 0 else 1)
  have hinj : Function.Injective enc := by
    intro e₁ e₂ henc
    rcases Prod.mk.inj henc with ⟨hfst, hsnd⟩
    apply Subtype.ext
    refine Prod.ext hfst ?_
    by_cases hh₁ : ManyBody.IsHorizontalSquareLatticeEdge e₁ <;>
      by_cases hh₂ : ManyBody.IsHorizontalSquareLatticeEdge e₂ <;>
      simp only [hh₁, hh₂, ↓reduceIte] at hsnd
    · have hc₁ := ManyBody.horizontalSquareLatticeEdge_coords e₁ hh₁
      have hc₂ := ManyBody.horizontalSquareLatticeEdge_coords e₂ hh₂
      refine Prod.ext (Fin.ext ?_) ?_
      · have hx : e₁.1.1.1.1 = e₂.1.1.1.1 := congrArg (fun p => p.1.1) hfst
        omega
      · exact hc₁.1.symm.trans ((congrArg Prod.snd hfst).trans hc₂.1)
    · exact absurd hsnd (by decide)
    · exact absurd hsnd (by decide)
    · have hv₁ : ManyBody.IsVerticalSquareLatticeEdge e₁ :=
        (ManyBody.squareLatticeEdge_horizontal_or_vertical e₁).resolve_left hh₁
      have hv₂ : ManyBody.IsVerticalSquareLatticeEdge e₂ :=
        (ManyBody.squareLatticeEdge_horizontal_or_vertical e₂).resolve_left hh₂
      have hc₁ := ManyBody.verticalSquareLatticeEdge_coords e₁ hv₁
      have hc₂ := ManyBody.verticalSquareLatticeEdge_coords e₂ hv₂
      refine Prod.ext ?_ (Fin.ext ?_)
      · exact hc₁.1.symm.trans ((congrArg Prod.fst hfst).trans hc₂.1)
      · have hy : e₁.1.1.2.1 = e₂.1.1.2.1 := congrArg (fun p => p.2.1) hfst
        omega
  calc
    Fintype.card (Edge (squareLatticeGraph L L))
        ≤ Fintype.card (SquareLatticeVertex L L × Fin 2) := Fintype.card_le_of_injective enc hinj
    _ = 2 * (L * L) := by simp [Fintype.card_prod]; ring

/-- The `L × L` square-lattice graph on `Fin (L * L)` has at most `2 * (L * L)`
oriented edges. -/
theorem squareFinGraph_card_edges_le (L : ℕ) :
    Fintype.card (Edge (squareFinGraph L)) ≤ 2 * (L * L) := by
  rw [Fintype.card_congr (squareEdgeEquiv L).symm]
  exact squareLatticeGraph_card_edges_le L

/-! ### Part 2: Transporting Square-Lattice PEPS Tensors -/

private lemma fin_dep_val_congr {α : Type*} {d : α → ℕ} (f : (x : α) → Fin (d x))
    {a b : α} (h : a = b) : (f a).val = (f b).val := by
  subst h
  rfl

/-- Transport a native qubit PEPS tensor from `squareLatticeGraph L L` to
`squareFinGraph L` along `squareGraphIso L`, preserving bond dimensions and
exact contracted amplitudes. -/
def transportSquarePEPS (L : ℕ) (A : TNLean.PEPS.Tensor (squareLatticeGraph L L) 2) :
    TNLean.PEPS.Tensor (squareFinGraph L) 2 where
  bondDim e' := A.bondDim ((squareEdgeEquiv L).symm e')
  component w η' s :=
    A.component ((squareGraphIso L).symm w)
      (fun ie => Fin.cast
        (congrArg A.bondDim (Edge.map_symm_map (squareGraphIso L) ie.1))
        (η' (IncidentEdge.toSymm (squareGraphIso L) w ie)))
      s

/-- `transportSquarePEPS` preserves bond dimensions along `squareEdgeEquiv L`. -/
@[simp] theorem transportSquarePEPS_bondDim (L : ℕ)
    (A : TNLean.PEPS.Tensor (squareLatticeGraph L L) 2)
    (e : Edge (squareFinGraph L)) :
    (transportSquarePEPS L A).bondDim e = A.bondDim ((squareEdgeEquiv L).symm e) :=
  rfl

/-- `transportSquarePEPS` preserves PEPS state coefficients identically. -/
theorem stateCoeff_transportSquarePEPS (L : ℕ)
    (A : TNLean.PEPS.Tensor (squareLatticeGraph L L) 2)
    (σ : Fin (L * L) → Fin 2) :
    stateCoeff (transportSquarePEPS L A) σ =
      stateCoeff A (fun v => σ (squareVertexEquiv L v)) := by
  unfold stateCoeff
  let φ := squareGraphIso L
  let eVC : VirtualConfig (transportSquarePEPS L A) ≃ VirtualConfig A :=
    { toFun := fun η' e =>
        Fin.cast (congrArg A.bondDim (Edge.map_symm_map φ e)) (η' (Edge.map φ e))
      invFun := fun η e' => η (Edge.map φ.symm e')
      left_inv := fun η' => by
        funext e'
        apply Fin.ext
        change (η' (Edge.map φ (Edge.map φ.symm e'))).val = (η' e').val
        exact fin_dep_val_congr η' (Edge.map_map_symm φ e')
      right_inv := fun η => by
        funext e
        apply Fin.ext
        change (η (Edge.map φ.symm (Edge.map φ e))).val = (η e).val
        exact fin_dep_val_congr η (Edge.map_symm_map φ e) }
  refine Fintype.sum_equiv eVC _ _ fun η' => ?_
  rw [← Fintype.prod_equiv φ.toEquiv.symm _ _ (fun _ => rfl)]
  refine Finset.prod_congr rfl fun w _ => ?_
  dsimp only [transportSquarePEPS, φ]
  have hσ : σ w = σ (squareVertexEquiv L ((squareGraphIso L).symm w)) :=
    congrArg σ ((squareVertexEquiv L).apply_symm_apply w).symm
  rw [hσ]
  rfl

/-! ### Part 3: Exact Square-Lattice PEPS to Two-Hidden-Layer DBM -/

private lemma pow_clog_two_le_two_mul {D : ℕ} (hD : 1 ≤ D) :
    2 ^ Nat.clog 2 D ≤ 2 * D := by
  rcases h : Nat.clog 2 D with _ | k
  · simp
    omega
  · have hlt : 2 ^ k < D := by
      by_contra hge
      push Not at hge
      have hle : Nat.clog 2 D ≤ k :=
        (Nat.clog_le_iff_le_pow (by norm_num : 1 < 2)).mpr hge
      omega
    rw [pow_succ]
    omega

/-- Exact two-hidden-layer DBM realization of any native qubit PEPS on the
`L × L` open square lattice with bond dimensions bounded by `D ≥ 1`. -/
theorem squareLatticePEPS_to_dbm {L D : ℕ} (hD : 1 ≤ D)
    (A : TNLean.PEPS.Tensor (squareLatticeGraph L L) 2)
    (hbond : ∀ e : Edge (squareLatticeGraph L L), A.bondDim e ≤ D) :
    ∃ (m₁ m₂ : ℕ) (dbm : DeepBM (L * L) m₁ m₂),
      m₁ ≤ 8 * (L * L) * (2 ^ Nat.clog 2 D) ^ 4 ∧
      m₁ ≤ 128 * (L * L) * D ^ 4 ∧
      m₂ ≤ 2 * (L * L) * Nat.clog 2 D + L * L ∧
      ∀ σ : Config (Qudits (SquareLatticeVertex L L) 2),
        dbm.eval (fun i => σ ((squareVertexEquiv L).symm i)) = stateCoeff A σ := by
  let k : ℕ := Nat.clog 2 D
  have hDk : D ≤ 2 ^ k := Nat.le_pow_clog (by norm_num : 1 < 2) D
  have hbond' : ∀ e : Edge (squareFinGraph L), (transportSquarePEPS L A).bondDim e ≤ 2 ^ k :=
    fun e => (hbond ((squareEdgeEquiv L).symm e)).trans hDk
  rcases peps_to_dbm (k := k) (dMax := 4) (squareFinGraph L) (transportSquarePEPS L A)
    hbond' (squareFinGraph_degree_le_four L) with ⟨m₁, dbm, hm₁, hdbm⟩
  refine ⟨m₁, Fintype.card (Edge (squareFinGraph L)) * k + L * L, dbm, hm₁, ?_, ?_, ?_⟩
  · have h2k : 2 ^ k ≤ 2 * D := pow_clog_two_le_two_mul hD
    have hpow4 : (2 ^ k) ^ 4 ≤ 16 * D ^ 4 := by
      calc
        (2 ^ k) ^ 4 ≤ (2 * D) ^ 4 := Nat.pow_le_pow_left h2k 4
        _ = 16 * D ^ 4 := by ring
    calc
      m₁ ≤ 8 * (L * L) * (2 ^ k) ^ 4 := hm₁
      _ ≤ 8 * (L * L) * (16 * D ^ 4) := Nat.mul_le_mul_left _ hpow4
      _ = 128 * (L * L) * D ^ 4 := by ring
  · exact Nat.add_le_add_right (Nat.mul_le_mul_right k (squareFinGraph_card_edges_le L)) (L * L)
  · intro σ
    rw [hdbm, stateCoeff_transportSquarePEPS]
    refine congrArg (stateCoeff A) ?_
    funext v
    exact congrArg σ ((squareVertexEquiv L).symm_apply_apply v)

/-! ### Part 4: Polynomial-Size DBM Approximation of Gapped Ground States -/

/-- The Euclidean state vector on `Config (Qudits (SquareLatticeVertex L L) 2)`
defined by evaluating a `DeepBM (L * L)` along `squareVertexEquiv L`. -/
noncomputable def dbmSquareVector {L m₁ m₂ : ℕ} (dbm : DeepBM (L * L) m₁ m₂) :
    EuclideanSpace ℂ (Config (Qudits (SquareLatticeVertex L L) 2)) :=
  (EuclideanSpace.equiv _ ℂ).symm
    (fun σ => dbm.eval (fun i => σ ((squareVertexEquiv L).symm i)))

/-- A nonzero two-hidden-layer DBM on the `L × L` square lattice with
polynomial hidden/deep neuron counts matching a bond dimension `≤ C L^c` and
normalized global error at most `L⁻¹`, up to a global phase. -/
def HasDBMApproximation (C c : ℝ) (L : ℕ)
    (Ω : EuclideanSpace ℂ (Config (Qudits (SquareLatticeVertex L L) 2))) : Prop :=
  ∃ (m₁ m₂ : ℕ) (dbm : DeepBM (L * L) m₁ m₂),
    (m₁ : ℝ) ≤ 128 * (L : ℝ) ^ 2 * (C * (L : ℝ) ^ c + 1) ^ 4 ∧
    m₂ ≤ 2 * (L * L) * Nat.clog 2 ⌈C * (L : ℝ) ^ c⌉₊ + L * L ∧
    dbmSquareVector dbm ≠ 0 ∧
    ∃ θ : ℝ,
      ‖((‖dbmSquareVector dbm‖⁻¹ : ℝ) : ℂ) • dbmSquareVector dbm -
        Complex.exp ((θ : ℂ) * Complex.I) • Ω‖ ≤ (L : ℝ)⁻¹

/-- Every native square-lattice qubit PEPS approximation yields a
two-hidden-layer DBM approximation with identical normalized state vector and
polynomial neuron counts. -/
theorem hasDBMApproximation_of_hasPEPSApproximation {C c : ℝ} (hC : 0 < C) (_hc : 0 < c)
    {L : ℕ} (hL : 2 ≤ L)
    {Ω : EuclideanSpace ℂ (Config (Qudits (SquareLatticeVertex L L) 2))}
    (hPEPS : HasPEPSApproximation C c L 2 Ω) :
    HasDBMApproximation C c L Ω := by
  obtain ⟨A, _hpos, hbondR, hne, θ, herr⟩ := hPEPS
  have hLpos : (0 : ℝ) < (L : ℝ) := by
    exact_mod_cast (by omega : 0 < L)
  have hCLpos : 0 < C * (L : ℝ) ^ c := mul_pos hC (Real.rpow_pos_of_pos hLpos c)
  let D : ℕ := ⌈C * (L : ℝ) ^ c⌉₊
  have hDpos : 1 ≤ D := Nat.ceil_pos.mpr hCLpos
  have hbond : ∀ e : Edge (squareLatticeGraph L L), A.bondDim e ≤ D := fun e => by
    exact_mod_cast (hbondR e).trans (Nat.le_ceil _)
  obtain ⟨m₁, m₂, dbm, _hm₁_clog, hm₁, hm₂, heval⟩ :=
    squareLatticePEPS_to_dbm hDpos A hbond
  have hvec : dbmSquareVector dbm = pepsVector A := by
    unfold dbmSquareVector pepsVector
    congr 1
    funext σ
    exact heval σ
  have hDle : (D : ℝ) ≤ C * (L : ℝ) ^ c + 1 :=
    (Nat.ceil_lt_add_one hCLpos.le).le
  have hm₁R : (m₁ : ℝ) ≤ 128 * (L : ℝ) ^ 2 * (C * (L : ℝ) ^ c + 1) ^ 4 := by
    have hm₁' : (m₁ : ℝ) ≤ 128 * (L : ℝ) ^ 2 * (D : ℝ) ^ 4 := by
      have hcast : (m₁ : ℝ) ≤ ((128 * (L * L) * D ^ 4 : ℕ) : ℝ) := by
        exact_mod_cast hm₁
      push_cast at hcast
      linarith [show (128 : ℝ) * ((L : ℝ) * (L : ℝ)) * (D : ℝ) ^ 4 =
        128 * (L : ℝ) ^ 2 * (D : ℝ) ^ 4 by ring]
    have hpow : (D : ℝ) ^ 4 ≤ (C * (L : ℝ) ^ c + 1) ^ 4 :=
      pow_le_pow_left₀ (Nat.cast_nonneg D) hDle 4
    calc
      (m₁ : ℝ) ≤ 128 * (L : ℝ) ^ 2 * (D : ℝ) ^ 4 := hm₁'
      _ ≤ 128 * (L : ℝ) ^ 2 * (C * (L : ℝ) ^ c + 1) ^ 4 :=
        mul_le_mul_of_nonneg_left hpow (by positivity)
  refine ⟨m₁, m₂, dbm, hm₁R, hm₂, ?_, θ, ?_⟩
  · rwa [hvec]
  · rwa [hvec]

/-- Every `HasDBMApproximation C c L Ω` of a unit state `Ω` achieves quantum state fidelity at
least `1 - (L : ℝ)⁻¹ ^ 2` with the DBM state vector. -/
theorem HasDBMApproximation.fidelity_ge {C c : ℝ} {L : ℕ}
    {Ω : EuclideanSpace ℂ (Config (Qudits (SquareLatticeVertex L L) 2))}
    (hΩ : ‖Ω‖ = 1) (h : HasDBMApproximation C c L Ω) :
    ∃ (m₁ m₂ : ℕ) (dbm : DeepBM (L * L) m₁ m₂),
      (m₁ : ℝ) ≤ 128 * (L : ℝ) ^ 2 * (C * (L : ℝ) ^ c + 1) ^ 4 ∧
      m₂ ≤ 2 * (L * L) * Nat.clog 2 ⌈C * (L : ℝ) ^ c⌉₊ + L * L ∧
      dbmSquareVector dbm ≠ 0 ∧
      1 - (L : ℝ)⁻¹ ^ 2 ≤
        ‖@inner ℂ _ _ Ω (dbmSquareVector dbm)‖ ^ 2 / ‖dbmSquareVector dbm‖ ^ 2 := by
  obtain ⟨m₁, m₂, dbm, hm₁, hm₂, hne, θ, hdist⟩ := h
  refine ⟨m₁, m₂, dbm, hm₁, hm₂, hne, ?_⟩
  let u : EuclideanSpace ℂ (Config (Qudits (SquareLatticeVertex L L) 2)) :=
    ((‖dbmSquareVector dbm‖⁻¹ : ℝ) : ℂ) • dbmSquareVector dbm
  have hpos : 0 < ‖dbmSquareVector dbm‖ := norm_pos_iff.mpr hne
  have hu : ‖u‖ = 1 := by
    rw [norm_smul, Complex.norm_real, Real.norm_of_nonneg (inv_nonneg.mpr hpos.le),
      inv_mul_cancel₀ hpos.ne']
  have hphase : ‖Complex.exp ((θ : ℂ) * Complex.I)‖ = 1 := by simp [mul_comm]
  have hfid_eq :
      ‖@inner ℂ _ _ Ω (dbmSquareVector dbm)‖ ^ 2 / ‖dbmSquareVector dbm‖ ^ 2 =
        ‖@inner ℂ _ _ Ω u‖ ^ 2 := by
    dsimp only [u]
    rw [inner_smul_right, norm_mul, mul_pow, Complex.norm_real,
      Real.norm_of_nonneg (inv_nonneg.mpr hpos.le), inv_pow, div_eq_inv_mul]
  rw [hfid_eq]
  by_cases hL2 : 2 ≤ (L : ℝ)⁻¹ ^ 2
  · nlinarith [sq_nonneg ‖@inner ℂ _ _ Ω u‖]
  · push Not at hL2
    have hsq : ‖u - Complex.exp ((θ : ℂ) * Complex.I) • Ω‖ ^ 2 ≤ (L : ℝ)⁻¹ ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) hdist 2
    rw [@norm_sub_sq ℂ _ _ _ _ u (Complex.exp ((θ : ℂ) * Complex.I) • Ω),
      hu, norm_smul, hphase, hΩ, one_mul] at hsq
    have hre_le :
        RCLike.re (@inner ℂ _ _ u (Complex.exp ((θ : ℂ) * Complex.I) • Ω)) ≤
          ‖@inner ℂ _ _ Ω u‖ := by
      calc RCLike.re (@inner ℂ _ _ u (Complex.exp ((θ : ℂ) * Complex.I) • Ω))
          ≤ ‖@inner ℂ _ _ u (Complex.exp ((θ : ℂ) * Complex.I) • Ω)‖ := Complex.re_le_norm _
        _ = ‖@inner ℂ _ _ (Complex.exp ((θ : ℂ) * Complex.I) • Ω) u‖ := by
            rw [← inner_conj_symm, RCLike.norm_conj]
        _ = ‖@inner ℂ _ _ Ω u‖ := by
            rw [inner_smul_left, norm_mul, RCLike.norm_conj, hphase, one_mul]
    have h1 : 1 - (L : ℝ)⁻¹ ^ 2 / 2 ≤ ‖@inner ℂ _ _ Ω u‖ := by linarith
    have hnonneg : 0 ≤ 1 - (L : ℝ)⁻¹ ^ 2 / 2 := by linarith
    nlinarith [sq_nonneg ((L : ℝ)⁻¹ ^ 2 / 2)]

/-- Uniform polynomial-size DBM approximation of unique gapped ground states of
open square-lattice nearest-neighbor qubit Hamiltonians, deduced directly from
`PolynomialPEPSApproximation`. -/
theorem polynomialDBMApproximation_of_polynomialPEPSApproximation
    (hPEPS : PolynomialPEPSApproximation) :
    ∀ J Δ : ℝ, 0 < J → 0 < Δ →
      ∃ C c : ℝ, 0 < C ∧ 0 < c ∧
        ∀ L : ℕ, 2 ≤ L → ∀ h : SquareInteraction L 2, h.hamiltonian.IsHermitian →
          (∀ i, ‖h.term i‖ ≤ J) →
          ∀ E₀ : ℝ, ∀ Ω : EuclideanSpace ℂ (Config (Qudits (SquareLatticeVertex L L) 2)),
            ‖Ω‖ = 1 → IsGapped h.hamiltonian E₀ Δ →
            groundSpace h.hamiltonian E₀ = Submodule.span ℂ {Ω} →
            HasDBMApproximation C c L Ω := by
  intro J Δ hJ hΔ
  obtain ⟨C, c, hC, hc, hbound⟩ := hPEPS 2 (le_refl 2) J Δ hJ hΔ
  exact ⟨C, c, hC, hc, fun L hL h hHerm hterm E₀ Ω hΩ hgap hgs =>
    hasDBMApproximation_of_hasPEPSApproximation hC hc hL
      (hbound L hL h hHerm hterm E₀ Ω hΩ hgap hgs)⟩

/-- Corollary phrased directly via `IsSquareGroundState`: under
`PolynomialPEPSApproximation`, every `IsSquareGroundState 2 J Δ L Ω` (`L ≥ 2`)
admits a uniform polynomial-size two-hidden-layer DBM approximation. -/
theorem isSquareGroundState_hasDBMApproximation
    (hPEPS : PolynomialPEPSApproximation) {J Δ : ℝ} (hJ : 0 < J) (hΔ : 0 < Δ) :
    ∃ C c : ℝ, 0 < C ∧ 0 < c ∧
      ∀ L : ℕ, 2 ≤ L →
        ∀ Ω : EuclideanSpace ℂ (Config (Qudits (SquareLatticeVertex L L) 2)),
          IsSquareGroundState 2 J Δ L Ω → HasDBMApproximation C c L Ω := by
  obtain ⟨C, c, hC, hc, hbound⟩ :=
    polynomialDBMApproximation_of_polynomialPEPSApproximation hPEPS J Δ hJ hΔ
  refine ⟨C, c, hC, hc, fun L hL Ω hΩ => ?_⟩
  obtain ⟨h, hHerm, hterm, E₀, hnorm, hgap, hgs⟩ := hΩ
  exact hbound L hL h hHerm hterm E₀ Ω hnorm hgap hgs

end DBM
end RigorousNN
