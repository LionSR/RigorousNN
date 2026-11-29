/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TreeTensorNetwork

/-! # Row-space interpolation at the virtual edges of a tensor tree -/

namespace RigorousNN.Autoregressive

open RBM

/-- A selection of D rows with linear coefficient readouts that reconstruct
all rows of the original matrix. Padding uses zero coefficient readouts. -/
structure RowFrame {α β : Type*} (M : Matrix α β ℂ) (D : ℕ) where
  site : Fin D → α
  coord : Fin D → (β → ℂ) →ₗ[ℂ] ℂ
  reconstruct : ∀ a j, M a j = ∑ k, coord k (M.row a) * M (site k) j

theorem exists_rowFrame {α β : Type*} [Finite α] [Fintype β] [Nonempty α] (M : Matrix α β ℂ)
    {D : ℕ} (hr : M.rank ≤ D) : Nonempty (RowFrame M D) := by
  classical
  let _ := Fintype.ofFinite α
  let r := Module.finrank ℂ (Submodule.span ℂ (Set.range M.row))
  obtain ⟨b, hb, hs, hi⟩ := Submodule.exists_fun_fin_finrank_span_eq ℂ (Set.range M.row)
  choose rows hrows using hb
  let V := Submodule.span ℂ (Set.range b)
  let B := Module.Basis.span hi
  choose C hC using fun k : Fin r => (B.coord k).exists_extend
  have reconstruct (a : α) (j : β) : M a j = ∑ k, C k (M.row a) * M (rows k) j := by
    have ha : M.row a ∈ V := by
      rw [show V = Submodule.span ℂ (Set.range M.row) from hs]
      exact Submodule.subset_span (Set.mem_range_self a)
    let x : V := ⟨M.row a, ha⟩
    have hc (k : Fin r) : C k (M.row a) = B.repr x k :=
      LinearMap.congr_fun (hC k) x
    have hbj (k : Fin r) : b k j = M (rows k) j := congrFun (hrows k).symm j
    have he := congrArg (fun y : V => (y.val j)) (B.sum_repr x)
    simpa only [Submodule.coe_sum, Finset.sum_apply, Submodule.coe_smul_of_tower,
      Pi.smul_apply, smul_eq_mul, B, Module.Basis.coe_span_apply, hc, hbj, x,
      Matrix.row_apply] using he.symm
  have hr' : r ≤ D := by simpa [M.rank_eq_finrank_span_row, r] using hr
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hr'
  refine ⟨⟨Fin.append rows (fun _ : Fin d => Classical.arbitrary α),
    Fin.append C (fun _ : Fin d => 0), fun a j => ?_⟩⟩
  simpa only [Fin.sum_univ_add, Fin.append_left, Fin.append_right, LinearMap.zero_apply,
    zero_mul, Finset.sum_const_zero, add_zero] using reconstruct a j

namespace TreeTensor

variable {n D : ℕ} {S L R : Finset (Fin n)}

/-- Replace the spins in the cluster and keep the rest of the physical configuration. -/
def fill (S : Finset (Fin n)) (x : ↥S → Fin 2) (v : Fin n → Fin 2) (i : Fin n) : Fin 2 :=
  if h : i ∈ S then x ⟨i, h⟩ else v i

/-- The residual function on complementary configurations for given inside spins. -/
def residual (S : Finset (Fin n)) (ψ : (Fin n → Fin 2) → ℂ) (v : Fin n → Fin 2) :
    (↥Sᶜ → Fin 2) → ℂ := (bipartitionMatrix S ψ).row (fun i => v i.val)

private theorem residual_congr (S : Finset (Fin n)) (ψ : (Fin n → Fin 2) → ℂ)
    {v w : Fin n → Fin 2} (h : ∀ i ∈ S, v i = w i) : residual S ψ v = residual S ψ w := by
  apply congrArg (bipartitionMatrix S ψ).row
  funext i
  exact h i i.property

theorem expand_frame {ψ : (Fin n → Fin 2) → ℂ} (I : RowFrame (bipartitionMatrix S ψ) D)
    (v : Fin n → Fin 2) : ψ v = ∑ a, I.coord a (residual S ψ v) * ψ (fill S (I.site a) v) := by
  have h := I.reconstruct (fun i => v i.val) (fun i => v i.val)
  have hv : joinConfig S (fun i => v i.val) (fun i => v i.val) = v := by
    funext i
    simp [joinConfig]
  have hh (x : ↥S → Fin 2) :
      joinConfig S x (fun i => v i.val) = fill S x v := by
    funext i
    rfl
  simpa only [bipartitionMatrix, hv, hh, residual] using h

/-- Child row frames give the merged residual by a bilinear contraction. -/
theorem residual_union {ψ : (Fin n → Fin 2) → ℂ} (hd : Disjoint L R)
    (I : RowFrame (bipartitionMatrix L ψ) D) (J : RowFrame (bipartitionMatrix R ψ) D)
    (v : Fin n → Fin 2) :
    residual (L ∪ R) ψ v = ∑ b, ∑ c, (I.coord b (residual L ψ v) * J.coord c (residual R ψ v)) •
      residual (L ∪ R) ψ (fill R (J.site c) (fill L (I.site b) 0)) := by
  classical
  funext y
  let z := joinConfig (L ∪ R) (fun i => v i.val) y
  have hz (i : Fin n) (hi : i ∈ L ∪ R) : z i = v i := by simp [z, joinConfig, hi]
  have hL := residual_congr L ψ (v := z) (w := v) fun i hi => hz i (Finset.mem_union_left _ hi)
  have hR (b : Fin D) : residual R ψ (fill L (I.site b) z) = residual R ψ v := by
    apply residual_congr
    intro i hi
    have hn : i ∉ L := fun hil => Finset.disjoint_left.mp hd hil hi
    simp [fill, hn, hz i (Finset.mem_union_right _ hi)]
  have hcross (b c : Fin D) : ψ (fill R (J.site c) (fill L (I.site b) z)) =
      residual (L ∪ R) ψ (fill R (J.site c) (fill L (I.site b) 0)) y := by
    change ψ _ = ψ _
    apply congrArg ψ
    funext i
    by_cases hl : i ∈ L <;> by_cases hr : i ∈ R <;> simp [fill, z, joinConfig, hl, hr]
  change ψ z = _
  rw [expand_frame I z]
  simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, hL]
  apply Finset.sum_congr rfl
  intro b _
  rw [expand_frame J (fill L (I.site b) z), Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro c _
  rw [hR b, hcross b c, mul_assoc]

end TreeTensor
end RigorousNN.Autoregressive
