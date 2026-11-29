/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.TreeReLUCompiler
import QICLean.Analysis.Isometry.IsometricDomainExtension
import QICLean.Spectral.Eigenvalue.CompactSVD

/-!
# A canonical gauge for arbitrary binary tensor trees

Compact SVD at each vertex produces coisometric rows on the occupied child
bonds. Zero padding keeps the original uniform bond dimension. Orthonormal
rows on physical configurations transfer the wavefunction norm to the root
boundary, independently of the original coefficient magnitudes.
-/

namespace RigorousNN.Autoregressive.TreeTensor

open Matrix RigorousNN.FNN
open scoped BigOperators Matrix Kronecker Matrix.Norms.L2Operator
noncomputable section

private def padMatrix {r D : ℕ} (h : r ≤ D) : Matrix (Fin D) (Fin r) ℂ :=
  fun i j => if i = j.castLE h then 1 else 0

private lemma pad_isometry {r D : ℕ} (h : r ≤ D) :
    (padMatrix h)ᴴ * padMatrix h = 1 := by
  ext i j
  classical
  simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, padMatrix, mul_one, mul_zero,
    Finset.sum_ite_eq', Finset.mem_univ, ite_true, apply_ite, star_one, star_zero, Matrix.one_apply]
  simp [eq_comm, Fin.ext_iff]

private lemma starNorm {ι : Type*} [Fintype ι] (x : ι → ℂ) : bondNorm (star x) = bondNorm x := by
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  simp only [EuclideanSpace.norm_sq_eq, Pi.star_apply, norm_star]

private lemma row_coisometry {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq ι]
    (U : Matrix ι κ ℂ) (hU : U * Uᴴ = 1) (x : ι → ℂ) :
    bondNorm (x ᵥ* U) = bondNorm x := by
  rw [← starNorm (x ᵥ* U), Matrix.star_vecMul, ← starNorm x]
  exact Matrix.norm_toLp_mulVec_of_isometry Uᴴ (by rwa [conjTranspose_conjTranspose])
    (WithLp.toLp 2 (star x))

private lemma op_le_one_of_coiso {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq ι]
    [DecidableEq κ] {U : Matrix ι κ ℂ} (hU : U * Uᴴ = 1) : ‖U‖ ≤ 1 := by
  have h : ‖Uᴴ‖ ≤ 1 := l2_opNorm_le_one_of_conjTranspose_mul_self_eq_one (by simpa using hU)
  simpa only [l2_opNorm_conjTranspose] using h

private lemma norm_mulVec_le_one {ι κ : Type*} [Fintype ι] [Fintype κ]
    [DecidableEq κ] (M : Matrix ι κ ℂ) (hM : ‖M‖ ≤ 1) (x : κ → ℂ) :
    bondNorm (M *ᵥ x) ≤ bondNorm x := by
  classical
  apply (l2_opNorm_mulVec M (WithLp.toLp 2 x)).trans
  simpa [bondNorm] using mul_le_mul_of_nonneg_right hM (norm_nonneg (WithLp.toLp 2 x))

private lemma kron_iso {α β ι κ : Type*} [Fintype α] [Fintype β] [DecidableEq ι] [DecidableEq κ]
    {A : Matrix α ι ℂ} {B : Matrix β κ ℂ} (ha : Aᴴ * A = 1) (hb : Bᴴ * B = 1) :
    (A ⊗ₖ B)ᴴ * (A ⊗ₖ B) = 1 := by
  rw [conjTranspose_kronecker, ← mul_kronecker_mul, ha, hb, one_kronecker_one]

private lemma kron_coiso {α β ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq α] [DecidableEq β]
    {A : Matrix α ι ℂ} {B : Matrix β κ ℂ} (ha : A * Aᴴ = 1) (hb : B * Bᴴ = 1) :
    (A ⊗ₖ B) * (A ⊗ₖ B)ᴴ = 1 := by
  rw [conjTranspose_kronecker, ← mul_kronecker_mul, ha, hb, one_kronecker_one]

/-- The labeled binary topology, represented by erasing all bond coordinates. -/
def topology {n D : ℕ} {S : Finset (Fin n)} (t : TreeTensor n D S) : TreeTensor n 0 S :=
  match t with
  | .leaf i _ => .leaf i 0
  | .branch hd l r _ => .branch hd l.topology r.topology 0

/-- Orthonormal row frame on the active physical inputs of a subtree. The
left matrix converts frame coefficients back to the original features. -/
private structure Frame {n D : ℕ} {S : Finset (Fin n)} (t : TreeTensor n D S) where
  X : Type
  [instX : Fintype X]
  address : (Fin n → Fin 2) → X
  onto : Function.Surjective address
  localAddress : ∀ v w, (∀ i ∈ S, v i = w i) → address v = address w
  separates : ∀ v w, address v = address w → ∀ i ∈ S, v i = w i
  r : ℕ
  hr : r ≤ D
  M : Matrix (Fin D) (Fin r) ℂ
  U : Matrix (Fin r) X ℂ
  rowIso : U * Uᴴ = 1
  tree : TreeTensor n D S
  topology_eq : tree.topology = t.topology
  height_eq : tree.height = t.height
  stable : tree.Contractive
  original : ∀ v, t.features v = (M * U).col (address v)
  canonical : ∀ v, tree.features v = (padMatrix hr * U).col (address v)

attribute [local instance] Frame.instX

private lemma leafFrame {n D : ℕ} (i : Fin n) (A : Fin 2 → Fin D → ℂ) :
    Nonempty (Frame (leaf i A)) := by
  classical
  let F : Matrix (Fin D) (Fin 2) ℂ := fun a b => A b a
  let V := Classical.choice F.exists_compactSVD
  have hD : F.rank ≤ D := (Matrix.rank_le_card_height F).trans_eq (Fintype.card_fin _)
  let E := padMatrix hD
  let M := V.Vᴴ * V.diagonal
  let T := leaf i (fun b => (E * V.U).col b)
  refine ⟨{
    X := Fin 2
    instX := inferInstance
    address := fun v => v i
    onto := fun b => ⟨fun _ => b, rfl⟩
    localAddress := fun v w h => h i (by simp)
    separates := fun v w hv j hj => by simpa only [Finset.mem_singleton.mp hj] using hv
    r := F.rank
    hr := hD
    M := M
    U := V.U
    rowIso := V.U_mul_conjTranspose
    tree := T
    topology_eq := rfl
    height_eq := rfl
    stable := ?_
    original := ?_
    canonical := fun _ => rfl }⟩
  · intro b
    have hE : ‖E‖ ≤ 1 := l2_opNorm_le_one_of_conjTranspose_mul_self_eq_one (pad_isometry hD)
    have hV := op_le_one_of_coiso V.U_mul_conjTranspose
    have hs : ‖E * V.U‖ ≤ 1 := (l2_opNorm_mul ..).trans (by
      simpa using mul_le_mul hE hV (norm_nonneg _) zero_le_one)
    have hh := norm_mulVec_le_one (E * V.U) hs (Pi.single b 1)
    simpa [T, features, Matrix.col, Matrix.mulVec_single_one, bondNorm, PiLp.toLp_single,
      PiLp.norm_single] using hh
  · intro v
    change F.col (v i) = _
    rw [show M * V.U = F from V.factorization_diagonal.symm]

private lemma branchCol {n D : ℕ} {L R : Finset (Fin n)} (hd : Disjoint L R)
    (l : TreeTensor n D L) (r : TreeTensor n D R) (W : Matrix (Fin D) (Fin D × Fin D) ℂ)
    (v : Fin n → Fin 2) {X Y : Type*} (M : Matrix (Fin D) X ℂ) (N : Matrix (Fin D) Y ℂ)
    (x : X) (y : Y) (hl : l.features v = M.col x) (hr : r.features v = N.col y) :
    (branch hd l r (fun a b c => W a (b, c))).features v = (W * (M ⊗ₖ N)).col (x, y) := by
  change (fun a => ∑ b, ∑ c, W a (b, c) * l.features v b * r.features v c) = _
  rw [hl, hr]
  funext j
  simp only [Matrix.col_apply, Matrix.mul_apply, Fintype.sum_prod_type, Matrix.kronecker_apply,
    mul_assoc]

private lemma flatten_contract {D : ℕ} (C : Matrix (Fin D) (Fin D × Fin D) ℂ)
    (z : Fin D × Fin D → ℂ) : contractPairs (fun a b c => C a (b, c)) z = C *ᵥ z := by
  ext j : 1
  simp [contractPairs, Matrix.mulVec, dotProduct, Fintype.sum_prod_type]

private theorem branchFrame {n D : ℕ} {L R : Finset (Fin n)} (hd : Disjoint L R)
    {l : TreeTensor n D L} {r : TreeTensor n D R} (A : Fin D → Fin D → Fin D → ℂ)
    (f : Frame l) (g : Frame r) : Nonempty (Frame (branch hd l r A)) := by
  classical
  let W : Matrix (Fin D) (Fin D × Fin D) ℂ := fun a p => A a p.1 p.2
  let F := W * (f.M ⊗ₖ g.M)
  let V := Classical.choice F.exists_compactSVD
  have hD : F.rank ≤ D := (Matrix.rank_le_card_height F).trans_eq (Fintype.card_fin _)
  let E := padMatrix hD
  let K := padMatrix f.hr ⊗ₖ padMatrix g.hr
  have hK : Kᴴ * K = 1 := kron_iso (pad_isometry f.hr) (pad_isometry g.hr)
  let C := (E * V.U) * Kᴴ
  let M := V.Vᴴ * V.diagonal
  let U := V.U * (f.U ⊗ₖ g.U)
  let T := branch hd f.tree g.tree (fun a b c => C a (b, c))
  refine ⟨{
    X := f.X × g.X
    instX := inferInstance
    address := fun v => (f.address v, g.address v)
    onto := ?_
    localAddress := ?_
    separates := ?_
    r := F.rank
    hr := hD
    M := M
    U := U
    rowIso := ?_
    tree := T
    topology_eq := ?_
    height_eq := ?_
    stable := ?_
    original := ?_
    canonical := ?_ }⟩
  · rintro ⟨p, q⟩
    obtain ⟨vl, hl⟩ := f.onto p
    obtain ⟨vr, hr⟩ := g.onto q
    let w := fun i => if i ∈ L then vl i else vr i
    refine ⟨w, Prod.ext ((f.localAddress w vl (fun i hi => by simp [w, hi])).trans hl)
      ((g.localAddress w vr ?_).trans hr)⟩
    intro i hi
    have hnot : i ∉ L := fun hz => Finset.disjoint_left.mp hd hz hi
    simp [w, hnot]
  · intro v w h
    exact Prod.ext (f.localAddress v w fun i hi => h i (Finset.mem_union_left _ hi))
      (g.localAddress v w fun i hi => h i (Finset.mem_union_right _ hi))
  · intro v w h i hi
    rcases Finset.mem_union.mp hi with hi | hi
    · exact f.separates v w (congrArg Prod.fst h) i hi
    · exact g.separates v w (congrArg Prod.snd h) i hi
  · dsimp [U]
    rw [conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc (f.U ⊗ₖ g.U),
      kron_coiso f.rowIso g.rowIso, Matrix.one_mul, V.U_mul_conjTranspose]
  · simp only [T, topology, f.topology_eq, g.topology_eq]
  · simp only [T, height, f.height_eq, g.height_eq]
  · refine ⟨f.stable, g.stable, fun z => ?_⟩
    rw [flatten_contract]
    have hE : ‖E‖ ≤ 1 := l2_opNorm_le_one_of_conjTranspose_mul_self_eq_one (pad_isometry hD)
    have hV := op_le_one_of_coiso V.U_mul_conjTranspose
    have hK' : ‖Kᴴ‖ ≤ 1 := by
      rw [l2_opNorm_conjTranspose]
      exact l2_opNorm_le_one_of_conjTranspose_mul_self_eq_one hK
    have hEV : ‖E * V.U‖ ≤ 1 := (l2_opNorm_mul ..).trans (by
      simpa using mul_le_mul hE hV (norm_nonneg _) zero_le_one)
    exact norm_mulVec_le_one C ((l2_opNorm_mul ..).trans (by
      simpa using mul_le_mul hEV hK' (norm_nonneg _) zero_le_one)) z
  · intro v
    apply (branchCol hd l r W v _ _ _ _ (f.original v) (g.original v)).trans
    apply congrArg (fun K : Matrix (Fin D) (f.X × g.X) ℂ => K.col (f.address v, g.address v))
    rw [mul_kronecker_mul, ← Matrix.mul_assoc W]
    change F * _ = M * (V.U * _)
    rw [← Matrix.mul_assoc M, V.factorization_diagonal.symm]
  · intro v
    apply (branchCol hd f.tree g.tree C v _ _ _ _ (f.canonical v) (g.canonical v)).trans
    apply congrArg (fun K : Matrix (Fin D) (f.X × g.X) ℂ => K.col (f.address v, g.address v))
    rw [mul_kronecker_mul]
    change (E * V.U * Kᴴ) * (K * (f.U ⊗ₖ g.U)) = E * (V.U * (f.U ⊗ₖ g.U))
    rw [Matrix.mul_assoc (E * V.U), ← Matrix.mul_assoc Kᴴ, hK, Matrix.one_mul, Matrix.mul_assoc]

private theorem frame_exists {n D : ℕ} {S : Finset (Fin n)} (t : TreeTensor n D S) :
    Nonempty (Frame t) := by
  induction t with
  | leaf i A => exact leafFrame i A
  | branch hd l r A il ir => exact branchFrame hd A il.some ir.some

private theorem eval_col {n D r : ℕ} {S : Finset (Fin n)} (t : TreeTensor n D S) (b : Fin D → ℂ)
    {X : Type*} (x : X) (M : Matrix (Fin D) (Fin r) ℂ) (U : Matrix (Fin r) X ℂ)
    (v : Fin n → Fin 2) (h : t.features v = (M * U).col x) :
    t.eval b v = ((b ᵥ* M) ᵥ* U) x := by
  unfold eval
  rw [h, Matrix.vecMul_vecMul]
  rfl

/-- Every binary TTN has a Euclidean-contractive representative with its
original topology and bond dimension. The norm of the new root boundary is
exactly the norm of the physical state, even for a zero or rank-deficient
tree. -/
theorem exists_contractive_gauge {n D : ℕ} (t : TreeTensor n D Finset.univ) (b : Fin D → ℂ) :
    ∃ s : TreeTensor n D Finset.univ, ∃ c : Fin D → ℂ,
      s.Contractive ∧ s.topology = t.topology ∧ s.height = t.height ∧ s.eval c = t.eval b ∧
        bondNorm c = bondNorm (t.eval b) := by
  classical
  let f := (frame_exists t).some
  let E := padMatrix f.hr
  let w := b ᵥ* f.M
  let c := w ᵥ* Eᴴ
  have hE : Eᴴ * E = 1 := pad_isometry f.hr
  have hsize : bondNorm c = bondNorm w :=
    row_coisometry Eᴴ (by rwa [conjTranspose_conjTranspose]) w
  have hold (v : Fin n → Fin 2) : t.eval b v = (w ᵥ* f.U) (f.address v) :=
    eval_col t b _ _ _ v (f.original v)
  have hnew (v : Fin n → Fin 2) : f.tree.eval c v = (w ᵥ* f.U) (f.address v) := by
    rw [eval_col f.tree c _ _ _ v (f.canonical v)]
    change (((w ᵥ* Eᴴ) ᵥ* E) ᵥ* f.U) _ = _
    rw [show (w ᵥ* Eᴴ) ᵥ* E = w ᵥ* (Eᴴ * E) from Matrix.vecMul_vecMul .., hE, Matrix.vecMul_one]
  refine ⟨f.tree, c, f.stable, f.topology_eq, f.height_eq,
    funext (fun v => (hnew v).trans (hold v).symm), ?_⟩
  let e := Equiv.ofBijective f.address ⟨fun v w h => funext (fun j =>
    f.separates v w h j (Finset.mem_univ j)), f.onto⟩
  rw [hsize, ← row_coisometry f.U f.rowIso w]
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  simp only [EuclideanSpace.norm_sq_eq, hold]
  exact (e.sum_comp (fun j => ‖(w ᵥ* f.U) j‖^2)).symm

/-- Every binary TTN, with arbitrary complex entries, has a ReLU approximation
at the original tree height. Both the neuron budget and the relative-to-state-
norm coordinate error are independent of the original gauge. -/
theorem exists_relu_of_tree {n D N : ℕ} (hN : 1 ≤ N) (t : TreeTensor n D Finset.univ)
    (b : Fin D → ℂ) :
    ∃ F : IndexedMLP n 2 t.height,
      F.hiddenUnits ≤ 8 * (n - 1) * D ^ 2 * (N + 2) + 4 * D * (n - 1) ^ 2 ∧
      ∀ v, let out := F.eval relu (bitEmbed v)
           ‖(⟨out 0, out 1⟩ : ℂ) - t.eval b v‖ ≤
             bondNorm (t.eval b) * (64 * ((n - 1 : ℕ) : ℝ) * D / (N : ℝ)) := by
  obtain ⟨s, c, hs, _, hh, he, hn⟩ := exists_contractive_gauge t b
  have hcount : s.branchCount = n - 1 := by
    have h := s.branchCount_add_one
    simp only [Finset.card_univ, Fintype.card_fin] at h
    omega
  have hx := exists_relu_approx hN s hs c
  rw [hh, hcount, hn, he] at hx
  exact hx

/-- Every globally normalized finite-bond TTN has an ordinary ReLU
approximation of polynomial size at fixed site count, bond and inverse error.
The bound holds uniformly over tree shapes, coefficients and root gauges. -/
theorem exists_relu_unit_tree {n D : ℕ} (t : TreeTensor n D Finset.univ) (b : Fin D → ℂ)
    (hunit : bondNorm (t.eval b) = 1) (ε : ℝ) (hε : 0 < ε) :
    ∃ F : IndexedMLP n 2 t.height,
      F.hiddenUnits ≤ 8 * (n - 1) * D ^ 2 * (⌈64 * ((n - 1 : ℕ) : ℝ) * D / ε⌉₊ + 3)
        + 4 * D * (n - 1) ^ 2 ∧
      ∀ v, let out := F.eval relu (bitEmbed v)
           ‖(⟨out 0, out 1⟩ : ℂ) - t.eval b v‖ ≤ ε := by
  obtain ⟨s, c, hs, _, hh, he, hn⟩ := exists_contractive_gauge t b
  have h := s.branchCount_add_one
  simp only [Finset.card_univ, Fintype.card_fin] at h
  have hcount : s.branchCount = n - 1 := by omega
  have hx := exists_relu_uniform s hs c ε hε
  rw [hh, hn, hunit, one_mul, hcount, he] at hx
  exact hx


end
end RigorousNN.Autoregressive.TreeTensor
