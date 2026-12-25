/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import RigorousNN.RBM.UAT

/-!
# Universal approximation by deep belief networks

A deep belief network is an RBM on its two top layers with layers of independent sigmoid units
below it. Montúfar and Ay (*Refinements of universal approximation results for deep belief networks
and restricted Boltzmann machines*, Neural Computation 23, 2011, Theorem 2) prove that for
`n = 2^b / 2 + b` networks with `2^n / (2 (n - b))` hidden layers of width `n` approximate every
probability distribution on `{0, 1}^n`. This is `dbn_uat`.

The configurations are divided into `2^b` sequences in which consecutive members differ in one
entry. The top RBM gives the first member of each sequence the mass of the whole sequence. This is
possible by `classical_rbm_uat_of_edges`, because the first members form `2^(b-1)` edges of the
cube. In each layer the `k`-th member of each sequence keeps its own mass and passes the rest to
the next member. A sigmoid unit can flip its entry with arbitrary probabilities on one edge of the
cube in another direction and copy it elsewhere (`flip_mem_closure`). So it is enough that in each
step every entry is flipped by at most two sequences, and that these two form an edge.

The source takes cyclic shifts of a Gray code. Here the `2^(b-1)` entries of the Gray code are
indexed by the group `(ℤ/2)^(b-1)`, and the sequences are its translates (`graySeq`). The errors of
the layers are not tracked: the distribution of a layer is a continuous function of the
distribution of the layer above and of the conditional probabilities, so limits can be taken in
each layer (`push_mem_closure`).
-/

open scoped BigOperators Topology
namespace RigorousNN
namespace RBM

/-- Configurations of a layer of width `n`. -/
abbrev Config (n : ℕ) : Type := Fin n → Fin 2

/-- A layer of sigmoid units: given the state `h` of the layer above, the units are independent, and
the unit `l` is `1` with probability `sigmoid (bias l + ∑ j, weights l j * h j)`. -/
structure SigmoidLayer (n : ℕ) where
  /-- The offsets of the units. -/
  bias : Fin n → ℝ
  /-- The connections from the layer above. -/
  weights : Fin n → Fin n → ℝ

/-- The probability that the unit `l` is `1`, given the state of the layer above. -/
noncomputable def SigmoidLayer.prob {n : ℕ} (ℓ : SigmoidLayer n) (l : Fin n) (h : Config n) : ℝ :=
  Real.sigmoid (ℓ.bias l + ∑ j, ℓ.weights l j * bitReal (h j))

/-- The distribution of a layer of independent units with the conditional probabilities `q`, if the
layer above has the distribution `μ`. -/
def push {n : ℕ} (μ : Config n → ℝ) (q : Fin n → Config n → ℝ) (v : Config n) : ℝ :=
  ∑ h, μ h * ∏ l, if v l = 1 then q l h else 1 - q l h

/-- The visible distribution of a **deep belief network** whose layers have width `n`: the two top
layers form an RBM, and the layers below it, listed from the visible one upwards, are sigmoid
layers. It has `layers.length + 1` hidden layers. -/
noncomputable def dbnDist {n : ℕ} (top : RealBinaryRBM n n) : List (SigmoidLayer n) → Config n → ℝ
  | [] => top.probDist
  | ℓ :: layers => push (dbnDist top layers) ℓ.prob

/-- The visible distributions of deep belief networks with `L + 1` hidden layers of width `n`. -/
def dbnSet (n L : ℕ) : Set (Config n → ℝ) :=
  {μ | ∃ (top : RealBinaryRBM n n) (layers : List (SigmoidLayer n)),
    layers.length = L ∧ dbnDist top layers = μ}

/-- The conditional probabilities that a sigmoid unit can have. -/
def unitSet (n : ℕ) : Set (Config n → ℝ) :=
  {q | ∃ (b : ℝ) (w : Fin n → ℝ), (fun h => Real.sigmoid (b + ∑ j, w j * bitReal (h j))) = q}

lemma continuous_push {n : ℕ} :
    Continuous fun x : (Config n → ℝ) × (Fin n → Config n → ℝ) => push x.1 x.2 := by
  refine continuous_pi fun v => continuous_finsetSum _ fun h _ => ?_
  refine ((continuous_apply h).comp continuous_fst).mul (continuous_finsetProd _ fun l _ => ?_)
  have h1 : Continuous fun x : (Config n → ℝ) × (Fin n → Config n → ℝ) => x.2 l h :=
    (continuous_apply h).comp ((continuous_apply l).comp continuous_snd)
  split_ifs
  · exact h1
  · exact continuous_const.sub h1

/-- One more sigmoid layer, in the closure. -/
lemma push_mem_closure {n L : ℕ} {μ : Config n → ℝ} {q : Fin n → Config n → ℝ}
    (hμ : μ ∈ closure (dbnSet n L)) (hq : ∀ l, q l ∈ closure (unitSet n)) :
    push μ q ∈ closure (dbnSet n (L + 1)) := by
  have hq' : q ∈ closure (Set.univ.pi fun _ : Fin n => unitSet n) := by
    rw [closure_pi_set]; exact fun l _ => hq l
  have hx : (μ, q) ∈ closure (dbnSet n L ×ˢ Set.univ.pi fun _ : Fin n => unitSet n) := by
    rw [closure_prod_eq]; exact ⟨hμ, hq'⟩
  refine map_mem_closure (f := fun x : (Config n → ℝ) × (Fin n → Config n → ℝ) => push x.1 x.2)
    continuous_push hx ?_
  rintro ⟨μ, q⟩ ⟨⟨top, layers, hL, rfl⟩, hq⟩
  choose b w hbw using fun l => hq l (Set.mem_univ l)
  refine ⟨top, ⟨b, w⟩ :: layers, by simp [hL], ?_⟩
  rw [dbnDist]
  congr 1
  funext l
  exact hbw l

/-- A unit that copies the entry `l` of the layer above, except on one edge of the cube in another
direction, where it flips the entry with the probability `s`. -/
lemma flip_mem_closure {n : ℕ} (e : Config n × Fin n) {l : Fin n} (hl : l ≠ e.2)
    (s : Config n → ℝ) (hs : ∀ h, 0 ≤ s h ∧ s h ≤ 1) (hs0 : ∀ h, ¬ OnEdge e h → s h = 0) :
    (fun h => if h l = 1 then 1 - s h else s h) ∈ closure (unitSet n) := by
  rw [Metric.mem_closure_iff]
  intro ε hε
  -- It is enough to treat `p = 1 - q` or `p = q`, for which `p` is small off the edge if `h l = 0`.
  have key : ∀ (c : Fin 2) (t : Config n → ℝ), e.1 l = c → (∀ h, 0 ≤ t h ∧ t h ≤ 1) →
      (∀ h, ¬ OnEdge e h → t h = if h l = c then 0 else 1) →
      ∃ (b : ℝ) (w : Fin n → ℝ), ∀ h,
        |Real.sigmoid (b + ∑ j, w j * bitReal (h j)) - t h| < ε := by
    intro c t hc ht ht0
    let δ := min (ε / 2) (1 / 2)
    have hδ : 0 < δ := lt_min (half_pos hε) (by norm_num)
    have hδ1 : δ ≤ 1 / 2 := min_le_right _ _
    have hδε : δ < ε := (min_le_left _ _).trans_lt (half_lt_self hε)
    let y : Config n → ℝ := fun h => (1 - 2 * δ) * t h + δ
    have hy' : ∀ h, 0 < y h ∧ y h < 1 := fun h => by
      constructor <;> simp only [y] <;> nlinarith [ht h]
    have hyt : ∀ h, |y h - t h| ≤ δ := fun h => by
      rw [abs_le]; constructor <;> simp only [y] <;> nlinarith [ht h]
    obtain ⟨b, w, h1, h2⟩ := exists_affine_on_edge e (fun h => Real.log (y h / (1 - y h))) hδ
    let A : Config n → ℝ := fun h => b + ∑ j, w j * bitReal (h j)
    obtain ⟨B, hB⟩ : ∃ B, ∀ h, -B ≤ A h := by
      obtain ⟨h₀, hh₀⟩ := Finite.exists_min A
      exact ⟨-A h₀, fun h => by rw [neg_neg]; exact hh₀ h⟩
    let C := B - Real.log δ
    let sg : ℝ := if c = 0 then 1 else -1
    have hsum : ∀ h, (b + C * bitReal c) + ∑ j, (w j + if j = l then C * sg else 0) *
        bitReal (h j) = A h + C * (if h l = c then 0 else 1) := by
      intro h
      simp only [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
        Finset.mem_univ, ite_true, A, sg]
      generalize h l = a
      fin_cases a <;> fin_cases c <;> simp [bitReal] <;> ring
    refine ⟨b + C * bitReal c, fun j => w j + if j = l then C * sg else 0, fun h => ?_⟩
    rw [hsum]
    by_cases hh : OnEdge e h
    · have hc' : h l = c := (hh l hl).trans hc
      have : Real.sigmoid (A h) = y h := by
        obtain ⟨p1, p2⟩ := hy' h
        have : 0 < 1 - y h := by linarith
        rw [show A h = _ from h1 h hh, Real.sigmoid_def, Real.exp_neg,
          Real.exp_log (div_pos p1 this)]
        field_simp
        ring
      rw [ite_eq_left hc', mul_zero, add_zero, this]
      exact (hyt h).trans_lt hδε
    · rw [ht0 h hh]
      have hsig : ∀ x, Real.sigmoid x ≤ Real.exp x := fun x => by
        rw [Real.sigmoid_def, inv_le_iff_one_le_mul₀ (by positivity), mul_add, mul_one,
          ← Real.exp_add]
        simp [(Real.exp_pos x).le]
      split_ifs with h3
      · rw [mul_zero, add_zero, sub_zero, abs_of_pos (Real.sigmoid_pos _)]
        exact ((hsig _).trans_lt (h2 h hh)).trans hδε
      · rw [mul_one, abs_sub_comm, ← Real.sigmoid_neg, abs_of_pos (Real.sigmoid_pos _)]
        refine ((hsig _).trans ?_).trans_lt hδε
        rw [← Real.le_log_iff_exp_le hδ]
        have := hB h
        simp only [C]; linarith
  rcases (by omega : e.1 l = 0 ∨ e.1 l = 1) with hc | hc
  · obtain ⟨b, w, hbw⟩ := key 0 (fun h => if h l = 1 then 1 - s h else s h) hc
      (fun h => by have := hs h; split_ifs <;> constructor <;> linarith)
      (fun h hh => by
        rcases (by omega : h l = 0 ∨ h l = 1) with h4 | h4 <;> simp [h4, hs0 h hh])
    exact ⟨_, ⟨b, w, rfl⟩, (dist_pi_lt_iff hε).2 fun h => by
      rw [dist_comm, Real.dist_eq]; exact hbw h⟩
  · obtain ⟨b, w, hbw⟩ := key 1 (fun h => if h l = 1 then s h else 1 - s h) hc
      (fun h => by have := hs h; split_ifs <;> constructor <;> linarith)
      (fun h hh => by
        rcases (by omega : h l = 0 ∨ h l = 1) with h4 | h4 <;> simp [h4, hs0 h hh])
    refine ⟨_, ⟨-b, fun j => -w j, rfl⟩, (dist_pi_lt_iff hε).2 fun h => ?_⟩
    have h5 : -b + ∑ j, -w j * bitReal (h j) = -(b + ∑ j, w j * bitReal (h j)) := by
      simp only [neg_mul, Finset.sum_neg_distrib]; ring
    rw [Real.dist_eq, h5, Real.sigmoid_neg]
    have := hbw h
    split_ifs at this ⊢ <;> rw [abs_lt] at this ⊢ <;> constructor <;> linarith

/-- If only the unit `l` can flip its entry, then the layer either copies `h` or flips `h l`. -/
lemma prod_flip {n : ℕ} (h v : Config n) (s : Fin n → ℝ) (l : Fin n) (hs : ∀ j ≠ l, s j = 0) :
    (∏ j, if v j = 1 then (if h j = 1 then 1 - s j else s j) else
      1 - (if h j = 1 then 1 - s j else s j)) =
      (1 - s l) * (if v = h then 1 else 0) +
        s l * (if v = Function.update h l (1 - h l) then 1 else 0) := by
  have hf : ∀ j, (if v j = 1 then (if h j = 1 then 1 - s j else s j) else
      1 - (if h j = 1 then 1 - s j else s j)) = if v j = h j then 1 - s j else s j := by
    intro j
    generalize v j = a
    generalize h j = b
    fin_cases a <;> fin_cases b <;> simp
  simp only [hf]
  rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ l)]
  have h1 : (∏ j ∈ Finset.univ.erase l, if v j = h j then 1 - s j else s j) =
      if ∀ j ≠ l, v j = h j then 1 else 0 := by
    split_ifs with hv
    · refine Finset.prod_eq_one fun j hj => ?_
      have hj := Finset.ne_of_mem_erase hj
      simp [hv j hj, hs j hj]
    · push Not at hv
      obtain ⟨j, hj, hvj⟩ := hv
      exact Finset.prod_eq_zero (Finset.mem_erase.2 ⟨hj, Finset.mem_univ j⟩)
        (by simp [hvj, hs j hj])
  have h2 : v = h ↔ v l = h l ∧ ∀ j ≠ l, v j = h j :=
    ⟨fun e => by simp [e], fun e => funext fun j => by
      by_cases hj : j = l
      · rw [hj]; exact e.1
      · exact e.2 j hj⟩
  have h3 : v = Function.update h l (1 - h l) ↔ v l ≠ h l ∧ ∀ j ≠ l, v j = h j := by
    rw [Function.eq_update_iff]
    refine and_congr_left fun _ => ?_
    generalize v l = a
    generalize h l = b
    fin_cases a <;> fin_cases b <;> decide
  rw [h1]
  simp only [h2, h3]
  by_cases h4 : v l = h l <;> by_cases h5 : ∀ j ≠ l, v j = h j <;> simp [h4, h5]

/-- **Gray code**: a path through all configurations that changes one entry in each step. -/
lemma exists_gray (m : ℕ) : ∃ G : ℕ → Config m, Set.InjOn G (Set.Iio (2 ^ m)) ∧
    ∀ k, k + 1 < 2 ^ m → ∃ i, ∀ j ≠ i, G (k + 1) j = G k j := by
  induction m with
  | zero => exact ⟨fun _ => 0, fun a ha b hb _ => by simp at ha hb; omega, by simp⟩
  | succ m ih =>
    obtain ⟨G, hG, hstep⟩ := ih
    refine ⟨fun k => if k < 2 ^ m then Fin.cons 0 (G k) else
      Fin.cons 1 (G (2 ^ (m + 1) - 1 - k)), ?_, ?_⟩
    · intro a ha b hb hab
      simp only [Set.mem_Iio, pow_succ] at ha hb hab
      split_ifs at hab with h1 h2 h2
      · exact hG h1 h2 (Fin.cons_injective2 hab).2
      · exact absurd (Fin.cons_injective2 hab).1 (by decide)
      · exact absurd (Fin.cons_injective2 hab).1 (by decide)
      · have := hG (x₁ := 2 ^ m * 2 - 1 - a) (x₂ := 2 ^ m * 2 - 1 - b)
          (by simp only [Set.mem_Iio]; omega) (by simp only [Set.mem_Iio]; omega)
          (Fin.cons_injective2 hab).2
        omega
    · intro k hk
      rw [pow_succ] at hk
      simp only [pow_succ]
      by_cases h1 : k + 1 < 2 ^ m
      · obtain ⟨i, hi⟩ := hstep k h1
        refine ⟨i.succ, fun j hj => ?_⟩
        rw [ite_eq_left h1, ite_eq_left (by omega)]
        refine Fin.cases (by simp) (fun j hj => ?_) j hj
        simpa using hi j fun h => hj (by rw [h])
      · by_cases h2 : k < 2 ^ m
        · refine ⟨0, fun j hj => ?_⟩
          rw [ite_eq_right h1, ite_eq_left h2]
          obtain ⟨j, rfl⟩ := Fin.exists_succ_eq.mpr hj
          rw [show 2 ^ m * 2 - 1 - (k + 1) = k by omega]
          simp
        · obtain ⟨i, hi⟩ := hstep (2 ^ m * 2 - 1 - (k + 1)) (by omega)
          refine ⟨i.succ, fun j hj => ?_⟩
          rw [ite_eq_right h1, ite_eq_right h2]
          refine Fin.cases (by simp) (fun j hj => ?_) j hj
          have := hi j fun h => hj (by rw [h])
          rw [show 2 ^ m * 2 - 1 - (k + 1) + 1 = 2 ^ m * 2 - 1 - k by omega] at this
          simpa using this.symm

/-- Units without connections do not change the distribution of an RBM. -/
lemma exists_rbm_pad {n m m' : ℕ} (h : m ≤ m') (rbm : RealBinaryRBM n m) :
    ∃ rbm' : RealBinaryRBM n m', rbm'.probDist = rbm.probDist := by
  induction m', h using Nat.le_induction with
  | base => exact ⟨rbm, rfl⟩
  | succ m' _ ih =>
    obtain ⟨r, hr⟩ := ih
    let r' : RealBinaryRBM n (m' + 1) := ⟨r.visBias, Fin.cons 0 r.hidBias, Fin.cons 0 r.weights⟩
    have hw : ∀ v, r'.weight v = 2 * r.weight v := fun v => by
      rw [RealBinaryRBM.weight_eq_prod, RealBinaryRBM.weight_eq_prod, Fin.prod_univ_succ]
      simp only [r', RealBinaryRBM.theta, Fin.cons_zero, Fin.cons_succ, Pi.zero_apply, zero_mul,
        Finset.sum_const_zero, add_zero, Real.exp_zero]
      ring
    refine ⟨r', ?_⟩
    rw [← hr]
    funext v
    simp only [RealBinaryRBM.probDist, RealBinaryRBM.partition, hw, ← Finset.mul_sum]
    exact mul_div_mul_left _ _ two_ne_zero

/-! ### The layers of the universal network -/

section Universal

variable {c n : ℕ}

/-- The entries of a configuration of length `2^c + c + 1`: one bit, a label in `(ℤ/2)^c`, and one
bit for each element of `(ℤ/2)^c`. -/
abbrev DbnIndex (c : ℕ) : Type := Option (Fin c ⊕ (Fin c → Fin 2))

/-- The `k`-th member of the sequence with the label `(t, r)`: the Gray code `G`, translated
by `r`, after the label. -/
def graySeq (e : DbnIndex c ≃ Fin n) (G : ℕ → (Fin c → Fin 2) → Fin 2) (t : Fin 2)
    (r : Fin c → Fin 2) (k : ℕ) : Config n := fun j =>
  (e.symm j).elim t (Sum.elim r fun x => G k (x + r))

lemma graySeq_injective (e : DbnIndex c ≃ Fin n) {G : ℕ → (Fin c → Fin 2) → Fin 2} {M : ℕ}
    (hG : Set.InjOn G (Set.Iio M)) :
    Function.Injective fun x : Fin 2 × (Fin c → Fin 2) × Fin M => graySeq e G x.1 x.2.1 x.2.2 := by
  rintro ⟨t, r, j⟩ ⟨t', r', j'⟩ h
  have h0 : t = t' := by simpa [graySeq] using congrFun h (e none)
  have h1 : r = r' := funext fun a => by simpa [graySeq] using congrFun h (e (some (.inl a)))
  subst h0 h1
  have h2 : G j = G j' := funext fun y => by
    simpa [graySeq] using congrFun h (e (some (.inr (y - r))))
  rw [Fin.ext (hG j.2 j'.2 h2)]

/-- **Deep belief networks are universal approximators** (Montúfar and Ay 2011, Theorem 2), as a
statement on closures. Every probability distribution on `{0, 1}^n`, `n = 2^c + c + 1`, is a limit
of visible distributions of deep belief networks with `2^(2^c)` hidden layers of width `n`. -/
theorem mem_closure_dbnSet (hn : n = 2 ^ c + c + 1) {p : Config n → ℝ} (hp : ∀ v, 0 ≤ p v)
    (hp1 : ∑ v, p v = 1) : p ∈ closure (dbnSet n (2 ^ 2 ^ c - 1)) := by
  classical
  let e : DbnIndex c ≃ Fin n := Fintype.equivFinOfCardEq (by simp [hn]; ring)
  obtain ⟨G₀, hG₀, hstep₀⟩ := exists_gray (2 ^ c)
  let E : (Fin c → Fin 2) ≃ Fin (2 ^ c) := Fintype.equivFinOfCardEq (by simp)
  let G : ℕ → (Fin c → Fin 2) → Fin 2 := fun k x => G₀ k (E x)
  set M := 2 ^ 2 ^ c with hM
  have hM0 : 0 < M := by positivity
  have hG : Set.InjOn G (Set.Iio M) := fun a ha b hb hab => hG₀ ha hb <| funext fun y => by
    simpa [G] using congrFun hab (E.symm y)
  have hstep : ∀ k, ∃ x, k + 1 < M → ∀ y ≠ x, G (k + 1) y = G k y := fun k => by
    by_cases hk : k + 1 < M
    · obtain ⟨i, hi⟩ := hstep₀ k hk
      exact ⟨E.symm i, fun _ y hy => hi _ fun h => hy (by simp [← h])⟩
    · exact ⟨0, fun h => absurd h hk⟩
  choose f hf using hstep
  -- The sequences with the labels `(t, r)` partition the configurations.
  let Ψ : Fin 2 × (Fin c → Fin 2) × Fin M ≃ Config n := Equiv.ofBijective _
    ((Fintype.bijective_iff_injective_and_card _).2 ⟨graySeq_injective e hG, by
      simp [hn, hM, pow_add]; ring⟩)
  have hΨ : ∀ t r j, Ψ (t, r, j) = graySeq e G t r j := fun _ _ _ => rfl
  let T : ℕ → Fin 2 → (Fin c → Fin 2) → ℝ := fun k t r =>
    ∑ j : Fin M, if k ≤ j then p (Ψ (t, r, j)) else 0
  have hT0 : ∀ k t r, 0 ≤ T k t r := fun k t r => Finset.sum_nonneg fun j _ => by
    split_ifs <;> simp [hp]
  have hTs : ∀ k (hk : k < M) t r, T k t r = p (Ψ (t, r, ⟨k, hk⟩)) + T (k + 1) t r := by
    intro k hk t r
    have : ∀ j : Fin M, (if k ≤ j then p (Ψ (t, r, j)) else 0) =
        (if j = ⟨k, hk⟩ then p (Ψ (t, r, j)) else 0) +
          if k + 1 ≤ j then p (Ψ (t, r, j)) else 0 := fun j => by
      by_cases h1 : j = ⟨k, hk⟩
      · subst h1; simp
      · have h2 : (j : ℕ) ≠ k := fun h => h1 (Fin.ext h)
        by_cases h3 : k ≤ j
        · simp [h1, h3, show k + 1 ≤ (j : ℕ) by omega]
        · simp [h1, h3, show ¬ k + 1 ≤ (j : ℕ) by omega]
    simp only [T]
    rw [Finset.sum_congr rfl fun j _ => this j, Finset.sum_add_distrib, Finset.sum_ite_eq']
    simp
  -- After `k` steps the first `k` members of each sequence have their final mass, and the next
  -- member has the rest.
  let φ : ℕ → Config n → ℝ := fun k v =>
    if ((Ψ.symm v).2.2 : ℕ) < k then p v else
      if ((Ψ.symm v).2.2 : ℕ) = k then T k (Ψ.symm v).1 (Ψ.symm v).2.1 else 0
  let mm : ℕ → Fin 2 → (Fin c → Fin 2) → ℝ := fun k t r => T (k + 1) t r / T k t r
  have hmm : ∀ k (_ : k < M) t r, (0 ≤ mm k t r ∧ mm k t r ≤ 1) ∧
      T k t r * mm k t r = T (k + 1) t r := by
    intro k hk t r
    have h1 := hTs k hk t r
    have h2 := hp (Ψ (t, r, ⟨k, hk⟩))
    refine ⟨⟨div_nonneg (hT0 _ _ _) (hT0 _ _ _),
      div_le_one_of_le₀ (by linarith) (hT0 _ _ _)⟩, ?_⟩
    by_cases h0 : T k t r = 0
    · have := hT0 (k + 1) t r
      rw [h0, zero_mul]; linarith
    · exact mul_div_cancel₀ _ h0
  let l₀ : ℕ → Config n → Fin n := fun k h => e (some (.inr (f k - (Ψ.symm h).2.1)))
  let s : ℕ → Fin n → Config n → ℝ := fun k l h =>
    if ((Ψ.symm h).2.2 : ℕ) = k ∧ l = l₀ k h then mm k (Ψ.symm h).1 (Ψ.symm h).2.1 else 0
  let q : ℕ → Fin n → Config n → ℝ := fun k l h => if h l = 1 then 1 - s k l h else s k l h
  -- One step.
  have hpush : ∀ k, k + 1 < M → push (φ k) (q k) = φ (k + 1) := by
    intro k hk
    have hk' : k < M := by omega
    have hupd : ∀ t r, Function.update (Ψ (t, r, ⟨k, hk'⟩)) (l₀ k (Ψ (t, r, ⟨k, hk'⟩)))
        (1 - Ψ (t, r, ⟨k, hk'⟩) (l₀ k (Ψ (t, r, ⟨k, hk'⟩)))) = Ψ (t, r, ⟨k + 1, hk⟩) := by
      intro t r
      have hl : l₀ k (Ψ (t, r, ⟨k, hk'⟩)) = e (some (.inr (f k - r))) := by simp [l₀]
      rw [hl]
      symm
      rw [Function.eq_update_iff]
      constructor
      · have hne : G (k + 1) (f k) ≠ G k (f k) := fun h => by
          have : G (k + 1) = G k := funext fun y => by
            by_cases hy : y = f k
            · rw [hy, h]
            · exact hf k hk y hy
          have := hG (x₁ := k + 1) (x₂ := k) hk hk' this
          omega
        simp only [hΨ, graySeq, Equiv.symm_apply_apply, Option.elim_some, Sum.elim_inr,
          sub_add_cancel]
        generalize G (k + 1) (f k) = a at hne
        generalize G k (f k) = b at hne
        revert hne
        fin_cases a <;> fin_cases b <;> decide
      · intro j hj
        obtain ⟨i, rfl⟩ := e.surjective j
        simp only [hΨ, graySeq, Equiv.symm_apply_apply]
        rcases i with _ | i | x
        · rfl
        · rfl
        · simp only [Option.elim_some, Sum.elim_inr]
          exact hf k hk _ fun h => hj (by rw [← h, add_sub_cancel_right])
    funext v
    have h1 : push (φ k) (q k) v = ∑ h, φ k h * ((1 - s k (l₀ k h) h) * (if v = h then 1 else 0) +
        s k (l₀ k h) h * (if v = Function.update h (l₀ k h) (1 - h (l₀ k h)) then 1 else 0)) := by
      refine Finset.sum_congr rfl fun h _ => ?_
      rw [← prod_flip h v (fun l => s k l h) (l₀ k h) fun j hj => by simp [s, hj]]
    have h2 : ∑ h, φ k h * (s k (l₀ k h) h *
        (if v = Function.update h (l₀ k h) (1 - h (l₀ k h)) then 1 else 0)) =
        if ((Ψ.symm v).2.2 : ℕ) = k + 1 then T (k + 1) (Ψ.symm v).1 (Ψ.symm v).2.1 else 0 := by
      rw [← Ψ.sum_comp]
      obtain ⟨⟨t, r, j⟩, rfl⟩ := Ψ.surjective v
      rw [Finset.sum_eq_single (t, r, ⟨k, hk'⟩)]
      · rw [hupd]
        simp only [φ, s, Equiv.symm_apply_apply, lt_irrefl, ite_false, ite_true, and_self,
          Ψ.injective.eq_iff, Prod.mk.injEq, true_and, Fin.ext_iff]
        rw [← mul_assoc, (hmm k hk' t r).2]
        split_ifs <;> simp
      · rintro ⟨t', r', j'⟩ - hne
        by_cases hj' : (j' : ℕ) = k
        · obtain rfl : j' = ⟨k, hk'⟩ := Fin.ext hj'
          rw [hupd, ite_eq_right, mul_zero, mul_zero]
          intro h
          have := Ψ.injective h
          simp only [Prod.mk.injEq] at this
          exact hne (by rw [this.1, this.2.1])
        · simp [s, hj']
      · exact fun h => absurd (Finset.mem_univ _) h
    rw [h1]
    simp only [mul_add, Finset.sum_add_distrib]
    rw [h2]
    have h3 : ∑ h, φ k h * ((1 - s k (l₀ k h) h) * (if v = h then 1 else 0)) =
        φ k v * (1 - s k (l₀ k v) v) := by
      simp
    rw [h3]
    obtain ⟨⟨t, r, j⟩, rfl⟩ := Ψ.surjective v
    simp only [φ, s, Equiv.symm_apply_apply, and_true]
    rcases lt_trichotomy (j : ℕ) k with h | h | h
    · simp [h, h.ne, show (j : ℕ) < k + 1 by omega, show (j : ℕ) ≠ k + 1 by omega]
    · obtain rfl : j = ⟨k, hk'⟩ := Fin.ext h
      have := (hmm k hk' t r).2
      have h4 := hTs k hk' t r
      simp only [lt_irrefl, ite_false, ite_true, Nat.lt_succ_self,
        (Nat.succ_ne_self k).symm, add_zero, mul_sub, mul_one, this]
      linarith
    · simp [h.ne', show ¬ (j : ℕ) < k by omega, show ¬ (j : ℕ) < k + 1 by omega]
  -- The conditional probabilities are limits of those of sigmoid units.
  have hq : ∀ k, k < M → ∀ l, q k l ∈ closure (unitSet n) := by
    intro k hk l
    have hs : ∀ h, 0 ≤ s k l h ∧ s k l h ≤ 1 := fun h => by
      simp only [s]
      split_ifs
      · exact (hmm k hk _ _).1
      · simp
    obtain ⟨i, rfl⟩ := e.surjective l
    by_cases hi : ∃ x, i = some (.inr x)
    · obtain ⟨x, rfl⟩ := hi
      refine flip_mem_closure (graySeq e G 0 (f k - x) k, e none) (by simp) _ hs fun h hh => ?_
      obtain ⟨⟨t, r, j⟩, rfl⟩ := Ψ.surjective h
      simp only [s, l₀, Equiv.symm_apply_apply, ite_eq_right_iff, and_imp]
      intro hj hx
      exfalso
      refine hh fun a ha => ?_
      have hx' : x = f k - r := by simpa using hx
      obtain ⟨a, rfl⟩ := e.surjective a
      have ha' : a ≠ none := fun h => ha (by rw [h])
      obtain ⟨a, rfl⟩ := Option.ne_none_iff_exists'.mp ha'
      rw [hΨ, hx', sub_sub_cancel]
      simp [graySeq, hj]
    · obtain ⟨i', hi'⟩ : ∃ i', i ≠ i' := by
        by_cases h : i = none
        · exact ⟨some (.inr 0), by rw [h]; simp⟩
        · exact ⟨none, h⟩
      refine flip_mem_closure (0, e i') (by simpa using hi') _ hs fun h _ => ?_
      simp only [s, l₀, ite_eq_right_iff, and_imp]
      intro _ h2
      exact absurd ⟨_, e.injective h2⟩ hi
  -- The top RBM.
  have h0 : φ 0 ∈ closure (dbnSet n 0) := by
    rw [Metric.mem_closure_iff]
    intro ε hε
    have hφ0 : ∀ v, 0 ≤ φ 0 v := fun v => by
      simp only [φ, not_lt_zero, ite_false]
      split_ifs
      · exact hT0 _ _ _
      · exact le_rfl
    have hφ1 : ∑ v, φ 0 v = 1 := by
      rw [← hp1, ← Ψ.sum_comp, ← Ψ.sum_comp]
      simp only [Fintype.sum_prod_type, φ, Equiv.symm_apply_apply, not_lt_zero, ite_false]
      refine Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun r _ => ?_
      rw [Finset.sum_eq_single (⟨0, hM0⟩ : Fin M)]
      · simp [T]
      · intro j _ hj
        exact ite_eq_right fun h => hj (Fin.ext h)
      · simp
    let edges : Finset (Config n × Fin n) :=
      Finset.univ.image fun r : Fin c → Fin 2 => (graySeq e G 0 r 0, e none)
    have hcard : edges.card - 1 ≤ n := by
      have : edges.card ≤ 2 ^ c := Finset.card_image_le.trans (by simp)
      omega
    obtain ⟨rbm, h1, -⟩ := classical_rbm_uat_of_edges hφ0 hφ1 edges (fun v hv => by
      obtain ⟨⟨t, r, j⟩, rfl⟩ := Ψ.surjective v
      have hj : (j : ℕ) = 0 := by
        by_contra hj
        simp [φ, hj] at hv
      refine ⟨_, Finset.mem_image_of_mem _ (Finset.mem_univ r), fun a ha => ?_⟩
      obtain ⟨a, rfl⟩ := e.surjective a
      have ha' : a ≠ none := fun h => ha (by rw [h])
      obtain ⟨a, rfl⟩ := Option.ne_none_iff_exists'.mp ha'
      rw [hΨ]
      simp [graySeq, hj]) hε
    obtain ⟨top, htop⟩ := exists_rbm_pad hcard rbm
    refine ⟨_, ⟨top, [], rfl, rfl⟩, (dist_pi_lt_iff hε).2 fun v => ?_⟩
    rw [dbnDist, htop, Real.dist_eq]
    exact (Finset.single_le_sum (f := fun v => |φ 0 v - rbm.probDist v|)
      (fun _ _ => abs_nonneg _) (Finset.mem_univ v)).trans_lt h1
  have hall : ∀ k, k < M → φ k ∈ closure (dbnSet n k) := by
    intro k
    induction k with
    | zero => exact fun _ => h0
    | succ k ih =>
      intro hk
      rw [← hpush k hk]
      exact push_mem_closure (ih (by omega)) (hq k (by omega))
  have hlast : φ (M - 1) = p := by
    funext v
    obtain ⟨⟨t, r, j⟩, rfl⟩ := Ψ.surjective v
    simp only [φ, Equiv.symm_apply_apply]
    by_cases hj : (j : ℕ) < M - 1
    · simp [hj]
    · have hj' : (j : ℕ) = M - 1 := by have := j.2; omega
      have h1 := hTs (M - 1) (by omega) t r
      have h2 : T (M - 1 + 1) t r = 0 := Finset.sum_eq_zero fun i _ => by
        have := i.2
        exact ite_eq_right (by omega)
      rw [ite_eq_right hj, ite_eq_left hj', h1, h2, add_zero]
      rw [show (⟨M - 1, by omega⟩ : Fin M) = j from Fin.ext hj'.symm]
  rw [← hlast]
  exact hall _ (by omega)

end Universal

/-- **Universal approximation by deep belief networks** (Montúfar and Ay 2011, Theorem 2). Let
`n = 2^b / 2 + b` with `b ≥ 1`. Deep belief networks with `2^n / (2 (n - b))` hidden layers of
width `n` approximate every probability distribution on `{0, 1}^n` arbitrarily well, in `ℓ¹` and in
Kullback--Leibler divergence. -/
theorem dbn_uat {b n : ℕ} (hb : 1 ≤ b) (hn : n = 2 ^ b / 2 + b) {p : Config n → ℝ}
    (hp : ∀ v, 0 ≤ p v) (hp1 : ∑ v, p v = 1) {ε : ℝ} (hε : 0 < ε) :
    ∃ (top : RealBinaryRBM n n) (layers : List (SigmoidLayer n)),
      layers.length + 1 = 2 ^ n / (2 * (n - b)) ∧
      (∑ v, |p v - dbnDist top layers v|) < ε ∧
      (∑ v, if p v = 0 then 0 else p v * Real.log (p v / dbnDist top layers v)) < ε := by
  obtain ⟨c, rfl⟩ := Nat.exists_eq_add_of_le' hb
  have hn' : n = 2 ^ c + c + 1 := by rw [hn, pow_succ]; omega
  obtain ⟨η, hη, hkl⟩ := exists_kl_lt_of_l1_lt hp hε
  have hζ : 0 < min ε η := lt_min hε hη
  obtain ⟨_, ⟨top, layers, hL, rfl⟩, hd⟩ := Metric.mem_closure_iff.1
    (mem_closure_dbnSet hn' hp hp1) (min ε η / 2 ^ n) (by positivity)
  have hl1 : ∑ v, |p v - dbnDist top layers v| < min ε η := by
    calc _ < ∑ _v : Config n, min ε η / 2 ^ n :=
          Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun v _ =>
            (dist_pi_lt_iff (by positivity)).1 hd v
      _ = min ε η := by simp [mul_div_cancel₀]
  refine ⟨top, layers, ?_, hl1.trans_le (min_le_left _ _), hkl _ (hl1.trans_le (min_le_right _ _))⟩
  have h1 : 2 * (n - (c + 1)) = 2 ^ (c + 1) := by rw [hn', pow_succ]; omega
  have h2 : 2 ^ n = 2 ^ 2 ^ c * 2 ^ (c + 1) := by rw [← pow_add, hn', add_assoc]
  rw [hL, h1, h2, Nat.mul_div_cancel _ (by positivity)]
  have : 0 < 2 ^ 2 ^ c := by positivity
  omega

end RBM
end RigorousNN
