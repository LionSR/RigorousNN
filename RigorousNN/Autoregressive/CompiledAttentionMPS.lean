/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.Autoregressive.ComplexCacheTensorNetwork
import RigorousNN.Autoregressive.StreamingTensorBounds

/-!
# A quasi-polynomial MPS for a bounded ordinary causal attention quantum state

Each emitted bit creates a key/value record that may depend on the site, bit,
and a finite local state. The query at the next site may depend on its position
and local state. A BOS key/value keeps every normalization well defined. The
target uses full softmax over the entire growing history and a positive binary
angle readout. We compile its discrete moment summary into explicit MPS bonds.
-/

namespace RigorousNN.Autoregressive.Streaming

/-- Key/value record of a scalar attention head. -/
abbrev ScalarToken (d : ℕ) := (Fin d → ℚ) × ℚ

/-- A binary autoregressive source with a site-dependent finite controller.
The emitted bit affects both the next query and the new key/value record. -/
structure AttentionSource (S : Type*) (d : ℕ) where
  init : S
  transition : ℕ → S → Bit → S
  seed : ScalarToken d
  record : ℕ → S → Bit → ScalarToken d
  query : ℕ → S → Fin d → ℚ

variable {S : Type*} {d : ℕ}

def AttentionSource.localState (A : AttentionSource S d) := reached A.init A.transition

def AttentionSource.records (A : AttentionSource S d) : Prefix → List (ScalarToken d)
  | [] => [A.seed]
  | b :: p => A.record p.length (A.localState p) b :: A.records p

theorem record_length (A : AttentionSource S d) (p : Prefix) :
    (A.records p).length = p.length + 1 := by
  induction p <;> simp [AttentionSource.records, *]

def scalarChannel (t : ScalarToken d) (_ : Fin 1) : ℚ := t.2

/-- Scalar output is represented by cos and sin of its affine angle. Clipping
extends this normalized readout to all real inputs. -/
noncomputable def scalarAngle (x : ℝ) : ℝ := (Real.pi / 4) * (1 + max (-1) (min 1 x))

theorem scalarAngle_range (x : ℝ) : 0 ≤ scalarAngle x ∧ scalarAngle x ≤ Real.pi / 2 := by
  have h := le_max_left (-1 : ℝ) (min 1 x)
  have h' : max (-1 : ℝ) (min 1 x) ≤ 1 := max_le (by norm_num) (min_le_left ..)
  unfold scalarAngle
  constructor <;> nlinarith [mul_nonneg Real.pi_pos.le
    (by linarith : 0 ≤ 1 + max (-1 : ℝ) (min 1 x)),
    mul_nonneg Real.pi_pos.le (sub_nonneg.mpr h')]

theorem scalarAngle_error (x y : ℝ) :
    |scalarAngle x - scalarAngle y| ≤ (Real.pi / 4) * |x - y| := by
  have hm : |min 1 x - min 1 y| ≤ |x - y| := by
    simpa using abs_min_sub_min_le_max (1 : ℝ) x 1 y
  have hx : |max (-1) (min 1 x) - max (-1) (min 1 y)| ≤ |min 1 x - min 1 y| := by
    simpa using abs_max_sub_max_le_max (-1 : ℝ) (min 1 x) (-1) (min 1 y)
  unfold scalarAngle
  rw [← mul_sub, abs_mul, abs_of_nonneg (by positivity : 0 ≤ Real.pi / 4)]
  simpa only [add_sub_add_left_eq_sub] using
    mul_le_mul_of_nonneg_left (hx.trans hm) (by positivity : 0 ≤ Real.pi / 4)

/-- Target full causal attention. Every new query directly visits the whole
prefix including its BOS record. -/
noncomputable def AttentionSource.angle (A : AttentionSource S d) (p : Prefix) : ℝ :=
  let t := (A.records p).get
  let q := A.query p.length (A.localState p)
  scalarAngle (softmaxAverage (fun i => logit (fun a => (q a : ℝ)) (fun a => ((t i).1 a : ℝ)))
    (fun i => ((t i).2 : ℝ)))

structure AttentionSource.Bounded (A : AttentionSource S d) (R : ℝ) : Prop where
  seedKey : ∀ i, |A.seed.1 i| ≤ 1
  seedValue : |(A.seed.2 : ℝ)| ≤ 1
  key : ∀ t s b i, |(A.record t s b).1 i| ≤ 1
  value : ∀ t s b, |((A.record t s b).2 : ℝ)| ≤ 1
  query : ∀ t s, ∑ i, |(A.query t s i : ℝ)| ≤ R

private theorem record_bounds (A : AttentionSource S d) (R : ℝ) (hA : A.Bounded R)
    (p : Prefix) (u : ScalarToken d) (hu : u ∈ A.records p) :
    (∀ i, |u.1 i| ≤ 1) ∧ |(u.2 : ℝ)| ≤ 1 := by
  induction p with
  | nil => simp only [AttentionSource.records, List.mem_singleton] at hu; subst u
           exact ⟨hA.seedKey, hA.seedValue⟩
  | cons b p ih =>
    rcases List.mem_cons.mp hu with rfl | h
    · exact ⟨hA.key _ _ _, hA.value ..⟩
    · exact ih h

private abbrev BondState (S : Type*) (d r F M N : ℕ) := S × FiniteMoments d r 1 F M N

private def srcMoments (A : AttentionSource S d) (r F M : ℕ) (p : Prefix) : Moments d r 1 :=
  moments r F M Prod.fst scalarChannel (A.records p)

private def bondInit (A : AttentionSource S d) (r F M N : ℕ) : BondState S d r F M N :=
  (A.init, storeMoments F M N (srcMoments A r F M []))

private def bondStep (A : AttentionSource S d) (r F M N : ℕ) (i : ℕ)
    (s : BondState S d r F M N) (b : Bit) : BondState S d r F M N :=
  (A.transition i s.1 b, storeMoments F M N
    (momentRecord r F M Prod.fst scalarChannel (A.record i s.1 b) + decodeMoments s.2))

private noncomputable def bondRead (A : AttentionSource S d) (r F M N : ℕ) (t : ℕ)
    (s : BondState S d r F M N) : ℝ :=
  scalarAngle (momentRead (decodeMoments s.2) (A.query t s.1) M 0 : ℝ)

private theorem bond_reached (A : AttentionSource S d) (R : ℝ) (hA : A.Bounded R)
    (r F M N : ℕ) (p : Prefix) (hp : p.length + 1 ≤ N) :
    let s := reached (bondInit A r F M N) (bondStep A r F M N) p
    s.1 = A.localState p ∧ decodeMoments s.2 = srcMoments A r F M p := by
  have hstore (p : Prefix) (hp : p.length + 1 ≤ N) :
      decodeMoments (storeMoments F M N (srcMoments A r F M p)) = srcMoments A r F M p :=
    storeMoments_exact r F M N Prod.fst scalarChannel (A.records p)
      ((record_length A p).trans_le hp)
      (fun u hu => (record_bounds A R hA p u hu).1)
      (fun u hu _ => (record_bounds A R hA p u hu).2)
  induction p with
  | nil => exact ⟨rfl, hstore [] hp⟩
  | cons b p ih =>
    obtain ⟨hl, hm⟩ := ih (by simp only [List.length_cons] at hp; omega)
    dsimp only [reached, bondStep] at hl hm ⊢
    rw [hl, hm]
    exact ⟨rfl, hstore (b :: p) hp⟩

private theorem bondAngle_error (A : AttentionSource S d) (n r F M : ℕ)
    (hr : 0 < r) (hF : 0 < F) (hM : 0 < M) (R : ℝ) (hA : A.Bounded R) (ht : taylorLoss R r < 1)
    (p : Prefix) (hp : p.length < n) :
    let N := n + 1
    |A.angle p - bondRead A r F M N p.length
      (reached (bondInit A r F M N) (bondStep A r F M N) p)| ≤
        Real.pi / 4 * featureOutputError R r F M := by
  let N := n + 1
  have hb := bond_reached A R hA r F M N p (by dsimp [N]; omega)
  let rs := A.records p
  let q := A.query p.length (A.localState p)
  let : Nonempty (Fin rs.length) := Fin.pos_iff_nonempty.mp (by simp [rs, record_length])
  have he := positive_taylor_streaming r F M hr hF hM (T := {t : ScalarToken d // t ∈ rs})
    (fun t => t.val.1) (fun t (_ : Fin 1) => t.val.2) (fun i => ⟨rs.get i, List.get_mem ..⟩) q R
    (hA.query ..) ht (fun t => (record_bounds A R hA p t.val t.property).1) 0
    (fun i => (record_bounds A R hA p _ (List.get_mem rs i)).2)
  have heq : moments r F M (fun t : {t : ScalarToken d // t ∈ rs} => t.val.1)
      (fun t (_ : Fin 1) => t.val.2)
      (List.ofFn fun i : Fin rs.length => ⟨rs.get i, List.get_mem ..⟩) =
        srcMoments A r F M p := by
    unfold moments srcMoments
    simp only [← List.ofFn_comp']
    change (List.ofFn ((momentRecord r F M Prod.fst scalarChannel) ∘ rs.get)).sum =
      (List.map _ rs).sum
    rw [← List.map_ofFn, List.ofFn_get]
  rw [heq] at he
  dsimp only [bondRead, AttentionSource.angle]
  rw [hb.1, hb.2]
  apply (scalarAngle_error ..).trans
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  rwa [abs_sub_comm]

private theorem bond_card [Fintype S] (d r F M N : ℕ) :
    Fintype.card (BondState S d r F M N) = Fintype.card S *
      ((F * N + 1) ^ Fintype.card (PositiveFeature d r) *
       (2 * F * M * N + 1) ^ Fintype.card (PositiveFeature d r)) := by
    unfold BondState
    rw [Fintype.card_prod, finiteMoments_card]
    simp

/-- Explicit finite-precision bond. The target includes arbitrary bounded
position- and data-dependent embeddings and all attention normalization. -/
theorem ordinary_attention_mps [Fintype S] (A : AttentionSource S d) (n r F M : ℕ)
    (hr : 0 < r) (hF : 0 < F) (hM : 0 < M) (R : ℝ) (hA : A.Bounded R) (ht : taylorLoss R r < 1) :
    ∃ m : OpenMPS n (Fintype.card S * ((F * (n + 1) + 1) ^ Fintype.card (PositiveFeature d r) *
      (2 * F * M * (n + 1) + 1) ^ Fintype.card (PositiveFeature d r))),
      (∑ v, ‖m.eval v‖^2) = 1 ∧
      ∑ v, ‖angleState A.angle n v - m.eval v‖^2 ≤
        n * (Real.pi / 4 * featureOutputError R r F M) ^ 2 := by
  let N := n + 1
  let init := bondInit A r F M N
  let step := bondStep A r F M N
  let read := bondRead A r F M N
  have herr := bondAngle_error A n r F M hr hF hM R hA ht
  have h := finite_cache_angle_mps_normalized n init step read A.angle _
    (fun _ _ => scalarAngle_range _)
    (fun _ _ => scalarAngle_range _) herr
  have hc := bond_card (S := S) d r F M N
  change ∃ m : OpenMPS n (Fintype.card S * ((F * N + 1) ^ Fintype.card (PositiveFeature d r) *
    (2 * F * M * N + 1) ^ Fintype.card (PositiveFeature d r))), _
  rw [← hc]
  exact h

/-- Exponentially accurate degree and precision schedule. For fixed d and R
the degree-2m feature count is at most (2m)^(2d). With m logarithmic in n and
the inverse error, the displayed bond is quasi-polynomial. -/
theorem dyadic_ordinary_attention_mps [Fintype S] (A : AttentionSource S d) (n m : ℕ) (hm : 0 < m)
    (R : ℝ) (hR : 0 ≤ R) (hA : A.Bounded R) (hs : 8 * R ^ 2 ≤ m) :
    let F := featureScale R m
    let C := Fintype.card (PositiveFeature d (2 * m))
    ∃ net : OpenMPS n (Fintype.card S *
      ((F * (n + 1) + 1) ^ C * (2 * F * 2 ^ m * (n + 1) + 1) ^ C)),
      C ≤ (2 * m) ^ (d + d) ∧ (∑ v, ‖net.eval v‖^2) = 1 ∧
      ∑ v, ‖angleState A.angle n v - net.eval v‖^2 ≤
        n * (Real.pi / 4 * (5 / (2 * (2 : ℝ) ^ m))) ^ 2 := by
  have ht := taylorLoss_dyadic R m hs
  have hlt : 1 / (2 : ℝ) ^ m < 1 :=
    (div_lt_one (by positivity)).2 (one_lt_pow₀ (by norm_num) hm.ne')
  obtain ⟨net, hunit, hn⟩ := ordinary_attention_mps A n (2 * m)
    (featureScale R m) (2 ^ m) (by omega)
    (featureScale_pos R m) (by positivity) R hA (ht.trans_lt hlt)
  refine ⟨net, positiveFeature_card_le .., hunit, hn.trans ?_⟩
  have hg : 0 ≤ taylorGain R (featureScale R m) := by unfold taylorGain; positivity
  have hl : 0 ≤ taylorLoss R (2 * m) := by unfold taylorLoss; positivity
  have hE : 0 ≤ featureOutputError R (2 * m) (featureScale R m) (2 ^ m) := by
    have hsqrt := Real.sqrt_le_sqrt (show
      1 - taylorLoss R (2 * m) ≤ 1 + taylorGain R (featureScale R m)
      by linarith)
    unfold featureOutputError
    have hh := sub_nonneg.mpr hsqrt
    positivity
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (mul_nonneg (by positivity) hE)
    (mul_le_mul_of_nonneg_left (dyadic_feature_error R hR m hm hs) (by positivity)) _)
    (by positivity)

/-- Complex conditional amplitudes with an arbitrary site-, bit- and
controller-dependent phase circuit that is Λ-Lipschitz in the readout angle.
The MPS uses precisely the same integer bond space as the real construction. -/
theorem ordinary_attention_phased_mps [Fintype S] (A : AttentionSource S d) (n r F M : ℕ)
    (hr : 0 < r) (hF : 0 < F) (hM : 0 < M) (R : ℝ) (hA : A.Bounded R) (ht : taylorLoss R r < 1)
    (phase : ℕ → S → Bit → ℝ → ℝ) (Λ : ℝ) (hΛ : 0 ≤ Λ)
    (hLip : ∀ t s b x y, |phase t s b x - phase t s b y| ≤ Λ * |x - y|) :
    let N := n + 1
    let C := Fintype.card (PositiveFeature d r)
    let γ (p : Prefix) (b : Bit) := phase p.length (A.localState p) b (A.angle p)
    let E := Real.pi / 4 * featureOutputError R r F M
    ∃ m : OpenMPS n (Fintype.card S * ((F * N + 1) ^ C * (2 * F * M * N + 1) ^ C)),
      (∑ v, ‖m.eval v‖^2) = 1 ∧
      ∑ v, ‖phasedState A.angle γ n v - m.eval v‖^2 ≤ 2 * (n * E ^ 2 + (n * (Λ * E)) ^ 2) := by
  let N := n + 1
  let init := bondInit A r F M N
  let step := bondStep A r F M N
  let read := bondRead A r F M N
  let phaseRead (t : ℕ) (s : BondState S d r F M N) (b : Bit) := phase t s.1 b (read t s)
  let γ (p : Prefix) (b : Bit) := phase p.length (A.localState p) b (A.angle p)
  let E := Real.pi / 4 * featureOutputError R r F M
  have he (p : Prefix) (hp : p.length < n) :
      |A.angle p - read p.length (reached init step p)| ≤ E :=
    bondAngle_error A n r F M hr hF hM R hA ht p hp
  have phgap (p : Prefix) (hp : p.length < n) (b : Bit) :
      |γ p b - phaseRead p.length (reached init step p) b| ≤ Λ * E := by
    have hx := (bond_reached A R hA r F M N p (by dsimp [N]; omega)).1
    change |phase p.length (A.localState p) b (A.angle p) -
      phase p.length (reached init step p).1 b (read p.length (reached init step p))| ≤ _
    rw [hx]
    exact (hLip ..).trans (mul_le_mul_of_nonneg_left (he p hp) hΛ)
  have h := finite_cache_phased_mps n init step read phaseRead A.angle γ E (Λ * E)
    (fun _ _ => scalarAngle_range _) (fun _ _ => scalarAngle_range _) he phgap
  dsimp only
  rw [← bond_card (S := S) d r F M (n + 1)]
  exact h

end RigorousNN.Autoregressive.Streaming
