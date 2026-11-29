/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
import RigorousNN.NN.AttentionCost
import RigorousNN.Scaling.Law

/-!
# From a cluster to a compute budget, and from the budget to the best loss

A computation model for training: a cluster of identical devices delivers
`devices · peakRate · utilization` floating-point operations per second, training `N`
parameters on `D` tokens costs `6 · N · D` operations, and a scaling law turns the resulting
budget into the best reachable loss.

The arithmetic part is stated over an arbitrary field, so that the same definitions apply to
published rational numbers and to real-valued laws.

## Main definitions

* `trainFlops N D = 6 · N · D`; `pfDay` — one petaflop/s-day in operations.
* `Cluster` — number of devices, peak rate per device, utilization; `Cluster.rate`,
  `Cluster.flops t`, `Cluster.budget t`, `Cluster.tokens N t`, `Cluster.tokensPerSecond N`,
  `Cluster.trainTime N D`.
* `Cluster.scaleDevices k`, `Cluster.withOverhead ρ` — `k` times as many devices; time not
  spent computing equal to `ρ` times the computing time.
* `energy deviceHours power pue` — energy drawn by a run.

## Main results

* `Cluster.flops_scaleDevices` — devices and time are interchangeable: `k` times the devices
  for time `t` deliver what the cluster delivers in time `k · t`.
* `Cluster.frontier_le_loss`, `Cluster.loss_opt` — under a law `l`, every model trained on the
  cluster for time `t` has loss at least `l.frontier (c.budget t)`, and the closed-form
  allocation attains it.
* `Cluster.reducibleFrontier_scaleDevices` — `k` times the devices multiply the reducible
  loss on the frontier by `k ^ (-α β / (α + β))`.
* `Cluster.reducibleFrontier_withOverhead` — an overhead `ρ` multiplies it by
  `(1 + ρ) ^ (α β / (α + β))`: hardware overhead changes the constant and not the exponents.
* `mfu`, `Cluster.mfu_throughput` — the model FLOPs utilization of Chowdhery et al. is the
  utilization of the cluster model.
* `twoRateUtilization`, `twoRate_time`, `twoRateUtilization_eq_iff` — when a fraction of the
  operations runs at a lower rate, the time for all operations relative to the peak rate.
* `twoRateMfu`, `twoRate_mfu`, `twoRateMfu_eq_iff` — the model FLOPs utilization in that
  model, which counts only the matrix products: `(1 - φ) / (1 + (κ - 1) · φ)`.
* `LossLaw.frontier_le_loss_of_cost`, `LossLaw.exists_loss_eq_of_cost_le` — if a token costs
  between `6 · N` and `6 · N · (1 + ε)` operations, the best reducible loss at budget `C`
  lies between the frontier value at `C / 6` and `(1 + ε) ^ (α β / (α + β))` times it.
* `standardAttention_utilization`, `standardAttention_utilization_total` — for standard
  attention the fraction of time spent in matrix products is `1 / (1 + bytes · R / (d · B))`
  when only the score and probability matrices are charged to slow memory (the ratio of
  `RigorousNN.NN.standard_comm_div_matmul`), and
  `1 / (1 + bytes · R / (d · B) + bytes · R / (N · B))` with the whole traffic.
-/

namespace RigorousNN
namespace Scaling

section Field

variable {𝕜 : Type*} [Field 𝕜]

/-- Operations to train `N` parameters on `D` tokens: two per parameter and token in the
forward pass, and twice that in the backward pass. -/
def trainFlops (N D : 𝕜) : 𝕜 := 6 * N * D

/-- One petaflop/s-day, in floating-point operations. -/
def pfDay : 𝕜 := 10 ^ 15 * 24 * 3600

/-- Energy drawn by a run: device-hours times power per device times the power usage
effectiveness of the data centre. -/
def energy (deviceHours power pue : 𝕜) : 𝕜 := deviceHours * power * pue

/-- A cluster of identical devices. -/
structure Cluster (𝕜 : Type*) where
  /-- Number of devices. -/
  devices : 𝕜
  /-- Peak rate of one device, in operations per second. -/
  peakRate : 𝕜
  /-- Fraction of the peak rate that training achieves. -/
  utilization : 𝕜

namespace Cluster

variable (c : Cluster 𝕜)

/-- Operations per second delivered by the cluster. -/
def rate : 𝕜 := c.devices * c.peakRate * c.utilization

/-- Operations delivered in time `t`. -/
def flops (t : 𝕜) : 𝕜 := c.rate * t

/-- The budget `K = N · D` available in time `t`. -/
def budget (t : 𝕜) : 𝕜 := c.flops t / 6

/-- Tokens on which a model with `N` parameters is trained in time `t`. -/
def tokens (N t : 𝕜) : 𝕜 := c.flops t / (6 * N)

/-- Training throughput of a model with `N` parameters, in tokens per second. -/
def tokensPerSecond (N : 𝕜) : 𝕜 := c.rate / (6 * N)

/-- Time to train `N` parameters on `D` tokens. -/
def trainTime (N D : 𝕜) : 𝕜 := trainFlops N D / c.rate

/-- The cluster with `k` times as many devices. -/
def scaleDevices (k : 𝕜) : Cluster 𝕜 := { c with devices := k * c.devices }

/-- The cluster when time not spent computing is `ρ` times the computing time. -/
def withOverhead (ρ : 𝕜) : Cluster 𝕜 := { c with utilization := c.utilization / (1 + ρ) }

theorem tokens_eq (N t : 𝕜) : c.tokens N t = c.tokensPerSecond N * t := by
  unfold tokens tokensPerSecond flops
  ring

theorem trainFlops_tokens [CharZero 𝕜] {N : 𝕜} (hN : N ≠ 0) (t : 𝕜) :
    trainFlops N (c.tokens N t) = c.flops t := by
  unfold trainFlops tokens
  field_simp

theorem mul_tokens [CharZero 𝕜] {N : 𝕜} (hN : N ≠ 0) (t : 𝕜) : N * c.tokens N t = c.budget t := by
  unfold tokens budget
  field_simp

theorem flops_trainTime (hr : c.rate ≠ 0) (N D : 𝕜) :
    c.flops (c.trainTime N D) = trainFlops N D := by
  unfold flops trainTime
  field_simp

/-- **Devices and time are interchangeable.** -/
theorem flops_scaleDevices (k t : 𝕜) : (c.scaleDevices k).flops t = c.flops (k * t) := by
  unfold flops rate scaleDevices
  ring

theorem budget_scaleDevices (k t : 𝕜) : (c.scaleDevices k).budget t = k * c.budget t := by
  unfold budget
  rw [flops_scaleDevices]
  unfold flops
  ring

theorem budget_withOverhead (ρ t : 𝕜) :
    (c.withOverhead ρ).budget t = (1 + ρ)⁻¹ * c.budget t := by
  unfold budget flops rate withOverhead
  ring

/-- Peak rate of the whole cluster. -/
def peak : 𝕜 := c.devices * c.peakRate

/-- Training throughput, in tokens per second, when one token costs `f` operations. -/
def throughput (f : 𝕜) : 𝕜 := c.rate / f

end Cluster

/-- **Model FLOPs utilization** (Chowdhery et al., arXiv:2204.02311): the observed throughput
in tokens per second, relative to the throughput `peak / flopsPerToken` of a system running
at its peak rate. -/
def mfu (throughput flopsPerToken peak : 𝕜) : 𝕜 := throughput * flopsPerToken / peak

/-- The utilization of the cluster model is the model FLOPs utilization of its throughput. -/
theorem Cluster.mfu_throughput (c : Cluster 𝕜) {f : 𝕜} (hf : f ≠ 0) (hp : c.peak ≠ 0) :
    mfu (c.throughput f) f c.peak = c.utilization := by
  unfold mfu Cluster.throughput Cluster.rate
  unfold Cluster.peak at hp ⊢
  rw [div_mul_cancel₀ _ hf]
  exact mul_div_cancel_left₀ _ hp

/-- Utilization when a fraction `φ` of the operations runs at a rate `κ` times lower than
the peak rate, and the rest at the peak rate. -/
def twoRateUtilization (κ φ : 𝕜) : 𝕜 := 1 / (1 + (κ - 1) * φ)

/-- **Two-rate model.** If a fraction `φ` of `W` operations runs at the rate `R / κ` and the
rest at the rate `R`, the time is `W / R` divided by `twoRateUtilization κ φ`. -/
theorem twoRate_time {W R κ φ : 𝕜} (hR : R ≠ 0) :
    W * (1 - φ) / R + W * φ / (R / κ) = W / R / twoRateUtilization κ φ := by
  unfold twoRateUtilization
  field_simp
  ring

/-- The fraction of slow operations that produces a given utilization. -/
theorem twoRateUtilization_eq_iff {κ φ u : 𝕜} (hκ : κ - 1 ≠ 0) (hu : u ≠ 0)
    (h : 1 + (κ - 1) * φ ≠ 0) :
    twoRateUtilization κ φ = u ↔ φ = (1 / u - 1) / (κ - 1) := by
  unfold twoRateUtilization
  constructor
  · intro hφ
    field_simp at hφ ⊢
    linear_combination -hφ
  · intro hφ
    subst hφ
    field_simp at h ⊢
    ring

/-- Model FLOPs utilization in the two-rate model. A fraction `φ` of all operations is
outside matrix products and runs `κ` times slower; only the matrix products count as model
operations, so the utilization is `(1 - φ) / (1 + (κ - 1) · φ)`. -/
def twoRateMfu (κ φ : 𝕜) : 𝕜 := (1 - φ) / (1 + (κ - 1) * φ)

/-- **Model FLOPs utilization in the two-rate model.** The matrix-product operations
`W · (1 - φ)`, divided by the peak rate times the whole running time, equal
`twoRateMfu κ φ`. -/
theorem twoRate_mfu {W R κ φ : 𝕜} (hR : R ≠ 0) (hW : W ≠ 0) :
    W * (1 - φ) / (R * (W * (1 - φ) / R + W * φ / (R / κ))) = twoRateMfu κ φ := by
  unfold twoRateMfu
  have e : R * (W * (1 - φ) / R + W * φ / (R / κ)) = W * (1 + (κ - 1) * φ) := by
    field_simp
    ring
  rw [e, mul_div_mul_left _ _ hW]

/-- The share of slow operations that produces a given model FLOPs utilization. -/
theorem twoRateMfu_eq_iff {κ φ u : 𝕜} (h : 1 + (κ - 1) * φ ≠ 0) (hu : 1 + (κ - 1) * u ≠ 0) :
    twoRateMfu κ φ = u ↔ φ = (1 - u) / (1 + (κ - 1) * u) := by
  unfold twoRateMfu
  rw [div_eq_iff h, eq_div_iff hu]
  constructor <;> intro hφ <;> linear_combination -hφ

end Field

/-! ## The best loss reachable on a cluster -/

namespace Cluster

variable (c : Cluster ℝ) {l : LossLaw}

/-- **Lower bound.** Under the law `l`, every model trained on the cluster for time `t` has
loss at least the frontier value at the budget of the cluster. -/
theorem frontier_le_loss (h : l.Pos) {N t : ℝ} (hN : 0 < N) (hf : 0 < c.flops t) :
    l.frontier (c.budget t) ≤ l.loss N (c.tokens N t) := by
  have hD : 0 < c.tokens N t := div_pos hf (by positivity)
  have := LossLaw.frontier_le_loss h hN hD
  rwa [c.mul_tokens hN.ne'] at this

/-- **Attainment.** Training the closed-form optimal model size for time `t` reaches the
frontier value. -/
theorem loss_opt (h : l.Pos) {t : ℝ} (hf : 0 < c.flops t) :
    l.loss (l.optParams (c.budget t)) (c.tokens (l.optParams (c.budget t)) t) =
      l.frontier (c.budget t) := by
  have hK : 0 < c.budget t := div_pos hf (by norm_num)
  have hN := LossLaw.optParams_pos h hK
  have hD : c.tokens (l.optParams (c.budget t)) t = l.optTokens (c.budget t) := by
    have h1 := c.mul_tokens hN.ne' t
    have h2 := LossLaw.optParams_mul_optTokens h hK
    exact mul_left_cancel₀ hN.ne' (h1.trans h2.symm)
  rw [hD, LossLaw.loss_opt h hK]

/-- `k` times as many devices multiply the reducible loss on the frontier by
`k ^ (-α β / (α + β))`. -/
theorem reducibleFrontier_scaleDevices (l : LossLaw) {k t : ℝ} (hk : 0 ≤ k)
    (hK : 0 ≤ c.budget t) :
    l.reducibleFrontier ((c.scaleDevices k).budget t) =
      k ^ (-l.lossExponent) * l.reducibleFrontier (c.budget t) := by
  rw [budget_scaleDevices, LossLaw.reducibleFrontier_mul l hK hk]

/-- **Overhead changes the constant, not the exponent.** If time not spent computing is `ρ`
times the computing time, the reducible loss on the frontier is multiplied by
`(1 + ρ) ^ (α β / (α + β))`. -/
theorem reducibleFrontier_withOverhead (l : LossLaw) {ρ t : ℝ} (hρ : 0 ≤ ρ)
    (hK : 0 ≤ c.budget t) :
    l.reducibleFrontier ((c.withOverhead ρ).budget t) =
      (1 + ρ) ^ l.lossExponent * l.reducibleFrontier (c.budget t) := by
  have h1 : (0 : ℝ) ≤ 1 + ρ := by linarith
  rw [budget_withOverhead, LossLaw.reducibleFrontier_mul l hK (inv_nonneg.mpr h1),
    Real.inv_rpow h1, Real.rpow_neg h1, inv_inv]

end Cluster

/-! ## Costs beyond `6 · N` per token -/

namespace LossLaw

variable {l : LossLaw}

/-- **Lower bound for any cost that is at least `6 · N` per token.** If training `N`
parameters on `D` tokens costs at least `6 · N · D` and fits the budget `C`, the loss is at
least the frontier value at `C / 6`. -/
theorem frontier_le_loss_of_cost (h : l.Pos) {N D cost C : ℝ} (hN : 0 < N) (hD : 0 < D)
    (hcost : 6 * N ≤ cost) (hC : cost * D ≤ C) : l.frontier (C / 6) ≤ l.loss N D := by
  have hK : N * D ≤ C / 6 := by
    have := mul_le_mul_of_nonneg_right hcost hD.le
    linarith
  have h1 := reducibleFrontier_anti h (mul_pos hN hD) hK
  have h2 := frontier_le_loss h hN hD
  unfold frontier at h2 ⊢
  linarith

/-- **Upper bound for any cost that exceeds `6 · N` per token by at most the factor
`1 + ε`.** Some model fits the budget `C` and has reducible loss `(1 + ε) ^ (α β / (α + β))`
times the frontier value at `C / 6`. -/
theorem exists_loss_eq_of_cost_le (h : l.Pos) {C ε : ℝ} (hC : 0 < C) (hε : 0 ≤ ε)
    (cost : ℝ → ℝ) (hcost : ∀ N, 0 < N → cost N ≤ 6 * N * (1 + ε)) :
    ∃ N D, 0 < N ∧ 0 < D ∧ cost N * D ≤ C ∧
      l.loss N D = l.E + (1 + ε) ^ l.lossExponent * l.reducibleFrontier (C / 6) := by
  have h1 : (0 : ℝ) < 1 + ε := by linarith
  have hK : 0 < (1 + ε)⁻¹ * (C / 6) := by positivity
  refine ⟨l.optParams ((1 + ε)⁻¹ * (C / 6)), l.optTokens ((1 + ε)⁻¹ * (C / 6)),
    optParams_pos h hK, optTokens_pos h hK, ?_, ?_⟩
  · have hD := optTokens_pos h hK
    have hprod := optParams_mul_optTokens h hK
    calc cost (l.optParams ((1 + ε)⁻¹ * (C / 6))) * l.optTokens ((1 + ε)⁻¹ * (C / 6))
        ≤ 6 * l.optParams ((1 + ε)⁻¹ * (C / 6)) * (1 + ε) *
            l.optTokens ((1 + ε)⁻¹ * (C / 6)) :=
          mul_le_mul_of_nonneg_right (hcost _ (optParams_pos h hK)) hD.le
      _ = 6 * (1 + ε) * (l.optParams ((1 + ε)⁻¹ * (C / 6)) *
            l.optTokens ((1 + ε)⁻¹ * (C / 6))) := by ring
      _ = C := by
          rw [hprod]
          field_simp
  · rw [loss_opt h hK]
    unfold frontier
    rw [reducibleFrontier_mul l (by positivity) (inv_nonneg.mpr h1.le), Real.inv_rpow h1.le,
      Real.rpow_neg h1.le, inv_inv]

end LossLaw

/-! ## Utilization from the communication model -/

open RigorousNN.NN in
/-- For standard attention, when only the `4 · N ^ 2` elements of the score and probability
matrices are charged to slow memory, the fraction of time spent in matrix products is
`1 / (1 + bytes · R / (d · B))`. The whole traffic is treated in
`standardAttention_utilization_total`. -/
theorem standardAttention_utilization (hw : Hardware) (fmt : FloatFormat) {N d : ℕ}
    (hN : 0 < N) (hd : 0 < d) :
    hw.matmulTime (matmulFlops N d) /
        (hw.matmulTime (matmulFlops N d) + hw.commTime fmt (4 * N ^ 2)) =
      1 / (1 + (fmt.bytes : ℝ) * hw.matmulRate / ((d : ℝ) * hw.hbmBandwidth)) := by
  rw [← standard_comm_div_matmul hw fmt hN hd]
  have hm : 0 < hw.matmulTime (matmulFlops N d) := by
    unfold Hardware.matmulTime matmulFlops
    have := hw.matmulRate_pos
    have hN' : (0 : ℝ) < N := Nat.cast_pos.mpr hN
    have hd' : (0 : ℝ) < d := Nat.cast_pos.mpr hd
    push_cast
    positivity
  field_simp

open RigorousNN.NN in
/-- For standard attention with its whole traffic `4 · N · d + 4 · N ^ 2`, the fraction of
time spent in matrix products is `1 / (1 + bytes · R / (d · B) + bytes · R / (N · B))`. The
last term, due to the queries, keys, values and outputs, vanishes as the sequence grows. -/
theorem standardAttention_utilization_total (hw : Hardware) (fmt : FloatFormat) {N d : ℕ}
    (hN : 0 < N) (hd : 0 < d) :
    hw.matmulTime (matmulFlops N d) /
        (hw.matmulTime (matmulFlops N d) + hw.commTime fmt (standardTraffic N d)) =
      1 / (1 + (fmt.bytes : ℝ) * hw.matmulRate / ((d : ℝ) * hw.hbmBandwidth) +
        (fmt.bytes : ℝ) * hw.matmulRate / ((N : ℝ) * hw.hbmBandwidth)) := by
  have hB := hw.hbmBandwidth_pos
  have hR := hw.matmulRate_pos
  have hN' : (0 : ℝ) < N := Nat.cast_pos.mpr hN
  have hd' : (0 : ℝ) < d := Nat.cast_pos.mpr hd
  have hb : (0 : ℝ) ≤ fmt.bytes := Nat.cast_nonneg _
  unfold Hardware.matmulTime Hardware.commTime matmulFlops
  rw [standardTraffic_eq]
  push_cast
  have h1 : (0 : ℝ) < 4 * (N : ℝ) ^ 2 * d / hw.matmulRate +
      (4 * (N : ℝ) * d + 4 * (N : ℝ) ^ 2) * fmt.bytes / hw.hbmBandwidth := by positivity
  have h2 : (0 : ℝ) < 1 + (fmt.bytes : ℝ) * hw.matmulRate / ((d : ℝ) * hw.hbmBandwidth) +
      (fmt.bytes : ℝ) * hw.matmulRate / ((N : ℝ) * hw.hbmBandwidth) := by positivity
  rw [div_eq_div_iff h1.ne' h2.ne']
  field_simp
  ring

end Scaling
end RigorousNN
