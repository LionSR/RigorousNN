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
* `standardAttention_utilization` — for standard attention the fraction of time spent in
  matrix products is `1 / (1 + bytes · R / (d · B))`, with the ratio of
  `RigorousNN.NN.standard_comm_div_matmul`.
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

end Cluster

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

/-! ## Utilization from the communication model -/

open RigorousNN.NN in
/-- For standard attention, the fraction of time spent in matrix products, when the score
and probability matrices are moved through slow memory without overlap, is
`1 / (1 + bytes · R / (d · B))`. -/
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

end Scaling
end RigorousNN
