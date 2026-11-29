<div align="center">

# RigorousNN

**Machine-checked Lean 4 theory of neural-network approximation, quantum many-body states, tensor networks, and Transformers.**

[![CI](https://github.com/LionSR/RigorousNN/actions/workflows/ci.yml/badge.svg)](https://github.com/LionSR/RigorousNN/actions/workflows/ci.yml)
[![Website](https://img.shields.io/badge/Website-sirui--lu.com%2FRigorousNN-2c557d.svg)](https://sirui-lu.com/RigorousNN/)
[![Lean](https://img.shields.io/endpoint?url=https://sirui-lu.com/RigorousNN/badges/lean.json)](lean-toolchain)
[![sorries](https://img.shields.io/endpoint?url=https://sirui-lu.com/RigorousNN/badges/sorries.json)](scripts/check_no_admissions.py)
[![axioms](https://img.shields.io/endpoint?url=https://sirui-lu.com/RigorousNN/badges/axioms.json)](scripts/check_axioms.py)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

[**Web Blueprint**](https://sirui-lu.com/RigorousNN/blueprint/) ·
[**Dependency Graph**](https://sirui-lu.com/RigorousNN/blueprint/dep_graph_document.html) ·
[**PDF Monograph**](https://sirui-lu.com/RigorousNN/blueprint.pdf) ·
[**Paper-Gap Notes**](https://sirui-lu.com/RigorousNN/paper-gaps/)

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/overview-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/overview-light.svg">
  <img alt="RigorousNN four-pillar overview" src="docs/assets/overview-light.svg" width="100%">
</picture>

</div>

---

**RigorousNN** formalizes classical and modern neural-network expressivity alongside quantum many-body state representations in Lean 4, built over [Mathlib](https://github.com/leanprover-community/mathlib4), [QICLean](https://github.com/LionSR/QICLean), and [TNLean](https://github.com/LionSR/TNLean). Every theorem is machine-checked with **zero `sorry`**, **zero custom axioms** (`propext`, `Classical.choice`, `Quot.sound` only), and an automatically verified web & PDF blueprint.

## Expressive Power & Separations

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hierarchy-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/hierarchy-light.svg">
    <img alt="Proven expressive power hierarchy and exponential separations" src="docs/assets/hierarchy-light.svg" width="100%">
  </picture>
</p>

## Headline Results

### 1. Approximation, Depth & Sample Complexity

| Result | Sharp Bound / Statement | Lean Proof |
| --- | --- | --- |
| **Universal approximation** | Cybenko, ReLU, LLPS (iff non-polynomial), $L^p(\mu)$, $C^1$ derivatives, Barron $O(B/\sqrt{m})$ | [`LLPS`](RigorousNN/FNN/LLPS.lean) · [`UATVariants`](RigorousNN/FNN/UATVariants.lean) |
| **Depth separation** | $(m+1)^L$ region bound; Telgarsky ($L^\infty$ & $L^1$) and Yarotsky $O(\log\tfrac{1}{\varepsilon})$ $x^2, xy$ gaps | [`DepthSeparation`](RigorousNN/FNN/DepthSeparation.lean) · [`DeepSquare`](RigorousNN/FNN/DeepSquare.lean) |
| **Finite-sample threshold** | Exact width-$N$ interpolation iff non-polynomial or degree $\ge N - 1$ | [`FiniteSampleThreshold`](RigorousNN/FNN/FiniteSampleThreshold.lean) |
| **Noisy minimax recovery** | Sharp Lipschitz bound $L\,\mathrm{dist}(x,S)+\eta$ with $\le 48\max(1,d)N$ ReLU units | [`OptimalRecovery`](RigorousNN/FNN/OptimalRecovery.lean) · [`IntrinsicCubeRecovery`](RigorousNN/FNN/IntrinsicCubeRecovery.lean) |

### 2. Quantum Many-Body States & Boltzmann Machines

| Result | Sharp Bound / Statement | Lean Proof |
| --- | --- | --- |
| **Exact RBM universality** | Zero-error complex RBM for all $n$-qubit states; $2(2^n-n-1)$ when nonvanishing | [`Entanglement`](RigorousNN/RBM/Entanglement.lean) · [`RBM.UAT`](RigorousNN/RBM/UAT.lean) |
| **RBM entanglement & MPS gap** | Exact area law $\le 2^{|\mathcal{B}(S)|}$; $L$-unit volume-law RBM beats periodic MPS ($D^2 < 2^L$) | [`Entanglement`](RigorousNN/RBM/Entanglement.lean) |
| **Stabilizer & topological RBMs** | Pauli ($\le \binom{n}{2}+n$), XS-stabilizers ($\le 2\binom{n}{3}+\binom{n}{2}+n$), hypergraphs, CZX, AKLT, Laughlin | [`Clifford`](RigorousNN/Stabilizer/Clifford.lean) · [`XSStabilizer`](RigorousNN/Stabilizer/XSStabilizer.lean) · [`Jastrow`](RigorousNN/SBS/Jastrow.lean) |
| **Ansatz hierarchy & DBMs** | Exact $\mathrm{SRBM}\!\subset\!\mathrm{EPS}\!\subset\!\mathrm{DBM}$ & $\mathrm{RBM}\!\subset\!\mathrm{SBS}\!\subset\!\mathrm{DBM}$; circuits, PEPS & gapped ground states | [`Hierarchy`](RigorousNN/SBS/Hierarchy.lean) · [`Circuits`](RigorousNN/DBM/Circuits.lean) · [`GroundState`](RigorousNN/DBM/GroundState.lean) |
| **Constructive imaginary time** | Exact 1st- & merged 2nd-order Strang TFI ($O(\tau^3/K^2)$) and 1d-3h Heisenberg DBMs | [`TFI`](RigorousNN/ConstructiveDBM/TFI.lean) · [`Heisenberg`](RigorousNN/ConstructiveDBM/Heisenberg.lean) · [`Strang`](RigorousNN/ConstructiveDBM/Strang.lean) |

### 3. Tensor Networks, Tensorial RNNs & ReLU Compilers

| Result | Sharp Bound / Statement | Lean Proof |
| --- | --- | --- |
| **MPS $\cong$ Tensorial RNN** | Exact zero-overhead bijection at hidden dim $D$; right-canonical MPS $\to$ exact AR RNN ($D$) | [`TensorialRNN`](RigorousNN/Autoregressive/TensorialRNN.lean) |
| **Optimal bond & rank-width** | Exact minimal bond $=$ max prefix Schmidt rank; graph MPS/TTN optimal bonds $= 2^{\mathrm{lrw}(G)}, 2^{\mathrm{rw}(G)}$ | [`MinimalBond`](RigorousNN/Autoregressive/MinimalBond.lean) · [`TreeRankWidth`](RigorousNN/Autoregressive/TreeRankWidth.lean) |
| **ReLU beats all MPS & TTN** | 3-layer sparse ReLU ($\le 20n$ weights) on de Bruijn ($n=65{,}536$) forces TTN error $\ge \frac12$ for $D \le 2^{227}$ | [`SparseReLU`](RigorousNN/Autoregressive/SparseReLU.lean) · [`DeBruijnState`](RigorousNN/Autoregressive/DeBruijnState.lean) |
| **MPS & TTN $\to$ ReLU** | Exact ReLU network of width $4D+3$ for open MPS; logarithmic-depth $\ell^2$ compiler for binary TTN | [`ReLUCompiler`](RigorousNN/Autoregressive/ReLUCompiler.lean) · [`TreeDyadicCompiler`](RigorousNN/Autoregressive/TreeDyadicCompiler.lean) |

### 4. Attention, Adaptation, Streaming & Computation

| Result | Sharp Bound / Statement | Lean Proof |
| --- | --- | --- |
| **1-head Transformer QS** | **1 softmax head** realizes every graph, Pauli stabilizer & volume-law state (optimal: 0 heads $\Rightarrow$ product) | [`TransformerOneHead`](RigorousNN/Autoregressive/TransformerOneHead.lean) · [`Transformer`](RigorousNN/Autoregressive/Transformer.lean) |
| **Frozen-head LoRA** | Exact subspace feasibility, minimum LoRA rank $=$ log-odds residual rank, spectral KL bounds | [`FrozenAttentionAdapter`](RigorousNN/Autoregressive/FrozenAttentionAdapter.lean) · [`AdapterCrossEntropy`](RigorousNN/Autoregressive/AdapterCrossEntropy.lean) |
| **In-context ridge & streaming** | 2 tied linear heads hit minimax Chebyshev rate; ALiBi finite-state caches & GQA / delta-rule lower bounds | [`ChebyshevMinimax`](RigorousNN/Autoregressive/ChebyshevMinimax.lean) · [`DiscountedCache`](RigorousNN/Autoregressive/DiscountedCache.lean) · [`DeltaWidth`](RigorousNN/Autoregressive/DeltaWidth.lean) |
| **Softmax vs. linear & collapse** | 1 softmax head needs $\Omega(n)$ linear cache; exact $V\tanh(QK/4)$ collapse & causal exact-vs-approx gap | [`StableAttentionSeparation`](RigorousNN/Autoregressive/StableAttentionSeparation.lean) · [`PureAttentionStack`](RigorousNN/Autoregressive/PureAttentionStack.lean) · [`CausalApproximationGap`](RigorousNN/Autoregressive/CausalApproximationGap.lean) |
| **Turing-complete Transformers** | Looped scalar softmax & 3-head autoregressive decoders simulate arbitrary partial-recursive programs | [`LoopedScalarInterpreter`](RigorousNN/Autoregressive/LoopedScalarInterpreter.lean) · [`UniversalGrid`](RigorousNN/Autoregressive/UniversalGrid.lean) |

> Detailed hypotheses, citations, and model assumptions live in the [**Blueprint**](https://sirui-lu.com/RigorousNN/blueprint/), the [representation literature guide](docs/representation-literature.md), and the [practical representation guide](docs/practical-representation-literature.md).

## Typed Composable Layer DSL

[`RigorousNN.NN`](RigorousNN/NN/Layer.lean) provides typed feedforward and sequence layers (`dense`, `relu`, `softmax`, `layerNorm`, `residual`, `AttentionHead`, `transformerBlock`) so network depth, width, continuity, causality, and permutation equivariance are proved by structural induction:

```lean
import RigorousNN.NN.Layer
import RigorousNN.NN.Attention
open RigorousNN.NN
open scoped RigorousNN.NN.Layer

-- Sequential(Linear(d, m), ReLU, residual(Linear(m, m), ReLU), Linear(m, 1))
noncomputable example {d m : ℕ} (W₁ : Fin m → Fin d → ℝ) (b₁ : Fin m → ℝ)
    (W₂ : Fin m → Fin m → ℝ) (b₂ : Fin m → ℝ) (c : Fin 1 → Fin m → ℝ) : Layer d 1 :=
  Layer.dense W₁ b₁ ⨟ Layer.relu ⨟ Layer.residual (Layer.dense W₂ b₂ ⨟ Layer.relu) ⨟ Layer.linear c
```

## Quick Start

Requires [`elan`](https://github.com/leanprover/elan) and Python 3.10+ (pinned to Lean / Mathlib `v4.36.0-rc1`):

```sh
lake exe cache get
lake build
python3 scripts/check_no_admissions.py
python3 scripts/check_axioms.py
```

<details>
<summary><b>Runnable exact-arithmetic Lean demos (6 scripts)</b></summary>

```sh
lake env lean --run scripts/run_graph_attention.lean     # 1-head de Bruijn graph state on all 256 configs
lake env lean --run scripts/run_grid_example.lean        # 3-head softmax Turing-machine rollout (16 tokens)
lake env lean --run scripts/run_looped_tape.lean         # Tied looped-attention tape updates vs reference TM
lake env lean --run scripts/run_looped_scan.lean         # Log-depth causal attention finite-automaton prefix scan
lake env lean --run scripts/run_ridge_attention.lean     # Shared linear attention vs exact Chebyshev ridge error
lake env lean scripts/check_streaming_decoder.lean       # Rational streaming attention cache verification
```

</details>

<details>
<summary><b>Blueprint & verification commands</b></summary>

```sh
python3 -m unittest discover -s scripts -p test_verification_guards.py
python3 scripts/fetch_sources.py                         # Optional: local arXiv sources (gitignored)
texra-blueprint bbl
(cd blueprint && texra-blueprint web && leanblueprint pdf && leanblueprint checkdecls)
texra-blueprint paper-gaps check
```

</details>

<details>
<summary><b>Blueprint chapter index (Chapters 1–9)</b></summary>

| Ch. | Topic | Primary Modules |
| :-: | --- | --- |
| 1 | FNN universal approximation, depth separations, sample complexity & ReLU tensor compilers | `RigorousNN/FNN/` |
| 2 | Restricted Boltzmann machine UAT, exact complex universality, area law & volume-law MPS separation | `RigorousNN/RBM/` |
| 3 | Stabilizer, XS-stabilizer, hypergraph, toric code, 2D CZX & 1D AKLT RBM states | `RigorousNN/Stabilizer/` |
| 4 | Entangled Plaquette States, String-Bond States, Jastrow, Majumdar–Ghosh, Laughlin & DBM hierarchy | `RigorousNN/SBS/` |
| 5 | Deep Boltzmann machines for quantum circuits, MPS/PEPS & gapped local-Hamiltonian ground states | `RigorousNN/DBM/` |
| 6 | Constructive exact DBM imaginary-time evolution (1st-order & Strang TFI, 1d-3h Heisenberg) | `RigorousNN/ConstructiveDBM/` |
| 7 | Autoregressive NQS, Tensorial RNNs, optimal 1-head Transformer QS & tensor-network separations | `RigorousNN/Autoregressive/` |
| 8 | Composable neural-network layers (`Layer`, `SeqLayer`, activations, normalization & attention) | `RigorousNN/NN/` |
| 9 | Attention computation, LoRA adaptation, in-context ridge regression, streaming caches & TM interpreters | `RigorousNN/Autoregressive/` |

</details>

---

Licensed under the [Apache License 2.0](LICENSE). Started from [oh-my-formalization](https://github.com/LionSR/oh-my-formalization).
