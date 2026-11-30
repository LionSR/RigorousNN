# RigorousNN: Machine-checked neural-network theory in Lean 4

[![CI](https://github.com/LionSR/RigorousNN/actions/workflows/ci.yml/badge.svg)](https://github.com/LionSR/RigorousNN/actions/workflows/ci.yml)
[![Website](https://img.shields.io/badge/Website-sirui--lu.com%2FRigorousNN-2c557d.svg)](https://sirui-lu.com/RigorousNN/)
[![Lean](https://img.shields.io/endpoint?url=https://sirui-lu.com/RigorousNN/badges/lean.json)](lean-toolchain)
[![sorries](https://img.shields.io/endpoint?url=https://sirui-lu.com/RigorousNN/badges/sorries.json)](scripts/check_no_admissions.py)
[![axioms](https://img.shields.io/endpoint?url=https://sirui-lu.com/RigorousNN/badges/axioms.json)](scripts/check_axioms.py)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

[**Neural networks**](#neural-networks)
| [**Quantum states & tensor networks**](#quantum-states-and-tensor-networks)
| [**What does it look like?**](#what-does-rigorousnn-look-like)
| [**Quick start**](#quick-start)
| [**Blueprint**](https://sirui-lu.com/RigorousNN/blueprint/)

RigorousNN is a Lean 4 formalization of neural-network expressivity and quantum many-body state representations, built over [Mathlib](https://github.com/leanprover-community/mathlib4), [QICLean](https://github.com/LionSR/QICLean), and [TNLean](https://github.com/LionSR/TNLean). The project checks every proof for **zero `sorry`** and **only standard foundational axioms** (`propext`, `Classical.choice`, `Quot.sound`).

## Neural networks

![Neural networks: universal approximation, depth, attention, and computation](docs/assets/nn-theory.svg)

* **Approximation, depth, and sample complexity** ([`RigorousNN/FNN`](RigorousNN/FNN/LLPS.lean), [`MinWidthUAT`](RigorousNN/FNN/MinWidthUAT.lean), [`YarotskySobolev`](RigorousNN/FNN/YarotskySobolev.lean), [`FourierBarron`](RigorousNN/FNN/FourierBarron.lean), [`SuperConvergence`](RigorousNN/FNN/SuperConvergence.lean)) — Cybenko, ReLU, Leshno–Lin–Pinkus–Schocken (iff non-polynomial), $L^p(\mu)$, $C^1$ derivatives, classical Fourier Barron $r C_f / \sqrt{m}$ $L^2$ rates, exact minimum-width $d + 1$ ReLU MLP UAT (width 2 in 1D), multivariate Yarotsky $O(\varepsilon^{-d/s}\log(1/\varepsilon))$ smooth approximation, Yarotsky bit-extraction $O(L/N^2)$ super-convergence beating shallow $\Omega(1/m)$, Telgarsky/Yarotsky depth separations, finite-sample interpolation thresholds, and minimax Lipschitz recovery.
* **Native neural-network layer library & separations** ([`Layer`](RigorousNN/NN/Layer.lean), [`Softplus`](RigorousNN/NN/Softplus.lean), [`Attention`](RigorousNN/NN/Attention.lean), [`Recurrent`](RigorousNN/NN/Recurrent.lean), [`Lipschitz`](RigorousNN/NN/Lipschitz.lean), [`Loss`](RigorousNN/NN/Loss.lean), [`Expressivity`](RigorousNN/NN/Expressivity.lean)) — single native `Layer` and `SeqLayer` hierarchy covering dense layers, modern activations (`SiLU`, `ELU`, `GELU`, `LogSoftmax`, uniform ReLU→softplus smoothing and exact balanced log-sum-exp trees), `LayerNorm`, `RMSNorm`, `GroupNorm`, `BatchNorm` (with exact Linear+BN folding), `GLU`/`SwiGLU`/`GeGLU`/`ReGLU`, `MaxPool`/`AvgPool`, causal and circular `Conv1D`, `GQA`/`MQA`, split-half `RoPE` attention, `RNN`/`GRU`/`LSTM` scan cells, Pre-/Post-Norm and LLaMA blocks, sharp $\ell_\infty$ Lipschitz calculus, Gibbs' inequality and exact Fréchet gradients ($\nabla \mathrm{CE} = \mathrm{softmax} - p$), and exact native architectural separations (`SwiGLU`/`GeGLU`/`ReGLU` vs. ReLU, width-1 ResNet vs. width-1 MLP, `RMSNorm` vs. `LayerNorm`, depth-1 Maxout, and RoPE/Conv1D/RNN vs. position-free attention).
* **Attention computation, FlashAttention, and scaling laws** ([`FlashAttention`](RigorousNN/NN/FlashAttention.lean), [`AttentionCost`](RigorousNN/NN/AttentionCost.lean), [`FrozenAttentionAdapter`](RigorousNN/Autoregressive/FrozenAttentionAdapter.lean), [`UniversalGrid`](RigorousNN/Autoregressive/UniversalGrid.lean), [`Scaling.Law`](RigorousNN/Scaling/Law.lean)) — exact blockwise online softmax and split-key recombination, HBM traffic vs. compute ratios against A100 benchmarks, exact frozen-head LoRA rank/KL bounds, ALiBi streaming caches, in-context Chebyshev ridge regression, Turing-complete looped and autoregressive decoders, compute-optimal scaling frontiers ($N^* \propto K^{\beta/(\alpha+\beta)}$), and algebraic checks of GPT-3, Chinchilla, PaLM, LLaMA, and DeepSeek tables.
* **Attention as associative memory and renormalization as a hidden layer** ([`Hopfield`](RigorousNN/NN/Hopfield.lean), [`Renormalization`](RigorousNN/RBM/Renormalization.lean)) — one softmax read lowers the dense associative memory energy by at least $\tfrac12\|T\xi-\xi\|^2$; for $\pm1$ patterns at Hamming distance $D$ from the target, one step recovers every sign when $(N-1)e^{-2\beta(D-2\rho)}<1$, with a matching converse at $\rho=0$ and exponentially many patterns from a Gilbert–Varshamov code; summing out the hidden layer of a nearest-neighbour spin RBM is exact decimation of the Ising chain, $\tanh K'=\tanh^2K$.
* **Representation after a query is revealed.** For scalar softmax with keys $0,\ldots,n-1$, on any infinite set of distinct queries, a linear value cache $A$ and $r$ adaptive reads suffice for exact answers if and only if $\operatorname{rank}(A)+r\ge n$. At each positive tolerance, bounded scores and values admit moment caches of length-independent width. [Theorems and assumptions](docs/post-query-evidence.md) · [Exact attention](RigorousNN/Autoregressive/Evidence/ScalarAttentionComparison.lean) · [Approximate attention](RigorousNN/Autoregressive/Evidence/ScalarSoftmaxApproximation.lean)

## Quantum states and tensor networks

![Quantum many-body states: tensor networks, Boltzmann machines, and neural ansatzes](docs/assets/quantum-tn-map.svg)

* **Boltzmann machines and quantum states** ([`RBM`](RigorousNN/RBM/Entanglement.lean), [`Stabilizer`](RigorousNN/Stabilizer/Clifford.lean), [`SBS`](RigorousNN/SBS/Hierarchy.lean), [`DBM`](RigorousNN/DBM/GroundState.lean), [`SquareLatticeGroundState`](RigorousNN/DBM/SquareLatticeGroundState.lean), [`ConstructiveDBM`](RigorousNN/ConstructiveDBM/Strang.lean)) — exact complex RBM universality, area and volume laws, Pauli and XS-stabilizers, EPS/SBS/DBM inclusions, quantum circuits, general-graph and 2D open square-lattice PEPS $\to$ polynomial DBM bridge (end-to-end in Lean from `TNLean`'s 2D gapped ground-state PEPS theorem), gapped ground states, and constructive Strang TFI / Heisenberg DBMs.
* **Tensor networks, neural tensor contractions, tensorial RNNs, and Transformer NQS** ([`NTC`](RigorousNN/NTC/TensorContraction.lean), [`ChainGroundState`](RigorousNN/NTC/ChainGroundState.lean), [`TensorialRNN`](RigorousNN/Autoregressive/TensorialRNN.lean), [`TransformerOneHead`](RigorousNN/Autoregressive/TransformerOneHead.lean), [`TreeRankWidth`](RigorousNN/Autoregressive/TreeRankWidth.lean), [`ReLUCompiler`](RigorousNN/Autoregressive/ReLUCompiler.lean)) — Sharir–Shashua–Carleo log-space softplus compilation of complex arithmetic circuits and MPS (sequential & $O(\log N)$-depth parallel contractions with fidelity guarantees and depth-1 softplus volume-law separation from MPS), end-to-end 1D gapped local Hamiltonian ground states from `TNLean` into ReLU FNNs, linear tensorial RNNs, 2-layer DBMs, and pure softplus NQS, exact open-MPS $\cong$ 1D linear tensorial RNN bijection, canonical MPS to autoregressive RNNs, exact 1-head softmax graph and stabilizer states, rank-width optimal bonds, ReLU compilers for MPS and binary TTN, and exponential ReLU/Transformer separations against MPS and TTN.
* **Nodes of Boltzmann machine wavefunctions.** Across any bipartition the zero set of an RBM with $m$ hidden units is a union of $m$ sets defined by equality of two labels. Lindsey's lemma then gives $2^L\le 4m^2$ for every RBM proportional to $|+\rangle^{\otimes 2L}-\prod_r CZ_{r,L+r}|+\rangle^{\otimes 2L}$, for arbitrary complex weights. The same state is a two-hidden-layer DBM with $O(L)$ units and, after reordering, an MPS of bond dimension three. In the other direction, the indicator of a particle-number sector is an RBM with logarithmically many hidden units, and at half filling on $2L$ qubits $m$ hidden units suffice if and only if $L<2^m$. [Statements, limits and open problems](docs/nodal-structure.md) · [Node bound](RigorousNN/RBM/NodalStructure.lean) · [Sectors](RigorousNN/RBM/SectorProjection.lean) · [MPS](RigorousNN/RBM/OpenMPSSeparation.lean) · [DBM](RigorousNN/DBM/SuperpositionSeparation.lean)
* **Born tensor cuts.** Distinguishability lower-bounds the bond needed for independent conditional readouts across a single open MPS cut. Partial Fourier matrices attain the optimal worst-case copying probability through a rank-bounded cut. [Cut bound and construction](RigorousNN/Autoregressive/Evidence/BornDistinguishability.lean) A Born cut of bond dimension $n+1$ realizes a distribution for which every nonnegative latent-variable factorization with the same support needs $(3/2)^n$ hidden states. [Born machines versus hidden Markov models](RigorousNN/Autoregressive/Evidence/BornNonnegativeRank.lean)

For full proofs, citations, and model assumptions, see the [Web Blueprint](https://sirui-lu.com/RigorousNN/blueprint/), [PDF Monograph](https://sirui-lu.com/RigorousNN/blueprint.pdf), [Dependency Graph](https://sirui-lu.com/RigorousNN/blueprint/dep_graph_document.html), [Paper-Gap Notes](https://sirui-lu.com/RigorousNN/paper-gaps/), and the literature guides ([representation](docs/representation-literature.md) · [practical](docs/practical-representation-literature.md)).

## What does RigorousNN look like?

Universal approximation characterization ([`RigorousNN/FNN/LLPS.lean`](RigorousNN/FNN/LLPS.lean)):

```lean
theorem llps_uat {σ : ℝ → ℝ} (hσ : Continuous σ) :
    (∀ (d : ℕ), 1 ≤ d → ∀ (K : Set (Fin d → ℝ)), IsCompact K →
      ∀ (f : (Fin d → ℝ) → ℝ), ContinuousOn f K → ∀ {ε : ℝ}, 0 < ε →
        ∃ u ∈ fnnSpace d σ, ∀ x ∈ K, |f x - u x| < ε) ↔
    ¬ ∃ p : Polynomial ℝ, ∀ t : ℝ, σ t = p.eval t
```

Unconditional entanglement separation between RBMs and periodic MPS ([`RigorousNN/RBM/Entanglement.lean`](RigorousNN/RBM/Entanglement.lean)):

```lean
theorem rbm_volumeLaw_exceeds_mps {L D : ℕ} (hDL : D ^ 2 < 2 ^ L) :
    ∃ rbm : BinaryRBM (2 * L) L,
      ∀ (T : MPSTensor 2 D) (c : ℂ),
        ∃ v : Fin (2 * L) → Fin 2, rbm.eval v ≠ c * T.mpv v
```

Composing layers in [`RigorousNN/NN/Layer.lean`](RigorousNN/NN/Layer.lean):

```lean
import RigorousNN.NN.Layer
open RigorousNN.NN
open scoped RigorousNN.NN.Layer

noncomputable example {d m : ℕ} (W₁ : Fin m → Fin d → ℝ) (b₁ : Fin m → ℝ)
    (W₂ : Fin m → Fin m → ℝ) (b₂ : Fin m → ℝ) (c : Fin 1 → Fin m → ℝ) : Layer d 1 :=
  Layer.dense W₁ b₁ ⨟ Layer.relu ⨟ Layer.residual (Layer.dense W₂ b₂ ⨟ Layer.relu) ⨟ Layer.linear c
```

## Quick start

Install [`elan`](https://github.com/leanprover/elan) and Python 3.10+ (pinned to Lean / Mathlib `v4.36.0-rc1`), fetch the Mathlib cache, and verify:

```sh
lake exe cache get
lake build
python3 scripts/check_no_admissions.py
python3 scripts/check_axioms.py
```

<details>
<summary>Runnable exact-arithmetic examples (6 Lean scripts)</summary>

```sh
lake env lean --run scripts/run_graph_attention.lean     # 1-head de Bruijn state on all 256 configs
lake env lean --run scripts/run_grid_example.lean        # 3-head softmax Turing-machine rollout (16 tokens)
lake env lean --run scripts/run_looped_tape.lean         # Tied looped-attention tape updates vs reference TM
lake env lean --run scripts/run_looped_scan.lean         # Log-depth causal attention automaton prefix scan
lake env lean --run scripts/run_ridge_attention.lean     # Shared linear attention vs Chebyshev ridge bound
lake env lean scripts/check_streaming_decoder.lean       # Rational streaming attention cache verification
```

</details>

<details>
<summary>Blueprint build &amp; chapter index (Chapters 1–10)</summary>

```sh
python3 -m unittest discover -s scripts -p test_verification_guards.py
texra-blueprint bbl
(cd blueprint && texra-blueprint web && leanblueprint pdf && leanblueprint checkdecls)
texra-blueprint paper-gaps check
```

| Ch. | Topic | Directory |
| :-: | --- | --- |
| 1 | Feedforward UAT, sharp quantitative rates, depth separations &amp; ReLU tensor compilers | `RigorousNN/FNN/` |
| 2 | RBM universal approximation, exact complex universality, area &amp; volume laws | `RigorousNN/RBM/` |
| 3 | Stabilizer, XS-stabilizer, hypergraph, toric code, 2D CZX &amp; 1D AKLT RBMs | `RigorousNN/Stabilizer/` |
| 4 | Entangled Plaquette States, String-Bond States, Jastrow, Laughlin &amp; DBM hierarchy | `RigorousNN/SBS/` |
| 5 | Deep Boltzmann machines for quantum circuits, MPS/PEPS &amp; gapped ground states | `RigorousNN/DBM/` |
| 6 | Constructive exact DBM imaginary-time evolution (Strang TFI &amp; 1d-3h Heisenberg) | `RigorousNN/ConstructiveDBM/` |
| 7 | Autoregressive NQS, Neural Tensor Contractions, Tensorial RNNs &amp; Transformer QS | `RigorousNN/Autoregressive/`, `RigorousNN/NTC/` |
| 8 | Native neural-network layers, Lipschitz bounds, losses, separations &amp; FlashAttention | `RigorousNN/NN/`, `RigorousNN/Benchmarks/` |
| 9 | Attention computation, LoRA, in-context ridge, streaming caches &amp; TM decoders | `RigorousNN/Autoregressive/` |
| 10 | Scaling laws, compute budgets &amp; comparison with published model tables | `RigorousNN/Scaling/` |

</details>

## License

Licensed under the [Apache License 2.0](LICENSE). Started from [oh-my-formalization](https://github.com/LionSR/oh-my-formalization).
