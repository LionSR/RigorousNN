# RigorousNN

[![CI](https://github.com/LionSR/RigorousNN/actions/workflows/ci.yml/badge.svg)](https://github.com/LionSR/RigorousNN/actions/workflows/ci.yml)
[![Website](https://img.shields.io/badge/Website-sirui--lu.com%2FRigorousNN-2c557d.svg)](https://sirui-lu.com/RigorousNN/)
[![Lean](https://img.shields.io/endpoint?url=https://sirui-lu.com/RigorousNN/badges/lean.json)](lean-toolchain)
[![sorries](https://img.shields.io/endpoint?url=https://sirui-lu.com/RigorousNN/badges/sorries.json)](scripts/check_no_admissions.py)
[![axioms](https://img.shields.io/endpoint?url=https://sirui-lu.com/RigorousNN/badges/axioms.json)](scripts/check_axioms.py)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

A Lean 4 formalization of universal approximation theorems for feedforward neural networks (FNNs) and restricted Boltzmann machines (RBMs) and exact, tight neural-network representations of quantum many-body states (RBMs, DBMs, Tensorial RNNs, and Causal Transformers), built over [Mathlib](https://github.com/leanprover-community/mathlib4), [QICLean](https://github.com/LionSR/QICLean), and [TNLean](https://github.com/LionSR/TNLean).

Website: [sirui-lu.com/RigorousNN](https://sirui-lu.com/RigorousNN/) ([blueprint](https://sirui-lu.com/RigorousNN/blueprint/), [dependency graph](https://sirui-lu.com/RigorousNN/blueprint/dep_graph_document.html), [PDF](https://sirui-lu.com/RigorousNN/blueprint.pdf), [paper gaps](https://sirui-lu.com/RigorousNN/paper-gaps/)).

## Scope and sources

This repository unifies seven core pillars in a single Lean 4 library and blueprint:

1. **Feedforward Neural Network UAT & Variants** — Cybenko (1989), Hornik–Stinchcombe–White (1990), Hornik (1991), Leshno–Lin–Pinkus–Schocken (1993), Barron (1993), Pinkus (1999): uniform ($C(K)$), vector/complex, $L^p(\mu)$, $C^1$ simultaneous derivative, Barron–Maurey dimension-independent $O(B/\sqrt{m})$ $L^2$, quantitative 1D $\operatorname{ReLU}$, arbitrary-depth compositional $\operatorname{ReLU}$ UATs, exact zero-error finite-width representations of $n$-qubit quantum states, and depth-versus-width theory for $\operatorname{ReLU}$ networks — Telgarsky (2016), Yarotsky (2017), Zhang et al. (2017): the $(m+1)^L$ linear-region bound, exponential depth separation for sawtooth functions, width-one non-universality, $O(\log(1/\varepsilon))$-size deep approximation of $x^2$ and $xy$ with a bounded-depth lower bound, depth separation in mean absolute error, the exact identification of one-variable shallow $\operatorname{ReLU}$ networks with piecewise-affine functions, width-$4$ deep narrow universal approximation, exact memorization of $n$ samples with $n$ neurons, and exact deep $\operatorname{ReLU}$ networks for matrix-product recurrences.
2. **RBM Universality & Entanglement Capacity** — Le Roux & Bengio (2008), Montúfar & Ay (2011), Carleo & Troyer (2017, [arXiv:1606.02318](https://arxiv.org/abs/1606.02318)), Deng, Li & Das Sarma (PRX 2017, [arXiv:1701.04844](https://arxiv.org/abs/1701.04844)): binary/spin RBM equivalence, classical $\ell^1$/KL UAT, exact complex RBM universality for arbitrary $n$-qubit states (with zeros, tight $2(2^n - n - 1)$ bound for nonvanishing states), exact RBM entanglement area law, and unconditional volume-law separation from periodic MPS.
3. **Stabilizer, XS-Stabilizer, Hypergraph, and Topological RBM States** — Dehaene & De Moor (2003), Ni, Buerschaper & Van den Nest (JMP 2015, [arXiv:1404.5327](https://arxiv.org/abs/1404.5327)), Lu, Gao & Duan (PRB 2019, [arXiv:1810.02352](https://arxiv.org/abs/1810.02352)): exact $\le \binom{n}{2} + n$ hidden-unit RBMs for all Pauli stabilizer states (with Pauli-stabilizer unique-eigenstate bridge), exact $\le 2\binom{n}{3} + \binom{n}{2} + n$ RBMs for regular XS-stabilizer states, general $k$-hypergraph states, toric code, 2D CZX, unary $W$-state, and periodic 1D AKLT MPS.
4. **RBM $\leftrightarrow$ EPS, String-Bond States, Jastrow & Ansatz Hierarchy** — Glasser, Pancotti, August, Rodríguez & Cirac (PRX 2018, [arXiv:1710.04045](https://arxiv.org/abs/1710.04045)): exact inclusions $\mathrm{SRBM} \subseteq \mathrm{EPS} \subseteq \mathrm{DBM}$ and $\mathrm{RBM} \subseteq \mathrm{SBS} \subseteq \mathrm{DBM}$, exact ($\le 2\binom{n}{2}$) and approximate ($\binom{n}{2}$) RBM representations of arbitrary Jastrow wavefunctions (including zeros), Majumdar–Ghosh dimers, and the lattice Kalmeyer–Laughlin chiral state.
5. **Deep Boltzmann Machines for Quantum Circuits, Tensor Networks & Ground States** — Gao & Duan (Nat. Commun. 2017, [arXiv:1701.05039](https://arxiv.org/abs/1701.05039)): DBM gadget calculus, exact $O(G)$ DBMs for universal quantum circuits, exact DBMs for periodic MPS and finite-graph PEPS, spectral cooling bounds, and polynomial-size two-hidden-layer DBM ground-state approximation for gapped $k$-local Hermitian Hamiltonians (Theorem 4).
6. **Constructive Exact DBM Imaginary-Time Evolution** — Carleo, Nomura & Imada (Nat. Commun. 2018, [arXiv:1802.09558](https://arxiv.org/abs/1802.09558)): deterministic DBM propagator updates for TFI, antiferromagnetic Heisenberg (1d-3h), and $N$-body Ising terms, merged second-order Trotter–Suzuki (Strang) TFI DBMs with $O(\tau^3/K^2)$ operator-norm error, and end-to-end constructive TFI ground-state convergence.
7. **Autoregressive, Tensorial RNN & Causal Transformer Quantum States** — Sharir et al. (PRL 2020, [arXiv:1902.04057](https://arxiv.org/abs/1902.04057)), Wu, Rossi, Vicentini & Carleo (PRR 2023, [arXiv:2206.12363](https://arxiv.org/abs/2206.12363)), Vaswani et al. (2017): exact universal autoregressive factorization, zero-overhead MPS $\leftrightarrow$ linear Tensorial RNN equivalence (hidden dim $= D$), exact unit-normalized Autoregressive Tensorial RNN of hidden dim $= D$ for right-canonical MPS (proven information-theoretically tight), 2D area-law Tensorial RNNs, and exact 1-layer standard-softmax Causal Transformer representations with the optimal head count: **one** softmax head with an explicit $O(n)$-parameter phase/parity readout realizes every graph state, every Pauli stabilizer state (via causal $\mathbb{F}_2$ reverse-RREF; also with one linear-attention head), and maximal volume-law states (unconditionally exceeding periodic MPS and 1D linear Tensorial RNNs), whereas zero heads give only product states; with an unrestricted readout a single head of key dimension 0 is universal.

## Layer library

`RigorousNN.NN` is a small library of composable layers in the style of `torch.nn`, `flax.linen` and `jax.nn`. A network is a term, its meaning is `Layer.eval`, and facts about whole architectures are proved by induction on the term.

```lean
import RigorousNN.NN.FeedForward
import RigorousNN.NN.Attention
open RigorousNN.NN
open scoped RigorousNN.NN.Layer

-- Sequential(Linear(d, m), ReLU, Linear(m, m), residual ReLU block, Linear(m, 1))
noncomputable example {d m : ℕ} (W₁ : Fin m → Fin d → ℝ) (b₁ : Fin m → ℝ)
    (W₂ : Fin m → Fin m → ℝ) (b₂ : Fin m → ℝ) (c : Fin 1 → Fin m → ℝ) : Layer d 1 :=
  Layer.dense W₁ b₁ ⨟ Layer.relu ⨟ Layer.residual (Layer.dense W₂ b₂ ⨟ Layer.relu) ⨟ Layer.linear c
```

| Module | Contents |
|---|---|
| [`NN/Activation.lean`](RigorousNN/NN/Activation.lean) | `leakyRelu`, `softplus`, `softmax`, `layerNorm` (with `Real.sigmoid`, `Real.tanh`, `FNN.relu`): continuity, sigmoidality, `relu ≤ softplus ≤ relu + log 2`, softmax normalization and shift invariance |
| [`NN/Layer.lean`](RigorousNN/NN/Layer.lean) | `Layer a b` with `dense`, `act`, `softmax`, `layerNorm`, `identity`, `seq` (`⨟`), `par`, `concat`, `residual`; `eval`, `numParams`, `depth`; continuity of `eval`; collapse of stacked dense layers |
| [`NN/FeedForward.lean`](RigorousNN/NN/FeedForward.lean) | `DeepFNN.toLayer`; `Sequential(Linear, ReLU, Linear)` and `Sequential(Linear, Sigmoid, Linear)` are universal; linear-region bound and depth separation for arbitrary ReLU architectures with skip connections and concatenations |
| [`NN/Attention.lean`](RigorousNN/NN/Attention.lean) | `AttentionHead`, masks, `SeqLayer` (token-wise layers, multi-head attention, positional embeddings, `transformerBlock`); attention weights sum to one; autoregressive property of causal stacks; permutation equivariance of unmasked stacks |
| [`Autoregressive/TransformerAttention.lean`](RigorousNN/Autoregressive/TransformerAttention.lean) | the causal Transformer quantum states of Chapter 7 are `SeqLayer.attention` layers on one-hot embedded tokens |

## Verified results

All formalized theorems compile with zero `sorry`, zero `admit`, and only standard Lean foundational axioms (`propext`, `Classical.choice`, `Quot.sound`):

| Chapter | Result | Lean declarations |
| --- | --- | --- |
| Ch. 1 (FNN UAT) | Cybenko sigmoidal, $\operatorname{ReLU}$, and Leshno–Lin–Pinkus–Schocken $C(K)$ UATs + exact zero-error quantum-state characterization | [`cybenko_uat`](RigorousNN/FNN/UAT.lean), [`relu_uat`](RigorousNN/FNN/UAT.lean), [`llps_uat`](RigorousNN/FNN/LLPS.lean), [`relu_quantum_state_exact`](RigorousNN/FNN/LLPS.lean), [`llps_quantum_state_exact_iff`](RigorousNN/FNN/LLPS.lean) |
| Ch. 1 (UAT Variants) | Vector/complex UAT, Hornik $L^p(\mu)$ UAT, Hornik–Stinchcombe–White $C^1$ derivative UAT, Barron–Maurey $O(B/\sqrt{m})$ $L^2$ rate, quantitative 1D $\operatorname{ReLU}$ rate, arbitrary-depth $\operatorname{ReLU}$ UAT | [`vector_llps_uat`](RigorousNN/FNN/UATVariants.lean), [`hornik_lp_uat`](RigorousNN/FNN/UATVariants.lean), [`hsw_c1_oneDim_uat`](RigorousNN/FNN/UATVariants.lean), [`hsw_c1_ridge_uat`](RigorousNN/FNN/UATVariants.lean), [`barron_l2_rate`](RigorousNN/FNN/UATVariants.lean), [`relu_oneDim_quantitative_rate`](RigorousNN/FNN/UATVariants.lean), [`deepFNN_relu_depth_uat`](RigorousNN/FNN/UATVariants.lean) |
| Ch. 1 (Depth vs. width) | $(m+1)^L$ linear-region bound, Telgarsky depth separation (uniform norm, mean absolute error, any input dimension), $n$-bit parity in depth $\lceil \log_2 n \rceil$ and width $2$, width-one non-universality and width-four universality, shallow networks $=$ piecewise-affine functions, Yarotsky deep approximation of $x^2$ and $xy$ with bounded-depth lower bound, memorization of $n$ samples by width $n$ | [`DeepFNN.isCPWA_scalar`](RigorousNN/FNN/DepthSeparation.lean), [`relu_depth_separation`](RigorousNN/FNN/DepthSeparation.lean), [`relu_depth_separation_multiDim`](RigorousNN/FNN/DeepProduct.lean), [`relu_depth_separation_average`](RigorousNN/FNN/DepthSeparationAverage.lean), [`relu_parity_log_depth`](RigorousNN/FNN/DeepProduct.lean), [`relu_width_one_not_universal`](RigorousNN/FNN/DepthSeparation.lean), [`relu_square_approx`](RigorousNN/FNN/DeepSquare.lean), [`relu_square_depth_separation`](RigorousNN/FNN/DeepSquare.lean), [`relu_product_approx`](RigorousNN/FNN/DeepProduct.lean), [`relu_memorization`](RigorousNN/FNN/Memorization.lean), [`relu_memorization_narrow`](RigorousNN/FNN/NarrowMemorization.lean), [`symmetric_function_exact_relu`](RigorousNN/FNN/Memorization.lean), [`relu_pow_two_pow_approx`](RigorousNN/FNN/DeepPower.lean), [`isCPWA_iff_shallow_relu`](RigorousNN/FNN/PiecewiseAffine.lean), [`relu_deep_narrow_uat`](RigorousNN/FNN/DeepNarrow.lean) |
| Ch. 1 (Tensor networks as ReLU networks) | Exact deep $\operatorname{ReLU}$ network (one hidden layer per site, width $n + 2D$) for every bit-controlled linear recurrence, in particular real matrix-product states; real and imaginary parts of every open-boundary MPS amplitude (width $n + 4D$) and every periodic MPS amplitude (width $n + 4D^2$) | [`bit_recurrence_exact_relu`](RigorousNN/FNN/TensorNetworkReLU.lean), [`openMPS_exact_relu`](RigorousNN/Autoregressive/MPSReLU.lean), [`periodicMPS_exact_relu`](RigorousNN/Autoregressive/MPSReLU.lean) |
| Ch. 2 (RBM UAT & Entanglement) | Classical $\ell^1$/KL UAT, tight nonvanishing ($2(2^n - n - 1)$) & exact universal complex RBM (with zeros), exact RBM area law, volume-law RBM ($L$ units, rank $2^L$) vs periodic MPS ($D^2 < 2^L$) | [`classical_rbm_uat_kl`](RigorousNN/RBM/UAT.lean), [`exactNonvanishing_rbm_tight`](RigorousNN/RBM/Entanglement.lean), [`complex_rbm_quantum_exact`](RigorousNN/RBM/Entanglement.lean), [`rbm_schmidtRank_le`](RigorousNN/RBM/Entanglement.lean), [`rbm_volumeLaw_exceeds_mps`](RigorousNN/RBM/Entanglement.lean) |
| Ch. 3 (Stabilizer & XS-Stabilizer) | Pauli stabilizer states ($\le \binom{n}{2} + n$ units) + unique Pauli-stabilizer eigenstate bridge, regular XS-stabilizer states ($\le 2\binom{n}{3} + \binom{n}{2} + n$ units), general hypergraph, CZX, and 1D AKLT | [`cliffordCircuit_has_exact_rbm`](RigorousNN/Stabilizer/Clifford.lean), [`cliffordCircuit_unique_stabilizer_state`](RigorousNN/Stabilizer/XSStabilizer.lean), [`XSNormalForm.exists_efficient_rbm`](RigorousNN/Stabilizer/XSStabilizer.lean), [`hypergraphState_rbm`](RigorousNN/Stabilizer/Hypergraph.lean), [`akltUnary_rbm`](RigorousNN/Stabilizer/Hypergraph.lean) |
| Ch. 4 (EPS, SBS & Hierarchy) | $\mathrm{SRBM} \subseteq \mathrm{EPS} \subseteq \mathrm{DBM}$, $\mathrm{RBM} \subseteq \mathrm{SBS} \subseteq \mathrm{DBM}$, arbitrary Jastrow with zeros ($\le 2\binom{n}{2}$ exact, $\binom{n}{2}$ approx), Majumdar–Ghosh, Laughlin chiral state | [`shortRangeRBM_is_eps`](RigorousNN/SBS/EPS.lean), [`rbm_is_sbs_bondDim_two`](RigorousNN/SBS/SBS.lean), [`jastrow_exact_rbm`](RigorousNN/SBS/Hierarchy.lean), [`jastrow_approx_rbm`](RigorousNN/SBS/Hierarchy.lean), [`laughlin_rbm`](RigorousNN/SBS/Jastrow.lean), [`eps_to_dbm`](RigorousNN/SBS/Hierarchy.lean), [`sbs_to_dbm`](RigorousNN/SBS/Hierarchy.lean) |
| Ch. 5 (DBM Circuits, TNS & Ground States) | Exact DBMs for universal quantum circuits ($\le G$ hidden/deep), MPS/PEPS, spectral cooling bounds, and Gao–Duan Theorem 4 polynomial-size DBM ground states of gapped $k$-local Hamiltonians | [`quantumCircuit_to_dbm`](RigorousNN/DBM/Circuits.lean), [`mps_to_dbm`](RigorousNN/DBM/TensorNetworks.lean), [`peps_to_dbm`](RigorousNN/DBM/TensorNetworks.lean), [`imaginaryTime_groundState_approx`](RigorousNN/DBM/GroundState.lean), [`gapped_localHamiltonian_groundState_dbm`](RigorousNN/DBM/GroundState.lean) |
| Ch. 6 (Constructive DBM) | First-order TFI & 1d-3h Heisenberg DBM propagators, $N$-body Ising updates, merged second-order Strang TFI DBM ($O(\tau^3/K^2)$ error), and end-to-end constructive TFI ground-state convergence | [`tfiTrotterKSteps_dbm`](RigorousNN/ConstructiveDBM/TFI.lean), [`heisenbergTrotterKSteps_dbm`](RigorousNN/ConstructiveDBM/Heisenberg.lean), [`tfiStrangKSteps_dbm`](RigorousNN/ConstructiveDBM/Strang.lean), [`tfi_strang_error_le`](RigorousNN/ConstructiveDBM/Strang.lean), [`tfi_groundState_constructive_dbm`](RigorousNN/ConstructiveDBM/Strang.lean) |
| Ch. 7 (AR, Tensorial RNN & Transformer) | Exact AR factorization, tight OpenMPS $\leftrightarrow$ Linear Tensorial RNN (hidden dim $D$), exact right-canonical MPS $\to$ AR Tensorial RNN (hidden dim $D$), 2D area-law Tensorial RNN, exact 1-head graph & 1-head Pauli stabilizer standard-softmax Causal Transformers (optimal: zero heads give product states), 1-head universality with unrestricted readout, and 1-head Transformer volume-law separation vs MPS & 1D RNN | [`exists_exact_ar_representation`](RigorousNN/Autoregressive/TensorialRNN.lean), [`openMPS_iff_linearTensorialRNN`](RigorousNN/Autoregressive/TensorialRNN.lean), [`canonicalMPS_to_arTensorialRNN`](RigorousNN/Autoregressive/TensorialRNN.lean), [`tensorialRNN2D_areaLaw_schmidtRank_le`](RigorousNN/Autoregressive/TensorialRNN.lean), [`graphState_exact_twoHead_transformer`](RigorousNN/Autoregressive/Transformer.lean), [`stabilizer_exact_threeHead_transformer`](RigorousNN/Autoregressive/Transformer.lean), [`graphState_exact_oneHead_transformer`](RigorousNN/Autoregressive/TransformerOneHead.lean), [`stabilizer_exact_oneHead_parityPhase_transformer`](RigorousNN/Autoregressive/TransformerOneHead.lean), [`quadraticPhase_not_zeroHead`](RigorousNN/Autoregressive/TransformerOneHead.lean), [`normalized_state_exact_oneHead_transformer`](RigorousNN/Autoregressive/TransformerOneHead.lean), [`transformer_volumeLaw_exceeds_mps`](RigorousNN/Autoregressive/Transformer.lean), [`transformer_volumeLaw_exceeds_linearRNN`](RigorousNN/Autoregressive/Transformer.lean) |
| Ch. 8 (Layer library) | Composable `Layer`/`SeqLayer` terms with `eval`; continuity; universal approximation for `Sequential(Linear, σ, Linear)`; linear-region bound $\rho(\ell)$ and sawtooth depth separation for arbitrary ReLU architectures (skip connections do not increase the bound); autoregressive property and permutation equivariance of attention stacks; Chapter 7 heads as standard causal attention | [`Layer.continuous_eval`](RigorousNN/NN/Layer.lean), [`Layer.relu_uat`](RigorousNN/NN/FeedForward.lean), [`Layer.isCPWA_scalar`](RigorousNN/NN/FeedForward.lean), [`Layer.relu_sawtooth_error`](RigorousNN/NN/FeedForward.lean), [`SeqLayer.eval_causal`](RigorousNN/NN/Attention.lean), [`SeqLayer.eval_perm`](RigorousNN/NN/Attention.lean), [`CausalTransformerQS.context_eq_attention`](RigorousNN/Autoregressive/TransformerAttention.lean) |

## Build and verify

Install [`elan`](https://github.com/leanprover/elan) and Python 3.10+, fetch the Mathlib cache, and build:

```sh
lake exe cache get
lake build
python3 -m unittest discover -s scripts -p test_verification_guards.py
python3 scripts/check_no_admissions.py
python3 scripts/check_axioms.py
```

To fetch the local arXiv source archives (gitignored, SHA-256 checked):

```sh
python3 scripts/fetch_sources.py
```

To build the blueprint (web + PDF) and check declaration links and paper-gap notes:

```sh
texra-blueprint bbl
(cd blueprint && texra-blueprint web && leanblueprint pdf && leanblueprint checkdecls)
texra-blueprint paper-gaps check
```

Dependencies are pinned for Lean and Mathlib `v4.36.0-rc1`.

## License

Repository code is released under the [Apache License 2.0](LICENSE). Started from [oh-my-formalization](https://github.com/LionSR/oh-my-formalization).
