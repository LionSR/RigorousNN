# Formalization roadmap

`RigorousNN` formalizes the universal approximation theory of feedforward neural
networks and Boltzmann machines and its applications to exact and efficient
representations of quantum many-body states, bridging directly to `QICLean` and
`TNLean`.

## Chapter architecture

1. **Chapter 1 — Universal Approximation of Feedforward Neural Networks**
   (`RigorousNN/FNN/`)
   - Single-hidden-layer FNNs (`FNN.Defs`): width, weights, biases, realization
     on $\mathbb{R}^d$, closure under scalar multiplication and addition.
   - Cybenko's (1989) universal approximation for continuous sigmoidal activations
     on compact sets $K \subset \mathbb{R}^d$ (`FNN.Cybenko`): a sigmoidal
     function is not a polynomial, so this is a case of the next theorem. The $\ReLU$ case
     follows, since $\ReLU(t) - \ReLU(t-1)$ is sigmoidal.
   - Sharp Leshno--Lin--Pinkus--Schocken (1993) / Pinkus (1999) characterization:
     a continuous activation $\sigma : \mathbb{R} \to \mathbb{R}$ is universal
     on every compact $K \subset \mathbb{R}^d$ if and only if $\sigma$ is not a
     polynomial (`FNN.LLPS`).
   - Application to finite-dimensional quantum states: exact and approximate
     representation of arbitrary $n$-qubit wavefunctions
     $\psi : \{0,1\}^n \to \mathbb{C}$ by real/complex FNNs.
   - Depth versus width for $\ReLU$ networks (`FNN.DepthSeparation`,
     `FNN.DepthSeparationAverage`, `FNN.DepthSeparationL1`, `FNN.DepthLowerBoundC2`, `FNN.PiecewiseAffine`, `FNN.DeepSquare`,
     `FNN.DeepPower`, `FNN.DeepProduct`, `FNN.DeepNarrow`, `FNN.Memorization`,
     `FNN.NarrowMemorization`): the $(m+1)^L$ linear-region bound, Telgarsky's
     sawtooth depth separation (uniform norm, mean absolute error, neuron count,
     any input dimension, and in $L^1$ against networks of semi-algebraic gates and
     sums of decision trees), his bounds for the VC dimension and for random labels, the
     latter with corrected constants (`FNN.RandomLabels`), parity in logarithmic depth, non-universality of width
     one and universality of width four, Yarotsky's $O(\log(1/\varepsilon))$-size
     networks for $x^2$, $xy$, and $x^{2^j}$, his fixed-depth lower bound for every
     $C^2$ function that is not affine, the
     identification of one-variable shallow networks with piecewise-affine
     functions, and exact memorization of $n$ samples by $n$ neurons in one layer
     or by width four in $n + 1$ layers.
   - Yarotsky's approximation theorem for the unit ball of $W^{n,\infty}([0,1]^d)$
     (`FNN.YarotskySobolev`, `FNN.SobolevTaylor`): one architecture of depth
     $O(\log(1/\varepsilon))$ with $O(\varepsilon^{-d/n}\log(1/\varepsilon))$ weights. For
     Lipschitz functions on $[0,1]$ an architecture that depends on the function needs four
     hidden layers and $O(1/(\varepsilon\log(1/\varepsilon)))$ weights (`FNN.AdaptiveNetwork`).
   - Lower bounds for the same class (`FNN.NetworkLowerBound`), from the VC dimension of ReLU
     networks (`FNN.NetworkVC`) and the number of sign patterns of polynomials
     (`FNN.SignPatterns`): $c\,\varepsilon^{-d/(2n)}$ weights for one architecture,
     $c\,\varepsilon^{-d/n}\log^{-p-1}(1/\varepsilon)$ weights at depth $O(\log^p(1/\varepsilon))$,
     and one function that needs more than $\varepsilon^{-\gamma}$ units, $\gamma < d/(4n)$, for
     arbitrarily small $\varepsilon$. If the parameters depend continuously on the function,
     any approximation needs $c\,\varepsilon^{-d/n}$ of them, with $c$ depending only on $n$
     (`FNN.ContinuousWidths`).
   - Hornik's $L^p$ theorem for bounded activations and finite measures on $\mathbb{R}^d$,
     with the counterexample for almost everywhere constant activations (`FNN.HornikLp`).
   - Barron's theorem for every sigmoidal function, every probability measure on a ball,
     and every function with a first Fourier moment (`FNN.BarronTheorem`); the rates with
     half the constant for finite Fourier sums (`FNN.FourierBarron`); density in $C^1$
     (`FNN.C1Approximation`).
   - Barron rates for sums of ridge functions (`FNN.UATVariants`, `FNN.SharpUAT`), exact
     minimum width $d + 1$ (`FNN.MinWidthUAT`, `FNN.MinWidthLower`), and approximation by bit extraction
     (`FNN.SuperConvergence`).
   - Tensor networks as feedforward networks (`FNN.TensorNetworkReLU`,
     `Autoregressive.MPSReLU`): every matrix-product recurrence, and hence every
     open-boundary MPS amplitude, is computed exactly on basis states by a deep
     $\ReLU$ network with one hidden layer per site. For PEPS on
     an $\ell \times W$ strip the width is at most $\ell W + 4 D^{W+1}$
     (`Autoregressive.PEPSReLU`).

2. **Chapter 2 — Restricted Boltzmann Machines and Universal Approximation**
   (`RigorousNN/RBM/`)
   - Binary $\{0,1\}$ and spin $\{-1,+1\}$ complex/real RBM definitions, exact
     hidden-unit marginalization (`∏ (1 + exp θ_j)` and `∏ 2 cosh θ_j`), exact
     parameter equivalence between the two encodings, and closure under
     pointwise products of wavefunctions (hidden-layer concatenation).
   - Classical RBM universal approximation (Le Roux & Bengio 2008; Montúfar &
     Ay 2011): every probability distribution $p$ on $\{0,1\}^n$ can be
     approximated arbitrarily closely in $\ell^1$ and in KL divergence by a
     real RBM with $2^{n-1} - 1$ hidden units, and with $k - 1$ if $k$ pairs of
     configurations that differ in one entry cover the support.
   - Universal approximation by deep belief networks with $2^n / (2(n-b))$ hidden layers
     of width $n = 2^b/2 + b$ (Montúfar & Ay 2011, `RBM.DeepBelief`).
   - Complex RBM universal approximation with at most $2^n$ hidden units, and exact
     representation of every $\psi : \{0,1\}^n \to \mathbb{C}$ (`RBM.Entanglement`):
     $2(2^n - n - 1)$ hidden units when $\psi$ has no zeros, by Walsh--Hadamard
     inversion of $\log\psi$, and one more for each zero.
   - Schmidt rank of an RBM across a cut, and the separation of volume-law RBMs from
     periodic MPS.

3. **Chapter 3 — Stabilizer, Hypergraph, and Topologically Ordered RBM States**
   (`RigorousNN/Stabilizer/`, following Lu, Gao & Duan 2019, `arXiv:1810.02352`)
   - Multi-qubit Pauli group $\mathcal{P}_n$, commutation relations, stabilizer
     subgroups, Clifford group generators ($H$, $S$, $CZ$) linked to
     `QICLean.Circuit.Core.Qudit`, and stabilizer states.
   - Elementary RBM gadgets: affine parity constraint gadget ($\delta(L(v) \equiv 0 \pmod 2)$
     with $1$ hidden unit), Hadamard / $CZ$ quadratic phase gadget
     ($(-1)^{v_a v_b}$ with $1$ hidden unit), and $k$-hyperedge gadget
     ($(-1)^{v_1 \cdots v_k}$ with $2k + O(1)$ hidden units; $2$ hidden units for $k=3$).
   - Lu--Gao--Duan binary quadratic Gauss-sum elimination (Appendix C): every
     Clifford-circuit state reduces to the Dehaene--De Moor normal form
     $\Psi(v) = c\, i^{l(v)} (-1)^{q(v)} \prod_r \delta(L_r(v) \equiv 0 \pmod 2)$.
   - **Main theorem**: Every $n$-qubit stabilizer state has an exact, efficient
     RBM representation with at most $\binom{n}{2} + n$ hidden units; every
     graph state has an exact RBM representation with $|E|$ hidden units; every
     hypergraph state has an exact, efficient RBM representation.
   - Concrete topological models: toric code, graph/cluster states, 2D CZX
     plaquette GHZ state, unary spin-1 W-state / AKLT state, and XS-stabilizer
     normal form.

4. **Chapter 4 — RBMs, Entangled Plaquette States, and String-Bond States**
   (`RigorousNN/SBS/`, following Glasser, Pancotti, August, Rodríguez & Cirac
   2018, `arXiv:1710.04045`)
   - Entangled Plaquette States (EPS) and String-Bond States (SBS) defined over
     `TNLean.MPS.Tensor.Defs` (`Kraus.evalWord` / `MPSTensor.mpv`).
   - Exact inclusion: every short-range RBM is an EPS.
   - Exact inclusion: every fully connected RBM with $M$ hidden units is an SBS
     with $M$ strings of bond dimension $D = 2$ (using diagonal $2 \times 2$
     matrices).
   - Jastrow wavefunctions $\to$ exact RBM with $\binom{N}{2}$ hidden units
     when no two-spin factor vanishes, and with two units for each pair in general,
     applied to the Majumdar--Ghosh dimer state and the lattice
     Laughlin wavefunction.

5. **Chapter 5 — Deep Boltzmann Machines for Quantum Circuits and Tensor Networks**
   (`RigorousNN/DBM/`, following Gao & Duan 2017, `arXiv:1701.05039`)
   - Two-hidden-layer DBMs (visible $v$, hidden $h$, deep $d$), fully
     connected Boltzmann machine to DBM reduction (edge-splitting gadget), and
     gadget encapsulation with Fusion Rules I & II.
   - Exact Hadamard gadget $W_H$, phase gadget $W_\theta$, and $CZ$ simulation
     linked to `QICLean.Circuit.Core.Qudit`.
   - **Theorem 2 (Gao--Duan)**: Any $n$-qubit quantum circuit of depth $T$ over
     $\{H, Z(\theta), CZ\}$ is represented exactly by a sparse DBM with $O(nT)$
     neurons.
   - **Theorem 3 (Gao--Duan)**: Any MPS (`TNLean.MPS.Tensor.Defs`) and any graph PEPS
     (`TNLean.PEPS.Tensor.Network.Defs`) of bond dimension $D$ and max coordination $d$ is
     represented exactly by a DBM. With $D \le 2^k$ the count is $8 n (2^k)^d$ hidden
     units, hence $O(n (2D)^d)$ (`matrixProductTrace_to_dbm`, `peps_to_dbm`).

6. **Chapter 6 — Constructive Exact DBM Imaginary-Time Evolution**
   (`RigorousNN/ConstructiveDBM/`, following Carleo, Nomura & Imada 2018,
   `arXiv:1802.09558`, and Carleo & Troyer 2017, `arXiv:1606.02318`)
   - Exact Hubbard--Stratonovich two-body decoupling identity, four-body DBM
     decoupling gadget, and $N$-body classical Ising RBM decomposition.
   - Exact DBM propagator updates for the Transverse-Field Ising model
     (diagonal $ZZ$ and off-diagonal $X$ propagators, linear neuron scaling in
     system size and Trotter steps).
   - Exact DBM bond-propagator updates (`1d-3h`, `2d-6h`, `2d-4h`) for the
     Heisenberg model.

7. **Chapter 7 — Autoregressive and tensor-network representations**
   - Tensor trains, shared recurrent transitions and graph-state attention.
     The constructive comparisons record bond dimensions, parameter sharing,
     readout assumptions and error measured on the whole quantum state.
   - Neural tensor contractions (`RigorousNN/NTC/`, following Sharir, Shashua &
     Carleo 2022, `arXiv:2103.10293`): complex arithmetic circuits and MPS as
     softplus networks that return the logarithm of the amplitude, with depth,
     neuron and edge counts, and the ground states of gapped chains and strips.

8. **Chapter 8 — A library of composable layers** (`RigorousNN/NN/`)
   - Feedforward networks execute as `NN.Layer` terms. Depth-indexed
     construction data also certify the layer count and number of hidden
     units of the resulting native network.
   - `Layer a b`: dense layers, pointwise activations, softmax, layer
     normalization, sequential and parallel composition, concatenation, skip
     connections; `Layer.eval`, parameter count, depth, width, continuity.
     The Chapter 1 class `fnnSpace` consists of `Sequential(Linear, σ, Linear)`
     networks. The linear-region and depth-separation theorems apply to
     arbitrary ReLU architectures.
   - `AttentionHead` and `SeqLayer`: masked softmax and linear multi-head
     attention, positional embeddings, Transformer blocks; autoregressive
     property of causal stacks and permutation equivariance of unmasked stacks.
     Chapter 7 defines causal Transformer quantum states as these attention
     layers on one-hot embedded tokens.
   - FlashAttention: the blockwise online-softmax pass is exact for every
     tiling and every choice of reference logits. In a two-level memory model
     with a program semantics it takes `Θ(N² d² / M)` accesses and `O(N² d)`
     operations, no exact algorithm does better for all sizes `M` of the fast
     memory, and standard attention takes `Θ(N d + N²)` accesses for `d² ≤ M`
     (`FlashAttentionIO`, `ExternalMemory`, `BlockMatrixIO`, `StandardAttentionIO`,
     `MatmulIO`).
     With a block mask that keeps the fraction `σ` of the pairs of blocks it takes
     `Θ(N d + σ N² d² / M)` accesses. The forward pass and the backward passes, which
     compute the gradient of attention, are also proved with a scale, a mask and dropout, with
     the same orders of accesses
     (`AttentionGradient`, `FlashAttentionBackward`).
   - Convolution (`causalConv1D`, `circularConv1D`), max and average pooling, batch
     normalization, recurrent cells, `ℓ∞` Lipschitz constants, and the gradients of the
     cross-entropy and squared losses. `Layer.numEdges` counts the connections of a
     network as Sharir, Shashua & Carleo do.
   - Not yet covered: encoder–decoder cross-attention, back-propagation through a
     network, and training dynamics beyond one gradient step on the squared loss.

9. **Chapter 9 — Attention as a computational model**
   - Looped softmax simulates a tape machine or computes all finite-automaton
     prefixes. Signed linear attention implements polynomial ridge solvers.
     Separate representation bounds quantify the effects of causal masking,
     parameter magnitude, query and key sharing, and finite streaming storage.
     [Model assumptions and proof sources](practical-representation-literature.md)

10. **Chapter 10 — Scaling laws and compute budgets** (`RigorousNN/Scaling/`)
   - A self-contained module. The power-law forms of Kaplan et al. (2020,
     `arXiv:2001.08361`) and Hoffmann et al. (2022, `arXiv:2203.15556`) are
     assumptions; they are not derived from the approximation theorems of
     Chapter 1.
   - `Scaling.Law`: efficient frontier of `E + A/N^α + B/D^β` under a budget
     `N·D = K`, with the minimizer in closed form and its uniqueness.
   - `Scaling.ComputeFrontier`: the frontier `(C_c / C)^α_C` of Kaplan et al. at
     the critical batch size, `1/α_C = 1/α_S + 1/α_B + 1/α_N`, derived from the
     assumed power laws, with the optimal model size and number of steps.
   - `Scaling.Compute`: a cluster as devices × peak rate × utilization; the
     best loss reachable in a given time; overhead changes constants and not
     exponents.
   - `Scaling.Transformer`: parameter count `12·L·d²` and training cost
     `6·N + 12·L·H·Q·T` per token (Kaplan et al.; Chowdhery et al. 2022,
     `arXiv:2204.02311`), with the attention term derived from the
     matrix-product count of Chapter 8; model FLOPs utilization.
   - `Scaling.Data`, `Scaling.Comparison`, `Scaling.ComputeComparison`,
     `Scaling.DeepSeekComparison`:
     published constants, tables, architectures and cluster reports as data,
     and theorems comparing them with the models.
   - Not yet covered: the term-by-term operation list of Hoffmann et al.,
     embedding and normalization operations, measured losses of individual
     runs, and any model that predicts the utilization of a cluster
     (communication between devices, input pipelines, parallelization).

## Open

The six chapters on universal approximation and Boltzmann machines and the bridges to `TNLean`
are complete as described above. The parts of the cited papers that are not formalized are
recorded in the [paper-gap notes](paper-gaps/); the main ones are

- Wu et al. 2023 (`arXiv:2206.12363`): the simulation of a 2D MPS-RNN by a 1D MPS-RNN when the
  memories are normalized, and for normalized memories with `χ ≥ 2` the strictness of the inclusion of
  2D MPS-RNNs in tensor-RNNs;
- the operation list of Hoffmann et al. 2022 (`arXiv:2203.15556`), and any model that predicts
  the utilization of a cluster.
