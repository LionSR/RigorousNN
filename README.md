# RigorousNN

[![CI](https://github.com/LionSR/RigorousNN/actions/workflows/ci.yml/badge.svg)](https://github.com/LionSR/RigorousNN/actions/workflows/ci.yml)
[![Website](https://img.shields.io/badge/Website-sirui--lu.com%2FRigorousNN-2c557d.svg)](https://sirui-lu.com/RigorousNN/)
[![Lean](https://img.shields.io/endpoint?url=https://sirui-lu.com/RigorousNN/badges/lean.json)](lean-toolchain)
[![sorries](https://img.shields.io/endpoint?url=https://sirui-lu.com/RigorousNN/badges/sorries.json)](scripts/check_no_admissions.py)
[![axioms](https://img.shields.io/endpoint?url=https://sirui-lu.com/RigorousNN/badges/axioms.json)](scripts/check_axioms.py)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

A Lean 4 formalization of universal approximation theorems for feedforward neural networks (FNNs) and restricted Boltzmann machines (RBMs) and their exact and efficient representations of quantum many-body states, built over [Mathlib](https://github.com/leanprover-community/mathlib4), [QICLean](https://github.com/LionSR/QICLean), and [TNLean](https://github.com/LionSR/TNLean).

Website: [sirui-lu.com/RigorousNN](https://sirui-lu.com/RigorousNN/) ([blueprint](https://sirui-lu.com/RigorousNN/blueprint/), [dependency graph](https://sirui-lu.com/RigorousNN/blueprint/dep_graph_document.html), [PDF](https://sirui-lu.com/RigorousNN/blueprint.pdf), [paper gaps](https://sirui-lu.com/RigorousNN/paper-gaps/)).

## Scope and sources

This repository unifies six core pillars in a single Lean 4 library and blueprint:

1. **Feedforward Neural Network UAT** — Cybenko (1989), Hornik (1991), Leshno--Lin--Pinkus--Schocken (1993), Pinkus (1999): single-hidden-layer FNN density on compact subsets of $\mathbb{R}^d$ (sigmoidal, $\operatorname{ReLU}$, and general non-polynomial activations) and approximation of arbitrary $n$-qubit quantum wavefunctions.
2. **Restricted Boltzmann Machine UAT** — Le Roux & Bengio (2008), Montúfar & Ay (2011), Carleo & Troyer (2017, [arXiv:1606.02318](https://arxiv.org/abs/1606.02318)): binary/spin RBM equivalence, classical universal approximation of discrete probability distributions in $\ell^1$ and Kullback--Leibler divergence, and complex RBM universal approximation of arbitrary $n$-qubit quantum states.
3. **Stabilizer, Hypergraph, and Topologically Ordered RBM States** — Lu, Gao & Duan (PRB 2019, [arXiv:1810.02352](https://arxiv.org/abs/1810.02352)): exact and efficient ($O(n^2)$ hidden units) RBM representations of arbitrary $n$-qubit Pauli stabilizer states via Clifford-circuit Gauss-sum elimination, graph states, hypergraph states, toric code, and unary spin-$1$ constraints.
4. **RBM $\leftrightarrow$ EPS & String-Bond States** — Glasser, Pancotti, August, Rodríguez & Cirac (PRX 2018, [arXiv:1710.04045](https://arxiv.org/abs/1710.04045)): exact inclusion of short-range RBMs in Entangled Plaquette States, fully connected RBMs in bond-dimension-$2$ String-Bond States over `TNLean.MPS.Tensor.Defs`, and exact RBM representation of Jastrow wavefunctions.
5. **Deep Boltzmann Machines for Quantum Circuits and Tensor Networks** — Gao & Duan (Nat. Commun. 2017, [arXiv:1701.05039](https://arxiv.org/abs/1701.05039)): DBM gadget calculus, exact $O(nT)$ DBM representation of quantum circuits over `QICLean.Circuit.Core.Qudit`, and exact DBM representation of MPS/PEPS over `TNLean.MPS.Tensor.Defs` and `TNLean.PEPS.Tensor.Network.Defs`.
6. **Constructive Exact DBM Imaginary-Time Evolution** — Carleo, Nomura & Imada (Nat. Commun. 2018, [arXiv:1802.09558](https://arxiv.org/abs/1802.09558)): deterministic DBM propagator updates for transverse-field Ising and antiferromagnetic Heisenberg models.

## Verified results (Milestones 1–4)

All formalized theorems compile with zero `sorry`, zero `admit`, and only standard Lean foundational axioms (`propext`, `Classical.choice`, `Quot.sound`):

| Chapter | Result | Lean declarations |
| --- | --- | --- |
| Ch. 1 (FNN UAT) | Trigonometric ridge density & 1D $\to$ $d$D lifting | [`RigorousNN.FNN.trigRidge_dense`](RigorousNN/FNN/UAT.lean), [`RigorousNN.FNN.uat_of_oneDim`](RigorousNN/FNN/UAT.lean) |
| Ch. 1 (FNN UAT) | Cybenko sigmoidal, ReLU, and Leshno--Lin--Pinkus--Schocken non-polynomial UAT on compact $K \subset \mathbb{R}^d$ | [`RigorousNN.FNN.cybenko_uat`](RigorousNN/FNN/UAT.lean), [`RigorousNN.FNN.relu_uat`](RigorousNN/FNN/UAT.lean), [`RigorousNN.FNN.llps_uat`](RigorousNN/FNN/LLPS.lean) |
| Ch. 1 (FNN UAT) | Universal approximation of $n$-qubit quantum states by FNNs ($\ell^\infty$ and $\ell^2$, arbitrary continuous non-polynomial activations) | [`RigorousNN.FNN.sigmoidal_quantum_state_uat`](RigorousNN/FNN/UAT.lean), [`RigorousNN.FNN.relu_quantum_state_uat`](RigorousNN/FNN/UAT.lean), [`RigorousNN.FNN.llps_quantum_state_uat`](RigorousNN/FNN/LLPS.lean) |
| Ch. 2 (RBM UAT) | Binary/spin RBM exact marginalization, product closure, and encoding equivalence | [`RigorousNN.RBM.BinaryRBM.eval_eq_prod`](RigorousNN/RBM/Defs.lean), [`RigorousNN.RBM.BinaryRBM.eval_mul`](RigorousNN/RBM/Defs.lean), [`RigorousNN.RBM.binaryToSpin_eval`](RigorousNN/RBM/Defs.lean), [`RigorousNN.RBM.spinToBinary_eval`](RigorousNN/RBM/Defs.lean) |
| Ch. 2 (RBM UAT) | Classical RBM universal approximation in $\ell^1$ and KL divergence (Le Roux--Bengio) | [`RigorousNN.RBM.classical_rbm_uat_l1`](RigorousNN/RBM/UAT.lean), [`RigorousNN.RBM.classical_rbm_uat_kl`](RigorousNN/RBM/UAT.lean) |
| Ch. 2 (RBM UAT) | Complex RBM universal approximation of arbitrary $n$-qubit quantum states | [`RigorousNN.RBM.complex_rbm_quantum_uat`](RigorousNN/RBM/UAT.lean) |
| Ch. 3 (Stabilizer RBM) | Exact RBM gadgets: parity constraint (1 unit), Hadamard/$CZ$ (1 unit, linked to `QICLean`), 3-body $CCZ$ (2 units) | [`RigorousNN.Stabilizer.parityConstraintRBM_eval`](RigorousNN/Stabilizer/Gadgets.lean), [`RigorousNN.Stabilizer.hadamardWeight_sum`](RigorousNN/Stabilizer/Gadgets.lean), [`RigorousNN.Stabilizer.czGadgetRBM_eval`](RigorousNN/Stabilizer/Gadgets.lean), [`RigorousNN.Stabilizer.cczGadgetRBM_eval`](RigorousNN/Stabilizer/Gadgets.lean) |
| Ch. 3 (Stabilizer RBM) | Exact RBMs for graph states, general $k$-hypergraph & symmetric states, toric code, 2D CZX plaquettes, unary $W$-state, and periodic 1D spin-1 AKLT MPS (`TNLean` + `QICLean`) | [`RigorousNN.Stabilizer.graphState_rbm`](RigorousNN/Stabilizer/Gadgets.lean), [`RigorousNN.Stabilizer.hypergraphState_rbm`](RigorousNN/Stabilizer/Hypergraph.lean), [`RigorousNN.Stabilizer.czxPlaquette_rbm`](RigorousNN/Stabilizer/Hypergraph.lean), [`RigorousNN.Stabilizer.akltUnary_rbm`](RigorousNN/Stabilizer/Hypergraph.lean) |
| Ch. 3 (Stabilizer RBM) | Lu--Gao--Duan binary Gauss-sum elimination, $\mathbb{F}_2$ constraint compression, and exact $\le \binom{n}{2} + n$ hidden-unit RBM for every Clifford-circuit stabilizer state | [`RigorousNN.Stabilizer.BinaryGaussSum.elim_one`](RigorousNN/Stabilizer/GaussSum.lean), [`RigorousNN.Stabilizer.compressParityConstraints`](RigorousNN/Stabilizer/NormalForm.lean), [`RigorousNN.Stabilizer.cliffordCircuit_has_exact_rbm`](RigorousNN/Stabilizer/Clifford.lean) |
| Ch. 4 (EPS & SBS) | Short-range RBMs as Entangled Plaquette States, fully connected RBMs as bond-dimension-$2$ String-Bond States over `TNLean.MPS.Tensor.Defs` | [`RigorousNN.SBS.shortRangeRBM_is_eps`](RigorousNN/SBS/EPS.lean), [`RigorousNN.SBS.StringBondState.ofMPSTensor_eval`](RigorousNN/SBS/SBS.lean), [`RigorousNN.SBS.rbm_is_sbs_bondDim_two`](RigorousNN/SBS/SBS.lean) |
| Ch. 4 (EPS & SBS) | Exact RBM representations of nonvanishing Jastrow wavefunctions ($\binom{n}{2}$ units), Majumdar--Ghosh dimers ($k$ units), and the chiral lattice Laughlin state ($\le \binom{2k}{2} + 4k$ units) | [`RigorousNN.SBS.jastrow_nonvanishing_rbm`](RigorousNN/SBS/Jastrow.lean), [`RigorousNN.SBS.majumdarGhosh_rbm`](RigorousNN/SBS/Jastrow.lean), [`RigorousNN.SBS.laughlin_rbm`](RigorousNN/SBS/Jastrow.lean) |
| Ch. 5 (DBM & TNS) | General Boltzmann machine to two-hidden-layer DBM reduction, phase gadget, Fusion Rules I & II, and exact Walsh--RBM local-tensor gadgets | [`RigorousNN.DBM.edgeSplit_gadget`](RigorousNN/DBM/Defs.lean), [`RigorousNN.DBM.fbm_to_dbm`](RigorousNN/DBM/Defs.lean), [`RigorousNN.DBM.fusionRuleI_eval`](RigorousNN/DBM/Gadgets.lean), [`RigorousNN.DBM.fusionRuleII_eval`](RigorousNN/DBM/Gadgets.lean), [`RigorousNN.DBM.nBodySpinRBM`](RigorousNN/DBM/Gadgets.lean) |
| Ch. 5 (DBM & TNS) | Exact DBM representations of universal quantum circuits over `QICLean.Circuit.Core.Qudit` ($\le G$ hidden, $\le G$ deep) and MPS/PEPS over `TNLean` | [`RigorousNN.DBM.quantumCircuit_to_dbm`](RigorousNN/DBM/Circuits.lean), [`RigorousNN.DBM.factorGraph_to_dbm`](RigorousNN/DBM/TensorNetworks.lean), [`RigorousNN.DBM.mps_to_dbm`](RigorousNN/DBM/TensorNetworks.lean), [`RigorousNN.DBM.peps_to_dbm`](RigorousNN/DBM/TensorNetworks.lean) |
| Ch. 6 (Constructive DBM) | Two-body Hubbard--Stratonovich, four-body, $i\pi/6$ constraint, $N$-body Ising RBM, and $+2$ hidden $N$-body diagonal DBM propagator updates | [`RigorousNN.ConstructiveDBM.twoBodyDecoupling`](RigorousNN/ConstructiveDBM/Gadgets.lean), [`RigorousNN.ConstructiveDBM.fourBodyDecoupling`](RigorousNN/ConstructiveDBM/Gadgets.lean), [`RigorousNN.ConstructiveDBM.nBodyIsingRBM`](RigorousNN/ConstructiveDBM/Gadgets.lean), [`RigorousNN.ConstructiveDBM.nBodyDiagPropagator_dbm`](RigorousNN/ConstructiveDBM/Gadgets.lean) |
| Ch. 6 (Constructive DBM) | Exact TFI and 1d-3h Heisenberg DBM propagators with linear $K$-step Trotter scaling over `QICLean` Pauli exponentials and `ManyBody.Edge` | [`RigorousNN.ConstructiveDBM.tfiDiagPropagator_dbm`](RigorousNN/ConstructiveDBM/TFI.lean), [`RigorousNN.ConstructiveDBM.tfiFieldPropagator_dbm`](RigorousNN/ConstructiveDBM/TFI.lean), [`RigorousNN.ConstructiveDBM.tfiTrotterKSteps_dbm`](RigorousNN/ConstructiveDBM/TFI.lean), [`RigorousNN.ConstructiveDBM.heisenbergBond1d3h_dbm`](RigorousNN/ConstructiveDBM/Heisenberg.lean), [`RigorousNN.ConstructiveDBM.heisenbergTrotterKSteps_dbm`](RigorousNN/ConstructiveDBM/Heisenberg.lean) |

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

## References

- G. Cybenko, *Approximation by superpositions of a sigmoidal function*, Math. Control Signals Syst. 2, 303–314 (1989).
- K. Hornik, *Approximation capabilities of multilayer feedforward networks*, Neural Netw. 4, 251–257 (1991).
- M. Leshno, V. Ya. Lin, A. Pinkus, and S. Schocken, *Multilayer feedforward networks with a nonpolynomial activation function can approximate any function*, Neural Netw. 6, 861–867 (1993).
- A. Pinkus, *Approximation theory of the MLP model in neural networks*, Acta Numer. 8, 143–195 (1999).
- N. Le Roux and Y. Bengio, *Representational power of restricted Boltzmann machines and deep belief networks*, Neural Comput. 20, 1631–1649 (2008).
- G. Montúfar and N. Ay, *Refinements of universal approximation results for deep belief networks and restricted Boltzmann machines*, Neural Comput. 23, 1306–1319 (2011).
- G. Carleo and M. Troyer, *Solving the quantum many-body problem with artificial neural networks*, Science 355, 602–606 (2017). [arXiv:1606.02318](https://arxiv.org/abs/1606.02318)
- X. Gao and L.-M. Duan, *Efficient representation of quantum many-body states with deep neural networks*, Nat. Commun. 8, 662 (2017). [arXiv:1701.05039](https://arxiv.org/abs/1701.05039)
- I. Glasser, N. Pancotti, M. August, I. D. Rodriguez, and J. I. Cirac, *Neural-network quantum states, string-bond states, and chiral topological states*, Phys. Rev. X 8, 011006 (2018). [arXiv:1710.04045](https://arxiv.org/abs/1710.04045)
- G. Carleo, Y. Nomura, and M. Imada, *Constructing exact representations of quantum many-body systems with deep neural networks*, Nat. Commun. 9, 5322 (2018). [arXiv:1802.09558](https://arxiv.org/abs/1802.09558)
- S. Lu, X. Gao, and L.-M. Duan, *Efficient representation of topologically ordered states with restricted Boltzmann machines*, Phys. Rev. B 99, 155136 (2019). [arXiv:1810.02352](https://arxiv.org/abs/1810.02352)

## License

Repository code is released under the [Apache License 2.0](LICENSE). Started from [oh-my-formalization](https://github.com/LionSR/oh-my-formalization).
