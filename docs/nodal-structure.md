# Where a Boltzmann machine can vanish

A restricted Boltzmann machine (RBM) wavefunction with complex weights is

$$
\Psi(v)=e^{c+a\cdot v}\prod_{j=1}^{m}\bigl(1+e^{\theta_j(v)}\bigr),\qquad \theta_j(v)=b_j+w_j\cdot v .
$$

It vanishes at $v$ exactly when one hidden unit has $e^{\theta_j(v)}=-1$. This note records what that single observation gives when it is combined with two standard tools, Lindsey's lemma and the Schmidt-rank bound. Every statement below is proved in Lean for arbitrary complex weights and for *exact* representation up to a nonzero scalar. The last section says what is known and unknown for approximation.

## Nodes are unions of equality sets

Split the visible units into two groups, $v=(x,y)$. Because $\theta_j$ is affine, $e^{\theta_j(x,y)}=\alpha_j(x)\beta_j(y)$. The zero set of hidden unit $j$ is

$$
Z_j=\{(x,y):\ \alpha_j(x)=-\beta_j(y)^{-1}\},
$$

the set where two labels agree. Such a set is a disjoint union of rectangles $A_\ell\times B_\ell$ whose row sets are pairwise disjoint and whose column sets are pairwise disjoint. The node set of an RBM with $m$ hidden units is a union of $m$ equality sets, for every bipartition simultaneously. [Nodal structure across a cut](../RigorousNN/RBM/NodalStructure.lean)

Let $H$ be a $\pm1$ matrix with orthogonal rows of squared norm $\kappa$, such as a Walsh–Hadamard matrix. Lindsey's lemma bounds its sum over a rectangle by $\sqrt{\kappa|A||B|}$. Summing over the labels with the Cauchy–Schwarz inequality gives

$$
\Bigl|\sum_{(x,y)\in Z_j}H(x,y)\Bigr|\le\sqrt{\kappa\,|X|\,|Y|}
$$

for every equality set. An equality set inside $\{H=1\}$ therefore has at most $\sqrt{\kappa|X||Y|}$ elements. If an RBM vanishes on all of $\{H=1\}$ and on $N_-$ entries of $\{H=-1\}$, then $|\{H=1\}|\le m(\sqrt{\kappa|X||Y|}+N_-)$.

## An exponential lower bound

Take $2L$ qubits and $\Psi_{\mathrm{vol},L}(v)=(-1)^{\sum_r v_rv_{L+r}}$, the product of $L$ controlled-$Z$ pairs. It is an RBM with $L$ hidden units, and the uniform state $|+\rangle^{\otimes 2L}$ is an RBM with none. Their difference

$$
\Phi_L(v)=1-(-1)^{\sum_r v_rv_{L+r}}
$$

vanishes exactly where the $2^L\times2^L$ Walsh–Hadamard matrix equals one. Any RBM with the same node set, in particular any RBM proportional to $\Phi_L$, has

$$
2^L\le 4m^2 .
$$

The bound holds in the binary and in the spin encoding, with no restriction on the magnitude or precision of the weights. [Superposition bound](../RigorousNN/RBM/NodalStructure.lean)

Three consequences follow.

* **Superposition.** The RBM class is not closed under addition, and the cost is exponential: two states with $0$ and $L$ hidden units have a difference that needs at least $2^{L/2-1}$.
* **Depth.** One latent bit selecting the branch makes $\Phi_L$ a factor graph with $L+1$ three-port tensors. The existing factor-graph theorem gives a two-hidden-layer Boltzmann machine with $32(L+1)$ hidden and $L+2$ deep units. This is an unconditional exponential separation between one and two hidden layers for exact representation. Gao and Duan obtain a separation for approximate representation assuming the polynomial hierarchy does not collapse. [DBM construction and separation](../RigorousNN/DBM/SuperpositionSeparation.lean) · [Gao and Duan, Nature Communications 2017](https://doi.org/10.1038/s41467-017-00705-2)
* **Tensor networks.** After the site permutation $r\mapsto2r$, $L+r\mapsto2r+1$ the same state is an open-boundary matrix product state of bond dimension three, and a linear tensorial RNN with three hidden units. The repository already shows that an $L$-hidden-unit RBM needs bond dimension $2^{L/2}$ as a periodic MPS. The two classes are therefore incomparable. [Bond-dimension-three MPS](../RigorousNN/RBM/OpenMPSSeparation.lean) · [Volume-law RBM](../RigorousNN/RBM/Entanglement.lean)

Physically $\Phi_L\propto(1-U)|+\rangle^{\otimes 2L}$ with $U=\prod_r CZ_{r,L+r}$, the projection of a product state onto the $U=-1$ sector of a diagonal, non-onsite $\mathbb Z_2$ symmetry. Projecting onto a sector of an *onsite* symmetry is cheap, as the next section shows.

### The same bound beyond RBMs

A hidden-unit factor $1+\alpha(x)\beta(y)$ is a matrix of rank two. For any rank-two matrix $F(x,y)=a(x)b(y)+c(x)d(y)$ the zero set is a union of three equality sets: vanishing rows, vanishing columns, and pairs with $[a(x):c(x)]=[-d(y):b(y)]$ on the projective line. Orthogonality is equality only in dimension two, so the argument stops at rank two. A product of $M$ rank-two factors with the nodes of $\Phi_L$ has $2^L\le36M^2$. This covers two-site Jastrow and correlator factors crossing the cut, bond-dimension-two strings crossing it once, and hybrids of these with RBM units. [Rank-two products](../RigorousNN/RBM/NodalStructure.lean)

## Particle-number sectors need only logarithmically many hidden units

Let $|v|$ be the Hamming weight. The hidden unit with uniform coupling $\pi i/2^t$ and bias $-\pi ik/2^t$ contributes $1+\exp(\pi i(|v|-k)/2^t)$, which vanishes exactly when the $2$-adic valuation of $|v|-k$ equals $t$. Using $t=0,\dots,K-1$ gives

$$
\Psi_{n,k,K}(v)=\mathbf 1\bigl[\,|v|\equiv k \pmod{2^K}\bigr]
$$

with $K$ hidden units. For $2^K>\max(k,n-k)$ this is the indicator of the sector $|v|=k$, the unnormalized Dicke state. For $n=2^K$ and $k=0$ it is the GHZ state. [Sector construction](../RigorousNN/RBM/SectorProjection.lean)

At half filling the construction is optimal. The Schmidt-rank bound $\operatorname{rank}\le2^m$ and an $(L+1)\times(L+1)$ identity submatrix of the half-chain matrix give $L+1\le2^m$. Hence

> an RBM with $m$ hidden units equals the indicator of $|v|=L$ on $2L$ qubits if and only if $L<2^m$.

The minimal number of hidden units is the number of binary digits of $L$. For comparison, the stabilizer route to the GHZ state uses $n-1$ hidden units, and Pei and Clark call an exact representation compact when it has at most as many hidden as visible units. For real RBM distributions, Martens et al. show that every density depending only on the number of ones is efficiently representable; the construction here is exact, complex and logarithmic. [Pei and Clark, J. Phys. A 2021](https://arxiv.org/abs/2103.09146) · [Martens et al., NeurIPS 2013](https://papers.neurips.cc/paper_files/paper/2013/file/7bb060764a818184ebb1cc0d43d382aa-Paper.pdf)

## What is and is not claimed

**Exactness.** The lower bounds use exact zeros. They say nothing by themselves about approximation. A basis state such as $|1\cdots1\rangle$ shows the difference: its exact representation needs hidden units to create the zeros, while a large visible bias approximates it with none.

**Approximation of $\Phi_L$.** The rank argument is robust but only linear. A Hadamard product of $m$ rank-two matrices has rank at most $2^m$. Across the half-chain cut $\Phi_L$ has one singular value $2^L$ and $2^L-2$ singular values $2^{L/2}$, so a relative $\ell^2$ error below $1/2$ forces rank at least $2^{L-1}$ and hence $m\ge L-1$. This paragraph is a remark and is not formalized. Between the linear bound and the exponential exact bound we know of no result for unrestricted complex weights. For real RBMs, Martens et al. prove that a distribution built from the inner-product function is not efficiently representable under an exponential bound on the size of the weights. [Martens, Chattopadhyay, Pitassi and Zemel, NeurIPS 2013](https://papers.neurips.cc/paper_files/paper/2013/file/7bb060764a818184ebb1cc0d43d382aa-Paper.pdf)

**A regime without nodes, formalized.** Suppose no hidden unit crosses the unit circle: for each $j$ either $\operatorname{Re}\theta_j(v)\le-\gamma$ for all $v$ or $\operatorname{Re}\theta_j(v)\ge\gamma$ for all $v$. Then $\log|1+e^{\theta_j}|$ is an absolutely convergent series of rank-one matrices across the cut, and the vector form of Lindsey's lemma bounds the correlation of $\log|\Psi|$ with a Hadamard pattern by $(A+2m/(e^{\gamma}-1))\sqrt{\kappa|X||Y|}$, where $A$ bounds the real parts of the parameters. If $|\Psi|$ is larger by a factor $e^{\Gamma}$ on the allowed configurations of $\Phi_L$ than on the forbidden ones, with threshold $e^{\tau}$, then

$$
\frac{\Gamma}{2}\,2^{L/2}\le A+|\tau|+\frac{2m}{e^{\gamma}-1}.
$$

This is an exponential lower bound at *fixed* contrast, with no exact zero. It leaves open only hidden units whose angle crosses $\operatorname{Re}\theta=0$ somewhere without producing an exact zero. [Gapped hidden units](../RigorousNN/RBM/GappedContrast.lean)

**Crossing the unit circle with bounded dynamic range, formalized.** Hidden angles may also wind around the unit circle. Suppose only that every hidden factor has modulus in $[e^{-T},e^{T}]$. Put $t=|1+\alpha(x)\beta(y)|^2\in[e^{-2T},e^{2T}]$, $c$ the midpoint of this interval and $s=(t-c)/c$, so $|s|\le\tanh 2T<1$. Since $t=1+2\operatorname{Re}(\alpha\beta)+|\alpha|^2|\beta|^2$, every column of $s^k$ is a polynomial of degree $2k$ in $\operatorname{Re}\alpha$ and $\operatorname{Im}\alpha$ and lies in a space of dimension $(2k+1)^2$. Lindsey's lemma in rank-times-Frobenius form, applied term by term to $\log(1+s)=\sum_k(-1)^{k+1}s^k/k$, bounds the correlation of $\log|1+\alpha\beta|$ with the Hadamard pattern by $(T+e^{4T})\sqrt{\kappa|X||Y|}$. At fixed contrast this gives

$$
\frac{\Gamma}{2}\,2^{L/2}\le A+|\tau|+m\,(T+e^{4T}).
$$

For classical RBMs with real angles $|\theta_j|\le B$ the factors lie in $[1,e^{B+1}]$, so a real RBM distribution whose log-probabilities separate the two classes of the pattern by $\Gamma$ needs $m\ge(\Gamma 2^{L/2}/2-A-|\tau|)/(B+1+e^{4(B+1)})$ hidden units. This is a bounded-weight statement in the spirit of Martens et al., for a different distribution and with an explicit constant. [Bounded dynamic range](../RigorousNN/RBM/BoundedRangeContrast.lean) · [Classical RBMs](../RigorousNN/RBM/ClassicalContrast.lean)

**The remaining regime, not formalized.** The bounds degrade when hidden factors come exponentially close to zero, $T\gtrsim L$. Exact zeros are covered by the first theorem of this note. Between the two lies the regime of deep near-zeros, which is exactly where the counting of equality sets and the Fourier argument have to be combined. We have not done this.

**Related work.** Zero patterns of *real* RBM distributions and of mixtures of products are studied by Montúfar and Morton in the closure of the model. Lindsey's lemma and rectangle arguments are standard in communication complexity. We did not find the equality-set description of the nodes of complex RBM wavefunctions, the exponential bound for $\Phi_L$, or the logarithmic sector construction in the literature we searched; this is a statement about our search, not a priority claim. [Montúfar and Morton, SIAM J. Discrete Math. 2015](https://arxiv.org/abs/1206.0387)

## Companion results added with this note

* **Born machines against hidden Markov models.** For $\psi(a,b)=1-|a\cap b|$ on pairs of subsets of an $n$-set, the Born distribution $\psi^2/Z$ passes through a cut of bond dimension $n+1$, while every nonnegative factorization of any matrix with the same support has at least $(3/2)^n$ terms. The proof is the Kaibel–Weltge rectangle lemma. This formalizes a known separation; the reading for probabilistic tensor networks is due to Glasser et al. [Lean proof](../RigorousNN/Autoregressive/Evidence/BornNonnegativeRank.lean) · [Kaibel and Weltge, DCG 2015](https://doi.org/10.1007/s00454-014-9655-9) · [Glasser et al., NeurIPS 2019](https://arxiv.org/abs/1907.03741)
* **Attention as energy descent.** For the dense associative memory energy $E(\xi)=-\beta^{-1}\log\sum_ie^{\beta\langle x_i,\xi\rangle}+\tfrac12\|\xi\|^2$, one softmax attention read $T$ satisfies $E(T\xi)\le E(\xi)-\tfrac12\|T\xi-\xi\|^2$. For $\pm1$ patterns at Hamming distance at least $D$ from the target and a query with at most $\rho$ errors, one step recovers every sign when $(N-1)e^{-2\beta(D-2\rho)}<1$, and at $\rho=0$ an explicit family shows that the constant cannot be improved. A Gilbert–Varshamov code makes the number of stored patterns exponential in the dimension. The descent and capacity statements formalize Ramsauer et al. and Demircigil et al. in deterministic form. [Lean proof](../RigorousNN/NN/Hopfield.lean) · [Ramsauer et al., ICLR 2021](https://arxiv.org/abs/2008.02217) · [Demircigil et al., J. Stat. Phys. 2017](https://arxiv.org/abs/1702.01929)
* **Decimation as a hidden layer.** Summing out a hidden spin coupled with weight $K$ to two visible spins gives an Ising bond $K'=\tfrac12\log\cosh2K$, so $\tanh K'=\tanh^2K$. A stack of $L$ layers gives $\tanh K^{(L)}=(\tanh K)^{2^L}$ and halves the correlation length at each layer. [Lean proof](../RigorousNN/RBM/Renormalization.lean) · [Mehta and Schwab, 2014](https://arxiv.org/abs/1410.3831)

## Open problems

1. Does every RBM that approximates $\Phi_L$ to constant fidelity need superpolynomially many hidden units? Exact representation and fixed contrast with hidden factors of modulus in $[e^{-T},e^T]$, $e^{4T}\ll 2^{L/2}$, are settled above. Factors with deep near-zeros remain open, as does fidelity, which allows errors on a vanishing fraction of configurations.
2. What is the exact hidden-unit complexity of the W state, and of a single basis state? For $|1\cdots1\rangle$ the question is purely combinatorial: an RBM with $m$ hidden units equals $c\,\delta_{1\cdots1}$ if and only if the cube minus one vertex is covered by $m$ sets $\{v:\sum_i a_iv_i\equiv b \pmod N\}$ that miss the vertex. The sector construction gives $m=\lceil\log_2(n+1)\rceil$, so a product state can need hidden units only through its zeros, and only logarithmically many. Exhaustive search over all such covers confirms that this is optimal for $n\le4$ (two sets suffice for $n=3$, three are needed for $n=4$). Over the reals Alon and Füredi show that $n$ affine hyperplanes are needed; we conjecture that $\lceil\log_2(n+1)\rceil$ is optimal for modular hyperplanes. The natural induction, which removes one hyperplane and halves the cube, fails: the subset sums of $n$ copies of $w/10$ avoid $w$ only on blocks of size not dividing $10$. [Alon and Füredi, European J. Combin. 1993](https://doi.org/10.1006/eujc.1993.1011)
3. Which physically natural constraints have node sets with large equality-cover number? Candidates are sectors of non-onsite symmetries and kinematic constraints such as blockade or dimer rules.
4. Does an analogous obstruction exist for factors of rank three, where orthogonality is no longer equality?
