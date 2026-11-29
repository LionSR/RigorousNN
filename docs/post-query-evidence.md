# Which functions can a shared context representation answer?

An encoder receives a context $x$ before it knows the query $q$. Its representation must serve every subsequent query. We study shared linear measurements of real values, finite encodings of binary documents, and the virtual bond of a Born matrix product state. A lower bound applies to the specified interface. The proofs supply matching constructions where an optimum is claimed.

## How much of a value table can scalar softmax forget?

Fix the keys to $0,\ldots,n-1$. For a scalar query $t$, the output on a value table $x$ is $\sum_i p_i(t)x_i$, where $p_i(t)=\exp(t i)/\sum_j\exp(t j)$. A reader gets a fixed linear summary $Ax$ before it learns $t$. Afterwards it can read up to $r$ entries of $x$, choosing each address from everything it has seen. For any infinite set of distinct real query values, such a reader is exact for every query and every $\|x\|_2\le1$ if and only if

$$
\operatorname{rank}(A)+r\ \ge\ n .
$$

The query has just one real parameter. Nevertheless, any $n$ distinct queries yield $n$ independent rows by the Vandermonde determinant. Following each query on the zero input gives a set of addresses. There are finitely many such sets, so some set recurs on $n$ independent rows. Exactness forces those rows to lie in the span of that set and the cache. Conversely, one fixed set of coordinate vectors can complete the cache row space to a basis, giving a reader that works for every query. On the same query, keys, payloads, mask and native head, unnormalized linear attention returns $t\sum_j jx_j$. One scalar stored before the query suffices for all real values. The normalized native head satisfies the rank criterion even on unrestricted real values. [Same-head comparison](../RigorousNN/Autoregressive/Evidence/ScalarAttentionComparison.lean) · [Scalar softmax characterization](../RigorousNN/Autoregressive/Evidence/ScalarSoftmaxRigidity.lean)

### What changes at positive error?

For every accuracy $\varepsilon>0$ there is a width $w$ that works for **all** lengths when the scalar scores satisfy $|t k_i|\le1$ and values satisfy $|x_i|\le1$. Before the query, store key moments $\sum_i k_i^a$ and value moments $\sum_i k_i^a x_i$ for $0\le a<w$. At query time the ratio of two Taylor polynomials approximates the normalized output uniformly. The key moments are public if the keys are fixed. The width can depend on the tolerance, and one choice serves all lengths on the bounded-score domain. [Length-independent value cache](../RigorousNN/Autoregressive/Evidence/ScalarSoftmaxApproximation.lean) · [Taylor approximation](../RigorousNN/Autoregressive/AttentionApproximation.lean)

In the other direction, fix $n$ and $r<n$. There exists $\delta_{n,r}>0$, chosen **before** the cache matrix and decoder, such that any method with $\operatorname{rank}(A)+r<n$ has worst-case error greater than $\delta_{n,r}$ on a value vector of Euclidean norm at most one and a scalar query with every logit in $[-1,1]$. A finite panel suffices. Every $n$ of its rows remain independent under sufficiently small perturbations. If the panel is large enough, $n$ of its approximants share a single zero-transcript read set. They cannot lie in a deficient subspace and remain independent. The radius can depend on $n,r$. Its optimal dependence on the length and read budget remains open here. [Uniform finite-panel lower bound](../RigorousNN/Autoregressive/Evidence/ScalarSoftmaxUniformGap.lean)

### Optimal approximation for a specified cache

Fix a real matrix $P$ of attention rows and a shared linear cache $x\mapsto Ax$. For a known row $p$, let $e_r(p,A)$ be the smallest worst-case absolute error on $\|x\|_2\le 1$ among algorithms that receive $Ax$ and read at most $r$ individual coordinates of $x$. Each address may depend on the previous answers, and the decoder may be nonlinear. Then

$$
e_r(p,A)=\min_{|S|\le r}
\operatorname{dist}\!\left(p,\operatorname{rowspan} A+
                       \operatorname{span}\{e_i:i\in S\}\right).
$$

To prove the lower bound, follow the adaptive decoder on the zero input. Its transcript fixes a set $S$. A unit vector parallel to the orthogonal residual, and its negative, produce the same cached measurements and the same replies at every step of that transcript. The decoder gives the same answer on both inputs, while the desired answers have opposite signs. For the upper bound, read the chosen coordinates and use the coefficients of the orthogonal projection. Consequently the whole family is exactly representable if and only if $P=LA+B$ with at most $r$ nonzero entries in each row of $B$. Different rows may choose different coordinates. The native attention instance freezes the queries, keys and mask while varying the values. [Adaptive lower bound and factorization](../RigorousNN/Autoregressive/Evidence/HybridValueMinimax.lean) · [Native attention instance](../RigorousNN/Autoregressive/Evidence/Dense.lean)

## One additional read changes the asymptotic storage requirement

A binary document has $n$ ordered bits. The query supplies two endpoints and asks for their interval XOR. The encoder may be any function into $m$ bits. Subsequent computation is unrestricted, and each of the at most $r$ adaptive reads reveals one original bit. Let $C_r(n)$ denote the minimum $m$ giving exact answers on every document and interval.

* **One read.** Saving $s$ cache bits, so $m=n-s$ with $0\le s\le n$, is possible exactly when
  $\binom{s+1}{2}+(s\bmod 2)\lfloor (s-1)/2\rfloor\le n$.
  The correction is zero when $s=0$. On each fiber of the encoder, a one-read answer is constant or affine in the bit it reads. Using a largest fiber yields a linear cache of at most the original cardinality. Restricted prefix parities give a walk whose edges represent raw coordinates. A shortest walk covering the edges of a complete graph yields the matching cache. The parity correction counts the extra traversals forced by odd vertex degrees. [Linearization](../RigorousNN/Autoregressive/Evidence/ExactOneRead.lean) · [Optimal walk construction](../RigorousNN/Autoregressive/Evidence/IntervalTour.lean) · [Necessity and sufficiency](../RigorousNN/Autoregressive/Evidence/IntervalSharp.lean)
* **Every even budget.** For $r=2d$, $C_r(n)=\lfloor n/(r+1)\rfloor$. Disjoint blocks of $r+1$ coordinates give a lower bound even for nonlinear encoders. To attain it, partition the prefix endpoints into blocks of at most $r+1$, cache the parities of their centers relative to a common center, and correct each endpoint with at most $d$ reads. Relative center parities suffice because the common offset cancels in the interval XOR. [Lower bound and matching construction](../RigorousNN/Autoregressive/Evidence/IntervalReread.lean)

With one read the cache must store $n-O(\sqrt n)$ bits. Allowing $2d$ reads, for each fixed $d\ge1$, saves a fraction $(C_1(n)-C_{2d}(n))/n\to 2d/(2d+1)$ of the input length. These statements quantify over every nonlinear encoder and adaptive decoder. [Limit of the operational minimum](../RigorousNN/Autoregressive/Evidence/IntervalScaling.lean) · [Background on linear data structures and rigidity](https://doi.org/10.4230/LIPIcs.ITCS.2020.35)

## One task for attention and a tensor network

Given two consecutive $k$-bit words $u,v$, return $\mathbf{1}_{u=v}$. The token at each position receives only its own bit and its public pair label. One native full-mask attention head (linear or uniform softmax) counts the ones in each pair. Two ReLU features per pair detect a count of one, precisely a disagreement. A final ReLU tests for no disagreements.

For an open-boundary MPS representing the same scalar function, with the first word followed by the second, the minimum bond dimension is exactly $2^k$. Cutting between the words gives the identity matrix on $k$-bit words. The general prefix-rank construction attains the bound. This is an ordering-sensitive separation. For a Born interpretation with a uniformly chosen first word, mean copy probability at least $1-\delta$ already forces $D\ge (1-\delta)2^k$. [Native heads, ordered tensor train and noisy converse](../RigorousNN/Autoregressive/Evidence/PairedEquality.lean)

The repository's earlier de Bruijn separation allows arbitrary binary tree topology and leaf order. Its sites are all $d$-bit words, hence $n=2^d$. The cited $65{,}536$-site result instantiates $d=16$; the representation theorem itself holds for every $d\ge2$. [General separation and its specialization](../RigorousNN/Autoregressive/DeBruijnState.lean)

## Observable distributions constrain a tensor bond

Cut an open-boundary MPS between a prefix $x$ and continuation $y$, and take conditional Born probabilities proportional to the squared amplitude. A nonzero column is normalized to a distribution. If the bond dimension is $D$, then for any disjoint continuation events $E_j$ and chosen prefixes $x_j$,

$$
\sum_j \Pr(E_j\mid x_j)\le D.
$$

The amplitude columns lie in a common subspace of dimension at most $D$. The squared magnitude of any normalized column at a coordinate is at most the corresponding diagonal entry of the orthogonal projector onto that subspace. Disjointness allows summing each entry once, and the projector trace is its rank. The argument permits arbitrary complex phases. If each of $k$ distinct witness prefixes is approximated within total variation $\delta$, a measured disjoint-event score $W$ for the target gives $D\ge W-k\delta$. This converts a conditional distribution implemented by another representation into a necessary MPS bond. [Phase-independent bound, stability and open MPS instance](../RigorousNN/Autoregressive/Evidence/BornCopy.lean)

For a finite channel define $L(P)=\sum_y\max_x P(y\mid x)$. An input-independent stochastic readout can only decrease $L$, and independent channels satisfy $L(\bigotimes_i P_i)=\prod_i L(P_i)$. Thus a single MPS cut implementing a product of independent readouts must have $D\ge\prod_i L(P_i)$, even when a decoder sees the whole sampled suffix. For approximate implementation subtract the sum, over inputs, of their conditional total variation errors when columns are normalized. For an $N$-symbol alphabet and $1\le D\le N$, the best worst-case copying probability among amplitude matrices factoring through $D$ dimensions is exactly $D/N$. A partial Fourier matrix gives the same success on every symbol. This attainment concerns the matrix at one cut. [Composition, stability and sharp copying](../RigorousNN/Autoregressive/Evidence/BornDistinguishability.lean) · [Maximal leakage for finite channels](https://doi.org/10.1109/TIT.2019.2962804)

There is also a robust comparison for noisy copying. For $0<e<1$, independent binary softmax draws can flip each of $m$ input bits with probability $e$ using one pair of scalar query and key maps shared across positions. Suppose a Born MPS encodes the word as a positive-mass prefix and its decoded suffix approximates this output channel within mean conditional total variation $\delta$ on uniform inputs. For every Hamming radius $a$, it must satisfy
$$
D\sum_{j=0}^a\binom mj\;\ge\;2^m\left(\Pr[\operatorname{Bin}(m,e)\le a]-\delta\right).
$$
The binomial sum on the left counts the candidate messages within that radius of an observed word. The mass on the right is computed from the specified channel. The converse covers $0\le e\le1$ and allows the decoder to use the entire sampled suffix. Fix $0<e<1/2$ and $\delta<1$ and require this accuracy at every length. Then there are constants $C>0$ and $b>1$ such that the bond is at least $C b^m$ at every sufficiently large length $m$, even if the encoder, cut and decoder vary with length. [Exponential separation](../RigorousNN/Autoregressive/Evidence/BornNoisyCopyAsymptotic.lean) · [Softmax realization and Born converse](../RigorousNN/Autoregressive/Evidence/BornNoisyCopy.lean)

## Which functions survive a permutation-equivariant loop?

Suppose positions in class $g$ share an embedding for each binary payload, all tokens can attend to one another, and the scalar answer is decoded from a distinguished query slot. Across all widths and loop counts, the functions realized by a tied permutation-equivariant stack are **exactly** the functions of the class histograms. Within-class permutations fix the query slot, and two documents with the same histograms differ by such a permutation. For the converse, one explicit native linear head outputs each class count. A shallow ReLU network then interpolates any labeling of these finitely many count vectors. Uniform softmax also computes the same counts at the fixed sequence length. With shared features and a linear output, the least number of features sufficient for every labeling is the number of histograms, $\prod_g(n_g+1)$. [Equivariance across iterations](../RigorousNN/Autoregressive/Evidence/CollisionStack.lean) · [Native construction and converse](../RigorousNN/Autoregressive/Evidence/HistogramRepresentation.lean)

## Other restrictions on reading a context

* A native linear attention head with key dimension $n$ and a width-two ReLU network of logarithmic depth computes the parity of any query-selected subset of $n$ binary values. A simulator may precompute an arbitrary $S$-state summary and any $L$ binary cells before learning the subset. To approximate this scalar with absolute error below $1/2$ on every input, $r$ adaptive cell reads must satisfy $S\sum_{j=0}^r\binom Lj\ge 2^n$. Encoding the cells is unrestricted. With one read and no free summary, the minimal mean squared error on uniformly distributed values and masks is attained by storing distinct nonzero parity answers and returning one half on uncovered masks. [Native operator, lower bound and optimal one-read decoder](../RigorousNN/Autoregressive/Evidence/DenseSimulation.lean)
* A normalized dot-product readout with separate document and query embeddings can realize $L$ distinct Walsh-parity signs with common margin at most $1/\sqrt L$, regardless of the embedding dimension. The norm-bounded margin profile has a matching construction. This refines an approximation question by specifying both the readout and its robustness. [Margin bound and attaining embeddings](../RigorousNN/Autoregressive/Evidence/Margin.lean)
* The order of access matters for a pointer followed by a label. A one-round reader preselects label addresses before the pointers become available. A two-round reader can use the first reply to choose the second address. The finite counting theorem bounds the former even when it pools all selected replies across requests. Turing simulation over an extensible rollout concerns a different resource. [One- versus two-round theorem](../RigorousNN/Autoregressive/Evidence/TwoHopRound.lean) · [Existing looped interpreter](../RigorousNN/Autoregressive/LoopedScalarInterpreter.lean)

The blueprint records the mathematical statements and their proof dependencies. The repository-wide build, admission scan and transitive axiom audit cover these declarations. [Blueprint source](../blueprint/src/chapter/ch08_evidence.tex)
