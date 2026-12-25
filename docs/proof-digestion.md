# Proof digestion notes

This document records the mathematical digestion of the source papers before
formalization, highlighting exact algebraic identities, encoding conversions,
and discrepancies caught in the source LaTeX.

## 1. Feedforward Neural Network UAT (Cybenko 1989; Hornik 1991; Leshno--Lin--Pinkus--Schocken 1993)

A single-hidden-layer feedforward neural network with activation
$\sigma : \mathbb{R} \to \mathbb{R}$ and width $m$ computes
$$
  f(x) = \sum_{j=1}^{m} c_j \,\sigma\!\left(\langle w_j, x \rangle + b_j\right)
  \qquad (x \in \mathbb{R}^d).
$$
The set $\mathcal{N}_d(\sigma) \subset C(K, \mathbb{R})$ of all single-hidden-layer
realizations on a compact set $K \subset \mathbb{R}^d$ is a real linear subspace.

The proof separates the activation from the dimension.

- **One dimension, continuous non-polynomial $\sigma$ (Leshno--Lin--Pinkus--Schocken 1993).**
  Mollify $\sigma$; derivatives in the weight at $0$ give every monomial $t^k$.
- **One dimension, continuous sigmoidal $\sigma$ (Cybenko 1989).** A polynomial with a finite
  limit at $+\infty$ is constant, so no polynomial has the limits $0$ and $1$ at $\mp\infty$.
  The previous step applies. Monotonicity of $\sigma$ is not used.
- **One dimension, $\ReLU$.** The ramp $\ReLU(t) - \ReLU(t-1)$ is a continuous sigmoidal
  function, so the previous step applies with two $\ReLU$ units for each ramp.
- **From one dimension to $d$ (`uat_of_oneDim`).** The span of
  $x \mapsto \cos\langle w, x\rangle$ and $x \mapsto \sin\langle w, x\rangle$ is a subalgebra
  of $C(K, \mathbb{R})$ by the product-to-sum identities. It separates points: if
  $x_i \ne y_i$, take $w = e_i / |x_i - y_i|$ and use $1 \notin 2\pi\mathbb{Z}$. By
  Stone--Weierstrass it is dense (`trigRidge_dense`). Each generator is a continuous function
  of the single variable $\langle w, x\rangle$, which ranges over a compact interval, so
  density in one dimension gives density on every compact $K \subset \mathbb{R}^d$.
- **Density in $C^1$** (`hsw_c1_uat`). The same reduction with derivatives. A smooth function with
  compact support is an integral of plane waves, and an integral in a Banach space lies in the
  closed span of its integrand; use the space of continuous functions $K \to \mathbb{R} \times
  (\mathbb{R}^d)^*$ and the pairs of a wave and its derivative.
- **Bounded activations on all of $\mathbb{R}^d$** (`hornik_lp_uat_of_bounded`, Hornik 1991).
  Neither continuity nor compactness is available. Let $\hat\theta$ have compact support away from
  $0$ and let $w$ be the inverse Fourier transform of $g(u/\sigma)\hat\theta(\sigma)$, which is
  smooth with compact support. Then $\int\psi(\langle a, x\rangle + b)\,w(a,b) = g(x)\int\psi\theta$,
  because $\int w(a, s - \langle a, x\rangle)\,da$ has the transform $g(x)\hat\theta(\sigma)$ in $s$.
  A $\theta$ with $\int\psi\theta \ne 0$ exists unless $\psi$ is almost everywhere constant, and in
  that case density fails (`hornik_lp_counterexample`).
- **Quantum states.** On the finite set $\{0,1\}^n$ every $\psi$ is the restriction of a
  continuous function; real and imaginary parts are approximated separately.

### 1a. Barron rates by sampling (Barron 1993; Maurey)

One sampling statement carries all the $L^2$ rates. For vectors $G_j$ of norm at most $B$ with
mean $f$ under a probability vector $p$, some average of $m$ of them has squared error at most
$(B^2 - \|f\|^2)/m$ (`maurey_empirical_bound`). The vectors are chosen one after another: with
$x_j = f - G_j$ and $V = \sum_j p_j\|x_j\|^2 \le B^2 - \|f\|^2$, the mean of $\|S + x_j\|^2$ is
$\|S\|^2 + V$, so each step can be chosen to add at most $V$ to the squared norm of the sum. Applied to the signed ridge functions $\pm C\,\sigma(\langle w_j, x\rangle + b_j)$
with $C = \sum_j |c_j|$ it gives `barron_l2_rate_variance_reduced`; dropping $\|f\|^2$ gives
`barron_l2_rate`, and centering $\sigma$ halves the constant. The Fourier--Barron theorem needs
two facts about the ridge function only: cosines on bounded intervals are combinations of its
translates and dilates of total weight $2a$, and sampling such a combination has the centered
rate. It is proved once for a ridge function with these properties and used for the ramp and
the logistic function.

Barron's theorem itself (`barron_sigmoidal_l2_rate` in `RigorousNN/FNN/BarronTheorem.lean`)
allows any first Fourier moment, any probability measure on the ball, and any bounded sigmoidal
function. A wave $e^{iz} - 1$ on $[-A, A]$ is an integral of indicators of half-lines of total
weight $2A$, so $f - f(0)$ is an integral of indicators of half-spaces of total weight $2rC$. By
separation it is in their closed convex hull in $L^2(\mu)$. The sampling bound is
$(B^2 - \|f\|^2)/n$, strictly below $B^2/n$ for $f \ne 0$, and this room pays for the passage to
the closure and for replacing indicators by $\varphi(s(z - t) + \sqrt s)$. So no extra $\eta$
appears.

### 1b. Depth versus width for $\ReLU$ networks (Telgarsky 2016; Yarotsky 2017; Zhang et al. 2017)

The reusable mechanism is a *breakpoint calculus* for functions of one variable.

- **Definition.** $f : \mathbb{R} \to \mathbb{R}$ is continuous piecewise affine with
  breakpoints in a finite set $S$ if $f$ is affine on every $[a,b]$ whose interior avoids
  $S$. No ordering of $S$ and no enumeration of pieces is used: sums need no bookkeeping,
  and the only nontrivial closure step is composition with $\ReLU$.
- **$\ReLU$ step.** The breakpoint-free regions are indexed by their left end (an element
  of $S$, or $-\infty$); on each region $f$ has one formula $cx + d$, and adding the zero
  $-d/c$ of each formula gives a set $Z$ with $|Z| \le |S| + 1$ such that $\ReLU \circ f$
  has breakpoints in $S \cup Z$. Inducting over layers gives $|S| + 1 \le (m+1)^L$.
- **Lower bounds by counting gaps.** If each of $N$ consecutive gaps of a monotone
  sequence contains a point of $S$, then $|S| \ge N$. An affine function cannot realize
  the pattern below/above/below a level on three ordered points (uniform separation), and
  on three *equally spaced* points it has weighted $\ell^1$ distance at least $1$ from the
  pattern $0, 1, 0$ (mean separation). The same gap count gives the lower bound
  $\kappa\,(w-u)^2 \le 4\varepsilon (n+1)^2$ for any function on $[u,w]$ whose second differences
  $F(p) + F(q) - 2F\bigl(\tfrac{p+q}{2}\bigr)$ are at least $\kappa (q-p)^2$; for $x^2$ this
  holds with equality and $\kappa = \tfrac12$. Every $C^2$ function on the cube that is not
  affine has such a curved segment (Yarotsky 2017, Theorem 6).
- **Tent map.** With $T(x) = 2\ReLU(x) - 4\ReLU(x - \tfrac12)$, $T^k(j/2^k) = j \bmod 2$
  for $0 \le j \le 2^k$ (induction on $k$, parity preserved by $j \mapsto 2^{k+1} - j$).
  This single identity yields the sawtooth separation, parity in logarithmic depth, and,
  through $q(y) = \tfrac14\bigl(T(y) + q(T(y))\bigr)$ for $q(y) = y - y^2$, Yarotsky's
  exact remainder $x - \sum_{s \le m} T^s(x)/4^s - x^2 = q(T^m(x))/4^m$.
- **Invariants for recursively defined networks.** Each deep network is defined by a
  tail recursion carrying a stage index, and its correctness is an invariant on the hidden
  vector (which coordinates hold which nonnegative quantities). Quantities that must pass
  through $\ReLU$ unchanged are kept nonnegative: partial sums of the Yarotsky series
  dominate $x^2$; positive and negative parts of a shallow network are accumulated
  separately; states of a matrix-product recurrence are shifted by a bound $K$ valid on
  the finite set $\{0,1\}^n$.
- **Gating.** For a bit $\beta \in \{0,1\}$ and $|u| \le K$,
  $\beta u = \ReLU(u - K + 2K\beta) - K\beta$. This turns the bit-controlled recurrence
  $s_{k+1} = s_k W_k + x_k\, s_k \Delta_k$ (an MPS with $W_k = A_k^0$,
  $\Delta_k = A_k^1 - A_k^0$) into an exact $\ReLU$ network of width $n + 2D$.
- **Memorization.** A linear functional separating finitely many points is found by
  perturbing along one coordinate and avoiding finitely many values; the projected points
  are then fitted in increasing order, each new neuron $\ReLU(\langle a, x\rangle - b)$
  vanishing on all earlier points.

## 2. Classical and Quantum RBM Universal Approximation (Le Roux & Bengio 2008; Carleo & Troyer 2017)

- **Binary $\{0,1\}$ RBM** (`RigorousNN/RBM/Defs.lean`):
  Parameters $(c, a, b, W)$ with $c \in \mathbb{C}$ (optional global scale/bias),
  $a : \mathrm{Fin}\, n \to \mathbb{C}$, $b : \mathrm{Fin}\, m \to \mathbb{C}$,
  $W : \mathrm{Fin}\, m \to \mathrm{Fin}\, n \to \mathbb{C}$.
  $$
    \Psi_{\mathrm{RBM}}(v)
    = e^c \sum_{h \in \{0,1\}^m} \exp\!\left(\sum_i a_i v_i + \sum_j b_j h_j + \sum_{j,i} W_{ji} h_j v_i\right)
    = e^{c + \sum_i a_i v_i} \prod_{j=1}^{m} \bigl(1 + \exp(b_j + \sum_i W_{ji} v_i)\bigr).
  $$
- **Spin $\{-1,+1\}$ RBM** (Carleo--Troyer 2017; Glasser et al. 2018):
  With $s_i = 2 v_i - 1 \in \{-1, +1\}$ (or $1 - 2 v_i$) and $h_j \in \{-1, +1\}$:
  $$
    \Psi_{\mathrm{spin}}(s)
    = \sum_{h \in \{-1,+1\}^m} \exp\!\left(\sum_i \tilde a_i s_i + \sum_j \tilde b_j h_j + \sum_{j,i} \tilde W_{ji} h_j s_i\right)
    = e^{\sum_i \tilde a_i s_i} \prod_{j=1}^{m} 2 \cosh\!\bigl(\tilde b_j + \sum_i \tilde W_{ji} s_i\bigr).
  $$
  We prove an exact bidirectional equivalence between binary and spin RBMs with
  identical hidden-unit count $m$ (up to global prefactor $e^c$).
- **Classical RBM UAT (Le Roux & Bengio 2008; Montúfar & Ay 2011, Theorem 1 and its corollary)**
  (`classical_rbm_uat_of_edges`, `classical_rbm_uat`):
  if the support of $p$ is covered by $k$ pairs of configurations that differ in one entry, then
  $k - 1$ hidden units suffice to approximate $p$ in $\ell^1$ and in $D_{\mathrm{KL}}(p \| q)$.
  Hence $2^{n-1} - 1$ hidden units suffice for every $p$.
  *Proof mechanism: one hidden unit adds arbitrary mass on one edge of the cube.* An affine
  function of $v$ can take any two values on the edge $\{x, x'\}$ and be very negative elsewhere:
  use $v_i$ for the values and subtract a multiple of $\#\{j \ne i : v_j \ne x_j\}$. If $g > 0$ is
  the current weight and $h$ the mass to be added, a unit with $e^\theta = h/g$ on the edge and
  $e^\theta \approx 0$ elsewhere turns $g$ into $g(1 + e^\theta) \approx g + h$. The visible biases
  give the first edge. Working with unnormalized weights avoids the bookkeeping of the source,
  which rescales the other probabilities in each step.
- **Deep belief networks (Montúfar & Ay 2011, Theorem 2)** (`dbn_uat`, `RBM/DeepBelief.lean`):
  for $n = 2^b/2 + b$, networks with $2^n / (2(n-b))$ hidden layers of width $n$ approximate every
  distribution on $\{0,1\}^n$. *Proof mechanism: mass moves along $2^b$ paths in the cube, one step
  in each layer.* A sigmoid unit can flip its entry with arbitrary probabilities on one edge of the
  cube in another direction and copy it elsewhere. The paths are the translates of one Gray code on
  $\{0,1\}^H$ by the elements of $H = (\mathbb{Z}/2)^{b-1}$, which replace the cyclic shifts of the
  source. Continuity of the layer map replaces the error estimate for each layer. With $M$ hidden
  layers there are $M - 1$ steps, so each path has exactly $M$ members.
- **Complex wavefunctions (`complex_rbm_quantum_uat`)**: one hidden unit for each point $u$ of the
  support, with angle $b_u - \alpha\,d(u,v)$ for the Hamming distance $d$. As $\alpha \to \infty$
  its factor tends to $1 + e^{b_u}$ at $u$ and to $1$ elsewhere. The equation
  $1 + e^{b_u} = \psi(u)/\delta$ has a complex solution $b_u$ when $\psi(u) \ne \delta$, which
  holds for small $\delta$.
- **Exact representation (`exactNonvanishing_rbm_tight`, `complex_rbm_quantum_exact`)**: for a
  nowhere zero $\psi$, expand $\log\psi = \sum_S \hat g_S \prod_{i \in S} s_i$ in the
  Walsh--Hadamard basis. The terms with $|S| \le 1$ are the scale and the visible biases, and
  each other factor $\exp(\alpha \prod_{i\in S} s_i)$ needs two hidden units: it equals
  $\cosh\alpha + \sinh\alpha\,\prod_{i \in S} s_i$, the product of spins is
  $\cos\bigl(\tfrac{\pi}{2}(\sum_{i\in S} s_i - |S|)\bigr)$, and two units with angles
  $\tfrac12(\log z \pm i\theta)$ multiply to $z + z^{-1} + 2\cos\theta$. A zero of $\psi$ costs
  one more unit. The tensor-network theorems of Section 4 use the same gadget for each local
  tensor.

## 3. Stabilizer and Hypergraph States via RBMs (Lu, Gao & Duan 2019, `arXiv:1810.02352`)

- **Core algebraic theorem (Appendix C of `1810.02352`)**:
  Any state obtained from $|+\rangle^{\otimes n}$ by a finite sequence of
  Clifford gates ($H$, $S$, $CZ$) — equivalently, any $n$-qubit Pauli stabilizer
  state — can be written as a binary quadratic Gauss sum over auxiliary bits $h$,
  and eliminating every auxiliary bit $h_k$ yields the Dehaene--De Moor (2003)
  normal form:
  $$
    \Psi(v) = C \cdot i^{l(v)} (-1)^{q(v)} \prod_{r=1}^{R} \delta(L_r(v) \equiv 0 \pmod 2),
  $$
  where $l(v) = \sum_a \alpha_a v_a$ ($\alpha_a \in \mathbb{Z}/4\mathbb{Z}$),
  $q(v) = \sum_{a < b} Q_{ab} v_a v_b$ ($Q_{ab} \in \{0,1\}$), and each $L_r(v)$
  is an affine $\mathbb{F}_2$-linear form (and by Gaussian elimination over
  $\mathbb{F}_2$, we may take $R \le n$).
- **Proof without coordinates (`IsQuadraticPhase`)**: the exponents are the sums of
  $k\,[\ell(x)]$, where $\ell$ is an affine form over $\mathbb{F}_2$ and $[\cdot]$ is the
  representative $0, 1 \in \mathbb{Z}/4\mathbb{Z}$, because $2ab = [a] + [b] - [a+b]$ for bits. An
  affine substitution preserves this class. Every step is one: a phase gate adds $[v_q]$, a $CZ$ gate
  adds $2 v_a v_b$, a Hadamard gate replaces $v_q$ by a new bit $b$ and adds $2 v_q b$, and an even
  coefficient of the eliminated bit expresses another hidden bit as an affine form. Coordinates are
  needed only at the end, for the normal form.
- **Exact RBM realization of the normal form**:
  1. Global scalar $C \neq 0$ and linear phase $i^{l(v)}$: realized by
     $c = \log C$ and visible biases $a_j = \frac{i\pi}{2} \alpha_j$.
  2. Each quadratic pair $(-1)^{v_a v_b}$ (for $Q_{ab} = 1$, $a < b$):
     realized by **1 hidden unit** via Gao--Duan's Hadamard gadget
     $\sum_{h \in \{0,1\}} e^{W_H(v_a, h) + W_H(v_b, h)} = (-1)^{v_a v_b}/\sqrt{2}$,
     absorbing $\sqrt{2}$ into $e^c$. Count $\le \binom{n}{2}$.
  3. Each affine parity constraint $\delta(c_r + \sum_j M_{rj} v_j \equiv 0 \pmod 2)$:
     realized by **1 hidden unit** via
     $\frac{1}{2}\bigl(1 + e^{i\pi (c_r + \sum_j M_{rj} v_j)}\bigr)$. Count $R \le n$.
  - **Total hidden units**: at most $\binom{n}{2} + n = \frac{n(n+1)}{2} = O(n^2)$.
- **Two points in `arXiv:1810.02352`**:
  1. Appendix A prints two formulas with slips: the Lagrange product for $f(\sum v_i)$ and the
     rescaling in Eq. (2). The corrected formulas are in the paper-gap note
     `lgd19_hypergraph_lagrange_formula`.
  2. Appendix C leaves out one case of the elimination as similar to another; it reads
     $\sum_h (-1)^{hA} i^{3h} = (1-i)\, i^{A^2}$. A constraint that is constantly odd gives the
     zero function, which cannot occur for a stabilizer state. Both are part of the formal
     elimination in `Stabilizer/GaussSum.lean`; nothing in the source needs correction there.

## 4. Glasser et al. (2018, `arXiv:1710.04045`), Gao & Duan (2017, `arXiv:1701.05039`), and Carleo, Nomura & Imada (2018, `arXiv:1802.09558`)

- **Glasser et al. Appendix A (`gparc18_jastrow_quadratic_equation`)**:
  Equations (A7)--(A8) print $X^2 - \frac{1}{A} X + 1 = 0$ and
  $Y^2 - \frac{1}{B} Y + 1 = 0$, omitting the factors $F_{11}$ and $F_{1,-1}$
  (should be $X^2 - \frac{F_{11}}{A} X + 1 = 0$ and
  $Y^2 - \frac{F_{1,-1}}{B} Y + 1 = 0$). Also in Section II.C, writing
  $e^{b_i/N + w_{ij} s_j}$ requires $N \ge 1$.
- **Gao & Duan (2017)**: All four core algebraic gadgets ($W_H$, $W_\theta$,
  FBM-to-DBM edge splitting, and Fusion Rules I & II) are exact complex-exponential
  identities on binary spins and map directly onto `QICLean.Circuit.Core.Qudit`
  (`hadamard`, `phaseShift`, `controlled_phaseShift`) and `TNLean.MPS.Defs` /
  `TNLean.PEPS.Defs`.
- **One reduction (`DeepBM.eval_ofRBM`)**: a DBM is an RBM on its visible and deep units, summed
  over the deep units. RBMs are closed under products (`BinaryRBM.mul`) and under connecting their
  inputs to units of a larger system (`BinaryRBM.comap`). The edge reduction (`fbm_to_dbm`), the
  fusion rules and the factor graphs follow from these three facts.
- **Factor graphs and matrix products (`factorGraph_to_dbm`, `matrixProductTrace_to_dbm`)**: a
  contraction of local tensors is a DBM once every tensor is an RBM factor; a tensor with zeros
  is first written as a sum over one selector bit of a nowhere zero tensor. The trace of an
  ordered product of matrices is such a contraction over closed paths of bond indices
  (`Matrix.trace_ofFn_prod_eq_sum_cyclic` in QICLean), each index written in $k$ bits.
  Translation-invariant MPS and the strings of a string-bond state are instances of this one
  statement; PEPS use the factor graph directly.
- **Carleo, Nomura & Imada (2018)**: The two-body Hubbard--Stratonovich
  identity (Methods Eq. 20), four-body gadget (Methods Eq. 21), and $N$-body
  classical Ising identity (Methods Eq. 22) hold identically on $\{-1,+1\}$
  spins. The field and exchange couplings must be positive; $\delta_\tau > 0$ is arbitrary,
  since $\operatorname{arcosh}(e^{2|V|})$ is always real.
  The off-diagonal propagators share one step (`exists_newDeepUnit`). The exponent of a DBM is
  linear in the visible spins $s$, so $\sum_d \Psi(s + (d - s_l) u)$ is again a DBM, with one new
  deep unit $d$. The vector $u = e_l$ replaces $s_l$ by $d$ and gives the transverse field;
  $u = e_l - e_m$ also replaces $s_m$ by $s_l + s_m - d$ and gives the exchange term.

## 5. Frontier Quantitative Universal Approximation (Hanin--Sellke 2017; Yarotsky 2017; Barron 1993; Yarotsky 2018)

All four results are formalized natively over `RigorousNN.NN.Layer` with zero
bridge layers or wrapper architectures.

- **Least universal width $d + 1$ of ReLU networks (Hanin & Sellke 2017; Park et al. 2021, `RigorousNN/FNN/MinWidthUAT.lean`, `RigorousNN/FNN/MinWidthLower.lean`)**:
  - *Mechanism 1 (Max-min strings $\to$ exact width $d + 1$)*: A `MaxMinString d`
    is an inductive chain of `affine`, `maxStep`, and `minStep` operations. On
    any orthant $\{x \in \mathbb{R}^d : x_i \ge a_i\}$, shifting $u_i = x_i - a_i \ge 0$
    lets a width-$(d + 1)$ hidden state $(u_0, \dots, u_{d-1}, z)$ carry the
    current value as $A(u) + \sigma z$ ($\sigma \in \{+1, -1\}$) across $\ReLU$
    layers: $\max(g, L) = L + \ReLU(g - L)$ updates $z' = \ReLU(g - L)$ with
    $\sigma' = +1$, and $\min(g, L) = L - \ReLU(L - g)$ updates
    $z' = \ReLU(L - g)$ with $\sigma' = -1$. Every hidden layer has at
    most $d + 1$ units.
  - *Mechanism 2 (Radial-peeling paraboloid density in every dimension $d$)*:
    Given compact $K \subset \mathbb{R}^d$ and continuous $f$, first approximate
    $f$ within $\varepsilon/2$ by an $L$-Lipschitz ReLU network $\tilde f$.
    Choose curvature $S = 2(L')^2/\varepsilon$ so $L' t \le \frac{\varepsilon}{4} + \frac{S}{2} t^2$,
    cover $K$ with finitely many $\delta$-Euclidean balls $B_2(p_k, \delta)$
    sorted in nondecreasing norm $\|p_1\|_2 \le \dots \le \|p_N\|_2$, and
    clamp sequentially between the affine lower/upper paraboloid tangents
    $$
      A_k(x) = \tilde f(p_k) - \tfrac{3\varepsilon}{4} - S\bigl(\|p_k\|_2^2 - \langle p_k, x\rangle\bigr), \qquad
      R_k(x) = \tilde f(p_k) + \tfrac{3\varepsilon}{4} + S\bigl(\|p_k\|_2^2 - \langle p_k, x\rangle\bigr).
    $$
    The identity $2(\|p_k\|_2^2 - \langle p_k, x\rangle) = \|x - p_k\|_2^2 + \|p_k\|_2^2 - \|x\|_2^2$
    ensures $A_k(x) \le \tilde f(x) \le R_k(x)$ for every $x$ with
    $\|x\|_2 \le \|p_k\|_2 + \delta$ (hence on every earlier ball $j < k$,
    preserving its $[\tilde f(x) - \varepsilon, \tilde f(x) + \varepsilon]$
    guarantee), while Cauchy--Schwarz forces $[A_k(x), R_k(x)] \subseteq [\tilde f(x) - \varepsilon, \tilde f(x) + \varepsilon]$
    on the new ball $B_2(p_k, \delta)$.
  - *Lower bound*: for $d \ge 2$ and hidden layers of at most $d$ units, every value of the network
    in a bounded open set $U$ is also a value on $\partial U$
    (`IndexedMLP.exists_frontier_eval_eq`). This property passes from the later layers to the
    earlier ones. A singular affine map is constant on a line, and the line meets $\partial U$. An
    invertible affine map is a homeomorphism. For $\ReLU$, a point with a coordinate $\le 0$ can
    move along a ray that decreases this coordinate; at a positive point the property of the later
    layers is used on the positive part of $U$. Hence the network has the same value at $0$ and at
    some point of the unit sphere, and cannot approximate $\|x\|$ on the ball.
- **Multivariate deep ReLU $W^{s,\infty}([0,1]^d)$ approximation (Yarotsky 2017 Theorem 1, `RigorousNN/FNN/YarotskySobolev.lean`)**:
  - Rescale `productNet k` (`RigorousNN/FNN/DeepProduct.lean`) to `signedProductNet k B`
    on $[-B, B]^2$ with error $\le (B^2/2) 4^{-k}$, and fold with $B = 2$ into
    `multiProdNet r k` on $[-1, 1]^r$ with linear error growth $\le 2 r \cdot 4^{-k}$
    (no $2^r$ blowup since every factor lies in $[-1, 1]$), depth $\le r(k+1)$,
    and neurons $\le 9 r(k+1)$.
  - Combine the tensor-product hat partition of unity $\phi_{\mathbf{m}}(x) = \prod_i \psi(N x_i - m_i)$
    ($3d$ ReLUs per anchor, depth $1$) with local Taylor polynomials of order $< s$
    (`HasTaylorOrder d s M f`). Choosing $N = \lceil (2M/\varepsilon)^{1/s}\rceil$
    and $k = O_{d,s,M}(\log(1/\varepsilon))$ yields depth $O_{d,s,M}(\log(1/\varepsilon) + 1)$
    and $O_{d,s,M}(\varepsilon^{-d/s}(\log(1/\varepsilon) + 1))$ neurons and weights. The terms do
    not depend on $f$: one architecture serves the class, and the Taylor coefficients are the
    weights of the output unit.
  - *From weak derivatives to Taylor polynomials* (`RigorousNN/FNN/SobolevTaylor.lean`): at a
    point at distance more than the bump radius from the boundary, the translated bump is a
    test function, so mollifying the weak derivatives of $f$ gives the partial derivatives of
    the mollified $f$, bounded by the same constant. Taylor's formula with these uniform
    bounds passes to the limit: a.e. convergence is convergence on a dense set, and the
    coefficients at each point range in a compact set. No Sobolev embedding is needed.
- **Fourier--Barron rate for finite Fourier sums, with half of Barron's constant (`RigorousNN/FNN/FourierBarron.lean`)**:
  - *Cosine-to-ramp decomposition*: On $[-a, a]$, splitting $z \ge 0$ and $z \le 0$
    and applying MVT on $M$ equal subintervals of width $h = a/M$ represents
    $\cos(z + \theta) - \cos\theta$ within $a^2/M$ by $2M$ ramp terms of total
    $\ell_1$ weight $\le 2a$.
  - *Cosine-to-sigmoid decomposition*: On any finite point set $\{z_k\} \subset [-a, a]$,
    picking a shift $s \in (0, h)$ avoiding the finitely many knots $\{z_k - jh, -z_k - jh\}$
    allows replacing ramps with shifted step functions (error $\le (a^2 + a)/M$)
    and then with sharp logistic sigmoids $|\varsigma(\beta t) - \mathbf{1}_{t > 0}| \le e^{-\beta |t|}$
    with the same $\ell_1$ weight $\le 2a$.
  - Feeding total $\ell_1$ weight $2 r C_f$ ($C_f = \sum_j |a_j|\|\omega_j\|_2$) into
    `SharpUAT`'s centered `barron_l2_rate_ramp_sharp` and `barron_l2_rate_sigmoid_sharp`
    yields $L^2(\mu)$ error $\le r C_f / \sqrt{m} + \eta$ — **twice as sharp** as
    Barron's original $2 r C_f / \sqrt{m}$ — for depth-$1$, width-$m$ `ramp`/`sigmoid`
    networks, depth-$1$, width-$2m$ `IsReLUMLP` networks, and complex Fourier sums
    via polar reduction.
- **Networks adapted to the function (Yarotsky 2017 Theorem 2, `RigorousNN/FNN/AdaptiveNetwork.lean`)**:
  This is Shannon's counting argument for circuits. Round a $1$-Lipschitz $f$ on the grid of
  $Tm$ pieces to multiples of $1/(Tm)$. The increments are $-1$, $0$, or $1$ units, so on each of
  the $T$ intervals of $m$ pieces the shape is one of $3^m$ patterns. Build each pattern once and
  let all intervals with the same pattern feed it; which interval feeds which pattern is recorded
  in the wiring. The size is $O(T + m 3^m)$ for the accuracy $2/(Tm)$, and
  $m \approx \tfrac12\log_3(1/\varepsilon)$ gives $O(1/(\varepsilon\log(1/\varepsilon)))$. The position
  in an interval jumps from $1$ to $0$ at the grid points, so it is computed wrongly on a short
  interval before each of them. The patterns minus their chords vanish at both ends, and a gate
  $\operatorname{ReLU}(a + 2\varphi - 1) - \operatorname{ReLU}(2\varphi - 1)$ with $|a| \le 1$ replaces the wrong values
  by $0$ at the cost of a small error.
- **Lower bounds from sign patterns (Yarotsky 2017 Theorems 4 and 5, `RigorousNN/FNN/NetworkLowerBound.lean`)**:
  *Proof mechanism: with prescribed active units a network is a polynomial in its weights.* So the
  number of subsets of $m$ points that an architecture with $W$ weights can cut out is at most a
  number of sign patterns of polynomials in $W$ variables.
  - *Sign patterns* (`SignPatterns.lean`): $s$ polynomials of degree $\le d$ in $n$ variables have
    at most $(sd + 2)^n$ patterns. Each region contains a critical point of
    $F^2 (1 + |x|^2)^{-k} e^{a \cdot x}$ with $F = \prod_j f_j$, and for almost every $a$ these are
    nondegenerate zeros of a polynomial system. A system $p$ of degree $D$ has at most $D^n$
    nondegenerate zeros $z$, because the products $p^\alpha q_z$, with $q_z$ dual to the zeros, are
    linearly independent. No connected components and no complex zeros are needed.
  - *VC dimension* (`NetworkVC.lean`): all sets of active units at once give $m \le 12 W^2$, and
    counting layer by layer gives $m = O(WL \log(WL))$.
  - *Smooth functions shatter a grid*: sums of bumps of height $\sim M^{-n}$ at $M^d$ grid points lie
    in the unit ball, so accuracy $\varepsilon \sim M^{-n}$ needs a VC dimension of $M^d$.
  - *One hard function*: a series $\sum_k a_k g_k$ of such sums. Thresholds may differ from point to
    point, so the partial sum only shifts the thresholds, and $g_k$ is a set of grid points that no
    small network can cut out with the shifted thresholds.
- **Continuous choice of parameters (Yarotsky 2017 Theorem 3, `RigorousNN/FNN/ContinuousWidths.lean`)**:
  a continuous map from $[-1,1]^N$ to $\mathbb{R}^W$, $W < N$, is equal at two points of distance
  $\ge r$, for every $r < 2$. Otherwise a smooth partition of unity gives a smooth approximate inverse
  $h : \mathbb{R}^W \to \mathbb{R}^N$ with range of measure zero, while Brouwer's theorem, applied to
  $x \mapsto x - h(P(x)) + p$, puts every small $p$ in the range. Brouwer's theorem replaces the
  Borsuk--Ulam theorem of the original proof. The constant depends only on $n$: bumps
  $\varphi(|x|^2)$ in the Euclidean norm have derivatives bounded independently of $d$, and
  $\varepsilon^{-d/n}\, 2^d/(2d+1)^T$ of them fit into the cube, because an integer vector with
  $\sum v_i^2 \le T$ is a sum of $T$ vectors $0, \pm e_i$. The same bumps shatter the grid.
- **Deep ReLU super-convergence via bit extraction (Yarotsky 2018, `RigorousNN/FNN/SuperConvergence.lean`)**:
  - Extend $L$-Lipschitz $f$ on $[0, 1]$ by clamping to $\mathbb{R}$, encode values
    on $N$ coarse intervals $\times$ $N$ fine steps ($h = 1/N^2$) by greedy
    $\pm L/N^2$ increments ($|y_{q,j} - f(x_{q,j})| \le L/N^2$), and pack the
    $N$ bits into base-$4$ scalars $\theta_q = \sum_{r=0}^{N-1} b_{q,r} 4^{-(r+1)} \in [0, 1/3]$.
  - Because $b_0 = 0 \implies 4\theta \in [0, 1/3]$ and $b_0 = 1 \implies 4\theta \in [1, 4/3]$
    are separated by a gap of width $2/3$, the 2-ReLU gadget $\operatorname{ramp}(6\theta - 1/2)$
    extracts $b_0$ identically and $4\theta - b_0$ shifts to the remaining bits.
    Combined with the exact 1-ReLU Boolean-real product $\ReLU(\iota + b - 1) = b\iota$
    for $b \in \{0, 1\}, \iota \in [0, 1]$, one coarse lookup ($2N$ ReLUs) plus
    $N$ bit-extraction steps ($5N$ ReLUs) yields accuracy $3L/(2N^2)$ outside
    strips of width $\delta = 1/(7N)$ around coarse knots.
  - Three shifted copies (offsets $0, -1/(3N), -2/(3N)$) ensure every $x \in [0, 1]$
    lies outside the transition strips of at least two copies (since
    $|(3m_1 - c_1) - (3m_2 - c_2)| \le 6/7 < 1$ forces $c_1 = c_2$), and a
    3-ReLU median-of-3 gadget recovers uniform error $\le 3L/(2N^2)$ on all of
    $[0, 1]$ using $\le 21N + 3$ neurons and depth $\le 2N + 4$. Rescaled sawtooths
    $2^{-(k+1)} T^{k+1}$ are $1$-Lipschitz yet force shallow width $m < 2^k$
    networks to incur error $\ge 2^{-(k+2)} = \Omega(1/m)$.

## 6. Neural Tensor Contractions (Sharir, Shashua & Carleo 2022, `arXiv:2103.10293`)

Source archive `2103.10293` is pinned and SHA-256 verified in
`scripts/fetch_sources.py`. The formalization (`RigorousNN/NTC/`) builds
natively on `RigorousNN.NN.Layer` (`Layer.IsSoftplus` and `Layer.toSoftplus`).

- **Claim 1 — Log-domain infinity norm vs. fidelity (`RigorousNN/NTC/Fidelity.lean`)**:
  - *Source-proof gap caught*: Appendix C.1 writes
    $|\langle \psi | \phi \rangle| \ge \|\psi\|_2^2 e^{-\varepsilon}\cos\varepsilon$
    and $\|\phi\|_2^2 \le \|\psi\|_2^2 e^{2\varepsilon}$, and then concludes
    $F(\psi, \phi) \ge \cos^2\varepsilon \ge 1 - \varepsilon^2$, inadvertently
    dropping the factor $e^{-2\varepsilon}/e^{2\varepsilon} = e^{-4\varepsilon}$.
    Moreover, under separate coordinate box bounds $|c_s - a_s| \le \varepsilon$
    and $|d_s - b_s| \le \varepsilon$, $F \ge 1 - \varepsilon^2$ is false (the
    sharp box lower bound is $\cos^2\varepsilon / \cosh^2\varepsilon \ge 1 - 2\varepsilon^2$).
  - *Corrected sharp proof*: Under the true complex disk hypothesis
    $\|\ln\psi(s) - \ln\phi(s)\| \le \varepsilon$ (i.e. $\Delta a_s^2 + \Delta b_s^2 \le \varepsilon^2$),
    we prove the sharp disk inequality
    $$\cosh x \cdot \cos\varepsilon \le \cos y \qquad \bigl(x^2 + y^2 \le \varepsilon^2 \le (\pi/2)^2\bigr)$$
    and combine it with AM--GM on $e^{a_s + c_s} \cosh(c_s - a_s) = \frac{1}{2}(e^{2a_s} + e^{2c_s})$
    to prove both $F(\psi, \phi) \ge \cos^2\varepsilon$ for $\varepsilon \in [0, \pi/2]$
    and $F(\psi, \phi) \ge 1 - \varepsilon^2$ for all $\varepsilon \ge 0$.
- **Claim 2 — Linear-domain infinity norm failure (`RigorousNN/NTC/Fidelity.lean`)**:
  - *Source-proof nuance caught*: For the Appendix C.2 basis-spike witness
    $\psi = \delta_0$, $\phi(0) = 1 - \varepsilon$, $\phi(s) = \varepsilon$, the
    exact fidelity is $(1 - \varepsilon)^2 / ((1 - \varepsilon)^2 + (2^N - 1)\varepsilon^2)$,
    which decays as $((1 - \varepsilon)/\varepsilon)^2 2^{-N}$ (strictly $> 2^{-N}$
    when $\varepsilon < 1/2$, and $= 2^{-N}$ at $\varepsilon = 1/2$). We formalize
    both the exact Appendix C.2 witness and an orthogonal uniform-superposition
    witness achieving $\|\psi - \phi\|_\infty < \varepsilon$ with $F(\psi, \phi) = 0 < 2^{-N}$
    whenever $4 < 2^N \varepsilon^2$.
- **Theorem 1 Step 1 — Composable arithmetic circuits & exact log-space `softplus` (`RigorousNN/NTC/ArithmeticCircuit.lean`)**:
  - Represent arithmetic circuits compositionally via `ArithCircuit K a b`
    (`identity`, `wsum`, `prod`, `seq`, `par`, `concat`), mirroring `Layer a b`
    so DAG fan-out sharing (`concat`) and parallel contractions (`par`) preserve
    exact depth and sparse edge counts.
  - On strictly positive real circuits (`IsPositive`), every product becomes an
    exact linear sum in log-space (`depth = 0, numNeurons = 0`), and every
    positive weighted sum compiles via `logAddLayer` ($o_1 + \operatorname{softplus}(o_2 - o_1)$)
    in a balanced binary tree `logSumTree` of depth $\le \lceil \log_2 \text{fan-in}\rceil$
    and `numNeurons ≤ numEdges`, realizing $\log(c(x))$ **identically**.
  - General complex circuits split into four nonnegative circuits
    (`ArithCircuit.splitComplex`, correcting the Appendix D.3 display typo
    $[x_- - y_-] \to [x_- + y_-]$). To make the paper's heuristic $\log(0) = -\infty$
    substitution completely rigorous over finite real `Layer` weights/biases,
    `perturbPos η` adds a sparse positive floor $\eta > 0$ only to identically
    zero rows and input wires, proving continuity as $\eta \to 0^+$ and uniform
    approximation on any finite domain without extended reals.
  - Global ReLU-to-`softplus` conversion (`Layer.toSoftplus δ`): since
    $|\operatorname{softplus}(\delta t)/\delta - \ReLU(t)| \le \frac{\ln 2}{\delta}$
    uniformly on $\mathbb{R}$, replacing every ReLU activation by scaled
    `softplus` converts any `Layer.IsReLU` into a pure `Layer.IsSoftplus` of
    identical `depth` and `numNeurons` with uniform error $O(1/\delta)$ controlled
    by `Layer.reluLipConst`.
- **Theorem 1 Step 2 — Log-polar readout (`RigorousNN/NTC/LogPolarReadout.lean`)**:
  - $\ln|z_{\mathrm{re}}| = o_{\min} + \operatorname{softplus}^{-1}(o_{\max} - o_{\min})$
    is approximated on $[x_{\min}, x_{\mathrm{large}}]$ by $T$-step bisection
    using `Layer.softplus`, approximate Heavisides $H_\delta$, and `productNet`
    (with explicit slack invariant tracking both $L\delta$ and product error
    $\eta$ per step) and switched smoothly to the identity for $x \ge x_{\mathrm{large}}$,
    then combined via the exact 1-unit identity
    $\ln|z| = \ln|z_{\mathrm{re}}| + \frac{1}{2}\operatorname{softplus}(2\ln|z_{\mathrm{im}}| - 2\ln|z_{\mathrm{re}}|)$.
  - For $\arg z = \operatorname{sgn}(z_{\mathrm{re}})\operatorname{sgn}(z_{\mathrm{im}}) t(\ln|z_{\mathrm{im}}| - \ln|z_{\mathrm{re}}|) + H(-z_{\mathrm{re}})\operatorname{sgn}(z_{\mathrm{im}})\pi$
    with $t(u) = \arctan(e^u)$, the exact folding identity
    $t(u) = t(-\ReLU(-u)) - t(-\ReLU(u)) + \pi/4$ avoids a regime switch and
    reuses `SharpUAT.lean`'s $C^{1,1}$ rate (`|t''| ≤ 1/2`) to get
    $O(\ln(1/\varepsilon)\sqrt{1/\varepsilon})$ width at constant depth.
- **Corollaries 1, 2, and 4 (`RigorousNN/NTC/TensorContraction.lean`)**:
  - Theorem 1 composes `complexAC_softplus_approx_finset` with the converted
    `IsSoftplus` log-polar readout and pairs with Claim 1 for fidelity
    $F \ge 1 - \varepsilon^2$.
  - Corollary 2 compiles `OpenMPS N χ` into `ArithCircuit ℂ` both sequentially
    (depth $O(N)$) and by a balanced binary tree (depth $O(\log N)$). In the network the tree
    has depth $O(\log N \log \chi)$; the readout adds $O(\log^2(\log(B/f_{\min})/\varepsilon))$
    layers and $O(\log(1/\varepsilon)\sqrt{1/\varepsilon})$ neurons, so $\sqrt{1/\varepsilon}$
    enters the size and not the depth.
  - In the linear domain (`RigorousNN/NTC/LinearDomain.lean`) sums are dense layers, and a product
    is the limit of four softplus units, by the second difference
    $(\sigma(ht) + \sigma(-ht) - 2\ln 2)/h^2 \to t^2/4$. The size of the network does not depend
    on the accuracy, so cancellations and small amplitudes cost only large weights. One layer
    of $O(\ln(B/f_{\min})/\varepsilon)$ units interpolates the logarithm at the end. The depth is
    the number of levels of products plus $4$, which is $\lceil\log_2 N\rceil + 4$ for an MPS.
  - Corollary 4 realizes volume-law NQS directly as native `Layer.IsSoftplus`
    networks (using `log(1 + exp(θ)) = softplus(θ)` or `toSoftplus` on ReLU
    graph states), separating `IsSoftplus` NQS from MPS.

## 7. End-to-End Local Hamiltonian Ground-State Bridges (`TNLean` $\to$ `RigorousNN`)

Connecting `TNLean`'s unconditional area-law and tensor-network approximation
theorems directly to `RigorousNN`'s neural-network compilers produces
zero-hypothesis, kernel-checked end-to-end theorems for gapped local
Hamiltonians in 1D, quasi-1D strips, and 2D:

- **Exact right-canonicalization (`RigorousNN/Autoregressive/CanonicalMPS.lean`)**:
  - At the final site $\sum_s A_n^s r (A_n^s r)^\dagger$ has rank at most $2$, so right isometry
    with a fixed bond dimension forces $D \le 2$. Hence the variable-bond `RightCanonicalMPS n D`
    ($d_0 = d_n = 1$, $d_k \le D$, exact right-isometries
    $\sum_s A_k^s (A_k^s)^\dagger = I_{d_k}$ at every site).
  - The proof goes from the right end to the left end. An orthonormal basis of a row space gives
    $B_k^s C_{k+1} = C_k A_k^s$ with right-isometric $A_k$ and at most $D$ rows. The remaining row
    vector has norm $1$, since right isometries preserve the total squared norm, and it is absorbed
    into the first site (`exists_rightCanonical_of_openMPS`).
  - The result gives an exact normalized autoregressive `ARState n` (`toARState`,
    `toARState_eval`) and a zero-padded `OpenMPS n D` whose every entry has modulus $\le 1$
    (`toOpenMPS_entry_norm_le_one`).
- **1D gapped chains (`RigorousNN/NTC/ChainGroundState.lean`)**:
  - `TNLean.MPS.AreaLaw.exists_isOpenMPS_norm_sub_le_of_error_rpow` produces a
    normalized open-boundary MPS `IsOpenMPS L 2 D Φ` with polynomial bond
    dimension $D \le C(R, J, \Delta)(L/\varepsilon)^{c(R, J, \Delta)}$ and
    $\|\Phi - \Omega\|_2 \le \varepsilon$ (hence fidelity $\ge 1 - \varepsilon^2$).
  - Zero-padding (`obcChainTensor_to_openMPS`) transports this identically to
    `RigorousNN.Autoregressive.OpenMPS L (max 1 D)`, yielding five neural
    representations end-to-end:
    1. Native depth-$L$, width $\le L + 4D$ ReLU MLPs (`openMPS_exact_relu`);
    2. 1D linear tensorial RNNs of hidden dimension $D$ (`openMPSLinearRNNEquiv`);
    3. Exact normalized autoregressive tensorial RNNs (`RightCanonicalMPS.toARState`; for any MPS,
       without a canonical form, `TensorRNN.exists_tensorRNN_of_openMPS`);
    4. Two-hidden-layer DBMs with $m_1 \le 32 L D^2$ and the tight path-graph
       count $m_2 \le (L - 1)\lceil \log_2 D\rceil + L$ via `openMPS_to_dbm`
       (contracting `leftVec` into site $0$ and `rightVec` into site $L - 1$);
    5. Explicit-polynomial pure softplus NQS via both parallel and sequential
       MPS contractions of `arXiv:2103.10293`: right-canonicalization ensures
       every tensor entry has modulus $\le 1$, quantitative pigeonhole
       (`exists_mem_Ioo_dist_ge_of_finset`) gives an explicit margin
       $f_{\min} = \delta / (8 d^{2L})$ while preserving entrywise modulus $\le 1$,
       and structural induction on `mpsParCircuit` and `mpsSeqCircuit`
       (`mpsParCircuit_splitComplex_le`, `mpsSeqCircuit_splitComplex_le`) bounds
       all split outputs by $B \le (8d(D + 1))^{L + 1}$, eliminating all
       unquantified parameters. The bisection readout sees only
       $\log\log(B/f_{\min})$, so the depth is $O(\log^2(L/\varepsilon))$ in the
       parallel case, with neuron counts $\operatorname{poly}(L, 1/\varepsilon)$. The contraction
       in the linear domain has depth $\lceil\log_2 L\rceil + 4$
       (`gapped_1d_chain_softplus_nqs_log_depth`).
- **Quasi-1D bounded-width strips (`RigorousNN/NTC/StripGroundState.lean`)**:
  - Lifts `TNLean.MPS.AreaLaw.exists_stripMPS_norm_sub_le` on rectangular
    strips $L \times w$ ($L, w \ge 1$) into end-to-end ReLU FNN, exact
    autoregressive `ARState`, tight DBM (error $\le 1/L$, fidelity $\ge 1 - L^{-2}$),
    and explicit-polynomial parallel/sequential softplus NQS (error $\le 2/L$,
    fidelity $\ge 1 - 4 L^{-2}$) theorems on the $N = L w$ snake-ordered qubits,
    with all network sizes polynomial in $L$ for every fixed width $w$.
- **2D gapped square-lattice Hamiltonians (`RigorousNN/DBM/SquareLatticePEPS.lean`, `RigorousNN/DBM/SquareLatticeGroundState.lean`)**:
  - `SquareLatticePEPS.lean` transports `TNLean.PEPS.Tensor (squareLatticeGraph L L) 2`
    to a degree-$\le 4$ finite graph on `Fin (L * L)` (`squareFinGraph`), compiles
    it identically to a two-hidden-layer DBM (`m₁ ≤ 128 L² D⁴`,
    `m₂ ≤ 2 L² ⌈log₂ D⌉ + L²`), lifts `HasPEPSApproximation` to
    `HasDBMApproximation`, and converts normalized $\ell^2$ error $\le L^{-1}$
    into quantum state fidelity $\ge 1 - L^{-2}$ (`HasDBMApproximation.fidelity_ge`).
  - `SquareLatticeGroundState.lean` instantiates this with both
    `polynomialPEPSApproximation_explicit` (nearest-neighbor, explicit closed-form
    constants) and `rangePolynomialPEPSApproximation_explicit` (arbitrary finite
    interaction range $R \ge 1$, explicit closed-form constants), together with
    explicit fidelity corollaries $\ge 1 - L^{-2}$.
