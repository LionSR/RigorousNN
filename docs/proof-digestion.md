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

- **Cleanest formal route for Milestone 1 (ReLU and Sigmoidal)**:
  1. **1D $\ReLU$ piecewise-linear representation**: Every continuous
     piecewise-linear function on $[a,b]$ is an exact finite linear combination
     of $1$, $x$, and $\ReLU(x - t_k)$ (and $1 = \ReLU(1)$, $x = \ReLU(x) - \ReLU(-x)$).
     In particular, on any compact interval $[a,b]$, the continuous function
     $x \mapsto \cos(\omega x)$ and $x \mapsto \sin(\omega x)$ (or polynomials $x^k$)
     are uniformly approximable by 1D $\ReLU$ networks.
  2. **1D sigmoidal $\to$ step/bump/ReLU approximation**: If $\sigma : \mathbb{R} \to \mathbb{R}$
     is continuous and sigmoidal ($\lim_{t\to-\infty}\sigma(t)=0$,
     $\lim_{t\to+\infty}\sigma(t)=1$), then for every continuous function
     $g \in C([a,b], \mathbb{R})$, Riemann-sum / piecewise-constant
     approximations built from $\sigma(\lambda(t - t_k))$ converge uniformly
     to $g$ as $\lambda \to \infty$ (avoiding Riesz representation measure
     overhead!). Wait: verify carefully! For a continuous $g$ on $[a,b]$,
     partition $[a,b]$ into $N$ subintervals $t_0 < t_1 < \dots < t_N$ where
     $|g(x) - g(y)| < \varepsilon$ on each $[t_{k-1}, t_k]$. Consider
     $$
       S_{N,\lambda}(x) = g(t_0) + \sum_{k=1}^{N} \bigl(g(t_k) - g(t_{k-1})\bigr) \sigma\!\bigl(\lambda(x - t_k)\bigr).
     $$
     Actually, if $x \in [t_{j-1}, t_j]$:
     - for $k < j$, $x - t_k \ge t_{j-1} - t_k > 0$ (except $k = j-1$, where
       $x - t_{j-1} \in [0, \Delta]$); wait: at $x$ very close to $t_k$,
       $\sigma(\lambda(x - t_k))$ transitions smoothly from $0$ to $1$!
     - Because $\sigma$ is bounded (actually even better: if $\sigma$ is
       monotone or bounded with $|\sigma(t)| \le M$), at $x \in [t_{j-1}, t_j]$
       ONLY the two boundary terms $k = j-1$ and $k = j$ (or $k = j-1$ if we
       place transitions at midpoints or endpoints) are in the transition zone,
       and their coefficients $g(t_k) - g(t_{k-1})$ have magnitude $< \varepsilon$!!
     - CHECK THAT! Suppose $g \in C([a,b])$ has modulus of continuity
       $|g(u) - g(v)| \le \varepsilon$ whenever $|u - v| \le \delta$. Choose
       $t_0 = a < t_1 < \dots < t_N = b$ with mesh $\le \delta$. Look at
       $$
         S(x) = g(t_0) + \sum_{k=1}^{N} (g(t_k) - g(t_{k-1}))\,\sigma(\lambda(x - t_{k-1})).
       $$
       Pick any $x \in [a,b]$; let $j \in \{1,\dots,N\}$ satisfy
       $t_{j-1} \le x \le t_j$.
       - For $k \le j-1$: $x - t_{k-1} \ge t_{j-1} - t_{k-1} \ge \text{step} > 0$,
         so for large $\lambda$, $|\sigma(\lambda(x - t_{k-1})) - 1| \le \eta$!
       - For $k \ge j+2$: $x - t_{k-1} \le t_j - t_{k-1} \le -\text{step} < 0$,
         so for large $\lambda$, $|\sigma(\lambda(x - t_{k-1}))| \le \eta$!
       - For the AT MOST TWO remaining indices $k \in \{j, j+1\}$:
         $|\sigma(\lambda(x - t_{k-1}))| \le M$ (since any continuous sigmoidal
         function is bounded on $\mathbb{R}$!) and $|g(t_k) - g(t_{k-1})| \le \varepsilon$!
       - Meanwhile, the sum of the first $j-1$ jumps telescopes to
         $g(t_0) + \sum_{k=1}^{j-1} (g(t_k) - g(t_{k-1})) = g(t_{j-1})$, and
         $|g(x) - g(t_{j-1})| \le \varepsilon$!
       - Therefore
         $$
           |S(x) - g(x)| \le \varepsilon + 2 M \varepsilon + \eta \sum_{k=1}^N |g(t_k) - g(t_{k-1})|!
         $$
       - Choose $\eta$ small enough (by taking $\lambda$ large enough uniformly
         over the finite mesh), and we get $|S(x) - g(x)| \le (2M + 2)\varepsilon$
         UNIFORMLY ON $[a,b]$ — WITHOUT EVEN NEEDING MONOTONICITY OF $\sigma$!!
       - THAT PROOF IS 20 LINES LONG, COMPLETELY ELEMENTARY, AND WORKS FOR EVERY
         CONTINUOUS SIGMOIDAL FUNCTION (Cybenko 1989)!!
  3. **Lifting 1D $\to$ $d$-D via Stone--Weierstrass (the Ridge Algebra)**:
     - Let $\mathcal{R}_d \subset C(K, \mathbb{R})$ be the closure of finite linear
       combinations of *ridge functions* $x \mapsto f(\langle w, x \rangle)$ with
       $w \in \mathbb{R}^d$ and $f \in C(\mathbb{R}, \mathbb{R})$.
     - Wait: $\mathcal{N}_d(\sigma)$ is dense in $\mathcal{R}_d$ whenever 1D
       networks $\mathcal{N}_1(\sigma)$ are dense in $C([a,b], \mathbb{R})$
       for every compact interval $[a,b]$! (Because for fixed $w \in \mathbb{R}^d$,
       $K$ compact implies $\{\langle w, x \rangle : x \in K\} \subseteq [a,b]$.)
     - And is $\mathcal{R}_d$ dense in $C(K, \mathbb{R})$? YES! Look how short
       the proof is via **Mathlib's Stone--Weierstrass theorem**
       (`ContinuousMap.subalgebra_topologicalClosure_eq_top_of_separatesPoints`):
       Consider the span of ridge cosines and sines
       $\{ x \mapsto \cos(\langle w, x \rangle), \ x \mapsto \sin(\langle w, x \rangle) : w \in \mathbb{R}^d \}$!
       By the product-to-sum trigonometric identities:
       - $\cos(u)\cos(v) = \tfrac{1}{2}(\cos(u+v) + \cos(u-v))$,
       - $\sin(u)\sin(v) = \tfrac{1}{2}(\cos(u-v) - \cos(u+v))$,
       - $\sin(u)\cos(v) = \tfrac{1}{2}(\sin(u+v) + \sin(u-v))$,
       the linear span of $\{ \cos(\langle w, \cdot \rangle), \sin(\langle w, \cdot \rangle) \}$
       is an **$\mathbb{R}$-subalgebra** of $C(K, \mathbb{R})$ containing $1 = \cos(0)$!
       And it **separates points** of $K$: if $x \neq y \in \mathbb{R}^d$, pick
       $w = \frac{\pi}{\|x - y\|^2}(x - y)$ (or simply pick a coordinate $i$ with
       $x_i \neq y_i$ and $w = \frac{\pi}{x_i - y_i} e_i$), then
       $\cos(\langle w, x - y \rangle) = -1$, or shift by choosing
       $w = \frac{1}{\|x-y\|} \dots$ actually even simpler: pick $i$ with
       $x_i \neq y_i$ and $\alpha > 0$ small enough that $\alpha |x_i - y_i| < \pi$,
       Wait: if $x_i \neq y_i$, either $\cos(\alpha x_i) \neq \cos(\alpha y_i)$
       or $\sin(\alpha x_i) \neq \sin(\alpha y_i)$ for $\alpha = \frac{1}{|x_i - y_i|}$
       (since $e^{i\theta} = e^{i\phi} \iff \theta - \phi \in 2\pi \mathbb{Z}$, and
       $1 \notin 2\pi \mathbb{Z}$!!)!
       Therefore by Mathlib's `ContinuousMap.subalgebra_topologicalClosure_eq_top_of_separatesPoints`,
       trigonometric ridge polynomials are uniformly dense in $C(K, \mathbb{R})$!
       And since every $\cos(\langle w, x \rangle)$ and $\sin(\langle w, x \rangle)$
       is a 1D continuous function composed with $\langle w, x \rangle$, ANY
       activation $\sigma$ with 1D universal approximation on compact intervals
       IMMEDIATELY has $d$-dimensional universal approximation on EVERY compact
       set $K \subset \mathbb{R}^d$!!
     - **STOP AND ADMIRE THIS!**
       1. One general **1D-to-$d$D Ridge Stone--Weierstrass Theorem**:
          If $\mathcal{N}_1(\sigma)$ is dense in $C([a,b], \mathbb{R})$ for all
          $a \le b$, then $\mathcal{N}_d(\sigma)$ is dense in $C(K, \mathbb{R})$
          for every $d \in \mathbb{N}$ and every compact $K \subset \mathbb{R}^d$!
       2. Instantiate 1D density for **any continuous sigmoidal $\sigma$**
          (Cybenko 1989) using our 20-line telescoping jump proof!
       3. Instantiate 1D density for **$\ReLU$** (by reducing $\ReLU$ to a
          continuous sigmoidal function! Wait: $\sigma_{\text{ramp}}(t) := \ReLU(t) - \ReLU(t - 1)$
          IS A CONTINUOUS SIGMOIDAL FUNCTION! $\sigma_{\text{ramp}}(t) = 0$ for
          $t \le 0$ and $\sigma_{\text{ramp}}(t) = 1$ for $t \ge 1$, and every
          combination of $\sigma_{\text{ramp}}(w \cdot x + b)$ is a $\ReLU$
          network of at most $2m$ hidden units!!).
       4. Instantiate 1D density for **any continuous non-polynomial $\sigma$**
          (Leshno--Lin--Pinkus--Schocken 1993) later in Milestone 4 via
          mollification + differentiation to obtain all monomials $t^k$!
       5. Corollary for complex-valued functions $C(K, \mathbb{C})$ and
          $n$-qubit quantum states $\psi : \{0,1\}^n \to \mathbb{C}$!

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
- **Le Roux & Bengio (2008) classical RBM UAT (Theorem 2)**:
  For every probability distribution $p$ on $\{0,1\}^n$ and every $\varepsilon > 0$,
  there exists a real-parameter RBM with $m \le |\supp(p)|$ (in particular
  $m \le 2^n$) hidden units whose normalized distribution $q_{\mathrm{RBM}}$
  satisfies $D_{\mathrm{KL}}(p \| q_{\mathrm{RBM}}) < \varepsilon$ and
  $\|p - q_{\mathrm{RBM}}\|_1 < \varepsilon$.
  *Proof mechanism (clean inductive / direct construction)*:
  Actually, look how clean the **direct single-configuration spike construction** is!
  For any target vector $u \in \{0,1\}^n$, define the linear functional
  $$
    \ell_u(v) = \sum_{i : u_i = 1} v_i + \sum_{i : u_i = 0} (1 - v_i) - n = -\mathrm{Hamming}(v, u).
  $$
  Notice $\ell_u(u) = 0$ and $\ell_u(v) \le -1$ for all $v \neq u$!
  For any $\alpha > 0$ and weight $\gamma > 0$, a SINGLE hidden unit with
  effective angle $\theta_u(v) = \log \gamma + \alpha \ell_u(v)$ contributes the factor
  $$
    1 + \exp(\theta_u(v)) = \begin{cases} 1 + \gamma & \text{if } v = u, \\ 1 + \gamma e^{-\alpha \cdot \mathrm{Hamming}(v,u)} \to 1 & \text{if } v \neq u! \end{cases}
  $$
  WAIT A SECOND!! STOP AND CHECK THAT!!
  If we place ONE hidden unit for each $u \in \supp(p)$ with
  $\gamma_u = \frac{p(u)}{\delta} - 1$ (where $0 < \delta < \min_{u \in \supp(p)} p(u)$),
  then:
  - At $v = u \in \supp(p)$:
    $$\Psi(u) = (1 + \gamma_u) \prod_{w \neq u} \bigl(1 + \gamma_w e^{-\alpha d(u, w)}\bigr) = \frac{p(u)}{\delta} \bigl(1 + O(e^{-\alpha})\bigr)!$$
  - At $v \notin \supp(p)$:
    $$\Psi(v) = \prod_{w \in \supp(p)} \bigl(1 + \gamma_w e^{-\alpha d(v, w)}\bigr) = 1 + O(e^{-\alpha})!$$
  - Divide by $Z = \sum_v \Psi(v) = \frac{1}{\delta}(1 + O(\delta) + O(e^{-\alpha}))$:
    - For $u \in \supp(p)$: $q(u) = \Psi(u)/Z \to p(u)$ as $\delta \to 0$ and $\alpha \to \infty$ (specifically taking $\alpha$ large enough for each small $\delta$)!
    - For $v \notin \supp(p)$: $q(v) = \Psi(v)/Z = O(\delta) \to 0$!
  - **WAIT A MINUTE!** That gives:
    1. **Exact hidden-unit bound $m = |\supp(p)|$** (even tighter than $2^n$ and matches Le Roux--Bengio's support bound directly, with ZERO complicated KL ascent induction needed!)
    2. **Simultaneous convergence in $L^1$, $L^\infty$, AND $D_{\mathrm{KL}}(p \| q)$**!
    3. **IMMEDIATE COMPLEX QUANTUM-STATE EXTENSION!**
       For ANY complex wavefunction $\psi : \{0,1\}^n \to \mathbb{C}$ and $\varepsilon > 0$,
       pick $\delta > 0$ small and for each $u \in \{0,1\}^n$ with $\psi(u) \neq 0$,
       set $1 + e^{b_u} = \psi(u)/\delta$ (which has an exact complex solution $b_u = \log(\psi(u)/\delta - 1)$ whenever $\psi(u)/\delta \neq 1$, guaranteed for small $\delta$!) and $W_{u,i} = \alpha (2 u_i - 1)$!
       Multiply by global prefactor $e^c = \delta$:
       - At $v = u \in \supp(\psi)$: $\Psi_{\mathrm{RBM}}(u) = \delta \cdot \frac{\psi(u)}{\delta} \cdot (1 + O(e^{-\alpha})) \to \psi(u)$!
       - At $v \notin \supp(\psi)$: $\Psi_{\mathrm{RBM}}(v) = \delta \cdot (1 + O(e^{-\alpha})) \to 0 = \psi(v)$!
       Wait: **FOR ZERO AMPLITUDES**, we can even do **EXACT** representation of EVERY $\psi$ with $\psi(v) \neq 0$ (Wait: for $\psi(u) = 0$ at a single point, a single hidden unit with $b_u = i\pi$ and $W_u = \dots$ can vanish at $u$? Even better: $\psi(v)$ arbitrary $\implies$ approximate arbitrarily closely in $\ell^2$ and $\ell^\infty$ with $m \le |\supp(\psi)|$ hidden units, AND if we want exact representation of any state with a Boolean support or any state via polynomial/Walsh-Hadamard factorization, wait: $m = |\supp(\psi)|$ complex RBM UAT ALREADY proves universal approximation of EVERY $n$-qubit quantum state in $\ell^2$ and $\ell^\infty$ norm!!).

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
  - **Total hidden units**: at most $\binom{n}{2} + n = \frac{n(n+1)}{2} = O(n^2)$!
- **Recorded paper gaps in `arXiv:1810.02352`**:
  1. Appendix A (`lgd19_hypergraph_lagrange_formula`): Eq. for $f(\sum v_i)$ has
     product range $i = 0 \dots k$ instead of $0 \dots k-1$ and denominator
     $t(i) - t(1)$ instead of $t(k) - t(i)$; Eq. (2) omits the scaling $4\pi/3$
     and shift $-\pi/3$ inside $v$.
  2. Appendix C (`lgd19_stabilizer_elimination_cases`): Case (2) writes the
     coefficient-$1$ Gauss sum $(1+i)i^{3(L_i^p)^2}$ and notes "the case for 3
     is similar" — explicitly, $\sum_h (-1)^{h A} i^{3h} = (1-i) i^{A^2}$;
     also in Case (1.1), a constant odd constraint $L_i^p \equiv 1 \pmod 2$
     produces the zero wavefunction (which cannot occur for a nonzero stabilizer
     state).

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
- **Carleo, Nomura & Imada (2018)**: The two-body Hubbard--Stratonovich
  identity (Methods Eq. 20), four-body gadget (Methods Eq. 21), and $N$-body
  classical Ising identity (Methods Eq. 22) hold identically on $\{-1,+1\}$
  spins; we track exact sign/domain conditions ($\Gamma_l \delta_\tau > 0$,
  $\delta_\tau$ small enough for real $\operatorname{arcosh}$ arguments).

## 5. Frontier Quantitative Universal Approximation (Hanin--Sellke 2017; Yarotsky 2017; Barron 1993; Yarotsky 2018)

All four results are formalized natively over `RigorousNN.NN.Layer` with zero
bridge layers or wrapper architectures.

- **Exact minimum width $d + 1$ ReLU MLP UAT (Hanin & Sellke 2017; Park et al. 2021, `RigorousNN/FNN/MinWidthUAT.lean`)**:
  - *Mechanism 1 (Max-min strings $\to$ exact width $d + 1$)*: A `MaxMinString d`
    is an inductive chain of `affine`, `maxStep`, and `minStep` operations. On
    any orthant $\{x \in \mathbb{R}^d : x_i \ge a_i\}$, shifting $u_i = x_i - a_i \ge 0$
    lets a width-$(d + 1)$ hidden state $(u_0, \dots, u_{d-1}, z)$ carry the
    current value as $A(u) + \sigma z$ ($\sigma \in \{+1, -1\}$) across $\ReLU$
    layers: $\max(g, L) = L + \ReLU(g - L)$ updates $z' = \ReLU(g - L)$ with
    $\sigma' = +1$, and $\min(g, L) = L - \ReLU(L - g)$ updates
    $z' = \ReLU(L - g)$ with $\sigma' = -1$. Every intermediate signal has
    dimension $\le d + 1$, giving BOTH `width ≤ d + 1` and `Layer.DimLE (d + 1)`
    (matching the `DimLE 1` obstruction in `relu_width_one_not_universal` in 1D).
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
- **Classical Fourier Barron theorem (Barron 1993 Theorem 1, `RigorousNN/FNN/FourierBarron.lean`)**:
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
    (depth $O(N)$) and via a balanced binary-tree parallel contraction (depth
    $O(\log N)$), yielding $\tilde O(\log N + \sqrt{1/\varepsilon})$ depth.
  - Corollary 4 realizes volume-law NQS directly as native `Layer.IsSoftplus`
    networks (using `log(1 + exp(θ)) = softplus(θ)` or `toSoftplus` on ReLU
    graph states), separating `IsSoftplus` NQS from MPS.

## 7. End-to-End Local Hamiltonian Ground-State Bridges (`TNLean` $\to$ `RigorousNN`)

Connecting `TNLean`'s unconditional area-law and tensor-network approximation
theorems directly to `RigorousNN`'s neural-network compilers produces
zero-hypothesis, kernel-checked end-to-end theorems for gapped local
Hamiltonians in 1D, quasi-1D strips, and 2D:

- **Exact right-canonicalization (`RigorousNN/Autoregressive/CanonicalMPS.lean`)**:
  - Resolves the $D \le 2$ rank obstruction of fixed-size right-isometric RNNs
    at the final site by introducing variable-bond `RightCanonicalMPS n D`
    ($d_0 = d_n = 1$, $d_k \le D$, exact right-isometries
    $\sum_s A_k^s (A_k^s)^\dagger = I_{d_k}$ at every site).
  - Orthonormal bases of suffix subspaces (`stdOrthonormalBasis`) yield exact
    right-canonicalization (`exists_rightCanonical_of_openMPS`) for every
    unit-normalized `OpenMPS n D`, producing both an exact normalized
    autoregressive `ARState n` (`toARState`, `toARState_eval`) and a zero-padded
    `OpenMPS n D` whose every entry has modulus $\le 1$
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
    3. Exact normalized autoregressive tensorial RNNs (`RightCanonicalMPS.toARState`);
    4. Two-hidden-layer DBMs with $m_1 \le 32 L D^2$ and the tight path-graph
       count $m_2 \le (L - 1)\lceil \log_2 D\rceil + L$ via `openMPS_to_dbm`
       (contracting `leftVec` into site $0$ and `rightVec` into site $L - 1$);
    5. Explicit-polynomial pure softplus NQS via both parallel and sequential
       MPS contractions of `arXiv:2103.10293`: right-canonicalization ensures
       every tensor entry has modulus $\le 1$, quantitative pigeonhole
       (`exists_mem_Ioo_dist_ge_of_finset`) gives an explicit margin
       $f_{\min} = \delta / (8 \cdot 4^L)$ while preserving entrywise modulus $\le 1$,
       and structural induction on `mpsParCircuit` and `mpsSeqCircuit`
       (`mpsParCircuit_splitComplex_le`, `mpsSeqCircuit_splitComplex_le`) bounds
       all split outputs by $B \le (16(D + 1))^{L + 1}$, eliminating all
       unquantified parameters. The bisection readout sees only
       $\log\log(B/f_{\min})$, so the depth is $O(\log^2(L/\varepsilon))$ in the
       parallel case, with neuron counts $\operatorname{poly}(L, 1/\varepsilon)$.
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
