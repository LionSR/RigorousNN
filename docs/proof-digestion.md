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
  $(n+1)^{-2} \le 8\varepsilon$ for $x^2$ from the second difference
  $p^2 + q^2 - 2\bigl(\tfrac{p+q}{2}\bigr)^2 = \tfrac12 (q-p)^2$.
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
