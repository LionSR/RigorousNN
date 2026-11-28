# Project conventions

## Dependencies and ownership

`RigorousNN` depends on published commits of `mathlib` (`v4.36.0-rc1`),
`QICLean`, and `TNLean` pinned in `lakefile.toml`. Do not replace published
dependency pins with local filesystem paths or mutate sibling repository
checkouts. Always use narrow imports (such as `QICLean.Circuit.Core.Qudit`,
`QICLean.Kraus.Word`, `TNLean.MPS.Tensor.Defs`, `TNLean.PEPS.Tensor.Network.Defs`) rather than
umbrella aggregators so builds stay fast and modular.

## Generality and self-contained proofs

Digest each source argument before formalizing it: isolate the reusable
mathematical mechanism (such as Stone--Weierstrass ridge approximation,
Boltzmann weight gadgets, binary quadratic Gauss-sum elimination, and tensor
contraction embeddings), prove the general statement cleanly, and then
instantiate it to concrete architectures and quantum models.

Accepted Lean proofs must be self-contained over Mathlib, QICLean, and TNLean,
with zero `sorry`, `admit`, custom `axiom`, or external numerical oracles.

## Mathematical conventions

- **Spin and bit encodings**: Both $\{0,1\}$ (represented by `Bool` or `Fin 2`,
  as in Gao--Duan 2017 and Lu--Gao--Duan 2019) and $\{-1,+1\}$ (as in Carleo--Troyer
  2017, Glasser et al. 2018, and Carleo--Nomura--Imada 2018) appear across the
  literature. We define canonical conversions between `Fin 2` and `{-1, +1}`
  (`spinSign : Fin 2 → ℝ := fun b => if b = 0 then 1 else -1`, or `2 * (b : ℝ) - 1`
  where explicitly specified) and prove exact parameter-equivalence lemmas
  between the $\{0,1\}$-basis and $\{-1,+1\}$-basis RBM/DBM parameterizations.
- **Quantum state convention**: An $n$-qubit state vector is represented in the
  computational basis as a function $\psi : (\mathrm{Fin}\, n \to \mathrm{Fin}\, 2) \to \mathbb{C}$,
  matching `QICLean.Circuit.Core.Qudit`'s `Config (Qudits (Fin n) 2)` and
  `TNLean.MPS.Tensor.Defs` / `TNLean.PEPS.Tensor.Network.Defs`. Proportionality ($\exists c \neq 0,\ \forall v,\ \psi_1(v) = c\,\psi_2(v)$)
  is always made explicit; where exact equality (with $c = 1$) holds, we prove exact equality.
- **Feedforward networks**: Single-hidden-layer networks are defined cleanly over
  `Fin d → ℝ` (and `EuclideanSpace ℝ (Fin d)`) with explicit width $m$, input
  weights, biases, and output weights, and evaluated in the uniform norm on
  compact subsets $K \subset \mathbb{R}^d$.
- **Paper-gap discipline**: Whenever a cited source contains a typographical
  error, missing domain restriction (e.g., nonzero amplitudes or $N \ge 1$), or
  modified formula, record it explicitly in `docs/paper-gaps/` under the source
  key registered in `texra-blueprint.toml`.

## Proof acceptance

Before marking a blueprint theorem `\leanok`, verify:
1. `lake build` succeeds with zero warnings or errors.
2. `python3 scripts/check_no_admissions.py` passes.
3. `python3 scripts/check_axioms.py` confirms only `{propext, Classical.choice, Quot.sound}`.
4. `texra-blueprint bbl && (cd blueprint && texra-blueprint web && leanblueprint checkdecls)` passes.
5. `texra-blueprint paper-gaps check` passes.
