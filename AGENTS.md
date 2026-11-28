# RigorousNN

RigorousNN formalizes neural-network universal approximation theorems
(feedforward neural networks and restricted Boltzmann machines) and their
exact and efficient representations of quantum many-body states in Lean 4,
building on Mathlib, QICLean, and TNLean. Read `docs/project_conventions.md`,
`docs/formalization-roadmap.md`, and `docs/proof-digestion.md` before
substantial work.

## Build and verification

```sh
python3 scripts/fetch_sources.py
lake exe cache get  # before first build or after a Mathlib change
lake build
python3 -m unittest discover -s scripts -p test_verification_guards.py
python3 scripts/check_no_admissions.py
python3 scripts/check_axioms.py
texra-blueprint bbl
(cd blueprint && texra-blueprint web && leanblueprint pdf && leanblueprint checkdecls)
texra-blueprint paper-gaps check
```

Never compile Mathlib from source; fetch its cache first. Accepted mathematical
claims must be self-contained over Mathlib, QICLean, and TNLean, with no
unfinished proofs (`sorry`, `admit`), new axioms, or trusted numerical oracles.

## Mathematical development

Digest each source proof and isolate reusable mechanisms before specializing to
concrete models. Keep imports narrow — import specific `QICLean.*` and
`TNLean.*` modules (such as `QICLean.Circuit.Core.Qudit`, `QICLean.Kraus.Word`,
`TNLean.MPS.Tensor.Defs`, `TNLean.PEPS.Tensor.Network.Defs`) rather than umbrella aggregators. Do not
replace published dependency pins with local paths or mutate sibling checkouts.

Reader-facing blueprint prose must be concise, rigorous mathematical exposition
with accurate `\lean{}`, `\leanok`, `\notready`, and `\uses{}` links. Record any
hypothesis strengthening, normalization correction, or scope restriction against
a cited source as a paper-gap note in `docs/paper-gaps/`.

## Publication

Do not commit downloaded arXiv source files (`Papers/*/source/` and
`Papers/*/source.tar.gz` are gitignored and retrieved locally via
`scripts/fetch_sources.py`).
