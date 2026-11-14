# AGENTS.md

Pointers over duplication: commands and tool configuration are canonical in
`pyproject.toml`; setup, docs conventions, and release steps are in
`CONTRIBUTING.md`. This file records only invariants not stated elsewhere.

## Invariants

- **Single-module library**: all package code and `_`-prefixed helpers live in
  `src/samesame/__init__.py`. Preserve `__all__` and keyword-only signatures
  unless an API change is explicitly requested.
- **Statistical contract**: permutation tests hold scores and weights fixed
  while permuting labels. Score and `domain_weights` models must use
  out-of-sample or out-of-fold predictions on the tested `source` and `target`
  observations (`docs/snippets/out-of-sample-warning.txt` is the canonical
  caveat). `harm_pvalue` is one-sided toward higher scores — negate scores when
  lower values mean more harm (`docs/examples/tutorials/get-started.md`).
- **Determinism**: route all randomness through caller-provided `rng`
  seeds/generators; use small `n_resamples` in tests.
