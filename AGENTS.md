# AGENTS.md

## Commands

```bash
uv sync                              # Sync environment and dev dependency groups
uv run pytest                        # Run tests, doctests, and coverage
uv run pytest tests/test_api.py -k test_name --no-cov
uv run ruff check .                  # Lint
uv run ruff format --check .         # Format check (*.md excluded)
uv run ty check                      # Typecheck
uv run mkdocs build --strict         # Verify docs build, snippets, and autorefs
```

## Architecture & Invariants

- **Single-module library**: Keep all package code and `_`-prefixed helpers in `src/samesame/__init__.py`. Preserve `__all__` and keyword-only signatures unless an API change is explicitly requested.
- **Statistical contract**:
  - `harm_pvalue` tests one-sided movement toward **higher** scores (negate scores when lower means more harm).
  - Permutation tests hold scores and weights fixed while permuting labels. Score and `domain_weights` models must use out-of-sample or out-of-fold predictions; in-sample predictions on the tested `source` and `target` observations invalidate the test.
- **Determinism**: Route all randomness through caller-provided `rng` seeds/generators; use small `n_resamples` in tests.

## Repo & Docs Gotchas

- **`README.md` is a symlink to `docs/index.md`**: Edit `docs/index.md` only, and keep "Where next" links as absolute published URLs (`https://vathymut.github.io/samesame/...`) so they work on PyPI and GitHub.
- **Snippets & Markdown**: `docs/` uses `pymdownx.snippets` (`--8<--`). Edit shared caveats in `docs/snippets/` rather than duplicating prose. `*.md` is excluded from `ruff format` so snippet directives are not mangled.
- **Releases & workflows**: Follow `CONTRIBUTING.md` for Diátaxis doc conventions and release steps (keep `mkdocs.yml` `extra.version` in sync with `pyproject.toml` on version bumps).
