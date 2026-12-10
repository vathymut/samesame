# Contributing

This project follows the Docling guidelines. Send a pull request for each change. Include a test with each fix or feature.

## Setup

1. Clone the repository and enter the directory.
2. Run `uv sync`.
3. Run `uv run prek install`.

```bash
git clone https://github.com/vathymut/samesame
cd samesame
uv sync
uv run prek install
```

Add each dependency with `uv add --group dev <pkg>`.

## Checks

Hook entries in `.pre-commit-config.yaml` are the source of truth. Do not copy the hook list here. Prek runs fast checks on commit. Pre-push runs slow checks on push.

1. Run `uv run prek run --all-files` for fast checks.
2. Run `uv run prek run --all-files --hook-stage pre-push` for slow checks.

## Updates

Update each tool with its own command. Review the diff before commit.

1. Update the lockfile with `uv lock --upgrade`.
2. Update hook repos with `uv run prek update`.
3. Update action pins in `.github/workflows/` by hand.

## Docs

Preview with `uv run mkdocs serve` at `http://localhost:8000`. Push to `main` to deploy with the `deploy` workflow.

`README.md` links to `docs/index.md`. Do not change the link target path. Edit landing content in `docs/index.md`.

Share text through `docs/snippets/`. Keep the Diataxis layout. Keep the nav in `mkdocs.yml` in sync with the files.

`docs/index.md` is also the PyPI README, and PyPI does not expand snippets. It inlines the test-choice table. Keep that table in sync with `docs/snippets/test-choice-table.txt`.

Before you push a docs change:

1. Run each changed example and update its output.
2. Run `uv run mkdocs build --strict`.
3. Check internal links and anchors. The pre-push `docs links` hook runs this check after the build.
4. If you move a page, add a redirect and update the nav.
5. Add an entry to `CHANGELOG.md`.

## Terminology

Use these terms and distinctions in docs and examples.

- Use `candidate` for the sample or model under review and `reference` for the baseline. Map names from other software: `target` or `test` becomes `candidate`; `source`, `control`, or `training` becomes `reference`. Do not use `target` for the known outcome; use `labels`.
- A score is a numeric value for one observation. It is not an outcome.
- Use "adverse shift" or "worse off", not "distribution shift", when the question is harm.
- Prefer "paired" or "correlated" over "independent". The paired tests use covariance or within-case swaps; independent samples need a different test.
- Use "difference in AUROC", not "difference in discriminatory power". The documented null is about areas, not a general claim about discrimination.
- Use "identical at every operating point", not "same AUROC". Equal AUROC values do not imply identical curves.
- Use "sum over rank thresholds", not "integral". The paired Venkatraman statistic is a sum, not an integral.
- Use "weighted AUC (WAUC)", not "AURC". AURC is a different statistic.
- State the label: "AUROC, with `candidate` labeled 1", not unqualified "AUC". Readers need to know which class is the positive class.

## Release

`scripts/release.py` is the source of truth for local steps. `.github/workflows/release.yml` is the source of truth for CI steps. The tag starts the release. CI checks, builds, publishes to PyPI, and creates the GitHub release. The script updates `pyproject.toml`, `mkdocs.yml`, `CITATION.cff`, and `CHANGELOG.md`, then commits and tags.

One-time PyPI setup: add a trusted publisher for this repo and workflow.

1. Run `uv run python scripts/release.py --bump patch` (or minor, major, or an exact version).
2. Run `git push origin main v<new>`.

Yanking uses the PyPI web UI at `pypi.org/manage/project/samesame/releases/`.
