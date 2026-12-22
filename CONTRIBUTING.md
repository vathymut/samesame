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

`README.md` is a symlink to `docs/index.md`. That page is the docs home and the PyPI and GitHub README. Keep it short. PyPI does not expand snippets or resolve relative repository links, so use no snippet directives and absolute site URLs in `docs/index.md`. Tests run its Python example.

The docs have three sections: Tutorials, Guides, and Reference. Give each page one job. Put end-to-end stories in tutorials, task recipes in guides, and exact contracts in public docstrings. The API page renders those docstrings, and the conventions page holds shared naming. Do not copy signatures, defaults, or result rules into guides. Keep the nav in `mkdocs.yml` in sync with the files.

The Prosper tutorials use the `tutorial` dependency group. Run them with `uv run --group tutorial python docs/code/tutorials/prosper_monitoring.py` and `uv run --group tutorial python docs/code/tutorials/prosper_model_comparison.py`. They share setup in `prosper_setup.py`. They download the data and fit models, so they are not part of the fast docs checks. Record their output when dependencies, seeds, or data change.

The drug-relief example is an offline script under `docs/code/`. Pages include marked sections from scripts. `tests/test_docs_examples.py` runs each offline script and checks its output. Do not add shared prose snippets or downloaded datasets to the fast checks. Keep offline examples short and deterministic.

Before you push a docs change:

1. Run each changed example and update its output.
2. Run `uv run mkdocs build --strict`.
3. Check internal links and anchors. The pre-push `docs links` hook runs this check after the build.
4. Add a redirect only when a published link must keep working. Do not keep retired pages in the current docs.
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
