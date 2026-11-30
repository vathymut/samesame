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

1. Preview with `uv run mkdocs serve` at `http://localhost:8000`.
2. Push to `main` to deploy with the `deploy` workflow.

`README.md` links to `docs/index.md`. Do not change the link target path. Edit landing content in `docs/index.md`.

Share text through `docs/snippets/`. Keep the Diataxis layout. Keep the nav in `mkdocs.yml` in sync with the files.

## Release

`scripts/release.py` is the source of truth for local steps. `.github/workflows/release.yml` is the source of truth for CI steps. The tag starts the release. CI checks, builds, publishes to PyPI, and creates the GitHub release.

One-time PyPI setup: add a trusted publisher for this repo and workflow.

1. Run `uv run python scripts/release.py --bump patch` (or minor, major, or an exact version).
2. Run `git push origin main v<new>`.

Yanking uses the PyPI web UI at `pypi.org/manage/project/samesame/releases/`.
