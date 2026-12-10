"""Cut a local release commit and tag.

Updates pyproject.toml with `uv version`, copies the version to
mkdocs.yml and CITATION.cff, stamps CHANGELOG.md, checks the versions
match, then commits and tags. Push the tag to start the release workflow.

Use stdlib only. Run with `uv run python scripts/release.py --help`.
"""

import argparse
import re
import subprocess
import tomllib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
MKDOCS = ROOT / "mkdocs.yml"
CITATION = ROOT / "CITATION.cff"
CHANGELOG = ROOT / "CHANGELOG.md"
VERSION_PATTERN = re.compile(r"^  version:\s*\S+\s*$", re.MULTILINE)
CITATION_VERSION_PATTERN = re.compile(r"^version:\s*\S+\s*$", re.MULTILINE)
CITATION_DATE_PATTERN = re.compile(r"^date-released:\s*\S+\s*$", re.MULTILINE)


def run(*args: str) -> str:
    """Run a command in the repo root and return stdout."""
    result = subprocess.run(
        list(args),
        cwd=ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return result.stdout.strip()


def project_version() -> str:
    """Read the version from pyproject.toml."""
    with PYPROJECT.open("rb") as f:
        return tomllib.load(f)["project"]["version"]


def sync_docs_version(version: str) -> None:
    """Set extra.version in mkdocs.yml to the project version."""
    text = MKDOCS.read_text()
    updated, count = VERSION_PATTERN.subn(f"  version: {version}", text, count=1)
    if count != 1:
        print("mkdocs.yml has no `  version: <value>` key.")
        raise SystemExit(1)
    MKDOCS.write_text(updated)


def sync_citation_version(version: str, released: str) -> None:
    """Set the version and release date in CITATION.cff."""
    text = CITATION.read_text()
    updated, count = CITATION_VERSION_PATTERN.subn(f"version: {version}", text, count=1)
    if count != 1:
        print("CITATION.cff has no `version: <value>` key.")
        raise SystemExit(1)
    updated, count = CITATION_DATE_PATTERN.subn(
        f'date-released: "{released}"', updated, count=1
    )
    if count != 1:
        print("CITATION.cff has no `date-released: <value>` key.")
        raise SystemExit(1)
    CITATION.write_text(updated)


def stamp_changelog(version: str, released: str) -> None:
    """Move [Unreleased] entries to a dated version section."""
    text = CHANGELOG.read_text()
    marker = "## [Unreleased]"
    if marker not in text:
        print("CHANGELOG.md has no `## [Unreleased]` section.")
        raise SystemExit(1)
    stamped = text.replace(marker, f"{marker}\n\n## [{version}] - {released}", 1)
    CHANGELOG.write_text(stamped)


def planned_version(bump: str | None, exact: str | None) -> tuple[str, str]:
    """Return the current and next version without changing files."""
    old = project_version()
    if bump:
        out = run("uv", "version", "--bump", bump, "--dry-run")
    else:
        out = run("uv", "version", exact or old, "--dry-run")
    new = out.rsplit("=>", 1)[-1].strip()
    return old, new


def dry_run_report(old: str, new: str) -> None:
    """Print the release plan. Change no files."""
    if new == old:
        print(f"Version is still {old}. No change to commit.")
        raise SystemExit(1)
    if VERSION_PATTERN.search(MKDOCS.read_text()) is None:
        print("mkdocs.yml has no `  version: <value>` key.")
        raise SystemExit(1)
    if CITATION_VERSION_PATTERN.search(CITATION.read_text()) is None:
        print("CITATION.cff has no `version: <value>` key.")
        raise SystemExit(1)
    if "## [Unreleased]" not in CHANGELOG.read_text():
        print("CHANGELOG.md has no `## [Unreleased]` section.")
        raise SystemExit(1)
    print(f"Release plan: {old} => {new}")
    print("Update: pyproject.toml, uv.lock, mkdocs.yml, CITATION.cff, CHANGELOG.md")
    print(f"Commit: chore(release): {new}")
    print(f"Tag: v{new}")
    print(f"Then: git push origin main v{new}")


def main() -> None:
    """Bump the version, commit the release, and tag it."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--bump",
        choices=[
            "major",
            "minor",
            "patch",
            "stable",
            "alpha",
            "beta",
            "rc",
            "post",
            "dev",
        ],
        help="Bump the version part.",
    )
    group.add_argument("version", nargs="?", help="Set an exact version.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the release plan without changing files.",
    )
    args = parser.parse_args()

    old, new = planned_version(args.bump, args.version)

    status = run("git", "status", "--porcelain", "--untracked-files=no")
    if status:
        print("Tracked files are not clean. Commit or stash first:")
        print(status)
        raise SystemExit(1)

    if args.dry_run:
        dry_run_report(old, new)
        return

    if args.bump:
        run("uv", "version", "--bump", args.bump)
    else:
        run("uv", "version", args.version)
    new = project_version()
    if new == old:
        print(f"Version is still {old}. No change to commit.")
        raise SystemExit(1)

    sync_docs_version(new)
    released = date.today().isoformat()
    sync_citation_version(new, released)
    stamp_changelog(new, released)
    run("uv", "run", "python", "scripts/check_versions.py")

    run(
        "git",
        "add",
        "pyproject.toml",
        "uv.lock",
        "mkdocs.yml",
        "CITATION.cff",
        "CHANGELOG.md",
    )
    run("git", "commit", "-m", f"chore(release): {new}")
    run("git", "tag", "-a", f"v{new}", "-m", f"v{new}")

    print(f"Release {new} is committed and tagged as v{new}.")
    print(f"Run `git push origin main v{new}` to publish with CI.")


if __name__ == "__main__":
    main()
