"""Fail when pyproject.toml, mkdocs.yml, and CITATION.cff versions differ.

Uses stdlib only. Run with `uv run python scripts/check_versions.py`.
"""

import re
import tomllib
from pathlib import Path

root = Path(__file__).resolve().parent.parent
project_version = tomllib.loads((root / "pyproject.toml").read_text())["project"][
    "version"
]
match = re.search(
    r"^  version:\s*(\S+)\s*$", (root / "mkdocs.yml").read_text(), re.MULTILINE
)
if match is None:
    print("mkdocs.yml has no `version` key.")
    raise SystemExit(1)
docs_version = match.group(1)
if project_version != docs_version:
    print(f"pyproject.toml is {project_version}.")
    print(f"mkdocs.yml is {docs_version}.")
    print("Set both versions to the same value.")
    raise SystemExit(1)
match = re.search(
    r"^version:\s*(\S+)\s*$", (root / "CITATION.cff").read_text(), re.MULTILINE
)
if match is None:
    print("CITATION.cff has no `version` key.")
    raise SystemExit(1)
citation_version = match.group(1)
if project_version != citation_version:
    print(f"pyproject.toml is {project_version}.")
    print(f"CITATION.cff is {citation_version}.")
    print("Set both versions to the same value.")
    raise SystemExit(1)
print(f"Versions match at {project_version}.")
