"""Run the offline documentation examples and guard shared text.

The dataset tutorials are not included: they download data and take too long
for the pre-push check. Their code and outputs are covered by the scripts in
``docs/code``.
"""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"

# Each entry runs every Python block in the page, in order, and checks that
# the documented output appears. Pages that only define objects have no
# expected output.
EXAMPLES: dict[str, tuple[str, ...]] = {
    "index.md": ("0.056 0.9375",),
    "reference/rank-shift.md": ("0.056 0.9375",),
    "reference/dsos.md": ("0.028 0.2949",),
    "reference/delong.md": ("0.1425 0.2222",),
    "reference/venkatraman.md": ("0.250 4.0",),
    "reference/cif-band.md": (
        "p-value=0.001, statistic=4.366",
        "last grid: lower=0.248, upper=0.932",
        "(15, 7)",
    ),
    "reference/weighting.md": (
        "(3.63, 3.63)",
        "0.0578 0.2568",
    ),
    "reference/testing.md": (),
    "tutorials/quickstart.md": ("0.056 0.9375", "0.028"),
    "tutorials/check-drug-efficacy.md": (
        "rank_shift p-value: 0.25",
        "adverse_shift p-value: 0.15",
    ),
    "explanation/same-data-different-null.md": (
        "rank_shift: p=0.0166, AUROC=0.0200",
        "adverse_shift: p=1.0000, statistic=0.0000",
    ),
}


def _python_blocks(path: Path) -> list[str]:
    """Return the Python fenced blocks in one Markdown page."""
    return re.findall(r"```python\n(.*?)```", path.read_text(), re.DOTALL)


@pytest.mark.parametrize(("relpath", "expected"), EXAMPLES.items())
def test_documented_examples_run(relpath: str, expected: tuple[str, ...]) -> None:
    """Run a page's examples and check the documented output."""
    path = DOCS / relpath
    blocks = _python_blocks(path)
    assert blocks, f"{relpath} has no Python blocks"
    namespace: dict[str, object] = {"__name__": "__docs__"}
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        for number, block in enumerate(blocks, start=1):
            try:
                exec(  # noqa: S102 - run the documented example
                    compile(block, f"{relpath}#block{number}", "exec"), namespace
                )
            except Exception as error:
                raise AssertionError(
                    f"{relpath} block {number} failed: {error}"
                ) from error
    printed = output.getvalue()
    for text in expected:
        assert text in printed, f"{relpath} did not print {text!r}: {printed!r}"


def test_readme_inlines_test_choice_table() -> None:
    """The PyPI README cannot expand snippets, so its table must stay in sync."""
    readme = (DOCS / "index.md").read_text()
    snippet = (DOCS / "snippets" / "test-choice-table.txt").read_text().strip()
    assert snippet in readme, "docs/index.md table drifted from the snippet"
