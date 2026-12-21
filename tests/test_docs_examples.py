"""Run the documented examples and check their printed output.

The guides include marked sections from scripts in ``docs/code``. This test
runs each full script and checks its output. It also runs the Python example on
the docs home, which is also the README. The Prosper tutorial downloads data
and fits models, so it has a separate dependency group and is not run here.
"""

from __future__ import annotations

import contextlib
import io
import re
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SCRIPT_OUTPUTS: dict[str, tuple[str, ...]] = {
    "docs/code/compare_score_groups.py": (
        "rank_shift: p-value=0.25, AUROC=0.4171",
        "adverse_shift: p-value=0.15, statistic=0.1110",
    ),
    "docs/code/nulls_and_p_values.py": (
        "rank_shift: p=0.0166, AUROC=0.0200",
        "adverse_shift: p=1.0000, statistic=0.0000",
    ),
}

MARKDOWN_EXAMPLES: dict[str, tuple[str, ...]] = {
    "docs/index.md": ("0.056 0.9375",),
}


def _python_blocks(path: Path) -> list[str]:
    """Return the Python fenced blocks in one Markdown file."""
    return re.findall(r"```python\n(.*?)```", path.read_text(), re.DOTALL)


def test_snippet_directives_are_fenced() -> None:
    """Each guide code include must render as a Python code block."""
    snippet = re.compile(r'^--8<-- "([^"]+)"$')
    for path in sorted((ROOT / "docs").rglob("*.md")):
        lines = path.read_text().splitlines()
        for index, line in enumerate(lines):
            match = snippet.match(line)
            if match is None:
                continue
            where = f"{path.relative_to(ROOT)}:{index + 1}"
            assert index > 0 and lines[index - 1] == "```python", (
                f"{where} is not inside a Python code fence"
            )
            assert index + 1 < len(lines) and lines[index + 1] == "```", (
                f"{where} is not closed by a code fence"
            )
            target = match.group(1)
            relpath, _, section = target.partition(":")
            source = ROOT / "docs" / relpath
            assert source.is_file(), f"{where} points to missing {relpath}"
            text = source.read_text()
            assert f"[start:{section}]" in text, f"{where} has no start marker"
            assert f"[end:{section}]" in text, f"{where} has no end marker"


@pytest.mark.parametrize(("relpath", "expected"), SCRIPT_OUTPUTS.items())
def test_documented_scripts_run(relpath: str, expected: tuple[str, ...]) -> None:
    """Run each guide script and check its printed output."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        runpy.run_path(str(ROOT / relpath), run_name="__main__")
    printed = output.getvalue()
    for text in expected:
        assert text in printed, f"{relpath} did not print {text!r}: {printed!r}"


@pytest.mark.parametrize(("relpath", "expected"), MARKDOWN_EXAMPLES.items())
def test_markdown_examples_run(relpath: str, expected: tuple[str, ...]) -> None:
    """Run the examples in the README and docs home."""
    path = ROOT / relpath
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
