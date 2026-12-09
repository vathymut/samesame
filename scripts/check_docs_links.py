"""Check internal links and anchors in the built MkDocs site.

Run after ``uv run mkdocs build``. Uses stdlib only.

Site-root links on ``404.html`` are skipped: they are absolute deployment
paths, not files in the local ``site`` directory.
"""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent.parent / "site"


class _Page(HTMLParser):
    """Collect anchor targets and ids from one page."""

    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        id_value = values.get("id")
        if id_value:
            self.ids.add(id_value)
        href = values.get("href")
        if tag == "a" and href is not None:
            self.hrefs.append(href)


def _read_pages() -> dict[Path, _Page]:
    pages: dict[Path, _Page] = {}
    for path in ROOT.rglob("*.html"):
        page = _Page()
        page.feed(path.read_text(encoding="utf-8"))
        pages[path] = page
    return pages


def _resolve(page: Path, href: str) -> tuple[Path, str] | None:
    """Return the target file and fragment, or None for external links."""
    parts = urlsplit(href)
    if parts.scheme or parts.netloc:
        return None
    if href.startswith("/"):
        return None
    path = unquote(parts.path)
    target = (page.parent / path).resolve() if path else page
    if target.is_dir():
        target = target / "index.html"
    return target, unquote(parts.fragment)


def main() -> None:
    """Check every internal link and fragment in the built site."""
    if not ROOT.is_dir():
        print("site/ not found. Run `uv run mkdocs build` first.")
        raise SystemExit(1)
    pages = _read_pages()
    problems: list[str] = []
    for page, parser in pages.items():
        for href in parser.hrefs:
            resolved = _resolve(page, href)
            if resolved is None:
                continue
            target, fragment = resolved
            if not target.exists():
                problems.append(f"{page.relative_to(ROOT)} -> {href}: missing file")
                continue
            if fragment and target.suffix == ".html":
                target_page = pages.get(target)
                if target_page is not None and fragment not in target_page.ids:
                    problems.append(
                        f"{page.relative_to(ROOT)} -> {href}: missing anchor"
                    )
    if problems:
        print("Broken documentation links:")
        for problem in problems:
            print(f"  {problem}")
        raise SystemExit(1)
    print(f"Checked {len(pages)} pages; no broken internal links.")


if __name__ == "__main__":
    main()
