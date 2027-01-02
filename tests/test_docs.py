"""The documentation must stay true: code blocks run, links resolve, and names in the map exist."""

import contextlib
import importlib
import io
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
BLOCK = re.compile(r"```python\n(.*?)```(?:\s*```text\n(.*?)```)?", re.S)
MODULES = {p.stem for p in (ROOT / "src" / "evorec").glob("*.py")} | {"data"}


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def lines(text: str) -> list[str]:
    return [line.rstrip() for line in text.strip().splitlines()]


def slug(heading: str) -> str:
    """The anchor that GitHub gives to a heading."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


@pytest.mark.parametrize("path", [p for p in DOCS if "```python" in read(p)], ids=lambda p: p.name)
def test_code_blocks_print_what_the_page_shows(path):
    """The blocks of a page run in order, as if you typed them into one Python session."""
    session: dict = {}
    for code, shown in BLOCK.findall(read(path)):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(code, path.name, "exec"), session)
        if shown:
            assert lines(out.getvalue()) == lines(shown), code


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_links_resolve(path):
    for target in re.findall(r"\]\(([^)\s]+)\)", read(path)):
        if target.startswith(("http", "mailto")):
            continue
        name, _, anchor = target.partition("#")
        file = (path.parent / name).resolve() if name else path
        assert file.exists(), target
        if anchor:
            headings = re.findall(r"^#+ (.+)$", read(file), re.M)
            assert anchor in {slug(h) for h in headings}, target


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_names_exist(path):
    """`module.name` in the text must be importable, and scripts and tests must be real files."""
    text = re.sub(r"```.*?```", "", read(path), flags=re.S)
    for name in re.findall(r"`([a-z_]+(?:\.[A-Za-z_]+)+)(?:\([^`]*\))?`", text):
        first, *rest = name.split(".")
        if rest == ["py"]:
            found = (ROOT / folder / name for folder in ("examples", "tests", "src/evorec"))
            assert any(p.exists() for p in found), name
        elif first in MODULES:
            if first == "data" and len(rest) > 1:
                first, rest = f"data.{rest[0]}", rest[1:]
            thing = importlib.import_module(f"evorec.{first}")
            for part in rest:
                if part in getattr(thing, "__dataclass_fields__", {}):
                    break  # a field without a default exists on instances only
                thing = getattr(thing, part)
