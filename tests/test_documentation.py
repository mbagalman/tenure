"""Check the examples people copy and the pages MkDocs actually publishes."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docsite"
PAGES = [
    ROOT / "README.md",
    DOCS / "index.md",
    DOCS / "installation.md",
    *sorted((DOCS / "tutorials").glob("*.md")),
]
PYTHON = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)
INTERNAL = re.compile(
    r"\b(?:T-\d{2,}|N?FR-[A-Z]+-\d+|DV\d+-\d+|DB-\d+|AD-\d+|D-S\d+|A\d+)\b"
    r"|docs/[^\s]+\.md"
)


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
def test_examples(page):
    source = page.read_text(encoding="utf-8")
    blocks = list(PYTHON.finditer(source))
    assert blocks, f"No Python examples in {page}"
    namespace = {}
    try:
        for block in blocks:
            # Preserve the line number in the Markdown file for tracebacks.
            padding = "\n" * source.count("\n", 0, block.start(1))
            exec(compile(padding + block[1], str(page), "exec"), namespace)
        if page in (ROOT / "README.md", DOCS / "index.md", DOCS / "tutorials/quickstart.md"):
            result = namespace["result"]
            for key in ("naive_ltv", "corrected_ltv", "true_ltv", "ltv_dollar_diff"):
                assert f"${result[key]:.2f}" in source
        if page.name == "your-data.md":
            retention = namespace["result"].retention([90, 180])
            assert retention["retention"].tolist() == pytest.approx([11 / 12, 10 / 12])
    finally:
        plt.close("all")


def test_public_site(tmp_path):
    pytest.importorskip("mkdocs")
    from mkdocs.commands.build import build
    from mkdocs.config import load_config

    site = tmp_path / "site"
    build(load_config(config_file=str(ROOT / "mkdocs.yml"), site_dir=str(site), strict=True))
    pages = {page: page.read_text(encoding="utf-8") for page in site.rglob("index.html")}
    for page, html in pages.items():
        for link in re.findall(r'(?:href|src)="([^"]+)"', html):
            url = urlsplit(link)
            if url.scheme or url.netloc or link.startswith("/"):
                continue
            target = (page.parent / unquote(url.path)).resolve()
            if target.is_dir():
                target /= "index.html"
            assert target.is_file(), f"{page}: missing {link}"
            if url.fragment and target in pages:
                assert f'id="{unquote(url.fragment)}"' in pages[target], f"{page}: {link}"

    home = (site / "index.html").read_text(encoding="utf-8")
    assert ":octicons-" not in home
    for target in ("installation/", "tutorials/quickstart/", "tutorials/your-data/", "scope/"):
        assert f'href="{target}"' in home.split("<article", 1)[1].split("</article>", 1)[0]
        assert (site / target / "index.html").exists()

    for page in [ROOT / "README.md", *site.rglob("*.html")]:
        content = page.read_text(encoding="utf-8")
        assert not INTERNAL.search(content), f"{page}: {INTERNAL.findall(content)}"


def test_audit_catalog():
    catalog = (DOCS / "audit-catalog.md").read_text(encoding="utf-8").split("## The checks")[1]
    for number in range(1, 8):
        assert f"| **TNR{number:03}** |" in catalog
