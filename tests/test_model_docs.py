import importlib.util
import sys
from html.parser import HTMLParser
from pathlib import Path
from types import ModuleType
from typing import ClassVar

REPO = Path(__file__).resolve().parents[1]
BUILDER = REPO / "docs" / "build_model_docs.py"
SLUGS = ("rans-flow", "rans-thermal", "coupled-scalars")
CANONICAL_NAMES = [
    "coupled-scalars.html",
    "index.html",
    "rans-flow.html",
    "rans-thermal.html",
]


def _builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_model_docs", BUILDER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_model_docs"] = module
    spec.loader.exec_module(module)
    return module


class _Balance(HTMLParser):
    VOID: ClassVar[set[str]] = {"meta", "br", "img", "hr", "input", "link"}

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.bad: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if self.stack and self.stack[-1] == tag:
            self.stack.pop()
        elif tag in self.stack:
            self.bad.append(tag)


def _pages(tmp_path: Path) -> dict[str, str]:
    return {
        path.name: path.read_text(encoding="utf-8")
        for path in _builder().build(tmp_path)
    }


def test_build_writes_an_index_and_three_self_contained_pages(tmp_path: Path) -> None:
    pages = _pages(tmp_path)

    assert sorted(pages) == CANONICAL_NAMES
    for slug in SLUGS:
        assert f'<a href="{slug}.html">' in pages["index.html"]

    for name in ("rans-flow.html", "rans-thermal.html", "coupled-scalars.html"):
        page = pages[name]
        parser = _Balance()
        parser.feed(page)
        assert not parser.stack and not parser.bad, (name, parser.stack, parser.bad)
        assert 'href="index.html"' in page
        assert 'id="protocol"' in page
        assert 'id="equations"' in page
        assert 'id="limits"' in page
        assert page.count('class="eq"') >= 2
        assert "http://" not in page and "https://" not in page


def test_each_page_names_its_trainer_and_the_checkpoint_gap(tmp_path: Path) -> None:
    pages = _pages(tmp_path)
    expected = {
        "rans-flow.html": "training/rans_train.py",
        "rans-thermal.html": "training/train_rans_temperature.py",
        "coupled-scalars.html": "training/train_scalars_pinn.py",
    }
    for name, trainer in expected.items():
        page = pages[name]
        assert trainer in page
        assert "--smoke" in page
        assert "model_config" in page
        assert "The twin does not serve this family" in page


def test_the_committed_pages_match_the_builder(tmp_path: Path) -> None:
    for name, text in _pages(tmp_path).items():
        committed = REPO / "docs" / name
        assert committed.exists(), committed
        assert committed.read_text(encoding="utf-8") == text, name


def test_readme_links_to_every_model_page() -> None:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    for slug in SLUGS:
        assert f"docs/{slug}.html" in readme, slug
    assert "docs/index.html" in readme
    for script in (
        "training/rans_train.py",
        "training/train_rans_temperature.py",
        "training/train_scalars_pinn.py",
    ):
        assert script in readme, script


def test_each_model_page_is_a_complete_document(tmp_path: Path) -> None:
    pages = _pages(tmp_path)
    banned = (
        "airflow page",
        "airflow model",
        "same as the",
        "same key list",
        "see above",
    )
    for name in ("rans-flow.html", "rans-thermal.html", "coupled-scalars.html"):
        low = pages[name].lower()
        for phrase in banned:
            assert phrase not in low, (name, phrase)
        assert pages[name].count('class="eq"') >= 5


def test_each_page_explains_its_symbols(tmp_path: Path) -> None:
    pages = _pages(tmp_path)
    for name in ("rans-flow.html", "rans-thermal.html", "coupled-scalars.html"):
        page = pages[name]
        assert 'id="symbols"' in page, name
        section = page.split('id="symbols"', 1)[1].split("</table>", 1)[0]
        rows = section.count("<tr>") - 1
        assert rows >= 20, (name, rows)
        assert "Meaning" in section
        expected = {
            "rans-flow.html": ("L_ref", "U_ref", "Re_0"),
            "rans-thermal.html": ("L_ref", "U_ref", "Re_0", "Ri<sub>0</sub>"),
            "coupled-scalars.html": (
                "t<sub>ref</sub>",
                "D<sub>mol</sub>",
                "Sc<sub>turb</sub>",
            ),
        }
        for symbol in expected[name]:
            assert symbol in page, (name, symbol)


def test_equations_render_as_mathml(tmp_path: Path) -> None:
    pages = _pages(tmp_path)
    for name in ("rans-flow.html", "rans-thermal.html", "coupled-scalars.html"):
        page = pages[name]
        blocks = [chunk.split("</div>", 1)[0] for chunk in page.split('class="eq"')[1:]]
        assert blocks, name
        for block in blocks:
            assert "<math" in block, (name, block[:80])
            assert "</math>" in block
        assert "<mfrac>" in page, name


def test_latex_converter_handles_fractions_accents_and_scripts() -> None:
    module = _builder()
    out = module.mathml(r"\frac{\partial \tilde{u}_i}{\partial \tilde{x}_j} = 0")
    assert out.startswith("<math")
    assert "<mfrac>" in out
    assert "<mover" in out
    assert "<msub>" in out
