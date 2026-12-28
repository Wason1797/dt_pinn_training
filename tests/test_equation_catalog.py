import re
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUMMARY = REPO / "docs" / "summary" / "equation_catalog"
DOC = SUMMARY / "equation_catalog.tex"
BANNED = (
    "hermes",
    "chatgpt",
    "language model",
    "assistant",
    "as requested",
    "this summary was",
)


def _text() -> str:
    return DOC.read_text(encoding="utf-8")


def _labels(text: str) -> set[str]:
    labels = set(re.findall(r"\\label\{([^}]*)\}", text))
    labels |= set(re.findall(r"\\begin\{EQ\}\{[^}]*\}\{([^}]*)\}", text))
    return labels


def test_the_catalogue_exists_and_every_tag_is_unique() -> None:
    assert DOC.exists(), DOC
    text = _text()
    tags = re.findall(r"\\begin\{EQ\}\{([^}]*)\}", text)
    assert len(tags) >= 30, len(tags)
    assert len(tags) == len(set(tags)), [t for t in tags if tags.count(t) > 1]
    assert tags.count("R-C") == 1 and tags.count("R-M") == 1


def test_every_reference_resolves() -> None:
    text = _text()
    labels = _labels(text)
    used = set(re.findall(r"\\(?:eq)?ref\{([^}]*)\}", text))
    missing = sorted(used - labels)
    assert not missing, missing


def test_every_citation_and_figure_exists() -> None:
    text = _text()
    for path in re.findall(r"\\src\{([^}]*)\}", text):
        assert (REPO / path).exists(), path
    figures = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", text)
    assert len(figures) == 3, figures
    for name in figures:
        assert (SUMMARY / name).exists(), name
        assert (SUMMARY / name).stat().st_size > 20_000, name


def test_the_catalogue_never_mentions_the_tooling() -> None:
    lowered = _text().lower()
    for word in BANNED:
        assert word not in lowered, word


def test_the_catalogue_compiles_without_overfull_boxes(tmp_path: Path) -> None:
    latexmk = shutil.which("latexmk")
    assert latexmk is not None, "latexmk not installed"
    proc = subprocess.run(
        [
            latexmk,
            "-pdf",
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-outdir={tmp_path}",
            DOC.name,
        ],
        cwd=DOC.parent,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    log = (tmp_path / "equation_catalog.log").read_text(
        encoding="utf-8", errors="replace"
    )
    assert "Undefined control sequence" not in log
    assert "Overfull \\hbox" not in log
    assert "undefined" not in log.lower()
    match = re.search(r"Output written on.*?\((\d+)\s*pa", log, flags=re.DOTALL)
    assert match is not None, "no 'Output written on' line in the log"
    assert int(match.group(1)) <= 30, match.group(1)
