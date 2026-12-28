import re
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUMMARY = REPO / "docs" / "summary" / "timeline"
MASTER = SUMMARY / "pinn_work_timeline.tex"
BANNED = (
    "hermes",
    "chatgpt",
    "language model",
    "assistant",
    "as requested",
    "this summary was",
)
MACROS = ("\\fm", "\\dec", "\\feat", "\\resid", "\\figs")


def _sources() -> list[Path]:
    return [MASTER, *sorted(SUMMARY.rglob("*.tex"))]


def _text() -> str:
    return "\n".join(
        path.read_text(encoding="utf-8") for path in _sources() if path.exists()
    )


def _events() -> list[str]:
    return re.findall(r"\\begin\{event\}(.*?)\\end\{event\}", _text(), flags=re.DOTALL)


def test_the_summary_document_exists_with_at_least_twenty_events() -> None:
    assert MASTER.exists(), MASTER
    events = _events()
    assert len(events) >= 20, len(events)


def test_every_event_is_structurally_complete() -> None:
    for block in _events():
        positions = [block.find(macro) for macro in MACROS]
        assert all(pos >= 0 for pos in positions), (MACROS, positions)
        assert positions == sorted(positions), positions
        assert "\\eqref{" in block or "\\begin{equation}" in block
        features = block.split("\\feat", 1)[1].split("\\resid", 1)[0]
        assert len(re.findall(r"\\item", features)) in (3, 4, 5)
        figures = block.split("\\figs", 1)[1]
        assert len(re.findall(r"\\item", figures)) in (2, 3)
        assert block.count("\\src{") >= 2


def test_every_cited_path_exists() -> None:
    cited = re.findall(r"\\src\{([^}]*)\}", _text())
    assert cited, "no \\src citations found"
    for path in cited:
        assert not path.startswith("."), path
        assert (REPO / path).exists(), path


def test_the_document_never_mentions_the_tooling() -> None:
    lowered = _text().lower()
    for word in BANNED:
        assert word not in lowered, word


def test_the_document_compiles_to_a_short_pdf(tmp_path: Path) -> None:
    latexmk = shutil.which("latexmk")
    assert latexmk is not None, "latexmk not installed; install MiKTeX or TeX Live"
    proc = subprocess.run(
        [
            latexmk,
            "-pdf",
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-outdir={tmp_path}",
            MASTER.name,
        ],
        cwd=MASTER.parent,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    log = (tmp_path / "pinn_work_timeline.log").read_text(
        encoding="utf-8", errors="replace"
    )
    assert "Undefined control sequence" not in log
    match = re.search(r"Output written on.*?\((\d+)\s*pa", log, flags=re.DOTALL)
    assert match is not None, "no 'Output written on' line in the log"
    assert int(match.group(1)) <= 14, match.group(1)
