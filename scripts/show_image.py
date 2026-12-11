"""Print a PNG in the terminal, so a plot can be looked at without leaving the shell.

Every character cell holds two vertically stacked pixels, drawn with the upper half block (``▀``)
whose foreground is the top pixel and background the bottom one. That is plain 24-bit ANSI, so it
works in any true-colour terminal -- no iTerm2 or Kitty protocol, no image file on disk.

    .venv/bin/python scripts/show_image.py outputs/2026-12-11/rans_ns/conditions_initial.png
    .venv/bin/python scripts/show_image.py plot.png --width 60

A 1980x660 figure at the default width is 120 columns x 20 rows: the whole picture, no scrolling.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from PIL import Image

UPPER_HALF = "\u2580"
RESET = "\x1b[0m"


def render(path: Path | str, width: int = 120) -> str:
    """A PNG as ANSI half-block text, ``width`` terminal columns wide."""
    image = Image.open(Path(path)).convert("RGB")
    source_w, source_h = image.size
    columns = max(2, int(width))
    # two pixels per row, and an even row count, so no cell is left half-filled
    rows = max(2, round(source_h * columns / source_w / 2.0) * 2)
    resample = getattr(Image, "Resampling", Image).LANCZOS     # Pillow 10 renamed the constant
    image = image.resize((columns, rows), resample)
    pixels: Any = image.load()

    lines: list[str] = []
    for row in range(0, rows, 2):
        cells: list[str] = []
        for column in range(columns):
            top = pixels[column, row]
            bottom = pixels[column, row + 1]
            cells.append("\x1b[38;2;%d;%d;%dm\x1b[48;2;%d;%d;%dm%s"
                         % (*top, *bottom, UPPER_HALF))
        lines.append("".join(cells) + RESET)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="PNG to draw")
    parser.add_argument("--width", type=int, default=120, help="terminal columns (default 120)")
    arguments = parser.parse_args(argv)
    if not arguments.path.exists():
        parser.error(f"no such file: {arguments.path}")
    print(render(arguments.path, arguments.width))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
