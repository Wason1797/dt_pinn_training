"""Print one known picture four ways, to find which encoding a terminal actually honours.

The picture is four solid quadrants -- red top-left, green top-right, blue bottom-left, yellow
bottom-right -- 10 cells wide. Any terminal that renders the escapes correctly shows four clean
blocks. If a block comes out striped, collapsed, sheared, invisible, or the colours are wrong, that
line names the combination that failed, and the others can be used instead.

    .venv/bin/python scripts/tty_probe.py
    .venv/bin/python scripts/tty_probe.py --width 10     # one quadrant per cell pair
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

from show_image import _cube_index, colour_mode  # noqa: E402

QUADRANTS = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0))     # TL TR BL BR


def reference_image() -> Image.Image:
    """40x40: one quadrant per 20x20 corner, so a correct render is unmistakable."""
    image = Image.new("RGB", (40, 40), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, 19, 19], fill=QUADRANTS[0])
    draw.rectangle([20, 0, 39, 19], fill=QUADRANTS[1])
    draw.rectangle([0, 20, 19, 39], fill=QUADRANTS[2])
    draw.rectangle([20, 20, 39, 39], fill=QUADRANTS[3])
    return image


def _rgb(grid: np.ndarray, row: int, column: int) -> tuple[int, int, int]:
    return (int(grid[row, column, 0]), int(grid[row, column, 1]), int(grid[row, column, 2]))


def lines(image: Image.Image, columns: int, mode: str, glyph: str) -> list[str]:
    """The same 40x40 picture, encoded by hand so the probe does not depend on render()."""
    grid = np.asarray(image.resize((columns, columns), Image.Resampling.NEAREST))
    out = []
    step = 2 if glyph == "half" else 1
    for row in range(0, columns, step):
        cells = []
        for column in range(columns):
            top = _rgb(grid, row, column)
            bottom = _rgb(grid, row + 1, column) if glyph == "half" else top
            if mode == "truecolor":
                cells.append("\x1b[38;2;%d;%d;%dm\x1b[48;2;%d;%d;%dm%s"
                             % (*top, *bottom, "\u2580" if glyph == "half" else " "))
            else:
                cells.append("\x1b[38;5;%dm\x1b[48;5;%dm%s"
                             % (_cube_index(top), _cube_index(bottom),
                                "\u2580" if glyph == "half" else " "))
        out.append("".join(cells) + "\x1b[0m")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=10, help="cells across (default 10)")
    arguments = parser.parse_args(argv)
    image = reference_image()
    print("terminal reports %s columns; COLORTERM=%r"
          % (__import__("shutil").get_terminal_size().columns,
             __import__("os").environ.get("COLORTERM")))
    print("expect: red top-left, green top-right, blue bottom-left, yellow bottom-right")
    for mode in ("256", "truecolor"):
        for glyph in ("half", "space"):
            print("\n-- %s colour, %s glyph --" % (mode, glyph), flush=True)
            for line in lines(image, max(4, arguments.width), mode, glyph):
                print(line, flush=True)
    print("\nwhich block looked like four solid quadrants?  (auto mode here: %s)"
          % colour_mode())
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:              # piping into head is not an error
        raise SystemExit(0) from None
