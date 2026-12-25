"""Print a PNG in the terminal, so a plot can be looked at without leaving the shell.

On a terminal that speaks a graphics protocol the PNG itself is sent -- the Kitty graphics protocol
for kitty, Ghostty, WezTerm and Rex (`TERM_PROGRAM=rex`), iTerm2's OSC 1337 for iTerm2, VS Code,
Hyper and Tabby -- and the terminal draws real pixels at its own scale. Everywhere else the picture
falls back to ANSI half blocks: every character cell holds two vertically stacked pixels, drawn with
the upper half block (``▀``) whose foreground is the top pixel and background the bottom one. That
fallback is plain 24-bit ANSI (works in any true-colour terminal) but samples a 1980-pixel figure
once per cell (~18 px), so it looks pixelated by construction.

    .venv/bin/python scripts/show_image.py outputs/2026-12-11/rans_ns/conditions_initial.png
    .venv/bin/python scripts/show_image.py plot.png --width 60
    .venv/bin/python scripts/show_image.py plot.png --image-protocol kitty

By default the picture is drawn at ``DEFAULT_SCALE`` of the width the terminal fits -- 60 % of it, so
a 1980x660 figure in a 122-column terminal is 72 columns x 12 rows rather than filling the window.
``--width`` states the columns outright and is only clamped to what fits.
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import shutil
from pathlib import Path
from typing import Any

from PIL import Image

UPPER_HALF = "\u2580"
RESET = "\x1b[0m"
SPACE = " "

DEFAULT_SCALE = 0.6
"""Fraction of the terminal's usable width the default drawing occupies.

The full width is the most that fits without wrapping, not the most that reads well: a figure that
wide fills the window, so every new picture scrolls the previous one away and the log line above it
out of view. 60 % leaves the neighbouring output on screen. An explicit ``--width`` is not scaled.
"""


def colour_mode(requested: str | None = None) -> str:
    """``truecolor`` (the default) or ``256``.

    Default is 24-bit, ``\x1b[38;2;r;g;bm``. The fallback used to be chosen whenever ``COLORTERM``
    was unset, which is most shells -- and measured with scripts/tty_probe.py on a terminal that does
    support 24-bit but does not advertise it, the 256-cube escapes were the ones that rendered wrong
    (four clean quadrants in truecolor, something else in 256). So the absence of an advertisement is
    not evidence of absence: truecolor is the default and ``--mode 256`` is the explicit fallback.
    """
    if requested in {"truecolor", "256"}:
        return str(requested)
    return "truecolor"


def glyph_mode(requested: str | None = None) -> str:
    """``space`` or ``half``.

    ``space`` draws one pixel per cell as a background-coloured space: a space is one column in every
    font and every terminal, so the row cannot drift. ``half`` draws two pixels per cell with U+2580,
    which is denser but assumes the block glyph is exactly one column wide -- in a terminal that
    renders it double-width, or with a proportional font, every cell pushes the cursor one extra
    column and the picture shears into a diagonal.
    """
    del requested
    return "half"


def _cube_index(rgb: tuple[int, int, int]) -> int:
    """The nearest xterm-256 colour: the 6x6x6 cube at 16..231."""
    red, green, blue = (
        min(5, max(0, int(round(channel / 255.0 * 5.0)))) for channel in rgb
    )
    return 16 + 36 * red + 6 * green + blue


def render(
    source: Path | str | Image.Image,
    width: int = 120,
    mode: str | None = None,
    glyph: str | None = None,
) -> str:
    """A PNG, or an already-open image, as ANSI half-block text ``width`` columns wide."""
    image = (
        source.convert("RGB")
        if isinstance(source, Image.Image)
        else Image.open(Path(source)).convert("RGB")
    )
    source_w, source_h = image.size
    columns = max(2, int(width))
    dense = glyph_mode(glyph) == "half"
    if dense:
        # two pixels per row, and an even row count, so no cell is left half-filled
        rows = max(2, round(source_h * columns / source_w / 2.0) * 2)
    else:
        rows = max(1, round(source_h * columns / source_w))
    # Pillow 12 is what this environment has, and Resampling.LANCZOS is the only spelling it knows:
    # the getattr shim for Pillow < 10 existed to keep both, and it cost a type-checking diagnostic
    image = image.resize((columns, rows), Image.Resampling.LANCZOS)
    pixels: Any = image.load()

    truecolor = colour_mode(mode) == "truecolor"
    lines: list[str] = []
    step = 2 if dense else 1
    for row in range(0, rows, step):
        cells: list[str] = []
        for column in range(columns):
            top = pixels[column, row]
            bottom = pixels[column, row + 1] if dense else top
            if truecolor:
                cells.append(
                    "\x1b[38;2;%d;%d;%dm\x1b[48;2;%d;%d;%dm%s"
                    % (*top, *bottom, UPPER_HALF if dense else SPACE)
                )
            else:
                cells.append(
                    "\x1b[38;5;%dm\x1b[48;5;%dm%s"
                    % (
                        _cube_index(top),
                        _cube_index(bottom),
                        UPPER_HALF if dense else SPACE,
                    )
                )
        lines.append("".join(cells) + RESET)
    return "\n".join(lines)


def terminal_width(requested: int | None = None, margin: int = 2) -> int:
    """The width to draw at: ``DEFAULT_SCALE`` of what fits, and never more than fits.

    A picture wider than the terminal does not shrink -- the terminal wraps every row, which shears
    the image into an unreadable diagonal. Measured: a 1980-pixel figure drawn at 110 columns into an
    80-column terminal was exactly that. ``requested`` is used as given, clamped to that same limit,
    so an explicit width can be anything that fits; it is not scaled.
    """
    columns = shutil.get_terminal_size(fallback=(110, 40)).columns
    limit = max(20, columns - margin)
    if requested is None:
        return max(20, round(limit * DEFAULT_SCALE))
    return max(20, min(int(requested), limit))


def image_protocol(requested: str | None = None) -> str:
    """``kitty``, ``iterm`` or ``blocks``.

    ``blocks`` is the ANSI fallback, and it is what a 108-column terminal gets: at that width a
    1980-pixel figure is sampled once per 18 pixels, which is a smear whatever the escape codes say.
    The graphics protocols send the PNG itself, so the terminal draws real pixels at whatever size it
    likes. Detected from the environment; ``--image-protocol`` overrides.
    """
    if requested in {"kitty", "iterm", "blocks"}:
        return str(requested)
    environment = os.environ
    term = environment.get("TERM", "")
    program = environment.get("TERM_PROGRAM", "").lower()
    # Ghostty, kitty, WezTerm and Rex all implement the Kitty graphics protocol; Ghostty (and Rex,
    # which shares its terminal core) do not implement iTerm2's OSC 1337 at all, so it must not be
    # sent that. Rex identifies itself as TERM_PROGRAM=rex and sets neither KITTY_WINDOW_ID nor
    # TERM=xterm-kitty, so without this branch it fell through to the ANSI half-block path and the
    # picture read as pixelated.
    if (
        environment.get("KITTY_WINDOW_ID")
        or "kitty" in term
        or program
        in {
            "ghostty",
            "wezterm",
            "rex",
        }
    ):
        return "kitty"
    if "rex" in term or environment.get("REX_CLIENT"):
        return "kitty"
    if environment.get("GHOSTTY_RESOURCES_DIR"):
        return "kitty"
    if program in {"iterm.app", "vscode", "hyper", "tabby"}:
        return "iterm"
    return "blocks"


def png_bytes(source: Path | str | Image.Image) -> bytes:
    """The PNG itself, whether the caller handed over a path or an open image."""
    if isinstance(source, Image.Image):
        buffer = io.BytesIO()
        source.save(buffer, format="PNG")
        return buffer.getvalue()
    return Path(source).read_bytes()


def kitty_payload(png: bytes, columns: int | None = None) -> str:
    """The Kitty graphics protocol: base64 PNG in 4 kB chunks, transmit and display.

    ``c=columns`` scales the image to that many cells (the aspect ratio follows, and the terminal
    draws from the full-resolution PNG, not from a cell-sized raster). ``q=2`` silences the
    terminal's reply so the image never leaves acknowledgement bytes in the log or the prompt.
    """
    encoded = base64.b64encode(png).decode("ascii")
    chunks = [encoded[index : index + 4096] for index in range(0, len(encoded), 4096)]
    parts = []
    for index, chunk in enumerate(chunks):
        fields = ["m=%d" % (1 if index < len(chunks) - 1 else 0)]
        if index == 0:
            fields = (
                ["a=T", "f=100"]
                + (["c=%d" % columns] if columns else [])
                + ["q=2"]
                + fields
            )
        parts.append("\x1b_G%s;%s\x1b\\" % (",".join(fields), chunk))
    return "".join(parts)


def iterm_payload(png: bytes, width_px: int | None = None) -> str:
    """The iTerm2 inline-image protocol, which iTerm2, WezTerm, Ghostty and VS Code all read."""
    options = "inline=1;preserveAspectRatio=1"
    if width_px:
        options += ";width=%dpx" % int(width_px)
    return "\x1b]1337;File=%s:%s\x07" % (options, base64.b64encode(png).decode("ascii"))


def _fit(columns: int, piece_w: float, piece_h: float, max_rows: int) -> int:
    """The widest width that keeps this piece within ``max_rows`` character rows.

    One cell is two image pixels tall, so ``columns`` cells need ``2 * columns * piece_h / piece_w``
    rows, and a picture taller than the window is a picture you have to scroll through.
    """
    if max_rows <= 0 or piece_h <= 0:
        return columns
    fits = int(max_rows * 2 * piece_w / piece_h)
    return max(20, min(columns, fits))


def render_panels(
    path: Path | str,
    width: int | None = None,
    panels: int = 1,
    overlap: float = 0.01,
    trim_top: float = 0.05,
    mode: str | None = None,
    max_rows: int = 20,
    glyph: str | None = None,
) -> list[str]:
    """Render a wide multi-panel figure one panel at a time, each ``width`` columns wide.

    ``panels=3`` on a 1x3 figure gives each panel the whole terminal width instead of a third of it,
    which is the difference between a thumbnail and something whose axes can be read. The 1 % overlap
    keeps the panel frame from being cut in half.
    """
    columns = terminal_width(width)
    if panels <= 1:
        piece_h = Image.open(Path(path)).size[1]
        piece_w = Image.open(Path(path)).size[0]
        return [render(path, _fit(columns, piece_w, piece_h, max_rows), mode, glyph)]
    image = Image.open(Path(path)).convert("RGB")
    source_w, source_h = image.size
    # The figure's suptitle spans the whole width, so cutting the figure into thirds chops it into
    # three fragments ("step 0 -- RANS-NS PINN: 4800 i", "flow:"). Dropping the top 5 % removes it and
    # keeps each panel's own title; the log line already states everything the suptitle said.
    if 0.0 < trim_top < 0.3:
        image = image.crop((0, int(round(source_h * trim_top)), source_w, source_h))
        source_h = image.size[1]
    step = source_w / panels
    margin = max(1, int(round(step * overlap)))
    columns = _fit(columns, step, source_h, max_rows)
    pieces: list[str] = []
    for index in range(panels):
        left = max(0, int(round(index * step)) - margin)
        right = min(source_w, int(round((index + 1) * step)) + margin)
        pieces.append(
            render(image.crop((left, 0, right, source_h)), columns, mode, glyph)
        )
    return pieces


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="PNG to draw")
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="terminal columns (default: 60 % of what the terminal fits)",
    )
    parser.add_argument(
        "--panels",
        type=int,
        default=1,
        help="split a wide figure into N panels, each drawn at full width",
    )
    parser.add_argument(
        "--mode",
        default=None,
        choices=("truecolor", "256"),
        help="colour mode (default: from COLORTERM, else 256)",
    )
    parser.add_argument(
        "--glyph",
        default="half",
        choices=("half", "space"),
        help="half: two pixels per cell with U+2580; space: one pixel, background only",
    )
    parser.add_argument(
        "--image-protocol",
        default="auto",
        choices=("auto", "kitty", "iterm", "blocks"),
        help="graphics protocol (default: detected from the environment)",
    )
    arguments = parser.parse_args(argv)
    if not arguments.path.exists():
        parser.error(f"no such file: {arguments.path}")
    protocol = image_protocol(arguments.image_protocol)
    if protocol == "kitty":
        print(
            kitty_payload(
                png_bytes(arguments.path), columns=terminal_width(arguments.width)
            )
        )
        return 0
    if protocol == "iterm":
        print(
            iterm_payload(
                png_bytes(arguments.path), width_px=terminal_width(arguments.width) * 9
            )
        )
        return 0
    for index, piece in enumerate(
        render_panels(
            arguments.path,
            arguments.width,
            arguments.panels,
            mode=arguments.mode,
            glyph=arguments.glyph,
        )
    ):
        if arguments.panels > 1:
            print("panel %d/%d" % (index + 1, arguments.panels))
        print(piece)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
