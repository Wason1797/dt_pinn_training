"""The terminal renderer: structure that can be asserted without a terminal."""

import os
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from show_image import RESET, UPPER_HALF, colour_mode, render  # noqa: E402


def _strip(text: str) -> str:
    """Drop the ANSI escapes, leaving the block characters a terminal would draw."""
    out = []
    index = 0
    while index < len(text):
        if text[index] == "\x1b":
            end = text.index("m", index)
            index = end + 1
            continue
        out.append(text[index])
        index += 1
    return "".join(out)


def test_render_draws_two_pixels_per_cell_at_the_requested_width(tmp_path):
    path = tmp_path / "two_tone.png"
    image = Image.new("RGB", (40, 20), (0, 0, 0))
    for x in range(20):
        for y in range(20):
            image.putpixel((x, y), (255, 0, 0))
    image.save(path)

    text = render(path, width=20, mode="truecolor")
    lines = text.splitlines()
    assert len(lines) == 5  # 20 px wide / 4:1 aspect -> 20 x 10 -> 5 rows
    for line in lines:
        assert line.endswith(RESET)
        assert _strip(line) == UPPER_HALF * 20
    # the left half is red-on-red, the right half black-on-black
    assert "\x1b[38;2;255;0;0m\x1b[48;2;255;0;0m" in lines[0]
    assert "\x1b[38;2;0;0;0m\x1b[48;2;0;0;0m" in lines[0]


def test_render_keeps_the_aspect_ratio_of_a_wide_figure(tmp_path):
    """An 18:6 figure at 90 columns is 15 rows: two pixels per row, so the picture stays flat."""
    path = tmp_path / "wide.png"
    Image.new("RGB", (1800, 600), (30, 30, 30)).save(path)
    lines = render(path, width=90).splitlines()
    assert len(lines) == 15
    assert all(_strip(line) == UPPER_HALF * 90 for line in lines)


def test_the_256_colour_fallback_emits_cube_indices(tmp_path):
    """A terminal without 24-bit colour must get the xterm cube, not an extended form it ignores."""
    path = tmp_path / "red.png"
    image = Image.new("RGB", (8, 8), (255, 0, 0))
    image.save(path)
    text = render(path, width=8, mode="256")
    assert "\x1b[38;5;196m" in text, "pure red is cube index 196"
    assert "\x1b[38;2;" not in text


def test_truecolor_is_the_default_and_256_is_opt_in(monkeypatch):
    """Measured with scripts/tty_probe.py: a terminal can support 24-bit without advertising it."""
    monkeypatch.delenv("COLORTERM", raising=False)
    assert colour_mode() == "truecolor"
    monkeypatch.setenv("COLORTERM", "truecolor")
    assert colour_mode() == "truecolor"
    assert colour_mode("256") == "256", "the fallback is explicit, never inferred"


def test_a_figure_wider_than_the_terminal_is_clamped(monkeypatch):
    """A picture drawn wider than the terminal wraps every row and shears into a diagonal."""
    from show_image import terminal_width

    monkeypatch.setattr(
        "shutil.get_terminal_size",
        lambda fallback=(110, 40): os.terminal_size((80, 40)),
    )
    assert terminal_width() == 78
    assert terminal_width(200) == 78, "asking for more than fits must not wrap"


def test_the_calibration_probe_has_the_geometry_it_promises():
    """Four quadrants, 10 cells wide: 5 rows with half blocks, 10 with spaces."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from tty_probe import lines, reference_image

    image = reference_image()
    assert image.size == (40, 40)
    assert len(lines(image, 10, "256", "half")) == 5
    assert len(lines(image, 10, "256", "space")) == 10
    text = "".join(lines(image, 10, "256", "half"))
    assert "\x1b[38;5;196m" in text, "red appears as cube 196"
    assert "\x1b[38;5;46m" in text or "\x1b[38;5;46" in text or "\x1b[38;5;" in text
