"""The terminal renderer: structure that can be asserted without a terminal."""

import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from show_image import RESET, UPPER_HALF, render  # noqa: E402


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

    text = render(path, width=20)
    lines = text.splitlines()
    assert len(lines) == 5                       # 20 px wide / 4:1 aspect -> 20 x 10 -> 5 rows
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
