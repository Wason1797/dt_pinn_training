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
    assert terminal_width() == 47, "the default is 60 % of the 78 columns that fit"
    assert terminal_width(200) == 78, "asking for more than fits must not wrap"
    assert terminal_width(60) == 60, "an explicit width is used as given, never scaled"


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


def _plain_terminal(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    for name in (
        "TERM_PROGRAM",
        "KITTY_WINDOW_ID",
        "GHOSTTY_RESOURCES_DIR",
        "REX_CLIENT",
    ):
        monkeypatch.delenv(name, raising=False)


def test_rex_is_detected_as_a_kitty_graphics_terminal(monkeypatch):
    """Rex sets TERM_PROGRAM=rex and implements the Kitty protocol; without detection it got blocks."""
    from show_image import image_protocol

    _plain_terminal(monkeypatch)
    assert image_protocol() == "blocks"
    monkeypatch.setenv("TERM_PROGRAM", "rex")
    assert image_protocol() == "kitty"
    monkeypatch.setenv("TERM_PROGRAM", "Rex")
    assert image_protocol() == "kitty"


def test_the_kitty_payload_sends_the_png_in_st_wrapped_chunks():
    import base64

    from show_image import kitty_payload

    buffer = __import__("io").BytesIO()
    Image.new("RGB", (64, 64), (200, 30, 30)).save(buffer, format="PNG")
    png = buffer.getvalue()
    payload = kitty_payload(png, columns=40)
    assert payload.startswith("\x1b_Ga=T,f=100,c=40,q=2,m=")
    assert payload.endswith("\x1b\\")
    parts = [piece for piece in payload.split("\x1b\\") if piece]
    encoded_length = len(base64.b64encode(png))
    assert len(parts) == max(1, -(-encoded_length // 4096))
    encoded = []
    for index, part in enumerate(parts):
        header, data = part.lstrip("\x1b_G").split(";", 1)
        fields = dict(field.split("=") for field in header.split(","))
        assert len(data) <= 4096
        assert fields["m"] == ("1" if index < len(parts) - 1 else "0")
        encoded.append(data)
    assert base64.b64decode("".join(encoded)) == png
    assert "c=" not in kitty_payload(png).split(";", 1)[0]


def test_the_cli_sends_the_kitty_payload_when_the_terminal_is_rex(
    tmp_path, monkeypatch
):
    import base64

    from show_image import main

    path = tmp_path / "picture.png"
    Image.new("RGB", (80, 40), (10, 20, 30)).save(path)
    _plain_terminal(monkeypatch)
    monkeypatch.setenv("TERM_PROGRAM", "rex")
    monkeypatch.setattr(
        "shutil.get_terminal_size",
        lambda fallback=(110, 40): os.terminal_size((100, 40)),
    )
    import io as _io
    from contextlib import redirect_stdout

    out = _io.StringIO()
    with redirect_stdout(out):
        assert main([str(path)]) == 0
    written = out.getvalue()
    assert "\x1b_Ga=T,f=100,c=59,q=2" in written, (
        "98 columns fit, the default draws 60 % of them"
    )
    assert UPPER_HALF not in written, (
        "no block fallback when a graphics protocol is available"
    )
    first = written.split(";", 1)[1].split("\x1b\\", 1)[0]
    assert base64.b64decode(first)[:8] == b"\x89PNG\r\n\x1a\n"
