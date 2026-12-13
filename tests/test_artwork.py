"""Pruebas unitarias para la extracción de portadas (`src/artwork.py`)."""

from __future__ import annotations

import io
import struct
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.artwork import extract_cover_art_bytes, load_cover_image


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (255, 80, 120)).save(buf, format="PNG")
    return buf.getvalue()


class TestArtwork(unittest.TestCase):
    def test_extract_flac_embedded_cover(self) -> None:
        png_bytes = _make_png_bytes()
        mime = b"image/png"
        desc = b""
        payload = (
            struct.pack(">I", 3)
            + struct.pack(">I", len(mime))
            + mime
            + struct.pack(">I", len(desc))
            + desc
            + struct.pack(">IIII", 16, 16, 24, 0)
            + struct.pack(">I", len(png_bytes))
            + png_bytes
        )
        block_header = bytes([0x80 | 6]) + len(payload).to_bytes(3, "big")

        with tempfile.TemporaryDirectory() as tmp:
            flac_path = Path(tmp) / "cover.flac"
            flac_path.write_bytes(b"fLaC" + block_header + payload)

            extracted = extract_cover_art_bytes(flac_path)
            self.assertEqual(extracted, png_bytes)

            img = load_cover_image(flac_path, size=64)
            self.assertEqual(img.size, (64, 64))

    def test_fallback_placeholder_when_no_cover(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "no_cover.wav"
            wav_path.write_bytes(b"RIFF")
            self.assertIsNone(extract_cover_art_bytes(wav_path))

            img = load_cover_image(wav_path, size=100, title="Test Track")
            self.assertEqual(img.size, (100, 100))


if __name__ == "__main__":
    unittest.main()
