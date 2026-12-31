"""Pruebas de la exportación a Serato (etiquetas en copias, originales intactos)."""

from __future__ import annotations

import base64
import hashlib
import io
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import soundfile as sf

from src.db import DatabaseManager, TrackMetadata
from src.main import main
from src.serato import (
    _safe_name,
    encode_beatgrid,
    encode_markers2,
    export_serato_copies,
    flac_field,
)

# Carga decodificada de ejemplo de la documentación de serato-tags (sin cues)
DOC_EMPTY_PAYLOAD = bytes.fromhex(
    "0101434f4c4f52000000000400ffffff42504d4c4f434b00000000010000"
)


def _b64decode(text: bytes) -> bytes:
    text = text.replace(b"\n", b"")
    text += b"A==" if len(text) % 4 == 1 else b"=" * (-len(text) % 4)
    return base64.b64decode(text)


def _markers2_payload(value: bytes) -> bytes:
    assert value[:2] == b"\x01\x01"
    return _b64decode(value[2:].split(b"\x00", 1)[0])


def _parse_entries(payload: bytes) -> list[tuple[bytes, bytes]]:
    entries, pos = [], 2
    while pos < len(payload) and payload[pos] != 0:
        end = payload.index(b"\x00", pos)
        name = payload[pos:end]
        (size,) = struct.unpack(">I", payload[end + 1:end + 5])
        entries.append((name, payload[end + 5:end + 5 + size]))
        pos = end + 5 + size
    return entries


def _track(path: Path) -> TrackMetadata:
    return TrackMetadata(
        file_hash="h1",
        file_path=str(path),
        file_name=path.name,
        file_size_bytes=path.stat().st_size,
        duration_sec=4.0,
        sample_rate=8000,
        bpm=120.0,
        beat_grid=[0.25, 0.75],
        downbeat_grid=[0.25],
        rms_energy=0.1,
        key_musical="A minor",
        camelot_code="8A",
        intro_start_sec=0.25,
        intro_end_sec=1.0,
        outro_start_sec=3.0,
        outro_end_sec=4.0,
        vocal_ratio_intro=0.0,
        vocal_ratio_outro=0.0,
    )


class TestSerato(unittest.TestCase):
    def test_markers2_matches_documented_layout(self) -> None:
        value = encode_markers2([])
        self.assertEqual(len(value), 470)
        self.assertEqual(_markers2_payload(value), DOC_EMPTY_PAYLOAD)

        value = encode_markers2([(1, 19.1, (0xCC, 0, 0), "Mix in")])
        cues = [data for name, data in _parse_entries(_markers2_payload(value)) if name == b"CUE"]
        self.assertEqual(len(cues), 1)
        _, index, ms, _, color, _ = struct.unpack(">BBIB3s2s", cues[0][:12])
        self.assertEqual((index, ms, color), (1, 19100, b"\xcc\x00\x00"))
        self.assertEqual(cues[0][12:], b"Mix in\x00")

    def test_beatgrid_and_flac_wrapper(self) -> None:
        grid = encode_beatgrid(0.305, 115.0)
        self.assertEqual(len(grid), 15)
        self.assertEqual(grid[:6], b"\x01\x00\x00\x00\x00\x01")
        self.assertEqual(struct.unpack(">f", grid[10:14])[0], 115.0)
        field = flac_field("Serato BeatGrid", grid)
        self.assertNotIn("=", field)
        self.assertTrue(all(len(line) <= 72 for line in field.split("\n")))
        raw = _b64decode(field.encode())
        self.assertEqual(raw, b"application/octet-stream\x00\x00Serato BeatGrid\x00" + grid)

    def test_numbering_width_follows_set_size(self) -> None:
        self.assertEqual(_safe_name(3, "a.mp3", 12), "03 - a.mp3")
        self.assertEqual(_safe_name(3, "a.mp3", 150), "003 - a.mp3")
        names = [_safe_name(i, "x.mp3", 120) for i in range(1, 121)]
        self.assertEqual(sorted(names), names)  # orden alfabético = orden del set
        self.assertEqual(_safe_name(7, 'a:b?.mp3', 5), "07 - a_b_.mp3")

    def test_export_tags_copies_and_leaves_original_untouched(self) -> None:
        from mutagen.flac import FLAC

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "Artista - Tema.flac"
            sf.write(str(original), np.zeros(8000 * 4, dtype=np.float32), 8000)
            digest = hashlib.sha256(original.read_bytes()).hexdigest()

            written, warnings = export_serato_copies([_track(original)], root / "serato")
            self.assertEqual(warnings, [])
            self.assertEqual([p.name for p in written], ["01 - Artista - Tema.flac"])
            self.assertEqual(hashlib.sha256(original.read_bytes()).hexdigest(), digest)
            self.assertNotIn("SERATO_MARKERS_V2", FLAC(str(original)))

            tags = FLAC(str(written[0]))
            raw = _b64decode(tags["SERATO_MARKERS_V2"][0].encode())
            prefix = b"application/octet-stream\x00\x00Serato Markers2\x00"
            self.assertTrue(raw.startswith(prefix))
            names = [n for n, _ in _parse_entries(_markers2_payload(raw[len(prefix):]))]
            self.assertEqual(names.count(b"CUE"), 4)
            self.assertIn("SERATO_BEATGRID", tags)

    def test_export_never_overwrites_a_library_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "x.flac"
            # Otra canción de la biblioteca se llama justo como la copia de `first`
            clash = root / "01 - x.flac"
            for path in (first, clash):
                sf.write(str(path), np.zeros(8000 * 4, dtype=np.float32), 8000)
            digest = hashlib.sha256(clash.read_bytes()).hexdigest()
            written, warnings = export_serato_copies([_track(first), _track(clash)], root)
            self.assertNotIn(clash, written)
            self.assertEqual(len(warnings), 1)
            self.assertEqual(hashlib.sha256(clash.read_bytes()).hexdigest(), digest)

    def test_export_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "A - B.flac"
            sf.write(str(audio), np.zeros(8000 * 4, dtype=np.float32), 8000)
            db = DatabaseManager(root / "lib.db")
            db.upsert_track(_track(audio))
            with redirect_stdout(io.StringIO()):
                rc = main(["--db", str(root / "lib.db"), "export-serato", str(root / "out")])
            self.assertEqual(rc, 0)
            self.assertTrue((root / "out" / "01 - A - B.flac").is_file())


if __name__ == "__main__":
    unittest.main()
