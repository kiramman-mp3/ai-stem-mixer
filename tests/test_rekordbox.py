"""Pruebas de la exportación a Rekordbox XML."""

from __future__ import annotations

import io
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from pathlib import Path

from src.db import DatabaseManager, TrackMetadata
from src.main import main
from src.rekordbox import (
    build_rekordbox_xml,
    file_location,
    rekordbox_tonality,
    split_artist_title,
)


def _track(i: int, name: str, root: Path, key: str = "A minor") -> TrackMetadata:
    return TrackMetadata(
        file_hash=f"h{i}",
        file_path=str(root / name),
        file_name=name,
        file_size_bytes=1234,
        duration_sec=200.0,
        sample_rate=44100,
        bpm=101.0 + i,
        beat_grid=[0.125, 0.72],
        downbeat_grid=[0.125],
        rms_energy=0.1,
        key_musical=key,
        camelot_code="8A",
        intro_start_sec=0.125,
        intro_end_sec=19.1,
        outro_start_sec=170.0,
        outro_end_sec=200.0,
        vocal_ratio_intro=0.1,
        vocal_ratio_outro=0.1,
    )


class TestRekordbox(unittest.TestCase):
    def test_helpers(self) -> None:
        self.assertEqual(rekordbox_tonality("A minor"), "Am")
        self.assertEqual(rekordbox_tonality("F# major"), "F#")
        self.assertEqual(split_artist_title("Kendrick Lamar - Not Like Us.flac"),
                         ("Kendrick Lamar", "Not Like Us"))
        self.assertEqual(split_artist_title("solo.wav"), ("", "solo"))
        loc = file_location(str(Path.cwd() / "mi canción.flac"))
        self.assertTrue(loc.startswith("file://localhost/"))
        self.assertIn("mi%20canci%C3%B3n.flac", loc)

    def test_collection_cues_and_playlist_order(self) -> None:
        root = Path.cwd()
        a = _track(1, "Artista A - Uno.flac", root)
        b = _track(2, "Artista B - Dos.mp3", root, key="C major")
        tree = build_rekordbox_xml([a, b], playlist_order=[b, a])
        doc = tree.getroot()
        tracks = doc.findall("./COLLECTION/TRACK")
        self.assertEqual(doc.find("COLLECTION").get("Entries"), "2")  # type: ignore[union-attr]
        first = tracks[0]
        self.assertEqual(first.get("Name"), "Uno")
        self.assertEqual(first.get("Artist"), "Artista A")
        self.assertEqual(first.get("AverageBpm"), "102.00")
        self.assertEqual(first.get("Tonality"), "Am")
        self.assertEqual(tracks[1].get("Kind"), "MP3 File")
        tempo = first.find("TEMPO")
        assert tempo is not None
        self.assertEqual(tempo.get("Inizio"), "0.125")
        cues = first.findall("POSITION_MARK")
        self.assertEqual([c.get("Num") for c in cues], ["0", "1", "2", "3"])
        self.assertEqual(cues[1].get("Start"), "19.100")
        order = [t.get("Key") for t in doc.findall("./PLAYLISTS/NODE/NODE/TRACK")]
        self.assertEqual(order, ["2", "1"])

    def test_grid_starts_at_first_downbeat(self) -> None:
        import dataclasses

        # El primer beat es una anacrusa: la rejilla debe anclarse en el 1 del compás.
        track = dataclasses.replace(
            _track(1, "A - Uno.flac", Path.cwd()),
            beat_grid=[0.1, 0.6, 1.1], downbeat_grid=[0.6],
        )
        tempo = build_rekordbox_xml([track]).getroot().find("./COLLECTION/TRACK/TEMPO")
        assert tempo is not None
        self.assertEqual((tempo.get("Inizio"), tempo.get("Battito")), ("0.600", "1"))

    def test_export_command_writes_valid_xml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = DatabaseManager(root / "lib.db")
            db.upsert_track(_track(1, "X - Uno.wav", root))
            db.upsert_track(_track(2, "Y - Dos.wav", root))
            out = root / "rekordbox.xml"
            with redirect_stdout(io.StringIO()):
                rc = main(["--db", str(root / "lib.db"), "export-rekordbox", str(out)])
            self.assertEqual(rc, 0)
            self.assertTrue(out.read_text(encoding="utf-8").startswith("<?xml"))
            parsed = ET.parse(out).getroot()
            self.assertEqual(len(parsed.findall("./COLLECTION/TRACK")), 2)


if __name__ == "__main__":
    unittest.main()
