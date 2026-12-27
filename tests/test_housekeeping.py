"""Pruebas para la limpieza de previsualizaciones y stems huérfanos."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.db import DatabaseManager, TrackMetadata
from src.housekeeping import (
    CleanupTarget,
    clear_preview_dir,
    find_cleanup_targets,
    remove_targets,
)
from src.main import main


def _seed(db: DatabaseManager, file_hash: str) -> None:
    db.upsert_track(
        TrackMetadata(
            file_hash=file_hash,
            file_path=f"/music/{file_hash}.wav",
            file_name=f"{file_hash}.wav",
            file_size_bytes=1,
            duration_sec=10.0,
            sample_rate=44100,
            bpm=120.0,
            beat_grid=[],
            downbeat_grid=[],
            rms_energy=0.1,
            key_musical="A minor",
            camelot_code="8A",
            intro_start_sec=0.0,
            intro_end_sec=1.0,
            outro_start_sec=9.0,
            outro_end_sec=10.0,
            vocal_ratio_intro=0.1,
            vocal_ratio_outro=0.1,
        )
    )


class TestHousekeeping(unittest.TestCase):
    def _layout(self, root: Path) -> tuple[DatabaseManager, Path, Path, Path]:
        data = root / "data"
        stems = data / "stems_cache"
        previews = root / "previews"
        for d in (stems / "known", stems / "orphan", previews):
            d.mkdir(parents=True)
        (stems / "known" / "bass.wav").write_bytes(b"k" * 10)
        (stems / "orphan" / "bass.wav").write_bytes(b"o" * 20)
        (data / "live_preview.wav").write_bytes(b"p" * 30)
        (previews / "transition_preview.wav").write_bytes(b"t" * 5)
        db = DatabaseManager(data / "library.db")
        _seed(db, "known")
        return db, data, stems, previews

    def test_finds_only_regenerable_files_and_removes_them(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db, data, stems, previews = self._layout(Path(tmp))
            targets = find_cleanup_targets(db, data, stems, preview_dir=previews)
            names = sorted(t.path.name for t in targets)
            self.assertEqual(names, ["live_preview.wav", "orphan", "transition_preview.wav"])

            freed, skipped = remove_targets(targets)
            self.assertEqual(freed, 55)
            self.assertEqual(skipped, [])
            self.assertTrue((stems / "known" / "bass.wav").is_file())
            self.assertTrue((data / "library.db").is_file())
            self.assertFalse((stems / "orphan").exists())

    def test_clear_preview_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            previews = Path(tmp) / "p"
            previews.mkdir()
            (previews / "a.wav").write_bytes(b"x")
            clear_preview_dir(previews)
            self.assertEqual(list(previews.iterdir()), [])
            clear_preview_dir(Path(tmp) / "missing")  # no falla si no existe

    def test_clean_command_dry_run_keeps_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db, data, stems, previews = self._layout(Path(tmp))
            # Nunca tocar la carpeta temporal real del usuario
            isolate = patch("src.housekeeping.PREVIEW_DIR", previews)
            isolate.start()
            self.addCleanup(isolate.stop)
            args = ["--db", str(data / "library.db"), "--cache-dir", str(stems), "clean"]
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(main([*args, "--dry-run"]), 0)
            self.assertIn("orphan", out.getvalue())
            self.assertTrue((stems / "orphan").exists())

            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 0)
            self.assertFalse((stems / "orphan").exists())
            self.assertFalse((data / "live_preview.wav").exists())
            self.assertEqual(list(previews.iterdir()), [])

    def test_file_in_use_is_skipped_not_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "busy.wav"
            path.write_bytes(b"x" * 10)
            target = CleanupTarget(path, "prueba", 10)
            with patch.object(Path, "unlink", side_effect=PermissionError("en uso")):
                freed, skipped = remove_targets([target])
            self.assertEqual((freed, skipped), (0, [path]))


if __name__ == "__main__":
    unittest.main()
