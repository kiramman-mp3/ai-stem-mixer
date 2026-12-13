"""Pruebas unitarias para el Módulo 2 (`src/separator.py`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.db import DatabaseManager, TrackMetadata
from src.separator import (
    StemSeparator,
    normalize_stems_jointly,
    peak_normalize_audio,
    select_compute_device,
    stems_exist_on_disk,
)


def _insert_track(db: DatabaseManager, audio_path: Path, file_hash: str) -> TrackMetadata:
    track = TrackMetadata(
        file_hash=file_hash,
        file_path=str(audio_path),
        file_name=audio_path.name,
        file_size_bytes=audio_path.stat().st_size,
        duration_sec=10.0,
        sample_rate=44100,
        bpm=125.0,
        beat_grid=[0.0, 0.48],
        downbeat_grid=[0.0],
        rms_energy=0.2,
        key_musical="A minor",
        camelot_code="8A",
        intro_start_sec=0.0,
        intro_end_sec=4.0,
        outro_start_sec=6.0,
        outro_end_sec=10.0,
        vocal_ratio_intro=0.1,
        vocal_ratio_outro=0.1,
    )
    db.upsert_track(track)
    saved = db.get_track_by_hash(file_hash)
    assert saved is not None
    return saved


class TestSeparator(unittest.TestCase):
    def test_select_compute_device_override(self) -> None:
        self.assertEqual(select_compute_device("cpu"), "cpu")
        self.assertEqual(select_compute_device("cuda"), "cuda")

    def test_peak_normalize_audio(self) -> None:
        audio = np.array([[0.25, -0.5], [0.1, -0.2]], dtype=np.float32)
        norm = peak_normalize_audio(audio, target_peak_db=-1.0)
        expected_peak = float(10.0 ** (-1.0 / 20.0))
        self.assertAlmostEqual(float(np.max(np.abs(norm))), expected_peak, places=5)

        silence = np.zeros((2, 100), dtype=np.float32)
        self.assertTrue(np.allclose(peak_normalize_audio(silence), 0.0))

    def test_normalize_stems_jointly_preserves_ratio(self) -> None:
        raw = {
            "vocals": np.ones((2, 64), dtype=np.float32) * 0.4,
            "drums": np.ones((2, 64), dtype=np.float32) * 0.8,
            "bass": np.ones((2, 64), dtype=np.float32) * 0.2,
            "other": np.ones((2, 64), dtype=np.float32) * 0.1,
        }
        norm = normalize_stems_jointly(raw, target_peak_db=-1.0)
        # El ratio entre drums y bass (4:1) debe mantenerse intacto
        ratio = float(np.max(np.abs(norm["drums"])) / np.max(np.abs(norm["bass"])))
        self.assertAlmostEqual(ratio, 4.0, places=4)

    def test_separate_track_and_cache_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = DatabaseManager(root / "test.db")
            cache_dir = root / "stems_cache"

            audio_file = root / "song.wav"
            audio_file.write_bytes(b"fake-wav-data")
            track = _insert_track(db, audio_file, "hash_song_1")

            separator = StemSeparator(db=db, cache_dir=cache_dir, device="cpu")
            fake_stems = {
                "vocals": np.ones((2, 100), dtype=np.float32) * 0.4,
                "drums": np.ones((2, 100), dtype=np.float32) * 0.8,
                "bass": np.ones((2, 100), dtype=np.float32) * 0.6,
                "other": np.ones((2, 100), dtype=np.float32) * 0.3,
            }

            def fake_write(path: Path, stem_audio: np.ndarray, sample_rate: int) -> None:
                path.write_bytes(b"RIFF-MOCK")

            with (
                patch.object(
                    separator,
                    "_run_demucs_inference",
                    return_value=(fake_stems, 44100),
                ) as mock_infer,
                patch.object(separator, "_write_stem_wav", side_effect=fake_write),
            ):
                record = separator.separate_track(track)
                self.assertTrue(stems_exist_on_disk(record))
                self.assertEqual(mock_infer.call_count, 1)

                # Segunda llamada en batch debe omitir el archivo ya cacheado
                summary = separator.process_pending_tracks()
                self.assertEqual(summary.total_tracks, 1)
                self.assertEqual(summary.separated, 0)
                self.assertEqual(summary.skipped_cached, 1)
                self.assertEqual(summary.failed, 0)
                self.assertEqual(mock_infer.call_count, 1)


if __name__ == "__main__":
    unittest.main()
