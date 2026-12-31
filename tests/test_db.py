"""Pruebas unitarias para la capa de persistencia SQLite (`src/db.py`)."""

from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path

from src.db import DatabaseManager, StemCacheRecord, TrackMetadata


def _sample_track(file_hash: str = "abc123", file_path: str = "/music/song.wav") -> TrackMetadata:
    return TrackMetadata(
        file_hash=file_hash,
        file_path=file_path,
        file_name=Path(file_path).name,
        file_size_bytes=1024,
        duration_sec=180.0,
        sample_rate=44100,
        bpm=124.0,
        beat_grid=[0.0, 0.4839, 0.9677],
        downbeat_grid=[0.0, 1.9355],
        rms_energy=0.18,
        key_musical="A minor",
        camelot_code="8A",
        intro_start_sec=0.0,
        intro_end_sec=30.96,
        outro_start_sec=149.04,
        outro_end_sec=180.0,
        vocal_ratio_intro=0.12,
        vocal_ratio_outro=0.25,
    )


class TestDatabaseManager(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(Path(self._tmp.name) / "test.db")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_upsert_and_fetch_track(self) -> None:
        track = _sample_track()
        track_id = self.db.upsert_track(track)
        self.assertGreater(track_id, 0)

        fetched = self.db.get_track_by_hash("abc123")
        self.assertIsNotNone(fetched)
        assert fetched is not None
        self.assertEqual(fetched.camelot_code, "8A")
        self.assertEqual(fetched.beat_grid, [0.0, 0.4839, 0.9677])

        by_path = self.db.get_track_by_path("/music/song.wav")
        self.assertIsNotNone(by_path)
        assert by_path is not None
        self.assertEqual(by_path.id, track_id)

    def test_upsert_stems_and_pending_query(self) -> None:
        t1_id = self.db.upsert_track(_sample_track("hash1", "/music/a.wav"))
        self.db.upsert_track(_sample_track("hash2", "/music/b.wav"))

        pending = self.db.list_tracks_without_stems("htdemucs")
        self.assertEqual(len(pending), 2)

        stem_rec = StemCacheRecord(
            track_id=t1_id,
            file_hash="hash1",
            model_name="htdemucs",
            cache_dir="/cache/hash1",
            vocals_path="/cache/hash1/vocals.wav",
            drums_path="/cache/hash1/drums.wav",
            bass_path="/cache/hash1/bass.wav",
            other_path="/cache/hash1/other.wav",
            sample_rate=44100,
            normalized_peak_db=-1.0,
        )
        stem_id = self.db.upsert_stems_cache(stem_rec)
        self.assertGreater(stem_id, 0)

        pending_after = self.db.list_tracks_without_stems("htdemucs")
        self.assertEqual(len(pending_after), 1)
        self.assertEqual(pending_after[0].file_hash, "hash2")

        fetched_stem = self.db.get_stems_by_hash("hash1")
        self.assertIsNotNone(fetched_stem)
        assert fetched_stem is not None
        self.assertEqual(fetched_stem.model_name, "htdemucs")
        self.assertIsNone(fetched_stem.stem_gains)

        gains = {"vocals": 1.2, "drums": 1.4, "bass": 0.7, "other": 1.0}
        self.db.update_stem_gains("hash1", gains)
        refetched = self.db.get_stems_by_hash("hash1")
        assert refetched is not None
        self.assertEqual(refetched.stem_gains, gains)

    def _stems_for(self, track_id: int, file_hash: str) -> None:
        self.db.upsert_stems_cache(
            StemCacheRecord(
                track_id=track_id,
                file_hash=file_hash,
                model_name="htdemucs",
                cache_dir=f"/cache/{file_hash}",
                vocals_path=f"/cache/{file_hash}/vocals.wav",
                drums_path=f"/cache/{file_hash}/drums.wav",
                bass_path=f"/cache/{file_hash}/bass.wav",
                other_path=f"/cache/{file_hash}/other.wav",
                sample_rate=44100,
                normalized_peak_db=-1.0,
            )
        )

    def test_changed_file_at_same_path_keeps_id_and_drops_old_stems(self) -> None:
        # Editar las etiquetas cambia el hash pero no la ruta.
        old_id = self.db.upsert_track(_sample_track("old", "/music/song.wav"))
        self._stems_for(old_id, "old")

        retagged = dataclasses.replace(_sample_track("new", "/music/song.wav"), bpm=128.0)
        new_id = self.db.upsert_track(retagged)

        self.assertEqual(new_id, old_id)
        self.assertEqual(len(self.db.list_tracks()), 1)
        self.assertIsNone(self.db.get_track_by_hash("old"))
        fetched = self.db.get_track_by_hash("new")
        assert fetched is not None
        self.assertEqual(fetched.bpm, 128.0)
        # Los stems eran del contenido anterior: hay que volver a separar.
        self.assertIsNone(self.db.get_stems_by_hash("old"))
        self.assertEqual(len(self.db.list_tracks_without_stems()), 1)
        self._stems_for(new_id, "new")
        self.assertIsNotNone(self.db.get_stems_by_hash("new"))

    def test_changed_file_matching_another_track_replaces_stale_row(self) -> None:
        # El archivo de a.wav pasa a ser idéntico al de b.wav.
        a_id = self.db.upsert_track(_sample_track("hash_a", "/music/a.wav"))
        b_id = self.db.upsert_track(_sample_track("hash_b", "/music/b.wav"))
        self._stems_for(a_id, "hash_a")
        self._stems_for(b_id, "hash_b")

        result_id = self.db.upsert_track(_sample_track("hash_b", "/music/a.wav"))

        self.assertEqual(result_id, b_id)
        self.assertEqual(len(self.db.list_tracks()), 1)
        self.assertIsNone(self.db.get_track_by_hash("hash_a"))
        self.assertIsNone(self.db.get_track_by_path("/music/b.wav"))
        moved = self.db.get_track_by_path("/music/a.wav")
        assert moved is not None
        self.assertEqual(moved.file_hash, "hash_b")
        self.assertIsNone(self.db.get_stems_by_hash("hash_a"))
        kept = self.db.get_stems_by_hash("hash_b")
        assert kept is not None
        self.assertEqual(kept.track_id, b_id)

    def test_reseparation_discards_gains_fitted_to_old_stems(self) -> None:
        track_id = self.db.upsert_track(_sample_track("h", "/music/song.wav"))
        self._stems_for(track_id, "h")
        self.db.update_stem_gains("h", {"vocals": 1.3, "drums": 0.9, "bass": 1.1, "other": 1.0})

        # Volver a separar (con --force o con otro modelo) escribe stems nuevos.
        self._stems_for(track_id, "h")

        refetched = self.db.get_stems_by_hash("h")
        assert refetched is not None
        self.assertIsNone(refetched.stem_gains)

    def test_same_hash_reupsert_or_move_keeps_id_and_stems(self) -> None:
        track_id = self.db.upsert_track(_sample_track("h", "/music/song.wav"))
        self._stems_for(track_id, "h")

        # Mismo archivo re-analizado (p. ej. set-bpm).
        same = dataclasses.replace(_sample_track("h", "/music/song.wav"), bpm=100.0)
        self.assertEqual(self.db.upsert_track(same), track_id)
        self.assertIsNotNone(self.db.get_stems_by_hash("h"))

        # Mismo archivo movido a otra carpeta.
        self.assertEqual(self.db.upsert_track(_sample_track("h", "/other/song.wav")), track_id)
        self.assertIsNotNone(self.db.get_stems_by_hash("h"))
        self.assertIsNone(self.db.get_track_by_path("/music/song.wav"))

    def test_migrates_v1_schema_without_analysis_version(self) -> None:
        import sqlite3

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.db"
            db = DatabaseManager(path)
            db.upsert_track(_sample_track())
            conn = sqlite3.connect(path)  # esquema anterior: sin la columna
            conn.execute("ALTER TABLE tracks DROP COLUMN analysis_version;")
            conn.execute("ALTER TABLE tracks DROP COLUMN key_source;")
            conn.commit()
            conn.close()
            migrated = DatabaseManager(path)
            (track,) = migrated.list_tracks()
            self.assertEqual((track.analysis_version, track.key_source), (1, "auto"))
            migrated.upsert_track(dataclasses.replace(track, analysis_version=2))
            self.assertEqual(migrated.list_tracks()[0].analysis_version, 2)


if __name__ == "__main__":
    unittest.main()
