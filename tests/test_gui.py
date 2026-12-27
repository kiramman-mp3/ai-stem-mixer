"""Pruebas unitarias para helpers de la interfaz gráfica (`src/gui_helpers.py`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.db import DatabaseManager, TrackMetadata
from src.gui_helpers import (
    find_active_segment,
    find_next_transition_time,
    format_mmss,
    get_neural_net_snapshot,
    rebuild_plan_edges,
    sample_real_stem_levels,
    slice_wav_from_second,
)
from src.mixer import TimelineSegment, TransitionStrategy


def _track(track_id: int, name: str) -> TrackMetadata:
    return TrackMetadata(
        id=track_id,
        file_hash=f"hash_{track_id}",
        file_path=f"/music/{name}",
        file_name=name,
        file_size_bytes=100,
        duration_sec=120.0,
        sample_rate=44100,
        bpm=124.0,
        beat_grid=[0.0, 0.5],
        downbeat_grid=[0.0],
        rms_energy=0.2,
        key_musical="A minor",
        camelot_code="8A",
        intro_start_sec=0.0,
        intro_end_sec=16.0,
        outro_start_sec=100.0,
        outro_end_sec=120.0,
        vocal_ratio_intro=0.1,
        vocal_ratio_outro=0.1,
    )


class TestGUIHelpers(unittest.TestCase):
    def test_format_mmss(self) -> None:
        self.assertEqual(format_mmss(0), "00:00")
        self.assertEqual(format_mmss(125.7), "02:05")

    def test_find_active_segment(self) -> None:
        t1 = _track(1, "a.wav")
        t2 = _track(2, "b.wav")
        timeline = [
            TimelineSegment(start_sec=0.0, end_sec=30.0, track_a=t1),
            TimelineSegment(
                start_sec=30.0,
                end_sec=45.0,
                track_a=t1,
                track_b=t2,
                strategy=TransitionStrategy.BASS_SWAP,
                is_transition=True,
            ),
            TimelineSegment(start_sec=45.0, end_sec=80.0, track_a=t2),
        ]

        seg_body = find_active_segment(timeline, 12.0)
        assert seg_body is not None
        self.assertFalse(seg_body.is_transition)
        self.assertEqual(seg_body.track_a.file_name, "a.wav")

        seg_trans = find_active_segment(timeline, 35.0)
        assert seg_trans is not None
        self.assertTrue(seg_trans.is_transition)
        self.assertEqual(seg_trans.strategy, TransitionStrategy.BASS_SWAP)
        assert seg_trans.track_b is not None
        self.assertEqual(seg_trans.track_b.file_name, "b.wav")

    def test_neural_net_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = DatabaseManager(Path(tmp) / "test.db")
            db.upsert_track(_track(1, "a.wav"))
            snap = get_neural_net_snapshot(db, preferred_device="cpu")
            self.assertEqual(snap["device"], "cpu")
            self.assertEqual(snap["total_tracks"], 1)
            self.assertEqual(snap["cached_stems"], 0)
            self.assertEqual(snap["pending_stems"], 1)

    def test_find_next_transition_time_and_slice_wav(self) -> None:
        import numpy as np
        import soundfile as sf

        t1 = _track(1, "a.wav")
        t2 = _track(2, "b.wav")
        timeline = [
            TimelineSegment(start_sec=0.0, end_sec=30.0, track_a=t1),
            TimelineSegment(
                start_sec=30.0,
                end_sec=45.0,
                track_a=t1,
                track_b=t2,
                strategy=TransitionStrategy.BASS_SWAP,
                is_transition=True,
            ),
        ]
        self.assertEqual(find_next_transition_time(timeline, 5.0, lead_in_sec=3.0), 27.0)
        self.assertIsNone(find_next_transition_time(timeline, 31.0))

        with tempfile.TemporaryDirectory() as tmp:
            src_wav = Path(tmp) / "src.wav"
            dst_wav = Path(tmp) / "dst.wav"
            sr = 8000
            sf.write(str(src_wav), np.zeros((sr * 4, 2), dtype=np.float32), sr, subtype="PCM_24")
            actual = slice_wav_from_second(src_wav, dst_wav, 1.5)
            self.assertAlmostEqual(actual, 1.5, places=2)
            info = sf.info(str(dst_wav))
            self.assertAlmostEqual(info.duration, 2.5, places=2)

    def test_sample_system_metrics_structure(self) -> None:
        from src.nn_monitor import sample_system_metrics

        m = sample_system_metrics()
        self.assertIn("cpu_pct", m)
        self.assertIn("ram_pct", m)
        self.assertIn("gpu_pct", m)
        self.assertGreaterEqual(m["cpu_pct"], 0.0)
        self.assertGreaterEqual(m["ram_pct"], 0.0)

    def test_rebuild_plan_edges_and_real_stem_levels(self) -> None:
        import numpy as np
        import soundfile as sf

        from src.db import StemCacheRecord

        t1 = _track(1, "a.wav")
        t2 = _track(2, "b.wav")
        rebuilt = rebuild_plan_edges([t2, t1])
        self.assertEqual([s.track.file_name for s in rebuilt], ["b.wav", "a.wav"])
        self.assertIsNone(rebuilt[0].incoming_edge)
        self.assertIsNotNone(rebuilt[1].incoming_edge)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = DatabaseManager(root / "vu.db")
            tid = db.upsert_track(t1)
            stem_dir = root / "stems"
            stem_dir.mkdir()
            sr = 8000
            for name, amp in (("vocals", 0.25), ("drums", 0.10), ("bass", 0.0), ("other", 0.05)):
                sf.write(
                    str(stem_dir / f"{name}.wav"),
                    np.ones((sr, 2), dtype=np.float32) * amp,
                    sr,
                    subtype="PCM_24",
                )
            db.upsert_stems_cache(
                StemCacheRecord(
                    track_id=tid,
                    file_hash=t1.file_hash,
                    model_name="htdemucs",
                    cache_dir=str(stem_dir),
                    vocals_path=str(stem_dir / "vocals.wav"),
                    drums_path=str(stem_dir / "drums.wav"),
                    bass_path=str(stem_dir / "bass.wav"),
                    other_path=str(stem_dir / "other.wav"),
                    sample_rate=sr,
                    normalized_peak_db=-1.0,
                )
            )
            levels = sample_real_stem_levels(db, t1.file_hash, 0.2)
            self.assertGreater(levels["vocals"], levels["drums"])
            self.assertEqual(levels["bass"], 0.0)


if __name__ == "__main__":
    unittest.main()
