"""Pruebas unitarias para el Módulo 1 (`src/analyzer.py`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.analyzer import (
    AudioAnalyzer,
    compute_downbeats,
    compute_file_sha256,
    detect_intro_outro,
    detect_phrase_boundaries,
    discover_audio_files,
    estimate_key_from_chroma,
    estimate_vocal_presence,
    normalize_bpm,
    refine_bpm_from_beats,
)
from src.db import DatabaseManager, TrackMetadata


class TestAnalyzerHelpers(unittest.TestCase):
    def test_discover_audio_files_filters_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "track1.mp3").write_bytes(b"mp3")
            (root / "sub").mkdir()
            (root / "sub" / "track2.FLAC").write_bytes(b"flac")
            (root / "sub" / "track3.wav").write_bytes(b"wav")
            (root / "notes.txt").write_text("ignore", encoding="utf-8")

            found = discover_audio_files(root)
            names = [p.name for p in found]
            self.assertEqual(names, ["track2.FLAC", "track3.wav", "track1.mp3"])

    def test_estimate_key_from_chroma_camelot(self) -> None:
        # C major triad (C=0, E=4, G=7) -> 8B
        chroma_c_maj = np.zeros(12, dtype=np.float64)
        chroma_c_maj[[0, 4, 7]] = [1.0, 0.8, 0.9]
        key_maj, cam_maj = estimate_key_from_chroma(chroma_c_maj)
        self.assertEqual(key_maj, "C major")
        self.assertEqual(cam_maj, "8B")

        # A minor triad (A=9, C=0, E=4) -> 8A
        chroma_a_min = np.zeros(12, dtype=np.float64)
        chroma_a_min[[9, 0, 4]] = [1.0, 0.85, 0.9]
        key_min, cam_min = estimate_key_from_chroma(chroma_a_min)
        self.assertEqual(key_min, "A minor")
        self.assertEqual(cam_min, "8A")

    def test_refine_bpm_from_beats_beats_librosa_quantization(self) -> None:
        rng = np.random.default_rng(3)
        period = 60.0 / 101.0
        beats = np.arange(400) * period + 0.37
        # Cuantizado a tramas de 512 muestras a 22050 Hz, como devuelve librosa
        hop = 512 / 22050
        quantized = np.round((beats + rng.normal(0, 0.004, beats.size)) / hop) * hop
        # Beats perdidos: el ajuste debe seguir numerándolos bien
        quantized = np.delete(quantized, [50, 51, 200, 333])
        refined = refine_bpm_from_beats(quantized)
        assert refined is not None
        self.assertAlmostEqual(refined, 101.0, delta=0.05)
        self.assertIsNone(refine_bpm_from_beats([0.0, 0.5, 1.0]))

    def test_normalize_bpm_bounds(self) -> None:
        self.assertEqual(normalize_bpm(95.0), 95.0)
        self.assertEqual(normalize_bpm(64.0), 128.0)
        self.assertEqual(normalize_bpm(198.76), 99.38)
        self.assertEqual(normalize_bpm(45.0), 90.0)
        self.assertEqual(normalize_bpm(250.0), 125.0)

    def test_detect_phrase_boundaries(self) -> None:
        sr = 8000
        downbeats = [i * 2.0 for i in range(32)]
        y = np.random.default_rng(1).normal(0, 0.1, size=sr * 64).astype(np.float32)
        bounds = detect_phrase_boundaries(y, sr, downbeats)
        self.assertGreaterEqual(len(bounds), 2)

    def test_compute_downbeats_and_intro_outro(self) -> None:
        beats = [i * 0.5 for i in range(160)]  # 120 BPM, 80s, 40 compases
        downbeats = compute_downbeats(beats)
        self.assertEqual(len(downbeats), 40)
        self.assertEqual(downbeats[0], 0.0)
        self.assertEqual(downbeats[1], 2.0)

        sr = 22050
        y = np.zeros(sr * 80, dtype=np.float32)
        intro_s, intro_e, outro_s, outro_e, v_in, v_out = detect_intro_outro(
            y, sr, 80.0, downbeats, 120.0
        )
        self.assertEqual(intro_s, 0.0)
        self.assertGreater(intro_e, 0.0)
        self.assertLess(outro_s, outro_e)
        self.assertEqual(v_in, 0.0)
        self.assertEqual(v_out, 0.0)

    def test_estimate_vocal_presence_band_energy(self) -> None:
        sr = 22050
        t = np.linspace(0, 1.0, sr, endpoint=False)
        # Tono puro a 1000 Hz (dentro de banda vocal 300-3400 Hz)
        y_vocal = np.sin(2 * np.pi * 1000.0 * t).astype(np.float32)
        ratio_vocal = estimate_vocal_presence(y_vocal, sr, 0.0, 1.0)
        self.assertGreater(ratio_vocal, 0.9)

        # Sub-bajo puro a 60 Hz (fuera de banda vocal)
        y_bass = np.sin(2 * np.pi * 60.0 * t).astype(np.float32)
        ratio_bass = estimate_vocal_presence(y_bass, sr, 0.0, 1.0)
        self.assertLess(ratio_bass, 0.05)

    def test_scan_directory_skips_cached_tracks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = DatabaseManager(root / "test.db")
            analyzer = AudioAnalyzer(db)

            song_cached = root / "cached.wav"
            song_new = root / "new.wav"
            song_cached.write_bytes(b"cached-audio")
            song_new.write_bytes(b"new-audio")

            cached_hash = compute_file_sha256(song_cached)
            db.upsert_track(
                TrackMetadata(
                    file_hash=cached_hash,
                    file_path=str(song_cached.resolve()),
                    file_name="cached.wav",
                    file_size_bytes=12,
                    duration_sec=120.0,
                    sample_rate=44100,
                    bpm=128.0,
                    beat_grid=[0.0, 0.5],
                    downbeat_grid=[0.0],
                    rms_energy=0.1,
                    key_musical="C major",
                    camelot_code="8B",
                    intro_start_sec=0.0,
                    intro_end_sec=16.0,
                    outro_start_sec=104.0,
                    outro_end_sec=120.0,
                    vocal_ratio_intro=0.1,
                    vocal_ratio_outro=0.1,
                )
            )

            with patch.object(analyzer, "analyze_file") as mock_analyze:
                summary = analyzer.scan_directory(root)

            self.assertEqual(summary.total_files, 2)
            self.assertEqual(summary.skipped_cached, 1)
            self.assertEqual(summary.analyzed, 1)
            self.assertEqual(summary.failed, 0)
            mock_analyze.assert_called_once_with(song_new.resolve(), force=False)

    def test_bpm_hint_reanalysis_keeps_track_id(self) -> None:
        import soundfile as sf

        from src.analyzer import AudioAnalyzer

        sr = 22050
        bpm = 134.0
        t = np.arange(int(sr * 40)) / sr
        phase = (t % (60.0 / bpm)) / (60.0 / bpm)
        clicks = (np.sin(2 * np.pi * 60.0 * t) * np.exp(-phase * 40.0) * 0.8).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "click.wav"
            sf.write(str(path), clicks, sr)
            db = DatabaseManager(root / "lib.db")
            analyzer = AudioAnalyzer(db)
            first = analyzer.analyze_file(path)
            hinted = analyzer.analyze_file(path, force=True, bpm_hint=bpm)
            self.assertEqual(hinted.id, first.id)
            self.assertAlmostEqual(hinted.bpm, bpm, delta=1.0)
            self.assertEqual(len(db.list_tracks()), 1)


if __name__ == "__main__":
    unittest.main()
