"""Pruebas unitarias para el Módulo 5 (`src/main.py`)."""

from __future__ import annotations

import dataclasses
import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.analyzer import ScanSummary
from src.config import ANALYSIS_VERSION
from src.db import DatabaseManager, StemCacheRecord, TrackMetadata
from src.main import main
from src.mixer import MixRenderResult


def _seed_track_with_stems(db: DatabaseManager, root: Path, name: str = "song.wav") -> None:
    audio = root / name
    audio.write_bytes(b"audio")
    track = TrackMetadata(
        file_hash=f"hash_{name}",
        file_path=str(audio),
        file_name=name,
        file_size_bytes=5,
        duration_sec=120.0,
        sample_rate=44100,
        bpm=124.0,
        beat_grid=[0.0, 0.48],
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
        analysis_version=ANALYSIS_VERSION,
    )
    track_id = db.upsert_track(track)
    stem_dir = root / "stems" / f"hash_{name}"
    stem_dir.mkdir(parents=True, exist_ok=True)
    for s in ("vocals", "drums", "bass", "other"):
        (stem_dir / f"{s}.wav").write_bytes(b"RIFF")

    db.upsert_stems_cache(
        StemCacheRecord(
            track_id=track_id,
            file_hash=f"hash_{name}",
            model_name="htdemucs",
            cache_dir=str(stem_dir),
            vocals_path=str(stem_dir / "vocals.wav"),
            drums_path=str(stem_dir / "drums.wav"),
            bass_path=str(stem_dir / "bass.wav"),
            other_path=str(stem_dir / "other.wav"),
            sample_rate=44100,
            normalized_peak_db=-1.0,
        )
    )


class TestCLI(unittest.TestCase):
    def test_status_empty_and_populated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "lib.db"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--db", str(db_path), "status"])
            self.assertEqual(rc, 0)
            self.assertIn("Pistas indexadas: 0", buf.getvalue())

            db = DatabaseManager(db_path)
            _seed_track_with_stems(db, root, "track_a.wav")

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["--db", str(db_path), "status"])
            self.assertEqual(rc2, 0)
            self.assertIn("track_a.wav", buf2.getvalue())
            self.assertIn("1/1", buf2.getvalue())
            self.assertNotIn("upgrade-analysis", buf2.getvalue())

            (track,) = db.list_tracks()
            db.upsert_track(dataclasses.replace(track, analysis_version=1))
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                main(["--db", str(db_path), "status"])
            self.assertIn("Análisis antiguo en 1 pista(s)", buf3.getvalue())

    def test_train_brain_refuses_outdated_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "lib.db"
            db = DatabaseManager(db_path)
            _seed_track_with_stems(db, root, "a.wav")
            _seed_track_with_stems(db, root, "b.wav")
            old = db.list_tracks()[0]
            db.upsert_track(dataclasses.replace(old, analysis_version=1))
            err = io.StringIO()
            with redirect_stderr(err), patch("src.brain_training.collect_samples") as collect:
                rc = main(["--db", str(db_path), "train-brain", "--pairs", "5"])
            self.assertEqual(rc, 1)
            self.assertIn("upgrade-analysis", err.getvalue())
            collect.assert_not_called()

    def test_scan_command_invokes_analyzer_and_separator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "lib.db"
            music_dir = root / "music"
            music_dir.mkdir()

            with (
                patch("src.main.AudioAnalyzer.scan_directory") as mock_scan,
                patch("src.main.StemSeparator.process_pending_tracks") as mock_sep,
            ):
                mock_scan.return_value = ScanSummary(
                    total_files=1, analyzed=1, skipped_cached=0, failed=0
                )
                mock_sep.return_value = type(
                    "S", (), {"total_tracks": 1, "separated": 1, "skipped_cached": 0, "failed": 0}
                )()
                rc = main(["--db", str(db_path), "scan", str(music_dir)])

            self.assertEqual(rc, 0)
            mock_scan.assert_called_once()
            mock_sep.assert_called_once()

    def test_build_mix_command_invokes_mixer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "lib.db"
            db = DatabaseManager(db_path)
            _seed_track_with_stems(db, root, "a.wav")
            _seed_track_with_stems(db, root, "b.wav")
            out_wav = root / "set.wav"

            with patch("src.main.StemMixer.render_mix") as mock_render:
                mock_render.return_value = MixRenderResult(
                    output_path=out_wav,
                    sample_rate=44100,
                    duration_sec=200.0,
                    tracks_count=2,
                    transitions=[],
                )
                report = root / "quality.json"
                with redirect_stdout(io.StringIO()):
                    rc = main(
                        [
                            "--db", str(db_path), "build-mix", str(out_wav),
                            "--quality-report", str(report),
                        ]
                    )

            self.assertEqual(rc, 0)
            mock_render.assert_called_once()
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(data["transitions"], [])

    def test_build_mix_rejects_start_track_without_stems_or_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "lib.db"
            db = DatabaseManager(db_path)
            _seed_track_with_stems(db, root, "a.wav")
            _seed_track_with_stems(db, root, "b.wav")
            # Una pista analizada pero sin stems todavía.
            pending = db.get_track_by_hash("hash_b.wav")
            assert pending is not None
            pending_id = db.upsert_track(dataclasses.replace(
                pending, file_hash="hash_c", file_path=str(root / "c.wav"), file_name="c.wav"
            ))
            out_wav = root / "set.wav"
            for start_id, expected in ((pending_id, "stems"), (999, "no existe")):
                err = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(err):
                    rc = main([
                        "--db", str(db_path), "build-mix", str(out_wav),
                        "--start-track-id", str(start_id),
                    ])
                self.assertEqual(rc, 1)
                self.assertIn(expected, err.getvalue())

    def test_build_mix_transition_bars_option(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "lib.db"
            db = DatabaseManager(db_path)
            _seed_track_with_stems(db, root, "a.wav")
            _seed_track_with_stems(db, root, "b.wav")
            out_wav = root / "set.wav"

            with patch("src.main.StemMixer") as mock_mixer:
                mock_mixer.return_value.render_mix.return_value = MixRenderResult(
                    output_path=out_wav,
                    sample_rate=44100,
                    duration_sec=200.0,
                    tracks_count=2,
                    transitions=[],
                )
                rc = main(
                    ["--db", str(db_path), "build-mix", str(out_wav), "--transition-bars", "8"]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(mock_mixer.call_args.kwargs["transition_bars"], 8)
            self.assertFalse(mock_mixer.call_args.kwargs["brain_decides"])

            with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                main(["--db", str(db_path), "build-mix", str(out_wav), "--transition-bars", "5"])

    def test_refine_bpm_updates_quantized_tempo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "lib.db"
            db = DatabaseManager(db_path)
            _seed_track_with_stems(db, root, "a.wav")
            track = db.list_tracks()[0]
            grid = [round(i * 60.0 / 101.0, 4) for i in range(200)]
            db.upsert_track(dataclasses.replace(track, bpm=99.38, beat_grid=grid))

            with redirect_stdout(io.StringIO()):
                rc = main(["--db", str(db_path), "refine-bpm"])
            self.assertEqual(rc, 0)
            self.assertAlmostEqual(DatabaseManager(db_path).list_tracks()[0].bpm, 101.0, delta=0.02)

    def test_set_bpm_reanalyzes_with_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "lib.db"
            db = DatabaseManager(db_path)
            _seed_track_with_stems(db, root, "Artista - Tema.wav")
            _seed_track_with_stems(db, root, "Otra.wav")
            track = next(t for t in db.list_tracks() if t.file_name.startswith("Artista"))
            fixed = dataclasses.replace(track, bpm=134.07)
            with patch("src.main.AudioAnalyzer.analyze_file", return_value=fixed) as analyze:
                with redirect_stdout(io.StringIO()) as out:
                    rc = main(["--db", str(db_path), "set-bpm", "artista", "134"])
            self.assertEqual(rc, 0)
            analyze.assert_called_once_with(track.file_path, force=True, bpm_hint=134.0)
            self.assertIn("124.00 -> 134.07", out.getvalue())

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(main(["--db", str(db_path), "set-bpm", ".wav", "134"]), 1)
                self.assertEqual(main(["--db", str(db_path), "set-bpm", "Otra", "400"]), 1)

    def test_train_brain_stops_clearly_without_time_stretch(self) -> None:
        from src.dsp import TimeStretchUnavailableError

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "lib.db"
            db = DatabaseManager(db_path)
            _seed_track_with_stems(db, root, "a.wav")
            _seed_track_with_stems(db, root, "b.wav")
            boom = TimeStretchUnavailableError("sin motor de time-stretch")
            with ExitStack() as stack:
                stack.enter_context(patch("src.brain_training.collect_samples", side_effect=boom))
                stack.enter_context(patch("src.dj_brain.DJBrainService"))
                err = io.StringIO()
                stack.enter_context(redirect_stderr(err))
                with redirect_stdout(io.StringIO()):
                    rc = main(["--db", str(db_path), "train-brain", "--pairs", "5"])
            self.assertEqual(rc, 1)
            self.assertIn("sin motor de time-stretch", err.getvalue())

    def test_train_brain_command_measures_and_reports(self) -> None:
        from src.brain_training import RealTrainingReport

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "lib.db"
            db = DatabaseManager(db_path)
            _seed_track_with_stems(db, root, "a.wav")
            _seed_track_with_stems(db, root, "b.wav")
            report = RealTrainingReport(12, 12, 0.8, 0.7, 0.9, True, str(root / "b.pt"))
            with ExitStack() as stack:
                col = stack.enter_context(
                    patch("src.brain_training.collect_samples", return_value=[object()] * 12)
                )
                fit = stack.enter_context(
                    patch("src.brain_training.train_on_real", return_value=report)
                )
                stack.enter_context(patch("src.dj_brain.DJBrainService"))
                out = io.StringIO()
                with redirect_stdout(out):
                    rc = main(["--db", str(db_path), "train-brain", "--pairs", "5"])
            self.assertEqual(rc, 0)
            col.assert_called_once()
            fit.assert_called_once()
            self.assertIn("VALIDADA", out.getvalue())


class TestUpgradeAnalysis(unittest.TestCase):
    def test_upgrade_analysis_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "lib.db"
            DatabaseManager(db_path)
            out = io.StringIO()
            with patch("src.main.AudioAnalyzer.upgrade_outdated", return_value=(3, 0)) as up:
                with redirect_stdout(out):
                    rc = main(["--db", str(db_path), "upgrade-analysis"])
            self.assertEqual(rc, 0)
            up.assert_called_once()
            self.assertIn("3 pistas actualizadas", out.getvalue())


class TestSetKey(unittest.TestCase):
    def test_set_key_accepts_camelot_and_names_and_marks_manual(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "lib.db"
            db = DatabaseManager(db_path)
            _seed_track_with_stems(db, root, "Artista - Tema.wav")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--db", str(db_path), "set-key", "tema", "11B"]), 0)
            (track,) = db.list_tracks()
            self.assertEqual((track.key_musical, track.camelot_code), ("A major", "11B"))
            self.assertEqual(track.key_source, "manual")

            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--db", str(db_path), "set-key", "tema", "F#m"]), 0)
            self.assertEqual(db.list_tracks()[0].camelot_code, "11A")

            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--db", str(db_path), "set-key", "tema", "--auto"]), 0)
            reverted = db.list_tracks()[0]
            self.assertEqual(reverted.key_source, "auto")
            self.assertLess(reverted.analysis_version, ANALYSIS_VERSION)

    def test_set_key_rejects_bad_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "lib.db"
            _seed_track_with_stems(DatabaseManager(db_path), root, "Tema.wav")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main(["--db", str(db_path), "set-key", "tema", "13A"]), 1)
                self.assertEqual(main(["--db", str(db_path), "set-key", "tema"]), 1)
                self.assertEqual(
                    main(["--db", str(db_path), "set-key", "tema", "8A", "--auto"]), 1
                )
                self.assertEqual(main(["--db", str(db_path), "set-key", "nada", "8A"]), 1)


if __name__ == "__main__":
    unittest.main()
