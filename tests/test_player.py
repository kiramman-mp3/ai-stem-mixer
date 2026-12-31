"""Pruebas unitarias para el reproductor por streaming (`src/player.py`)."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.player import RealtimeAudioPlayer, compute_waveform_peaks


def _wait_buffered(player: RealtimeAudioPlayer, frames: int, timeout: float = 3.0) -> None:
    """Espera a que el hilo lector tenga `frames` en el búfer (o llegue al final)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with player._cond:
            if player._buffered >= frames or player._eof:
                return
        time.sleep(0.005)
    raise AssertionError("el lector no llenó el búfer a tiempo")


class TestRealtimeAudioPlayer(unittest.TestCase):
    def test_compute_waveform_peaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "tone.wav"
            sr = 8000
            data = np.zeros((sr * 2, 2), dtype=np.float32)
            data[:sr] = 0.25
            data[sr:] = 0.50
            sf.write(str(wav), data, sr, subtype="PCM_24")

            peaks = compute_waveform_peaks(wav, num_bins=20)
            self.assertEqual(len(peaks), 20)
            self.assertAlmostEqual(max(peaks), 1.0, places=3)
            self.assertLess(peaks[0], peaks[-1])

    def test_load_seek_volume_and_callback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "clip.wav"
            sr = 8000
            audio = np.ones((sr * 3, 2), dtype=np.float32) * 0.4
            sf.write(str(wav), audio, sr, subtype="PCM_24")

            player = RealtimeAudioPlayer(blocksize=512)
            try:
                dur = player.load(wav)
                self.assertAlmostEqual(dur, 3.0, places=2)
                self.assertTrue(player.is_loaded)

                actual = player.seek(1.5)
                self.assertAlmostEqual(actual, 1.5, places=2)
                self.assertAlmostEqual(player.current_time_sec, 1.5, places=2)

                player.set_volume(0.5)
                self.assertAlmostEqual(player.volume, 0.5, places=3)

                # Simular invocación de callback sin abrir hardware de audio
                _wait_buffered(player, 512)
                player._playing = True
                player._paused = False
                buf = np.zeros((512, 2), dtype=np.float32)
                player._callback(buf, 512, None, None)
                self.assertAlmostEqual(float(np.mean(buf)), 0.2, places=2)
                self.assertGreater(player.live_rms, 0.15)

                player.pause()
                self.assertTrue(player.is_paused)
                player._callback(buf, 512, None, None)
                self.assertEqual(float(np.max(np.abs(buf))), 0.0)
            finally:
                player.close()

    def _ramp_wav(self, tmp: str, sr: int = 8000, seconds: int = 3) -> Path:
        wav = Path(tmp) / "ramp.wav"
        ramp = np.linspace(0.0, 0.9, sr * seconds, dtype=np.float32)
        sf.write(str(wav), np.stack([ramp, ramp], axis=1), sr, subtype="FLOAT")
        return wav

    def test_callback_never_reads_the_file(self) -> None:
        import threading

        with tempfile.TemporaryDirectory() as tmp:
            player = RealtimeAudioPlayer(blocksize=256)
            try:
                player.load(self._ramp_wav(tmp))
                session = player._session
                assert session is not None
                callers: set[str] = set()
                real = session.fh

                class Spy:
                    def __getattr__(self, name: str) -> object:
                        callers.add(threading.current_thread().name)
                        return getattr(real, name)

                session.fh = Spy()
                with player._cond:
                    player._reset_buffer_unlocked(0)  # obliga al lector a releer vía Spy
                _wait_buffered(player, 256)
                player._playing = True
                buf = np.zeros((256, 2), dtype=np.float32)
                for _ in range(20):
                    player._callback(buf, 256, None, None)
                self.assertGreater(float(np.max(buf)), 0.0)
                self.assertTrue(callers)
                self.assertNotIn(threading.main_thread().name, callers)
            finally:
                player.close()

    def test_mono_file_plays_on_both_channels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "mono.wav"
            sf.write(str(wav), np.full(4000, 0.3, dtype=np.float32), 8000, subtype="FLOAT")
            player = RealtimeAudioPlayer(blocksize=256)
            try:
                player.load(wav)
                player.set_volume(1.0)
                _wait_buffered(player, 256)
                player._playing = True
                buf = np.zeros((256, 2), dtype=np.float32)
                player._callback(buf, 256, None, None)
                np.testing.assert_allclose(buf, 0.3, atol=1e-6)
            finally:
                player.close()

    def test_end_aligned_with_chunk_is_not_an_underrun(self) -> None:
        sr = 8000
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "aligned.wav"
            chunk = sr // 4  # tamaño de bloque del lector con buffer_sec=1
            # 4 bloques = búfer objetivo: el lector se duerme justo en el último frame.
            sf.write(str(wav), np.full((chunk * 4, 2), 0.2, dtype=np.float32), sr,
                     subtype="FLOAT")
            player = RealtimeAudioPlayer(blocksize=256)
            try:
                player.load(wav)
                _wait_buffered(player, chunk * 4)
                self.assertTrue(player._eof)
                player._playing = True
                buf = np.zeros((chunk * 4 + 256, 2), dtype=np.float32)
                player._callback(buf, len(buf), None, None)
                self.assertFalse(player.is_playing)
                self.assertEqual(player.underruns, 0)
            finally:
                player.close()

    def test_reload_stops_the_old_reader_and_closes_its_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            player = RealtimeAudioPlayer(blocksize=256)
            try:
                player.load(self._ramp_wav(tmp))
                old = player._session
                assert old is not None and old.thread is not None
                player.load(self._ramp_wav(tmp))
                old.thread.join(timeout=2.0)
                self.assertFalse(old.thread.is_alive())
                self.assertTrue(old.fh.closed)
                self.assertIsNot(player._session, old)
                _wait_buffered(player, 256)
            finally:
                player.close()
            self.assertFalse(player.is_loaded)

    def test_seek_plays_from_the_new_position(self) -> None:
        sr = 8000
        with tempfile.TemporaryDirectory() as tmp:
            player = RealtimeAudioPlayer(blocksize=256)
            try:
                player.load(self._ramp_wav(tmp, sr=sr))
                player.set_volume(1.0)
                _wait_buffered(player, sr // 2)
                player.seek(2.0)
                _wait_buffered(player, 256)
                player._playing = True
                buf = np.zeros((256, 2), dtype=np.float32)
                player._callback(buf, 256, None, None)
                expected = 0.9 * (2 * sr) / (3 * sr - 1)
                self.assertAlmostEqual(float(buf[0, 0]), expected, places=3)
                self.assertAlmostEqual(player.current_time_sec, 2.0 + 256 / sr, places=3)
            finally:
                player.close()

    def test_end_of_file_stops_and_empty_buffer_gives_silence(self) -> None:
        sr = 8000
        with tempfile.TemporaryDirectory() as tmp:
            player = RealtimeAudioPlayer(blocksize=256)
            try:
                player.load(self._ramp_wav(tmp, sr=sr, seconds=1))
                player.seek(0.95)
                _wait_buffered(player, sr)  # hasta el final
                player._playing = True
                buf = np.zeros((1024, 2), dtype=np.float32)
                player._callback(buf, 1024, None, None)
                self.assertFalse(player.is_playing)
                self.assertEqual(player.underruns, 0)

                # Búfer vacío antes del final: silencio y se cuenta, sin bloquear.
                session = player._session
                assert session is not None and session.thread is not None
                session.stop.set()  # el lector deja de rellenar
                with player._cond:
                    player._cond.notify_all()
                session.thread.join(timeout=2.0)
                with player._cond:
                    player._reset_buffer_unlocked(0)
                    player._primed = True  # como si ya hubiera sonado desde el salto
                player._playing = True
                buf.fill(1.0)
                player._callback(buf, 1024, None, None)
                self.assertEqual(float(np.max(np.abs(buf))), 0.0)
                self.assertEqual(player.underruns, 1)
                self.assertTrue(player.is_playing)
            finally:
                player.close()

    def test_failed_stream_does_not_stay_playing(self) -> None:
        import sys
        from unittest.mock import MagicMock, patch

        with tempfile.TemporaryDirectory() as tmp:
            player = RealtimeAudioPlayer(blocksize=256)
            try:
                player.load(self._ramp_wav(tmp))
                stream = MagicMock()
                stream.start.side_effect = RuntimeError("sin dispositivo")
                # Módulo falso: importar el real falla en máquinas sin audio (la CI).
                fake_sd = MagicMock()
                fake_sd.OutputStream.return_value = stream
                with patch.dict(sys.modules, {"sounddevice": fake_sd}):
                    with self.assertRaises(RuntimeError):
                        player.play()
                stream.close.assert_called_once()
                self.assertFalse(player.is_playing)
                self.assertIsNone(player._stream)
            finally:
                player.close()


if __name__ == "__main__":
    unittest.main()
