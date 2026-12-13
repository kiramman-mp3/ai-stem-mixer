"""Pruebas unitarias para el reproductor por streaming (`src/player.py`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.player import RealtimeAudioPlayer, compute_waveform_peaks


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


if __name__ == "__main__":
    unittest.main()
