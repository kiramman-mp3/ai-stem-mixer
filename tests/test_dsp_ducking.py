"""Pruebas del ducking de B por la voz de A (`dsp.compute_vocal_ducking_envelope`)."""

from __future__ import annotations

import unittest

import numpy as np

from src.dsp import compute_vocal_ducking_envelope

SR = 8000


class TestDucking(unittest.TestCase):
    def test_reference_scales_ducking_by_vocal_prominence(self) -> None:
        voice = np.full((2, SR * 2), 0.1, dtype=np.float32)
        alone = compute_vocal_ducking_envelope(voice, SR, depth=0.5)
        self.assertAlmostEqual(float(alone[SR]), 0.5, places=3)
        # La misma voz dentro de una mezcla 4 veces más fuerte apenas atenúa.
        mix = voice * 4.0
        relative = compute_vocal_ducking_envelope(voice, SR, depth=0.5, reference=mix)
        self.assertAlmostEqual(float(relative[SR]), 1.0 - 0.5 * 0.25, places=3)

    def test_silent_vocals_do_not_duck(self) -> None:
        silent = np.zeros((2, SR), dtype=np.float32)
        env = compute_vocal_ducking_envelope(silent, SR, reference=silent)
        np.testing.assert_allclose(env, 1.0)


if __name__ == "__main__":
    unittest.main()
