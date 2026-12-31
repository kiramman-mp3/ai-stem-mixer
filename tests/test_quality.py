"""Pruebas para las métricas de calidad de transiciones (`src/quality.py`)."""

from __future__ import annotations

import unittest

import numpy as np

from src.quality import beat_offset_ms, measure_transition, rms_db

SR = 8000


def _clicks(seconds: float, bpm: float, delay_ms: float = 0.0) -> np.ndarray:
    """Pista de batería sintética: un golpe corto en cada beat."""
    n = int(SR * seconds)
    out = np.zeros((2, n), dtype=np.float32)
    step = int(SR * 60.0 / bpm)
    start = int(SR * delay_ms / 1000.0)
    for i in range(start, n - 40, step):
        out[:, i:i + 40] = 0.8
    return out


def _tone(seconds: float, hz: float, amp: float) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    wave = (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)
    return np.stack([wave, wave])


class TestQuality(unittest.TestCase):
    def test_rms_db_of_silence_and_full_scale(self) -> None:
        self.assertEqual(rms_db(np.zeros((2, 0))), -180.0)
        self.assertAlmostEqual(rms_db(np.ones((2, 100))), 0.0, places=3)

    def test_beat_offset_detects_misaligned_drums(self) -> None:
        a = _clicks(4.0, 120.0)
        self.assertEqual(beat_offset_ms(a, a, SR, 120.0), 0.0)
        late = _clicks(4.0, 120.0, delay_ms=60.0)
        offset = beat_offset_ms(a, late, SR, 120.0)
        assert offset is not None
        self.assertAlmostEqual(offset, 60.0, delta=3.0)
        self.assertIsNone(beat_offset_ms(np.zeros((2, 8000)), a, SR, 120.0))

    def test_beat_offset_follows_kicks_not_hihat_pattern(self) -> None:
        """Mismos bombos y hi-hats en otro sitio: la fase la marcan los bombos."""
        seconds, beat = 8.0, 0.5
        t = np.arange(int(SR * seconds)) / SR

        def kit(hat_offset_beats: float, kick_delay_s: float = 0.0) -> np.ndarray:
            kick_phase = ((t - kick_delay_s) % beat) / beat
            kick = np.sin(2 * np.pi * 55.0 * t) * np.exp(-kick_phase * 25.0) * 0.6
            hat_phase = ((t - hat_offset_beats * beat) % beat) / beat
            noise = np.random.default_rng(0).normal(0.0, 1.0, t.size)
            hats = noise * np.exp(-hat_phase * 80.0) * 0.9
            mono = (kick + hats).astype(np.float32)
            return np.stack([mono, mono])

        a = kit(hat_offset_beats=0.5)  # hi-hats a contratiempo
        b = kit(hat_offset_beats=0.0)  # hi-hats en el tiempo, mismos bombos
        offset = beat_offset_ms(a, b, SR, 120.0)
        assert offset is not None
        self.assertLess(offset, 5.0)
        shifted = beat_offset_ms(a, kit(0.0, kick_delay_s=0.04), SR, 120.0)
        assert shifted is not None
        self.assertAlmostEqual(shifted, 40.0, delta=5.0)

    def test_clean_transition_has_no_warnings(self) -> None:
        body = _tone(2.0, 440.0, 0.2)
        drums = _clicks(2.0, 120.0)
        q = measure_transition(body, body, body, SR, drums_a=drums, drums_b=drums)
        self.assertTrue(q.ok, q.warnings)
        self.assertEqual(q.beat_offset_ms, 0.0)

    def test_double_bass_and_edge_jump_are_flagged(self) -> None:
        body = _tone(2.0, 60.0, 0.15)
        clash = body * 2.0  # dos bajos sumados: +6 dB de graves y de volumen
        q = measure_transition(clash, body, body, SR)
        self.assertGreater(q.bass_excess_db, 5.0)
        self.assertGreater(q.edge_jump_db, 5.0)
        self.assertGreater(q.mean_level_diff_db, 5.0)
        self.assertFalse(q.ok)
        self.assertTrue(any("bajos" in w for w in q.warnings))

    def test_hot_peak_is_flagged(self) -> None:
        hot = _tone(1.0, 440.0, 1.4)
        q = measure_transition(hot, hot, hot, SR)
        self.assertGreater(q.peak_dbfs, 0.0)
        self.assertTrue(any("pico" in w for w in q.warnings))
        self.assertTrue(any("limitador" in w for w in q.warnings))

    def test_score_orders_clean_above_clashing(self) -> None:
        body = _tone(2.0, 60.0, 0.15)
        clean = measure_transition(body, body, body, SR)
        clash = measure_transition(body * 2.0, body, body, SR)
        self.assertGreater(clean.score, 0.9)
        self.assertLess(clash.score, 0.3)
        self.assertEqual(clean.as_dict()["score"], clean.score)

    def test_edge_jump_ignores_quiet_middle(self) -> None:
        """Un break en el centro sube la diferencia media pero no el salto en los bordes."""
        bar = SR
        body = _tone(4.0, 440.0, 0.2)
        trans = body.copy()
        trans[:, bar:3 * bar] *= 0.1
        q = measure_transition(trans, body, body, SR, bar_samples=bar)
        self.assertLess(q.edge_jump_db, 0.5)
        self.assertGreater(q.mean_level_diff_db, 2.0)
        self.assertFalse(any("borde" in w for w in q.warnings))

    def test_edge_jump_ignores_silent_neighbour(self) -> None:
        body = _tone(2.0, 440.0, 0.2)
        silence = np.zeros_like(body)
        q = measure_transition(body, silence, body, SR, bar_samples=SR)
        self.assertLess(q.edge_jump_db, 0.5)

    def test_level_dip_compares_with_ideal_crossfade(self) -> None:
        bar = SR // 2
        rng = np.random.default_rng(1)
        a = rng.normal(0.0, 0.1, (2, 8 * bar)).astype(np.float32)
        b = rng.normal(0.0, 0.1, (2, 8 * bar)).astype(np.float32)
        theta = np.linspace(0.0, np.pi / 2, a.shape[1], dtype=np.float32)
        good = a * np.cos(theta) + b * np.sin(theta)
        linear = np.linspace(1.0, 0.0, a.shape[1], dtype=np.float32)
        bad = a * linear + b * (1.0 - linear)
        q_good = measure_transition(good, a, b, SR, solo_a=a, solo_b=b, bar_samples=bar)
        q_bad = measure_transition(bad, a, b, SR, solo_a=a, solo_b=b, bar_samples=bar)
        self.assertLess(q_good.level_dip_db, 0.5)
        self.assertGreater(q_bad.level_dip_db, 2.0)
        self.assertGreater(q_good.score, q_bad.score)
        silent = measure_transition(good, a, b, SR, bar_samples=bar)
        self.assertEqual(silent.level_dip_db, 0.0)


if __name__ == "__main__":
    unittest.main()
