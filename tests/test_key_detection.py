"""Pruebas de la estimación de tonalidad (`src/key_detection.py`)."""

from __future__ import annotations

import unittest

import numpy as np

from src.key_detection import (
    PROFILES,
    camelot_of,
    estimate_key,
    estimate_key_segments,
    key_from_camelot,
    key_scores,
    mirex_score,
    normalize_key_input,
    parse_key_name,
    segment_bounds,
)


def _triad(root: int, minor: bool = False) -> np.ndarray:
    vec = np.full(12, 0.05)
    for step in (0, 3 if minor else 4, 7):
        vec[(root + step) % 12] = 1.0
    return vec


class TestKeyDetection(unittest.TestCase):
    def test_parse_key_names(self) -> None:
        self.assertEqual(parse_key_name("D major"), ("D", "major"))
        self.assertEqual(parse_key_name("Bb minor"), ("Bb", "minor"))
        self.assertEqual(parse_key_name("F#m"), ("F#", "minor"))
        self.assertEqual(parse_key_name("ab min"), ("Ab", "minor"))
        self.assertEqual(parse_key_name("G# major"), ("Ab", "major"))
        with self.assertRaises(ValueError):
            parse_key_name("H major")

    def test_camelot_input(self) -> None:
        self.assertEqual(key_from_camelot("8a"), "A minor")
        self.assertEqual(normalize_key_input("12B"), ("E major", "12B"))
        self.assertEqual(normalize_key_input("Am"), ("A minor", "8A"))
        with self.assertRaises(ValueError):
            normalize_key_input("13A")

    def test_camelot(self) -> None:
        self.assertEqual(camelot_of("A minor"), "8A")
        self.assertEqual(camelot_of("C major"), "8B")
        self.assertEqual(camelot_of("F# minor"), "11A")

    def test_every_profile_finds_simple_triads(self) -> None:
        for profile in PROFILES:
            self.assertEqual(estimate_key(_triad(0), profile)[0], "C major", profile)
            self.assertEqual(estimate_key(_triad(9, minor=True), profile)[0], "A minor", profile)
        self.assertEqual(estimate_key(np.zeros(12)), ("C major", "8B"))
        self.assertEqual(key_scores(np.zeros(12)).shape, (24,))

    def test_segment_vote_ignores_a_short_section_in_another_key(self) -> None:
        # Seis tramos en A menor y uno, más fuerte, en Eb mayor.
        chroma = np.concatenate(
            [np.repeat(_triad(9, minor=True)[:, None], 6 * 10, axis=1),
             np.repeat(3.0 * _triad(3)[:, None], 10, axis=1)], axis=1)
        bounds = [(i, i + 10) for i in range(0, 70, 10)]
        name, camelot, confidence = estimate_key_segments(chroma, bounds)
        self.assertEqual((name, camelot), ("A minor", "8A"))
        self.assertGreater(confidence, 0.0)

    def test_segment_bounds(self) -> None:
        downbeats = [float(i) for i in range(0, 40, 2)]  # un compás cada 2 s
        bounds = segment_bounds(400, 10.0, downbeats, bars_per_segment=8)
        self.assertEqual(bounds[0], (0, 160))
        self.assertEqual(bounds[-1][1], 400)
        self.assertEqual(segment_bounds(100, 10.0, None, fallback_sec=4.0)[:2], [(0, 40), (40, 80)])

    def test_segments_skip_empty_and_non_finite(self) -> None:
        chroma = np.zeros((12, 30))
        chroma[[9, 0, 4], :20] = 1.0  # A menor en las 20 primeras tramas
        chroma[:, 20:25] = np.nan
        bounds = [(0, 20), (20, 25), (25, 30), (30, 30)]
        name, _, confidence = estimate_key_segments(chroma, bounds, "krumhansl")
        self.assertEqual(name, "A minor")
        self.assertTrue(np.isfinite(confidence))
        self.assertEqual(estimate_key_segments(np.zeros((12, 10)), [(0, 10)])[0], "C major")

    def test_mirex_score(self) -> None:
        self.assertEqual(mirex_score("A minor", "A minor"), 1.0)
        self.assertEqual(mirex_score("E minor", "A minor"), 0.5)
        # Como mir_eval: solo la quinta por encima de la referencia vale 0,5.
        self.assertEqual(mirex_score("D minor", "A minor"), 0.0)
        self.assertEqual(mirex_score("C major", "A minor"), 0.3)
        self.assertEqual(mirex_score("A minor", "C major"), 0.3)
        self.assertEqual(mirex_score("A major", "A minor"), 0.2)
        self.assertEqual(mirex_score("B minor", "A minor"), 0.0)


if __name__ == "__main__":
    unittest.main()
