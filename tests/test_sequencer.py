"""Pruebas unitarias para el Módulo 3 (`src/sequencer.py`)."""

from __future__ import annotations

import random
import time
import unittest

from src.db import TrackMetadata
from src.sequencer import (
    PlaylistSequencer,
    bpm_transition_cost,
    camelot_distance,
    compute_energy_level,
    evaluate_transition,
    parse_camelot,
)


def _make_track(track_id: int, bpm: float, camelot: str, rms: float = 0.2) -> TrackMetadata:
    return TrackMetadata(
        id=track_id,
        file_hash=f"hash_{track_id}",
        file_path=f"/music/t{track_id}.wav",
        file_name=f"t{track_id}.wav",
        file_size_bytes=1000,
        duration_sec=180.0,
        sample_rate=44100,
        bpm=bpm,
        beat_grid=[0.0, 0.5],
        downbeat_grid=[0.0],
        rms_energy=rms,
        key_musical="Mock",
        camelot_code=camelot,
        intro_start_sec=0.0,
        intro_end_sec=16.0,
        outro_start_sec=160.0,
        outro_end_sec=180.0,
        vocal_ratio_intro=0.1,
        vocal_ratio_outro=0.1,
    )


class TestSequencer(unittest.TestCase):
    def test_camelot_compatibility_and_wraparound(self) -> None:
        self.assertEqual(parse_camelot("12A"), (12, "A"))
        self.assertEqual(camelot_distance("8A", "8A"), (0.0, True))
        self.assertEqual(camelot_distance("8A", "8B"), (0.5, True))
        self.assertEqual(camelot_distance("12A", "1A"), (1.0, True))
        dist, compat = camelot_distance("1A", "6B")
        self.assertFalse(compat)
        self.assertGreater(dist, 2.0)

    def test_bpm_limit_six_percent(self) -> None:
        _, ratio_ok, within_ok = bpm_transition_cost(120.0, 126.0)
        self.assertTrue(within_ok)
        self.assertAlmostEqual(ratio_ok, 0.05, places=4)

        cost_bad, ratio_bad, within_bad = bpm_transition_cost(120.0, 140.0)
        self.assertFalse(within_bad)
        self.assertGreater(ratio_bad, 0.06)
        self.assertGreater(cost_bad, 25.0)
        self.assertEqual(compute_energy_level(0.02), 1)
        self.assertEqual(compute_energy_level(0.30), 10)

    def test_sequence_orders_smooth_camelot_and_bpm_chain(self) -> None:
        tracks = [
            _make_track(1, bpm=128.0, camelot="10A"),
            _make_track(2, bpm=122.0, camelot="8A"),
            _make_track(3, bpm=125.0, camelot="9A"),
            _make_track(4, bpm=120.0, camelot="8B"),
        ]
        sequencer = PlaylistSequencer()
        plan = sequencer.sequence(tracks, start_track_id=4)
        ordered_ids = [step.track.id for step in plan]
        # Desde 8B (120 BPM) -> 8A (122 BPM) -> 9A (125 BPM) -> 10A (128 BPM)
        self.assertEqual(ordered_ids, [4, 2, 3, 1])
        for step in plan[1:]:
            assert step.incoming_edge is not None
            self.assertTrue(step.incoming_edge.bpm_within_limit)
            self.assertTrue(step.incoming_edge.harmonic_compatible)

    def _random_library(self, n: int, seed: int) -> list[TrackMetadata]:
        rng = random.Random(seed)
        return [
            _make_track(
                i + 1,
                rng.uniform(88.0, 132.0),
                f"{rng.randint(1, 12)}{rng.choice('AB')}",
                rms=rng.uniform(0.05, 0.3),
            )
            for i in range(n)
        ]

    def test_sequence_is_a_two_opt_local_optimum(self) -> None:
        tracks = self._random_library(12, seed=7)
        plan = PlaylistSequencer().sequence(tracks)
        order = [s.track for s in plan]

        def cost(seq: list[TrackMetadata]) -> float:
            return sum(evaluate_transition(a, b).cost for a, b in zip(seq, seq[1:]))

        base = cost(order)
        for i in range(len(order) - 1):
            for j in range(i + 1, len(order)):
                flipped = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                self.assertGreaterEqual(cost(flipped), base - 1e-9, (i, j))

    def test_sequence_of_100_tracks_is_fast(self) -> None:
        # Antes tardaba ~16 s y congelaba la GUI, que lo ejecuta en su hilo.
        tracks = self._random_library(100, seed=2)
        started = time.perf_counter()
        PlaylistSequencer().sequence(tracks)
        self.assertLess(time.perf_counter() - started, 5.0)


if __name__ == "__main__":
    unittest.main()
