"""Pruebas del entrenamiento de DeepDJTransitionNet con transiciones reales."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.brain_training import (
    RealSample,
    choose_pairs,
    collect_samples,
    cross_validate,
    train_on_real,
)
from src.dj_brain import STRATEGY_ORDER, STRATEGY_TO_IDX, DJBrainService
from src.mixer import StemMixer
from tests.test_mixer import _build_library, _track


def _sample(i: int, best: str, rule: str, rng: np.random.Generator) -> RealSample:
    scores = np.full(len(STRATEGY_ORDER), np.nan, dtype=np.float32)
    for name in ("bass_swap", "stem_swap", "acapella_out", "filter_sweep"):
        scores[STRATEGY_TO_IDX[name]] = 0.5
    scores[STRATEGY_TO_IDX[best]] = 0.9
    seq = rng.normal(0.4, 0.05, (16, 4)).astype(np.float32)
    ctx = np.zeros(20, dtype=np.float32)
    # Señal aprendible: el canal de voz indica qué estrategia gana.
    seq[:, 0] = 0.9 if best == "stem_swap" else 0.1
    return RealSample(f"k{i}", seq, ctx, scores, STRATEGY_TO_IDX[rule])


class TestBrainTraining(unittest.TestCase):
    def test_choose_pairs_starts_with_plan_and_skips_unmatchable(self) -> None:
        a, b, c = _track(1, bpm=120.0), _track(2, bpm=121.0), _track(3, bpm=150.0)
        pairs = choose_pairs([a, b, c], [a, b, c], max_pairs=3)
        self.assertEqual((pairs[0][0].id, pairs[0][1].id), (1, 2))
        self.assertEqual(len(pairs), 2)  # solo 1->2 y 2->1 cuadran de tempo
        self.assertTrue(all(3 not in (x.id, y.id) for x, y in pairs))

    def test_collect_samples_scores_all_long_strategies_and_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db, steps = _build_library(root, bpms=(120.0, 122.0))
            mixer = StemMixer(db, transition_bars=4)
            pairs = [(steps[0].track, steps[1].track)]
            cache = root / "dataset.npz"
            samples = collect_samples(mixer, pairs, cache)
            self.assertEqual(len(samples), 1)
            scores = samples[0].scores
            self.assertTrue(np.isnan(scores[STRATEGY_TO_IDX["drum_roll_cut"]]))
            measured = scores[~np.isnan(scores)]
            self.assertEqual(measured.size, 4)
            self.assertTrue(np.all((measured > 0.0) & (measured <= 1.0)))

            with patch.object(StemMixer, "evaluate_strategies") as never:
                again = collect_samples(mixer, pairs, cache)
            never.assert_not_called()
            np.testing.assert_array_equal(again[0].scores, scores)

    def test_cross_validation_beats_rules_on_learnable_signal(self) -> None:
        import torch

        rng = np.random.default_rng(0)
        samples = [
            _sample(i, "stem_swap" if i % 2 else "filter_sweep", "bass_swap", rng)
            for i in range(30)
        ]
        feats = torch.from_numpy(np.stack([s.seq.reshape(-1) for s in samples]))
        net, rules, oracle = cross_validate(feats, samples, folds=5)
        self.assertAlmostEqual(rules, 0.5, places=4)
        self.assertAlmostEqual(oracle, 0.9, places=4)
        self.assertGreater(net, 0.85)

    def test_train_on_real_saves_report_and_gates_brain_decides(self) -> None:
        rng = np.random.default_rng(1)
        samples = [_sample(i, "bass_swap", "bass_swap", rng) for i in range(12)]
        with tempfile.TemporaryDirectory() as tmp:
            service = DJBrainService(weights_path=Path(tmp) / "brain.pt")
            service.train_curriculum(epochs=1, num_samples=64, batch_size=32)
            report = train_on_real(service, samples, folds=3)
            # Las reglas ya aciertan siempre: la red no puede ganarles.
            self.assertFalse(report.validated)
            self.assertFalse(service.validated)
            meta = json.loads(service.metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["pairs"], 12)

            mixer = StemMixer(None, brain=service, brain_decides=True)  # type: ignore[arg-type]
            self.assertFalse(mixer.brain_decides)

            meta["validated"] = True
            service.metadata_path.write_text(json.dumps(meta), encoding="utf-8")
            gated = StemMixer(None, brain=service, brain_decides=True)  # type: ignore[arg-type]
            self.assertTrue(gated.brain_decides)

            # Una validación hecha con otras métricas de calidad ya no cuenta.
            stale = dict(meta, quality_metrics_version=meta["quality_metrics_version"] - 1)
            service.metadata_path.write_text(json.dumps(stale), encoding="utf-8")
            self.assertFalse(service.validated)
            service.metadata_path.write_text(json.dumps(meta), encoding="utf-8")

            # Reentrenar con datos sintéticos invalida el informe real.
            service.train_curriculum(epochs=1, num_samples=64, batch_size=32)
            self.assertFalse(service.validated)


if __name__ == "__main__":
    unittest.main()
