"""Pruebas del entrenamiento de DeepDJTransitionNet con transiciones reales."""

from __future__ import annotations

import dataclasses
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
    compare_params,
    cross_validate,
    held_out_picks,
    pair_key,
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
    return RealSample(f"a{i}:b{i}:16:q2", seq, ctx, scores, STRATEGY_TO_IDX[rule])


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

    def test_collect_samples_does_not_swallow_missing_time_stretch(self) -> None:
        from src.dsp import TimeStretchUnavailableError

        a, b = _track(1, bpm=120.0), _track(2, bpm=122.0)
        mixer = StemMixer(None, transition_bars=4)  # type: ignore[arg-type]
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            StemMixer, "evaluate_strategies", side_effect=TimeStretchUnavailableError("x")
        ):
            with self.assertRaises(TimeStretchUnavailableError):
                collect_samples(mixer, [(a, b)], Path(tmp) / "d.npz")

    def test_cross_validation_beats_rules_on_learnable_signal(self) -> None:
        import torch

        rng = np.random.default_rng(0)
        samples = [
            _sample(i, "stem_swap" if i % 2 else "filter_sweep", "bass_swap", rng)
            for i in range(30)
        ]
        feats = torch.from_numpy(np.stack([s.seq.reshape(-1) for s in samples]))
        evaluated, net, rules, oracle = cross_validate(feats, samples)
        self.assertEqual(evaluated, 30)
        self.assertAlmostEqual(rules, 0.5, places=4)
        self.assertAlmostEqual(oracle, 0.9, places=4)
        self.assertGreater(net, 0.85)

    def test_held_out_pairs_never_share_songs_with_their_training(self) -> None:
        import torch

        from src import brain_training

        rng = np.random.default_rng(4)
        songs = [f"s{i}" for i in range(12)]
        samples = []
        for i in range(30):  # pares encadenados que comparten canciones
            a, b = songs[i % 12], songs[(i * 5 + 1) % 12]
            x = _sample(i, "bass_swap", "bass_swap", rng)
            samples.append(dataclasses.replace(x, key=f"{a}:{b}:16:q2"))
        feats = torch.from_numpy(np.stack([x.seq.reshape(-1) for x in samples]))

        def rows_of(block: torch.Tensor) -> list[int]:
            return [i for i in range(len(samples)) if any(torch.equal(r, feats[i]) for r in block)]

        trained_on: dict[int, list[int]] = {}  # id(head) -> pares de entrenamiento
        tested: list[tuple[int, list[int]]] = []  # (id(head), pares elegidos)
        real_fit, real_choose = brain_training.fit_head, brain_training._choose

        def fit_spy(train_feats: torch.Tensor, *args: object, **kwargs: object) -> object:
            head = real_fit(train_feats, *args, **kwargs)
            trained_on[id(head)] = rows_of(train_feats)
            return head

        def choose_spy(head: object, test_feats: torch.Tensor, scores: np.ndarray) -> object:
            tested.append((id(head), rows_of(test_feats)))
            return real_choose(head, test_feats, scores)

        with patch.object(brain_training, "fit_head", fit_spy), patch.object(
            brain_training, "_choose", choose_spy
        ):
            picked, evaluated = held_out_picks(feats, samples)
        self.assertTrue(evaluated.all())
        self.assertTrue((picked >= 0).all())
        self.assertEqual(len(tested), len(samples))
        for head_id, test_rows in tested:
            train_songs = {
                song for j in trained_on[head_id] for song in brain_training._songs(samples[j])
            }
            for i in test_rows:
                self.assertFalse(set(brain_training._songs(samples[i])) & train_songs)

        # Si todos los pares comparten una canción, no hay nada independiente.
        hub = [dataclasses.replace(x, key=f"hub:s{i}:16:q2") for i, x in enumerate(samples)]
        _, none = held_out_picks(feats, hub)
        self.assertFalse(none.any())
        self.assertEqual(cross_validate(feats, hub)[0], 0)

    def test_train_on_real_saves_report_and_gates_brain_decides(self) -> None:
        rng = np.random.default_rng(1)
        samples = [_sample(i, "bass_swap", "bass_swap", rng) for i in range(12)]
        with tempfile.TemporaryDirectory() as tmp:
            service = DJBrainService(weights_path=Path(tmp) / "brain.pt")
            service.train_curriculum(epochs=1, num_samples=64, batch_size=32)
            report = train_on_real(service, samples)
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
            # Ni una hecha con el análisis anterior (otros compases y cues).
            old_analysis = dict(meta, analysis_version=meta["analysis_version"] - 1)
            service.metadata_path.write_text(json.dumps(old_analysis), encoding="utf-8")
            self.assertFalse(service.validated)
            service.metadata_path.write_text(json.dumps(meta), encoding="utf-8")
            self.assertTrue(service.validated)

            # Reentrenar con datos sintéticos invalida el informe real.
            service.train_curriculum(epochs=1, num_samples=64, batch_size=32)
            self.assertFalse(service.validated)

    def test_collect_samples_measures_brain_params_and_remeasures_when_they_change(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db, steps = _build_library(root, bpms=(120.0, 122.0))
            mixer = StemMixer(db, transition_bars=4)
            service = DJBrainService(weights_path=root / "brain.pt")
            service.train_curriculum(epochs=1, num_samples=64, batch_size=32)
            pairs = [(steps[0].track, steps[1].track)]
            cache = root / "dataset.npz"
            sample = collect_samples(mixer, pairs, cache, brain=service)[0]
            self.assertFalse(np.isnan(sample.params).any())
            measured = ~np.isnan(sample.param_scores)
            np.testing.assert_array_equal(measured, ~np.isnan(sample.scores))

            with patch.object(StemMixer, "evaluate_strategies") as never:
                collect_samples(mixer, pairs, cache, brain=service)
            never.assert_not_called()  # mismos parámetros: sirve la caché

            # Otra red predice otros parámetros: hay que volver a medir.
            service.train_curriculum(epochs=1, num_samples=64, batch_size=32, seed=7)
            fresh = collect_samples(mixer, pairs, cache, brain=service)[0]
            self.assertFalse(np.allclose(fresh.params, sample.params, atol=2e-3))

    def test_params_are_used_only_when_they_beat_the_defaults(self) -> None:
        rng = np.random.default_rng(2)
        with tempfile.TemporaryDirectory() as tmp:
            service = DJBrainService(weights_path=Path(tmp) / "brain.pt")
            service.train_curriculum(epochs=1, num_samples=64, batch_size=32)

            def with_params(sample: RealSample, delta: float) -> RealSample:
                from src.brain_training import _predicted_params

                params = _predicted_params(service, sample)
                assert params is not None
                return dataclasses.replace(
                    sample, params=params, param_scores=sample.scores + delta
                )

            base = [_sample(i, "bass_swap", "bass_swap", rng) for i in range(12)]
            better = [with_params(x, 0.05) for x in base]
            bass = np.full(12, STRATEGY_TO_IDX["bass_swap"])
            pairs, net, default = compare_params(service, better, bass)
            self.assertEqual(pairs, 12)
            assert net is not None and default is not None
            self.assertAlmostEqual(net - default, 0.05, places=4)
            # filter_sweep no usa parámetros: no cuenta para la comparación.
            sweep = np.full(12, STRATEGY_TO_IDX["filter_sweep"])
            self.assertEqual(compare_params(service, better, sweep)[0], 0)
            report = train_on_real(service, better)
            self.assertTrue(report.params_validated)
            self.assertTrue(service.params_validated)
            self.assertIn("solo con la red validada", report.summary)  # la red no ganó

            # Gana a los de por defecto, pero la red no está validada: no se usan.
            mixer = StemMixer(None, brain=service, brain_decides=True)  # type: ignore[arg-type]
            self.assertFalse(mixer.brain_params)
            meta = json.loads(service.metadata_path.read_text(encoding="utf-8"))
            service.metadata_path.write_text(
                json.dumps(dict(meta, validated=True)), encoding="utf-8"
            )
            mixer = StemMixer(None, brain=service, brain_decides=True)  # type: ignore[arg-type]
            self.assertTrue(mixer.brain_params)
            off = StemMixer(None, brain=service, brain_decides=False)  # type: ignore[arg-type]
            self.assertFalse(off.brain_params)

            worse = [with_params(x, -0.05) for x in base]
            self.assertFalse(train_on_real(service, worse).params_validated)
            unmeasured = train_on_real(service, base)
            self.assertEqual(unmeasured.params_pairs, 0)
            self.assertFalse(unmeasured.params_validated)
            self.assertIn("sin medir", unmeasured.summary)
            meta = json.loads(service.metadata_path.read_text(encoding="utf-8"))
            self.assertIsNone(meta["params_score"])  # NaN se guarda como null

    def test_report_only_validates_the_weights_it_was_made_with(self) -> None:
        rng = np.random.default_rng(3)
        samples = [_sample(i, "bass_swap", "bass_swap", rng) for i in range(12)]
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "brain.pt"
            service = DJBrainService(weights_path=weights)
            service.train_curriculum(epochs=1, num_samples=64, batch_size=32)
            train_on_real(service, samples)
            meta = json.loads(service.metadata_path.read_text(encoding="utf-8"))
            service.metadata_path.write_text(
                json.dumps(dict(meta, validated=True)), encoding="utf-8"
            )
            self.assertTrue(service.validated)
            self.assertTrue(DJBrainService(weights_path=weights).validated)  # recargada

            # Otro proceso guarda otro informe (otros pesos): este ya no vale.
            other = dict(meta, validated=True, weights_sha256="0" * 64)
            service.metadata_path.write_text(json.dumps(other), encoding="utf-8")
            self.assertFalse(service.validated)

            # Pesos cambiados en memoria sin guardar: tampoco vale.
            service.metadata_path.write_text(
                json.dumps(dict(meta, validated=True)), encoding="utf-8"
            )
            service.begin_weights_change()
            self.assertFalse(service.validated)


class TestPairKey(unittest.TestCase):
    def test_key_changes_with_analysis_version(self) -> None:
        a, b = _track(1), _track(2)
        old = pair_key(a, b, 16)
        newer = pair_key(dataclasses.replace(a, analysis_version=a.analysis_version + 1), b, 16)
        self.assertNotEqual(old, newer)
        self.assertTrue(old.startswith("h1:h2:16:"))

    def test_key_changes_with_manual_key_or_bpm(self) -> None:
        a, b = _track(1), _track(2)
        old = pair_key(a, b, 16)
        self.assertNotEqual(old, pair_key(dataclasses.replace(a, camelot_code="1A"), b, 16))
        self.assertNotEqual(old, pair_key(a, dataclasses.replace(b, bpm=b.bpm + 1.0), 16))


if __name__ == "__main__":
    unittest.main()
