"""Pruebas unitarias para la red neuronal DeepDJTransitionNet (`src/dj_brain.py`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.dj_brain import (
    DJBrainService,
    DeepDJTransitionNet,
    STRATEGY_ORDER,
    build_context_vector,
    extract_stem_energy_matrix,
    verify_neural_networks,
)


class TestDJBrain(unittest.TestCase):
    def test_deep_dj_net_architecture_and_gradients(self) -> None:
        net = DeepDJTransitionNet()
        self.assertGreater(net.count_parameters(), 8_000_000)

        seq = torch.randn(2, 16, 4)
        ctx = torch.randn(2, 20)
        logits, params, acts = net(seq, ctx)
        self.assertEqual(logits.shape, (2, len(STRATEGY_ORDER)))
        self.assertEqual(params.shape, (2, 3))
        self.assertEqual(len(acts), 7)

        (logits.sum() + params.sum()).backward()
        for p in net.parameters():
            self.assertIsNotNone(p.grad)
            assert p.grad is not None
            self.assertTrue(bool(torch.isfinite(p.grad).all().item()))

    def test_train_save_load_and_predict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "dj_brain.pt"
            service = DJBrainService(weights_path=weights)
            report = service.train_curriculum(epochs=8, num_samples=256, batch_size=32)
            self.assertTrue(weights.is_file())
            self.assertGreater(report.param_count, 8_000_000)
            self.assertGreater(report.val_accuracy, 0.7)

            # Cargar en nueva instancia y predecir
            reloaded = DJBrainService(weights_path=weights)
            stems_mock = {
                k: np.ones((2, 800), dtype=np.float32) * 0.2
                for k in ("vocals", "drums", "bass", "other")
            }
            mat_a = extract_stem_energy_matrix(stems_mock)
            mat_b = mat_a.copy()
            ctx = build_context_vector(
                bpm_a=124.0,
                bpm_b=124.0,
                beatmatch_rate=1.0,
                can_beatmatch=True,
                camelot_dist=0.0,
                harmonic_ok=True,
                energy_a=6,
                energy_b=6,
                vox_a_ratio=0.15,
                vox_b_ratio=0.15,
                drums_a_ratio=0.6,
                drums_b_ratio=0.6,
                bass_a_ratio=0.5,
                bass_b_ratio=0.5,
                rms_ratio_b_to_a=1.0,
            )
            self.assertTrue(reloaded.is_trained)
            pred = reloaded.predict(mat_a, mat_b, ctx)
            assert pred is not None
            self.assertIn(pred.strategy_name, STRATEGY_ORDER)
            self.assertAlmostEqual(sum(pred.probabilities.values()), 1.0, places=2)
            self.assertTrue(0.40 <= pred.swap_point <= 0.80)
            self.assertTrue(0.20 <= pred.ducking_depth <= 0.75)

    def test_training_is_reproducible_with_same_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reports = [
                DJBrainService(weights_path=Path(tmp) / f"b{i}.pt").train_curriculum(
                    epochs=2, num_samples=128, batch_size=32, seed=7
                )
                for i in range(2)
            ]
            self.assertEqual(reports[0].train_loss, reports[1].train_loss)
            self.assertEqual(reports[0].val_accuracy, reports[1].val_accuracy)

    def test_untrained_brain_never_trains_on_predict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "dj_brain.pt"
            service = DJBrainService(weights_path=weights)
            self.assertFalse(service.is_trained)
            mat = np.zeros((8, 4), dtype=np.float32)
            self.assertIsNone(service.predict(mat, mat, np.zeros(20, dtype=np.float32)))
            self.assertFalse(weights.exists())

    def test_loads_legacy_checkpoint_with_reward_head(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "dj_brain.pt"
            state = DeepDJTransitionNet().state_dict()
            state["reward_head.weight"] = torch.zeros(1, 256)
            state["reward_head.bias"] = torch.zeros(1)
            torch.save(state, weights)
            self.assertTrue(DJBrainService(weights_path=weights).is_trained)

    def test_verify_neural_networks_dj_net_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep = verify_neural_networks(weights_path=Path(tmp) / "none.pt")
            self.assertTrue(rep.dj_net_ok)
            self.assertTrue(rep.dj_net_grad_ok)
            self.assertGreater(rep.dj_net_params, 8_000_000)


if __name__ == "__main__":
    unittest.main()
