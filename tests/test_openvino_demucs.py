"""Pruebas de la aceleración de HTDemucs con OpenVINO (modelo diminuto aleatorio)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from demucs.htdemucs import HTDemucs

from src.openvino_demucs import (
    _build_core_module,
    accelerate_with_openvino,
    openvino_devices_available,
    split_forward,
)
from src.separator import StemSeparator


def _tiny_model() -> HTDemucs:
    torch.manual_seed(0)
    return HTDemucs(
        sources=["drums", "bass", "other", "vocals"],
        samplerate=8000,
        segment=2,
        channels=8,
        depth=3,
        nfft=512,
        t_layers=1,
        bottom_channels=0,
        dconv_mode=0,
    ).eval()


class TestOpenVINODemucs(unittest.TestCase):
    def test_split_forward_matches_original(self) -> None:
        model = _tiny_model()
        mix = torch.randn(1, 2, int(model.segment * model.samplerate)) * 0.1
        core = _build_core_module(model)
        with torch.no_grad():
            expected = model(mix)
            result = split_forward(model, mix, lambda x, xt: core(x, xt))
        self.assertTrue(torch.allclose(result, expected, atol=1e-5))

    @unittest.skipUnless("openvino-cpu" in openvino_devices_available(), "OpenVINO no instalado")
    def test_openvino_forward_matches_pytorch(self) -> None:
        model = _tiny_model()
        mix = torch.randn(1, 2, int(model.segment * model.samplerate)) * 0.1
        with torch.no_grad():
            expected = model(mix)
        with tempfile.TemporaryDirectory() as tmp, \
                patch("src.openvino_demucs.OPENVINO_CACHE_DIR", Path(tmp)):
            accelerate_with_openvino(model, "openvino-cpu", name="tiny")
            with torch.no_grad():
                result = model(mix)
                # Otra longitud: vuelve al forward original de PyTorch
                short = model(mix[..., :4000])
            self.assertTrue(any(Path(tmp).glob("tiny_0_*.xml")))
        rel = float((result - expected).abs().max() / expected.abs().max())
        self.assertLess(rel, 1e-3)
        self.assertEqual(short.shape[-1], 4000)

    def test_separator_falls_back_to_cpu_when_openvino_fails(self) -> None:
        separator = StemSeparator.__new__(StemSeparator)
        separator.model_name = "htdemucs"
        separator.device = "openvino-gpu"
        separator._model = None
        self.assertEqual(separator.torch_device, "cpu")
        with patch("demucs.pretrained.get_model", return_value=_tiny_model()), \
                patch("src.openvino_demucs.accelerate_with_openvino",
                      side_effect=RuntimeError("sin GPU")):
            separator._load_model()
        self.assertEqual(separator.device, "cpu")


if __name__ == "__main__":
    unittest.main()
