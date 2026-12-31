"""Aceleración de HTDemucs con OpenVINO (GPU integrada Intel Arc o CPU).

OpenVINO no admite números complejos, y HTDemucs calcula dentro de su
`forward` un STFT y un ISTFT complejos. Por eso el modelo se parte en tres:

1. En la CPU, con PyTorch: espectrograma de la mezcla y normalización de las
   dos entradas (espectral y temporal).
2. En el dispositivo de OpenVINO: la red completa (codificadores, transformer
   cruzado y decodificadores), que es casi todo el cálculo.
3. En la CPU: desnormalización, máscara e ISTFT, y suma de las dos ramas.

Las normalizaciones se quedan fuera de la red porque son reducciones sobre
millones de valores que pierden precisión en fp16. El resultado coincide con
el `forward` original de Demucs (error relativo ~0,4 % en la GPU, inaudible).

La NPU (Intel AI Boost) se probó y no se ofrece: compila en ~3,5 minutos, no es
más rápida que la CPU y devuelve stems con un error relativo del ~34 %.
"""

from __future__ import annotations

import functools
import logging
import types
from pathlib import Path
from typing import Any

import numpy as np

from src.config import DATA_DIR

logger = logging.getLogger(__name__)

OPENVINO_DEVICES = {"openvino-gpu": "GPU", "openvino-cpu": "CPU"}
OPENVINO_CACHE_DIR: Path = DATA_DIR / "openvino"


@functools.lru_cache(maxsize=1)
def openvino_devices_available() -> list[str]:
    """Dispositivos de OpenVINO utilizables (p. ej. `['openvino-gpu', 'openvino-cpu']`).

    Se calcula una vez por proceso: preguntar a OpenVINO por el hardware es lento.
    """
    try:
        import openvino as ov
    except ImportError:
        return []
    found = set(ov.Core().available_devices)
    return [name for name, dev in OPENVINO_DEVICES.items() if dev in found]


def _build_core_module(model: Any) -> Any:
    """Módulo PyTorch con solo la parte neuronal de HTDemucs (entradas normalizadas)."""
    import torch
    from einops import rearrange

    class HTDemucsCore(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(self, x: Any, xt: Any) -> tuple[Any, Any]:
            m = self.m
            saved: list[Any] = []
            saved_t: list[Any] = []
            lengths: list[int] = []
            lengths_t: list[int] = []
            for idx, encode in enumerate(m.encoder):
                lengths.append(x.shape[-1])
                inject = None
                if idx < len(m.tencoder):
                    lengths_t.append(xt.shape[-1])
                    tenc = m.tencoder[idx]
                    xt = tenc(xt)
                    if not tenc.empty:
                        saved_t.append(xt)
                    else:
                        inject = xt
                x = encode(x, inject)
                if idx == 0 and m.freq_emb is not None:
                    frs = torch.arange(x.shape[-2], device=x.device)
                    emb = m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                    x = x + m.freq_emb_scale * emb
                saved.append(x)
            if m.crosstransformer:
                if m.bottom_channels:
                    f = x.shape[2]
                    x = rearrange(x, "b c f t-> b c (f t)")
                    x = m.channel_upsampler(x)
                    x = rearrange(x, "b c (f t)-> b c f t", f=f)
                    xt = m.channel_upsampler_t(xt)
                x, xt = m.crosstransformer(x, xt)
                if m.bottom_channels:
                    x = rearrange(x, "b c f t-> b c (f t)")
                    x = m.channel_downsampler(x)
                    x = rearrange(x, "b c (f t)-> b c f t", f=f)
                    xt = m.channel_downsampler_t(xt)
            offset = m.depth - len(m.tdecoder)
            for idx, decode in enumerate(m.decoder):
                x, pre = decode(x, saved.pop(-1), lengths.pop(-1))
                if idx >= offset:
                    tdec = m.tdecoder[idx - offset]
                    length_t = lengths_t.pop(-1)
                    if tdec.empty:
                        xt, _ = tdec(pre[:, :, 0], None, length_t)
                    else:
                        xt, _ = tdec(xt, saved_t.pop(-1), length_t)
            return x, xt

    return HTDemucsCore(model).eval()


def _prepare_inputs(model: Any, mix: Any) -> tuple[Any, ...]:
    """Espectrograma y normalización en la CPU (parte 1)."""
    z = model._spec(mix)
    mag = model._magnitude(z)
    mean = mag.mean(dim=(1, 2, 3), keepdim=True)
    std = mag.std(dim=(1, 2, 3), keepdim=True)
    meant = mix.mean(dim=(1, 2), keepdim=True)
    stdt = mix.std(dim=(1, 2), keepdim=True)
    x = (mag - mean) / (1e-5 + std)
    xt = (mix - meant) / (1e-5 + stdt)
    return z, x, xt, mean, std, meant, stdt


def _finish(model: Any, mix: Any, z: Any, x: Any, xt: Any, stats: tuple[Any, ...]) -> Any:
    """Desnormalización, máscara e ISTFT en la CPU (parte 3)."""
    mean, std, meant, stdt = stats
    batch, _, freqs, frames = z.shape
    sources = len(model.sources)
    length = mix.shape[-1]
    x = x.view(batch, sources, -1, freqs, frames) * std[:, None] + mean[:, None]
    xt = xt.view(batch, sources, -1, length) * stdt[:, None] + meant[:, None]
    return xt + model._ispec(model._mask(z, x), length)


def split_forward(model: Any, mix: Any, run_core: Any) -> Any:
    """`forward` de HTDemucs (evaluación) con la red delegada en `run_core(x, xt)`."""
    z, x, xt, *stats = _prepare_inputs(model, mix)
    out_x, out_xt = run_core(x, xt)
    return _finish(model, mix, z, out_x, out_xt, tuple(stats))


def _segment_shapes(model: Any) -> tuple[tuple[int, ...], tuple[int, ...]]:
    import torch

    length = int(model.segment * model.samplerate)
    with torch.no_grad():
        _, x, xt, *_ = _prepare_inputs(model, torch.zeros(1, model.audio_channels, length))
    return tuple(x.shape), tuple(xt.shape)


def compile_core(
    model: Any,
    device: str,
    name: str = "htdemucs",
    cache_dir: Path | None = None,
) -> Any:
    """Convierte (o lee de la caché) la red de HTDemucs y la compila en `device`."""
    import openvino as ov
    import torch

    x_shape, xt_shape = _segment_shapes(model)
    cache_dir = cache_dir or OPENVINO_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    ir_path = cache_dir / f"{name}_{x_shape[-1]}x{xt_shape[-1]}.xml"
    core = ov.Core()
    core.set_property({"CACHE_DIR": str(cache_dir / "kernels")})
    if ir_path.is_file():
        ov_model = core.read_model(str(ir_path))
    else:
        logger.info("Convirtiendo la red de Demucs a OpenVINO (solo la primera vez)...")
        example = (torch.zeros(x_shape), torch.zeros(xt_shape))
        with torch.no_grad():
            # check_trace=False: los nombres internos cambian entre trazados y el
            # chequeo de PyTorch los toma por grafos distintos.
            traced = torch.jit.trace(_build_core_module(model), example, check_trace=False)
        ov_model = ov.convert_model(traced, example_input=example, input=[x_shape, xt_shape])
        ov.save_model(ov_model, str(ir_path))
    return core.compile_model(ov_model, OPENVINO_DEVICES.get(device, device))


def accelerate_with_openvino(model: Any, device: str, name: str = "htdemucs") -> Any:
    """Sustituye el `forward` de cada HTDemucs de `model` por la versión OpenVINO.

    `model` puede ser un `BagOfModels` o un `HTDemucs`; se modifica en el sitio y
    se devuelve. Un segmento con otra forma (no debería ocurrir con
    `apply_model`) usa el `forward` original de PyTorch.
    """
    import torch
    from demucs.htdemucs import HTDemucs

    try:
        import openvino  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "OpenVINO no está instalado. Para usar la GPU Intel instala "
            "las dependencias opcionales: pip install -r requirements-intel.txt"
        ) from exc

    members = getattr(model, "models", [model])
    for index, member in enumerate(members):
        if not isinstance(member, HTDemucs):
            raise ValueError(f"OpenVINO solo acelera HTDemucs, no {type(member).__name__}.")
        compiled = compile_core(member, device, name=f"{name}_{index}")
        expected = _segment_shapes(member)
        original_forward = member.forward

        def run_core(x: Any, xt: Any, _compiled: Any = compiled) -> tuple[Any, Any]:
            outputs = _compiled((x.numpy(), xt.numpy()))
            out_x, out_xt = (torch.from_numpy(np.asarray(o)) for o in outputs.values())
            return out_x, out_xt

        def forward(
            self: Any,
            mix: Any,
            _run: Any = run_core,
            _orig: Any = original_forward,
            _shapes: Any = expected,
        ) -> Any:
            mix = mix.float().cpu()
            if tuple(mix.shape) != (1, _shapes[1][1], _shapes[1][2]):
                return _orig(mix)
            return split_forward(self, mix, _run)

        member.forward = types.MethodType(forward, member)
    return model
