"""Módulo 2: Separación y Caché de Stems mediante Demucs (`htdemucs`)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.config import (
    DEFAULT_DEMUCS_MODEL,
    DEFAULT_STEMS_CACHE_DIR,
    STEM_NAMES,
    STEM_TARGET_PEAK_DB,
)
from src.db import DatabaseManager, StemCacheRecord, TrackMetadata

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SeparationSummary:
    """Resumen de ejecución del procesamiento batch de stems."""

    total_tracks: int
    separated: int
    skipped_cached: int
    failed: int


def select_compute_device(preferred: str | None = None) -> str:
    """Selecciona el mejor dispositivo: CUDA, MPS (Apple), GPU Intel vía OpenVINO o CPU."""
    if preferred is not None:
        return preferred

    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    from src.openvino_demucs import openvino_devices_available

    if "openvino-gpu" in openvino_devices_available():
        return "openvino-gpu"
    return "cpu"


def peak_normalize_audio(
    audio: np.ndarray,
    target_peak_db: float = STEM_TARGET_PEAK_DB,
) -> np.ndarray:
    """Normaliza un tensor de audio (canales, muestras) o (muestras,) a `target_peak_db`."""
    arr = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak <= 1e-9:
        return arr

    target_linear = float(10.0 ** (target_peak_db / 20.0))
    gain = target_linear / peak
    return (arr * gain).astype(np.float32)


def normalize_stems_jointly(
    stems: dict[str, np.ndarray],
    target_peak_db: float = STEM_TARGET_PEAK_DB,
) -> dict[str, np.ndarray]:
    """Normaliza los 4 stems con una ganancia compartida preservando el balance original."""
    arrays = {name: np.asarray(audio, dtype=np.float32) for name, audio in stems.items()}
    peaks = [float(np.max(np.abs(a))) for a in arrays.values() if a.size > 0]
    if arrays:
        min_len = min(a.shape[-1] for a in arrays.values())
        mix_sum = sum(a[..., :min_len] for a in arrays.values())
        peaks.append(float(np.max(np.abs(mix_sum))))
    max_peak = max(peaks) if peaks else 0.0
    if max_peak <= 1e-9:
        return arrays

    target_linear = float(10.0 ** (target_peak_db / 20.0))
    gain = target_linear / max_peak
    return {name: (audio * gain).astype(np.float32) for name, audio in arrays.items()}


def stems_exist_on_disk(record: StemCacheRecord | None) -> bool:
    """Verifica que el registro exista y los 4 archivos WAV estén presentes en disco."""
    if record is None:
        return False
    paths = (
        Path(record.vocals_path),
        Path(record.drums_path),
        Path(record.bass_path),
        Path(record.other_path),
    )
    return all(p.is_file() and p.stat().st_size > 0 for p in paths)


class StemSeparator:
    """Separa pistas en 4 stems normalizados y los cachea por hash en disco y SQLite."""

    def __init__(
        self,
        db: DatabaseManager,
        cache_dir: Path | str = DEFAULT_STEMS_CACHE_DIR,
        model_name: str = DEFAULT_DEMUCS_MODEL,
        device: str | None = None,
        target_peak_db: float = STEM_TARGET_PEAK_DB,
    ) -> None:
        self.db = db
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.device = select_compute_device(device)
        self.target_peak_db = target_peak_db
        self._model: Any = None

    def _load_model(self) -> Any:
        """Carga perezosamente el modelo Demucs en el dispositivo seleccionado."""
        if self._model is not None:
            return self._model

        try:
            from demucs.pretrained import get_model
        except ImportError as exc:
            raise RuntimeError(
                "Falta 'demucs' (y 'torch'/'torchaudio') para separar stems. "
                "Instala las dependencias con: pip install -r requirements.txt"
            ) from exc

        logger.info("Cargando modelo Demucs '%s' en %s", self.model_name, self.device)
        model = get_model(self.model_name)
        model.to(self.torch_device)
        model.eval()
        if self.device.startswith("openvino-"):
            from src.openvino_demucs import accelerate_with_openvino

            try:
                accelerate_with_openvino(model, self.device, name=self.model_name)
            except Exception as exc:  # noqa: BLE001 - cualquier fallo de OpenVINO
                logger.warning("OpenVINO no pudo acelerar Demucs (%s); se usa la CPU.", exc)
                model = get_model(self.model_name)
                model.eval()
                self.device = "cpu"
        self._model = model
        return self._model

    @property
    def torch_device(self) -> str:
        """Dispositivo de PyTorch: con OpenVINO, los tensores se quedan en la CPU."""
        return "cpu" if self.device.startswith("openvino-") else self.device

    def _run_demucs_inference(self, audio_path: Path) -> tuple[dict[str, np.ndarray], int]:
        """Ejecuta la inferencia de Demucs sobre una pista y devuelve stems por nombre."""
        try:
            import soundfile as sf
            import torch
            from demucs.apply import apply_model
            from demucs.audio import convert_audio
        except ImportError as exc:
            raise RuntimeError(
                "Faltan dependencias ('demucs', 'torch', 'soundfile') para inferencia. "
                "Instala las dependencias con: pip install -r requirements.txt"
            ) from exc

        model = self._load_model()
        waveform_np, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        # sf.read retorna (samples, channels); Demucs espera (channels, samples)
        wav_tensor = torch.from_numpy(waveform_np.T).contiguous()
        wav_tensor = convert_audio(
            wav_tensor,
            sr,
            model.samplerate,
            model.audio_channels,
        )

        with torch.no_grad():
            sources = apply_model(
                model,
                wav_tensor.unsqueeze(0),
                device=self.torch_device,
                split=True,
                overlap=0.25,
                progress=False,
            )[0]

        sources_np = sources.cpu().numpy()
        stems: dict[str, np.ndarray] = {}
        for idx, source_name in enumerate(model.sources):
            if source_name in STEM_NAMES:
                stems[source_name] = sources_np[idx]

        return stems, int(model.samplerate)

    @staticmethod
    def _write_stem_wav(path: Path, stem_audio: np.ndarray, sample_rate: int) -> None:
        """Escribe un stem normalizado en WAV PCM 24-bit."""
        try:
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError(
                "Falta 'soundfile' para exportar stems WAV. "
                "Instala las dependencias con: pip install -r requirements.txt"
            ) from exc

        # stem_audio tiene forma (channels, samples) -> transponer a (samples, channels)
        data = stem_audio.T if stem_audio.ndim == 2 else stem_audio
        sf.write(str(path), data, sample_rate, subtype="PCM_24")

    def separate_track(self, track: TrackMetadata, force: bool = False) -> StemCacheRecord:
        """Separa y cachea los 4 stems de una pista indexada."""
        if track.id is None:
            raise ValueError("La pista debe estar persistida en SQLite (track.id requerido).")

        existing = self.db.get_stems_by_hash(track.file_hash)
        if (
            not force
            and existing is not None
            and existing.model_name == self.model_name
            and stems_exist_on_disk(existing)
        ):
            return existing

        source_path = Path(track.file_path)
        if not source_path.is_file():
            raise FileNotFoundError(f"No se encontró el archivo de audio original: {source_path}")

        track_cache_dir = (self.cache_dir / track.file_hash).resolve()
        track_cache_dir.mkdir(parents=True, exist_ok=True)

        raw_stems, stem_sr = self._run_demucs_inference(source_path)
        missing = [name for name in STEM_NAMES if name not in raw_stems]
        if missing:
            raise RuntimeError(f"El modelo {self.model_name} no generó los stems: {missing}")

        normalized_stems = normalize_stems_jointly(raw_stems, self.target_peak_db)
        stem_paths: dict[str, Path] = {}
        for stem_name in STEM_NAMES:
            out_path = track_cache_dir / f"{stem_name}.wav"
            self._write_stem_wav(out_path, normalized_stems[stem_name], stem_sr)
            stem_paths[stem_name] = out_path

        record = StemCacheRecord(
            track_id=track.id,
            file_hash=track.file_hash,
            model_name=self.model_name,
            cache_dir=str(track_cache_dir),
            vocals_path=str(stem_paths["vocals"]),
            drums_path=str(stem_paths["drums"]),
            bass_path=str(stem_paths["bass"]),
            other_path=str(stem_paths["other"]),
            sample_rate=stem_sr,
            normalized_peak_db=self.target_peak_db,
        )
        rec_id = self.db.upsert_stems_cache(record)
        saved = self.db.get_stems_by_hash(track.file_hash)
        if saved is not None:
            return saved
        return StemCacheRecord(**{**record.__dict__, "id": rec_id})

    def process_pending_tracks(
        self,
        force: bool = False,
        on_progress: Callable[[TrackMetadata, str], None] | None = None,
    ) -> SeparationSummary:
        """Ejecuta la separación en batch sobre las pistas indexadas en SQLite."""
        tracks = self.db.list_tracks()
        separated = 0
        skipped_cached = 0
        failed = 0

        for track in tracks:
            try:
                existing = self.db.get_stems_by_hash(track.file_hash)
                if (
                    not force
                    and existing is not None
                    and existing.model_name == self.model_name
                    and stems_exist_on_disk(existing)
                ):
                    skipped_cached += 1
                    if on_progress:
                        on_progress(track, "cached")
                    continue

                self.separate_track(track, force=force)
                separated += 1
                if on_progress:
                    on_progress(track, "separated")
            except Exception as exc:
                failed += 1
                logger.exception("Error separando stems para %s: %s", track.file_name, exc)
                if on_progress:
                    on_progress(track, f"failed: {exc}")

        return SeparationSummary(
            total_tracks=len(tracks),
            separated=separated,
            skipped_cached=skipped_cached,
            failed=failed,
        )
