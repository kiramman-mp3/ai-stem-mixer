"""Módulo 1: Ingesta y Extracción de Metadatos Musicales."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from src.config import (
    ANALYSIS_SAMPLE_RATE,
    BEATS_PER_BAR,
    DEFAULT_INTRO_BARS,
    DEFAULT_OUTRO_BARS,
    MAX_BPM,
    MAX_INTRO_BARS,
    MAX_OUTRO_BARS,
    MIN_BPM,
    SUPPORTED_AUDIO_EXTENSIONS,
)
from src.db import DatabaseManager, TrackMetadata

logger = logging.getLogger(__name__)

# Perfiles tonales de Krumhansl-Schmuckler (C, C#, D, D#, E, F, F#, G, G#, A, A#, B)
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)

_PITCH_CLASSES: tuple[str, ...] = (
    "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"
)

_CAMELOT_MAJOR: dict[str, str] = {
    "B": "1B",
    "F#": "2B",
    "C#": "3B",
    "Ab": "4B",
    "Eb": "5B",
    "Bb": "6B",
    "F": "7B",
    "C": "8B",
    "G": "9B",
    "D": "10B",
    "A": "11B",
    "E": "12B",
}

_CAMELOT_MINOR: dict[str, str] = {
    "Ab": "1A",
    "Eb": "2A",
    "Bb": "3A",
    "F": "4A",
    "C": "5A",
    "G": "6A",
    "D": "7A",
    "A": "8A",
    "E": "9A",
    "B": "10A",
    "F#": "11A",
    "C#": "12A",
}


@dataclass(frozen=True, slots=True)
class ScanSummary:
    """Resumen de ejecución del escaneo de biblioteca."""

    total_files: int
    analyzed: int
    skipped_cached: int
    failed: int


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calcula el hash SHA-256 de un archivo para identificarlo de forma única."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def discover_audio_files(
    directory: Path | str,
    extensions: Iterable[str] = SUPPORTED_AUDIO_EXTENSIONS,
) -> list[Path]:
    """Escanea recursivamente un directorio buscando archivos de audio válidos."""
    root = Path(directory)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"El directorio no existe o no es válido: {root}")

    valid_exts = {ext.lower() for ext in extensions}
    files = [
        p.resolve()
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in valid_exts
    ]
    return sorted(files)


def estimate_key_from_chroma(chroma_mean: np.ndarray) -> tuple[str, str]:
    """Estima la tonalidad musical y su código Camelot desde un vector chroma de 12 bins."""
    chroma = np.asarray(chroma_mean, dtype=np.float64).reshape(12)
    if np.allclose(chroma, 0.0):
        return "C major", "8B"

    chroma_norm = (chroma - chroma.mean()) / (chroma.std() + 1e-12)
    best_corr = -np.inf
    best_key = "C major"
    best_camelot = "8B"

    for shift, pitch in enumerate(_PITCH_CLASSES):
        rotated = np.roll(chroma_norm, -shift)

        major_norm = (_MAJOR_PROFILE - _MAJOR_PROFILE.mean()) / _MAJOR_PROFILE.std()
        major_corr = float(np.dot(rotated, major_norm) / 12.0)
        if major_corr > best_corr:
            best_corr = major_corr
            best_key = f"{pitch} major"
            best_camelot = _CAMELOT_MAJOR[pitch]

        minor_norm = (_MINOR_PROFILE - _MINOR_PROFILE.mean()) / _MINOR_PROFILE.std()
        minor_corr = float(np.dot(rotated, minor_norm) / 12.0)
        if minor_corr > best_corr:
            best_corr = minor_corr
            best_key = f"{pitch} minor"
            best_camelot = _CAMELOT_MINOR[pitch]

    return best_key, best_camelot


def normalize_bpm(bpm: float, min_bpm: float = MIN_BPM, max_bpm: float = MAX_BPM) -> float:
    """Ajusta estimaciones de tempo a un rango DJ estándar evitando mitades/dobles."""
    if bpm <= 0.0:
        return 120.0
    adjusted = float(bpm)
    while adjusted < min_bpm:
        adjusted *= 2.0
    while adjusted > max_bpm:
        adjusted /= 2.0
    return round(adjusted, 2)


def refine_bpm_from_beats(beat_times: list[float] | np.ndarray) -> float | None:
    """Calcula el tempo exacto ajustando una recta a la rejilla de beats.

    `librosa.beat.beat_track` devuelve el tempo en pasos discretos (por ejemplo
    95.70 o 99.38 a 22050 Hz), con errores de hasta un 2%. En una transición de
    16 compases ese error desfasa las baterías cientos de milisegundos. Los beats
    individuales sí siguen el tempo real, así que se numera cada beat (tolerando
    beats perdidos) y se ajusta tiempo = t0 + índice * periodo por mínimos cuadrados.
    Devuelve None si no hay beats suficientes.
    """
    beats = np.asarray(beat_times, dtype=np.float64)
    if beats.size < 8:
        return None
    ibi = np.diff(beats)
    median = float(np.median(ibi))
    if median <= 0.0:
        return None
    steady = ibi[np.abs(ibi - median) < 0.15 * median]
    if steady.size < 4:
        return None
    period = float(steady.mean())
    for _ in range(2):
        index = np.round((beats - beats[0]) / period)
        slope, _intercept = np.polyfit(index, beats, 1)
        if slope <= 0.0:
            return None
        period = float(slope)
    return 60.0 / period


def compute_downbeats(beat_grid: list[float], beats_per_bar: int = BEATS_PER_BAR) -> list[float]:
    """Extrae los timestamps de inicio de compás a partir de la rejilla de beats."""
    if not beat_grid:
        return []
    return [round(float(beat_grid[i]), 4) for i in range(0, len(beat_grid), beats_per_bar)]


def estimate_vocal_presence(
    y: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
) -> float:
    """Estima densidad vocal [0.0, 1.0] en un tramo usando energía en 300-3400 Hz."""
    start_idx = max(0, int(start_sec * sr))
    end_idx = min(len(y), int(end_sec * sr))
    if end_idx <= start_idx + 256:
        return 0.0

    segment = np.asarray(y[start_idx:end_idx], dtype=np.float64)
    total_energy = float(np.sum(segment ** 2))
    if total_energy <= 1e-12:
        return 0.0

    spectrum = np.abs(np.fft.rfft(segment)) ** 2
    freqs = np.fft.rfftfreq(len(segment), d=1.0 / sr)
    vocal_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    vocal_energy = float(np.sum(spectrum[vocal_mask]))
    full_energy = float(np.sum(spectrum)) + 1e-12
    ratio = vocal_energy / full_energy
    return round(float(np.clip(ratio, 0.0, 1.0)), 4)


def detect_phrase_boundaries(
    y: np.ndarray,
    sr: int,
    downbeats: list[float],
    phrase_bars: int = 8,
) -> list[float]:
    """Detecta límites estructurales (verso/coro/breakdown) alineados a frases de 8 compases."""
    if len(downbeats) < phrase_bars + 2:
        return [round(float(t), 4) for t in downbeats[::phrase_bars]] if downbeats else []

    try:
        import librosa

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        features = np.vstack([librosa.util.normalize(mfcc), librosa.util.normalize(chroma)])
        db_frames = librosa.time_to_frames(np.asarray(downbeats), sr=sr)
        db_frames = np.clip(db_frames, 0, max(0, features.shape[1] - 1))
        synced = librosa.util.sync(features, db_frames, aggregate=np.median)
        k = max(2, min(8, synced.shape[1] // phrase_bars))
        bounds = librosa.segment.agglomerative(synced, k=k)
        # Ajustar cada límite al múltiplo más cercano de 4/8 compases
        snapped: list[float] = []
        for idx in sorted(set(int(b) for b in bounds)):
            if 0 <= idx < len(downbeats):
                aligned_idx = int(round(idx / 4.0) * 4)
                aligned_idx = max(0, min(len(downbeats) - 1, aligned_idx))
                val = round(float(downbeats[aligned_idx]), 4)
                if not snapped or abs(val - snapped[-1]) >= 4.0:
                    snapped.append(val)
        return snapped
    except Exception:
        return [round(float(downbeats[i]), 4) for i in range(0, len(downbeats), phrase_bars)]


def detect_intro_outro(
    y: np.ndarray,
    sr: int,
    duration_sec: float,
    downbeats: list[float],
    bpm: float,
) -> tuple[float, float, float, float, float, float]:
    """Detecta ventanas de Intro (16-32 compases baja voz) y Outro (últimos 16-32 compases)."""
    bar_duration = (60.0 / max(bpm, 1.0)) * BEATS_PER_BAR

    if len(downbeats) >= DEFAULT_INTRO_BARS + 1:
        intro_start = downbeats[0]
        candidate_16 = downbeats[DEFAULT_INTRO_BARS]
        candidate_32 = (
            downbeats[MAX_INTRO_BARS]
            if len(downbeats) > MAX_INTRO_BARS
            else downbeats[-1]
        )
        vocal_16 = estimate_vocal_presence(y, sr, intro_start, candidate_16)
        vocal_32 = estimate_vocal_presence(y, sr, intro_start, candidate_32)
        if vocal_32 <= 0.45 and candidate_32 < duration_sec * 0.45:
            intro_end = candidate_32
            vocal_intro = vocal_32
        else:
            intro_end = candidate_16
            vocal_intro = vocal_16
    else:
        intro_start = 0.0
        intro_end = min(duration_sec * 0.25, DEFAULT_INTRO_BARS * bar_duration)
        vocal_intro = estimate_vocal_presence(y, sr, intro_start, intro_end)

    if len(downbeats) >= DEFAULT_OUTRO_BARS + 1:
        outro_end = duration_sec
        idx_16 = max(0, len(downbeats) - DEFAULT_OUTRO_BARS)
        idx_32 = max(0, len(downbeats) - MAX_OUTRO_BARS)
        cand_16_start = downbeats[idx_16]
        cand_32_start = downbeats[idx_32]
        vocal_16_out = estimate_vocal_presence(y, sr, cand_16_start, outro_end)
        vocal_32_out = estimate_vocal_presence(y, sr, cand_32_start, outro_end)
        if vocal_32_out <= 0.45 and cand_32_start > intro_end:
            outro_start = cand_32_start
            vocal_outro = vocal_32_out
        else:
            outro_start = cand_16_start
            vocal_outro = vocal_16_out
    else:
        outro_end = duration_sec
        outro_window = min(duration_sec * 0.25, DEFAULT_OUTRO_BARS * bar_duration)
        outro_start = max(intro_end, duration_sec - outro_window)
        vocal_outro = estimate_vocal_presence(y, sr, outro_start, outro_end)

    return (
        round(float(intro_start), 4),
        round(float(intro_end), 4),
        round(float(outro_start), 4),
        round(float(outro_end), 4),
        vocal_intro,
        vocal_outro,
    )


class AudioAnalyzer:
    """Analizador DSP offline de pistas musicales para DJ automático."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    @staticmethod
    def _load_audio(file_path: Path) -> tuple[np.ndarray, int, float, int]:
        """Carga audio mono para análisis DSP y lee metadatos nativos del archivo."""
        try:
            import librosa
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError(
                "Faltan dependencias de audio ('librosa' y 'soundfile'). "
                "Instala las dependencias con: pip install -r requirements.txt"
            ) from exc

        info = sf.info(str(file_path))
        native_sr = int(info.samplerate)
        duration_sec = float(info.duration)
        y, sr = librosa.load(str(file_path), sr=ANALYSIS_SAMPLE_RATE, mono=True)
        return np.asarray(y, dtype=np.float32), int(sr), duration_sec, native_sr

    def analyze_file(
        self,
        file_path: Path | str,
        force: bool = False,
        bpm_hint: float | None = None,
    ) -> TrackMetadata:
        """Analiza un archivo de audio, extrae metadatos y los persiste en SQLite.

        `bpm_hint` es el tempo del que parte el seguimiento de beats. Sirve para
        corregir errores de proporción (3:2, 2:1) que el análisis automático no
        distingue: con la pista correcta, librosa encuentra la rejilla verdadera.
        """
        path = Path(file_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Archivo no encontrado: {path}")

        file_hash = compute_file_sha256(path)
        if not force:
            existing = self.db.get_track_by_hash(file_hash)
            if existing is not None:
                return existing

        try:
            import librosa
        except ImportError as exc:
            raise RuntimeError(
                "Falta 'librosa' para el análisis musical. "
                "Instala las dependencias con: pip install -r requirements.txt"
            ) from exc

        y, sr, duration_sec, native_sr = self._load_audio(path)
        if duration_sec <= 0.0 or len(y) == 0:
            raise ValueError(f"El archivo de audio está vacío o corrupto: {path}")

        hint = {} if bpm_hint is None else {"start_bpm": float(bpm_hint)}
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, trim=False, **hint)
        beat_times = librosa.frames_to_time(beat_frames, sr=sr)
        raw_bpm = refine_bpm_from_beats(beat_times) or float(np.atleast_1d(tempo)[0])
        bpm = normalize_bpm(raw_bpm)

        beat_grid = [round(float(t), 4) for t in beat_times]
        downbeat_grid = compute_downbeats(beat_grid)

        rms = librosa.feature.rms(y=y)
        rms_energy = round(float(np.mean(rms)), 6)

        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)
        key_musical, camelot_code = estimate_key_from_chroma(chroma_mean)

        (
            intro_start,
            intro_end,
            outro_start,
            outro_end,
            vocal_intro,
            vocal_outro,
        ) = detect_intro_outro(y, sr, duration_sec, downbeat_grid, bpm)
        phrase_boundaries = detect_phrase_boundaries(y, sr, downbeat_grid)

        metadata = TrackMetadata(
            file_hash=file_hash,
            file_path=str(path),
            file_name=path.name,
            file_size_bytes=path.stat().st_size,
            duration_sec=round(duration_sec, 4),
            sample_rate=native_sr,
            bpm=bpm,
            beat_grid=beat_grid,
            downbeat_grid=downbeat_grid,
            rms_energy=rms_energy,
            key_musical=key_musical,
            camelot_code=camelot_code,
            intro_start_sec=intro_start,
            intro_end_sec=intro_end,
            outro_start_sec=outro_start,
            outro_end_sec=outro_end,
            vocal_ratio_intro=vocal_intro,
            vocal_ratio_outro=vocal_outro,
            phrase_boundaries=phrase_boundaries,
        )
        track_id = self.db.upsert_track(metadata)
        saved = self.db.get_track_by_hash(file_hash)
        if saved is not None:
            return saved
        return TrackMetadata(**{**metadata.__dict__, "id": track_id})

    def scan_directory(
        self,
        directory: Path | str,
        force: bool = False,
        on_progress: Callable[[Path, str], None] | None = None,
    ) -> ScanSummary:
        """Escanea una carpeta, omite pistas ya indexadas y analiza las nuevas."""
        files = discover_audio_files(directory)
        analyzed = 0
        skipped_cached = 0
        failed = 0

        for audio_path in files:
            try:
                file_hash = compute_file_sha256(audio_path)
                if not force and self.db.get_track_by_hash(file_hash) is not None:
                    skipped_cached += 1
                    if on_progress:
                        on_progress(audio_path, "cached")
                    continue

                self.analyze_file(audio_path, force=force)
                analyzed += 1
                if on_progress:
                    on_progress(audio_path, "analyzed")
            except Exception as exc:
                failed += 1
                logger.exception("Error analizando %s: %s", audio_path, exc)
                if on_progress:
                    on_progress(audio_path, f"failed: {exc}")

        return ScanSummary(
            total_files=len(files),
            analyzed=analyzed,
            skipped_cached=skipped_cached,
            failed=failed,
        )
