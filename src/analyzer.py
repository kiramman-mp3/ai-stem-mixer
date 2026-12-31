"""Módulo 1: Ingesta y Extracción de Metadatos Musicales."""

from __future__ import annotations

import dataclasses
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from src.config import (
    ANALYSIS_SAMPLE_RATE,
    ANALYSIS_VERSION,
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
    # Pistas ya indexadas con un análisis anterior que se actualizaron.
    upgraded: int = 0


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


def compute_downbeats(
    beat_grid: list[float],
    beats_per_bar: int = BEATS_PER_BAR,
    phase: int = 0,
) -> list[float]:
    """Inicios de compás: un beat de cada `beats_per_bar`, empezando en el beat `phase`."""
    if not beat_grid:
        return []
    start = max(0, int(phase)) % max(1, beats_per_bar)
    return [round(float(beat_grid[i]), 4) for i in range(start, len(beat_grid), beats_per_bar)]


# Ventaja mínima (relativa a la media) del mejor desfase sobre el segundo para
# fiarse de él; por debajo se mantiene el desfase 0 (el primer beat detectado).
DOWNBEAT_MIN_MARGIN: float = 0.08
DOWNBEAT_KICK_CUTOFF_HZ: float = 150.0


def downbeat_phase_scores(
    kick_strength: np.ndarray,
    harmonic_change: np.ndarray | None = None,
    beats_per_bar: int = BEATS_PER_BAR,
    harmonic_weight: float = 0.5,
) -> np.ndarray:
    """Puntuación de cada desfase de compás a partir de rasgos medidos en cada beat.

    `kick_strength[i]` es la fuerza del ataque de graves en el beat `i` y
    `harmonic_change[i]`, cuánto cambia la armonía al llegar a ese beat. En
    música popular los dos son mayores en el 1 del compás. Cada rasgo se divide
    por su media para que pesen lo mismo con cualquier volumen; la puntuación
    del desfase `p` es la media de los beats `p, p + 4, p + 8, ...`.
    """
    def relative(values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        mean = float(np.mean(arr)) if arr.size else 0.0
        return arr / mean - 1.0 if mean > 1e-12 else np.zeros_like(arr)

    combined = relative(kick_strength)
    if harmonic_change is not None and len(harmonic_change) == len(combined):
        combined = combined + harmonic_weight * relative(harmonic_change)
    scores = np.zeros(beats_per_bar, dtype=np.float64)
    for phase in range(beats_per_bar):
        chunk = combined[phase::beats_per_bar]
        scores[phase] = float(np.mean(chunk)) if chunk.size else -np.inf
    return scores


def choose_downbeat_phase(scores: np.ndarray, min_margin: float = DOWNBEAT_MIN_MARGIN) -> int:
    """Desfase con mejor puntuación, salvo que el 0 (el primer beat) esté a menos
    de `min_margin` de él: entonces se mantiene el 0.

    Si empatan dos desfases fuertes (bombo en el 1 y en el 3 tras una anacrusa)
    y el 0 está claramente por debajo, se elige uno de los fuertes: caer en el 3
    es medio compás de error, pero volver al 0 sería caer en un tiempo débil.
    """
    if len(scores) < 2 or not np.all(np.isfinite(scores)):
        return 0
    best = int(np.argmax(scores))
    if scores[best] - scores[0] < min_margin:
        return 0
    return best


def _beat_features(
    y: np.ndarray,
    sr: int,
    beat_times: list[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    """(fuerza de bombo, cambio armónico) en cada beat de `beat_times`."""
    from scipy.signal import butter, sosfilt

    beats = np.asarray(beat_times, dtype=np.float64)
    hop = 256
    sos = butter(4, DOWNBEAT_KICK_CUTOFF_HZ, btype="lowpass", fs=sr, output="sos")
    low = sosfilt(sos, np.asarray(y, dtype=np.float64))
    frames = low.size // hop
    energy = np.sqrt(np.mean(np.square(low[: frames * hop].reshape(frames, hop)), axis=1))
    onset = np.maximum(np.diff(energy, prepend=energy[:1]), 0.0)
    radius = max(1, int(0.05 * sr / hop))  # ±50 ms alrededor de cada beat
    centers = np.clip(np.round(beats * sr / hop).astype(int), 0, max(0, frames - 1))
    kick = np.array(
        [onset[max(0, c - radius):c + radius + 1].max() if frames else 0.0 for c in centers]
    )

    harmonic: np.ndarray | None = None
    try:
        import librosa

        hop_c = 512
        chroma = librosa.feature.chroma_stft(
            y=np.asarray(y, dtype=np.float32), sr=sr, hop_length=hop_c
        )
        n_frames = chroma.shape[1]
        starts = np.clip(np.round(beats * sr / hop_c).astype(int), 0, max(0, n_frames - 1))
        ends = np.append(starts[1:], n_frames)
        # Tramo de cada beat: desde su trama hasta la del siguiente (al menos una).
        segs = np.stack(
            [chroma[:, a:max(a + 1, e)].mean(axis=1) for a, e in zip(starts, ends)], axis=1
        )
        norms = np.linalg.norm(segs, axis=0)
        unit = segs / np.maximum(norms, 1e-9)
        change = np.zeros(beats.size)
        similarity = np.sum(unit[:, 1:] * unit[:, :-1], axis=0)
        # Entre tramos en silencio no hay cambio de armonía (no cuenta como 1).
        audible = (norms[1:] > 1e-6) & (norms[:-1] > 1e-6)
        change[1:] = np.where(audible, 1.0 - similarity, 0.0)
        change[0] = float(np.mean(change[1:])) if beats.size > 1 else 0.0
        harmonic = change
    except Exception:  # sin librosa o con un audio raro, basta el bombo
        harmonic = None
    return kick, harmonic


def estimate_downbeat_phase(
    y: np.ndarray,
    sr: int,
    beat_times: list[float] | np.ndarray,
    beats_per_bar: int = BEATS_PER_BAR,
) -> int:
    """Qué beat de la rejilla es el primer 1 del compás (0 a `beats_per_bar - 1`).

    librosa no distingue el 1 del compás: el primer beat que detecta puede ser
    una anacrusa o el 3. Se elige el desfase con más ataques de bombo y más
    cambios de armonía en sus beats; si ninguno destaca, se queda en 0.
    """
    beats = np.asarray(beat_times, dtype=np.float64)
    if beats.size < beats_per_bar * 4 or len(y) == 0:
        return 0
    kick, harmonic = _beat_features(y, sr, beats)
    return choose_downbeat_phase(downbeat_phase_scores(kick, harmonic, beats_per_bar))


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


def analyze_structure(
    y: np.ndarray,
    sr: int,
    duration_sec: float,
    beat_grid: list[float],
    bpm: float,
) -> dict[str, object]:
    """Compases, intro/outro y frases a partir de una rejilla de beats ya calculada.

    Devuelve los campos de `TrackMetadata` que dependen del inicio de compás.
    """
    phase = estimate_downbeat_phase(y, sr, beat_grid)
    downbeat_grid = compute_downbeats(beat_grid, phase=phase)
    intro_start, intro_end, outro_start, outro_end, vocal_intro, vocal_outro = (
        detect_intro_outro(y, sr, duration_sec, downbeat_grid, bpm)
    )
    return {
        "downbeat_grid": downbeat_grid,
        "intro_start_sec": intro_start,
        "intro_end_sec": intro_end,
        "outro_start_sec": outro_start,
        "outro_end_sec": outro_end,
        "vocal_ratio_intro": vocal_intro,
        "vocal_ratio_outro": vocal_outro,
        "phrase_boundaries": detect_phrase_boundaries(y, sr, downbeat_grid),
    }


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
                if existing.analysis_version < ANALYSIS_VERSION:
                    return self.upgrade_track(existing, path)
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

        rms = librosa.feature.rms(y=y)
        rms_energy = round(float(np.mean(rms)), 6)

        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)
        key_musical, camelot_code = estimate_key_from_chroma(chroma_mean)

        structure = analyze_structure(y, sr, duration_sec, beat_grid, bpm)

        metadata = TrackMetadata(
            file_hash=file_hash,
            file_path=str(path),
            file_name=path.name,
            file_size_bytes=path.stat().st_size,
            duration_sec=round(duration_sec, 4),
            sample_rate=native_sr,
            bpm=bpm,
            beat_grid=beat_grid,
            rms_energy=rms_energy,
            key_musical=key_musical,
            camelot_code=camelot_code,
            analysis_version=ANALYSIS_VERSION,
            **structure,
        )
        track_id = self.db.upsert_track(metadata)
        saved = self.db.get_track_by_hash(file_hash)
        if saved is not None:
            return saved
        return TrackMetadata(**{**metadata.__dict__, "id": track_id})

    def upgrade_track(self, track: TrackMetadata, path: Path | None = None) -> TrackMetadata:
        """Actualiza el análisis de una pista indexada con una versión anterior.

        Conserva BPM, rejilla de beats, energía y tonalidad (pueden venir de
        `set-bpm`) y recalcula lo que depende del inicio de compás. El hash no
        cambia, así que sus stems siguen valiendo. `path` es la ruta donde está
        ahora el archivo, si se movió desde que se indexó.
        """
        path = Path(path).resolve() if path is not None else Path(track.file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Archivo no encontrado: {path}")
        y, sr, duration_sec, _native_sr = self._load_audio(path)
        if duration_sec <= 0.0 or len(y) == 0:
            raise ValueError(f"El archivo de audio está vacío o corrupto: {path}")
        structure = analyze_structure(y, sr, duration_sec, track.beat_grid, track.bpm)
        updated = dataclasses.replace(
            track,
            file_path=str(path),
            file_name=path.name,
            analysis_version=ANALYSIS_VERSION,
            analyzed_at="",
            **structure,
        )
        self.db.upsert_track(updated)
        return self.db.get_track_by_hash(track.file_hash) or updated

    def upgrade_outdated(
        self,
        on_progress: Callable[[Path, str], None] | None = None,
    ) -> tuple[int, int]:
        """Actualiza todas las pistas con un análisis anterior; devuelve (hechas, fallidas)."""
        done = failed = 0
        for track in self.db.list_tracks():
            if track.analysis_version >= ANALYSIS_VERSION:
                continue
            try:
                self.upgrade_track(track)
                done += 1
                if on_progress:
                    on_progress(Path(track.file_path), "upgraded")
            except Exception as exc:
                failed += 1
                logger.exception("Error actualizando %s: %s", track.file_name, exc)
                if on_progress:
                    on_progress(Path(track.file_path), f"failed: {exc}")
        return done, failed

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
        upgraded = 0

        for audio_path in files:
            try:
                file_hash = compute_file_sha256(audio_path)
                existing = None if force else self.db.get_track_by_hash(file_hash)
                if existing is not None and existing.analysis_version < ANALYSIS_VERSION:
                    self.upgrade_track(existing, audio_path)
                    upgraded += 1
                    if on_progress:
                        on_progress(audio_path, "upgraded")
                    continue
                if existing is not None:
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
            upgraded=upgraded,
        )
