"""Módulo 4: Motor de Transiciones Inteligentes por Stems y Bus Master."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable

import numpy as np

from src.config import BEATS_PER_BAR
from src.db import DatabaseManager, StemCacheRecord, TrackMetadata
from src.sequencer import SequencedStep, TransitionEdge

logger = logging.getLogger(__name__)


class TransitionStrategy(str, Enum):
    """Catálogo de 5 estrategias DJ profesionales con stems."""

    BASS_SWAP = "bass_swap"          # Blend / EQ Mix
    STEM_SWAP = "stem_swap"          # Stem Swap (intercambio en 2 bloques)
    ACAPELLA_OUT = "acapella_out"    # Loop Roll / Acapella Intro
    DRUM_ROLL_CUT = "drum_roll_cut"  # Echo Out / Reverb Freeze
    FILTER_SWEEP = "filter_sweep"    # Bass Swap + Filter Sweep hacia drop


@dataclass(frozen=True, slots=True)
class TransitionDecision:
    """Registro de la estrategia elegida entre dos pistas consecutivas."""

    from_track: str
    to_track: str
    strategy: TransitionStrategy
    stretch_rate: float
    transition_bars: int


@dataclass(frozen=True, slots=True)
class TimelineSegment:
    """Segmento temporal dentro del set maestro para sincronización en UI."""

    start_sec: float
    end_sec: float
    track_a: TrackMetadata
    track_b: TrackMetadata | None = None
    strategy: TransitionStrategy | None = None
    is_transition: bool = False


@dataclass(frozen=True, slots=True)
class MixRenderResult:
    """Resultado de la renderización del set maestro."""

    output_path: Path
    sample_rate: int
    duration_sec: float
    tracks_count: int
    transitions: list[TransitionDecision]
    timeline: list[TimelineSegment] = field(default_factory=list)


def compute_beatmatch_rate(bpm_a: float, bpm_b: float) -> float:
    """Calcula el factor de tiempo para igualar B a A, soportando half/double-time."""
    if bpm_a <= 0.0 or bpm_b <= 0.0:
        return 1.0

    candidates = [bpm_a / bpm_b, bpm_a / (bpm_b * 2.0), bpm_a / (bpm_b * 0.5)]
    best = min(candidates, key=lambda r: abs(r - 1.0))
    if not 0.85 <= best <= 1.18:
        return 1.0
    return round(float(best), 4)


def is_beatmatchable(bpm_a: float, bpm_b: float, tolerance: float = 0.14) -> bool:
    """Indica si B puede igualarse a A (directo o half/double-time) dentro de `tolerance`."""
    if bpm_a <= 0.0 or bpm_b <= 0.0:
        return False
    candidates = (bpm_a / bpm_b, bpm_a / (bpm_b * 2.0), bpm_a / (bpm_b * 0.5))
    return any(abs(r - 1.0) <= tolerance for r in candidates)


def stem_rms(audio: np.ndarray) -> float:
    """Calcula el RMS promedio de un stem."""
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def choose_transition_strategy(
    track_a: TrackMetadata,
    track_b: TrackMetadata,
    edge: TransitionEdge | None = None,
    vocals_a_rms: float | None = None,
    full_a_rms: float | None = None,
    vocals_b_rms: float | None = None,
    full_b_rms: float | None = None,
    prev_strategy: TransitionStrategy | None = None,
) -> TransitionStrategy:
    """Selecciona la estrategia DJ evitando saturar en acapella o cortes bruscos."""
    vox_a_ratio = (
        vocals_a_rms / full_a_rms
        if (vocals_a_rms is not None and full_a_rms is not None and full_a_rms > 1e-6)
        else track_a.vocal_ratio_outro
    )
    vox_b_ratio = (
        vocals_b_rms / full_b_rms
        if (vocals_b_rms is not None and full_b_rms is not None and full_b_rms > 1e-6)
        else track_b.vocal_ratio_intro
    )

    can_beatmatch = is_beatmatchable(track_a.bpm, track_b.bpm, tolerance=0.06)

    if can_beatmatch:
        # Stem Swap si ambas tienen alta carga vocal y no repetimos seguido
        if (
            vox_a_ratio >= 0.32
            and vox_b_ratio >= 0.32
            and prev_strategy != TransitionStrategy.STEM_SWAP
        ):
            return TransitionStrategy.STEM_SWAP
        # Loop Roll / Acapella si A tiene voz clara y B entra más instrumental
        if (
            vox_a_ratio >= 0.34
            and vox_b_ratio <= 0.28
            and prev_strategy != TransitionStrategy.ACAPELLA_OUT
        ):
            return TransitionStrategy.ACAPELLA_OUT
        # Filter Sweep si B sube claramente la energía hacia un drop
        if track_b.rms_energy > track_a.rms_energy * 1.12:
            return TransitionStrategy.FILTER_SWEEP
        return TransitionStrategy.BASS_SWAP

    if edge is not None and (not edge.harmonic_compatible or not edge.bpm_within_limit):
        return TransitionStrategy.DRUM_ROLL_CUT

    return TransitionStrategy.BASS_SWAP


def _ensure_stereo(audio: np.ndarray) -> np.ndarray:
    """Garantiza forma `(2, samples)` en float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.vstack([arr, arr])
    if arr.shape[0] == 1:
        return np.vstack([arr[0], arr[0]])
    if arr.shape[0] > 2 and arr.shape[1] <= 2:
        arr = arr.T
    return arr[:2]


def time_stretch_stem(audio: np.ndarray, sample_rate: int, rate: float) -> np.ndarray:
    """Ajusta el tempo sin cambiar el tono (Rubber Band vía `pedalboard`, con fallbacks)."""
    stereo = _ensure_stereo(audio)
    if abs(rate - 1.0) < 1e-4 or stereo.shape[1] == 0:
        return stereo

    try:
        import pedalboard

        stretched = pedalboard.time_stretch(
            np.ascontiguousarray(stereo, dtype=np.float32),
            float(sample_rate),
            stretch_factor=float(rate),
            high_quality=True,
            transient_mode="crisp",
        )
        return _ensure_stereo(stretched)
    except Exception as exc:  # pragma: no cover - depende de la build de pedalboard
        logger.warning("pedalboard.time_stretch no disponible (%s).", exc)

    if shutil.which("rubberband") is not None:
        try:
            import pyrubberband as pyrb

            stretched = pyrb.time_stretch(stereo.T, sample_rate, rate)
            return _ensure_stereo(stretched.T)
        except Exception as exc:
            logger.warning("pyrubberband falló (%s), usando resampling limpio.", exc)

    # Resampling lineal de alta precisión (como pitch fader de CDJ/tornamesa: 0 artefactos)
    n_in = stereo.shape[1]
    n_out = max(1, int(round(n_in / rate)))
    x_old = np.arange(n_in, dtype=np.float64)
    x_new = np.linspace(0.0, n_in - 1, n_out, dtype=np.float64)
    left = np.interp(x_new, x_old, stereo[0]).astype(np.float32)
    right = np.interp(x_new, x_old, stereo[1]).astype(np.float32)
    return np.vstack([left, right])


def _apply_progressive_filter(
    audio: np.ndarray,
    sample_rate: int,
    start_cutoff_hz: float,
    end_cutoff_hz: float,
    num_slices: int,
    mode: str,
) -> np.ndarray:
    """Barrido continuo paso-alto ('hp') o paso-bajo ('lp') sin clics con estado `zi`."""
    stereo = _ensure_stereo(audio).copy()
    total_samples = stereo.shape[1]
    effective_slices = max(num_slices, 32)
    if total_samples < effective_slices:
        return stereo

    nyquist_safe = max(25.0, float(sample_rate) * 0.45)
    cutoffs = np.geomspace(
        max(20.0, min(start_cutoff_hz, nyquist_safe)),
        max(20.0, min(end_cutoff_hz, nyquist_safe)),
        num=effective_slices,
    )
    slice_len = total_samples // effective_slices

    try:
        from scipy.signal import butter, sosfilt, sosfilt_zi

        btype = "highpass" if mode == "hp" else "lowpass"
        sos_init = butter(2, float(cutoffs[0]), btype=btype, fs=sample_rate, output="sos")
        zi_base = sosfilt_zi(sos_init)
        zi = np.stack([zi_base * stereo[0, 0], zi_base * stereo[1, 0]], axis=1)

        for idx, cutoff in enumerate(cutoffs):
            start = idx * slice_len
            end = total_samples if idx == effective_slices - 1 else (idx + 1) * slice_len
            sos = butter(2, float(cutoff), btype=btype, fs=sample_rate, output="sos")
            out_chunk, zi = sosfilt(sos, stereo[:, start:end], axis=1, zi=zi)
            stereo[:, start:end] = out_chunk.astype(np.float32)
        return stereo
    except ImportError:
        pass

    for idx, cutoff in enumerate(cutoffs):
        start = idx * slice_len
        end = total_samples if idx == effective_slices - 1 else (idx + 1) * slice_len
        chunk = stereo[:, start:end]
        rc = 1.0 / (2.0 * np.pi * float(cutoff))
        dt = 1.0 / float(sample_rate)
        if mode == "hp":
            alpha = rc / (rc + dt)
            for ch in range(2):
                out_ch = np.empty(chunk.shape[1], dtype=np.float32)
                prev_y = 0.0
                prev_x = float(chunk[ch, 0])
                out_ch[0] = prev_x
                for n in range(1, chunk.shape[1]):
                    x_n = float(chunk[ch, n])
                    prev_y = alpha * (prev_y + x_n - prev_x)
                    out_ch[n] = prev_y
                    prev_x = x_n
                stereo[ch, start:end] = out_ch
        else:
            alpha = dt / (rc + dt)
            for ch in range(2):
                out_ch = np.empty(chunk.shape[1], dtype=np.float32)
                prev_y = float(chunk[ch, 0])
                out_ch[0] = prev_y
                for n in range(1, chunk.shape[1]):
                    prev_y = prev_y + alpha * (float(chunk[ch, n]) - prev_y)
                    out_ch[n] = prev_y
                stereo[ch, start:end] = out_ch

    return stereo


def apply_progressive_highpass(
    audio: np.ndarray,
    sample_rate: int,
    start_cutoff_hz: float = 900.0,
    end_cutoff_hz: float = 30.0,
    num_slices: int = 16,
) -> np.ndarray:
    """Aplica un barrido paso-alto progresivo de `start_cutoff_hz` a `end_cutoff_hz`."""
    return _apply_progressive_filter(
        audio, sample_rate, start_cutoff_hz, end_cutoff_hz, num_slices, mode="hp"
    )


def apply_progressive_lowpass(
    audio: np.ndarray,
    sample_rate: int,
    start_cutoff_hz: float = 16000.0,
    end_cutoff_hz: float = 350.0,
    num_slices: int = 16,
) -> np.ndarray:
    """Aplica un barrido paso-bajo progresivo para retirar suavemente agudos salientes."""
    return _apply_progressive_filter(
        audio, sample_rate, start_cutoff_hz, end_cutoff_hz, num_slices, mode="lp"
    )


def compute_vocal_ducking_envelope(
    vocals_audio: np.ndarray,
    sample_rate: int,
    depth: float = 0.58,
) -> np.ndarray:
    """Genera una envolvente [1.0 - depth, 1.0] que atenúa B cuando canta A."""
    stereo = _ensure_stereo(vocals_audio)
    length = stereo.shape[1]
    if length == 0:
        return np.empty(0, dtype=np.float32)

    mono_abs = np.mean(np.abs(stereo), axis=0)
    win = max(1, int(0.08 * sample_rate))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    smooth_env = np.convolve(mono_abs, kernel, mode="same")
    peak = float(np.max(smooth_env)) if smooth_env.size > 0 else 0.0
    if peak <= 1e-6:
        return np.ones(length, dtype=np.float32)

    norm_env = np.clip(smooth_env / peak, 0.0, 1.0)
    return (1.0 - depth * norm_env).astype(np.float32)


def synthesize_noise_sweep(
    length: int,
    sample_rate: int,
    rising: bool = True,
    level: float = 0.04,
) -> np.ndarray:
    """Sintetiza un riser o downlifter sutil de ruido filtrado para pegar el drop."""
    if length <= 16:
        return np.zeros((2, max(0, length)), dtype=np.float32)

    rng = np.random.default_rng(1234)
    white = rng.normal(0.0, 1.0, size=(2, length)).astype(np.float32)
    if rising:
        filtered = apply_progressive_highpass(
            white, sample_rate, start_cutoff_hz=300.0, end_cutoff_hz=4500.0, num_slices=8
        )
        env = np.linspace(0.0, level, length, dtype=np.float32) ** 1.8
    else:
        filtered = apply_progressive_lowpass(
            white, sample_rate, start_cutoff_hz=5000.0, end_cutoff_hz=250.0, num_slices=8
        )
        env = np.linspace(level, 0.0, length, dtype=np.float32) ** 1.5
    return (filtered * env).astype(np.float32)


def compute_loudness_gain(stems: dict[str, np.ndarray], target_rms: float = 0.12) -> float:
    """Calcula ganancia de nivelación controlada sobre el cuerpo activo de la pista."""
    full = stems["vocals"] + stems["drums"] + stems["bass"] + stems["other"]
    total = full.shape[1]
    mid_slice = full[:, int(total * 0.2):int(total * 0.8)] if total > 100 else full
    rms = stem_rms(mid_slice)
    if rms <= 1e-6:
        return 1.0
    gain = target_rms / rms
    return float(np.clip(gain, 0.65, 1.25))


def fit_stem_gains(
    stems: dict[str, np.ndarray],
    original: np.ndarray,
    decimate: int = 7,
) -> dict[str, float]:
    """Recupera el balance real de la mezcla: ajusta ganancias para que Σ stems ≈ original.

    Los stems se guardaron normalizados por separado, así que su suma directa no suena
    como la canción original. Se resuelve por mínimos cuadrados.
    """
    names = ("vocals", "drums", "bass", "other")
    n = min(original.shape[1], *(stems[k].shape[1] for k in names))
    if n < 1024:
        return {k: 1.0 for k in names}
    a = np.stack([stems[k][:, :n:decimate].ravel() for k in names], axis=1).astype(np.float64)
    b = original[:, :n:decimate].ravel().astype(np.float64)
    gains, *_ = np.linalg.lstsq(a, b, rcond=None)
    return {k: float(np.clip(g, 0.05, 4.0)) for k, g in zip(names, gains)}


def phase_lock_b_entry(
    drums_a: np.ndarray,
    drums_b: np.ndarray,
    b_entry: int,
    sample_rate: int,
    max_shift_ms: int = 160,
) -> int:
    """Sincroniza el bombo de B con el de A mediante correlación cruzada de envolvente."""
    win_len = min(drums_a.shape[1], sample_rate * 4)
    radius = int((max_shift_ms / 1000.0) * sample_rate)
    if win_len < 512 or b_entry + win_len + radius >= drums_b.shape[1]:
        return b_entry

    step = max(1, sample_rate // 200)  # ~5 ms resolución
    env_a = np.mean(np.abs(drums_a[:, :win_len]), axis=0)[::step]
    start_b = max(0, b_entry - radius)
    end_b = min(drums_b.shape[1], b_entry + win_len + radius)
    env_b = np.mean(np.abs(drums_b[:, start_b:end_b]), axis=0)[::step]
    if len(env_b) <= len(env_a):
        return b_entry

    best_lag = 0
    best_corr = -1.0
    max_lags = len(env_b) - len(env_a)
    for lag in range(max_lags + 1):
        corr = float(np.dot(env_a, env_b[lag:lag + len(env_a)]))
        if corr > best_corr:
            best_corr = corr
            best_lag = lag

    return start_b + best_lag * step


def snap_to_nearest_downbeat(
    target_sample: int,
    sample_rate: int,
    downbeat_grid: list[float],
    min_sample: int,
    max_sample: int,
    max_snap_sec: float = 2.5,
) -> int:
    """Ajusta un punto de mezcla al downbeat más cercano dentro de ±max_snap_sec."""
    clamped = max(min_sample, min(max_sample, target_sample))
    if not downbeat_grid or max_sample <= min_sample:
        return clamped
    candidates = [
        int(sec * sample_rate)
        for sec in downbeat_grid
        if min_sample <= int(sec * sample_rate) <= max_sample
    ]
    if not candidates:
        return clamped
    nearest = min(candidates, key=lambda idx: abs(idx - clamped))
    if abs(nearest - clamped) > int(max_snap_sec * sample_rate):
        return clamped
    return nearest


def align_beat_transient(
    drums_audio: np.ndarray,
    entry_idx: int,
    sample_rate: int,
    search_ms: int = 80,
) -> int:
    """Alinea `entry_idx` al pico transiente del bombo más cercano dentro de ±search_ms."""
    total = drums_audio.shape[1]
    radius = int((search_ms / 1000.0) * sample_rate)
    start = max(0, entry_idx - radius)
    end = min(total, entry_idx + radius)
    if end <= start + 8:
        return entry_idx
    mono = np.mean(np.abs(drums_audio[:, start:end]), axis=0)
    peak_offset = int(np.argmax(mono))
    return start + peak_offset


def find_highlight_cue_in(
    stems: dict[str, np.ndarray],
    sample_rate: int,
    track: TrackMetadata,
) -> int:
    """Encuentra el primer drop/groove destacado de B para entrar en un momento bueno."""
    groove = stems["drums"] + stems["bass"]
    total = groove.shape[1]
    win = max(1, sample_rate * 2)
    if total <= win * 2:
        return find_first_active_beat_sample(stems, sample_rate, track)

    energies = [
        stem_rms(groove[:, i:i + win])
        for i in range(0, total - win, win)
    ]
    peak_energy = max(energies) if energies else 0.0
    threshold = peak_energy * 0.78

    min_idx = min(total - win, int(max(4.0 * sample_rate, total * 0.06)))
    max_idx = min(total - win, int(total * 0.42))
    chosen = find_first_active_beat_sample(stems, sample_rate, track)

    for block_idx, energy in enumerate(energies):
        sample_idx = block_idx * win
        if min_idx <= sample_idx <= max_idx and energy >= threshold:
            chosen = sample_idx
            break

    chosen = snap_to_nearest_downbeat(
        chosen,
        sample_rate,
        track.downbeat_grid,
        min_sample=0,
        max_sample=max(0, total - win),
    )
    return align_beat_transient(stems["drums"], chosen, sample_rate)


def find_highlight_cue_out(
    stems: dict[str, np.ndarray],
    sample_rate: int,
    track: TrackMetadata,
    prev_offset: int,
    trans_samples: int,
) -> int:
    """Encuentra el punto destacado de salida (Hot Cue Out) tras ~40-65s de groove."""
    groove = stems["drums"] + stems["bass"] + stems["other"]
    total = groove.shape[1]
    min_play = int(38.0 * sample_rate)
    min_idx = max(prev_offset + min_play, int(total * 0.38))
    max_idx = max(prev_offset, min(int(total * 0.80), total - trans_samples))
    if min_idx >= max_idx:
        return max(prev_offset, total - trans_samples)

    win = max(1, sample_rate * 2)
    target_idx = min(max_idx, prev_offset + int(58.0 * sample_rate))
    best_idx = target_idx
    best_score = -1.0

    for idx in range(min_idx, max_idx, win):
        energy = stem_rms(groove[:, idx:min(total, idx + win)])
        dist_penalty = abs(idx - target_idx) / float(max(sample_rate * 30, 1))
        score = energy - 0.05 * dist_penalty
        if score > best_score:
            best_score = score
            best_idx = idx

    return snap_to_nearest_downbeat(
        best_idx,
        sample_rate,
        track.downbeat_grid,
        min_sample=prev_offset,
        max_sample=max(prev_offset, total - trans_samples),
    )


def apply_vocal_reverb_echo(
    audio: np.ndarray,
    sample_rate: int,
    bpm: float = 120.0,
) -> np.ndarray:
    """Aplica eco rítmico (3/4 de tiempo sincronizado al BPM) y reverb espacial."""
    stereo = _ensure_stereo(audio)
    if stereo.shape[1] == 0:
        return stereo

    delay_sec = float(np.clip(0.75 * (60.0 / max(bpm, 60.0)), 0.15, 0.75))
    try:
        from pedalboard import Delay, HighpassFilter, Pedalboard, Reverb

        board = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=260.0),
                Delay(delay_seconds=delay_sec, feedback=0.25, mix=0.18),
                Reverb(room_size=0.42, damping=0.60, wet_level=0.18, dry_level=0.95),
            ]
        )
        return _ensure_stereo(board(stereo, sample_rate))
    except ImportError:
        out = stereo.copy()
        delay_samples = int(delay_sec * sample_rate)
        if 0 < delay_samples < stereo.shape[1]:
            out[:, delay_samples:] += 0.25 * stereo[:, :-delay_samples]
        return out


def soft_limit_master(
    audio: np.ndarray,
    sample_rate: int,
    ceiling_db: float = -0.5,
) -> np.ndarray:
    """Limitador transparente (ganancia unitaria bajo el codo, curva tanh suave en picos)."""
    del sample_rate
    stereo = _ensure_stereo(audio)
    if stereo.shape[1] == 0:
        return stereo

    ceiling_linear = float(10.0 ** (ceiling_db / 20.0))
    knee = ceiling_linear * 0.75
    headroom = max(1e-6, ceiling_linear - knee)

    mag = np.abs(stereo)
    above = mag > knee
    if not np.any(above):
        return stereo.astype(np.float32)

    out = stereo.copy()
    excess = (mag[above] - knee) / headroom
    compressed = knee + headroom * np.tanh(excess)
    out[above] = np.sign(stereo[above]) * compressed
    return out.astype(np.float32)


def _linear_fade(length: int, start: float, end: float) -> np.ndarray:
    if length <= 0:
        return np.empty(0, dtype=np.float32)
    return np.linspace(start, end, length, dtype=np.float32)


def _equal_power_fades(length: int) -> tuple[np.ndarray, np.ndarray]:
    """Curvas de crossfade de potencia constante (cos/sin) sin caída de volumen."""
    if length <= 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty
    theta = np.linspace(0.0, np.pi * 0.5, length, dtype=np.float32)
    return np.cos(theta), np.sin(theta)


def _smooth_step_mask(length: int, switch_idx: int, ramp_samples: int = 512) -> np.ndarray:
    """Crea una máscara [1 -> 0] con rampa suave anti-clic alrededor de `switch_idx`."""
    mask = np.ones(length, dtype=np.float32)
    if switch_idx >= length:
        return mask
    start = max(0, switch_idx - ramp_samples // 2)
    end = min(length, start + ramp_samples)
    if end > start:
        mask[start:end] = np.linspace(1.0, 0.0, end - start, dtype=np.float32)
    mask[end:] = 0.0
    return mask


def find_first_active_beat_sample(
    stems: dict[str, np.ndarray],
    sample_rate: int,
    track: TrackMetadata,
) -> int:
    """Encuentra el primer golpe/compás con energía real para evitar silencios iniciales."""
    mix = stems["drums"] + stems["bass"] + stems["other"] + stems["vocals"]
    total = mix.shape[1]
    if total == 0:
        return 0

    for beat_sec in track.downbeat_grid or track.beat_grid:
        idx = int(beat_sec * sample_rate)
        if 0 <= idx < total - sample_rate:
            win = mix[:, idx:idx + min(sample_rate // 2, total - idx)]
            if stem_rms(win) > 0.025:
                return idx

    hop = max(1, sample_rate // 10)
    for idx in range(0, max(1, total - hop), hop):
        if stem_rms(mix[:, idx:idx + hop]) > 0.025:
            return idx
    return 0


def _build_stutter_riser(drums_chunk: np.ndarray, bar_samples: int) -> np.ndarray:
    """Genera un build-up DJ de batería (1 compás -> 1/2 -> 1/4 -> 1/8) antes del drop."""
    total = drums_chunk.shape[1]
    beat = max(1, bar_samples // 4)
    out = np.zeros_like(drums_chunk)
    half = total // 2
    out[:, :half] = drums_chunk[:, :half]

    cursor = half
    for div in (1, 2, 2, 4, 4, 4, 4):
        step_len = max(1, beat // div)
        src_slice = drums_chunk[:, half:min(total, half + step_len)]
        if src_slice.shape[1] == 0:
            break
        end = min(total, cursor + step_len)
        take = end - cursor
        out[:, cursor:end] = src_slice[:, :take]
        cursor = end
        if cursor >= total:
            break
    if cursor < total:
        out[:, cursor:] = drums_chunk[:, cursor:]
    return out


def evaluate_mix_reward(
    bass_a_env: np.ndarray,
    bass_b_env: np.ndarray,
    vox_a_env: np.ndarray,
    vox_b_env: np.ndarray,
    drums_out: np.ndarray,
) -> float:
    """Función de recompensa (Sección 4): penaliza choque bajo/voz, premia batería."""
    bass_overlap = float(np.mean(np.minimum(bass_a_env, bass_b_env)))
    vox_overlap = float(np.mean(np.minimum(vox_a_env, vox_b_env)))
    drum_continuity = min(1.0, stem_rms(drums_out) * 4.0)
    score = 1.0 - (0.5 * bass_overlap + 0.4 * vox_overlap) + 0.2 * drum_continuity
    return round(float(np.clip(score, 0.0, 1.0)), 4)


def _echo_wet(
    audio: np.ndarray,
    sample_rate: int,
    bpm: float,
    tail_sec: float = 0.0,
) -> np.ndarray:
    """Devuelve SOLO la señal húmeda (eco 3/4 sincronizado + reverb), con cola opcional."""
    stereo = _ensure_stereo(audio)
    if tail_sec > 0.0:
        pad = np.zeros((2, int(tail_sec * sample_rate)), dtype=np.float32)
        stereo = np.concatenate([stereo, pad], axis=1)
    if stereo.shape[1] == 0:
        return stereo
    delay_sec = float(np.clip(0.75 * (60.0 / max(bpm, 60.0)), 0.15, 0.75))
    try:
        from pedalboard import Delay, HighpassFilter, Pedalboard, Reverb

        board = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=200.0),
                Delay(delay_seconds=delay_sec, feedback=0.45, mix=1.0),
                Reverb(room_size=0.5, damping=0.6, wet_level=0.35, dry_level=0.6),
            ]
        )
        return _ensure_stereo(board(stereo, sample_rate))
    except ImportError:
        out = np.zeros_like(stereo)
        d = int(delay_sec * sample_rate)
        gain = 0.6
        shift = d
        while 0 < shift < stereo.shape[1] and gain > 0.02:
            out[:, shift:] += gain * stereo[:, :-shift]
            shift += d
            gain *= 0.45
        return out


def render_transition_window(
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    sample_rate: int,
    strategy: TransitionStrategy,
    bar_samples: int,
    harmonic_compatible: bool = True,
    bpm_a: float = 120.0,
) -> np.ndarray:
    """Renderiza el bloque de cruce DJ profesional entre los stems de A y B."""
    if strategy == TransitionStrategy.DRUM_ROLL_CUT:
        # Echo Out rápido (2 compases) -> Golpe 1 de B con cola reverb limpia
        bars = 2
        win_len = max(16, min(bar_samples * bars, stems_a["drums"].shape[1]))
        b_len = min(win_len, stems_b["drums"].shape[1])

        # Seco intacto al inicio (sin salto de nivel) y envío de eco que crece hacia el final
        drums_a = stems_a["drums"][:, :win_len] * _linear_fade(win_len, 1.0, 0.0)
        bass_a = stems_a["bass"][:, :win_len] * _smooth_step_mask(
            win_len, int(win_len * 0.50), ramp_samples=2048
        )
        dry_vo = stems_a["vocals"][:, :win_len] + stems_a["other"][:, :win_len]
        wet_vo = _echo_wet(dry_vo, sample_rate, bpm_a)
        echo_vox_other = dry_vo * _linear_fade(win_len, 1.0, 0.0) + wet_vo * _linear_fade(
            win_len, 0.0, 0.8
        )

        build_part = drums_a + bass_a + echo_vox_other

        # Cola del eco que sigue sonando sobre el golpe 1 de B
        tail_start = max(0, win_len - max(1, bar_samples // 2))
        tail_source = _echo_wet(dry_vo[:, tail_start:], sample_rate, bpm_a, tail_sec=4.0)
        tail_pad = np.zeros((2, b_len), dtype=np.float32)
        tail_source = tail_source[:, dry_vo.shape[1] - tail_start:]
        t_len = min(tail_source.shape[1], b_len)
        tail_pad[:, :t_len] = tail_source[:, :t_len] * _linear_fade(t_len, 0.6, 0.0)

        drop_b = (
            stems_b["vocals"][:, :b_len]
            + stems_b["drums"][:, :b_len]
            + stems_b["bass"][:, :b_len]
            + stems_b["other"][:, :b_len]
            + tail_pad
        )
        return np.concatenate([build_part, drop_b], axis=1)

    bars = 4
    window_len = max(16, bar_samples * bars)
    len_a = min(window_len, stems_a["drums"].shape[1])
    len_b = min(window_len, stems_b["drums"].shape[1])
    mix_len = min(len_a, len_b)
    fade_out_eq, fade_in_eq = _equal_power_fades(mix_len)
    # El ducking se libera al final para que B termine al 100% (sin salto al cuerpo de B)
    duck_raw = compute_vocal_ducking_envelope(
        stems_a["vocals"][:, :mix_len], sample_rate, depth=0.55
    )
    duck_b_by_vox_a = 1.0 - (1.0 - duck_raw) * _linear_fade(mix_len, 1.0, 0.0)
    # Excepción armónica suave: si no son compatibles, atenuar melodía/voz de A en la 1ra mitad
    harm_ramp = max(2048, mix_len // 4)
    harm_mute_a = (
        np.ones(mix_len, dtype=np.float32)
        if harmonic_compatible
        else _smooth_step_mask(mix_len, max(1, int(mix_len * 0.45)), ramp_samples=harm_ramp)
    )

    if strategy == TransitionStrategy.STEM_SWAP:
        # Intercambio suave: equal-power en drums/other y bass swap limpio al centro
        mid = mix_len // 2
        bass_mask_a = _smooth_step_mask(mix_len, mid, ramp_samples=max(2048, mix_len // 8))
        bass_mask_b = 1.0 - bass_mask_a

        drums_a = stems_a["drums"][:, :mix_len] * fade_out_eq
        bass_a = stems_a["bass"][:, :mix_len] * bass_mask_a
        other_a = stems_a["other"][:, :mix_len] * _linear_fade(mix_len, 1.0, 0.0) * harm_mute_a
        vox_a = stems_a["vocals"][:, :mix_len] * _linear_fade(mix_len, 1.0, 0.0) * harm_mute_a

        drums_b = apply_progressive_highpass(
            stems_b["drums"][:, :mix_len],
            sample_rate,
            start_cutoff_hz=400.0,
            end_cutoff_hz=30.0,
            num_slices=16,
        ) * fade_in_eq
        bass_b = stems_b["bass"][:, :mix_len] * bass_mask_b
        other_b = stems_b["other"][:, :mix_len] * _linear_fade(mix_len, 0.0, 1.0) * duck_b_by_vox_a
        vox_b_env = np.zeros(mix_len, dtype=np.float32)
        vox_b_start = int(mix_len * 0.55)
        vox_b_env[vox_b_start:] = _linear_fade(mix_len - vox_b_start, 0.0, 1.0)
        vox_b = stems_b["vocals"][:, :mix_len] * vox_b_env
        return drums_a + bass_a + other_a + vox_a + drums_b + bass_b + other_b + vox_b

    if strategy == TransitionStrategy.FILTER_SWEEP:
        # Bass Swap + Filter Sweep: HPF progresivo en A mientras B sube sin graves hasta el drop
        drop_pt = max(1, int(mix_len * 0.85))
        bass_mask_a = _smooth_step_mask(mix_len, drop_pt, ramp_samples=512)
        bass_mask_b = 1.0 - bass_mask_a

        a_non_bass = (
            stems_a["drums"][:, :mix_len]
            + stems_a["other"][:, :mix_len] * harm_mute_a
            + stems_a["vocals"][:, :mix_len] * harm_mute_a
        )
        a_swept = apply_progressive_highpass(
            a_non_bass, sample_rate, start_cutoff_hz=40.0, end_cutoff_hz=1400.0, num_slices=16
        ) * fade_out_eq

        b_non_bass = (
            stems_b["drums"][:, :mix_len]
            + stems_b["other"][:, :mix_len]
            + stems_b["vocals"][:, :mix_len] * _linear_fade(mix_len, 0.2, 1.0)
        ) * fade_in_eq

        return (
            a_swept
            + stems_a["bass"][:, :mix_len] * bass_mask_a
            + b_non_bass
            + stems_b["bass"][:, :mix_len] * bass_mask_b
        )

    if strategy == TransitionStrategy.ACAPELLA_OUT:
        # Loop Roll / Acapella Intro: Acapella de A sobre beat de B con X-filter sin saltos
        mid = mix_len // 2
        vox_a_dry = stems_a["vocals"][:, :mix_len]
        vox_a_wet = _echo_wet(vox_a_dry, sample_rate, bpm_a)
        vox_a_env = np.ones(mix_len, dtype=np.float32)
        vox_a_env[mid:] = _linear_fade(mix_len - mid, 1.0, 0.0)
        vocals_a = (
            vox_a_dry * vox_a_env
            + vox_a_wet * _linear_fade(mix_len, 0.0, 0.45) * _linear_fade(mix_len, 1.0, 0.0)
        ) * harm_mute_a

        drums_a = stems_a["drums"][:, :mix_len] * fade_out_eq
        other_a = apply_progressive_lowpass(
            stems_a["other"][:, :mix_len],
            sample_rate,
            start_cutoff_hz=15000.0,
            end_cutoff_hz=350.0,
            num_slices=16,
        ) * _linear_fade(mix_len, 1.0, 0.0) * harm_mute_a
        bass_mask_a = _smooth_step_mask(mix_len, mid, ramp_samples=2048)
        bass_a = stems_a["bass"][:, :mix_len] * bass_mask_a

        drums_b = apply_progressive_highpass(
            stems_b["drums"][:, :mix_len],
            sample_rate,
            start_cutoff_hz=650.0,
            end_cutoff_hz=30.0,
            num_slices=16,
        ) * fade_in_eq

        bass_b = stems_b["bass"][:, :mix_len] * (1.0 - bass_mask_a)
        other_b = (
            stems_b["other"][:, :mix_len]
            * _linear_fade(mix_len, 0.0, 1.0)
            * duck_b_by_vox_a
        )
        vox_b_env = np.zeros(mix_len, dtype=np.float32)
        vox_b_start = int(mix_len * 0.65)
        vox_b_env[vox_b_start:] = _linear_fade(mix_len - vox_b_start, 0.0, 1.0)
        vocals_b = stems_b["vocals"][:, :mix_len] * vox_b_env * duck_b_by_vox_a

        return vocals_a + drums_a + bass_a + other_a + drums_b + bass_b + other_b + vocals_b

    # Estrategia 1: Blend / EQ Mix (sin dos bajos simultáneos)
    swap_point = max(1, int(mix_len * 0.65))
    bass_mask_a = _smooth_step_mask(mix_len, swap_point, ramp_samples=2048)
    bass_mask_b = 1.0 - bass_mask_a

    drums_a_filt = apply_progressive_lowpass(
        stems_a["drums"][:, :mix_len],
        sample_rate,
        start_cutoff_hz=16000.0,
        end_cutoff_hz=450.0,
        num_slices=16,
    )
    other_a_filt = apply_progressive_lowpass(
        stems_a["other"][:, :mix_len],
        sample_rate,
        start_cutoff_hz=15000.0,
        end_cutoff_hz=350.0,
        num_slices=16,
    ) * harm_mute_a
    drums_b_filt = apply_progressive_highpass(
        stems_b["drums"][:, :mix_len],
        sample_rate,
        start_cutoff_hz=800.0,
        end_cutoff_hz=30.0,
        num_slices=16,
    )
    other_b_filt = apply_progressive_highpass(
        stems_b["other"][:, :mix_len],
        sample_rate,
        start_cutoff_hz=650.0,
        end_cutoff_hz=35.0,
        num_slices=16,
    )

    vox_a_fade = _linear_fade(mix_len, 1.0, 0.0) * harm_mute_a
    vox_b_env = np.zeros(mix_len, dtype=np.float32)
    vox_b_env[swap_point:] = _linear_fade(mix_len - swap_point, 0.0, 1.0)

    mix_a = (
        drums_a_filt * fade_out_eq
        + other_a_filt * fade_out_eq
        + stems_a["vocals"][:, :mix_len] * vox_a_fade
        + stems_a["bass"][:, :mix_len] * bass_mask_a
    )
    mix_b = (
        drums_b_filt * fade_in_eq
        + other_b_filt * fade_in_eq * duck_b_by_vox_a
        + stems_b["vocals"][:, :mix_len] * vox_b_env * duck_b_by_vox_a
        + stems_b["bass"][:, :mix_len] * bass_mask_b
    )
    return mix_a + mix_b


class StemMixer:
    """Motor de renderizado que ensambla la playlist usando stems cacheados."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    @staticmethod
    def _load_stems_from_cache(record: StemCacheRecord) -> tuple[dict[str, np.ndarray], int]:
        try:
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError(
                "Falta 'soundfile' para leer stems cacheados. "
                "Instala las dependencias con: pip install -r requirements.txt"
            ) from exc

        paths = {
            "vocals": Path(record.vocals_path),
            "drums": Path(record.drums_path),
            "bass": Path(record.bass_path),
            "other": Path(record.other_path),
        }
        stems: dict[str, np.ndarray] = {}
        sr_out = record.sample_rate
        for name, path in paths.items():
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            sr_out = int(sr)
            stems[name] = _ensure_stereo(data.T)
        return stems, sr_out

    @staticmethod
    def _load_original_audio(file_path: Path, target_sr: int) -> np.ndarray | None:
        """Carga el audio maestro original para cuerpos puros y calibración de stems."""
        if not file_path.is_file():
            return None
        try:
            import soundfile as sf

            data, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
            stereo = _ensure_stereo(data.T)
            if int(sr) != target_sr:
                from math import gcd
                from scipy.signal import resample_poly

                g = gcd(int(sr), target_sr)
                stereo = resample_poly(
                    stereo, up=target_sr // g, down=int(sr) // g, axis=1
                ).astype(np.float32)
            return stereo
        except Exception as exc:
            logger.warning(
                "No se pudo cargar original %s (%s); usando suma de stems.",
                file_path,
                exc,
            )
            return None

    @staticmethod
    def _concat_with_micro_xfade(
        segments: list[np.ndarray],
        xfade_samples: int,
    ) -> np.ndarray:
        """Une segmentos con un micro-crossfade (15ms) para eliminar clics en empalmes."""
        if not segments:
            return np.zeros((2, 0), dtype=np.float32)
        if len(segments) == 1 or xfade_samples <= 1:
            return np.concatenate(segments, axis=1)

        out = segments[0]
        for seg in segments[1:]:
            xf = min(xfade_samples, out.shape[1] // 4, seg.shape[1] // 4)
            if xf <= 1:
                out = np.concatenate([out, seg], axis=1)
                continue
            fade_out, fade_in = _equal_power_fades(xf)
            overlap = out[:, -xf:] * fade_out + seg[:, :xf] * fade_in
            out = np.concatenate([out[:, :-xf], overlap, seg[:, xf:]], axis=1)
        return out

    @staticmethod
    def _sum_stems(stems: dict[str, np.ndarray]) -> np.ndarray:
        return stems["vocals"] + stems["drums"] + stems["bass"] + stems["other"]

    @staticmethod
    def _slice_stems(stems: dict[str, np.ndarray], start: int, end: int) -> dict[str, np.ndarray]:
        return {k: v[:, start:end] for k, v in stems.items()}

    def render_mix(
        self,
        steps: list[SequencedStep],
        output_path: Path | str,
        on_progress: Callable[[str], None] | None = None,
    ) -> MixRenderResult:
        """Renderiza la playlist secuenciada y exporta el archivo maestro WAV/FLAC."""
        if not steps:
            raise ValueError("La playlist está vacía; no hay pistas para mezclar.")

        try:
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError(
                "Falta 'soundfile' para exportar el archivo maestro. "
                "Instala las dependencias con: pip install -r requirements.txt"
            ) from exc

        loaded: list[tuple[SequencedStep, dict[str, np.ndarray], np.ndarray, int]] = []
        for step in steps:
            rec = self.db.get_stems_by_hash(step.track.file_hash)
            if rec is None:
                raise RuntimeError(
                    f"La pista '{step.track.file_name}' no tiene stems separados en caché."
                )
            stems, sr = self._load_stems_from_cache(rec)
            orig = self._load_original_audio(Path(step.track.file_path), sr)
            if orig is not None:
                # Restaurar el balance real de los 4 stems contra el master original
                stem_gains = fit_stem_gains(stems, orig)
                stems = {
                    name: (audio * stem_gains[name]).astype(np.float32)
                    for name, audio in stems.items()
                }
                min_len = min(orig.shape[1], *(a.shape[1] for a in stems.values()))
                orig = orig[:, :min_len]
                stems = {k: v[:, :min_len] for k, v in stems.items()}
                body_audio = orig
            else:
                body_audio = self._sum_stems(stems)

            # Nivelación controlada aplicada por igual al cuerpo original y a sus 4 stems
            total_b = body_audio.shape[1]
            if total_b > 100:
                mid_b = body_audio[:, int(total_b * 0.2):int(total_b * 0.8)]
            else:
                mid_b = body_audio
            rms = stem_rms(mid_b)
            gain = float(np.clip(0.15 / rms, 0.55, 1.35)) if rms > 1e-6 else 1.0
            if abs(gain - 1.0) >= 0.02:
                body_audio = (body_audio * gain).astype(np.float32)
                stems = {name: (audio * gain).astype(np.float32) for name, audio in stems.items()}

            loaded.append((step, stems, body_audio, sr))

        master_sr = loaded[0][3]
        segments: list[np.ndarray] = []
        decisions: list[TransitionDecision] = []
        timeline: list[TimelineSegment] = []
        cursor_samples = 0

        def append_segment(
            audio: np.ndarray,
            t_a: TrackMetadata,
            t_b: TrackMetadata | None = None,
            strat: TransitionStrategy | None = None,
            is_trans: bool = False,
        ) -> None:
            nonlocal cursor_samples
            seg_len = audio.shape[1]
            if seg_len <= 0:
                return
            start_s = round(cursor_samples / float(master_sr), 3)
            cursor_samples += seg_len
            end_s = round(cursor_samples / float(master_sr), 3)
            segments.append(audio)
            timeline.append(
                TimelineSegment(
                    start_sec=start_s,
                    end_sec=end_s,
                    track_a=t_a,
                    track_b=t_b,
                    strategy=strat,
                    is_transition=is_trans,
                )
            )

        if len(loaded) == 1:
            append_segment(loaded[0][2], loaded[0][0].track)
        else:
            prev_offset = find_highlight_cue_in(loaded[0][1], master_sr, loaded[0][0].track)
            prev_strategy: TransitionStrategy | None = None
            for idx in range(len(loaded) - 1):
                step_a, stems_a, body_a, _ = loaded[idx]
                step_b, stems_b, _body_b, _ = loaded[idx + 1]
                track_a = step_a.track
                track_b = step_b.track

                bar_sec = (60.0 / max(track_a.bpm, 1.0)) * BEATS_PER_BAR
                bar_samples = max(1, int(bar_sec * master_sr))
                a_len = stems_a["drums"].shape[1]
                b_len_raw = stems_b["drums"].shape[1]

                # Calcular Hot Cue Out (momento destacado de A) y Hot Cue In (drop de B)
                est_trans = bar_samples * 8
                cue_out_a = find_highlight_cue_out(
                    stems_a, master_sr, track_a, prev_offset, est_trans
                )
                cue_in_b_raw = find_highlight_cue_in(stems_b, master_sr, track_b)

                probe_a = self._slice_stems(
                    stems_a, cue_out_a, min(a_len, cue_out_a + bar_samples * 8)
                )
                probe_b = self._slice_stems(
                    stems_b, cue_in_b_raw, min(b_len_raw, cue_in_b_raw + bar_samples * 8)
                )
                strategy = choose_transition_strategy(
                    track_a,
                    track_b,
                    step_b.incoming_edge,
                    vocals_a_rms=stem_rms(probe_a["vocals"]),
                    full_a_rms=stem_rms(self._sum_stems(probe_a)),
                    vocals_b_rms=stem_rms(probe_b["vocals"]),
                    full_b_rms=stem_rms(self._sum_stems(probe_b)),
                    prev_strategy=prev_strategy,
                )
                prev_strategy = strategy

                stretch_rate = compute_beatmatch_rate(track_a.bpm, track_b.bpm)
                if strategy == TransitionStrategy.DRUM_ROLL_CUT or abs(stretch_rate - 1.0) > 0.06:
                    stretch_rate = 1.0

                trans_bars = 2 if strategy == TransitionStrategy.DRUM_ROLL_CUT else 4
                trans_samples = bar_samples * trans_bars

                outro_start_idx = max(prev_offset, min(cue_out_a, a_len - trans_samples))
                if outro_start_idx > prev_offset:
                    append_segment(body_a[:, prev_offset:outro_start_idx], track_a)

                # Mantener el cuerpo de B en 1.0x nativo; ajustar y alinear SOLO el cruce
                b_len = stems_b["drums"].shape[1]
                b_src_samples = max(16, int(round(trans_samples * stretch_rate)))
                win_a = self._slice_stems(stems_a, outro_start_idx, outro_start_idx + trans_samples)

                if abs(stretch_rate - 1.0) >= 1e-4:
                    pad_src = int(0.18 * master_sr)
                    pad_start = max(0, cue_in_b_raw - pad_src)
                    pad_end = min(b_len, cue_in_b_raw + b_src_samples + pad_src)
                    rel_cue_stretched = int(round((cue_in_b_raw - pad_start) / stretch_rate))
                    drums_b_stretched = time_stretch_stem(
                        stems_b["drums"][:, pad_start:pad_end], master_sr, stretch_rate
                    )
                    locked_rel = phase_lock_b_entry(
                        win_a["drums"],
                        drums_b_stretched,
                        rel_cue_stretched,
                        master_sr,
                    )
                    locked_src = pad_start + int(round(locked_rel * stretch_rate))
                    b_entry = max(0, min(b_len - b_src_samples, locked_src))
                    win_b_raw = self._slice_stems(stems_b, b_entry, b_entry + b_src_samples)
                    win_b_stretched = {
                        name: time_stretch_stem(audio, master_sr, stretch_rate)
                        for name, audio in win_b_raw.items()
                    }
                    min_b_len = min(trans_samples, *(a.shape[1] for a in win_b_stretched.values()))
                    win_b = {k: v[:, :min_b_len] for k, v in win_b_stretched.items()}
                else:
                    b_entry = phase_lock_b_entry(
                        win_a["drums"],
                        stems_b["drums"],
                        cue_in_b_raw,
                        master_sr,
                    )
                    if b_entry + b_src_samples > b_len:
                        b_entry = max(0, b_len - b_src_samples)
                    win_b = self._slice_stems(stems_b, b_entry, b_entry + b_src_samples)

                harmonic_ok = (
                    True
                    if step_b.incoming_edge is None
                    else step_b.incoming_edge.harmonic_compatible
                )
                transition_audio = render_transition_window(
                    win_a,
                    win_b,
                    master_sr,
                    strategy,
                    bar_samples,
                    harmonic_compatible=harmonic_ok,
                    bpm_a=track_a.bpm,
                )
                append_segment(
                    transition_audio,
                    track_a,
                    t_b=track_b,
                    strat=strategy,
                    is_trans=True,
                )

                decisions.append(
                    TransitionDecision(
                        from_track=track_a.file_name,
                        to_track=track_b.file_name,
                        strategy=strategy,
                        stretch_rate=stretch_rate,
                        transition_bars=trans_bars,
                    )
                )
                if on_progress:
                    on_progress(
                        f"Transición {track_a.file_name} -> {track_b.file_name} "
                        f"[{strategy.value}, rate={stretch_rate}]"
                    )

                extra_b = (
                    b_src_samples
                    if strategy != TransitionStrategy.DRUM_ROLL_CUT
                    else min(b_src_samples, b_len - b_entry)
                )
                prev_offset = min(b_len, b_entry + extra_b)

            last_step, _, last_body, _ = loaded[-1]
            if prev_offset < last_body.shape[1]:
                append_segment(last_body[:, prev_offset:], last_step.track)

        xfade_samples = max(1, int(0.015 * master_sr))
        full_mix = self._concat_with_micro_xfade(segments, xfade_samples)
        mastered = soft_limit_master(full_mix, master_sr, ceiling_db=-1.0)

        out_path = Path(output_path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        subtype = "PCM_24" if out_path.suffix.lower() in {".wav", ".flac"} else None
        sf.write(str(out_path), mastered.T, master_sr, subtype=subtype)

        duration_sec = round(mastered.shape[1] / float(master_sr), 3)
        return MixRenderResult(
            output_path=out_path,
            sample_rate=master_sr,
            duration_sec=duration_sec,
            tracks_count=len(loaded),
            transitions=decisions,
            timeline=timeline,
        )
