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
    """Estrategias de mezcla automática soportadas por el motor."""

    BASS_SWAP = "bass_swap"
    ACAPELLA_OUT = "acapella_out"
    DRUM_ROLL_CUT = "drum_roll_cut"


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
) -> TransitionStrategy:
    """Selecciona la estrategia DJ según armonía, BPM y presencia vocal real."""
    has_outro_vocals = track_a.vocal_ratio_outro >= 0.30
    if vocals_a_rms is not None and full_a_rms is not None and full_a_rms > 1e-6:
        has_outro_vocals = has_outro_vocals or ((vocals_a_rms / full_a_rms) >= 0.28)

    beatmatch_rate = compute_beatmatch_rate(track_a.bpm, track_b.bpm)
    can_beatmatch = abs(beatmatch_rate - 1.0) <= 0.12

    # Si A tiene voz clara en el outro y B es instrumental/beatmatchable: Acapella Mashup
    if has_outro_vocals and track_b.vocal_ratio_intro <= 0.30 and can_beatmatch:
        return TransitionStrategy.ACAPELLA_OUT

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
    """Ajusta el tempo sin alterar tono (`pyrubberband` o fallback `librosa`)."""
    stereo = _ensure_stereo(audio)
    if abs(rate - 1.0) < 1e-4 or stereo.shape[1] == 0:
        return stereo

    if shutil.which("rubberband") is not None:
        try:
            import pyrubberband as pyrb

            stretched = pyrb.time_stretch(stereo.T, sample_rate, rate)
            return _ensure_stereo(stretched.T)
        except Exception as exc:
            logger.warning("pyrubberband falló (%s), usando librosa fallback.", exc)

    try:
        import librosa

        left = librosa.effects.time_stretch(stereo[0], rate=rate)
        right = librosa.effects.time_stretch(stereo[1], rate=rate)
        min_len = min(len(left), len(right))
        return np.vstack([left[:min_len], right[:min_len]]).astype(np.float32)
    except ImportError as exc:
        raise RuntimeError(
            "Se requiere 'rubberband' o 'librosa' para time-stretching sin alterar el tono."
        ) from exc


def _apply_progressive_filter(
    audio: np.ndarray,
    sample_rate: int,
    start_cutoff_hz: float,
    end_cutoff_hz: float,
    num_slices: int,
    mode: str,
) -> np.ndarray:
    """Aplica un barrido paso-alto ('hp') o paso-bajo ('lp') progresivo por bloques."""
    stereo = _ensure_stereo(audio).copy()
    total_samples = stereo.shape[1]
    if total_samples < num_slices:
        return stereo

    try:
        from pedalboard import HighpassFilter, LowpassFilter, Pedalboard
        use_pedalboard = True
    except ImportError:
        use_pedalboard = False

    nyquist_safe = max(25.0, float(sample_rate) * 0.45)
    cutoffs = np.geomspace(
        max(20.0, min(start_cutoff_hz, nyquist_safe)),
        max(20.0, min(end_cutoff_hz, nyquist_safe)),
        num=num_slices,
    )
    slice_len = total_samples // num_slices

    for idx, cutoff in enumerate(cutoffs):
        start = idx * slice_len
        end = total_samples if idx == num_slices - 1 else (idx + 1) * slice_len
        chunk = stereo[:, start:end]
        if use_pedalboard:
            filt = (
                HighpassFilter(cutoff_frequency_hz=float(cutoff))
                if mode == "hp"
                else LowpassFilter(cutoff_frequency_hz=float(cutoff))
            )
            stereo[:, start:end] = Pedalboard([filt])(chunk, sample_rate)
        else:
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


def compute_loudness_gain(stems: dict[str, np.ndarray], target_rms: float = 0.18) -> float:
    """Calcula ganancia de nivelación automática (±6 dB) para igualar energía entre pistas."""
    full = stems["vocals"] + stems["drums"] + stems["bass"] + stems["other"]
    rms = stem_rms(full)
    if rms <= 1e-6:
        return 1.0
    gain = target_rms / rms
    return float(np.clip(gain, 0.5, 2.0))


def snap_to_nearest_downbeat(
    target_sample: int,
    sample_rate: int,
    downbeat_grid: list[float],
    min_sample: int,
    max_sample: int,
) -> int:
    """Ajusta un punto de mezcla al downbeat más cercano dentro de los límites."""
    if not downbeat_grid or max_sample <= min_sample:
        return max(min_sample, min(max_sample, target_sample))
    candidates = [
        int(sec * sample_rate)
        for sec in downbeat_grid
        if min_sample <= int(sec * sample_rate) <= max_sample
    ]
    if not candidates:
        return max(min_sample, min(max_sample, target_sample))
    return min(candidates, key=lambda idx: abs(idx - target_sample))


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


def apply_vocal_reverb_echo(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Aplica eco rítmico y reverb espacial estilo club a las voces salientes."""
    stereo = _ensure_stereo(audio)
    if stereo.shape[1] == 0:
        return stereo

    try:
        from pedalboard import Delay, HighpassFilter, Pedalboard, Reverb

        board = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=180.0),
                Delay(delay_seconds=0.375, feedback=0.38, mix=0.32),
                Reverb(room_size=0.55, damping=0.55, wet_level=0.30, dry_level=0.88),
            ]
        )
        return _ensure_stereo(board(stereo, sample_rate))
    except ImportError:
        out = stereo.copy()
        delay_samples = int(0.375 * sample_rate)
        if 0 < delay_samples < stereo.shape[1]:
            out[:, delay_samples:] += 0.32 * stereo[:, :-delay_samples]
        return out


def soft_limit_master(
    audio: np.ndarray,
    sample_rate: int,
    ceiling_db: float = -0.5,
) -> np.ndarray:
    """Limitador suave en el bus master para evitar clipping en superposiciones."""
    stereo = _ensure_stereo(audio)
    if stereo.shape[1] == 0:
        return stereo

    ceiling_linear = float(10.0 ** (ceiling_db / 20.0))

    try:
        from pedalboard import Limiter, Pedalboard

        board = Pedalboard([Limiter(threshold_db=ceiling_db, release_ms=80.0)])
        limited = _ensure_stereo(board(stereo, sample_rate))
        peak = float(np.max(np.abs(limited)))
        if peak > ceiling_linear:
            limited = limited * (ceiling_linear / peak)
        return limited.astype(np.float32)
    except ImportError:
        normalized = stereo / ceiling_linear
        return (np.tanh(normalized) * ceiling_linear).astype(np.float32)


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


def render_transition_window(
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    sample_rate: int,
    strategy: TransitionStrategy,
    bar_samples: int,
) -> np.ndarray:
    """Renderiza el bloque de cruce DJ profesional entre los stems de A y B."""
    if strategy == TransitionStrategy.DRUM_ROLL_CUT:
        # Festival Echo-Freeze + Washout HPF + Snare Stutter + Noise Riser -> Drop Impact
        bars = 4
        win_len = max(16, min(bar_samples * bars, stems_a["drums"].shape[1]))
        b_len = min(win_len, stems_b["drums"].shape[1])

        drums_a = _build_stutter_riser(stems_a["drums"][:, :win_len], bar_samples)
        drums_a = apply_progressive_highpass(
            drums_a, sample_rate, start_cutoff_hz=40.0, end_cutoff_hz=700.0, num_slices=8
        )
        drums_a *= _linear_fade(win_len, 1.0, 0.90)

        echo_vox_other = apply_vocal_reverb_echo(
            stems_a["vocals"][:, :win_len] + stems_a["other"][:, :win_len],
            sample_rate,
        )
        echo_vox_other = apply_progressive_highpass(
            echo_vox_other, sample_rate, start_cutoff_hz=120.0, end_cutoff_hz=1400.0, num_slices=8
        )
        echo_vox_other *= _linear_fade(win_len, 1.0, 0.25)
        bass_a = stems_a["bass"][:, :win_len] * _smooth_step_mask(win_len, win_len // 2)

        b_tease_full = stems_b["drums"][:, :win_len] + stems_b["other"][:, :win_len]
        b_tease = apply_progressive_highpass(
            b_tease_full,
            sample_rate,
            start_cutoff_hz=2000.0,
            end_cutoff_hz=380.0,
            num_slices=8,
        )
        tease_env = np.zeros(win_len, dtype=np.float32)
        tease_start = win_len // 2
        tease_env[tease_start:] = _linear_fade(win_len - tease_start, 0.0, 0.50)

        riser = synthesize_noise_sweep(win_len, sample_rate, rising=True, level=0.05)
        build_part = drums_a + echo_vox_other + bass_a + (b_tease * tease_env) + riser

        tail_start = max(0, win_len - bar_samples)
        tail_source = apply_vocal_reverb_echo(
            stems_a["vocals"][:, tail_start:win_len] + stems_a["other"][:, tail_start:win_len],
            sample_rate,
        )
        tail_pad = np.zeros((2, b_len), dtype=np.float32)
        t_len = min(tail_source.shape[1], b_len)
        tail_pad[:, :t_len] = tail_source[:, :t_len] * _linear_fade(t_len, 0.42, 0.0)
        downlifter = synthesize_noise_sweep(
            min(bar_samples * 2, b_len), sample_rate, rising=False, level=0.045
        )
        down_pad = np.zeros((2, b_len), dtype=np.float32)
        down_pad[:, :downlifter.shape[1]] = downlifter

        drop_b = (
            stems_b["vocals"][:, :b_len]
            + stems_b["drums"][:, :b_len]
            + stems_b["bass"][:, :b_len]
            + stems_b["other"][:, :b_len]
            + tail_pad
            + down_pad
        )
        return np.concatenate([build_part, drop_b], axis=1)

    bars = 16
    window_len = max(16, bar_samples * bars)
    len_a = min(window_len, stems_a["drums"].shape[1])
    len_b = min(window_len, stems_b["drums"].shape[1])
    mix_len = min(len_a, len_b)
    fade_out_eq, fade_in_eq = _equal_power_fades(mix_len)
    duck_b_by_vox_a = compute_vocal_ducking_envelope(
        stems_a["vocals"][:, :mix_len], sample_rate, depth=0.55
    )

    if strategy == TransitionStrategy.ACAPELLA_OUT:
        # Pro Mashup: Acapella de A sobre beat de B con X-filter y ducking reactivo
        mid = mix_len // 2
        vocals_a = apply_vocal_reverb_echo(stems_a["vocals"][:, :mix_len], sample_rate)
        vox_a_env = np.ones(mix_len, dtype=np.float32)
        vox_a_env[mid:] = _linear_fade(mix_len - mid, 1.0, 0.14)
        vocals_a *= vox_a_env

        drums_a = stems_a["drums"][:, :mix_len] * fade_out_eq
        other_a = apply_progressive_lowpass(
            stems_a["other"][:, :mix_len],
            sample_rate,
            start_cutoff_hz=15000.0,
            end_cutoff_hz=350.0,
            num_slices=16,
        ) * _linear_fade(mix_len, 0.90, 0.0)
        bass_a = stems_a["bass"][:, :mix_len] * _smooth_step_mask(mix_len, mid, ramp_samples=1024)

        drums_b = apply_progressive_highpass(
            stems_b["drums"][:, :mix_len],
            sample_rate,
            start_cutoff_hz=650.0,
            end_cutoff_hz=30.0,
            num_slices=16,
        ) * fade_in_eq

        bass_b = stems_b["bass"][:, :mix_len] * (
            1.0 - _smooth_step_mask(mix_len, mid, ramp_samples=1024)
        )
        other_b = (
            stems_b["other"][:, :mix_len]
            * _linear_fade(mix_len, 0.25, 0.95)
            * duck_b_by_vox_a
        )
        vox_b_env = np.zeros(mix_len, dtype=np.float32)
        vox_b_start = int(mix_len * 0.65)
        vox_b_env[vox_b_start:] = _linear_fade(mix_len - vox_b_start, 0.0, 0.95)
        vocals_b = stems_b["vocals"][:, :mix_len] * vox_b_env * duck_b_by_vox_a

        return vocals_a + drums_a + bass_a + other_a + drums_b + bass_b + other_b + vocals_b

    # Estrategia 1: Complementary X-Filter EQ Blend + Bass Swap en compás 13
    swap_point = max(1, int(mix_len * 0.75))
    bass_mask_a = _smooth_step_mask(mix_len, swap_point, ramp_samples=1024)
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
    )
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

    vox_a_fade = _linear_fade(mix_len, 0.95, 0.0)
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

        loaded: list[tuple[SequencedStep, dict[str, np.ndarray], int]] = []
        for step in steps:
            rec = self.db.get_stems_by_hash(step.track.file_hash)
            if rec is None:
                raise RuntimeError(
                    f"La pista '{step.track.file_name}' no tiene stems separados en caché."
                )
            stems, sr = self._load_stems_from_cache(rec)
            gain = compute_loudness_gain(stems)
            if abs(gain - 1.0) >= 0.02:
                stems = {name: (audio * gain).astype(np.float32) for name, audio in stems.items()}
            loaded.append((step, stems, sr))

        master_sr = loaded[0][2]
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
            append_segment(self._sum_stems(loaded[0][1]), loaded[0][0].track)
        else:
            prev_offset = 0
            for idx in range(len(loaded) - 1):
                step_a, stems_a, _ = loaded[idx]
                step_b, stems_b, _ = loaded[idx + 1]
                track_a = step_a.track
                track_b = step_b.track

                bar_sec = (60.0 / max(track_a.bpm, 1.0)) * BEATS_PER_BAR
                bar_samples = max(1, int(bar_sec * master_sr))
                a_len = stems_a["drums"].shape[1]

                probe_start = max(
                    prev_offset,
                    min(a_len - bar_samples * 8, int(track_a.outro_start_sec * master_sr)),
                )
                probe_a = self._slice_stems(
                    stems_a,
                    probe_start,
                    min(a_len, probe_start + bar_samples * 8),
                )
                vox_rms = stem_rms(probe_a["vocals"])
                full_rms = stem_rms(self._sum_stems(probe_a))

                strategy = choose_transition_strategy(
                    track_a,
                    track_b,
                    step_b.incoming_edge,
                    vocals_a_rms=vox_rms,
                    full_a_rms=full_rms,
                )

                stretch_rate = compute_beatmatch_rate(track_a.bpm, track_b.bpm)
                if strategy != TransitionStrategy.DRUM_ROLL_CUT and abs(stretch_rate - 1.0) >= 1e-4:
                    stems_b_adj = {
                        name: time_stretch_stem(audio, master_sr, stretch_rate)
                        for name, audio in stems_b.items()
                    }
                else:
                    stems_b_adj = stems_b
                    stretch_rate = 1.0

                trans_bars = 4 if strategy == TransitionStrategy.DRUM_ROLL_CUT else 16
                trans_samples = bar_samples * trans_bars

                outro_sample = int(track_a.outro_start_sec * master_sr)
                outro_start_idx = snap_to_nearest_downbeat(
                    outro_sample,
                    master_sr,
                    track_a.downbeat_grid,
                    min_sample=prev_offset,
                    max_sample=max(prev_offset, a_len - trans_samples),
                )
                if outro_start_idx > prev_offset:
                    body_slice = self._slice_stems(stems_a, prev_offset, outro_start_idx)
                    append_segment(self._sum_stems(body_slice), track_a)

                b_entry = find_first_active_beat_sample(stems_b_adj, master_sr, track_b)
                b_entry = align_beat_transient(stems_b_adj["drums"], b_entry, master_sr)
                b_len = stems_b_adj["drums"].shape[1]
                if b_entry + trans_samples > b_len:
                    b_entry = max(0, b_len - trans_samples)

                win_a = self._slice_stems(stems_a, outro_start_idx, outro_start_idx + trans_samples)
                win_b = self._slice_stems(stems_b_adj, b_entry, b_entry + trans_samples)
                transition_audio = render_transition_window(
                    win_a,
                    win_b,
                    master_sr,
                    strategy,
                    bar_samples,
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
                    trans_samples
                    if strategy != TransitionStrategy.DRUM_ROLL_CUT
                    else min(trans_samples, b_len - b_entry)
                )
                prev_offset = min(b_len, b_entry + extra_b)
                loaded[idx + 1] = (step_b, stems_b_adj, master_sr)

            _, last_stems, _ = loaded[-1]
            if prev_offset < last_stems["drums"].shape[1]:
                tail = self._sum_stems(
                    self._slice_stems(last_stems, prev_offset, last_stems["drums"].shape[1])
                )
                append_segment(tail, loaded[-1][0].track)

        full_mix = np.concatenate(segments, axis=1)
        mastered = soft_limit_master(full_mix, master_sr, ceiling_db=-0.5)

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
