"""Estrategias de transición DJ: cuál elegir y cómo renderizar la ventana de cruce."""

from __future__ import annotations

from enum import Enum

import numpy as np

from src.config import (
    BEATMATCH_TOLERANCE,
    BEATS_PER_BAR,
    DEFAULT_TRANSITION_BARS,
    DRUM_ROLL_CUT_BARS,
    MASTER_CEILING_DB,
)
from src.db import TrackMetadata
from src.dsp import (
    _echo_wet,
    _equal_power_fades,
    _linear_fade,
    _smooth_step_mask,
    apply_progressive_highpass,
    apply_progressive_lowpass,
    compute_vocal_ducking_envelope,
    is_beatmatchable,
)
from src.sequencer import TransitionEdge

STEM_NAMES = ("vocals", "drums", "bass", "other")
# Subida máxima con la que `ride_crossfade_level` compensa el bajón del render.
MAX_LEVEL_RIDE_DB: float = 3.0
# Por debajo de este nivel (dBFS de RMS) no se compensa: es silencio o cola.
RIDE_SILENCE_DB: float = -60.0


class TransitionStrategy(str, Enum):
    """Catálogo de 5 estrategias DJ profesionales con stems."""

    BASS_SWAP = "bass_swap"          # Blend / EQ Mix
    STEM_SWAP = "stem_swap"          # Stem Swap (intercambio en 2 bloques)
    ACAPELLA_OUT = "acapella_out"    # Loop Roll / Acapella Intro
    DRUM_ROLL_CUT = "drum_roll_cut"  # Drum Roll / Breakdown Cut (loop de batería)
    FILTER_SWEEP = "filter_sweep"    # Bass Swap + Filter Sweep hacia drop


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

    can_beatmatch = is_beatmatchable(track_a.bpm, track_b.bpm, tolerance=BEATMATCH_TOLERANCE)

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

    # Si el tempo no se puede cuadrar, un solape largo sonaría desfasado: corte seco.
    return TransitionStrategy.DRUM_ROLL_CUT


def fit_transition_bars(
    requested_bars: int,
    bar_samples: int,
    available_a: int,
    available_b: int,
) -> int:
    """Reduce la transición a la mitad hasta que quepa en la mitad de cada pista.

    Evita que una pista corta se quede sin cuerpo o que la ventana se trunque a
    mitad de compás. Con pistas de duración normal se respeta lo pedido.
    """
    bars = max(1, int(requested_bars))
    limit = max(0, min(available_a, available_b) // 2)
    while bars > 1 and bars * bar_samples > limit:
        bars //= 2
    return bars


def build_drum_loop(
    bar: np.ndarray,
    bars: int,
    beats_per_bar: int = BEATS_PER_BAR,
    seam_samples: int = 128,
) -> np.ndarray:
    """Repite un compás de batería `bars` veces; el último es un redoble.

    El redoble toca los dos primeros beats del compás y después repite cuatro
    veces el primer medio beat (corcheas), para empujar hacia la entrada de B.
    Cada trozo acaba con un fade de `seam_samples` para que los empalmes no
    hagan clic; el principio no se suaviza porque es un golpe de downbeat.
    """
    bar_len = bar.shape[1]
    beat = max(1, bar_len // beats_per_bar)
    half = max(1, beat // 2)
    roll = [bar[:, : 2 * beat]] + [bar[:, :half]] * 4
    pieces = [bar] * max(0, bars - 1) + roll

    def faded(piece: np.ndarray) -> np.ndarray:
        out = piece.astype(np.float32, copy=True)
        n = min(seam_samples, out.shape[1] // 2)
        if n > 1:
            out[:, -n:] *= _linear_fade(n, 1.0, 0.0)
            out[:, : min(16, n)] *= _linear_fade(min(16, n), 0.0, 1.0)
        return out

    loop = np.concatenate([faded(p) for p in pieces], axis=1)
    total = bar_len * bars
    if loop.shape[1] < total:
        loop = np.pad(loop, ((0, 0), (0, total - loop.shape[1])))
    return loop[:, :total]


def _render_drum_roll_cut(
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    sample_rate: int,
    bar_samples: int,
    bpm_a: float,
) -> np.ndarray:
    """Corte para tempos o tonalidades que no encajan (Drum Roll / Breakdown Cut).

    Durante el primer beat se cortan melodía, voz y bajo de A, que dejan solo una
    cola de eco; la batería de A sigue en loop de un compás durante
    `DRUM_ROLL_CUT_BARS` compases, con redoble en el último; y B entra de golpe
    con sus cuatro stems.
    """
    bars = DRUM_ROLL_CUT_BARS
    bar_len = max(16, min(bar_samples, stems_a["drums"].shape[1]))
    loop_len = bar_len * bars
    beat = max(1, bar_len // BEATS_PER_BAR)
    b_len = min(loop_len, stems_b["drums"].shape[1])

    drum_loop = build_drum_loop(stems_a["drums"][:, :bar_len], bars)

    # Corte de melodía, voz y bajo de A a lo largo del primer beat.
    cut_len = min(bar_len, stems_a["bass"].shape[1])
    cut = _smooth_step_mask(cut_len, beat // 2, ramp_samples=beat)
    dry_melody = np.zeros((2, loop_len), dtype=np.float32)
    dry_melody[:, :cut_len] = (stems_a["vocals"][:, :cut_len] + stems_a["other"][:, :cut_len]) * cut
    bass = np.zeros((2, loop_len), dtype=np.float32)
    bass[:, :cut_len] = stems_a["bass"][:, :cut_len] * cut

    # El eco de lo cortado se apaga a lo largo del loop y desaparece antes del drop.
    wet = _echo_wet(dry_melody, sample_rate, bpm_a)[:, :loop_len]
    wet_env = np.ones(loop_len, dtype=np.float32)
    wet_env[-bar_len:] = _linear_fade(bar_len, 1.0, 0.0)
    build = drum_loop + dry_melody + bass + wet * 0.7 * wet_env

    drop_b = (
        stems_b["vocals"][:, :b_len]
        + stems_b["drums"][:, :b_len]
        + stems_b["bass"][:, :b_len]
        + stems_b["other"][:, :b_len]
    )
    return np.concatenate([build, drop_b], axis=1)


def _late_fade_in(length: int, start_ratio: float) -> np.ndarray:
    """Silencio hasta `start_ratio` de la ventana y luego subida de potencia constante."""
    env = np.zeros(length, dtype=np.float32)
    start = min(length, max(0, int(length * start_ratio)))
    env[start:] = _equal_power_fades(length - start)[1]
    return env


def render_transition_window(
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    sample_rate: int,
    strategy: TransitionStrategy,
    bar_samples: int,
    harmonic_compatible: bool = True,
    bpm_a: float = 120.0,
    swap_point_ratio: float | None = None,
    ducking_depth: float = 0.55,
    filter_intensity: float = 1.0,
    transition_bars: int = DEFAULT_TRANSITION_BARS,
) -> np.ndarray:
    """Renderiza el bloque de cruce DJ profesional entre los stems de A y B.

    `transition_bars` fija la duración de las estrategias largas; drum_roll_cut
    siempre dura `DRUM_ROLL_CUT_BARS`.
    """
    if strategy == TransitionStrategy.DRUM_ROLL_CUT:
        return _render_drum_roll_cut(stems_a, stems_b, sample_rate, bar_samples, bpm_a)

    mixed = _render_long_strategy(
        stems_a,
        stems_b,
        sample_rate,
        strategy,
        bar_samples,
        harmonic_compatible=harmonic_compatible,
        bpm_a=bpm_a,
        swap_point_ratio=swap_point_ratio,
        ducking_depth=ducking_depth,
        filter_intensity=filter_intensity,
        transition_bars=transition_bars,
    )
    n = mixed.shape[1]
    solo_a = sum(stems_a[k][:, :n] for k in STEM_NAMES)
    solo_b = sum(stems_b[k][:, :n] for k in STEM_NAMES)
    return mixed * ride_crossfade_level(mixed, solo_a, solo_b, bar_samples)


def ride_crossfade_level(
    mixed: np.ndarray,
    solo_a: np.ndarray,
    solo_b: np.ndarray,
    bar_samples: int,
    max_boost_db: float = MAX_LEVEL_RIDE_DB,
) -> np.ndarray:
    """Ganancia suave que devuelve el cruce al nivel de un crossfade ideal.

    Los filtros, los fades y el ducking de cada estrategia bajan el nivel en el
    centro del cruce aunque A y B suenen igual de fuerte. Aquí se mide, en
    ventanas de un compás que avanzan de beat en beat, cuánto queda por debajo de
    `cos²·A + sin²·B` (A y B solos, sin procesar) y se sube como mucho
    `max_boost_db`. Nunca se baja: un exceso (por ejemplo, dos bajos) lo marca la
    métrica de graves y no se tapa aquí.

    Tampoco sube lo que está por debajo de `RIDE_SILENCE_DB` (colas de reverb,
    fugas de la separación), ni un compás cuyo pico pasaría del techo del
    limitador, y la ganancia vuelve a 1 en los dos extremos para empalmar sin
    escalón con los cuerpos de A y B.
    """
    mixed = np.atleast_2d(mixed)
    n = mixed.shape[1]
    win = max(1, int(bar_samples))
    hop = max(1, win // BEATS_PER_BAR)
    solo_a, solo_b = np.atleast_2d(solo_a), np.atleast_2d(solo_b)
    if n < win or solo_a.shape[1] < n or solo_b.shape[1] < n:
        return np.ones(n, dtype=np.float32)
    max_gain = float(10.0 ** (max_boost_db / 20.0))
    silence = float(10.0 ** (RIDE_SILENCE_DB / 10.0))
    ceiling = float(10.0 ** (MASTER_CEILING_DB / 20.0))
    starts = np.arange(0, n - win + 1, hop)

    def power(audio: np.ndarray) -> np.ndarray:
        sq = np.mean(np.asarray(audio[:, :n], dtype=np.float64) ** 2, axis=0)
        csum = np.concatenate(([0.0], np.cumsum(sq)))
        return (csum[starts + win] - csum[starts]) / win

    p_mix, p_a, p_b = power(mixed), power(solo_a), power(solo_b)
    centers = starts + win / 2.0
    theta = centers / n * (np.pi / 2.0)
    ideal = np.cos(theta) ** 2 * p_a + np.sin(theta) ** 2 * p_b
    gains = np.ones_like(ideal)
    audible = (ideal > silence) & (p_mix > silence)
    gains[audible] = np.sqrt(ideal[audible] / p_mix[audible])
    peaks = np.array([float(np.max(np.abs(mixed[:, s:s + win]))) for s in starts])
    headroom = np.where(peaks > 0.0, ceiling / np.maximum(peaks, 1e-12), max_gain)
    gains = np.clip(np.minimum(gains, headroom), 1.0, max_gain)
    xs = np.concatenate(([0.0], centers, [n - 1.0]))
    ys = np.concatenate(([1.0], gains, [1.0]))
    return np.interp(np.arange(n), xs, ys).astype(np.float32)


def _render_long_strategy(
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    sample_rate: int,
    strategy: TransitionStrategy,
    bar_samples: int,
    harmonic_compatible: bool,
    bpm_a: float,
    swap_point_ratio: float | None,
    ducking_depth: float,
    filter_intensity: float,
    transition_bars: int,
) -> np.ndarray:
    """Render de las 4 estrategias largas, sin ajuste de nivel."""
    bars = max(1, int(transition_bars))
    window_len = max(16, bar_samples * bars)
    len_a = min(window_len, stems_a["drums"].shape[1])
    len_b = min(window_len, stems_b["drums"].shape[1])
    mix_len = min(len_a, len_b)
    fade_out_eq, fade_in_eq = _equal_power_fades(mix_len)
    # El ducking se libera al final para que B termine al 100% (sin salto al cuerpo de B)
    mix_a_full = sum(stems_a[k][:, :mix_len] for k in STEM_NAMES)
    duck_raw = compute_vocal_ducking_envelope(
        stems_a["vocals"][:, :mix_len],
        sample_rate,
        depth=float(np.clip(ducking_depth, 0.2, 0.75)),
        reference=mix_a_full,
    )
    duck_b_by_vox_a = 1.0 - (1.0 - duck_raw) * _linear_fade(mix_len, 1.0, 0.0)
    filt_scale = float(np.clip(filter_intensity, 0.35, 1.0))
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
        other_a = stems_a["other"][:, :mix_len] * fade_out_eq * harm_mute_a
        vox_a = stems_a["vocals"][:, :mix_len] * fade_out_eq * harm_mute_a

        drums_b = apply_progressive_highpass(
            stems_b["drums"][:, :mix_len],
            sample_rate,
            start_cutoff_hz=400.0,
            end_cutoff_hz=30.0,
            num_slices=16,
        ) * fade_in_eq
        bass_b = stems_b["bass"][:, :mix_len] * bass_mask_b
        other_b = stems_b["other"][:, :mix_len] * fade_in_eq * duck_b_by_vox_a
        vox_b = stems_b["vocals"][:, :mix_len] * _late_fade_in(mix_len, 0.55)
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
        vox_a_env[mid:] = _equal_power_fades(mix_len - mid)[0]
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
        ) * fade_out_eq * harm_mute_a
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
        other_b = stems_b["other"][:, :mix_len] * fade_in_eq * duck_b_by_vox_a
        vocals_b = stems_b["vocals"][:, :mix_len] * _late_fade_in(mix_len, 0.65) * duck_b_by_vox_a

        return vocals_a + drums_a + bass_a + other_a + drums_b + bass_b + other_b + vocals_b

    # Estrategia 1: Bass Swap + Beatmatch. B entra con HPF progresivo durante toda la
    # ventana y el bajo se intercambia en un golpe de compás: por defecto el último,
    # es decir, el compás N+1 (el 17 con 16 compases), como pide la guía.
    ramp = 2048
    if swap_point_ratio is None:
        swap_point = max(1, mix_len - ramp // 2)
    else:
        ratio = float(np.clip(swap_point_ratio, 0.42, 0.78))
        swap_bar = max(1, int(round(bars * ratio)))
        swap_point = max(1, min(mix_len - ramp // 2, swap_bar * bar_samples))
    bass_mask_a = _smooth_step_mask(mix_len, swap_point, ramp_samples=ramp)
    bass_mask_b = 1.0 - bass_mask_a
    # La voz de B entra en el último cuarto, para no chocar con la de A ni saltar al cuerpo.
    vox_b_start = min(swap_point, int(mix_len * 0.75))

    drums_a_filt = apply_progressive_lowpass(
        stems_a["drums"][:, :mix_len],
        sample_rate,
        start_cutoff_hz=16000.0,
        end_cutoff_hz=max(280.0, 450.0 / filt_scale),
        num_slices=16,
    )
    other_a_filt = apply_progressive_lowpass(
        stems_a["other"][:, :mix_len],
        sample_rate,
        start_cutoff_hz=15000.0,
        end_cutoff_hz=max(240.0, 350.0 / filt_scale),
        num_slices=16,
    ) * harm_mute_a
    drums_b_filt = apply_progressive_highpass(
        stems_b["drums"][:, :mix_len],
        sample_rate,
        start_cutoff_hz=max(220.0, 800.0 * filt_scale),
        end_cutoff_hz=30.0,
        num_slices=16,
    )
    other_b_filt = apply_progressive_highpass(
        stems_b["other"][:, :mix_len],
        sample_rate,
        start_cutoff_hz=max(200.0, 650.0 * filt_scale),
        end_cutoff_hz=35.0,
        num_slices=16,
    )

    vox_a_fade = fade_out_eq * harm_mute_a
    vox_b_env = _late_fade_in(mix_len, vox_b_start / max(1, mix_len))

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
