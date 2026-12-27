"""Estrategias de transición DJ: cuál elegir y cómo renderizar la ventana de cruce."""

from __future__ import annotations

from enum import Enum

import numpy as np

from src.config import BEATMATCH_TOLERANCE, DEFAULT_TRANSITION_BARS, DRUM_ROLL_CUT_BARS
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


class TransitionStrategy(str, Enum):
    """Catálogo de 5 estrategias DJ profesionales con stems."""

    BASS_SWAP = "bass_swap"          # Blend / EQ Mix
    STEM_SWAP = "stem_swap"          # Stem Swap (intercambio en 2 bloques)
    ACAPELLA_OUT = "acapella_out"    # Loop Roll / Acapella Intro
    DRUM_ROLL_CUT = "drum_roll_cut"  # Echo Out / Reverb Freeze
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
        # Echo Out rápido (2 compases) -> Golpe 1 de B con cola reverb limpia
        bars = DRUM_ROLL_CUT_BARS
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

    bars = max(1, int(transition_bars))
    window_len = max(16, bar_samples * bars)
    len_a = min(window_len, stems_a["drums"].shape[1])
    len_b = min(window_len, stems_b["drums"].shape[1])
    mix_len = min(len_a, len_b)
    fade_out_eq, fade_in_eq = _equal_power_fades(mix_len)
    # El ducking se libera al final para que B termine al 100% (sin salto al cuerpo de B)
    duck_raw = compute_vocal_ducking_envelope(
        stems_a["vocals"][:, :mix_len], sample_rate, depth=float(np.clip(ducking_depth, 0.2, 0.75))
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

    vox_a_fade = _linear_fade(mix_len, 1.0, 0.0) * harm_mute_a
    vox_b_env = np.zeros(mix_len, dtype=np.float32)
    vox_b_env[vox_b_start:] = _linear_fade(mix_len - vox_b_start, 0.0, 1.0)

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
