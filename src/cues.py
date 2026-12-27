"""Búsqueda de puntos de mezcla: Hot Cues de entrada/salida y alineación de fase."""

from __future__ import annotations

import numpy as np

from src.db import TrackMetadata
from src.dsp import stem_rms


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

    grid = track.phrase_boundaries or track.downbeat_grid
    chosen = snap_to_nearest_downbeat(
        chosen,
        sample_rate,
        grid,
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

    grid = track.phrase_boundaries or track.downbeat_grid
    return snap_to_nearest_downbeat(
        best_idx,
        sample_rate,
        grid,
        min_sample=prev_offset,
        max_sample=max(prev_offset, total - trans_samples),
    )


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
