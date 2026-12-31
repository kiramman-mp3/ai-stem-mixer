"""Búsqueda de puntos de mezcla: Hot Cues de entrada/salida y alineación de fase."""

from __future__ import annotations

import numpy as np

from src.db import TrackMetadata
from src.dsp import stem_rms
from src.quality import kick_envelope, onset_hop


# Para aceptar un desfase de más de medio beat, su correlación debe superar a
# la mejor dentro de ±medio beat por este factor (y por `FAR_LAG_MIN_GAIN`).
FAR_LAG_RATIO: float = 1.5
FAR_LAG_MIN_GAIN: float = 0.05


def refine_beatmatch(
    drums_a: np.ndarray,
    drums_b: np.ndarray,
    b_entry: int,
    rate: float,
    sample_rate: int,
    bpm_a: float,
    max_rate_dev: float = 0.008,
    rate_step: float = 0.0005,
    max_shift_beats: int = 2,
) -> tuple[int, float]:
    """Ajusta tempo y fase de B escuchando las baterías, no solo los BPM guardados.

    `drums_a` es la batería de A en la ventana de cruce; `drums_b`, la batería
    completa de B sin estirar, y `b_entry`, la entrada estimada en B. Prueba
    factores de tiempo en `rate ± max_rate_dev` y desfases de hasta
    `max_shift_beats` beats, y se queda con la pareja que maximiza la
    correlación de bombos en toda la ventana. Así se corrige la deriva (un BPM
    con un 0,3 % de error desfasa decenas de ms en 16 compases) y la fase a la vez.

    Un desfase de más de medio beat solo se acepta si correlaciona claramente
    mejor que el mejor dentro de ±medio beat: corrige un inicio de compás mal
    estimado en una de las dos canciones (con bombo en el 1 y el 3, un beat de
    error cruza los bombos con los contratiempos) sin saltar de beat por ruido.

    La búsqueda usa envolventes de ~1 ms reescaladas por interpolación, que tienen
    la misma temporización que el audio estirado y cuestan mucho menos que
    estirar con Rubber Band cada candidato. Devuelve `(b_entry, rate)`; si no hay
    ataques suficientes devuelve la entrada y el factor originales.
    """
    from scipy.signal import correlate

    hop = onset_hop(sample_rate)
    env_a = kick_envelope(drums_a, sample_rate)
    n_a = env_a.size
    if n_a < 64 or not np.any(env_a):
        return b_entry, rate

    beat = 60.0 * sample_rate / max(bpm_a, 1.0) / hop  # en tramas
    half_beat = int(0.5 * beat)
    max_lag = max(half_beat, int(max_shift_beats * beat))
    max_rate = rate * (1.0 + max_rate_dev)
    pad = int(max_lag * max_rate) + 2
    src_start = max(0, b_entry - pad * hop)
    src_end = min(drums_b.shape[1], b_entry + int((n_a + max_lag) * max_rate * hop) + pad * hop)
    env_b = kick_envelope(drums_b[:, src_start:src_end], sample_rate)
    if env_b.size < n_a // 2 or not np.any(env_b):
        return b_entry, rate

    base = (b_entry - src_start) / hop
    src_frames = np.arange(env_b.size, dtype=np.float64)
    out_frames = np.arange(-max_lag, n_a + max_lag, dtype=np.float64)
    env_a_c = env_a - env_a.mean()
    norm_a = float(np.linalg.norm(env_a_c)) or 1.0
    lags = np.arange(-max_lag, max_lag + 1)
    near = np.abs(lags) <= half_beat

    best_near = (-np.inf, rate, 0)
    best_far = (-np.inf, rate, 0)
    steps = int(round(max_rate_dev / rate_step))
    for k in range(-steps, steps + 1):
        cand = rate * (1.0 + k * rate_step)
        pos = base + out_frames * cand
        stretched = np.interp(pos, src_frames, env_b, left=0.0, right=0.0)
        # scores[j] = correlación con un retardo de lags[j] tramas
        scores = correlate(stretched, env_a_c, mode="valid", method="fft") / norm_a
        j = int(np.argmax(np.where(near, scores, -np.inf)))
        if scores[j] > best_near[0]:
            best_near = (float(scores[j]), cand, int(lags[j]))
        if not near.all():
            j = int(np.argmax(np.where(near, -np.inf, scores)))
            if scores[j] > best_far[0]:
                best_far = (float(scores[j]), cand, int(lags[j]))

    best = best_near
    threshold = max(best_near[0], 0.0) * FAR_LAG_RATIO + FAR_LAG_MIN_GAIN
    if best_far[0] > threshold:
        best = best_far
    _score, best_rate, lag = best
    new_entry = b_entry + int(round(lag * hop * best_rate))
    return max(0, new_entry), round(float(best_rate), 6)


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
