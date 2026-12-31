"""Procesado de señal de bajo nivel para el motor de mezcla.

Tempo (beatmatch y time-stretch), filtros progresivos, envolventes, fades,
eco/reverb y el limitador del bus master. No sabe nada de pistas ni de
estrategias: solo transforma arrays `(2, n)` de float32.
"""

from __future__ import annotations

import logging
import shutil

import numpy as np

from src.config import MASTER_CEILING_DB

logger = logging.getLogger(__name__)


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


class TimeStretchUnavailableError(RuntimeError):
    """No hay ningún motor de time-stretch que conserve el tono."""


def time_stretch_stem(audio: np.ndarray, sample_rate: int, rate: float) -> np.ndarray:
    """Ajusta el tempo sin cambiar el tono (Rubber Band vía `pedalboard` o `pyrubberband`).

    Si ningún motor funciona lanza `TimeStretchUnavailableError`. No se recurre a
    remuestrear: eso cambia el tono (como el pitch fader sin key lock) y la
    canción entraría desafinada respecto a la otra.
    """
    stereo = _ensure_stereo(audio)
    if abs(rate - 1.0) < 1e-4 or stereo.shape[1] == 0:
        return stereo

    errors: list[str] = []
    try:
        import pedalboard

        stretched = pedalboard.time_stretch(
            np.ascontiguousarray(stereo, dtype=np.float32),
            float(sample_rate),
            stretch_factor=float(rate),
            # El motor R3 (high_quality=True) desplaza el contenido ~0,16 % aunque la
            # longitud final sea exacta: en 16 compases desfasa las baterías decenas de
            # ms. El motor R2 respeta la temporización y, con transitorios "crisp",
            # suena limpio en los ratios pequeños del beatmatching (<6 %).
            high_quality=False,
            transient_mode="crisp",
        )
        return _ensure_stereo(stretched)
    except Exception as exc:  # pragma: no cover - depende de la build de pedalboard
        logger.warning("pedalboard.time_stretch no disponible (%s).", exc)
        errors.append(f"pedalboard: {exc}")

    if shutil.which("rubberband") is not None:
        try:
            import pyrubberband as pyrb

            stretched = pyrb.time_stretch(stereo.T, sample_rate, rate)
            return _ensure_stereo(stretched.T)
        except Exception as exc:
            logger.warning("pyrubberband falló (%s).", exc)
            errors.append(f"pyrubberband: {exc}")
    else:
        errors.append("pyrubberband: no se encontró el ejecutable `rubberband`")

    raise TimeStretchUnavailableError(
        "No se pudo ajustar el tempo sin cambiar el tono ("
        + "; ".join(errors)
        + "). Reinstala las dependencias con `pip install -r requirements.txt` "
        "o instala Rubber Band (`rubberband`) y vuelve a intentarlo."
    )


def apply_tempo_ramp(
    audio: np.ndarray,
    sample_rate: int,
    start_rate: float,
    end_rate: float = 1.0,
) -> np.ndarray:
    """Aplica una rampa gradual de tempo (`start_rate` -> `end_rate`) sin alterar el tono."""
    stereo = _ensure_stereo(audio)
    n = stereo.shape[1]
    if n < 64 or (abs(start_rate - 1.0) < 1e-4 and abs(end_rate - 1.0) < 1e-4):
        return stereo

    try:
        import pedalboard

        factors = np.linspace(float(start_rate), float(end_rate), n, dtype=np.float64)
        ramped = pedalboard.time_stretch(
            np.ascontiguousarray(stereo, dtype=np.float32),
            float(sample_rate),
            stretch_factor=factors,
            high_quality=False,  # mismo motor R2 que time_stretch_stem (ver allí)
            transient_mode="crisp",
        )
        return _ensure_stereo(ramped)
    except Exception as exc:
        # Sin rampa variable: tempo medio constante (sigue conservando el tono).
        logger.warning("Rampa de tempo no disponible (%s); uso el tempo medio.", exc)
        avg_rate = 0.5 * (start_rate + end_rate)
        return time_stretch_stem(stereo, sample_rate, avg_rate)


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
    reference: np.ndarray | None = None,
) -> np.ndarray:
    """Genera una envolvente [1.0 - depth, 1.0] que atenúa B cuando canta A.

    Con `reference` (la mezcla completa de A en la ventana), la envolvente se
    normaliza con el pico de esa mezcla y no con el de la voz: una voz floja
    frente al resto de A apenas atenúa a B, y solo una voz que domina la mezcla
    llega a la profundidad completa.
    """
    stereo = _ensure_stereo(vocals_audio)
    length = stereo.shape[1]
    if length == 0:
        return np.empty(0, dtype=np.float32)

    win = max(1, int(0.08 * sample_rate))
    kernel = np.ones(win, dtype=np.float32) / float(win)

    def smoothed(audio: np.ndarray) -> np.ndarray:
        return np.convolve(np.mean(np.abs(audio), axis=0), kernel, mode="same")

    smooth_env = smoothed(stereo)
    peak = float(np.max(smooth_env)) if smooth_env.size > 0 else 0.0
    if reference is not None:
        ref = _ensure_stereo(reference)[:, :length]
        if ref.shape[1]:
            peak = max(peak, float(np.max(smoothed(ref))))
    if peak <= 1e-6:
        return np.ones(length, dtype=np.float32)

    norm_env = np.clip(smooth_env / peak, 0.0, 1.0)
    return (1.0 - depth * norm_env).astype(np.float32)


def fit_stem_gains(
    stems: dict[str, np.ndarray],
    original: np.ndarray,
    decimate: int = 7,
) -> dict[str, float]:
    """Recupera el balance real de la mezcla: ajusta ganancias para que Σ stems ≈ original.

    Los stems se guardan normalizados con una ganancia común, pero la separación no es
    perfecta (fugas entre stems, energía que Demucs reparte de más o de menos), así
    que su suma directa no suena igual que la canción original. Se corrige con una
    ganancia por stem ajustada por mínimos cuadrados.
    """
    names = ("vocals", "drums", "bass", "other")
    n = min(original.shape[1], *(stems[k].shape[1] for k in names))
    if n < 1024:
        return {k: 1.0 for k in names}
    a = np.stack([stems[k][:, :n:decimate].ravel() for k in names], axis=1).astype(np.float64)
    b = original[:, :n:decimate].ravel().astype(np.float64)
    gains, *_ = np.linalg.lstsq(a, b, rcond=None)
    return {k: float(np.clip(g, 0.05, 4.0)) for k, g in zip(names, gains)}


def limit_peaks(
    audio: np.ndarray,
    sample_rate: int,
    ceiling_db: float = MASTER_CEILING_DB,
    lookahead_ms: float = 5.0,
    release_db_per_sec: float = 30.0,
    initial_attenuation_db: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Limitador de picos con anticipación; devuelve el audio y la atenuación final.

    1. Atenuación necesaria por muestra (en dB) para que el pico estéreo quede en
       `ceiling_db`; cero bajo el techo.
    2. Release lineal en dB: la atenuación baja `release_db_per_sec` por segundo.
       Es `max_k(req[k] - r·(n-k))`, que se calcula con un máximo acumulado sin
       bucles por muestra. `initial_attenuation_db` es la atenuación con la que
       terminó el bloque anterior, para que el release continúe entre bloques.
    3. Anticipación: máximo hacia delante en `lookahead_ms` y media móvil causal
       de la misma longitud. Cada ventana de la media contiene el pico, así que
       la atenuación llega completa a él y la ganancia baja en rampa, sin clics.

    Solo se atenúan los picos y las rampas de anticipación y release que los
    rodean; el resto de la señal sale idéntico. Ambos canales reciben la misma
    ganancia para no mover la imagen estéreo.
    """
    if release_db_per_sec <= 0.0:
        raise ValueError("release_db_per_sec debe ser positivo.")
    stereo = _ensure_stereo(audio)
    n = stereo.shape[1]
    initial = max(0.0, float(initial_attenuation_db))
    if n == 0:
        return stereo, initial
    ceiling_linear = float(10.0 ** (ceiling_db / 20.0))
    peak = np.max(np.abs(stereo), axis=0).astype(np.float64)
    if initial <= 0.0 and float(np.max(peak)) <= ceiling_linear:
        return stereo.astype(np.float32), 0.0

    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    required = np.maximum(0.0, 20.0 * np.log10(np.maximum(peak, 1e-12) / ceiling_linear))
    rate = float(release_db_per_sec) / float(sample_rate)
    ramp = rate * np.arange(n, dtype=np.float64)
    released = np.maximum.accumulate(required + ramp) - ramp
    if initial > 0.0:
        released = np.maximum(released, initial - rate - ramp)

    look = max(1, int(round(lookahead_ms * 1e-3 * sample_rate)))
    # Ventana [k, k + look] y media de [k - look, k]: ambas incluyen el pico.
    ahead = maximum_filter1d(
        released, size=look + 1, origin=-((look + 1) // 2), mode="nearest"
    )
    smoothed = uniform_filter1d(ahead, size=look + 1, origin=look // 2, mode="nearest")
    attenuation = np.maximum(smoothed, required)
    # La suma deslizante de uniform_filter1d deja residuos de ~1e-9 dB.
    attenuation[attenuation < 1e-6] = 0.0

    gain = np.power(10.0, -attenuation / 20.0).astype(np.float32)
    out = stereo.astype(np.float32) * gain
    # Red de seguridad contra el redondeo; con la atenuación de arriba no actúa.
    np.clip(out, -ceiling_linear, ceiling_linear, out=out)
    return out, float(released[-1])


def soft_limit_master(
    audio: np.ndarray,
    sample_rate: int,
    ceiling_db: float = MASTER_CEILING_DB,
) -> np.ndarray:
    """`limit_peaks` para un bloque aislado (sin estado previo)."""
    return limit_peaks(audio, sample_rate, ceiling_db=ceiling_db)[0]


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
