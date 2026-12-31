"""Métricas objetivas de calidad para cada transición renderizada.

Sirven para saber si un cambio en el motor de mezcla mejora o empeora el
resultado sin depender solo del oído. Todas se miden sobre el audio real:

* `peak_dbfs`: pico de la transición antes del limitador. Por encima de 0 dBFS
  la señal habría recortado sin limitador.
* `limited_ratio`: fracción de muestras por encima del techo del limitador
  (−1 dBFS), que son las que obligan a bajar la ganancia.
* `mean_level_diff_db`: mayor diferencia de RMS entre la transición entera y los
  cuerpos de A (justo antes) y de B (justo después). Depende sobre todo del
  contenido (un break dentro de la ventana la sube), así que es informativa y no
  genera avisos.
* `edge_jump_db`: salto de nivel en los bordes del cruce: último compás de A
  frente al primero de la transición, y último de la transición frente al
  primero de B. Es lo que se oye como un escalón.
* `level_dip_db`: cuánto cae algún compás de la transición por debajo de un
  crossfade ideal de potencia constante entre A y B solos en esa misma ventana.
  Aísla la caída que añade el render (fades, filtros, ducking) del contenido.
* `bass_excess_db`: cuánto supera la energía de graves (<150 Hz) de la
  transición a la de los cuerpos que la rodean. Un valor alto indica dos bajos
  sonando a la vez.
* `beat_offset_ms`: desfase entre los golpes de batería de A y B dentro del
  solape, por correlación cruzada de sus envolventes de ataque. `None` cuando no
  hay solape de baterías (drum_roll_cut).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.config import MASTER_CEILING_DB

# Umbrales a partir de los cuales una transición se marca con un aviso.
MAX_PEAK_DBFS: float = 0.0
MAX_LIMITED_RATIO: float = 0.01
MAX_EDGE_JUMP_DB: float = 3.0
MAX_LEVEL_DIP_DB: float = 3.0
MAX_BASS_EXCESS_DB: float = 3.0
MAX_BEAT_OFFSET_MS: float = 20.0

LIMITER_CEILING_LINEAR: float = float(10.0 ** (MASTER_CEILING_DB / 20.0))
# Sube cuando cambia cómo se calcula alguna métrica: invalida las puntuaciones
# guardadas en la caché de entrenamiento (`brain_training.pair_key`).
QUALITY_METRICS_VERSION: int = 3
BASS_CUTOFF_HZ: float = 150.0
# Nivel (dBFS de RMS) por debajo del cual un compás cuenta como silencio.
SILENCE_DB: float = -60.0
SILENCE_POWER: float = float(10.0 ** (SILENCE_DB / 10.0))


@dataclass(frozen=True, slots=True)
class TransitionQuality:
    """Métricas medidas sobre una transición y los avisos que generan."""

    peak_dbfs: float
    limited_ratio: float
    mean_level_diff_db: float
    edge_jump_db: float
    level_dip_db: float
    bass_excess_db: float
    beat_offset_ms: float | None
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.warnings

    @property
    def score(self) -> float:
        """Puntuación en (0, 1]: 1 es perfecto; baja con cada métrica que se acerca a su umbral.

        Cada métrica se divide por su umbral y se eleva al cuadrado, de modo que
        quedar a la mitad del umbral apenas resta y pasarlo resta mucho.
        """
        terms = [
            max(0.0, self.peak_dbfs + 3.0) / (MAX_PEAK_DBFS + 3.0),
            self.limited_ratio / MAX_LIMITED_RATIO,
            self.edge_jump_db / MAX_EDGE_JUMP_DB,
            self.level_dip_db / MAX_LEVEL_DIP_DB,
            max(0.0, self.bass_excess_db) / MAX_BASS_EXCESS_DB,
            0.0 if self.beat_offset_ms is None else self.beat_offset_ms / MAX_BEAT_OFFSET_MS,
        ]
        return round(1.0 / (1.0 + sum(t * t for t in terms)), 4)

    def as_dict(self) -> dict[str, object]:
        return {
            "peak_dbfs": self.peak_dbfs,
            "limited_ratio": self.limited_ratio,
            "mean_level_diff_db": self.mean_level_diff_db,
            "edge_jump_db": self.edge_jump_db,
            "level_dip_db": self.level_dip_db,
            "bass_excess_db": self.bass_excess_db,
            "beat_offset_ms": self.beat_offset_ms,
            "score": self.score,
            "warnings": list(self.warnings),
        }


def _mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio.astype(np.float64)
    return audio.astype(np.float64).mean(axis=0)


def _db(value: float) -> float:
    return float(20.0 * np.log10(max(value, 1e-9)))


def rms_db(audio: np.ndarray) -> float:
    """RMS en dBFS (−180 dB para silencio)."""
    if audio.size == 0:
        return -180.0
    return _db(float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))))


def peak_dbfs(audio: np.ndarray) -> float:
    if audio.size == 0:
        return -180.0
    return _db(float(np.max(np.abs(audio))))


def low_band(audio: np.ndarray, sample_rate: int, cutoff_hz: float = BASS_CUTOFF_HZ) -> np.ndarray:
    """Filtra graves con un Butterworth paso-bajo de 4.º orden."""
    if audio.shape[-1] < 32:
        return audio
    from scipy.signal import butter, sosfilt

    sos = butter(4, cutoff_hz, btype="lowpass", fs=sample_rate, output="sos")
    return sosfilt(sos, audio, axis=-1)


def onset_hop(sample_rate: int, hop_ms: float = 1.0) -> int:
    """Muestras por trama de la envolvente (≈ `hop_ms`; exacto solo si sr es múltiplo de 1000)."""
    return max(1, int(sample_rate * hop_ms / 1000.0))


def onset_envelope(audio: np.ndarray, sample_rate: int, hop_ms: float = 1.0) -> np.ndarray:
    """Envolvente de ataques: aumento positivo de energía por trama de `onset_hop` muestras."""
    mono = _mono(audio)
    hop = onset_hop(sample_rate, hop_ms)
    frames = mono.size // hop
    if frames < 3:
        return np.zeros(0)
    energy = np.sqrt(np.mean(np.square(mono[: frames * hop].reshape(frames, hop)), axis=1))
    flux = np.maximum(np.diff(energy, prepend=energy[0]), 0.0)
    return flux - flux.mean()


def kick_envelope(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Envolvente de ataques de los graves de la batería (bombo, `< BASS_CUTOFF_HZ`).

    Es la referencia de fase: hi-hats y cajas siguen patrones distintos en cada
    género (dembow, trap, house), así que correlacionar todos los ataques puede
    alinear un contratiempo con un tiempo; los bombos marcan el pulso que se oye.
    """
    return onset_envelope(low_band(audio, sample_rate), sample_rate)


def beat_offset_ms(
    drums_a: np.ndarray,
    drums_b: np.ndarray,
    sample_rate: int,
    bpm: float,
) -> float | None:
    """Desfase en ms entre los bombos de A y B (0 = perfectamente alineados).

    Busca el retardo de máxima correlación dentro de ±medio beat, que es el
    mayor desfase distinguible de un golpe en el beat siguiente.
    """
    env_a = kick_envelope(drums_a, sample_rate)
    env_b = kick_envelope(drums_b, sample_rate)
    n = min(env_a.size, env_b.size)
    if n < 8 or not np.any(env_a[:n]) or not np.any(env_b[:n]):
        return None
    env_a, env_b = env_a[:n], env_b[:n]
    frame_ms = onset_hop(sample_rate) * 1000.0 / sample_rate
    max_lag = max(1, min(n - 1, int(0.5 * 60_000.0 / max(bpm, 1.0) / frame_ms)))
    best_lag, best_score = 0, -np.inf
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            score = float(np.dot(env_a[lag:], env_b[: n - lag]))
        else:
            score = float(np.dot(env_a[: n + lag], env_b[-lag:]))
        if score > best_score:
            best_lag, best_score = lag, score
    return float(abs(best_lag)) * frame_ms


def _bar_power(audio: np.ndarray, start: int, bar: int) -> float:
    seg = np.atleast_2d(audio)[:, start:start + bar]
    return float(np.mean(seg.astype(np.float64) ** 2)) if seg.size else 0.0


def edge_jump_db(
    transition_audio: np.ndarray, before_a: np.ndarray, after_b: np.ndarray, bar: int
) -> float:
    """Mayor salto de nivel entre un compás de cuerpo y el compás contiguo del cruce."""
    trans = np.atleast_2d(transition_audio)
    n = trans.shape[1]
    if n == 0:
        return 0.0
    edge = min(bar, n)
    jumps = []

    def jump(x: np.ndarray, y: np.ndarray) -> None:
        # Si algún lado está en silencio (fin de canción, intro muda) no hay escalón que oír.
        lx, ly = rms_db(x), rms_db(y)
        if lx > SILENCE_DB and ly > SILENCE_DB:
            jumps.append(abs(lx - ly))

    before = np.atleast_2d(before_a)
    if before.shape[1]:
        jump(before[:, -bar:], trans[:, :edge])
    after = np.atleast_2d(after_b)
    if after.shape[1]:
        jump(trans[:, n - edge:], after[:, :bar])
    return max(jumps, default=0.0)


def level_dip_db(
    transition_audio: np.ndarray, solo_a: np.ndarray, solo_b: np.ndarray, bar: int
) -> float:
    """Mayor caída de un compás del cruce bajo el crossfade ideal de A y B solos.

    El crossfade ideal pesa la potencia de A con cos² y la de B con sin² en el
    centro de cada compás. Los compases casi en silencio en el ideal no cuentan.
    """
    trans = np.atleast_2d(transition_audio)
    n = min(trans.shape[1], np.atleast_2d(solo_a).shape[1], np.atleast_2d(solo_b).shape[1])
    if n < bar:
        return 0.0
    worst = 0.0
    for start in range(0, n - bar + 1, bar):
        t = (start + bar / 2) / n
        theta = t * np.pi / 2
        ideal = (
            np.cos(theta) ** 2 * _bar_power(solo_a, start, bar)
            + np.sin(theta) ** 2 * _bar_power(solo_b, start, bar)
        )
        if ideal < SILENCE_POWER:
            continue
        actual = max(_bar_power(trans, start, bar), 1e-12)
        worst = max(worst, 10.0 * np.log10(ideal / actual))
    return float(worst)


def measure_transition(
    transition_audio: np.ndarray,
    before_a: np.ndarray,
    after_b: np.ndarray,
    sample_rate: int,
    drums_a: np.ndarray | None = None,
    drums_b: np.ndarray | None = None,
    bpm: float = 120.0,
    solo_a: np.ndarray | None = None,
    solo_b: np.ndarray | None = None,
    bar_samples: int | None = None,
) -> TransitionQuality:
    """Mide una transición (antes del limitador) frente a sus cuerpos vecinos.

    `solo_a` y `solo_b` son A y B sin procesar dentro de la ventana; sin ellos
    `level_dip_db` vale 0. `bar_samples` es la duración de un compás (por defecto,
    cuatro beats a `bpm`).
    """
    bar = int(bar_samples or round(sample_rate * 60.0 / max(bpm, 1.0) * 4))
    bar = max(1, bar)
    peak = peak_dbfs(transition_audio)
    limited = (
        # Igual que el limitador: una muestra cuenta si cualquiera de los canales pasa.
        float(np.mean(np.max(np.abs(np.atleast_2d(transition_audio)), axis=0)
                      > LIMITER_CEILING_LINEAR))
        if transition_audio.size
        else 0.0
    )

    trans_db = rms_db(transition_audio)
    neighbours = [rms_db(x) for x in (before_a, after_b) if x.size]
    mean_diff = max((abs(trans_db - n) for n in neighbours), default=0.0)
    edge = edge_jump_db(transition_audio, before_a, after_b, bar)
    dip = 0.0
    if solo_a is not None and solo_b is not None:
        dip = level_dip_db(transition_audio, solo_a, solo_b, bar)

    trans_low = rms_db(low_band(transition_audio, sample_rate))
    low_neighbours = [rms_db(low_band(x, sample_rate)) for x in (before_a, after_b) if x.size]
    bass_excess = trans_low - max(low_neighbours) if low_neighbours else 0.0

    offset = None
    if drums_a is not None and drums_b is not None:
        offset = beat_offset_ms(drums_a, drums_b, sample_rate, bpm)

    warnings: list[str] = []
    if peak > MAX_PEAK_DBFS:
        warnings.append(f"pico de {peak:+.1f} dBFS antes del limitador")
    if limited > MAX_LIMITED_RATIO:
        warnings.append(f"el {limited * 100:.1f}% de las muestras pasa del techo del limitador")
    if edge > MAX_EDGE_JUMP_DB:
        warnings.append(f"salto de volumen de {edge:.1f} dB en el borde del cruce")
    if dip > MAX_LEVEL_DIP_DB:
        warnings.append(f"bajón de {dip:.1f} dB dentro del cruce")
    if bass_excess > MAX_BASS_EXCESS_DB:
        warnings.append(f"graves {bass_excess:+.1f} dB sobre los cuerpos (choque de bajos)")
    if offset is not None and offset > MAX_BEAT_OFFSET_MS:
        warnings.append(f"baterías desfasadas {offset:.0f} ms")

    return TransitionQuality(
        peak_dbfs=round(peak, 2),
        limited_ratio=round(limited, 4),
        mean_level_diff_db=round(float(mean_diff), 2),
        edge_jump_db=round(float(edge), 2),
        level_dip_db=round(float(dip), 2),
        bass_excess_db=round(float(bass_excess), 2),
        beat_offset_ms=None if offset is None else round(offset, 1),
        warnings=warnings,
    )
