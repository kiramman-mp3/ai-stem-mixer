"""Estimación de la tonalidad y su código Camelot a partir de chroma.

Correlaciona el chroma con perfiles tonales (24 tonalidades: 12 mayores y 12
menores). Los perfiles son los publicados y los usa también Essentia
(`src/algorithms/tonal/key.cpp`):

* `krumhansl`: Krumhansl y Kessler (1982), el método original del proyecto.
* `temperley`: revisión de David Temperley (1999).
* `edma`: perfiles de música electrónica de Faraldo et al., "Key Estimation in
  Electronic Dance Music" (ECIR 2016).

`estimate_key_segments` vota por tramos (p. ej. de 8 compases) en vez de usar la
media de toda la canción: un puente o una intro en otra tonalidad pesan menos
que en la media, porque cada tramo aporta su correlación y gana la tonalidad
que más tramos sostienen.
"""

from __future__ import annotations

import numpy as np

PITCH_CLASSES: tuple[str, ...] = (
    "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"
)

CAMELOT_MAJOR: dict[str, str] = {
    "B": "1B", "F#": "2B", "C#": "3B", "Ab": "4B", "Eb": "5B", "Bb": "6B",
    "F": "7B", "C": "8B", "G": "9B", "D": "10B", "A": "11B", "E": "12B",
}
CAMELOT_MINOR: dict[str, str] = {
    "Ab": "1A", "Eb": "2A", "Bb": "3A", "F": "4A", "C": "5A", "G": "6A",
    "D": "7A", "A": "8A", "E": "9A", "B": "10A", "F#": "11A", "C#": "12A",
}

# (mayor, menor), empezando por la tónica.
PROFILES: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "krumhansl": (
        (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
        (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17),
    ),
    "temperley": (
        (5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0),
        (5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0),
    ),
    "edma": (
        (1.00, 0.29, 0.50, 0.40, 0.60, 0.56, 0.32, 0.80, 0.31, 0.45, 0.42, 0.39),
        (1.00, 0.31, 0.44, 0.58, 0.33, 0.49, 0.29, 0.78, 0.43, 0.29, 0.53, 0.32),
    ),
}
DEFAULT_PROFILE: str = "krumhansl"

# Nombres alternativos de las notas (anotaciones con sostenidos o bemoles).
_ALIASES: dict[str, str] = {
    "DB": "C#", "D#": "Eb", "GB": "F#", "G#": "Ab", "A#": "Bb",
    "CB": "B", "B#": "C", "FB": "E", "E#": "F",
}


def _zscore(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return (arr - arr.mean()) / (arr.std() + 1e-12)


def key_name(index: int) -> str:
    """Nombre de la tonalidad `index` (0-11 mayores desde C, 12-23 menores)."""
    pitch = PITCH_CLASSES[index % 12]
    return f"{pitch} {'major' if index < 12 else 'minor'}"


def camelot_of(name: str) -> str:
    """Código Camelot de un nombre como 'A minor' o 'F# major'."""
    pitch, mode = parse_key_name(name)
    return (CAMELOT_MAJOR if mode == "major" else CAMELOT_MINOR)[pitch]


def key_from_camelot(code: str) -> str:
    """'A minor' desde '8A' (acepta mayúsculas o minúsculas). Error si no existe."""
    wanted = code.strip().upper()
    for table, mode in ((CAMELOT_MAJOR, "major"), (CAMELOT_MINOR, "minor")):
        for pitch, camelot in table.items():
            if camelot == wanted:
                return f"{pitch} {mode}"
    raise ValueError(f"Código Camelot no válido: {code!r}")


def normalize_key_input(text: str) -> tuple[str, str]:
    """(tonalidad, Camelot) desde un código Camelot ('8A') o un nombre ('A minor', 'Am')."""
    stripped = text.strip()
    if stripped[:-1].isdigit() and stripped[-1:].upper() in ("A", "B"):
        name = key_from_camelot(stripped)
    else:
        pitch, mode = parse_key_name(stripped)
        name = f"{pitch} {mode}"
    return name, camelot_of(name)


def parse_key_name(text: str) -> tuple[str, str]:
    """('A', 'minor') desde 'A minor', 'a min', 'G# major', 'Bbm'... Error si no se entiende."""
    raw = text.strip().replace("\t", " ")
    lowered = raw.lower()
    mode = None
    for word, value in (("minor", "minor"), ("major", "major"), ("min", "minor"),
                        ("maj", "major")):
        if lowered.endswith(word):
            mode = value
            raw = raw[: len(raw) - len(word)].strip()
            break
    if mode is None and raw.endswith("m") and len(raw) >= 2:
        mode, raw = "minor", raw[:-1]
    if mode is None:
        mode = "major"
    note = raw.strip().upper().replace("♯", "#").replace("♭", "B")
    if len(note) == 2 and note[1] == "B":
        note = note[0] + "b"
    canonical = _ALIASES.get(note.upper(), note)
    if canonical not in PITCH_CLASSES:
        raise ValueError(f"Tonalidad no reconocida: {text!r}")
    return canonical, mode


def key_scores(chroma: np.ndarray, profile: str = DEFAULT_PROFILE) -> np.ndarray:
    """Correlación de un vector chroma (12, desde C) con las 24 tonalidades."""
    major, minor = PROFILES[profile]
    vec = np.asarray(chroma, dtype=np.float64).reshape(12)
    if np.allclose(vec, 0.0):
        return np.zeros(24)
    norm = _zscore(vec)
    maj, mnr = _zscore(np.asarray(major)), _zscore(np.asarray(minor))
    scores = np.empty(24)
    for shift in range(12):
        rotated = np.roll(norm, -shift)
        scores[shift] = float(np.dot(rotated, maj) / 12.0)
        scores[12 + shift] = float(np.dot(rotated, mnr) / 12.0)
    return scores


def estimate_key(chroma_mean: np.ndarray, profile: str = DEFAULT_PROFILE) -> tuple[str, str]:
    """(tonalidad, Camelot) del vector chroma medio; 'C major' si es silencio."""
    vec = np.asarray(chroma_mean, dtype=np.float64).reshape(12)
    if np.allclose(vec, 0.0):
        return "C major", "8B"
    name = key_name(int(np.argmax(key_scores(vec, profile))))
    return name, camelot_of(name)


def segment_bounds(
    n_frames: int,
    frame_rate: float,
    downbeats: list[float] | None = None,
    bars_per_segment: int = 8,
    fallback_sec: float = 15.0,
) -> list[tuple[int, int]]:
    """Tramos de tramas: cada `bars_per_segment` compases o, sin rejilla, cada `fallback_sec`."""
    if downbeats and len(downbeats) > bars_per_segment:
        edges = [int(round(t * frame_rate)) for t in downbeats[::bars_per_segment]]
    else:
        step = max(1, int(round(fallback_sec * frame_rate)))
        edges = list(range(0, n_frames, step))
    edges = sorted({max(0, min(n_frames, e)) for e in edges} | {0, n_frames})
    return [(a, b) for a, b in zip(edges, edges[1:]) if b - a > 0]


def estimate_key_segments(
    chroma: np.ndarray,
    bounds: list[tuple[int, int]],
    profile: str = DEFAULT_PROFILE,
) -> tuple[str, str, float]:
    """(tonalidad, Camelot, confianza) votando por tramos del chroma `(12, tramas)`.

    Cada tramo suma sus correlaciones con las 24 tonalidades, ponderadas por su
    número de tramas: `chroma_cqt` normaliza cada trama, así que su suma no mide
    energía. Los tramos vacíos, sin armonía o con valores no finitos no cuentan.
    La confianza es la ventaja de la ganadora sobre la segunda, en la escala de
    la correlación.
    """
    chroma = np.asarray(chroma, dtype=np.float64)
    total = np.zeros(24)
    weight_sum = 0.0
    for a, b in bounds:
        if b <= a:
            continue
        seg = chroma[:, a:b].mean(axis=1)
        if not np.all(np.isfinite(seg)) or float(seg.sum()) <= 1e-9:
            continue
        weight = float(b - a)
        total += weight * key_scores(seg, profile)
        weight_sum += weight
    if weight_sum <= 0.0:
        return "C major", "8B", 0.0
    total /= weight_sum
    order = np.argsort(total)[::-1]
    name = key_name(int(order[0]))
    return name, camelot_of(name), round(float(total[order[0]] - total[order[1]]), 4)


def mirex_score(estimated: str, reference: str) -> float:
    """Puntuación MIREX: 1 exacta, 0,5 quinta, 0,3 relativa, 0,2 paralela, 0 otra.

    Como `mir_eval.key.weighted_score`, la quinta solo cuenta si la estimada está
    una quinta justa por encima de la referencia (no por debajo).
    """
    ep, em = parse_key_name(estimated)
    rp, rm = parse_key_name(reference)
    e, r = PITCH_CLASSES.index(ep), PITCH_CLASSES.index(rp)
    if (e, em) == (r, rm):
        return 1.0
    if em == rm and (e - r) % 12 == 7:
        return 0.5
    if em != rm:
        # Relativa: la menor está 3 semitonos por debajo de su mayor.
        major, minor = (e, r) if em == "major" else (r, e)
        if (major - minor) % 12 == 3:
            return 0.3
        if e == r:
            return 0.2
    return 0.0
