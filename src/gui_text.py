"""Textos de la interfaz en lenguaje sencillo (sin jerga de DJ ni de IA)."""

from __future__ import annotations

from dataclasses import dataclass

from src.transitions import TransitionStrategy


@dataclass(frozen=True, slots=True)
class Choice:
    """Opción de un desplegable: valor interno, nombre visible y explicación."""

    value: str
    label: str
    help: str


AUTO_STRATEGY = Choice(
    "auto",
    "Automática (recomendada)",
    "La app elige la mejor transición para cada pareja de canciones según su tempo, "
    "su tono y si tienen voz al principio o al final.",
)

STRATEGY_CHOICES: tuple[Choice, ...] = (
    AUTO_STRATEGY,
    Choice(
        TransitionStrategy.BASS_SWAP.value,
        "Intercambio de bajos",
        "Las dos canciones suenan juntas y, justo en el cambio de frase, el bajo de la "
        "primera se apaga y entra el de la segunda. La más habitual en clubes.",
    ),
    Choice(
        TransitionStrategy.STEM_SWAP.value,
        "Relevo por instrumentos",
        "Los instrumentos de la canción nueva entran uno a uno (batería, bajo, melodía, "
        "voz) mientras los de la anterior van saliendo.",
    ),
    Choice(
        TransitionStrategy.ACAPELLA_OUT.value,
        "Salida a capela",
        "La canción anterior se queda solo con la voz mientras la nueva entra por debajo.",
    ),
    Choice(
        TransitionStrategy.FILTER_SWEEP.value,
        "Barrido de filtro",
        "La canción anterior se va apagando como si sonara bajo el agua mientras la nueva "
        "aparece. Útil cuando los tonos no combinan bien.",
    ),
    Choice(
        TransitionStrategy.DRUM_ROLL_CUT.value,
        "Corte con redoble",
        "Se queda sonando la batería en bucle unos segundos con un redoble y la canción nueva "
        "entra de golpe. Se usa sola cuando los tempos son demasiado distintos.",
    ),
)

BARS_CHOICES: tuple[Choice, ...] = (
    Choice("4", "Corta (unos 8 segundos)", "4 compases: cambios rápidos, sin pisarse mucho."),
    Choice("8", "Media (unos 16 segundos)", "8 compases: un término medio."),
    Choice("16", "Larga (unos 30 segundos)", "16 compases: mezclas suaves, como en un club."),
    Choice("32", "Muy larga (alrededor de 1 minuto)", "32 compases: para música electrónica."),
)

DEVICE_CHOICES: tuple[Choice, ...] = (
    Choice("auto", "Automático (recomendado)", "Usa la opción más rápida que tenga tu equipo."),
    Choice(
        "openvino-gpu",
        "Gráfica Intel (rápido)",
        "Usa la gráfica integrada de los procesadores Intel recientes (Arc, Core Ultra).",
    ),
    Choice("cuda", "Gráfica NVIDIA (rápido)", "Necesita una tarjeta NVIDIA con CUDA."),
    Choice("mps", "Chip de Apple (rápido)", "Para Mac con procesador M1 o posterior."),
    Choice(
        "openvino-cpu",
        "Procesador optimizado",
        "Usa el procesador con el motor de Intel: algo más rápido que el modo básico.",
    ),
    Choice("cpu", "Procesador (lento)", "Funciona en cualquier equipo, pero tarda más."),
)

MODEL_CHOICES: tuple[Choice, ...] = (
    Choice("htdemucs", "Estándar (recomendado)", "Buena separación y la más rápida."),
    Choice(
        "htdemucs_ft",
        "Alta calidad (4 veces más lento)",
        "Separa un poco mejor las voces, pero tarda unas cuatro veces más.",
    ),
)

_PITCHES_ES = {
    "C": "Do", "C#": "Do#", "Db": "Reb", "D": "Re", "D#": "Re#", "Eb": "Mib", "E": "Mi",
    "F": "Fa", "F#": "Fa#", "Gb": "Solb", "G": "Sol", "G#": "Sol#", "Ab": "Lab", "A": "La",
    "A#": "La#", "Bb": "Sib", "B": "Si",
}


def choice_label(choices: tuple[Choice, ...], value: str) -> str:
    """Nombre visible de `value`; si no existe, el propio valor."""
    return next((c.label for c in choices if c.value == value), value)


def choice_value(choices: tuple[Choice, ...], label: str) -> str:
    """Valor interno a partir del nombre visible; si no existe, el propio texto."""
    return next((c.value for c in choices if c.label == label), label)


def choice_help(choices: tuple[Choice, ...], value: str) -> str:
    return next((c.help for c in choices if c.value == value), "")


def strategy_label(value: str | None) -> str:
    """Nombre sencillo de una estrategia de transición."""
    if not value:
        return "—"
    return choice_label(STRATEGY_CHOICES, value)


def key_label(key_musical: str) -> str:
    """"A minor" -> "La menor"; si no se reconoce, se devuelve tal cual."""
    parts = key_musical.split()
    if len(parts) != 2 or parts[0] not in _PITCHES_ES:
        return key_musical
    mode = "menor" if parts[1].lower().startswith("min") else "mayor"
    return f"{_PITCHES_ES[parts[0]]} {mode}"


def song_title(file_name: str) -> str:
    """Nombre de archivo sin extensión, que es como lo reconoce la gente."""
    return file_name.rsplit(".", 1)[0] if "." in file_name else file_name
