"""Preferencias de la interfaz guardadas entre sesiones (`data/settings.json`)."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from src.config import (
    ALLOWED_TRANSITION_BARS,
    DATA_DIR,
    DEFAULT_DEMUCS_MODEL,
    DEFAULT_TRANSITION_BARS,
)

logger = logging.getLogger(__name__)

SETTINGS_PATH: Path = DATA_DIR / "settings.json"


@dataclass(slots=True)
class AppSettings:
    """Lo que la persona elige en la pestaña Ajustes y el estado del tutorial."""

    music_folder: str = ""
    device: str = "auto"
    model: str = DEFAULT_DEMUCS_MODEL
    transition_bars: int = DEFAULT_TRANSITION_BARS
    brain_decides: bool = False
    volume: float = 85.0
    tutorial_done: bool = False


def load_settings(path: Path | None = None) -> AppSettings:
    """Lee los ajustes; si el archivo no existe o está dañado, devuelve los valores por defecto."""
    path = path or SETTINGS_PATH
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return AppSettings()
    except (OSError, ValueError) as exc:
        logger.warning("No se pudieron leer los ajustes (%s); se usan los de fábrica.", exc)
        return AppSettings()
    known = {f.name for f in fields(AppSettings)}
    defaults = AppSettings()
    values = {}
    for name in known:
        value = raw.get(name, getattr(defaults, name)) if isinstance(raw, dict) else None
        expected = type(getattr(defaults, name))
        accepted = (float, int) if expected is float else expected
        if value is None or not isinstance(value, accepted):
            value = getattr(defaults, name)
        values[name] = value
    if values["transition_bars"] not in ALLOWED_TRANSITION_BARS or isinstance(
        values["transition_bars"], bool
    ):
        values["transition_bars"] = DEFAULT_TRANSITION_BARS
    return AppSettings(**values)


def save_settings(settings: AppSettings, path: Path | None = None) -> None:
    """Guarda los ajustes en JSON legible."""
    path = path or SETTINGS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(settings), indent=2, ensure_ascii=False), encoding="utf-8")
