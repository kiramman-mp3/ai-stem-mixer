"""AI Stem-Mixer: Sistema local de DJ automático por separación de stems."""

from pathlib import Path

# La versión del proyecto vive en el archivo VERSION de la raíz (cuatro números).
_VERSION_FILE = Path(__file__).resolve().parent.parent / "VERSION"
try:
    __version__ = _VERSION_FILE.read_text(encoding="utf-8").strip()
except OSError:
    __version__ = "0.0.0.0"
