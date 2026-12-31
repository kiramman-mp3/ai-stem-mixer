"""Limpieza de archivos regenerables: previsualizaciones y stems huérfanos.

Las previsualizaciones de la GUI se escriben en una carpeta temporal del
sistema (`PREVIEW_DIR`) y se borran al cerrar la ventana. Versiones anteriores
las dejaban en `data/` (más de 500 MB por set); `find_cleanup_targets` también
las encuentra, junto con las carpetas de stems cuyo hash ya no está en la base.
"""

from __future__ import annotations

import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from src.config import STEM_NAMES
from src.db import DatabaseManager

PREVIEW_DIR: Path = Path(tempfile.gettempdir()) / "ai-stem-mixer"
LEGACY_PREVIEW_FILES: tuple[str, ...] = (
    "live_preview.wav",
    "live_seek.wav",
    "transition_preview.wav",
)


_SHA256_NAME = re.compile(r"[0-9a-f]{64}")
_STEM_FILES = frozenset(f"{name}.wav" for name in STEM_NAMES)


def is_stem_folder(path: Path) -> bool:
    """True si `path` tiene la forma de una carpeta de stems de la caché.

    El nombre debe ser un SHA-256 en hexadecimal y dentro solo puede haber los
    WAV de los stems. Así `clean` no borra nada ajeno aunque `--cache-dir`
    apunte por error a otra carpeta.
    """
    if not path.is_dir() or not _SHA256_NAME.fullmatch(path.name):
        return False
    entries = list(path.iterdir())
    return bool(entries) and all(e.is_file() and e.name in _STEM_FILES for e in entries)


@dataclass(frozen=True, slots=True)
class CleanupTarget:
    """Archivo o carpeta que se puede borrar sin perder datos."""

    path: Path
    reason: str
    size_bytes: int


def preview_path(name: str) -> Path:
    """Ruta de una previsualización en la carpeta temporal (la crea si hace falta)."""
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    return PREVIEW_DIR / name


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def find_cleanup_targets(
    db: DatabaseManager,
    data_dir: Path,
    stems_cache_dir: Path,
    preview_dir: Path | None = None,
) -> list[CleanupTarget]:
    """Lista previsualizaciones y stems huérfanos. No borra nada."""
    preview_dir = PREVIEW_DIR if preview_dir is None else preview_dir
    targets: list[CleanupTarget] = []
    for name in LEGACY_PREVIEW_FILES:
        path = data_dir / name
        if path.is_file():
            targets.append(CleanupTarget(path, "previsualización antigua", _size(path)))

    if preview_dir.is_dir():
        for path in sorted(preview_dir.iterdir()):
            targets.append(CleanupTarget(path, "previsualización temporal", _size(path)))

    if stems_cache_dir.is_dir():
        known = {t.file_hash for t in db.list_tracks()}
        for path in sorted(stems_cache_dir.iterdir()):
            if path.name not in known and is_stem_folder(path):
                targets.append(
                    CleanupTarget(path, "stems de una pista que ya no está en la base", _size(path))
                )
    return targets


def remove_targets(targets: list[CleanupTarget]) -> tuple[int, list[Path]]:
    """Borra los objetivos; devuelve los bytes liberados y lo que no se pudo borrar.

    En Windows un WAV que se está reproduciendo (por ejemplo, con la GUI abierta)
    no se puede borrar: se omite en lugar de interrumpir la limpieza.
    """
    freed = 0
    skipped: list[Path] = []
    for target in targets:
        try:
            if target.path.is_dir():
                shutil.rmtree(target.path, ignore_errors=True)
            else:
                target.path.unlink(missing_ok=True)
        except OSError:
            pass
        if target.path.exists():
            skipped.append(target.path)
        else:
            freed += target.size_bytes
    return freed, skipped


def clear_preview_dir(preview_dir: Path | None = None) -> None:
    """Vacía la carpeta temporal de previsualizaciones (se llama al cerrar la GUI)."""
    preview_dir = PREVIEW_DIR if preview_dir is None else preview_dir
    if not preview_dir.is_dir():
        return
    for path in preview_dir.iterdir():
        try:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        except OSError:
            # Windows puede tener aún abierto el WAV que se estaba reproduciendo.
            continue
