"""Exportación a Serato DJ: copias de las canciones con cues y rejilla en sus etiquetas.

Serato no importa XML: lee los Hot Cues y la rejilla de etiquetas binarias dentro
de cada archivo (GEOB `Serato Markers2` y `Serato BeatGrid` en MP3; campos
`SERATO_MARKERS_V2` y `SERATO_BEATGRID` en FLAC). Para no modificar la
biblioteca, este módulo copia cada canción a una carpeta nueva y escribe las
etiquetas solo en la copia. Los archivos se numeran con el orden de la playlist
secuenciada, así que ordenar por nombre en Serato reproduce el set.

El formato procede de la documentación de ingeniería inversa del proyecto
`serato-tags` (Holzhaus); Serato no publica una especificación.
"""

from __future__ import annotations

import base64
import re
import shutil
import struct
from collections.abc import Callable
from pathlib import Path

from src.db import TrackMetadata

# (nombre, atributo de TrackMetadata, color RGB) de los Hot Cues 1-4
SERATO_CUES: tuple[tuple[str, str, tuple[int, int, int]], ...] = (
    ("Intro", "intro_start_sec", (0x00, 0xCC, 0x00)),
    ("Mix in", "intro_end_sec", (0x00, 0x00, 0xCC)),
    ("Mix out", "outro_start_sec", (0xCC, 0x88, 0x00)),
    ("Outro", "outro_end_sec", (0xCC, 0x00, 0x00)),
)

TAGGABLE_SUFFIXES = (".flac", ".mp3")
_MIME = b"application/octet-stream"
_MARKERS2_MIN_SIZE = 470


def _wrap72(text: bytes) -> bytes:
    """Inserta un salto de línea cada 72 caracteres, como escribe Serato."""
    return b"\n".join(text[i:i + 72] for i in range(0, len(text), 72))


def encode_markers2(
    cues: list[tuple[int, float, tuple[int, int, int], str]],
    track_color: tuple[int, int, int] = (0xFF, 0xFF, 0xFF),
    bpm_lock: bool = False,
) -> bytes:
    """Valor de `Serato Markers2`: cabecera `01 01` + base64 de las entradas.

    `cues` son `(índice 0-7, posición en segundos, color RGB, nombre)`.
    """
    entries = [(b"COLOR", b"\x00" + bytes(track_color))]
    for index, seconds, color, name in cues:
        label = name.encode("utf-8")[:0x33] + b"\x00"
        body = struct.pack(">BBIB3s2s", 0, index, int(round(seconds * 1000)), 0,
                           bytes(color), b"\x00\x00")
        entries.append((b"CUE", body + label))
    entries.append((b"BPMLOCK", b"\x01" if bpm_lock else b"\x00"))

    payload = b"\x01\x01" + b"".join(
        name + b"\x00" + struct.pack(">I", len(data)) + data for name, data in entries
    ) + b"\x00"
    # Serato escribe el relleno '=' como 'A'
    encoded = base64.b64encode(payload).replace(b"=", b"A")
    value = b"\x01\x01" + _wrap72(encoded) + b"\x00"
    return value.ljust(_MARKERS2_MIN_SIZE, b"\x00")


def encode_beatgrid(first_beat_sec: float, bpm: float) -> bytes:
    """Valor de `Serato BeatGrid` con un único marcador terminal (tempo constante)."""
    return b"\x01\x00" + struct.pack(">Iff", 1, first_beat_sec, bpm) + b"\x00"


def flac_field(description: str, data: bytes) -> str:
    """Envoltorio de un GEOB para un comentario Vorbis de FLAC: base64 sin '='."""
    raw = _MIME + b"\x00\x00" + description.encode("ascii") + b"\x00" + data
    return _wrap72(base64.b64encode(raw).rstrip(b"=")).decode("ascii")


def track_cues(track: TrackMetadata) -> list[tuple[int, float, tuple[int, int, int], str]]:
    """Hot Cues de la pista dentro de su duración."""
    cues = []
    for index, (name, attr, color) in enumerate(SERATO_CUES):
        seconds = float(getattr(track, attr))
        if 0.0 <= seconds <= track.duration_sec:
            cues.append((index, seconds, color, name))
    return cues


def write_serato_tags(path: Path, track: TrackMetadata) -> None:
    """Escribe cues y rejilla en `path` (FLAC o MP3). No llamar sobre originales."""
    markers = encode_markers2(track_cues(track))
    first_beat = track.first_downbeat_sec  # el marcador de Serato es el 1 del compás
    grid = encode_beatgrid(first_beat, track.bpm)
    suffix = path.suffix.lower()
    if suffix == ".flac":
        from mutagen.flac import FLAC

        audio = FLAC(str(path))
        audio["SERATO_MARKERS_V2"] = flac_field("Serato Markers2", markers)
        audio["SERATO_BEATGRID"] = flac_field("Serato BeatGrid", grid)
        audio.save()
    elif suffix == ".mp3":
        from mutagen.id3 import GEOB, ID3, ID3NoHeaderError

        try:
            tags = ID3(str(path))
        except ID3NoHeaderError:
            tags = ID3()
        for desc, data in (("Serato Markers2", markers), ("Serato BeatGrid", grid)):
            tags.delall(f"GEOB:{desc}")
            tags.add(GEOB(encoding=0, mime=_MIME.decode(), desc=desc, data=data))
        tags.save(str(path), v2_version=4)
    else:
        raise ValueError(f"Formato sin etiquetas Serato: {path.suffix}")


def _safe_name(position: int, file_name: str, total: int = 99) -> str:
    """Prefija la posición con el ancho del set (01..99, 001..999) para que el
    orden alfabético del explorador o de Serato coincida con el del set."""
    width = max(2, len(str(total)))
    return f"{position:0{width}d} - " + re.sub(r'[<>:"/\\|?*]', "_", file_name)


def export_serato_copies(
    tracks: list[TrackMetadata],
    out_dir: Path,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[list[Path], list[str]]:
    """Copia las pistas a `out_dir` en el orden dado y etiqueta solo las copias.

    Devuelve `(copias etiquetadas, avisos)`. Nunca escribe sobre un original:
    si una copia fuera a caer en la ruta de cualquier pista de `tracks`, se omite
    con un aviso.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    originals = {Path(t.file_path).resolve() for t in tracks}
    written: list[Path] = []
    warnings: list[str] = []
    for position, track in enumerate(tracks, start=1):
        source = Path(track.file_path)
        if not source.is_file():
            warnings.append(f"No existe {source}; se omite.")
            continue
        if source.suffix.lower() not in TAGGABLE_SUFFIXES:
            warnings.append(f"{source.name}: Serato no guarda cues en {source.suffix}; se omite.")
            continue
        target = out_dir / _safe_name(position, source.name, len(tracks))
        if target.resolve() in originals:
            warnings.append(f"{target.name}: es una canción de la biblioteca; no se sobrescribe.")
            continue
        shutil.copy2(source, target)
        write_serato_tags(target, track)
        written.append(target)
        if on_progress:
            on_progress(f"[{position}/{len(tracks)}] {target.name}")
    return written, warnings
