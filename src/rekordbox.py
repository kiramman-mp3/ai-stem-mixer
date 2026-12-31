"""Exportación de la biblioteca analizada a Rekordbox XML (`File > Import > rekordbox xml`).

Por cada pista se escribe el BPM exacto, la rejilla anclada en el primer 1 del compás,
la tonalidad y cuatro Hot Cues con los puntos de mezcla del analizador:

* A: inicio de la intro.
* B: fin de la intro (punto de entrada recomendado).
* C: inicio de la outro (punto de salida recomendado).
* D: fin de la outro.

Además se crea una playlist con el orden de `PlaylistSequencer`.

Serato no importa XML: guarda cues y rejillas en etiquetas binarias dentro de
cada archivo de audio. Esa exportación está en `serato.py`, que etiqueta copias
de las pistas y nunca toca los originales.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

from src.db import TrackMetadata

PRODUCT_NAME = "AI Stem-Mixer"
PLAYLIST_NAME = "AI Stem-Mixer"

# (nombre, atributo de TrackMetadata, color RGB) de los Hot Cues A-D
HOT_CUES: tuple[tuple[str, str, tuple[int, int, int]], ...] = (
    ("Intro", "intro_start_sec", (40, 226, 20)),
    ("Mix in", "intro_end_sec", (48, 90, 255)),
    ("Mix out", "outro_start_sec", (255, 140, 0)),
    ("Outro", "outro_end_sec", (230, 40, 40)),
)

_KINDS = {".mp3": "MP3 File", ".flac": "FLAC File", ".wav": "WAV File"}


def rekordbox_tonality(key_musical: str) -> str:
    """Convierte "A minor" -> "Am" y "C major" -> "C", como escribe Rekordbox."""
    parts = key_musical.split()
    if len(parts) != 2:
        return key_musical
    pitch, mode = parts
    return f"{pitch}m" if mode.lower().startswith("min") else pitch


def split_artist_title(file_name: str) -> tuple[str, str]:
    """"Artista - Título.flac" -> ("Artista", "Título"); sin guion, artista vacío."""
    stem = Path(file_name).stem
    if " - " in stem:
        artist, title = stem.split(" - ", 1)
        return artist.strip(), title.strip()
    return "", stem


def file_location(path: str) -> str:
    """URL `file://localhost/...` que usa Rekordbox, con espacios y acentos escapados."""
    posix = Path(path).resolve().as_posix()
    return "file://localhost/" + quote(posix.lstrip("/"), safe="/:")


def _track_element(track_id: int, track: TrackMetadata) -> ET.Element:
    artist, title = split_artist_title(track.file_name)
    el = ET.Element(
        "TRACK",
        {
            "TrackID": str(track_id),
            "Name": title,
            "Artist": artist,
            "Kind": _KINDS.get(Path(track.file_name).suffix.lower(), "Audio File"),
            "Size": str(track.file_size_bytes),
            "TotalTime": str(int(round(track.duration_sec))),
            "SampleRate": str(track.sample_rate),
            "AverageBpm": f"{track.bpm:.2f}",
            "Tonality": rekordbox_tonality(track.key_musical),
            "Comments": f"Camelot {track.camelot_code}",
            "Location": file_location(track.file_path),
        },
    )
    first_beat = track.first_downbeat_sec  # Battito=1: el marcador es el 1 del compás
    ET.SubElement(
        el,
        "TEMPO",
        {"Inizio": f"{first_beat:.3f}", "Bpm": f"{track.bpm:.2f}", "Metro": "4/4", "Battito": "1"},
    )
    for num, (name, attr, (red, green, blue)) in enumerate(HOT_CUES):
        start = float(getattr(track, attr))
        if not 0.0 <= start <= track.duration_sec:
            continue
        ET.SubElement(
            el,
            "POSITION_MARK",
            {
                "Name": name,
                "Type": "0",
                "Start": f"{start:.3f}",
                "Num": str(num),
                "Red": str(red),
                "Green": str(green),
                "Blue": str(blue),
            },
        )
    return el


def build_rekordbox_xml(
    tracks: list[TrackMetadata],
    playlist_order: list[TrackMetadata] | None = None,
    version: str = "1.0",
) -> ET.ElementTree:
    """Construye el documento DJ_PLAYLISTS con la colección y una playlist ordenada."""
    root = ET.Element("DJ_PLAYLISTS", {"Version": "1.0.0"})
    ET.SubElement(root, "PRODUCT", {"Name": PRODUCT_NAME, "Version": version, "Company": ""})

    ids: dict[str, int] = {}
    collection = ET.SubElement(root, "COLLECTION", {"Entries": str(len(tracks))})
    for i, track in enumerate(tracks, start=1):
        ids[track.file_hash] = i
        collection.append(_track_element(i, track))

    order = [t for t in (playlist_order or tracks) if t.file_hash in ids]
    playlists = ET.SubElement(root, "PLAYLISTS")
    folder = ET.SubElement(playlists, "NODE", {"Type": "0", "Name": "ROOT", "Count": "1"})
    playlist = ET.SubElement(
        folder,
        "NODE",
        {"Name": PLAYLIST_NAME, "Type": "1", "KeyType": "0", "Entries": str(len(order))},
    )
    for track in order:
        ET.SubElement(playlist, "TRACK", {"Key": str(ids[track.file_hash])})

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    return tree


def write_rekordbox_xml(
    path: Path,
    tracks: list[TrackMetadata],
    playlist_order: list[TrackMetadata] | None = None,
) -> None:
    """Escribe el XML en UTF-8 con su declaración."""
    path.parent.mkdir(parents=True, exist_ok=True)
    build_rekordbox_xml(tracks, playlist_order).write(
        str(path), encoding="UTF-8", xml_declaration=True
    )
