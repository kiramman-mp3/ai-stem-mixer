"""Extracción de portadas embebidas (MP3/FLAC) y generación de carátula fallback."""

from __future__ import annotations

import hashlib
import io
import struct
from pathlib import Path

from PIL import Image, ImageDraw


def _extract_flac_cover_bytes(path: Path) -> bytes | None:
    """Lee el bloque METADATA_BLOCK_PICTURE (tipo 6) de un archivo FLAC."""
    with path.open("rb") as fh:
        if fh.read(4) != b"fLaC":
            return None

        while True:
            header = fh.read(4)
            if len(header) < 4:
                return None
            is_last = bool(header[0] & 0x80)
            block_type = header[0] & 0x7F
            block_len = int.from_bytes(header[1:4], "big")
            data = fh.read(block_len)
            if len(data) < block_len:
                return None

            if block_type == 6 and len(data) >= 32:
                pos = 4  # picture_type
                mime_len = struct.unpack(">I", data[pos:pos + 4])[0]
                pos += 4 + mime_len
                if pos + 4 > len(data):
                    return None
                desc_len = struct.unpack(">I", data[pos:pos + 4])[0]
                pos += 4 + desc_len + 16  # width, height, depth, colors
                if pos + 4 > len(data):
                    return None
                img_len = struct.unpack(">I", data[pos:pos + 4])[0]
                pos += 4
                if pos + img_len <= len(data):
                    return data[pos:pos + img_len]

            if is_last:
                return None


def _syncsafe_to_int(raw: bytes) -> int:
    val = 0
    for b in raw:
        val = (val << 7) | (b & 0x7F)
    return val


def _extract_mp3_cover_bytes(path: Path) -> bytes | None:
    """Lee el frame APIC de una cabecera ID3v2 en un archivo MP3."""
    with path.open("rb") as fh:
        header = fh.read(10)
        if len(header) < 10 or header[:3] != b"ID3":
            return None

        major_ver = header[3]
        tag_size = _syncsafe_to_int(header[6:10])
        tag_data = fh.read(tag_size)
        if not tag_data:
            return None

        pos = 0
        # Extended header bit (0x40)
        if header[5] & 0x40 and len(tag_data) >= 4:
            ext_size = (
                _syncsafe_to_int(tag_data[:4])
                if major_ver == 4
                else int.from_bytes(tag_data[:4], "big")
            )
            pos += ext_size

        while pos + 10 <= len(tag_data):
            frame_id = tag_data[pos:pos + 4]
            if frame_id == b"\x00\x00\x00\x00":
                break
            raw_size = tag_data[pos + 4:pos + 8]
            frame_size = (
                _syncsafe_to_int(raw_size)
                if major_ver == 4
                else int.from_bytes(raw_size, "big")
            )
            pos += 10
            if frame_size <= 0 or pos + frame_size > len(tag_data):
                break
            frame = tag_data[pos:pos + frame_size]
            pos += frame_size

            if frame_id == b"APIC" and len(frame) > 4:
                encoding = frame[0]
                mime_end = frame.find(b"\x00", 1)
                if mime_end == -1:
                    continue
                idx = mime_end + 1 + 1  # skip null + picture type byte
                if encoding in (1, 2):  # UTF-16 terminated by \x00\x00
                    desc_end = frame.find(b"\x00\x00", idx)
                    img_start = desc_end + 2 if desc_end != -1 else idx
                else:
                    desc_end = frame.find(b"\x00", idx)
                    img_start = desc_end + 1 if desc_end != -1 else idx
                if img_start < len(frame):
                    return frame[img_start:]
    return None


def extract_cover_art_bytes(audio_path: Path | str) -> bytes | None:
    """Extrae los bytes de la portada embebida si el archivo de audio contiene una."""
    path = Path(audio_path)
    if not path.is_file():
        return None

    suffix = path.suffix.lower()
    if suffix == ".flac":
        return _extract_flac_cover_bytes(path)
    if suffix == ".mp3":
        return _extract_mp3_cover_bytes(path)
    return None


def _build_placeholder_cover(size: int, title: str, accent_seed: str) -> Image.Image:
    """Genera una carátula estilo vinilo oscuro cuando la pista no tiene portada."""
    digest = hashlib.sha256(accent_seed.encode("utf-8")).digest()
    accent = (80 + digest[0] % 160, 80 + digest[1] % 160, 140 + digest[2] % 115)

    img = Image.new("RGB", (size, size), (22, 26, 36))
    draw = ImageDraw.Draw(img)

    # Anillos de vinilo
    center = size // 2
    for radius, color in (
        (int(size * 0.44), (34, 40, 54)),
        (int(size * 0.36), (26, 30, 42)),
        (int(size * 0.28), (38, 44, 60)),
        (int(size * 0.16), accent),
        (int(size * 0.04), (15, 17, 23)),
    ):
        bbox = (center - radius, center - radius, center + radius, center + radius)
        draw.ellipse(bbox, fill=color, outline=(52, 60, 80), width=1)

    short = (title.strip()[:2] or "DJ").upper()
    draw.text((12, size - 24), short, fill=(220, 226, 240))
    return img


def load_cover_image(
    audio_path: Path | str,
    size: int = 220,
    title: str = "",
) -> Image.Image:
    """Carga la portada real de la pista o genera una carátula fallback."""
    path = Path(audio_path)
    raw_bytes = extract_cover_art_bytes(path)
    if raw_bytes:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                rgb = img.convert("RGB")
                return rgb.resize((size, size), Image.Resampling.LANCZOS)
        except Exception:
            pass

    return _build_placeholder_cover(size=size, title=title or path.stem, accent_seed=str(path))
