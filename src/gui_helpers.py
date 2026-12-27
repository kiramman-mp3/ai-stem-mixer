"""Funciones de apoyo de la GUI que no dependen de Tkinter.

Calculan tiempos del timeline, niveles de los stems y el plan de la playlist,
para poder probarlas sin abrir ninguna ventana.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.config import DEFAULT_DEMUCS_MODEL
from src.db import DatabaseManager, TrackMetadata
from src.mixer import TimelineSegment
from src.separator import select_compute_device, stems_exist_on_disk
from src.sequencer import SequencedStep, evaluate_transition


def format_mmss(seconds: float) -> str:
    """Formatea segundos a `MM:SS`."""
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def find_active_segment(
    timeline: list[TimelineSegment],
    elapsed_sec: float,
) -> TimelineSegment | None:
    """Devuelve el segmento del timeline correspondiente al tiempo `elapsed_sec`."""
    if not timeline:
        return None
    for seg in timeline:
        if seg.start_sec <= elapsed_sec <= seg.end_sec:
            return seg
    if elapsed_sec > timeline[-1].end_sec:
        return timeline[-1]
    return timeline[0]


def find_next_transition_time(
    timeline: list[TimelineSegment],
    current_sec: float,
    lead_in_sec: float = 3.0,
) -> float | None:
    """Retorna el segundo previo a la siguiente transición en `timeline`."""
    for seg in timeline:
        if seg.is_transition and seg.start_sec > current_sec + 1.0:
            return round(max(0.0, seg.start_sec - lead_in_sec), 3)
    return None


def slice_wav_from_second(source_wav: Path, target_wav: Path, start_sec: float) -> float:
    """Crea un WAV temporal desde `start_sec` hasta el final (utilidad compatible)."""
    import soundfile as sf

    with sf.SoundFile(str(source_wav), mode="r") as src:
        sr = src.samplerate
        total_frames = len(src)
        start_frame = max(0, min(total_frames - 1, int(start_sec * sr)))
        src.seek(start_frame)
        remaining = src.read(dtype="float32", always_2d=True)
        sf.write(str(target_wav), remaining, sr, subtype="PCM_24")
        return round(start_frame / float(sr), 3)


def sample_real_stem_levels(
    db: DatabaseManager,
    file_hash: str,
    source_sec: float,
    window_sec: float = 0.08,
) -> dict[str, float]:
    """Lee el RMS real de los 4 stems cacheados en `source_sec` para VU meters en vivo."""
    levels = {"vocals": 0.0, "drums": 0.0, "bass": 0.0, "other": 0.0}
    rec = db.get_stems_by_hash(file_hash)
    if rec is None or not stems_exist_on_disk(rec):
        return levels

    try:
        import soundfile as sf
    except ImportError:
        return levels

    gains = rec.stem_gains or {}
    paths = {
        "vocals": rec.vocals_path,
        "drums": rec.drums_path,
        "bass": rec.bass_path,
        "other": rec.other_path,
    }
    for name, path in paths.items():
        try:
            with sf.SoundFile(path, mode="r") as fh:
                sr = fh.samplerate
                total = len(fh)
                if total <= 0:
                    continue
                frames = max(64, int(window_sec * sr))
                start = max(0, min(total - 1, int(source_sec * sr)))
                fh.seek(start)
                chunk = fh.read(frames, dtype="float32", always_2d=True)
                if len(chunk) > 0:
                    rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
                    scaled = rms * float(gains.get(name, 1.0)) * 3.2
                    levels[name] = round(min(1.0, scaled), 3)
        except Exception:
            continue
    return levels


def get_neural_net_snapshot(
    db: DatabaseManager,
    model_name: str = DEFAULT_DEMUCS_MODEL,
    preferred_device: str | None = None,
) -> dict[str, Any]:
    """Recopila el estado actual de la red neuronal y caché de stems."""
    tracks = db.list_tracks()
    cached = sum(1 for t in tracks if stems_exist_on_disk(db.get_stems_by_hash(t.file_hash)))
    device = select_compute_device(preferred_device)
    return {
        "model": model_name,
        "device": device,
        "total_tracks": len(tracks),
        "cached_stems": cached,
        "pending_stems": max(0, len(tracks) - cached),
    }


def rebuild_plan_edges(tracks: list[TrackMetadata]) -> list[SequencedStep]:
    """Reconstruye `SequencedStep` y sus aristas tras un reordenamiento manual."""
    steps: list[SequencedStep] = []
    for pos, track in enumerate(tracks):
        edge = None if pos == 0 else evaluate_transition(tracks[pos - 1], track)
        steps.append(SequencedStep(position=pos, track=track, incoming_edge=edge))
    return steps
