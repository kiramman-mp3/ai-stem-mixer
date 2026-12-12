"""Módulo 4: Motor de Transiciones Inteligentes por Stems y Bus Master."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable

import numpy as np

from src.config import BEATS_PER_BAR
from src.db import DatabaseManager, StemCacheRecord, TrackMetadata
from src.sequencer import SequencedStep, TransitionEdge

logger = logging.getLogger(__name__)


class TransitionStrategy(str, Enum):
    """Estrategias de mezcla automática soportadas por el motor."""

    BASS_SWAP = "bass_swap"
    ACAPELLA_OUT = "acapella_out"
    DRUM_ROLL_CUT = "drum_roll_cut"


@dataclass(frozen=True, slots=True)
class TransitionDecision:
    """Registro de la estrategia elegida entre dos pistas consecutivas."""

    from_track: str
    to_track: str
    strategy: TransitionStrategy
    stretch_rate: float
    transition_bars: int


@dataclass(frozen=True, slots=True)
class TimelineSegment:
    """Segmento temporal dentro del set maestro para sincronización en UI."""

    start_sec: float
    end_sec: float
    track_a: TrackMetadata
    track_b: TrackMetadata | None = None
    strategy: TransitionStrategy | None = None
    is_transition: bool = False


@dataclass(frozen=True, slots=True)
class MixRenderResult:
    """Resultado de la renderización del set maestro."""

    output_path: Path
    sample_rate: int
    duration_sec: float
    tracks_count: int
    transitions: list[TransitionDecision]
    timeline: list[TimelineSegment] = field(default_factory=list)


def choose_transition_strategy(
    track_a: TrackMetadata,
    track_b: TrackMetadata,
    edge: TransitionEdge | None = None,
) -> TransitionStrategy:
    """Selecciona la estrategia de transición según armonía, BPM y presencia vocal."""
    if edge is not None and (not edge.harmonic_compatible or not edge.bpm_within_limit):
        return TransitionStrategy.DRUM_ROLL_CUT

    if track_a.vocal_ratio_outro >= 0.35 and track_b.vocal_ratio_intro <= 0.25:
        return TransitionStrategy.ACAPELLA_OUT

    return TransitionStrategy.BASS_SWAP


def _ensure_stereo(audio: np.ndarray) -> np.ndarray:
    """Garantiza forma `(2, samples)` en float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.vstack([arr, arr])
    if arr.shape[0] == 1:
        return np.vstack([arr[0], arr[0]])
    if arr.shape[0] > 2 and arr.shape[1] <= 2:
        arr = arr.T
    return arr[:2]


def time_stretch_stem(audio: np.ndarray, sample_rate: int, rate: float) -> np.ndarray:
    """Ajusta el tempo de un stem sin alterar su tono usando `pyrubberband`."""
    stereo = _ensure_stereo(audio)
    if abs(rate - 1.0) < 1e-4 or stereo.shape[1] == 0:
        return stereo

    try:
        import pyrubberband as pyrb
    except ImportError as exc:
        raise RuntimeError(
            "Falta 'pyrubberband' para time-stretching sin alterar el tono. "
            "Instala las dependencias con: pip install -r requirements.txt"
        ) from exc

    stretched = pyrb.time_stretch(stereo.T, sample_rate, rate)
    return _ensure_stereo(stretched.T)


def apply_progressive_highpass(
    audio: np.ndarray,
    sample_rate: int,
    start_cutoff_hz: float = 900.0,
    end_cutoff_hz: float = 30.0,
    num_slices: int = 16,
) -> np.ndarray:
    """Aplica un barrido paso-alto progresivo de `start_cutoff_hz` a `end_cutoff_hz`."""
    stereo = _ensure_stereo(audio).copy()
    total_samples = stereo.shape[1]
    if total_samples < num_slices:
        return stereo

    try:
        from pedalboard import HighpassFilter, Pedalboard
        use_pedalboard = True
    except ImportError:
        use_pedalboard = False

    cutoffs = np.geomspace(
        max(20.0, start_cutoff_hz),
        max(20.0, end_cutoff_hz),
        num=num_slices,
    )
    slice_len = total_samples // num_slices

    for idx, cutoff in enumerate(cutoffs):
        start = idx * slice_len
        end = total_samples if idx == num_slices - 1 else (idx + 1) * slice_len
        chunk = stereo[:, start:end]
        if use_pedalboard:
            board = Pedalboard([HighpassFilter(cutoff_frequency_hz=float(cutoff))])
            stereo[:, start:end] = board(chunk, sample_rate)
        else:
            # Fallback DSP: filtro pasa-alto de primer orden por diferencia
            rc = 1.0 / (2.0 * np.pi * float(cutoff))
            dt = 1.0 / float(sample_rate)
            alpha = rc / (rc + dt)
            for ch in range(2):
                out_ch = np.empty(chunk.shape[1], dtype=np.float32)
                prev_y = 0.0
                prev_x = float(chunk[ch, 0])
                out_ch[0] = prev_x
                for n in range(1, chunk.shape[1]):
                    x_n = float(chunk[ch, n])
                    prev_y = alpha * (prev_y + x_n - prev_x)
                    out_ch[n] = prev_y
                    prev_x = x_n
                stereo[ch, start:end] = out_ch

    return stereo


def apply_vocal_reverb_echo(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Aplica eco/reverb ligero a las voces salientes para la transición Acapella Out."""
    stereo = _ensure_stereo(audio)
    if stereo.shape[1] == 0:
        return stereo

    try:
        from pedalboard import Delay, Pedalboard, Reverb

        board = Pedalboard(
            [
                Delay(delay_seconds=0.375, feedback=0.28, mix=0.25),
                Reverb(room_size=0.45, damping=0.6, wet_level=0.25, dry_level=0.85),
            ]
        )
        return _ensure_stereo(board(stereo, sample_rate))
    except ImportError:
        out = stereo.copy()
        delay_samples = int(0.375 * sample_rate)
        if 0 < delay_samples < stereo.shape[1]:
            out[:, delay_samples:] += 0.28 * stereo[:, :-delay_samples]
        return out


def soft_limit_master(
    audio: np.ndarray,
    sample_rate: int,
    ceiling_db: float = -0.5,
) -> np.ndarray:
    """Limitador suave en el bus master para evitar clipping en superposiciones."""
    stereo = _ensure_stereo(audio)
    if stereo.shape[1] == 0:
        return stereo

    ceiling_linear = float(10.0 ** (ceiling_db / 20.0))

    try:
        from pedalboard import Limiter, Pedalboard

        board = Pedalboard([Limiter(threshold_db=ceiling_db, release_ms=80.0)])
        limited = _ensure_stereo(board(stereo, sample_rate))
        peak = float(np.max(np.abs(limited)))
        if peak > ceiling_linear:
            limited = limited * (ceiling_linear / peak)
        return limited.astype(np.float32)
    except ImportError:
        # Soft-clipper hiperbólico suave (tanh) acotado al techo configurado
        normalized = stereo / ceiling_linear
        return (np.tanh(normalized) * ceiling_linear).astype(np.float32)


def _linear_fade(length: int, start: float, end: float) -> np.ndarray:
    if length <= 0:
        return np.empty(0, dtype=np.float32)
    return np.linspace(start, end, length, dtype=np.float32)


def render_transition_window(
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    sample_rate: int,
    strategy: TransitionStrategy,
    bar_samples: int,
) -> np.ndarray:
    """Renderiza el bloque de cruce entre los stems finales de A y los iniciales de B."""
    if strategy == TransitionStrategy.DRUM_ROLL_CUT:
        # 4 compases de loop de batería de A con corte de bajo/melodía, luego golpe de B
        roll_bars = 4
        roll_len = max(1, min(bar_samples * roll_bars, stems_a["drums"].shape[1]))
        one_bar = max(1, min(bar_samples, stems_a["drums"].shape[1]))
        drum_unit = stems_a["drums"][:, :one_bar]
        repeats = int(np.ceil(roll_len / one_bar))
        drum_loop = np.tile(drum_unit, (1, repeats))[:, :roll_len]
        drum_loop = drum_loop * _linear_fade(roll_len, 1.0, 0.85)

        b_total = stems_b["vocals"] + stems_b["drums"] + stems_b["bass"] + stems_b["other"]
        b_len = min(roll_len, b_total.shape[1])
        cross = np.zeros((2, roll_len + b_len), dtype=np.float32)
        cross[:, :roll_len] = drum_loop
        end_b = roll_len + b_len
        cross[:, roll_len:end_b] = b_total[:, :b_len]
        return cross

    # Ventana de 16 compases + intercambio/cierre en compás 17 para Bass Swap y Acapella Out
    bars = 16
    window_len = max(16, bar_samples * bars)
    len_a = min(window_len, stems_a["drums"].shape[1])
    len_b = min(window_len, stems_b["drums"].shape[1])
    mix_len = min(len_a, len_b)

    if strategy == TransitionStrategy.ACAPELLA_OUT:
        vocals_a = apply_vocal_reverb_echo(stems_a["vocals"][:, :mix_len], sample_rate)
        vocals_a *= _linear_fade(mix_len, 1.0, 0.15)
        drums_a = stems_a["drums"][:, :mix_len] * _linear_fade(mix_len, 0.8, 0.0)
        bass_a = stems_a["bass"][:, :mix_len] * _linear_fade(mix_len, 0.7, 0.0)
        other_a = stems_a["other"][:, :mix_len] * _linear_fade(mix_len, 0.7, 0.0)

        fade_in = _linear_fade(mix_len, 0.0, 1.0)
        drums_b = stems_b["drums"][:, :mix_len] * fade_in
        bass_b = stems_b["bass"][:, :mix_len] * fade_in
        other_b = stems_b["other"][:, :mix_len] * _linear_fade(mix_len, 0.0, 0.6)
        vocals_b = stems_b["vocals"][:, :mix_len] * _linear_fade(mix_len, 0.0, 0.3)

        return vocals_a + drums_a + bass_a + other_a + drums_b + bass_b + other_b + vocals_b

    # Estrategia 1: Bass Swap + Beatmatch (16 compases con HPF en B y swap en compás 17)
    swap_point = max(1, int(mix_len * 0.94))  # Compás 17 (último tramo de la ventana)
    fade_out_a = _linear_fade(mix_len, 1.0, 0.15)
    fade_in_b = _linear_fade(mix_len, 0.1, 1.0)

    drums_b_filt = apply_progressive_highpass(
        stems_b["drums"][:, :mix_len],
        sample_rate,
        start_cutoff_hz=850.0,
        end_cutoff_hz=35.0,
        num_slices=16,
    )
    other_b_filt = apply_progressive_highpass(
        stems_b["other"][:, :mix_len],
        sample_rate,
        start_cutoff_hz=700.0,
        end_cutoff_hz=35.0,
        num_slices=16,
    )

    bass_env_a = np.ones(mix_len, dtype=np.float32)
    bass_env_a[swap_point:] = 0.0
    bass_env_b = np.zeros(mix_len, dtype=np.float32)
    bass_env_b[swap_point:] = 1.0

    mix_a = (
        stems_a["drums"][:, :mix_len] * fade_out_a
        + stems_a["other"][:, :mix_len] * fade_out_a
        + stems_a["vocals"][:, :mix_len] * _linear_fade(mix_len, 0.9, 0.0)
        + stems_a["bass"][:, :mix_len] * bass_env_a
    )
    mix_b = (
        drums_b_filt * fade_in_b
        + other_b_filt * fade_in_b
        + stems_b["vocals"][:, :mix_len] * _linear_fade(mix_len, 0.0, 0.8)
        + stems_b["bass"][:, :mix_len] * bass_env_b
    )
    return mix_a + mix_b


class StemMixer:
    """Motor de renderizado que ensambla la playlist usando stems cacheados."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    @staticmethod
    def _load_stems_from_cache(record: StemCacheRecord) -> tuple[dict[str, np.ndarray], int]:
        try:
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError(
                "Falta 'soundfile' para leer stems cacheados. "
                "Instala las dependencias con: pip install -r requirements.txt"
            ) from exc

        paths = {
            "vocals": Path(record.vocals_path),
            "drums": Path(record.drums_path),
            "bass": Path(record.bass_path),
            "other": Path(record.other_path),
        }
        stems: dict[str, np.ndarray] = {}
        sr_out = record.sample_rate
        for name, path in paths.items():
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            sr_out = int(sr)
            stems[name] = _ensure_stereo(data.T)
        return stems, sr_out

    @staticmethod
    def _sum_stems(stems: dict[str, np.ndarray]) -> np.ndarray:
        return stems["vocals"] + stems["drums"] + stems["bass"] + stems["other"]

    @staticmethod
    def _slice_stems(stems: dict[str, np.ndarray], start: int, end: int) -> dict[str, np.ndarray]:
        return {k: v[:, start:end] for k, v in stems.items()}

    def render_mix(
        self,
        steps: list[SequencedStep],
        output_path: Path | str,
        on_progress: Callable[[str], None] | None = None,
    ) -> MixRenderResult:
        """Renderiza la playlist secuenciada y exporta el archivo maestro WAV/FLAC."""
        if not steps:
            raise ValueError("La playlist está vacía; no hay pistas para mezclar.")

        try:
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError(
                "Falta 'soundfile' para exportar el archivo maestro. "
                "Instala las dependencias con: pip install -r requirements.txt"
            ) from exc

        loaded: list[tuple[SequencedStep, dict[str, np.ndarray], int]] = []
        for step in steps:
            rec = self.db.get_stems_by_hash(step.track.file_hash)
            if rec is None:
                raise RuntimeError(
                    f"La pista '{step.track.file_name}' no tiene stems separados en caché."
                )
            stems, sr = self._load_stems_from_cache(rec)
            loaded.append((step, stems, sr))

        master_sr = loaded[0][2]
        segments: list[np.ndarray] = []
        decisions: list[TransitionDecision] = []
        timeline: list[TimelineSegment] = []
        cursor_samples = 0

        def append_segment(
            audio: np.ndarray,
            t_a: TrackMetadata,
            t_b: TrackMetadata | None = None,
            strat: TransitionStrategy | None = None,
            is_trans: bool = False,
        ) -> None:
            nonlocal cursor_samples
            seg_len = audio.shape[1]
            if seg_len <= 0:
                return
            start_s = round(cursor_samples / float(master_sr), 3)
            cursor_samples += seg_len
            end_s = round(cursor_samples / float(master_sr), 3)
            segments.append(audio)
            timeline.append(
                TimelineSegment(
                    start_sec=start_s,
                    end_sec=end_s,
                    track_a=t_a,
                    track_b=t_b,
                    strategy=strat,
                    is_transition=is_trans,
                )
            )

        if len(loaded) == 1:
            append_segment(self._sum_stems(loaded[0][1]), loaded[0][0].track)
        else:
            prev_offset = 0
            for idx in range(len(loaded) - 1):
                step_a, stems_a, _ = loaded[idx]
                step_b, stems_b, _ = loaded[idx + 1]
                track_a = step_a.track
                track_b = step_b.track

                strategy = choose_transition_strategy(track_a, track_b, step_b.incoming_edge)
                stretch_rate = round(track_a.bpm / max(track_b.bpm, 1.0), 4)
                if strategy != TransitionStrategy.DRUM_ROLL_CUT and abs(stretch_rate - 1.0) >= 1e-4:
                    stems_b_adj = {
                        name: time_stretch_stem(audio, master_sr, stretch_rate)
                        for name, audio in stems_b.items()
                    }
                else:
                    stems_b_adj = stems_b
                    stretch_rate = 1.0

                bar_sec = (60.0 / max(track_a.bpm, 1.0)) * BEATS_PER_BAR
                bar_samples = max(1, int(bar_sec * master_sr))
                trans_bars = 4 if strategy == TransitionStrategy.DRUM_ROLL_CUT else 16
                trans_samples = bar_samples * trans_bars

                a_len = stems_a["drums"].shape[1]
                outro_sample = int(track_a.outro_start_sec * master_sr)
                outro_start_idx = max(prev_offset, min(a_len - trans_samples, outro_sample))
                if outro_start_idx > prev_offset:
                    body_slice = self._slice_stems(stems_a, prev_offset, outro_start_idx)
                    append_segment(self._sum_stems(body_slice), track_a)

                win_a = self._slice_stems(stems_a, outro_start_idx, outro_start_idx + trans_samples)
                win_b = self._slice_stems(stems_b_adj, 0, trans_samples)
                transition_audio = render_transition_window(
                    win_a,
                    win_b,
                    master_sr,
                    strategy,
                    bar_samples,
                )
                append_segment(
                    transition_audio,
                    track_a,
                    t_b=track_b,
                    strat=strategy,
                    is_trans=True,
                )

                decisions.append(
                    TransitionDecision(
                        from_track=track_a.file_name,
                        to_track=track_b.file_name,
                        strategy=strategy,
                        stretch_rate=stretch_rate,
                        transition_bars=trans_bars,
                    )
                )
                if on_progress:
                    on_progress(
                        f"Transición {track_a.file_name} -> {track_b.file_name} [{strategy.value}]"
                    )

                prev_offset = min(stems_b_adj["drums"].shape[1], trans_samples)
                loaded[idx + 1] = (step_b, stems_b_adj, master_sr)

            _, last_stems, _ = loaded[-1]
            if prev_offset < last_stems["drums"].shape[1]:
                tail = self._sum_stems(
                    self._slice_stems(last_stems, prev_offset, last_stems["drums"].shape[1])
                )
                append_segment(tail, loaded[-1][0].track)

        full_mix = np.concatenate(segments, axis=1)
        mastered = soft_limit_master(full_mix, master_sr, ceiling_db=-0.5)

        out_path = Path(output_path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        subtype = "PCM_24" if out_path.suffix.lower() in {".wav", ".flac"} else None
        sf.write(str(out_path), mastered.T, master_sr, subtype=subtype)

        duration_sec = round(mastered.shape[1] / float(master_sr), 3)
        return MixRenderResult(
            output_path=out_path,
            sample_rate=master_sr,
            duration_sec=duration_sec,
            tracks_count=len(loaded),
            transitions=decisions,
            timeline=timeline,
        )
