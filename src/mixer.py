"""Módulo 4: motor de mezcla por stems y bus master.

`StemMixer` ensambla la playlist en streaming. El resto del motor vive en:

* `src.dsp`: tempo, filtros, fades, eco y limitador.
* `src.cues`: Hot Cues de entrada/salida y alineación de fase.
* `src.transitions`: elección de estrategia y render de la ventana de cruce.
* `src.quality`: métricas objetivas de cada transición.

Los nombres públicos de esos módulos se reexportan aquí para que el código
existente pueda seguir importándolos desde `src.mixer`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.config import (
    ALLOWED_TRANSITION_BARS,
    BEATMATCH_TOLERANCE,
    BEATS_PER_BAR,
    DEFAULT_TRANSITION_BARS,
    DRUM_ROLL_CUT_BARS,
    MASTER_CEILING_DB,
)
from src.cues import (
    align_beat_transient,
    find_first_active_beat_sample,
    find_highlight_cue_in,
    find_highlight_cue_out,
    refine_beatmatch,
    snap_to_nearest_downbeat,
)
from src.db import DatabaseManager, StemCacheRecord, TrackMetadata
from src.dsp import (
    _ensure_stereo,
    _linear_fade,
    apply_progressive_highpass,
    apply_progressive_lowpass,
    apply_tempo_ramp,
    compute_beatmatch_rate,
    compute_vocal_ducking_envelope,
    fit_stem_gains,
    is_beatmatchable,
    limit_peaks,
    soft_limit_master,
    stem_rms,
    time_stretch_stem,
)
from src.quality import TransitionQuality, measure_transition, peak_dbfs
from src.sequencer import SequencedStep, compute_energy_level
from src.transitions import (
    TransitionStrategy,
    choose_transition_strategy,
    fit_transition_bars,
    render_transition_window,
)

__all__ = [
    "MixRenderResult",
    "StemMixer",
    "TimelineSegment",
    "TransitionDecision",
    "TransitionStrategy",
    "align_beat_transient",
    "apply_progressive_highpass",
    "apply_progressive_lowpass",
    "apply_tempo_ramp",
    "choose_transition_strategy",
    "compute_beatmatch_rate",
    "compute_vocal_ducking_envelope",
    "find_first_active_beat_sample",
    "find_highlight_cue_in",
    "find_highlight_cue_out",
    "fit_stem_gains",
    "fit_transition_bars",
    "is_beatmatchable",
    "refine_beatmatch",
    "render_transition_window",
    "snap_to_nearest_downbeat",
    "soft_limit_master",
    "stem_rms",
    "time_stretch_stem",
]

logger = logging.getLogger(__name__)


def _splice_fades(length: int) -> tuple[np.ndarray, np.ndarray]:
    """Fundidos lineales complementarios (suman 1) para los micro-empalmes."""
    fade_in = _linear_fade(length, 0.0, 1.0)
    return 1.0 - fade_in, fade_in


@dataclass(frozen=True, slots=True)
class TransitionDecision:
    """Registro de la estrategia elegida entre dos pistas consecutivas."""

    from_track: str
    to_track: str
    strategy: TransitionStrategy
    stretch_rate: float
    transition_bars: int
    # Estrategia que sugiere DeepDJTransitionNet (decide solo si está validada).
    brain_suggestion: str | None = None
    quality: TransitionQuality | None = None
    # Parámetros de la red usados en el render; None si se usaron los de por defecto.
    brain_params: tuple[float, float, float] | None = None


@dataclass(frozen=True, slots=True)
class TimelineSegment:
    """Segmento temporal dentro del set maestro para sincronización en UI."""

    start_sec: float
    end_sec: float
    track_a: TrackMetadata
    track_b: TrackMetadata | None = None
    strategy: TransitionStrategy | None = None
    is_transition: bool = False
    source_start_sec: float = 0.0


@dataclass(frozen=True, slots=True)
class MixRenderResult:
    """Resultado de la renderización del set maestro."""

    output_path: Path
    sample_rate: int
    duration_sec: float
    tracks_count: int
    transitions: list[TransitionDecision]
    timeline: list[TimelineSegment] = field(default_factory=list)
    master_peak_dbfs: float | None = None

    @property
    def quality_warnings(self) -> list[str]:
        """Avisos de calidad de todas las transiciones, con el par que los produce."""
        out: list[str] = []
        for dec in self.transitions:
            if dec.quality is None:
                continue
            out.extend(f"{dec.from_track} -> {dec.to_track}: {w}" for w in dec.quality.warnings)
        return out


LONG_STRATEGIES: tuple[TransitionStrategy, ...] = (
    TransitionStrategy.BASS_SWAP,
    TransitionStrategy.STEM_SWAP,
    TransitionStrategy.ACAPELLA_OUT,
    TransitionStrategy.FILTER_SWEEP,
)


@dataclass(frozen=True, slots=True)
class PairAnalysis:
    """Lo que se sabe de un par A -> B antes de elegir estrategia."""

    bar_samples: int
    long_bars: int
    cue_out_a: int
    cue_in_b: int
    can_beatmatch: bool
    rule_strategy: TransitionStrategy
    harmonic_ok: bool
    # (energía de stems de A, de B, vector de contexto) para DeepDJTransitionNet
    brain_features: tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True, slots=True)
class PairWindows:
    """Ventanas de stems de A y B listas para renderizar el cruce."""

    trans_bars: int
    outro_start_idx: int
    b_entry: int
    b_src_samples: int
    stretch_rate: float
    win_a: dict[str, np.ndarray]
    win_b: dict[str, np.ndarray]


@dataclass(frozen=True, slots=True)
class StrategyEvaluation:
    """Calidad medida de cada estrategia larga en un mismo par de canciones."""

    rule_strategy: TransitionStrategy
    qualities: dict[TransitionStrategy, TransitionQuality]
    brain_features: tuple[np.ndarray, np.ndarray, np.ndarray]
    # Parámetros que predijo la red (swap, ducking, filtro) y la calidad de cada
    # estrategia renderizada con ellos; vacíos si no se pasó una red entrenada.
    brain_params: tuple[float, float, float] | None = None
    brain_param_qualities: dict[TransitionStrategy, TransitionQuality] = field(
        default_factory=dict
    )


# Estrategias cuyo render usa algún parámetro de la red (`filter_sweep` y el corte, ninguno).
BRAIN_PARAM_STRATEGIES: frozenset[str] = frozenset({"bass_swap", "stem_swap", "acapella_out"})


def brain_render_params(prediction: Any) -> tuple[float, float, float]:
    """(punto de swap, profundidad de ducking, intensidad de filtro) de una predicción."""
    return (
        float(prediction.swap_point),
        float(prediction.ducking_depth),
        float(prediction.filter_intensity),
    )


def _render_kwargs(params: tuple[float, float, float] | None) -> dict[str, float]:
    if params is None:
        return {}
    swap, duck, filt = params
    return {"swap_point_ratio": swap, "ducking_depth": duck, "filter_intensity": filt}


class StemMixer:
    """Motor de renderizado que ensambla la playlist usando stems cacheados."""

    def __init__(
        self,
        db: DatabaseManager,
        brain: Any | None = None,
        transition_bars: int = DEFAULT_TRANSITION_BARS,
        brain_decides: bool = False,
    ) -> None:
        """`brain_decides=True` deja elegir a la red, solo si superó la validación real.

        Con una red sin validar (`brain.validated` falso) se ignora y deciden las
        reglas, para no volver a una red que solo imita reglas con datos sintéticos.
        """
        if transition_bars not in ALLOWED_TRANSITION_BARS:
            raise ValueError(
                f"transition_bars debe ser uno de {ALLOWED_TRANSITION_BARS}, "
                f"no {transition_bars}."
            )
        self.db = db
        self.brain = brain
        self.transition_bars = transition_bars
        self.brain_decides = bool(
            brain_decides and brain is not None and getattr(brain, "validated", False)
        )
        if brain_decides and not self.brain_decides:
            logger.warning(
                "La red no superó la validación con transiciones reales; deciden las reglas."
            )
        # Los parámetros de la red tienen su propia validación (`params_validated`):
        # que elija bien la estrategia no dice nada de cómo suenan sus parámetros.
        self.brain_params = bool(
            self.brain_decides and getattr(brain, "params_validated", False)
        )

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
    def _load_original_audio(file_path: Path, target_sr: int) -> np.ndarray | None:
        """Carga el audio maestro original para cuerpos puros y calibración de stems."""
        if not file_path.is_file():
            return None
        try:
            import soundfile as sf

            data, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
            stereo = _ensure_stereo(data.T)
            if int(sr) != target_sr:
                from math import gcd
                from scipy.signal import resample_poly

                g = gcd(int(sr), target_sr)
                stereo = resample_poly(
                    stereo, up=target_sr // g, down=int(sr) // g, axis=1
                ).astype(np.float32)
            return stereo
        except Exception as exc:
            logger.warning(
                "No se pudo cargar original %s (%s); usando suma de stems.",
                file_path,
                exc,
            )
            return None

    @staticmethod
    def _concat_with_micro_xfade(
        segments: list[np.ndarray],
        xfade_samples: int,
    ) -> np.ndarray:
        """Une segmentos con un micro-crossfade lineal (15 ms) para evitar clics.

        Lineal y no de potencia constante: los empalmes unen audio contiguo, y una
        media ponderada nunca supera el mayor de los dos lados.
        """
        if not segments:
            return np.zeros((2, 0), dtype=np.float32)
        if len(segments) == 1 or xfade_samples <= 1:
            return np.concatenate(segments, axis=1)

        out = segments[0]
        for seg in segments[1:]:
            xf = min(xfade_samples, out.shape[1] // 4, seg.shape[1] // 4)
            if xf <= 1:
                out = np.concatenate([out, seg], axis=1)
                continue
            fade_out, fade_in = _splice_fades(xf)
            overlap = out[:, -xf:] * fade_out + seg[:, :xf] * fade_in
            out = np.concatenate([out[:, :-xf], overlap, seg[:, xf:]], axis=1)
        return out

    @staticmethod
    def _sum_stems(stems: dict[str, np.ndarray]) -> np.ndarray:
        return stems["vocals"] + stems["drums"] + stems["bass"] + stems["other"]

    @staticmethod
    def _slice_stems(stems: dict[str, np.ndarray], start: int, end: int) -> dict[str, np.ndarray]:
        return {k: v[:, start:end] for k, v in stems.items()}

    def _load_calibrated_track(
        self,
        step: SequencedStep,
    ) -> tuple[dict[str, np.ndarray], np.ndarray, int]:
        """Carga los stems y el original de una pista, usando caché SQLite de `stem_gains`."""
        rec = self.db.get_stems_by_hash(step.track.file_hash)
        if rec is None:
            raise RuntimeError(
                f"La pista '{step.track.file_name}' no tiene stems separados en caché."
            )
        stems, sr = self._load_stems_from_cache(rec)
        orig = self._load_original_audio(Path(step.track.file_path), sr)
        if orig is not None:
            stem_gains = rec.stem_gains
            if not stem_gains:
                stem_gains = fit_stem_gains(stems, orig)
                self.db.update_stem_gains(step.track.file_hash, stem_gains)
            stems = {
                name: (audio * float(stem_gains.get(name, 1.0))).astype(np.float32)
                for name, audio in stems.items()
            }
            min_len = min(orig.shape[1], *(a.shape[1] for a in stems.values()))
            orig = orig[:, :min_len]
            stems = {k: v[:, :min_len] for k, v in stems.items()}
            body_audio = orig
        else:
            body_audio = self._sum_stems(stems)

        total_b = body_audio.shape[1]
        if total_b > 100:
            mid_b = body_audio[:, int(total_b * 0.2):int(total_b * 0.8)]
        else:
            mid_b = body_audio
        rms = stem_rms(mid_b)
        gain = float(np.clip(0.15 / rms, 0.55, 1.35)) if rms > 1e-6 else 1.0
        if abs(gain - 1.0) >= 0.02:
            body_audio = (body_audio * gain).astype(np.float32)
            stems = {name: (audio * gain).astype(np.float32) for name, audio in stems.items()}
        return stems, body_audio, sr

    def _analyze_pair(
        self,
        step_a: SequencedStep,
        stems_a: dict[str, np.ndarray],
        step_b: SequencedStep,
        stems_b: dict[str, np.ndarray],
        master_sr: int,
        prev_offset: int,
        prev_strategy: TransitionStrategy | None,
    ) -> PairAnalysis:
        """Busca los Hot Cues del par, mide sus stems y aplica las reglas."""
        track_a = step_a.track
        track_b = step_b.track
        bar_sec = (60.0 / max(track_a.bpm, 1.0)) * BEATS_PER_BAR
        bar_samples = max(1, int(bar_sec * master_sr))
        a_len = stems_a["drums"].shape[1]
        b_len = stems_b["drums"].shape[1]

        long_bars = fit_transition_bars(
            self.transition_bars, bar_samples, a_len - prev_offset, b_len
        )
        cue_out_a = find_highlight_cue_out(
            stems_a, master_sr, track_a, prev_offset, bar_samples * long_bars
        )
        cue_in_b = find_highlight_cue_in(stems_b, master_sr, track_b)

        probe_a = self._slice_stems(stems_a, cue_out_a, min(a_len, cue_out_a + bar_samples * 8))
        probe_b = self._slice_stems(stems_b, cue_in_b, min(b_len, cue_in_b + bar_samples * 8))
        full_a_rms = max(1e-6, stem_rms(self._sum_stems(probe_a)))
        full_b_rms = max(1e-6, stem_rms(self._sum_stems(probe_b)))
        vox_a_rms = stem_rms(probe_a["vocals"])
        vox_b_rms = stem_rms(probe_b["vocals"])

        can_beatmatch = is_beatmatchable(track_a.bpm, track_b.bpm, tolerance=BEATMATCH_TOLERANCE)
        rule_strategy = choose_transition_strategy(
            track_a,
            track_b,
            step_b.incoming_edge,
            vocals_a_rms=vox_a_rms,
            full_a_rms=full_a_rms,
            vocals_b_rms=vox_b_rms,
            full_b_rms=full_b_rms,
            prev_strategy=prev_strategy,
        )

        from src.dj_brain import build_context_vector, extract_stem_energy_matrix

        edge = step_b.incoming_edge
        context = build_context_vector(
            bpm_a=track_a.bpm,
            bpm_b=track_b.bpm,
            beatmatch_rate=compute_beatmatch_rate(track_a.bpm, track_b.bpm),
            can_beatmatch=can_beatmatch,
            camelot_dist=0.0 if edge is None else edge.camelot_distance,
            harmonic_ok=True if edge is None else edge.harmonic_compatible,
            energy_a=compute_energy_level(track_a.rms_energy),
            energy_b=compute_energy_level(track_b.rms_energy),
            vox_a_ratio=vox_a_rms / full_a_rms,
            vox_b_ratio=vox_b_rms / full_b_rms,
            drums_a_ratio=stem_rms(probe_a["drums"]) / full_a_rms,
            drums_b_ratio=stem_rms(probe_b["drums"]) / full_b_rms,
            bass_a_ratio=stem_rms(probe_a["bass"]) / full_a_rms,
            bass_b_ratio=stem_rms(probe_b["bass"]) / full_b_rms,
            rms_ratio_b_to_a=track_b.rms_energy / max(track_a.rms_energy, 1e-6),
            prev_strategy=None if prev_strategy is None else prev_strategy.value,
        )
        return PairAnalysis(
            bar_samples=bar_samples,
            long_bars=long_bars,
            cue_out_a=cue_out_a,
            cue_in_b=cue_in_b,
            can_beatmatch=can_beatmatch,
            rule_strategy=rule_strategy,
            harmonic_ok=True if edge is None else edge.harmonic_compatible,
            brain_features=(
                extract_stem_energy_matrix(probe_a),
                extract_stem_energy_matrix(probe_b),
                context,
            ),
        )

    def _brain_prediction(self, analysis: PairAnalysis) -> Any | None:
        """Pide a la red su predicción; None si no hay red, no está entrenada o falla."""
        if self.brain is None:
            return None
        try:
            return self.brain.predict(*analysis.brain_features)
        except Exception as exc:  # la red nunca debe romper un render
            logger.warning("DeepDJTransitionNet no pudo sugerir estrategia: %s", exc)
            return None

    def _choose_strategy(
        self,
        step_a: SequencedStep,
        step_b: SequencedStep,
        analysis: PairAnalysis,
        strategy_override: TransitionStrategy | None,
        brain_choice: str | None,
    ) -> TransitionStrategy:
        """Corte si el tempo no encaja; si no, override, red validada o reglas."""
        if not analysis.can_beatmatch:
            if strategy_override not in (None, TransitionStrategy.DRUM_ROLL_CUT):
                logger.warning(
                    "%s -> %s: el tempo difiere más de un %.0f%%; se ignora '%s' y se usa "
                    "drum_roll_cut para no solapar pistas desfasadas.",
                    step_a.track.file_name,
                    step_b.track.file_name,
                    BEATMATCH_TOLERANCE * 100,
                    strategy_override.value,
                )
            return TransitionStrategy.DRUM_ROLL_CUT
        if strategy_override is not None:
            return strategy_override
        if self.brain_decides and brain_choice is not None:
            choice = TransitionStrategy(brain_choice)
            if choice != TransitionStrategy.DRUM_ROLL_CUT:
                return choice
        return analysis.rule_strategy

    def _prepare_windows(
        self,
        step_a: SequencedStep,
        step_b: SequencedStep,
        stems_a: dict[str, np.ndarray],
        stems_b: dict[str, np.ndarray],
        master_sr: int,
        prev_offset: int,
        analysis: PairAnalysis,
        is_cut: bool,
    ) -> PairWindows:
        """Recorta la ventana de A y prepara la de B con tempo y fase ajustados."""
        a_len = stems_a["drums"].shape[1]
        b_len = stems_b["drums"].shape[1]
        trans_bars = DRUM_ROLL_CUT_BARS if is_cut else analysis.long_bars
        trans_samples = analysis.bar_samples * trans_bars
        outro_start_idx = max(prev_offset, min(analysis.cue_out_a, a_len - trans_samples))
        win_a = self._slice_stems(stems_a, outro_start_idx, outro_start_idx + trans_samples)

        stretch_rate = 1.0
        b_entry = analysis.cue_in_b
        if not is_cut:
            # Tempo y fase finos medidos sobre las baterías reales de la ventana.
            b_entry, stretch_rate = refine_beatmatch(
                win_a["drums"],
                stems_b["drums"],
                analysis.cue_in_b,
                compute_beatmatch_rate(step_a.track.bpm, step_b.track.bpm),
                master_sr,
                step_a.track.bpm,
            )

        b_src_samples = max(16, int(round(trans_samples * stretch_rate)))
        b_entry = max(0, min(b_entry, b_len - b_src_samples))
        win_b = self._slice_stems(stems_b, b_entry, b_entry + b_src_samples)
        if abs(stretch_rate - 1.0) >= 1e-4:
            stretched = {
                name: time_stretch_stem(audio, master_sr, stretch_rate)
                for name, audio in win_b.items()
            }
            min_b_len = min(trans_samples, *(x.shape[1] for x in stretched.values()))
            win_b = {k: v[:, :min_b_len] for k, v in stretched.items()}
        return PairWindows(
            trans_bars=trans_bars,
            outro_start_idx=outro_start_idx,
            b_entry=b_entry,
            b_src_samples=b_src_samples,
            stretch_rate=stretch_rate,
            win_a=win_a,
            win_b=win_b,
        )

    def _render_and_measure(
        self,
        strategy: TransitionStrategy,
        windows: PairWindows,
        analysis: PairAnalysis,
        body_a: np.ndarray,
        body_b: np.ndarray,
        master_sr: int,
        bpm_a: float,
        params: tuple[float, float, float] | None = None,
    ) -> tuple[np.ndarray, int, TransitionQuality]:
        """Renderiza la ventana con `strategy` y mide su calidad frente a los cuerpos.

        `params` (swap, ducking, filtro) sustituye los valores por defecto del cruce.
        """
        b_len = body_b.shape[1]
        transition_audio = render_transition_window(
            windows.win_a,
            windows.win_b,
            master_sr,
            strategy,
            analysis.bar_samples,
            harmonic_compatible=analysis.harmonic_ok,
            bpm_a=bpm_a,
            transition_bars=windows.trans_bars,
            **_render_kwargs(params),
        )
        is_cut = strategy == TransitionStrategy.DRUM_ROLL_CUT
        extra_b = min(windows.b_src_samples, b_len - windows.b_entry) if is_cut else (
            windows.b_src_samples
        )
        next_offset = min(b_len, windows.b_entry + extra_b)

        context = analysis.bar_samples * 4
        overlap = min(windows.win_a["drums"].shape[1], windows.win_b["drums"].shape[1])
        has_drums = not is_cut and overlap > 0
        start = windows.outro_start_idx
        quality = measure_transition(
            transition_audio,
            body_a[:, max(0, start - context):start],
            body_b[:, next_offset:next_offset + context],
            master_sr,
            drums_a=windows.win_a["drums"][:, :overlap] if has_drums else None,
            drums_b=windows.win_b["drums"][:, :overlap] if has_drums else None,
            bpm=bpm_a,
            solo_a=None if is_cut else sum(windows.win_a.values()),
            solo_b=None if is_cut else sum(windows.win_b.values()),
            bar_samples=analysis.bar_samples,
        )
        return transition_audio, next_offset, quality

    def _compute_pair_transition(
        self,
        step_a: SequencedStep,
        stems_a: dict[str, np.ndarray],
        body_a: np.ndarray,
        step_b: SequencedStep,
        stems_b: dict[str, np.ndarray],
        body_b: np.ndarray,
        master_sr: int,
        prev_offset: int,
        prev_strategy: TransitionStrategy | None,
        strategy_override: TransitionStrategy | None = None,
    ) -> tuple[int, np.ndarray, np.ndarray, int, TransitionDecision]:
        """Calcula cruce, rampa de tempo post-transición y nuevo offset de B."""
        analysis = self._analyze_pair(
            step_a, stems_a, step_b, stems_b, master_sr, prev_offset, prev_strategy
        )
        prediction = self._brain_prediction(analysis)
        brain_choice = None if prediction is None else prediction.strategy_name
        strategy = self._choose_strategy(
            step_a, step_b, analysis, strategy_override, brain_choice
        )
        windows = self._prepare_windows(
            step_a, step_b, stems_a, stems_b, master_sr, prev_offset, analysis,
            is_cut=strategy == TransitionStrategy.DRUM_ROLL_CUT,
        )
        # Solo si decidió la red: con una estrategia forzada, con el respaldo de las
        # reglas o con una estrategia que no usa parámetros, no se aplican.
        uses_params = (
            self.brain_params
            and prediction is not None
            and strategy_override is None
            and brain_choice == strategy.value
            and strategy.value in BRAIN_PARAM_STRATEGIES
        )
        params = brain_render_params(prediction) if uses_params else None
        transition_audio, next_offset, quality = self._render_and_measure(
            strategy, windows, analysis, body_a, body_b, master_sr, step_a.track.bpm,
            params=params,
        )

        # Rampa suave de tempo (2 compases) de `stretch_rate` -> `1.0` tras la transición
        stretch_rate = windows.stretch_rate
        bar_samples = analysis.bar_samples
        ramp_audio = np.zeros((2, 0), dtype=np.float32)
        if abs(stretch_rate - 1.0) >= 0.005 and next_offset + bar_samples * 2 < body_b.shape[1]:
            ramp_src = bar_samples * 2
            ramp_audio = apply_tempo_ramp(
                body_b[:, next_offset:next_offset + ramp_src],
                master_sr,
                start_rate=stretch_rate,
                end_rate=1.0,
            )
            next_offset += ramp_src

        decision = TransitionDecision(
            from_track=step_a.track.file_name,
            to_track=step_b.track.file_name,
            strategy=strategy,
            stretch_rate=stretch_rate,
            transition_bars=windows.trans_bars,
            brain_suggestion=brain_choice,
            quality=quality,
            brain_params=params,
        )
        return windows.outro_start_idx, transition_audio, ramp_audio, next_offset, decision

    def evaluate_strategies(
        self,
        step_a: SequencedStep,
        step_b: SequencedStep,
        strategies: tuple[TransitionStrategy, ...] = LONG_STRATEGIES,
        brain: Any | None = None,
    ) -> StrategyEvaluation | None:
        """Renderiza el cruce A -> B con cada estrategia larga y mide cada resultado.

        Las ventanas (con su time-stretch) se preparan una sola vez y se comparten.
        Devuelve None si el tempo no se puede cuadrar, porque entonces solo cabe
        `drum_roll_cut` y no hay nada que comparar. Con `brain` entrenada, cada
        estrategia se mide también con los parámetros que predice la red.
        """
        stems_a, body_a, master_sr = self._load_calibrated_track(step_a)
        stems_b, body_b, _ = self._load_calibrated_track(step_b)
        prev_offset = find_highlight_cue_in(stems_a, master_sr, step_a.track)
        analysis = self._analyze_pair(
            step_a, stems_a, step_b, stems_b, master_sr, prev_offset, None
        )
        if not analysis.can_beatmatch:
            return None
        windows = self._prepare_windows(
            step_a, step_b, stems_a, stems_b, master_sr, prev_offset, analysis, is_cut=False
        )

        def measure(
            params: tuple[float, float, float] | None,
        ) -> dict[TransitionStrategy, TransitionQuality]:
            return {
                strategy: self._render_and_measure(
                    strategy, windows, analysis, body_a, body_b, master_sr,
                    step_a.track.bpm, params=params,
                )[2]
                for strategy in strategies
            }

        prediction = None
        if brain is not None:
            try:
                prediction = brain.predict(*analysis.brain_features)
            except Exception as exc:  # la red nunca debe romper una medición
                logger.warning("DeepDJTransitionNet no pudo predecir parámetros: %s", exc)
        params = None if prediction is None else brain_render_params(prediction)
        return StrategyEvaluation(
            rule_strategy=analysis.rule_strategy,
            qualities=measure(None),
            brain_features=analysis.brain_features,
            brain_params=params,
            brain_param_qualities={} if params is None else measure(params),
        )

    def render_mix(
        self,
        steps: list[SequencedStep],
        output_path: Path | str,
        on_progress: Callable[[str], None] | None = None,
        strategy_overrides: dict[tuple[str, str], TransitionStrategy] | None = None,
    ) -> MixRenderResult:
        """Renderiza en streaming (2 pistas en RAM a la vez) y exporta WAV/FLAC maestro."""
        if not steps:
            raise ValueError("La playlist está vacía; no hay pistas para mezclar.")

        try:
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError(
                "Falta 'soundfile' para exportar el archivo maestro. "
                "Instala las dependencias con: pip install -r requirements.txt"
            ) from exc

        stems_curr, body_curr, master_sr = self._load_calibrated_track(steps[0])
        out_path = Path(output_path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        subtype = "PCM_24" if out_path.suffix.lower() in {".wav", ".flac"} else None

        decisions: list[TransitionDecision] = []
        timeline: list[TimelineSegment] = []
        cursor_samples = 0
        xfade_samples = max(1, int(0.015 * master_sr))
        pending_tail: np.ndarray | None = None
        master_peak = -180.0
        limiter_db = 0.0

        with sf.SoundFile(
            str(out_path),
            mode="w",
            samplerate=master_sr,
            channels=2,
            subtype=subtype,
        ) as writer:

            def emit(block: np.ndarray) -> None:
                """Escribe en disco y mide el pico de lo que de verdad se escribe."""
                nonlocal master_peak
                master_peak = max(master_peak, peak_dbfs(block))
                writer.write(block.T)

            def write_segment(
                audio: np.ndarray,
                t_a: TrackMetadata,
                t_b: TrackMetadata | None = None,
                strat: TransitionStrategy | None = None,
                is_trans: bool = False,
                source_start_sample: int = 0,
            ) -> None:
                nonlocal cursor_samples, pending_tail, limiter_db
                seg_len = audio.shape[1]
                if seg_len <= 0:
                    return

                # El release del limitador continúa desde el segmento anterior.
                limited, limiter_db = limit_peaks(
                    audio, master_sr, ceiling_db=MASTER_CEILING_DB,
                    initial_attenuation_db=limiter_db,
                )
                if pending_tail is not None:
                    xf = min(xfade_samples, pending_tail.shape[1], limited.shape[1] // 4)
                    if xf > 1:
                        fade_out, fade_in = _splice_fades(xf)
                        overlap = pending_tail[:, -xf:] * fade_out + limited[:, :xf] * fade_in
                        if pending_tail.shape[1] > xf:
                            emit(pending_tail[:, :-xf])
                        emit(overlap)
                        limited = limited[:, xf:]
                    else:
                        emit(pending_tail)
                    pending_tail = None

                start_s = round(cursor_samples / float(master_sr), 3)
                cursor_samples += limited.shape[1]
                end_s = round(cursor_samples / float(master_sr), 3)
                timeline.append(
                    TimelineSegment(
                        start_sec=start_s,
                        end_sec=end_s,
                        track_a=t_a,
                        track_b=t_b,
                        strategy=strat,
                        is_transition=is_trans,
                        source_start_sec=round(source_start_sample / float(master_sr), 3),
                    )
                )

                if limited.shape[1] > xfade_samples:
                    emit(limited[:, :-xfade_samples])
                    pending_tail = limited[:, -xfade_samples:]
                else:
                    pending_tail = limited

            if len(steps) == 1:
                write_segment(body_curr, steps[0].track, source_start_sample=0)
            else:
                prev_offset = find_highlight_cue_in(stems_curr, master_sr, steps[0].track)
                prev_strategy: TransitionStrategy | None = None
                overrides = strategy_overrides or {}

                for idx in range(len(steps) - 1):
                    step_a = steps[idx]
                    step_b = steps[idx + 1]
                    stems_next, body_next, _ = self._load_calibrated_track(step_b)

                    override = overrides.get((step_a.track.file_hash, step_b.track.file_hash))
                    (
                        outro_start_idx,
                        transition_audio,
                        ramp_audio,
                        next_offset,
                        decision,
                    ) = self._compute_pair_transition(
                        step_a,
                        stems_curr,
                        body_curr,
                        step_b,
                        stems_next,
                        body_next,
                        master_sr,
                        prev_offset,
                        prev_strategy,
                        strategy_override=override,
                    )
                    prev_strategy = decision.strategy

                    if outro_start_idx > prev_offset:
                        write_segment(
                            body_curr[:, prev_offset:outro_start_idx],
                            step_a.track,
                            source_start_sample=prev_offset,
                        )

                    write_segment(
                        transition_audio,
                        step_a.track,
                        t_b=step_b.track,
                        strat=decision.strategy,
                        is_trans=True,
                        source_start_sample=outro_start_idx,
                    )
                    if ramp_audio.shape[1] > 0:
                        write_segment(
                            ramp_audio,
                            step_b.track,
                            source_start_sample=max(0, next_offset - ramp_audio.shape[1]),
                        )

                    decisions.append(decision)
                    if on_progress:
                        on_progress(
                            f"Transición {step_a.track.file_name} -> {step_b.track.file_name} "
                            f"[{decision.strategy.value}, rate={decision.stretch_rate}]"
                        )

                    # Liberar pista A y avanzar con B en memoria
                    stems_curr = stems_next
                    body_curr = body_next
                    prev_offset = next_offset

                if prev_offset < body_curr.shape[1]:
                    write_segment(
                        body_curr[:, prev_offset:],
                        steps[-1].track,
                        source_start_sample=prev_offset,
                    )

            if pending_tail is not None and pending_tail.shape[1] > 0:
                emit(pending_tail)

        duration_sec = round(cursor_samples / float(master_sr), 3)
        return MixRenderResult(
            output_path=out_path,
            sample_rate=master_sr,
            duration_sec=duration_sec,
            tracks_count=len(steps),
            transitions=decisions,
            timeline=timeline,
            master_peak_dbfs=round(master_peak, 2),
        )

    def render_transition_preview(
        self,
        step_a: SequencedStep,
        step_b: SequencedStep,
        output_path: Path | str,
        strategy_override: TransitionStrategy | None = None,
        pre_sec: float = 4.0,
        post_sec: float = 4.0,
    ) -> MixRenderResult:
        """Renderiza rápidamente solo un cruce A -> B (~15s) para previsualización en UI."""
        import soundfile as sf

        stems_a, body_a, master_sr = self._load_calibrated_track(step_a)
        stems_b, body_b, _ = self._load_calibrated_track(step_b)
        prev_offset = find_highlight_cue_in(stems_a, master_sr, step_a.track)

        (
            outro_start_idx,
            transition_audio,
            ramp_audio,
            next_offset,
            decision,
        ) = self._compute_pair_transition(
            step_a,
            stems_a,
            body_a,
            step_b,
            stems_b,
            body_b,
            master_sr,
            prev_offset,
            prev_strategy=None,
            strategy_override=strategy_override,
        )

        pre_samples = int(pre_sec * master_sr)
        post_samples = int(post_sec * master_sr)
        pre_start = max(0, outro_start_idx - pre_samples)
        pre_audio = body_a[:, pre_start:outro_start_idx]
        post_end = min(body_b.shape[1], next_offset + post_samples)
        post_audio = body_b[:, next_offset:post_end]

        parts: list[tuple[Any, ...]] = [
            (pre_audio, step_a.track, None, None, False, pre_start),
            (
                transition_audio,
                step_a.track,
                step_b.track,
                decision.strategy,
                True,
                outro_start_idx,
            ),
        ]
        if ramp_audio.shape[1] > 0:
            parts.append((ramp_audio, step_b.track, None, None, False, next_offset))
        parts.append((post_audio, step_b.track, None, None, False, next_offset))

        raw_segments = [p[0] for p in parts if p[0].shape[1] > 0]
        full = self._concat_with_micro_xfade(raw_segments, max(1, int(0.015 * master_sr)))
        mastered = soft_limit_master(full, master_sr, ceiling_db=MASTER_CEILING_DB)

        timeline: list[TimelineSegment] = []
        cursor = 0
        for audio, t_a, t_b, strat, is_tr, src_start in parts:
            if audio.shape[1] <= 0:
                continue
            s_sec = round(cursor / float(master_sr), 3)
            cursor += audio.shape[1]
            e_sec = round(cursor / float(master_sr), 3)
            timeline.append(
                TimelineSegment(
                    start_sec=s_sec,
                    end_sec=e_sec,
                    track_a=t_a,
                    track_b=t_b,
                    strategy=strat,
                    is_transition=is_tr,
                    source_start_sec=round(src_start / float(master_sr), 3),
                )
            )

        out_path = Path(output_path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), mastered.T, master_sr, subtype="PCM_24")
        return MixRenderResult(
            output_path=out_path,
            sample_rate=master_sr,
            duration_sec=round(mastered.shape[1] / float(master_sr), 3),
            tracks_count=2,
            transitions=[decision],
            timeline=timeline,
            master_peak_dbfs=round(peak_dbfs(mastered), 2),
        )
