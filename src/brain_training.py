"""Entrenamiento de DeepDJTransitionNet con transiciones reales de la biblioteca.

Para cada par de canciones se renderizan las cuatro estrategias largas con las
mismas ventanas (`StemMixer.evaluate_strategies`) y se puntúa cada render con
`TransitionQuality.score`. La red aprende a preferir la estrategia que mejor
puntúa en cada par.

Con unas decenas de pares, reentrenar los ~10M parámetros solo memorizaría. Por
eso el cuerpo de la red (preentrenado con las reglas sobre datos sintéticos) se
congela y solo se ajusta la capa final de estrategia sobre sus 256 rasgos. Antes
de guardar, una validación cruzada por canciones compara la estrategia que
elegiría la red con la de las reglas en pares cuyas canciones no oyó al entrenar
(repartir pares al azar dejaría A -> C en el entrenamiento y A -> B en la
prueba). Solo si la red gana por un margen claro se marca como validada y
`StemMixer(brain_decides=True)` le deja decidir.

Los parámetros que predice la red (punto de swap, ducking y filtro) no se ajustan
con estos pares: vienen del preentrenamiento. Por eso cada par se renderiza
también con ellos, y solo si puntúan mejor que los valores por defecto se marcan
`params_validated` y el render los usa. Como no se ajustaron con estos datos, la
comparación directa ya mide pares no vistos y no hace falta validación cruzada.
"""

from __future__ import annotations

import logging
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ANALYSIS_VERSION, BEATMATCH_TOLERANCE
from src.db import TrackMetadata
from src.dsp import TimeStretchUnavailableError
from src.dj_brain import STRATEGY_ORDER, STRATEGY_TO_IDX, DJBrainService
from src.mixer import (
    BRAIN_PARAM_STRATEGIES,
    StemMixer,
    brain_render_params,
    is_beatmatchable,
)
from src.quality import QUALITY_METRICS_VERSION
from src.sequencer import SequencedStep, evaluate_transition

logger = logging.getLogger(__name__)

MIN_VALIDATION_PAIRS: int = 10
MIN_TRAINING_PAIRS: int = 2
DEFAULT_MARGIN: float = 0.01
PARAM_STRATEGIES = BRAIN_PARAM_STRATEGIES


@dataclass(frozen=True, slots=True)
class RealSample:
    """Un par A -> B medido: rasgos de entrada y puntuación de cada estrategia."""

    key: str
    seq: np.ndarray  # (16, 4) energía de stems de A y B
    ctx: np.ndarray  # (20,) contexto musical
    scores: np.ndarray  # (5,) puntuación por estrategia; NaN si no se evaluó
    rule_idx: int  # estrategia que eligen las reglas
    # Parámetros de la red con que se midió `param_scores` (NaN si no había red).
    params: np.ndarray = field(default_factory=lambda: np.full(3, np.nan, np.float32))
    # (5,) puntuación por estrategia con los parámetros de la red; NaN si no se midió.
    param_scores: np.ndarray = field(
        default_factory=lambda: np.full(len(STRATEGY_ORDER), np.nan, np.float32)
    )


@dataclass(frozen=True, slots=True)
class RealTrainingReport:
    """Resultado de validar y ajustar la red con transiciones reales."""

    pairs: int
    evaluated_pairs: int  # pares con entrenamiento sin sus canciones
    net_score: float | None  # None si no hubo ningún par evaluable
    rules_score: float | None
    oracle_score: float | None
    validated: bool
    weights_path: str
    quality_metrics_version: int = QUALITY_METRICS_VERSION
    analysis_version: int = ANALYSIS_VERSION
    params_pairs: int = 0
    params_score: float | None = None
    default_params_score: float | None = None
    params_validated: bool = False

    @property
    def summary(self) -> str:
        head = f"{self.pairs} pares ({self.evaluated_pairs} evaluados sin oír sus canciones)"
        if self.net_score is None or self.rules_score is None or self.oracle_score is None:
            text = f"{head} | sin pares evaluables: no se puede validar"
        else:
            if self.validated:
                verdict = "VALIDADA: puede decidir"
            elif self.evaluated_pairs < MIN_VALIDATION_PAIRS:
                verdict = f"no validada (hacen falta {MIN_VALIDATION_PAIRS} pares evaluados)"
            else:
                verdict = "no supera a las reglas"
            text = (
                f"{head} | red {self.net_score:.3f} vs reglas {self.rules_score:.3f} "
                f"(máximo posible {self.oracle_score:.3f}) | {verdict}"
            )
        if (
            self.params_pairs
            and self.params_score is not None
            and self.default_params_score is not None
        ):
            if not self.validated:
                p_verdict = "no se usan (solo con la red validada)"
            elif self.params_pairs < MIN_VALIDATION_PAIRS:
                p_verdict = f"no se usan (hacen falta {MIN_VALIDATION_PAIRS} pares)"
            elif self.params_validated:
                p_verdict = "se usan"
            else:
                p_verdict = "no superan a los de por defecto"
            text += (
                f" | parámetros de la red {self.params_score:.3f} vs por defecto "
                f"{self.default_params_score:.3f} en {self.params_pairs} pares: {p_verdict}"
            )
        else:
            text += " | parámetros de la red sin medir: no se usan"
        return text


def pair_key(a: TrackMetadata, b: TrackMetadata, bars: int) -> str:
    """Clave de caché de un par con las versiones de las métricas y del análisis.

    Un análisis nuevo cambia compases y cues, y con ellos las transiciones
    medidas: sus puntuaciones guardadas ya no valen. También entran la tonalidad
    y el BPM, que `set-key` y `set-bpm` cambian sin tocar la versión.
    """
    return (
        f"{a.file_hash}:{b.file_hash}:{bars}:q{QUALITY_METRICS_VERSION}"
        f":a{a.analysis_version}.{b.analysis_version}"
        f":k{a.camelot_code}.{b.camelot_code}:b{a.bpm:.2f}.{b.bpm:.2f}"
    )


def outdated_tracks(tracks: list[TrackMetadata]) -> list[TrackMetadata]:
    """Pistas con un análisis anterior a `ANALYSIS_VERSION`.

    No se entrena con ellas: el informe diría que la red vale para el análisis
    actual aunque se midió con el antiguo.
    """
    return [t for t in tracks if t.analysis_version < ANALYSIS_VERSION]


def outdated_message(count: int) -> str:
    return (
        f"{count} pista(s) tienen un análisis anterior; actualízalas antes de entrenar "
        "(`upgrade-analysis` o volver a analizar la carpeta)."
    )


def choose_pairs(
    plan: list[TrackMetadata],
    tracks: list[TrackMetadata],
    max_pairs: int,
    seed: int = 0,
) -> list[tuple[TrackMetadata, TrackMetadata]]:
    """Pares a medir: primero los consecutivos del plan, luego otros al azar.

    Solo entran pares cuyo tempo se puede cuadrar; los demás siempre usan
    `drum_roll_cut` y no aportan nada que aprender.
    """
    def matchable(a: TrackMetadata, b: TrackMetadata) -> bool:
        return a.file_hash != b.file_hash and is_beatmatchable(
            a.bpm, b.bpm, tolerance=BEATMATCH_TOLERANCE
        )

    chosen: list[tuple[TrackMetadata, TrackMetadata]] = []
    seen: set[tuple[str, str]] = set()
    for a, b in zip(plan, plan[1:]):
        if matchable(a, b) and len(chosen) < max_pairs:
            chosen.append((a, b))
            seen.add((a.file_hash, b.file_hash))
    others = [
        (a, b)
        for a in tracks
        for b in tracks
        if matchable(a, b) and (a.file_hash, b.file_hash) not in seen
    ]
    random.Random(seed).shuffle(others)
    chosen.extend(others[: max(0, max_pairs - len(chosen))])
    return chosen


def _load_cache(path: Path) -> dict[str, RealSample]:
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as npz:
        data = {name: npz[name] for name in npz.files}
    n = len(data["keys"])
    # Cachés anteriores no tienen las medidas con los parámetros de la red.
    params = data["params"] if "params" in data else np.full((n, 3), np.nan, np.float32)
    param_scores = (
        data["param_scores"]
        if "param_scores" in data
        else np.full((n, len(STRATEGY_ORDER)), np.nan, np.float32)
    )
    return {
        str(k): RealSample(str(k), s, c, sc, int(r), pa, ps)
        for k, s, c, sc, r, pa, ps in zip(
            data["keys"], data["seqs"], data["ctxs"], data["scores"], data["rule_idx"],
            params, param_scores,
        )
    }


def _save_cache(path: Path, samples: dict[str, RealSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    items = list(samples.values())
    np.savez(
        path,
        keys=np.array([s.key for s in items]),
        seqs=np.stack([s.seq for s in items]).astype(np.float32),
        ctxs=np.stack([s.ctx for s in items]).astype(np.float32),
        scores=np.stack([s.scores for s in items]).astype(np.float32),
        rule_idx=np.array([s.rule_idx for s in items], dtype=np.int64),
        params=np.stack([s.params for s in items]).astype(np.float32),
        param_scores=np.stack([s.param_scores for s in items]).astype(np.float32),
    )


def collect_samples(
    mixer: StemMixer,
    pairs: list[tuple[TrackMetadata, TrackMetadata]],
    cache_path: Path,
    on_progress: Callable[[str], None] | None = None,
    brain: DJBrainService | None = None,
) -> list[RealSample]:
    """Mide cada par (o lo lee de la caché) y devuelve las muestras en orden.

    Con `brain`, cada par se mide también con los parámetros que predice la red
    (si aún no tiene pesos, se preentrena primero). Un par de la caché se vuelve
    a medir si le faltan esas medidas o la red predice ahora otros parámetros.
    La caché se guarda tras cada par nuevo, así que un entrenamiento
    interrumpido continúa donde se quedó.
    """
    if pairs and brain is not None and not brain.is_trained:
        if on_progress:
            on_progress("Preentrenando el cuerpo de la red con las reglas...")
        brain.train_curriculum()
    cache = _load_cache(cache_path)
    samples: list[RealSample] = []
    for i, (a, b) in enumerate(pairs, start=1):
        key = pair_key(a, b, mixer.transition_bars)
        cached = cache.get(key)
        if cached is not None and (brain is None or _params_current(brain, cached)):
            samples.append(cached)
            continue
        step_a = SequencedStep(position=0, track=a)
        step_b = SequencedStep(position=1, track=b, incoming_edge=evaluate_transition(a, b))
        try:
            evaluation = mixer.evaluate_strategies(step_a, step_b, brain=brain)
        except TimeStretchUnavailableError:
            raise  # sin motor fallarían todos los pares: mejor avisar ya y claro
        except Exception as exc:
            logger.warning("No se pudo medir %s -> %s: %s", a.file_name, b.file_name, exc)
            continue
        if evaluation is None:
            continue
        scores = np.full(len(STRATEGY_ORDER), np.nan, dtype=np.float32)
        for strategy, quality in evaluation.qualities.items():
            scores[STRATEGY_TO_IDX[strategy.value]] = quality.score
        param_scores = np.full(len(STRATEGY_ORDER), np.nan, dtype=np.float32)
        for strategy, quality in evaluation.brain_param_qualities.items():
            param_scores[STRATEGY_TO_IDX[strategy.value]] = quality.score
        params = np.full(3, np.nan, dtype=np.float32)
        if evaluation.brain_params is not None:
            params[:] = evaluation.brain_params
        mat_a, mat_b, ctx = evaluation.brain_features
        sample = RealSample(
            key=key,
            seq=np.concatenate([mat_a, mat_b], axis=0).astype(np.float32),
            ctx=ctx.astype(np.float32),
            scores=scores,
            rule_idx=STRATEGY_TO_IDX[evaluation.rule_strategy.value],
            params=params,
            param_scores=param_scores,
        )
        cache[key] = sample
        _save_cache(cache_path, cache)
        samples.append(sample)
        if on_progress:
            best = STRATEGY_ORDER[int(np.nanargmax(scores))]
            on_progress(
                f"[{i}/{len(pairs)}] {a.file_name} -> {b.file_name}: mejor {best} "
                f"({np.nanmax(scores):.3f}), reglas {STRATEGY_ORDER[sample.rule_idx]} "
                f"({scores[sample.rule_idx]:.3f})"
            )
    return samples


def _predicted_params(service: DJBrainService, sample: RealSample) -> np.ndarray | None:
    """Parámetros que predice ahora la red para el par de `sample`."""
    half = sample.seq.shape[0] // 2
    prediction = service.predict(sample.seq[:half], sample.seq[half:], sample.ctx)
    if prediction is None:
        return None
    return np.asarray(brain_render_params(prediction), dtype=np.float32)


def _params_current(service: DJBrainService, sample: RealSample) -> bool:
    """True si `sample` se midió con los parámetros que la red predice ahora."""
    if np.isnan(sample.params).any() or np.isnan(sample.param_scores).all():
        return False
    current = _predicted_params(service, sample)
    return current is not None and bool(np.allclose(current, sample.params, atol=2e-3))


def compare_params(
    service: DJBrainService,
    samples: list[RealSample],
    picked: np.ndarray,
) -> tuple[int, float | None, float | None]:
    """(pares, puntuación con los parámetros de la red, con los de por defecto).

    En cada par se compara la estrategia `picked` (la que elegiría la red en ese
    par sin haberlo visto), que es donde el render aplicaría los parámetros. Solo
    cuentan los pares medidos con los parámetros que la red predice ahora y en
    los que esa estrategia usa algún parámetro (`filter_sweep` no usa ninguno).
    """
    with_net: list[float] = []
    default: list[float] = []
    for sample, idx in zip(samples, picked):
        if idx < 0:  # par sin evaluación independiente
            continue
        net_score, base_score = sample.param_scores[idx], sample.scores[idx]
        if np.isnan(net_score) or np.isnan(base_score):
            continue
        if STRATEGY_ORDER[idx] not in PARAM_STRATEGIES:
            continue
        if not _params_current(service, sample):
            continue
        with_net.append(float(net_score))
        default.append(float(base_score))
    if not with_net:
        return 0, None, None
    return len(with_net), float(np.mean(with_net)), float(np.mean(default))


def _features(service: DJBrainService, samples: list[RealSample]) -> torch.Tensor:
    seqs = torch.from_numpy(np.stack([s.seq for s in samples])).to(service.device)
    ctxs = torch.from_numpy(np.stack([s.ctx for s in samples])).to(service.device)
    service.model.eval()
    with torch.no_grad():
        feats, _ = service.model.embed(seqs, ctxs)
    return feats.detach()


def _soft_targets(scores: np.ndarray, temperature: float) -> torch.Tensor:
    """Distribución objetivo: softmax de las puntuaciones de las estrategias largas."""
    filled = np.where(np.isnan(scores), -np.inf, scores / temperature)
    filled = filled - np.max(filled, axis=1, keepdims=True)
    probs = np.exp(filled)
    probs /= probs.sum(axis=1, keepdims=True)
    return torch.from_numpy(probs.astype(np.float32))


def fit_head(
    feats: torch.Tensor,
    scores: np.ndarray,
    epochs: int = 300,
    lr: float = 0.01,
    weight_decay: float = 0.01,
    temperature: float = 0.05,
    seed: int = 0,
) -> nn.Linear:
    """Ajusta una capa lineal 256 -> 5 que puntúa estrategias a partir de los rasgos."""
    torch.manual_seed(seed)
    head = nn.Linear(feats.shape[1], len(STRATEGY_ORDER)).to(feats.device)
    targets = _soft_targets(scores, temperature).to(feats.device)
    mask = torch.from_numpy(~np.isnan(scores)).to(feats.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = head(feats).masked_fill(~mask, -1e9)
        loss = -(targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        loss.backward()
        optimizer.step()
    return head


def _choose(head: nn.Linear, feats: torch.Tensor, scores: np.ndarray) -> np.ndarray:
    mask = torch.from_numpy(~np.isnan(scores)).to(feats.device)
    with torch.no_grad():
        logits = head(feats).masked_fill(~mask, -1e9)
    return logits.argmax(dim=-1).cpu().numpy()


def _songs(sample: RealSample) -> tuple[str, str]:
    """Hashes de las canciones A y B del par (están al principio de la clave)."""
    parts = sample.key.split(":")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Clave de par sin canciones: {sample.key!r}")
    return parts[0], parts[1]


def held_out_picks(
    feats: torch.Tensor,
    samples: list[RealSample],
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estrategia que elige la red en cada par sin haber oído sus canciones.

    Para cada par A -> B se entrena con todos los pares que no tienen ni A ni B
    (dejar fuera solo el par dejaría B -> A o A -> C en el entrenamiento: la red
    ya conocería las canciones). Con unas decenas de pares, hacerlo par a par
    conserva mucho más entrenamiento que repartir canciones en particiones.

    Devuelve `(picked, evaluated)`: `evaluated` es falso en los pares sin ningún
    par de entrenamiento independiente; ahí `picked` vale -1.
    """
    scores = np.stack([s.scores for s in samples])
    songs = [set(_songs(s)) for s in samples]
    picked = np.full(len(samples), -1, dtype=np.int64)
    heads: dict[tuple[int, ...], nn.Linear] = {}
    for i, held in enumerate(songs):
        train = tuple(j for j, other in enumerate(songs) if not held & other)
        if not train:
            continue
        if train not in heads:  # A -> B y B -> A comparten entrenamiento
            idx = np.array(train, dtype=np.int64)
            heads[train] = fit_head(feats[idx], scores[idx], seed=seed)
        picked[i] = _choose(heads[train], feats[i:i + 1], scores[i:i + 1])[0]
    return picked, picked >= 0


def cross_validate(
    feats: torch.Tensor,
    samples: list[RealSample],
    seed: int = 0,
) -> tuple[int, float, float, float]:
    """(pares evaluados, media de red, reglas y mejor estrategia posible) en pares
    cuyas canciones la red no oyó al entrenar. Las medias usan solo los evaluados."""
    return _held_out_scores(samples, *held_out_picks(feats, samples, seed))


def _held_out_scores(
    samples: list[RealSample],
    picked: np.ndarray,
    evaluated: np.ndarray,
) -> tuple[int, float, float, float]:
    n = int(evaluated.sum())
    if n == 0:
        return 0, float("nan"), float("nan"), float("nan")
    scores = np.stack([s.scores for s in samples])[evaluated]
    rule_idx = np.array([s.rule_idx for s in samples])[evaluated]
    rows = np.arange(n)
    return (
        n,
        float(np.mean(scores[rows, picked[evaluated]])),
        float(np.mean(scores[rows, rule_idx])),
        float(np.mean(np.nanmax(scores, axis=1))),
    )


def _rounded(value: float) -> float | None:
    return None if np.isnan(value) else round(value, 4)


def train_on_real(
    service: DJBrainService,
    samples: list[RealSample],
    margin: float = DEFAULT_MARGIN,
    on_progress: Callable[[str], None] | None = None,
) -> RealTrainingReport:
    """Valida con pares no vistos, ajusta la capa final con todos y guarda la red."""
    if len(samples) < MIN_TRAINING_PAIRS:
        raise ValueError(
            f"Hacen falta al menos {MIN_TRAINING_PAIRS} pares medidos; hay {len(samples)}."
        )
    if not service.is_trained:
        if on_progress:
            on_progress("Preentrenando el cuerpo de la red con las reglas...")
        service.train_curriculum()

    feats = _features(service, samples)
    picked, evaluated = held_out_picks(feats, samples)
    n_eval, net, rules, oracle = _held_out_scores(samples, picked, evaluated)
    validated = bool(n_eval >= MIN_VALIDATION_PAIRS and net > rules + margin)

    # La capa de estrategia no influye en los parámetros: se comparan antes de
    # cambiarla, con las elecciones de la red en pares no vistos.
    p_pairs, p_net, p_default = compare_params(service, samples, picked)
    params_validated = bool(
        p_pairs >= MIN_VALIDATION_PAIRS
        and p_net is not None
        and p_default is not None
        and p_net > p_default + margin
    )

    scores = np.stack([s.scores for s in samples])
    head = fit_head(feats, scores)
    service.begin_weights_change()  # hasta guardar, el informe anterior no vale
    with torch.no_grad():
        service.model.strategy_head.weight.copy_(head.weight)
        service.model.strategy_head.bias.copy_(head.bias)

    report = RealTrainingReport(
        pairs=len(samples),
        evaluated_pairs=n_eval,
        net_score=_rounded(net),
        rules_score=_rounded(rules),
        oracle_score=_rounded(oracle),
        validated=validated,
        weights_path=str(service.weights_path),
        params_pairs=p_pairs,
        params_score=None if p_net is None else round(p_net, 4),
        default_params_score=None if p_default is None else round(p_default, 4),
        params_validated=params_validated,
    )
    service.save_real_training(asdict(report))
    return report
