"""Entrenamiento de DeepDJTransitionNet con transiciones reales de la biblioteca.

Para cada par de canciones se renderizan las cuatro estrategias largas con las
mismas ventanas (`StemMixer.evaluate_strategies`) y se puntúa cada render con
`TransitionQuality.score`. La red aprende a preferir la estrategia que mejor
puntúa en cada par.

Con unas decenas de pares, reentrenar los ~10M parámetros solo memorizaría. Por
eso el cuerpo de la red (preentrenado con las reglas sobre datos sintéticos) se
congela y solo se ajusta la capa final de estrategia sobre sus 256 rasgos. Antes
de guardar, una validación cruzada por pares compara la estrategia que elegiría
la red con la de las reglas en pares que no vio al entrenar. Solo si la red gana
por un margen claro se marca como validada y `StemMixer(brain_decides=True)` le
deja decidir.
"""

from __future__ import annotations

import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import BEATMATCH_TOLERANCE
from src.db import TrackMetadata
from src.dj_brain import STRATEGY_ORDER, STRATEGY_TO_IDX, DJBrainService
from src.mixer import StemMixer, is_beatmatchable
from src.quality import QUALITY_METRICS_VERSION
from src.sequencer import SequencedStep, evaluate_transition

logger = logging.getLogger(__name__)

MIN_VALIDATION_PAIRS: int = 10
DEFAULT_MARGIN: float = 0.01


@dataclass(frozen=True, slots=True)
class RealSample:
    """Un par A -> B medido: rasgos de entrada y puntuación de cada estrategia."""

    key: str
    seq: np.ndarray  # (16, 4) energía de stems de A y B
    ctx: np.ndarray  # (20,) contexto musical
    scores: np.ndarray  # (5,) puntuación por estrategia; NaN si no se evaluó
    rule_idx: int  # estrategia que eligen las reglas


@dataclass(frozen=True, slots=True)
class RealTrainingReport:
    """Resultado de validar y ajustar la red con transiciones reales."""

    pairs: int
    folds: int
    net_score: float
    rules_score: float
    oracle_score: float
    validated: bool
    weights_path: str
    quality_metrics_version: int = QUALITY_METRICS_VERSION

    @property
    def summary(self) -> str:
        verdict = "VALIDADA: puede decidir" if self.validated else "no supera a las reglas"
        return (
            f"{self.pairs} pares, validación cruzada {self.folds} particiones | "
            f"red {self.net_score:.3f} vs reglas {self.rules_score:.3f} "
            f"(máximo posible {self.oracle_score:.3f}) | {verdict}"
        )


def pair_key(a: TrackMetadata, b: TrackMetadata, bars: int) -> str:
    """Clave de caché de un par; incluye la versión de las métricas de calidad."""
    return f"{a.file_hash}:{b.file_hash}:{bars}:q{QUALITY_METRICS_VERSION}"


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
    data = np.load(path, allow_pickle=False)
    return {
        str(k): RealSample(str(k), s, c, sc, int(r))
        for k, s, c, sc, r in zip(
            data["keys"], data["seqs"], data["ctxs"], data["scores"], data["rule_idx"]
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
    )


def collect_samples(
    mixer: StemMixer,
    pairs: list[tuple[TrackMetadata, TrackMetadata]],
    cache_path: Path,
    on_progress: Callable[[str], None] | None = None,
) -> list[RealSample]:
    """Mide cada par (o lo lee de la caché) y devuelve las muestras en orden.

    La caché se guarda tras cada par nuevo, así que un entrenamiento
    interrumpido continúa donde se quedó.
    """
    cache = _load_cache(cache_path)
    samples: list[RealSample] = []
    for i, (a, b) in enumerate(pairs, start=1):
        key = pair_key(a, b, mixer.transition_bars)
        if key in cache:
            samples.append(cache[key])
            continue
        step_a = SequencedStep(position=0, track=a)
        step_b = SequencedStep(position=1, track=b, incoming_edge=evaluate_transition(a, b))
        try:
            evaluation = mixer.evaluate_strategies(step_a, step_b)
        except Exception as exc:
            logger.warning("No se pudo medir %s -> %s: %s", a.file_name, b.file_name, exc)
            continue
        if evaluation is None:
            continue
        scores = np.full(len(STRATEGY_ORDER), np.nan, dtype=np.float32)
        for strategy, quality in evaluation.qualities.items():
            scores[STRATEGY_TO_IDX[strategy.value]] = quality.score
        mat_a, mat_b, ctx = evaluation.brain_features
        sample = RealSample(
            key=key,
            seq=np.concatenate([mat_a, mat_b], axis=0).astype(np.float32),
            ctx=ctx.astype(np.float32),
            scores=scores,
            rule_idx=STRATEGY_TO_IDX[evaluation.rule_strategy.value],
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


def cross_validate(
    feats: torch.Tensor,
    samples: list[RealSample],
    folds: int,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Puntuación media de red, reglas y mejor estrategia posible en pares no vistos."""
    scores = np.stack([s.scores for s in samples])
    rule_idx = np.array([s.rule_idx for s in samples])
    n = len(samples)
    order = np.random.default_rng(seed).permutation(n)
    picked = np.zeros(n, dtype=np.int64)
    for k in range(folds):
        test = order[k::folds]
        train = np.setdiff1d(order, test)
        head = fit_head(feats[train], scores[train], seed=seed + k)
        picked[test] = _choose(head, feats[test], scores[test])
    rows = np.arange(n)
    return (
        float(np.mean(scores[rows, picked])),
        float(np.mean(scores[rows, rule_idx])),
        float(np.mean(np.nanmax(scores, axis=1))),
    )


def train_on_real(
    service: DJBrainService,
    samples: list[RealSample],
    folds: int = 5,
    margin: float = DEFAULT_MARGIN,
    on_progress: Callable[[str], None] | None = None,
) -> RealTrainingReport:
    """Valida con pares no vistos, ajusta la capa final con todos y guarda la red."""
    if len(samples) < folds:
        raise ValueError(f"Hacen falta al menos {folds} pares medidos; hay {len(samples)}.")
    if not service.is_trained:
        if on_progress:
            on_progress("Preentrenando el cuerpo de la red con las reglas...")
        service.train_curriculum()

    feats = _features(service, samples)
    net, rules, oracle = cross_validate(feats, samples, folds)
    validated = len(samples) >= MIN_VALIDATION_PAIRS and net > rules + margin

    scores = np.stack([s.scores for s in samples])
    head = fit_head(feats, scores)
    with torch.no_grad():
        service.model.strategy_head.weight.copy_(head.weight)
        service.model.strategy_head.bias.copy_(head.bias)

    report = RealTrainingReport(
        pairs=len(samples),
        folds=folds,
        net_score=round(net, 4),
        rules_score=round(rules, 4),
        oracle_score=round(oracle, 4),
        validated=validated,
        weights_path=str(service.weights_path),
    )
    service.save_real_training(asdict(report))
    return report
