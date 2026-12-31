"""Mide las transiciones de la biblioteca local y guarda las métricas en JSON.

Sirve de referencia "antes y después" para los cambios del motor: siempre mide
los mismos pares (los consecutivos del plan y luego otros al azar con semilla
fija) y renderiza en cada uno las cuatro estrategias largas.

    python -m scripts.measure_library data/medicion.json --pairs 30
    python -m scripts.measure_library data/despues.json --compare data/antes.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.brain_training import choose_pairs
from src.config import DEFAULT_DB_PATH, DEFAULT_TRANSITION_BARS
from src.db import DatabaseManager
from src.mixer import LONG_STRATEGIES, StemMixer
from src.quality import QUALITY_METRICS_VERSION
from src.separator import stems_exist_on_disk
from src.sequencer import PlaylistSequencer, SequencedStep, evaluate_transition

METRICS = (
    "peak_dbfs",
    "limited_ratio",
    "mean_level_diff_db",
    "edge_jump_db",
    "level_dip_db",
    "bass_excess_db",
    "beat_offset_ms",
)


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "desconocido"


def measure(db: DatabaseManager, max_pairs: int, bars: int) -> dict[str, Any]:
    tracks = [t for t in db.list_tracks() if stems_exist_on_disk(db.get_stems_by_hash(t.file_hash))]
    plan = [s.track for s in PlaylistSequencer().sequence(tracks)]
    pairs = choose_pairs(plan, tracks, max_pairs=max_pairs)
    mixer = StemMixer(db, transition_bars=bars)

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for i, (a, b) in enumerate(pairs, start=1):
        step_a = SequencedStep(position=0, track=a)
        step_b = SequencedStep(position=1, track=b, incoming_edge=evaluate_transition(a, b))
        t0 = time.perf_counter()
        evaluation = mixer.evaluate_strategies(step_a, step_b)
        if evaluation is None:
            continue
        qualities = {s.value: q.as_dict() for s, q in evaluation.qualities.items()}
        rule = evaluation.rule_strategy.value
        best = max(qualities, key=lambda name: qualities[name]["score"])
        rows.append({
            "from": a.file_name,
            "to": b.file_name,
            "rule_strategy": rule,
            "best_strategy": best,
            "seconds": round(time.perf_counter() - t0, 2),
            "strategies": qualities,
        })
        print(
            f"[{i}/{len(pairs)}] {a.file_name} -> {b.file_name}: reglas {rule} "
            f"({qualities[rule]['score']:.3f}), mejor {best} ({qualities[best]['score']:.3f})",
            flush=True,
        )

    return {
        "meta": {
            "commit": _git_commit(),
            "quality_metrics_version": QUALITY_METRICS_VERSION,
            "transition_bars": bars,
            "pairs_requested": max_pairs,
            "seconds": round(time.perf_counter() - started, 1),
        },
        "summary": summarize(rows),
        "pairs": rows,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Medias de puntuación (reglas, mejor estrategia) y de cada métrica con las reglas."""
    if not rows:
        return {"pairs": 0}
    rule_q = [r["strategies"][r["rule_strategy"]] for r in rows]
    best_q = [r["strategies"][r["best_strategy"]] for r in rows]
    summary: dict[str, Any] = {
        "pairs": len(rows),
        "rules_score": round(float(np.mean([q["score"] for q in rule_q])), 4),
        "best_score": round(float(np.mean([q["score"] for q in best_q])), 4),
        "rules_warnings": int(sum(len(q["warnings"]) for q in rule_q)),
        "best_warnings": int(sum(len(q["warnings"]) for q in best_q)),
    }
    for metric in METRICS:
        values = [q[metric] for q in rule_q if q.get(metric) is not None]
        if values:
            summary[f"rules_mean_{metric}"] = round(float(np.mean(values)), 3)
    for strategy in LONG_STRATEGIES:
        scores = [r["strategies"][strategy.value]["score"] for r in rows
                  if strategy.value in r["strategies"]]
        if scores:
            summary[f"score_{strategy.value}"] = round(float(np.mean(scores)), 4)
    return summary


def print_comparison(before: dict[str, Any], after: dict[str, Any]) -> None:
    old, new = before.get("summary", {}), after.get("summary", {})
    print(f"{'métrica':34s} {'antes':>10s} {'después':>10s}")
    for key in sorted(set(old) | set(new)):
        a, b = old.get(key), new.get(key)
        print(f"{key:34s} {str(a):>10s} {str(b):>10s}")
    if before.get("meta", {}).get("quality_metrics_version") != after.get("meta", {}).get(
        "quality_metrics_version"
    ):
        print("Aviso: métricas de versiones distintas; las puntuaciones no son comparables.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="JSON donde guardar la medición")
    parser.add_argument("--pairs", type=int, default=30, help="Pares a medir (por defecto 30)")
    parser.add_argument("--bars", type=int, default=DEFAULT_TRANSITION_BARS)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--compare", type=Path, help="JSON de una medición anterior")
    args = parser.parse_args(argv)

    result = measure(DatabaseManager(args.db), args.pairs, args.bars)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Medición guardada en {args.output}")
    if args.compare is not None:
        print_comparison(json.loads(args.compare.read_text(encoding="utf-8")), result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
