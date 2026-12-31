"""Compara métodos de tonalidad contra referencias anotadas (puntuación MIREX).

Referencias admitidas:

* GiantSteps+ (`python -m scripts.fetch_giantsteps`): audio en `audio/*.mp3` y
  tonalidad en `keys_gs+/*.txt` con el mismo nombre.
* Un CSV `archivo,tonalidad` (por ejemplo `data/key_reference.csv`) con rutas a
  audio local.

Para cada pista se calcula una vez el chroma CQT de la mezcla y de su parte
armónica (HPSS, sin la percusión) y se guarda en caché; después se prueban
todas las combinaciones de perfil, agregación (media global o voto por tramos)
y señal.

    python -m scripts.evaluate_keys --giantsteps data/giantsteps
    python -m scripts.evaluate_keys --csv data/key_reference.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np

from src.config import ANALYSIS_SAMPLE_RATE
from src.key_detection import (
    PROFILES,
    estimate_key,
    estimate_key_segments,
    mirex_score,
    parse_key_name,
    segment_bounds,
)

HOP = 512
SIGNALS = ("full", "harmonic")
AGGREGATIONS = ("global", "segments")


def giantsteps_label(text: str) -> str | None:
    """Tonalidad mayor/menor de una anotación de GiantSteps+, o None si no la hay.

    Las anotaciones pueden llevar el modo ('F minor dorian'): cuenta la tónica y
    si es mayor o menor. Las que dan dos tonalidades ('E major | E minor') o
    ninguna ('A other', 'X') no sirven de referencia y se descartan.
    """
    first = text.strip().splitlines()[0] if text.strip() else ""
    if "|" in first:
        return None
    words = first.split()
    if len(words) < 2 or words[1] not in ("major", "minor"):
        return None
    label = f"{words[0]} {words[1]}"
    try:
        parse_key_name(label)
    except ValueError:
        return None
    return label


def load_giantsteps(root: Path) -> list[tuple[Path, str]]:
    items = []
    for key_file in sorted((root / "keys_gs+").glob("*.txt")):
        audio = root / "audio" / (key_file.stem + ".mp3")
        label = giantsteps_label(key_file.read_text(encoding="utf-8", errors="replace"))
        if audio.is_file() and label is not None:
            items.append((audio, label))
    return items


def load_csv(path: Path) -> list[tuple[Path, str]]:
    """Filas (ruta, tonalidad); se saltan la cabecera y las tonalidades que no se entienden."""
    items = []
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if len(row) < 2:
                continue
            try:
                parse_key_name(row[1])
            except ValueError:
                continue
            items.append((Path(row[0]), row[1]))
    return items


def chroma_features(audio: Path, cache_dir: Path) -> dict[str, np.ndarray]:
    """Chroma CQT (12, tramas) de la mezcla y de su parte armónica, con caché."""
    import hashlib

    # La clave es solo la ruta: si cambian el audio, HOP o ANALYSIS_SAMPLE_RATE,
    # borra la carpeta de caché (data/key_eval_cache/).
    tag = hashlib.sha1(str(audio.resolve()).encode("utf-8")).hexdigest()[:16]
    cached = cache_dir / f"{tag}.npz"
    if cached.is_file():
        with np.load(cached) as data:
            return {k: data[k] for k in SIGNALS}
    import librosa

    y, sr = librosa.load(str(audio), sr=ANALYSIS_SAMPLE_RATE, mono=True)
    harmonic = librosa.effects.harmonic(y)
    feats = {
        "full": librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP),
        "harmonic": librosa.feature.chroma_cqt(y=harmonic, sr=sr, hop_length=HOP),
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cached, **feats)
    return feats


def _features_job(args: tuple[Path, Path]) -> dict[str, np.ndarray] | None:
    audio, cache_dir = args
    try:
        return chroma_features(audio, cache_dir)
    except Exception as exc:  # un archivo roto no debe parar la evaluación
        print(f"  ! {audio.name}: {exc}", file=sys.stderr)
        return None


def evaluate(items: list[tuple[Path, str]], cache_dir: Path, workers: int) -> dict:
    frame_rate = ANALYSIS_SAMPLE_RATE / HOP
    with ProcessPoolExecutor(max_workers=workers) as pool:
        feats = list(pool.map(_features_job, [(a, cache_dir) for a, _ in items], chunksize=4))

    results: dict[str, dict[str, float]] = {}
    for profile, signal, aggregation in itertools.product(PROFILES, SIGNALS, AGGREGATIONS):
        scores = []
        for (_audio, reference), feat in zip(items, feats):
            if feat is None:
                continue
            chroma = feat[signal]
            if aggregation == "global":
                name, _ = estimate_key(chroma.mean(axis=1), profile)
            else:
                bounds = segment_bounds(chroma.shape[1], frame_rate)
                name, _, _ = estimate_key_segments(chroma, bounds, profile)
            scores.append(mirex_score(name, reference))
        arr = np.asarray(scores)
        results[f"{profile}/{signal}/{aggregation}"] = {
            "tracks": int(arr.size),
            "mirex": round(float(arr.mean()), 4) if arr.size else 0.0,
            "exact": round(float(np.mean(arr == 1.0)), 4) if arr.size else 0.0,
        }
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--giantsteps", type=Path, help="Carpeta del dataset GiantSteps+")
    source.add_argument("--csv", type=Path, help="CSV archivo,tonalidad")
    parser.add_argument("--cache", type=Path, default=Path("data/key_eval_cache"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="Solo las N primeras pistas")
    parser.add_argument("--output", type=Path, help="JSON donde guardar los resultados")
    args = parser.parse_args(argv)

    items = load_giantsteps(args.giantsteps) if args.giantsteps else load_csv(args.csv)
    if args.limit:
        items = items[: args.limit]
    print(f"{len(items)} pistas con tonalidad de referencia")
    results = evaluate(items, args.cache, args.workers)
    width = max(len(k) for k in results)
    print(f"{'método':{width}s}  pistas  MIREX   exacta")
    for name, res in sorted(results.items(), key=lambda kv: -kv[1]["mirex"]):
        print(f"{name:{width}s}  {res['tracks']:6d}  {res['mirex']:.4f}  {res['exact']:.4f}")
    if args.output:
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
