"""Módulo 5: Interfaz de Línea de Comandos (CLI) y Exportación Maestra."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Sequence

from src.analyzer import AudioAnalyzer, normalize_bpm, refine_bpm_from_beats
from src.config import (
    ALLOWED_TRANSITION_BARS,
    ANALYSIS_VERSION,
    DEFAULT_DB_PATH,
    DEFAULT_DEMUCS_MODEL,
    DEFAULT_STEMS_CACHE_DIR,
    DEFAULT_TRANSITION_BARS,
    DRUM_ROLL_CUT_BARS,
    MAX_BPM,
    MIN_BPM,
)
from src.db import DatabaseManager, TrackMetadata
from src.housekeeping import find_cleanup_targets, remove_targets
from src.key_detection import normalize_key_input
from src.dsp import TimeStretchUnavailableError
from src.mixer import MixRenderResult, StemMixer
from src.quality import QUALITY_METRICS_VERSION
from src.separator import StemSeparator, stems_exist_on_disk
from src.sequencer import PlaylistSequencer


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI con los subcomandos `scan`, `build-mix` y `status`."""
    parser = argparse.ArgumentParser(
        prog="ai-stem-mixer",
        description="AI Stem-Mixer: DJ automático local por separación de stems y mezcla armónica.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Ruta a la base de datos SQLite (por defecto: {DEFAULT_DB_PATH}).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_STEMS_CACHE_DIR,
        help=f"Directorio de caché para stems (por defecto: {DEFAULT_STEMS_CACHE_DIR}).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    scan_cmd = subparsers.add_parser(
        "scan",
        help="Escanea una carpeta de música, extrae metadatos y separa stems.",
    )
    scan_cmd.add_argument("folder", type=Path, help="Carpeta local con archivos MP3/FLAC/WAV.")
    scan_cmd.add_argument(
        "--force",
        action="store_true",
        help="Reprocesa pistas aunque ya existan en SQLite o caché.",
    )
    scan_cmd.add_argument(
        "--skip-stems",
        action="store_true",
        help="Solo analiza metadatos musicales sin ejecutar Demucs.",
    )
    scan_cmd.add_argument(
        "--model",
        default=DEFAULT_DEMUCS_MODEL,
        help=f"Modelo Demucs a utilizar (por defecto: {DEFAULT_DEMUCS_MODEL}).",
    )
    scan_cmd.add_argument(
        "--device",
        default=None,
        choices=["cuda", "mps", "cpu", "openvino-gpu", "openvino-cpu"],
        help=(
            "Dispositivo de cómputo para Demucs (por defecto: autodetección). "
            "openvino-gpu usa la GPU integrada Intel Arc."
        ),
    )

    mix_cmd = subparsers.add_parser(
        "build-mix",
        help="Ordena la playlist por Camelot/BPM y exporta el set maestro WAV/FLAC.",
    )
    mix_cmd.add_argument("output", type=Path, help="Ruta de salida (.wav o .flac).")
    mix_cmd.add_argument(
        "--start-track-id",
        type=int,
        default=None,
        help="ID opcional de la pista inicial del set.",
    )
    mix_cmd.add_argument(
        "--transition-bars",
        type=int,
        choices=ALLOWED_TRANSITION_BARS,
        default=DEFAULT_TRANSITION_BARS,
        help=(
            "Compases de las transiciones largas (por defecto "
            f"{DEFAULT_TRANSITION_BARS}). drum_roll_cut siempre dura {DRUM_ROLL_CUT_BARS}."
        ),
    )
    mix_cmd.add_argument(
        "--brain-decides",
        action="store_true",
        help=(
            "Deja elegir la estrategia a DeepDJTransitionNet. Solo tiene efecto si "
            "`train-brain` la validó; si no, deciden las reglas."
        ),
    )
    mix_cmd.add_argument(
        "--quality-report",
        type=Path,
        default=None,
        help="Guarda en este JSON las métricas de calidad de cada transición.",
    )

    train_cmd = subparsers.add_parser(
        "train-brain",
        help=(
            "Mide transiciones reales de la biblioteca y ajusta DeepDJTransitionNet; "
            "solo la valida si elige mejor que las reglas en pares no vistos."
        ),
    )
    train_cmd.add_argument(
        "--pairs", type=int, default=40, help="Pares de canciones a medir (por defecto 40)."
    )
    train_cmd.add_argument(
        "--transition-bars",
        type=int,
        choices=ALLOWED_TRANSITION_BARS,
        default=DEFAULT_TRANSITION_BARS,
        help=f"Compases de las transiciones medidas (por defecto {DEFAULT_TRANSITION_BARS}).",
    )

    rb_cmd = subparsers.add_parser(
        "export-rekordbox",
        help="Exporta BPM, rejilla, tonalidad, Hot Cues y la playlist ordenada a Rekordbox XML.",
    )
    rb_cmd.add_argument("output", type=Path, help="Ruta del archivo .xml de salida.")

    serato_cmd = subparsers.add_parser(
        "export-serato",
        help="Copia las pistas a una carpeta y escribe en las copias los cues y la rejilla "
        "de Serato (los originales no se tocan).",
    )
    serato_cmd.add_argument("output_dir", type=Path, help="Carpeta nueva para las copias.")

    clean_cmd = subparsers.add_parser(
        "clean",
        help="Borra previsualizaciones y stems huérfanos (todo se puede regenerar).",
    )
    clean_cmd.add_argument(
        "--dry-run",
        action="store_true",
        help="Solo lista lo que se borraría.",
    )

    subparsers.add_parser(
        "refine-bpm",
        help=(
            "Recalcula el BPM exacto de las pistas ya analizadas a partir de su rejilla "
            "de beats guardada (sin volver a analizar el audio)."
        ),
    )
    set_bpm_cmd = subparsers.add_parser(
        "set-bpm",
        help="Vuelve a analizar una pista partiendo del BPM indicado (corrige errores 3:2 o 2:1).",
    )
    set_bpm_cmd.add_argument("track", help="Parte del nombre del archivo; debe ser única.")
    set_bpm_cmd.add_argument("bpm", type=float, help="Tempo real aproximado de la pista.")

    set_key_cmd = subparsers.add_parser(
        "set-key",
        help="Fija a mano la tonalidad de una pista (Camelot como 8A o nombre como 'A minor').",
    )
    set_key_cmd.add_argument("track", help="Parte del nombre del archivo; debe ser única.")
    set_key_cmd.add_argument(
        "key", nargs="?", help="Código Camelot (8A, 11B) o tonalidad (A minor, F#m)."
    )
    set_key_cmd.add_argument(
        "--auto",
        action="store_true",
        help="Vuelve a la tonalidad estimada; la próxima actualización del análisis la recalcula.",
    )

    subparsers.add_parser(
        "upgrade-analysis",
        help=(
            "Actualiza las pistas analizadas con una versión anterior (inicio de compás, "
            "frases y tonalidad estimada); conserva BPM, rejilla de beats, tonalidades "
            "manuales y stems."
        ),
    )
    subparsers.add_parser(
        "status",
        help="Muestra el estado de la biblioteca indexada y los stems cacheados.",
    )
    subparsers.add_parser(
        "gui",
        help="Abre la interfaz gráfica de estudio DJ con portadas y monitor neuronal.",
    )

    return parser


def handle_scan(args: argparse.Namespace, db: DatabaseManager) -> int:
    """Ejecuta el comando `scan <carpeta>`."""
    analyzer = AudioAnalyzer(db)
    print(f"[scan] Analizando carpeta: {args.folder}")
    scan_summary = analyzer.scan_directory(
        args.folder,
        force=args.force,
        on_progress=lambda p, state: print(f"  - {p.name}: {state}"),
    )
    print(
        f"[scan] Análisis completado: total={scan_summary.total_files}, "
        f"nuevas={scan_summary.analyzed}, actualizadas={scan_summary.upgraded}, "
        f"cacheadas={scan_summary.skipped_cached}, errores={scan_summary.failed}"
    )

    if not args.skip_stems:
        separator = StemSeparator(
            db=db,
            cache_dir=args.cache_dir,
            model_name=args.model,
            device=args.device,
        )
        print(f"[scan] Separando stems ({separator.model_name} en {separator.device})...")
        sep_summary = separator.process_pending_tracks(
            force=args.force,
            on_progress=lambda t, state: print(f"  - {t.file_name}: {state}"),
        )
        print(
            f"[scan] Stems completados: total={sep_summary.total_tracks}, "
            f"separadas={sep_summary.separated}, cacheadas={sep_summary.skipped_cached}, "
            f"errores={sep_summary.failed}"
        )
        if sep_summary.failed > 0:
            return 1

    return 1 if scan_summary.failed > 0 else 0


def handle_build_mix(args: argparse.Namespace, db: DatabaseManager) -> int:
    """Ejecuta el comando `build-mix <output.wav>`."""
    output_path: Path = args.output
    if output_path.suffix.lower() not in {".wav", ".flac"}:
        print(
            f"Error: formato de salida no soportado '{output_path.suffix}'. Usa .wav o .flac.",
            file=sys.stderr,
        )
        return 1

    tracks = db.list_tracks()
    if not tracks:
        print("Error: no hay pistas indexadas. Ejecuta primero `scan <carpeta>`.", file=sys.stderr)
        return 1

    ready_tracks = [
        t for t in tracks if stems_exist_on_disk(db.get_stems_by_hash(t.file_hash))
    ]
    if not ready_tracks:
        print(
            "Error: ninguna pista tiene stems separados en caché. Ejecuta `scan` sin --skip-stems.",
            file=sys.stderr,
        )
        return 1

    start_id = args.start_track_id
    if start_id is not None and all(t.id != start_id for t in ready_tracks):
        known = any(t.id == start_id for t in tracks)
        reason = (
            "aún no tiene stems separados; ejecuta `scan` sin --skip-stems"
            if known
            else "no existe; mira los ID con `status`"
        )
        print(f"Error: la pista inicial con ID {start_id} {reason}.", file=sys.stderr)
        return 1

    sequencer = PlaylistSequencer()
    plan = sequencer.sequence(ready_tracks, start_track_id=start_id)

    print(f"[build-mix] Secuencia calculada ({len(plan)} pistas):")
    for step in plan:
        t = step.track
        print(f"  {step.position + 1}. {t.file_name} | {t.bpm:.1f} BPM | {t.camelot_code}")

    brain = None
    if args.brain_decides:
        from src.dj_brain import DJBrainService

        brain = DJBrainService()
    mixer = StemMixer(
        db,
        brain=brain,
        transition_bars=args.transition_bars,
        brain_decides=args.brain_decides,
    )
    result = mixer.render_mix(
        plan,
        output_path,
        on_progress=lambda msg: print(f"  -> {msg}"),
    )
    print(
        f"[build-mix] Set exportado en {result.output_path} "
        f"({result.duration_sec:.2f}s @ {result.sample_rate} Hz)"
    )
    print_quality_summary(result)
    if args.quality_report is not None:
        write_quality_report(result, args.quality_report)
        print(f"[calidad] Informe guardado en {args.quality_report}")
    return 0


def print_quality_summary(result: MixRenderResult) -> None:
    """Imprime una línea de métricas por transición y los avisos encontrados."""
    measured = [d for d in result.transitions if d.quality is not None]
    if not measured:
        return
    print("[calidad] Pico pre-limitador | salto borde | bajón | graves extra | desfase beats")
    for dec in measured:
        q = dec.quality
        assert q is not None
        offset = "-" if q.beat_offset_ms is None else f"{q.beat_offset_ms:.0f} ms"
        mark = "OK " if q.ok else "!! "
        print(
            f"  {mark}{dec.from_track} -> {dec.to_track} [{dec.strategy.value}, "
            f"{dec.transition_bars} compases]: {q.peak_dbfs:+.1f} dBFS | "
            f"{q.edge_jump_db:.1f} dB | {q.level_dip_db:.1f} dB | "
            f"{q.bass_excess_db:+.1f} dB | {offset}"
        )
    warnings = result.quality_warnings
    if warnings:
        print(f"[calidad] {len(warnings)} aviso(s):")
        for w in warnings:
            print(f"  - {w}")
    else:
        print("[calidad] Sin avisos.")


def write_quality_report(result: MixRenderResult, path: Path) -> None:
    """Guarda las métricas del render en JSON para comparar versiones del motor."""
    report = {
        "output": str(result.output_path),
        "quality_metrics_version": QUALITY_METRICS_VERSION,
        "duration_sec": result.duration_sec,
        "master_peak_dbfs": result.master_peak_dbfs,
        "transitions": [
            {
                "from": d.from_track,
                "to": d.to_track,
                "strategy": d.strategy.value,
                "transition_bars": d.transition_bars,
                "stretch_rate": d.stretch_rate,
                "quality": None if d.quality is None else d.quality.as_dict(),
            }
            for d in result.transitions
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def handle_train_brain(args: argparse.Namespace, db: DatabaseManager) -> int:
    """Ejecuta `train-brain`: mide pares reales, valida y guarda la red."""
    from src.brain_training import (
        MIN_TRAINING_PAIRS,
        choose_pairs,
        collect_samples,
        outdated_message,
        outdated_tracks,
        train_on_real,
    )
    from src.dj_brain import DJBrainService

    tracks = [t for t in db.list_tracks() if stems_exist_on_disk(db.get_stems_by_hash(t.file_hash))]
    if len(tracks) < 2:
        print("Error: hacen falta al menos 2 pistas con stems.", file=sys.stderr)
        return 1
    stale = outdated_tracks(tracks)
    if stale:
        print(f"Error: {outdated_message(len(stale))}", file=sys.stderr)
        return 1
    plan = [step.track for step in PlaylistSequencer().sequence(tracks)]
    pairs = choose_pairs(plan, tracks, args.pairs)
    print(f"[train-brain] Midiendo {len(pairs)} pares ({args.transition_bars} compases)...")
    mixer = StemMixer(db, transition_bars=args.transition_bars)
    cache = Path(args.db).resolve().parent / "brain_dataset.npz"
    service = DJBrainService()
    samples = collect_samples(
        mixer, pairs, cache, on_progress=lambda m: print(f"  {m}"), brain=service
    )
    if len(samples) < MIN_TRAINING_PAIRS:
        print(
            f"Error: solo se midieron {len(samples)} pares; hacen falta {MIN_TRAINING_PAIRS}.",
            file=sys.stderr,
        )
        return 1
    report = train_on_real(service, samples, on_progress=print)
    print(f"[train-brain] {report.summary}")
    print(f"[train-brain] Pesos e informe en {service.weights_path} y {service.metadata_path}")
    return 0


def handle_export_rekordbox(args: argparse.Namespace, db: DatabaseManager) -> int:
    """Ejecuta `export-rekordbox <salida.xml>`."""
    from src.rekordbox import write_rekordbox_xml

    tracks = db.list_tracks()
    if not tracks:
        print("Error: no hay pistas indexadas. Ejecuta primero `scan <carpeta>`.", file=sys.stderr)
        return 1
    plan = [step.track for step in PlaylistSequencer().sequence(tracks)]
    write_rekordbox_xml(args.output, tracks, plan)
    print(
        f"[export-rekordbox] {len(tracks)} pistas exportadas a {args.output}. "
        "En Rekordbox: Preferencias > Avanzado > Base de datos > rekordbox xml."
    )
    return 0


def handle_export_serato(args: argparse.Namespace, db: DatabaseManager) -> int:
    """Ejecuta `export-serato <carpeta>`: copias etiquetadas en el orden del set."""
    from src.serato import export_serato_copies

    tracks = db.list_tracks()
    if not tracks:
        print("Error: no hay pistas indexadas. Ejecuta primero `scan <carpeta>`.", file=sys.stderr)
        return 1
    plan = [step.track for step in PlaylistSequencer().sequence(tracks)]
    written, warnings = export_serato_copies(plan, args.output_dir, on_progress=print)
    for warning in warnings:
        print(f"  ! {warning}")
    print(
        f"[export-serato] {len(written)} copias etiquetadas en {args.output_dir}. "
        "Arrastra la carpeta a Serato; ordena por nombre para seguir el set."
    )
    return 0 if written else 1


def handle_clean(args: argparse.Namespace, db: DatabaseManager) -> int:
    """Ejecuta `clean`: libera espacio borrando archivos regenerables."""
    targets = find_cleanup_targets(db, Path(args.db).resolve().parent, Path(args.cache_dir))
    if not targets:
        print("[clean] No hay nada que limpiar.")
        return 0
    total = sum(t.size_bytes for t in targets)
    for t in targets:
        print(f"  - {t.path} ({t.size_bytes / 1e6:.1f} MB): {t.reason}")
    if args.dry_run:
        print(f"[clean] Se liberarían {total / 1e6:.1f} MB (--dry-run: no se borró nada).")
        return 0
    freed, skipped = remove_targets(targets)
    print(f"[clean] Liberados {freed / 1e6:.1f} MB.")
    for path in skipped:
        print(f"  ! No se pudo borrar {path} (¿está abierto en la GUI?).")
    return 0


def handle_refine_bpm(db: DatabaseManager) -> int:
    """Ejecuta `refine-bpm`: corrige el BPM cuantizado de análisis anteriores."""
    tracks = db.list_tracks()
    changed = 0
    for track in tracks:
        refined = refine_bpm_from_beats(track.beat_grid)
        if refined is None:
            print(f"  = {track.file_name}: rejilla insuficiente, se mantiene {track.bpm:.2f}")
            continue
        new_bpm = normalize_bpm(refined)
        if abs(new_bpm - track.bpm) < 0.01:
            continue
        db.upsert_track(dataclasses.replace(track, bpm=new_bpm))
        changed += 1
        print(f"  ~ {track.file_name}: {track.bpm:.2f} -> {new_bpm:.2f} BPM")
    print(f"[refine-bpm] {changed} de {len(tracks)} pistas actualizadas.")
    return 0


SET_BPM_TOLERANCE = 0.03


def handle_set_bpm(args: argparse.Namespace, db: DatabaseManager) -> int:
    """Ejecuta `set-bpm <pista> <bpm>`: re-analiza la pista con el tempo sugerido.

    Rejilla, downbeats e intro/outro se recalculan juntos porque dependen del
    tempo. La pista conserva su id, así que sus stems en caché siguen valiendo.
    """
    if not MIN_BPM <= args.bpm <= MAX_BPM:
        print(f"Error: el BPM debe estar entre {MIN_BPM:.0f} y {MAX_BPM:.0f}.", file=sys.stderr)
        return 1
    needle = args.track.lower()
    matches = [t for t in db.list_tracks() if needle in t.file_name.lower()]
    if len(matches) != 1:
        names = ", ".join(t.file_name for t in matches[:5]) or "ninguna"
        print(f"Error: '{args.track}' coincide con {len(matches)} pistas ({names}).",
              file=sys.stderr)
        return 1
    track = matches[0]
    updated = AudioAnalyzer(db).analyze_file(track.file_path, force=True, bpm_hint=args.bpm)
    print(f"[set-bpm] {track.file_name}: {track.bpm:.2f} -> {updated.bpm:.2f} BPM "
          f"({len(updated.beat_grid)} beats, Camelot {updated.camelot_code}).")
    if abs(updated.bpm - args.bpm) / args.bpm > SET_BPM_TOLERANCE:
        print(f"  ! El análisis no confirma {args.bpm:.2f} BPM; revisa el valor.")
    return 0


def _find_unique_track(db: DatabaseManager, needle: str) -> TrackMetadata | None:
    """La única pista cuyo nombre contiene `needle`, o None (con el error ya impreso)."""
    matches = [t for t in db.list_tracks() if needle.lower() in t.file_name.lower()]
    if len(matches) != 1:
        names = ", ".join(t.file_name for t in matches[:5]) or "ninguna"
        print(f"Error: '{needle}' coincide con {len(matches)} pistas ({names}).", file=sys.stderr)
        return None
    return matches[0]


def handle_set_key(args: argparse.Namespace, db: DatabaseManager) -> int:
    """Ejecuta `set-key <pista> <tonalidad>`: corrige la tonalidad y la protege.

    Con `--auto` la pista vuelve a contar como estimada; su tonalidad se recalcula
    en la próxima actualización del análisis (`upgrade-analysis` o `scan --force`).
    """
    if not args.auto and not args.key:
        print("Error: indica la tonalidad (por ejemplo 8A) o usa --auto.", file=sys.stderr)
        return 1
    if args.auto and args.key:
        print("Error: usa una tonalidad o --auto, no las dos cosas.", file=sys.stderr)
        return 1
    track = _find_unique_track(db, args.track)
    if track is None:
        return 1
    if args.auto:
        updated = dataclasses.replace(track, key_source="auto", analysis_version=1)
        db.upsert_track(updated)
        print(f"[set-key] {track.file_name}: vuelve a la tonalidad estimada; "
              "ejecuta `upgrade-analysis` para recalcularla.")
        return 0
    try:
        name, camelot = normalize_key_input(args.key)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    db.upsert_track(
        dataclasses.replace(track, key_musical=name, camelot_code=camelot, key_source="manual")
    )
    print(f"[set-key] {track.file_name}: {track.camelot_code} -> {camelot} ({name}), manual.")
    return 0


def handle_upgrade_analysis(db: DatabaseManager) -> int:
    """Ejecuta `upgrade-analysis` sobre toda la biblioteca indexada."""
    done, failed = AudioAnalyzer(db).upgrade_outdated(
        on_progress=lambda p, state: print(f"  - {p.name}: {state}")
    )
    print(f"[upgrade-analysis] {done} pistas actualizadas, {failed} con error.")
    return 1 if failed else 0


def handle_status(db: DatabaseManager) -> int:
    """Ejecuta el comando `status`."""
    tracks = db.list_tracks()
    print(f"Base de datos: {db.db_path}")
    print(f"Pistas indexadas: {len(tracks)}")
    if not tracks:
        return 0

    cached_count = 0
    print("-" * 78)
    print(f"{'ID':<4} {'Archivo':<32} {'BPM':>7} {'Camelot':>8} {'Dur(s)':>8} {'Stems':>8}")
    print("-" * 78)
    for t in tracks:
        has_stems = stems_exist_on_disk(db.get_stems_by_hash(t.file_hash))
        if has_stems:
            cached_count += 1
        stems_label = "OK" if has_stems else "PEND"
        name = t.file_name[:30] + ".." if len(t.file_name) > 32 else t.file_name
        print(
            f"{t.id or 0:<4} {name:<32} {t.bpm:>7.2f} "
            f"{t.camelot_code:>8} {t.duration_sec:>8.1f} {stems_label:>8}"
        )
    print("-" * 78)
    print(f"Stems listos en caché: {cached_count}/{len(tracks)}")
    stale = sum(t.analysis_version < ANALYSIS_VERSION for t in tracks)
    if stale:
        print(f"Análisis antiguo en {stale} pista(s): ejecuta `upgrade-analysis`.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada principal de la CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    db = DatabaseManager(args.db)

    if args.command == "scan":
        return handle_scan(args, db)
    try:
        if args.command == "build-mix":
            return handle_build_mix(args, db)
        if args.command == "train-brain":
            return handle_train_brain(args, db)
    except TimeStretchUnavailableError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.command == "export-rekordbox":
        return handle_export_rekordbox(args, db)
    if args.command == "export-serato":
        return handle_export_serato(args, db)
    if args.command == "clean":
        return handle_clean(args, db)
    if args.command == "set-bpm":
        return handle_set_bpm(args, db)
    if args.command == "refine-bpm":
        return handle_refine_bpm(db)
    if args.command == "set-key":
        return handle_set_key(args, db)
    if args.command == "upgrade-analysis":
        return handle_upgrade_analysis(db)
    if args.command == "status":
        return handle_status(db)
    if args.command == "gui":
        from src.gui import launch_gui

        launch_gui(db_path=args.db, cache_dir=args.cache_dir)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
