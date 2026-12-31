"""Capa de persistencia SQLite para metadatos musicales y caché de stems."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from src.config import DEFAULT_DB_PATH

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS tracks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_hash TEXT NOT NULL UNIQUE,
    file_path TEXT NOT NULL UNIQUE,
    file_name TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    duration_sec REAL NOT NULL,
    sample_rate INTEGER NOT NULL,
    bpm REAL NOT NULL,
    beat_grid_json TEXT NOT NULL,
    downbeat_grid_json TEXT NOT NULL,
    rms_energy REAL NOT NULL,
    key_musical TEXT NOT NULL,
    camelot_code TEXT NOT NULL,
    intro_start_sec REAL NOT NULL,
    intro_end_sec REAL NOT NULL,
    outro_start_sec REAL NOT NULL,
    outro_end_sec REAL NOT NULL,
    vocal_ratio_intro REAL NOT NULL,
    vocal_ratio_outro REAL NOT NULL,
    phrase_boundaries_json TEXT NOT NULL DEFAULT '[]',
    analysis_version INTEGER NOT NULL DEFAULT 1,
    key_source TEXT NOT NULL DEFAULT 'auto',
    analyzed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stems_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id INTEGER NOT NULL UNIQUE REFERENCES tracks(id) ON DELETE CASCADE,
    file_hash TEXT NOT NULL UNIQUE,
    model_name TEXT NOT NULL,
    cache_dir TEXT NOT NULL,
    vocals_path TEXT NOT NULL,
    drums_path TEXT NOT NULL,
    bass_path TEXT NOT NULL,
    other_path TEXT NOT NULL,
    sample_rate INTEGER NOT NULL,
    normalized_peak_db REAL NOT NULL,
    stem_gains_json TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tracks_camelot ON tracks(camelot_code);
CREATE INDEX IF NOT EXISTS idx_tracks_bpm ON tracks(bpm);
CREATE INDEX IF NOT EXISTS idx_stems_hash ON stems_cache(file_hash);
"""


@dataclass(frozen=True, slots=True)
class TrackMetadata:
    """Metadatos musicales y estructurales extraídos de una pista."""

    file_hash: str
    file_path: str
    file_name: str
    file_size_bytes: int
    duration_sec: float
    sample_rate: int
    bpm: float
    beat_grid: list[float]
    downbeat_grid: list[float]
    rms_energy: float
    key_musical: str
    camelot_code: str
    intro_start_sec: float
    intro_end_sec: float
    outro_start_sec: float
    outro_end_sec: float
    vocal_ratio_intro: float
    vocal_ratio_outro: float
    phrase_boundaries: list[float] = field(default_factory=list)
    analyzed_at: str = ""
    id: int | None = None
    # Versión del análisis con que se calcularon rejilla y estructura (`ANALYSIS_VERSION`).
    analysis_version: int = 1
    # 'auto' (estimada) o 'manual' (`set-key`): una tonalidad manual no se recalcula.
    key_source: str = "auto"

    @property
    def first_downbeat_sec(self) -> float:
        """Primer 1 del compás: el ancla de la rejilla en las exportaciones."""
        if self.downbeat_grid:
            return float(self.downbeat_grid[0])
        return float(self.beat_grid[0]) if self.beat_grid else 0.0


@dataclass(frozen=True, slots=True)
class StemCacheRecord:
    """Registro de stems separados y cacheados en disco para una pista."""

    track_id: int
    file_hash: str
    model_name: str
    cache_dir: str
    vocals_path: str
    drums_path: str
    bass_path: str
    other_path: str
    sample_rate: int
    normalized_peak_db: float
    stem_gains: dict[str, float] | None = None
    created_at: str = ""
    id: int | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_track(row: sqlite3.Row) -> TrackMetadata:
    keys = row.keys()
    phrases_raw = row["phrase_boundaries_json"] if "phrase_boundaries_json" in keys else "[]"
    return TrackMetadata(
        id=row["id"],
        file_hash=row["file_hash"],
        file_path=row["file_path"],
        file_name=row["file_name"],
        file_size_bytes=row["file_size_bytes"],
        duration_sec=row["duration_sec"],
        sample_rate=row["sample_rate"],
        bpm=row["bpm"],
        beat_grid=json.loads(row["beat_grid_json"]),
        downbeat_grid=json.loads(row["downbeat_grid_json"]),
        rms_energy=row["rms_energy"],
        key_musical=row["key_musical"],
        camelot_code=row["camelot_code"],
        intro_start_sec=row["intro_start_sec"],
        intro_end_sec=row["intro_end_sec"],
        outro_start_sec=row["outro_start_sec"],
        outro_end_sec=row["outro_end_sec"],
        vocal_ratio_intro=row["vocal_ratio_intro"],
        vocal_ratio_outro=row["vocal_ratio_outro"],
        phrase_boundaries=json.loads(phrases_raw) if phrases_raw else [],
        analyzed_at=row["analyzed_at"],
        analysis_version=int(row["analysis_version"] or 1) if "analysis_version" in keys else 1,
        key_source=(row["key_source"] or "auto") if "key_source" in keys else "auto",
    )


def _row_to_stem_record(row: sqlite3.Row) -> StemCacheRecord:
    keys = row.keys()
    gains_raw = row["stem_gains_json"] if "stem_gains_json" in keys else None
    return StemCacheRecord(
        id=row["id"],
        track_id=row["track_id"],
        file_hash=row["file_hash"],
        model_name=row["model_name"],
        cache_dir=row["cache_dir"],
        vocals_path=row["vocals_path"],
        drums_path=row["drums_path"],
        bass_path=row["bass_path"],
        other_path=row["other_path"],
        sample_rate=row["sample_rate"],
        normalized_peak_db=row["normalized_peak_db"],
        stem_gains=json.loads(gains_raw) if gains_raw else None,
        created_at=row["created_at"],
    )


class DatabaseManager:
    """Gestiona la conexión y operaciones sobre la base de datos SQLite local."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        """Crea las tablas e índices y migra columnas nuevas de forma segura."""
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            track_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(tracks);").fetchall()
            }
            if "phrase_boundaries_json" not in track_cols:
                conn.execute(
                    "ALTER TABLE tracks "
                    "ADD COLUMN phrase_boundaries_json TEXT NOT NULL DEFAULT '[]';"
                )
            if "analysis_version" not in track_cols:
                conn.execute(
                    "ALTER TABLE tracks ADD COLUMN analysis_version INTEGER NOT NULL DEFAULT 1;"
                )
            if "key_source" not in track_cols:
                conn.execute(
                    "ALTER TABLE tracks ADD COLUMN key_source TEXT NOT NULL DEFAULT 'auto';"
                )
            stem_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(stems_cache);").fetchall()
            }
            if "stem_gains_json" not in stem_cols:
                conn.execute("ALTER TABLE stems_cache ADD COLUMN stem_gains_json TEXT;")

    def upsert_track(self, track: TrackMetadata) -> int:
        """Inserta o actualiza una pista por `file_hash` y retorna su ID."""
        analyzed_at = track.analyzed_at or _utc_now_iso()
        beat_grid_json = json.dumps(track.beat_grid)
        downbeat_grid_json = json.dumps(track.downbeat_grid)
        phrase_boundaries_json = json.dumps(track.phrase_boundaries)

        sql = """
        INSERT INTO tracks (
            file_hash, file_path, file_name, file_size_bytes,
            duration_sec, sample_rate, bpm, beat_grid_json, downbeat_grid_json,
            rms_energy, key_musical, camelot_code,
            intro_start_sec, intro_end_sec, outro_start_sec, outro_end_sec,
            vocal_ratio_intro, vocal_ratio_outro, phrase_boundaries_json,
            analysis_version, key_source, analyzed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(file_hash) DO UPDATE SET
            file_path = excluded.file_path,
            file_name = excluded.file_name,
            file_size_bytes = excluded.file_size_bytes,
            duration_sec = excluded.duration_sec,
            sample_rate = excluded.sample_rate,
            bpm = excluded.bpm,
            beat_grid_json = excluded.beat_grid_json,
            downbeat_grid_json = excluded.downbeat_grid_json,
            rms_energy = excluded.rms_energy,
            key_musical = excluded.key_musical,
            camelot_code = excluded.camelot_code,
            intro_start_sec = excluded.intro_start_sec,
            intro_end_sec = excluded.intro_end_sec,
            outro_start_sec = excluded.outro_start_sec,
            outro_end_sec = excluded.outro_end_sec,
            vocal_ratio_intro = excluded.vocal_ratio_intro,
            vocal_ratio_outro = excluded.vocal_ratio_outro,
            phrase_boundaries_json = excluded.phrase_boundaries_json,
            analysis_version = excluded.analysis_version,
            key_source = excluded.key_source,
            analyzed_at = excluded.analyzed_at;
        """
        params = (
            track.file_hash,
            track.file_path,
            track.file_name,
            track.file_size_bytes,
            track.duration_sec,
            track.sample_rate,
            track.bpm,
            beat_grid_json,
            downbeat_grid_json,
            track.rms_energy,
            track.key_musical,
            track.camelot_code,
            track.intro_start_sec,
            track.intro_end_sec,
            track.outro_start_sec,
            track.outro_end_sec,
            track.vocal_ratio_intro,
            track.vocal_ratio_outro,
            phrase_boundaries_json,
            int(track.analysis_version),
            track.key_source,
            analyzed_at,
        )
        with self.connect() as conn:
            self._reconcile_changed_path(conn, track.file_hash, track.file_path)
            conn.execute(sql, params)
            row = conn.execute(
                "SELECT id FROM tracks WHERE file_hash = ?;",
                (track.file_hash,),
            ).fetchone()
            assert row is not None
            return int(row["id"])

    @staticmethod
    def _reconcile_changed_path(conn: sqlite3.Connection, file_hash: str, file_path: str) -> None:
        """Prepara la fila de `file_path` cuando su archivo cambió de contenido.

        Editar las etiquetas de una canción cambia su hash pero no su ruta. Sin
        esto, el upsert por hash intentaría insertar una fila nueva con una ruta
        que ya existe y fallaría con `IntegrityError`.

        * Si ningún otro registro tiene el hash nuevo, la fila conserva su id y
          adopta el hash nuevo.
        * Si otro registro ya tiene ese hash (el archivo quedó idéntico a otra
          pista), la fila de la ruta sobra y se borra.

        Los stems de la fila de la ruta eran del contenido anterior, así que su
        registro se borra (en el primer caso, para volver a separar). Los stems
        del otro registro ya corresponden al hash nuevo y se conservan. Las
        carpetas en disco que quedan huérfanas las recoge `clean`.
        """
        stale = conn.execute(
            "SELECT id, file_hash FROM tracks WHERE file_path = ?;", (file_path,)
        ).fetchone()
        if stale is None or stale["file_hash"] == file_hash:
            return
        conn.execute("DELETE FROM stems_cache WHERE track_id = ?;", (stale["id"],))
        owner = conn.execute(
            "SELECT id FROM tracks WHERE file_hash = ?;", (file_hash,)
        ).fetchone()
        if owner is None:
            conn.execute(
                "UPDATE tracks SET file_hash = ? WHERE id = ?;", (file_hash, stale["id"])
            )
        else:
            conn.execute("DELETE FROM tracks WHERE id = ?;", (stale["id"],))

    def get_track_by_hash(self, file_hash: str) -> TrackMetadata | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM tracks WHERE file_hash = ?;",
                (file_hash,),
            ).fetchone()
        return _row_to_track(row) if row is not None else None

    def get_track_by_path(self, file_path: str) -> TrackMetadata | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM tracks WHERE file_path = ?;",
                (file_path,),
            ).fetchone()
        return _row_to_track(row) if row is not None else None

    def list_tracks(self) -> list[TrackMetadata]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM tracks ORDER BY id ASC;").fetchall()
        return [_row_to_track(row) for row in rows]

    def upsert_stems_cache(self, record: StemCacheRecord) -> int:
        """Inserta o actualiza el registro de stems cacheados para una pista.

        Un registro nuevo describe stems recién escritos, así que sus ganancias
        sustituyen a las guardadas (normalmente `None`, para recalcularlas): las
        anteriores se ajustaron a otros stems.
        """
        created_at = record.created_at or _utc_now_iso()
        stem_gains_json = (
            json.dumps(record.stem_gains) if record.stem_gains is not None else None
        )
        sql = """
        INSERT INTO stems_cache (
            track_id, file_hash, model_name, cache_dir,
            vocals_path, drums_path, bass_path, other_path,
            sample_rate, normalized_peak_db, stem_gains_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(file_hash) DO UPDATE SET
            track_id = excluded.track_id,
            model_name = excluded.model_name,
            cache_dir = excluded.cache_dir,
            vocals_path = excluded.vocals_path,
            drums_path = excluded.drums_path,
            bass_path = excluded.bass_path,
            other_path = excluded.other_path,
            sample_rate = excluded.sample_rate,
            normalized_peak_db = excluded.normalized_peak_db,
            stem_gains_json = excluded.stem_gains_json,
            created_at = excluded.created_at;
        """
        params = (
            record.track_id,
            record.file_hash,
            record.model_name,
            record.cache_dir,
            record.vocals_path,
            record.drums_path,
            record.bass_path,
            record.other_path,
            record.sample_rate,
            record.normalized_peak_db,
            stem_gains_json,
            created_at,
        )
        with self.connect() as conn:
            conn.execute(sql, params)
            row = conn.execute(
                "SELECT id FROM stems_cache WHERE file_hash = ?;",
                (record.file_hash,),
            ).fetchone()
            assert row is not None
            return int(row["id"])

    def update_stem_gains(self, file_hash: str, gains: dict[str, float]) -> None:
        """Guarda en caché las ganancias calibradas por stem para evitar recalcularlas."""
        with self.connect() as conn:
            conn.execute(
                "UPDATE stems_cache SET stem_gains_json = ? WHERE file_hash = ?;",
                (json.dumps(gains), file_hash),
            )

    def get_stems_by_hash(self, file_hash: str) -> StemCacheRecord | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM stems_cache WHERE file_hash = ?;",
                (file_hash,),
            ).fetchone()
        return _row_to_stem_record(row) if row is not None else None

    def list_tracks_without_stems(self, model_name: str | None = None) -> list[TrackMetadata]:
        """Retorna las pistas analizadas que aún no tienen stems cacheados."""
        with self.connect() as conn:
            if model_name is None:
                rows = conn.execute(
                    """
                    SELECT t.* FROM tracks t
                    LEFT JOIN stems_cache s ON t.id = s.track_id
                    WHERE s.id IS NULL
                    ORDER BY t.id ASC;
                    """
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT t.* FROM tracks t
                    LEFT JOIN stems_cache s
                        ON t.id = s.track_id AND s.model_name = ?
                    WHERE s.id IS NULL
                    ORDER BY t.id ASC;
                    """,
                    (model_name,),
                ).fetchall()
        return [_row_to_track(row) for row in rows]
