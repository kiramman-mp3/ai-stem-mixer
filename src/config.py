"""Configuración centralizada y constantes DSP para AI Stem-Mixer."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DEFAULT_DB_PATH: Path = DATA_DIR / "library.db"
DEFAULT_STEMS_CACHE_DIR: Path = DATA_DIR / "stems_cache"

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".mp3", ".flac", ".wav"})

# Parámetros de análisis DSP
ANALYSIS_SAMPLE_RATE: int = 22050
# Sube cuando cambia el análisis guardado de cada pista; `scan` actualiza las
# pistas con una versión anterior. 2: inicio de compás estimado (no el primer beat).
# 3: tonalidad con el perfil `KEY_PROFILE` sobre la parte armónica (HPSS), por tramos.
ANALYSIS_VERSION: int = 3
# Perfil de tonalidad (ver `key_detection.PROFILES`). Elegido con
# `scripts/evaluate_keys.py`: en GiantSteps+ (476 pistas), votando en tramos de 15 s
# sobre la parte armónica, da 0,682 MIREX frente a 0,621 de krumhansl sobre la
# mezcla entera, y en la referencia de la biblioteca acierta 8 de 9 (antes 7).
KEY_PROFILE: str = "edma"
MIN_BPM: float = 70.0
MAX_BPM: float = 165.0
BEATS_PER_BAR: int = 4
# Diferencia máxima de tempo que se corrige con time-stretch (6%, como pide la guía).
BEATMATCH_TOLERANCE: float = 0.06
# Techo del limitador del bus master.
MASTER_CEILING_DB: float = -1.0

# Longitud de las transiciones largas (bass_swap, stem_swap, acapella_out, filter_sweep).
# La guía pide 16 compases con el intercambio de bajo en el golpe del compás 17.
ALLOWED_TRANSITION_BARS: tuple[int, ...] = (4, 8, 16, 32)
DEFAULT_TRANSITION_BARS: int = 16
# drum_roll_cut corta melodía y bajo de A y deja un loop de batería de 4 compases
# (el último con redoble) antes de lanzar B de golpe.
DRUM_ROLL_CUT_BARS: int = 4
DEFAULT_INTRO_BARS: int = 16
MAX_INTRO_BARS: int = 32
DEFAULT_OUTRO_BARS: int = 16
MAX_OUTRO_BARS: int = 32

# Parámetros de separación de stems
DEFAULT_DEMUCS_MODEL: str = "htdemucs"
AVAILABLE_DEMUCS_MODELS: tuple[str, ...] = ("htdemucs", "htdemucs_ft")
STEM_NAMES: tuple[str, ...] = ("vocals", "drums", "bass", "other")
STEM_TARGET_PEAK_DB: float = -1.0
