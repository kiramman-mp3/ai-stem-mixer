"""Interfaz gráfica (GUI) para AI Stem-Mixer con waveform, controles DJ y monitor neuronal."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np
from PIL import ImageTk

from src.analyzer import AudioAnalyzer
from src.artwork import load_cover_image
from src.config import (
    ALLOWED_TRANSITION_BARS,
    AVAILABLE_DEMUCS_MODELS,
    DATA_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_DEMUCS_MODEL,
    DEFAULT_STEMS_CACHE_DIR,
    DEFAULT_TRANSITION_BARS,
)
from src.db import DatabaseManager, TrackMetadata
from src.dj_brain import DJBrainService, verify_neural_networks
from src.mixer import MixRenderResult, StemMixer, TimelineSegment, TransitionStrategy
from src.nn_monitor import NeuralNetworkMonitorWindow
from src.player import RealtimeAudioPlayer, compute_waveform_peaks
from src.separator import StemSeparator, select_compute_device, stems_exist_on_disk
from src.sequencer import PlaylistSequencer, SequencedStep, evaluate_transition

BG_DARK = "#0f1117"
BG_CARD = "#171b24"
BG_ELEVATED = "#1f2533"
FG_PRIMARY = "#f1f5f9"
FG_MUTED = "#94a3b8"
ACCENT_A = "#38bdf8"
ACCENT_B = "#f472b6"
ACCENT_NN = "#22c55e"
ACCENT_WARN = "#f59e0b"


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


class StemMixerGUI:
    """Ventana principal de AI Stem-Mixer."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        cache_dir: Path | str = DEFAULT_STEMS_CACHE_DIR,
    ) -> None:
        self.db = DatabaseManager(db_path)
        self.cache_dir = Path(cache_dir)
        self.model_name = DEFAULT_DEMUCS_MODEL
        self._brain = DJBrainService()

        self.root = tk.Tk()
        self.root.title("AI Stem-Mixer — Studio DJ Automático")
        self.root.geometry("1220x820")
        self.root.minsize(1020, 720)
        self.root.configure(bg=BG_DARK)

        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._cover_cache: dict[str, ImageTk.PhotoImage] = {}
        self._plan: list[SequencedStep] = []
        self._strategy_overrides: dict[tuple[str, str], TransitionStrategy] = {}
        self._mix_result: MixRenderResult | None = None
        self._waveform_peaks: list[float] = []
        self._player = RealtimeAudioPlayer()
        self._is_scrubbing = False
        self._busy = False
        self._nn_window: NeuralNetworkMonitorWindow | None = None
        self._last_vu_tick = 0
        self._current_stem_levels: dict[str, float] = {
            "vocals": 0.0,
            "drums": 0.0,
            "bass": 0.0,
            "other": 0.0,
        }

        self.folder_var = tk.StringVar(value=str(Path.cwd() / "music_test"))
        self.model_var = tk.StringVar(value=DEFAULT_DEMUCS_MODEL)
        self.device_var = tk.StringVar(value="auto")
        self.strategy_var = tk.StringVar(value="auto")
        self.bars_var = tk.StringVar(value=str(DEFAULT_TRANSITION_BARS))
        self.volume_var = tk.DoubleVar(value=85.0)
        self.nn_status_var = tk.StringVar(value="Inactivo")
        self.nn_device_var = tk.StringVar(value="")
        self.nn_cache_var = tk.StringVar(value="")
        self.bridge_badge_var = tk.StringVar(value="EN ESPERA")
        self.clock_var = tk.StringVar(value="00:00 / 00:00")

        self.deck_a_title_var = tk.StringVar(value="Sin pista")
        self.deck_a_meta_var = tk.StringVar(value="BPM: --  |  Camelot: --")
        self.deck_b_title_var = tk.StringVar(value="Siguiente pista")
        self.deck_b_meta_var = tk.StringVar(value="BPM: --  |  Camelot: --")

        self._configure_styles()
        self._build_layout()
        self._refresh_library_and_nn()
        self.root.after(100, self._poll_ui_loop)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Dark.Treeview",
            background=BG_CARD,
            foreground=FG_PRIMARY,
            fieldbackground=BG_CARD,
            rowheight=26,
            borderwidth=0,
        )
        style.configure(
            "Dark.Treeview.Heading",
            background=BG_ELEVATED,
            foreground=FG_PRIMARY,
            relief="flat",
        )
        style.map("Dark.Treeview", background=[("selected", "#2b3548")])

    def _build_layout(self) -> None:
        # Barra superior
        top = tk.Frame(self.root, bg=BG_CARD, padx=14, pady=10)
        top.pack(fill=tk.X, padx=12, pady=(12, 8))

        tk.Label(
            top,
            text="AI STEM-MIXER",
            bg=BG_CARD,
            fg=ACCENT_A,
            font=("Segoe UI", 13, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 12))

        tk.Entry(
            top,
            textvariable=self.folder_var,
            bg=BG_ELEVATED,
            fg=FG_PRIMARY,
            insertbackground=FG_PRIMARY,
            relief=tk.FLAT,
            width=30,
        ).pack(side=tk.LEFT, padx=(0, 6), ipady=4)

        self._make_btn(top, "Carpeta", self._on_select_folder, BG_ELEVATED).pack(
            side=tk.LEFT, padx=3
        )
        self._make_btn(top, "Analizar + Stems", self._on_scan_clicked, "#2563eb").pack(
            side=tk.LEFT, padx=3
        )
        self._make_btn(top, "Mezclar Set", self._on_mix_and_play, "#16a34a").pack(
            side=tk.LEFT, padx=3
        )
        self._btn_pause = self._make_btn(top, "Pausar", self._on_toggle_pause, "#ca8a04")
        self._btn_pause.pack(side=tk.LEFT, padx=3)
        self._make_btn(top, "Detener", self._on_stop_playback, "#dc2626").pack(
            side=tk.LEFT, padx=3
        )

        # Control de volumen maestro
        vol_frame = tk.Frame(top, bg=BG_CARD)
        vol_frame.pack(side=tk.RIGHT, padx=(8, 0))
        self._make_btn(vol_frame, "Exportar...", self._on_export_mix, BG_ELEVATED).pack(
            side=tk.RIGHT, padx=(8, 0)
        )
        tk.Scale(
            vol_frame,
            variable=self.volume_var,
            from_=0.0,
            to=125.0,
            orient=tk.HORIZONTAL,
            showvalue=False,
            length=85,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            troughcolor=BG_ELEVATED,
            activebackground=ACCENT_A,
            highlightthickness=0,
            bd=0,
            command=lambda val: self._player.set_volume(float(val) / 100.0),
        ).pack(side=tk.RIGHT)
        tk.Label(
            vol_frame, text="Vol", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8, "bold")
        ).pack(side=tk.RIGHT, padx=(0, 4))

        # Zona central: Deck A | Puente Transición + Waveform | Deck B
        decks_frame = tk.Frame(self.root, bg=BG_DARK)
        decks_frame.pack(fill=tk.X, padx=12, pady=4)
        decks_frame.columnconfigure(0, weight=1)
        decks_frame.columnconfigure(1, weight=2)
        decks_frame.columnconfigure(2, weight=1)

        self.deck_a_cover_lbl = self._build_deck_card(
            decks_frame,
            col=0,
            header="DECK A · ACTUAL",
            accent=ACCENT_A,
            title_var=self.deck_a_title_var,
            meta_var=self.deck_a_meta_var,
        )

        bridge = tk.Frame(decks_frame, bg=BG_CARD, padx=14, pady=12)
        bridge.grid(row=0, column=1, sticky="nsew", padx=8)

        tk.Label(
            bridge,
            text="MOTOR DE TRANSICIÓN EN VIVO",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(pady=(2, 6))

        self.bridge_badge_lbl = tk.Label(
            bridge,
            textvariable=self.bridge_badge_var,
            bg=BG_ELEVATED,
            fg=ACCENT_A,
            font=("Segoe UI", 11, "bold"),
            padx=12,
            pady=6,
        )
        self.bridge_badge_lbl.pack(fill=tk.X, pady=4)

        self.trans_progress = ttk.Progressbar(bridge, mode="determinate", maximum=100)
        self.trans_progress.pack(fill=tk.X, pady=(4, 8))

        # Waveform interactivo del set
        self.wave_canvas = tk.Canvas(
            bridge,
            height=82,
            bg=BG_DARK,
            highlightthickness=0,
            cursor="hand2",
        )
        self.wave_canvas.pack(fill=tk.X, pady=(2, 6))
        self.wave_canvas.bind("<Button-1>", self._on_waveform_click)

        tk.Label(
            bridge,
            textvariable=self.clock_var,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            font=("Consolas", 12, "bold"),
        ).pack(pady=(2, 2))

        self.seek_var = tk.DoubleVar(value=0.0)
        self.seek_scale = tk.Scale(
            bridge,
            variable=self.seek_var,
            from_=0.0,
            to=100.0,
            orient=tk.HORIZONTAL,
            showvalue=False,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            troughcolor=BG_ELEVATED,
            activebackground=ACCENT_A,
            highlightthickness=0,
            bd=0,
            sliderlength=14,
        )
        self.seek_scale.pack(fill=tk.X, pady=(0, 6))
        self.seek_scale.bind("<ButtonPress-1>", self._on_scrub_start)
        self.seek_scale.bind("<ButtonRelease-1>", self._on_scrub_end)

        seek_btns = tk.Frame(bridge, bg=BG_CARD)
        seek_btns.pack(fill=tk.X, pady=(2, 2))
        self._make_btn(seek_btns, "<< -15s", lambda: self._on_seek_delta(-15.0), BG_ELEVATED).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3)
        )
        self._make_btn(seek_btns, "Sig. Transición", self._on_jump_next_transition, "#7c3aed").pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=3
        )
        self._make_btn(seek_btns, "+15s >>", lambda: self._on_seek_delta(15.0), BG_ELEVATED).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(3, 0)
        )

        self.deck_b_cover_lbl = self._build_deck_card(
            decks_frame,
            col=2,
            header="DECK B · ENTRANTE",
            accent=ACCENT_B,
            title_var=self.deck_b_title_var,
            meta_var=self.deck_b_meta_var,
        )

        # Panel inferior: Playlist + Controles | Monitor Red Neuronal
        bottom = tk.Frame(self.root, bg=BG_DARK)
        bottom.pack(fill=tk.BOTH, expand=True, padx=12, pady=(8, 12))
        bottom.columnconfigure(0, weight=3)
        bottom.columnconfigure(1, weight=2)
        bottom.rowconfigure(0, weight=1)

        pl_card = tk.Frame(bottom, bg=BG_CARD, padx=10, pady=10)
        pl_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        pl_head = tk.Frame(pl_card, bg=BG_CARD)
        pl_head.pack(fill=tk.X, pady=(0, 6))
        tk.Label(
            pl_head,
            text="PLAYLIST SECUENCIADA (CAMELOT + BPM)",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)

        cols = ("pos", "name", "bpm", "camelot", "strategy", "stems")
        self.tree = ttk.Treeview(pl_card, columns=cols, show="headings", style="Dark.Treeview")
        for col, title, width in (
            ("pos", "#", 32),
            ("name", "Pista", 220),
            ("bpm", "BPM", 60),
            ("camelot", "Key", 52),
            ("strategy", "Cruce -> Sig", 95),
            ("stems", "Stems", 56),
        ):
            self.tree.heading(col, text=title)
            self.tree.column(col, width=width, anchor="w" if col == "name" else "center")
        self.tree.pack(fill=tk.BOTH, expand=True)

        # Controles de playlist: Subir/Bajar, Forzar Estrategia y Previsualizar Cruce
        pl_ctrl = tk.Frame(pl_card, bg=BG_CARD)
        pl_ctrl.pack(fill=tk.X, pady=(6, 0))
        self._make_btn(pl_ctrl, "▲ Subir", lambda: self._move_selected(-1), BG_ELEVATED).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        self._make_btn(pl_ctrl, "▼ Bajar", lambda: self._move_selected(1), BG_ELEVATED).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        tk.Label(pl_ctrl, text="Cruce:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8)).pack(
            side=tk.LEFT
        )
        strat_combo = ttk.Combobox(
            pl_ctrl,
            textvariable=self.strategy_var,
            values=(
                "auto",
                TransitionStrategy.BASS_SWAP.value,
                TransitionStrategy.ACAPELLA_OUT.value,
                TransitionStrategy.STEM_SWAP.value,
                TransitionStrategy.FILTER_SWEEP.value,
                TransitionStrategy.DRUM_ROLL_CUT.value,
            ),
            state="readonly",
            width=13,
        )
        strat_combo.pack(side=tk.LEFT, padx=4)
        self._make_btn(pl_ctrl, "Aplicar", self._apply_strategy_override, BG_ELEVATED).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        tk.Label(pl_ctrl, text="Compases:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8)).pack(
            side=tk.LEFT
        )
        ttk.Combobox(
            pl_ctrl,
            textvariable=self.bars_var,
            values=tuple(str(b) for b in ALLOWED_TRANSITION_BARS),
            state="readonly",
            width=3,
        ).pack(side=tk.LEFT, padx=4)
        self._make_btn(
            pl_ctrl, "Probar Cruce (~2s)", self._on_preview_transition, "#0284c7"
        ).pack(side=tk.RIGHT)

        # Monitor Red Neuronal
        nn_card = tk.Frame(bottom, bg=BG_CARD, padx=12, pady=10)
        nn_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        nn_header = tk.Frame(nn_card, bg=BG_CARD)
        nn_header.pack(fill=tk.X, pady=(0, 6))
        tk.Label(
            nn_header,
            text="RED NEURONAL (DEMUCS)",
            bg=BG_CARD,
            fg=ACCENT_NN,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)

        device_menu = ttk.Combobox(
            nn_header,
            textvariable=self.device_var,
            values=("auto", "cuda", "mps", "cpu"),
            state="readonly",
            width=6,
        )
        device_menu.pack(side=tk.RIGHT)
        device_menu.bind("<<ComboboxSelected>>", lambda _e: self._refresh_library_and_nn())

        model_menu = ttk.Combobox(
            nn_header,
            textvariable=self.model_var,
            values=AVAILABLE_DEMUCS_MODELS,
            state="readonly",
            width=11,
        )
        model_menu.pack(side=tk.RIGHT, padx=(0, 4))
        model_menu.bind("<<ComboboxSelected>>", self._on_model_changed)

        self._make_btn(
            nn_header,
            "Gráficos Red Neuronal",
            self._open_nn_monitor,
            "#0f766e",
        ).pack(side=tk.RIGHT, padx=(0, 6))

        tk.Label(
            nn_card,
            textvariable=self.nn_device_var,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            font=("Segoe UI", 9),
        ).pack(anchor="w")
        tk.Label(
            nn_card, textvariable=self.nn_cache_var, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9)
        ).pack(anchor="w")
        tk.Label(
            nn_card,
            textvariable=self.nn_status_var,
            bg=BG_CARD,
            fg=ACCENT_WARN,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(4, 4))

        self.nn_progress = ttk.Progressbar(nn_card, mode="indeterminate")
        self.nn_progress.pack(fill=tk.X, pady=(0, 8))

        self.log_box = tk.Text(
            nn_card,
            height=8,
            bg=BG_DARK,
            fg=FG_MUTED,
            relief=tk.FLAT,
            font=("Consolas", 8),
            state=tk.DISABLED,
        )
        self.log_box.pack(fill=tk.BOTH, expand=True)

    def _build_deck_card(
        self,
        parent: tk.Frame,
        col: int,
        header: str,
        accent: str,
        title_var: tk.StringVar,
        meta_var: tk.StringVar,
    ) -> tk.Label:
        card = tk.Frame(parent, bg=BG_CARD, padx=14, pady=12)
        card.grid(row=0, column=col, sticky="nsew")

        tk.Label(
            card, text=header, bg=BG_CARD, fg=accent, font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", pady=(0, 8))

        cover_lbl = tk.Label(card, bg=BG_ELEVATED, width=196, height=196)
        cover_lbl.pack(pady=(0, 8))

        tk.Label(
            card,
            textvariable=title_var,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            wraplength=240,
        ).pack()
        tk.Label(
            card, textvariable=meta_var, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9)
        ).pack(pady=(2, 0))
        return cover_lbl

    @staticmethod
    def _make_btn(parent: tk.Widget, text: str, cmd: Any, bg: str) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg=FG_PRIMARY,
            activebackground=BG_ELEVATED,
            activeforeground=FG_PRIMARY,
            relief=tk.FLAT,
            padx=9,
            pady=5,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
        )

    def _log(self, message: str) -> None:
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.insert(tk.END, f"{message}\n")
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def _get_cover_photo(self, track: TrackMetadata | None) -> ImageTk.PhotoImage:
        if track is None:
            key = "__empty__"
            if key not in self._cover_cache:
                img = load_cover_image(Path("__empty__.wav"), size=196, title="DJ")
                self._cover_cache[key] = ImageTk.PhotoImage(img)
            return self._cover_cache[key]

        if track.file_hash not in self._cover_cache:
            img = load_cover_image(track.file_path, size=196, title=track.file_name)
            self._cover_cache[track.file_hash] = ImageTk.PhotoImage(img)
        return self._cover_cache[track.file_hash]

    def _set_deck_a(self, track: TrackMetadata | None) -> None:
        photo = self._get_cover_photo(track)
        self.deck_a_cover_lbl.configure(image=photo)
        if track is None:
            self.deck_a_title_var.set("Sin pista")
            self.deck_a_meta_var.set("BPM: --  |  Camelot: --")
        else:
            self.deck_a_title_var.set(track.file_name)
            self.deck_a_meta_var.set(f"{track.bpm:.2f} BPM  |  Camelot {track.camelot_code}")

    def _set_deck_b(self, track: TrackMetadata | None) -> None:
        photo = self._get_cover_photo(track)
        self.deck_b_cover_lbl.configure(image=photo)
        if track is None:
            self.deck_b_title_var.set("En espera")
            self.deck_b_meta_var.set("BPM: --  |  Camelot: --")
        else:
            self.deck_b_title_var.set(track.file_name)
            self.deck_b_meta_var.set(f"{track.bpm:.2f} BPM  |  Camelot {track.camelot_code}")

    def _render_tree_rows(self) -> None:
        for row_id in self.tree.get_children():
            self.tree.delete(row_id)

        tracks = self.db.list_tracks()
        display_list = [s.track for s in self._plan] if self._plan else tracks
        for idx, t in enumerate(display_list, start=1):
            has_stems = stems_exist_on_disk(self.db.get_stems_by_hash(t.file_hash))
            strat_label = "auto"
            if idx < len(display_list):
                nxt = display_list[idx]
                ov = self._strategy_overrides.get((t.file_hash, nxt.file_hash))
                if ov is not None:
                    strat_label = ov.value
            else:
                strat_label = "-"
            self.tree.insert(
                "",
                tk.END,
                iid=t.file_hash,
                values=(
                    idx,
                    t.file_name,
                    f"{t.bpm:.1f}",
                    t.camelot_code,
                    strat_label,
                    "OK" if has_stems else "PEND",
                ),
            )

        if not self._player.is_playing:
            self._set_deck_a(display_list[0] if display_list else None)
            self._set_deck_b(display_list[1] if len(display_list) > 1 else None)

    def _refresh_library_and_nn(self, keep_order: bool = False) -> None:
        preferred = None if self.device_var.get() == "auto" else self.device_var.get()
        snap = get_neural_net_snapshot(self.db, self.model_name, preferred)
        self.nn_device_var.set(
            f"Modelo: {snap['model']}  |  Dispositivo: {str(snap['device']).upper()}"
        )
        self.nn_cache_var.set(
            f"Caché Stems: {snap['cached_stems']}/{snap['total_tracks']} pistas listas"
        )
        if not self._busy:
            self.nn_status_var.set(
                "Listo para mezclar"
                if snap["total_tracks"] > 0 and snap["pending_stems"] == 0
                else "Esperando análisis / separación"
            )

        if not keep_order or not self._plan:
            tracks = self.db.list_tracks()
            ready = [
                t for t in tracks if stems_exist_on_disk(self.db.get_stems_by_hash(t.file_hash))
            ]
            self._plan = PlaylistSequencer().sequence(ready) if ready else []
        self._render_tree_rows()

    def _selected_plan_index(self) -> int | None:
        sel = self.tree.selection()
        if not sel:
            return None
        target_hash = sel[0]
        for idx, step in enumerate(self._plan):
            if step.track.file_hash == target_hash:
                return idx
        return None

    def _move_selected(self, delta: int) -> None:
        idx = self._selected_plan_index()
        if idx is None:
            return
        new_idx = idx + delta
        if not (0 <= new_idx < len(self._plan)):
            return
        tracks = [s.track for s in self._plan]
        tracks[idx], tracks[new_idx] = tracks[new_idx], tracks[idx]
        self._plan = rebuild_plan_edges(tracks)
        self._render_tree_rows()
        self.tree.selection_set(tracks[new_idx].file_hash)

    def _apply_strategy_override(self) -> None:
        idx = self._selected_plan_index()
        if idx is None or idx >= len(self._plan) - 1:
            messagebox.showinfo(
                "Selecciona una pista",
                "Selecciona una pista (que no sea la última) para definir su cruce.",
            )
            return
        pair = (self._plan[idx].track.file_hash, self._plan[idx + 1].track.file_hash)
        val = self.strategy_var.get()
        if val == "auto":
            self._strategy_overrides.pop(pair, None)
        else:
            self._strategy_overrides[pair] = TransitionStrategy(val)
        self._render_tree_rows()
        self.tree.selection_set(pair[0])
        self._log(f"[Override] {self._plan[idx].track.file_name} -> {val}")

    def _on_preview_transition(self) -> None:
        if self._busy:
            return
        idx = self._selected_plan_index()
        if idx is None:
            idx = 0
        if len(self._plan) < 2 or idx >= len(self._plan) - 1:
            messagebox.showwarning(
                "Sin pareja",
                "Selecciona una pista que tenga una canción siguiente para probar el cruce.",
            )
            return

        step_a = self._plan[idx]
        step_b = self._plan[idx + 1]
        pair = (step_a.track.file_hash, step_b.track.file_hash)
        override = self._strategy_overrides.get(pair)
        if override is None and self.strategy_var.get() != "auto":
            override = TransitionStrategy(self.strategy_var.get())

        self._on_stop_playback()
        self._busy = True
        self.nn_progress.start(12)
        self.nn_status_var.set("Generando vista previa rápida del cruce...")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_wav = DATA_DIR / "transition_preview.wav"
        bars = int(self.bars_var.get())

        def worker() -> None:
            try:
                local_db = DatabaseManager(self.db.db_path)
                mixer = StemMixer(local_db, brain=self._brain, transition_bars=bars)
                res = mixer.render_transition_preview(
                    step_a, step_b, out_wav, strategy_override=override
                )
                peaks = compute_waveform_peaks(res.output_path, num_bins=260)
                self._events.put(("mix_done", (res, peaks, True)))
            except Exception as exc:
                self._events.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_select_folder(self) -> None:
        chosen = filedialog.askdirectory(initialdir=self.folder_var.get() or str(Path.cwd()))
        if chosen:
            self.folder_var.set(chosen)
            self._log(f"[carpeta] Seleccionada: {chosen}")

    def _on_scan_clicked(self) -> None:
        if self._busy:
            return
        folder = Path(self.folder_var.get())
        if not folder.is_dir():
            messagebox.showerror("Carpeta inválida", f"No existe la carpeta:\n{folder}")
            return

        self._busy = True
        self.nn_progress.start(12)
        self.nn_status_var.set("Ejecutando análisis DSP y red neuronal...")
        preferred = None if self.device_var.get() == "auto" else self.device_var.get()

        def worker() -> None:
            try:
                local_db = DatabaseManager(self.db.db_path)
                analyzer = AudioAnalyzer(local_db)
                self._events.put(("log", f"[DSP] Escaneando {folder}..."))
                scan_res = analyzer.scan_directory(
                    folder,
                    on_progress=lambda p, st: self._events.put(("log", f"  {p.name}: {st}")),
                )
                self._events.put(
                    (
                        "nn_status",
                        f"Cargando {self.model_name} ({select_compute_device(preferred)})...",
                    )
                )
                sep = StemSeparator(
                    db=local_db,
                    cache_dir=self.cache_dir,
                    model_name=self.model_name,
                    device=preferred,
                )
                sep_res = sep.process_pending_tracks(
                    on_progress=lambda t, st: self._events.put(
                        ("log", f"  [Demucs] {t.file_name}: {st}")
                    )
                )
                self._events.put(
                    (
                        "scan_done",
                        f"Análisis: {scan_res.analyzed} nuevas | "
                        f"Stems: {sep_res.separated} separadas",
                    )
                )
            except Exception as exc:
                self._events.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _render_and_start(self, out_path: Path, play_after: bool) -> None:
        if self._busy:
            return
        if not self._plan:
            messagebox.showwarning(
                "Sin pistas listas",
                "Analiza y separa los stems de una carpeta primero.",
            )
            return

        self._busy = True
        self.nn_progress.start(12)
        self.nn_status_var.set("Renderizando mezcla por streaming...")
        plan_copy = list(self._plan)
        overrides_copy = dict(self._strategy_overrides)
        bars = int(self.bars_var.get())

        def worker() -> None:
            try:
                local_db = DatabaseManager(self.db.db_path)
                mixer = StemMixer(local_db, brain=self._brain, transition_bars=bars)
                result = mixer.render_mix(
                    plan_copy,
                    out_path,
                    on_progress=lambda msg: self._events.put(("log", f"[Mixer] {msg}")),
                    strategy_overrides=overrides_copy,
                )
                peaks = compute_waveform_peaks(result.output_path, num_bins=320)
                self._events.put(("mix_done", (result, peaks, play_after)))
            except Exception as exc:
                self._events.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_mix_and_play(self) -> None:
        self._on_stop_playback()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        preview_wav = DATA_DIR / "live_preview.wav"
        self._render_and_start(preview_wav, play_after=True)

    def _on_export_mix(self) -> None:
        target = filedialog.asksaveasfilename(
            defaultextension=".wav",
            filetypes=[("WAV Stereo", "*.wav"), ("FLAC Lossless", "*.flac")],
            initialfile="ai_stem_mix.wav",
        )
        if target:
            self._render_and_start(Path(target), play_after=False)

    def _start_playback(self, result: MixRenderResult, peaks: list[float]) -> None:
        self._mix_result = result
        self._waveform_peaks = peaks
        try:
            self._player.load(result.output_path)
            self._player.set_volume(float(self.volume_var.get()) / 100.0)
            self._player.play()
            self._btn_pause.configure(text="Pausar")
        except Exception as exc:
            self._log(f"[Audio] Error al iniciar reproducción: {exc}")
        self._draw_waveform(0.0)

    def _on_toggle_pause(self) -> None:
        if not self._player.is_loaded:
            return
        now_playing = self._player.toggle_pause()
        self._btn_pause.configure(text="Pausar" if now_playing else "Reanudar")
        if not now_playing:
            self.bridge_badge_var.set("PAUSADO")

    def _on_stop_playback(self) -> None:
        self._player.stop()
        self._is_scrubbing = False
        self._btn_pause.configure(text="Pausar")
        self.bridge_badge_var.set("DETENIDO")
        self.trans_progress["value"] = 0
        self.seek_var.set(0.0)
        self._draw_waveform(0.0)

    def _on_waveform_click(self, event: tk.Event[Any]) -> None:
        if self._mix_result is None or not self._player.is_loaded:
            return
        w = max(1, self.wave_canvas.winfo_width())
        ratio = max(0.0, min(1.0, event.x / float(w)))
        self._seek_to(ratio * self._mix_result.duration_sec)

    def _on_scrub_start(self, _event: tk.Event[Any]) -> None:
        self._is_scrubbing = True

    def _on_scrub_end(self, _event: tk.Event[Any]) -> None:
        self._is_scrubbing = False
        if self._mix_result is None:
            return
        pct = float(self.seek_var.get())
        self._seek_to((pct / 100.0) * self._mix_result.duration_sec)

    def _on_seek_delta(self, delta_sec: float) -> None:
        if self._mix_result is None or not self._player.is_loaded:
            return
        self._seek_to(self._player.current_time_sec + delta_sec)

    def _on_jump_next_transition(self) -> None:
        if self._mix_result is None or not self._player.is_loaded:
            return
        target = find_next_transition_time(
            self._mix_result.timeline, self._player.current_time_sec
        )
        if target is None:
            self._log("[Audio] No quedan transiciones posteriores en el set.")
            return
        self._seek_to(target)

    def _seek_to(self, target_sec: float) -> None:
        if self._mix_result is None or not self._player.is_loaded:
            return
        self._player.seek(target_sec)
        if not self._player.is_playing and not self._player.is_paused:
            self._player.play()
        self._update_live_decks()

    def _draw_waveform(self, elapsed_sec: float) -> None:
        c = self.wave_canvas
        c.delete("all")
        w = max(c.winfo_width(), 360)
        h = max(c.winfo_height(), 78)
        mid_y = h / 2.0

        total = self._mix_result.duration_sec if self._mix_result else 0.0
        if self._mix_result and total > 0.0:
            # Resaltar bloques de transición en el waveform
            for seg in self._mix_result.timeline:
                if seg.is_transition:
                    x1 = (seg.start_sec / total) * w
                    x2 = (seg.end_sec / total) * w
                    c.create_rectangle(x1, 0, x2, h, fill="#3b1742", outline="")

        if not self._waveform_peaks:
            c.create_line(0, mid_y, w, mid_y, fill="#293244")
            return

        n = len(self._waveform_peaks)
        play_ratio = (elapsed_sec / total) if total > 0.0 else 0.0
        bar_w = max(1.0, w / float(n))
        for idx, amp in enumerate(self._waveform_peaks):
            x = idx * bar_w
            half_h = max(2.0, amp * (h * 0.44))
            col = ACCENT_A if (idx / float(n)) <= play_ratio else "#475569"
            c.create_line(x, mid_y - half_h, x, mid_y + half_h, fill=col, width=max(1, int(bar_w)))

        if total > 0.0:
            px = play_ratio * w
            c.create_line(px, 0, px, h, fill=ACCENT_B, width=2)

    def _update_live_decks(self) -> None:
        if self._mix_result is None or not self._player.is_loaded:
            return

        elapsed = self._player.current_time_sec
        total = max(self._mix_result.duration_sec, 0.001)
        self.clock_var.set(f"{format_mmss(elapsed)} / {format_mmss(total)}")
        if not self._is_scrubbing:
            self.seek_var.set(min(100.0, (elapsed / total) * 100.0))
        self._draw_waveform(elapsed)

        if not self._player.is_playing:
            return

        seg = find_active_segment(self._mix_result.timeline, elapsed)
        if seg is None:
            return

        self._set_deck_a(seg.track_a)
        if self.tree.exists(seg.track_a.file_hash):
            self.tree.selection_set(seg.track_a.file_hash)

        if seg.is_transition and seg.track_b is not None and seg.strategy is not None:
            self._set_deck_b(seg.track_b)
            strat_label = seg.strategy.value.replace("_", " ").upper()
            self.bridge_badge_var.set(f"MEZCLANDO: {strat_label}")
            self.bridge_badge_lbl.configure(fg=ACCENT_B)
            seg_dur = max(seg.end_sec - seg.start_sec, 0.001)
            pct = ((elapsed - seg.start_sec) / seg_dur) * 100.0
            self.trans_progress["value"] = max(0.0, min(100.0, pct))
        else:
            next_track = self._next_track_after(seg.track_a)
            self._set_deck_b(next_track)
            self.bridge_badge_var.set("REPRODUCIENDO DECK A")
            self.bridge_badge_lbl.configure(fg=ACCENT_A)
            self.trans_progress["value"] = 0

        # Leer niveles reales de los 4 stems cada ~300ms cuando el monitor esté abierto
        self._last_vu_tick += 1
        if self._last_vu_tick % 3 == 0:
            src_sec = seg.source_start_sec + max(0.0, elapsed - seg.start_sec)
            self._current_stem_levels = sample_real_stem_levels(
                self.db, seg.track_a.file_hash, src_sec
            )

    def _next_track_after(self, current: TrackMetadata) -> TrackMetadata | None:
        for idx, step in enumerate(self._plan):
            if step.track.file_hash == current.file_hash and idx + 1 < len(self._plan):
                return self._plan[idx + 1].track
        return None

    def _on_model_changed(self, _event: tk.Event[Any]) -> None:
        self.model_name = self.model_var.get()
        self._refresh_library_and_nn(keep_order=True)
        self._log(f"[Demucs] Modelo seleccionado: {self.model_name}")

    def _run_verify_networks(self, report_cb: Any) -> None:
        rep = verify_neural_networks(
            weights_path=self._brain.weights_path,
            demucs_model=self.model_name,
        )
        self._events.put(("log", f"[Verificación IA] {rep.summary}"))
        report_cb(rep.summary)

    def _run_train_brain(self, report_cb: Any) -> None:
        try:
            rep = self._brain.train_curriculum(epochs=14, num_samples=1024)
            msg = (
                f"Entrenamiento OK ({rep.param_count:,} params) | "
                f"loss={rep.train_loss:.4f} | val_acc={rep.val_accuracy * 100:.1f}%"
            )
            self._events.put(("log", f"[DeepDJNet] {msg}"))
            report_cb(msg)
        except Exception as exc:
            report_cb(f"Error entrenando DeepDJNet: {exc}")

    def _open_nn_monitor(self) -> None:
        if self._nn_window is not None and self._nn_window.winfo_exists():
            self._nn_window.lift()
            self._nn_window.focus_force()
            return
        self._nn_window = NeuralNetworkMonitorWindow(
            self.root,
            self._get_nn_monitor_state,
            on_verify=self._run_verify_networks,
            on_train=self._run_train_brain,
        )

    def _get_nn_monitor_state(self) -> dict[str, Any]:
        preferred = None if self.device_var.get() == "auto" else self.device_var.get()
        snap = get_neural_net_snapshot(self.db, self.model_name, preferred)
        last = self._brain.last_prediction
        return {
            "model": snap["model"],
            "device": snap["device"],
            "total": snap["total_tracks"],
            "cached": snap["cached_stems"],
            "status": self.nn_status_var.get(),
            "busy": self._busy,
            "playing": self._player.is_playing,
            "stem_levels": dict(self._current_stem_levels),
            "dj_params": self._brain.param_count,
            "dj_activations": last.layer_activations if last else [0.35] * 7,
            "dj_probs": last.probabilities if last else {},
            "dj_trained": self._brain.is_trained,
        }

    def _poll_ui_loop(self) -> None:
        while not self._events.empty():
            kind, payload = self._events.get_nowait()
            if kind == "log":
                self._log(str(payload))
            elif kind == "nn_status":
                self.nn_status_var.set(str(payload))
            elif kind == "scan_done":
                self._busy = False
                self.nn_progress.stop()
                self._log(f"[Listo] {payload}")
                self._refresh_library_and_nn()
            elif kind == "mix_done":
                self._busy = False
                self.nn_progress.stop()
                result, peaks, play_after = payload
                self._log(f"[Exportado] {result.output_path.name} ({result.duration_sec:.1f}s)")
                for warning in result.quality_warnings:
                    self._log(f"[Calidad] {warning}")
                for dec in result.transitions:
                    if dec.brain_suggestion and dec.brain_suggestion != dec.strategy.value:
                        self._log(
                            f"[DeepDJNet] {dec.from_track} -> {dec.to_track}: reglas eligieron "
                            f"{dec.strategy.value}, la red sugería {dec.brain_suggestion}"
                        )
                self._refresh_library_and_nn(keep_order=True)
                if play_after:
                    self._start_playback(result, peaks)
                else:
                    messagebox.showinfo(
                        "Exportación completa",
                        f"Set guardado en:\n{result.output_path}",
                    )
            elif kind == "error":
                self._busy = False
                self.nn_progress.stop()
                self.nn_status_var.set("Error en proceso")
                self._log(f"[ERROR] {payload}")
                messagebox.showerror("Error", str(payload))

        self._update_live_decks()
        self.root.after(100, self._poll_ui_loop)

    def _on_close(self) -> None:
        self._player.close()
        self.root.destroy()

    def run(self) -> None:
        """Inicia el bucle principal de la interfaz gráfica."""
        self.root.mainloop()


def launch_gui(
    db_path: Path | str = DEFAULT_DB_PATH,
    cache_dir: Path | str = DEFAULT_STEMS_CACHE_DIR,
) -> None:
    """Punto de entrada para abrir la interfaz gráfica."""
    app = StemMixerGUI(db_path=db_path, cache_dir=cache_dir)
    app.run()


if __name__ == "__main__":
    launch_gui()
