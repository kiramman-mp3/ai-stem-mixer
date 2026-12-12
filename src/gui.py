"""Interfaz gráfica (GUI) para AI Stem-Mixer con portadas, decks y monitor neuronal."""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

from PIL import ImageTk

from src.analyzer import AudioAnalyzer
from src.artwork import load_cover_image
from src.config import (
    DATA_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_DEMUCS_MODEL,
    DEFAULT_STEMS_CACHE_DIR,
)
from src.db import DatabaseManager, TrackMetadata
from src.mixer import MixRenderResult, StemMixer, TimelineSegment, TransitionStrategy
from src.nn_monitor import NeuralNetworkMonitorWindow
from src.separator import StemSeparator, select_compute_device, stems_exist_on_disk
from src.sequencer import PlaylistSequencer, SequencedStep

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
    """Crea un WAV temporal desde `start_sec` hasta el final para seek instantáneo."""
    import soundfile as sf

    with sf.SoundFile(str(source_wav), mode="r") as src:
        sr = src.samplerate
        total_frames = len(src)
        start_frame = max(0, min(total_frames - 1, int(start_sec * sr)))
        src.seek(start_frame)
        remaining = src.read(dtype="float32", always_2d=True)
        sf.write(str(target_wav), remaining, sr, subtype="PCM_24")
        return round(start_frame / float(sr), 3)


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

        self.root = tk.Tk()
        self.root.title("AI Stem-Mixer — Studio DJ Automático")
        self.root.geometry("1160x780")
        self.root.minsize(980, 680)
        self.root.configure(bg=BG_DARK)

        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._cover_cache: dict[str, ImageTk.PhotoImage] = {}
        self._plan: list[SequencedStep] = []
        self._mix_result: MixRenderResult | None = None
        self._is_playing = False
        self._play_started_at = 0.0
        self._is_scrubbing = False
        self._busy = False
        self._nn_window: NeuralNetworkMonitorWindow | None = None
        self._current_stem_levels: dict[str, float] = {
            "vocals": 0.0,
            "drums": 0.0,
            "bass": 0.0,
            "other": 0.0,
        }

        self.folder_var = tk.StringVar(value=str(Path.cwd() / "music_test"))
        self.device_var = tk.StringVar(value="auto")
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
        ).pack(side=tk.LEFT, padx=(0, 14))

        tk.Entry(
            top,
            textvariable=self.folder_var,
            bg=BG_ELEVATED,
            fg=FG_PRIMARY,
            insertbackground=FG_PRIMARY,
            relief=tk.FLAT,
            width=38,
        ).pack(side=tk.LEFT, padx=(0, 6), ipady=4)

        self._btn_folder = self._make_btn(
            top, "Seleccionar Carpeta", self._on_select_folder, BG_ELEVATED
        )
        self._btn_folder.pack(side=tk.LEFT, padx=4)

        self._btn_scan = self._make_btn(
            top, "Analizar + Stems", self._on_scan_clicked, "#2563eb"
        )
        self._btn_scan.pack(side=tk.LEFT, padx=4)

        self._btn_play = self._make_btn(
            top, "Mezclar y Reproducir", self._on_mix_and_play, "#16a34a"
        )
        self._btn_play.pack(side=tk.LEFT, padx=4)

        self._btn_stop = self._make_btn(
            top, "Detener", self._on_stop_playback, "#dc2626"
        )
        self._btn_stop.pack(side=tk.LEFT, padx=4)

        self._btn_export = self._make_btn(
            top, "Exportar...", self._on_export_mix, BG_ELEVATED
        )
        self._btn_export.pack(side=tk.RIGHT, padx=4)

        # Zona central: Deck A | Puente Transición | Deck B
        decks_frame = tk.Frame(self.root, bg=BG_DARK)
        decks_frame.pack(fill=tk.X, padx=12, pady=4)
        decks_frame.columnconfigure(0, weight=1)
        decks_frame.columnconfigure(1, weight=1)
        decks_frame.columnconfigure(2, weight=1)

        self.deck_a_cover_lbl = self._build_deck_card(
            decks_frame,
            col=0,
            header="DECK A · ACTUAL",
            accent=ACCENT_A,
            title_var=self.deck_a_title_var,
            meta_var=self.deck_a_meta_var,
        )

        # Puente de transición central
        bridge = tk.Frame(decks_frame, bg=BG_CARD, padx=16, pady=16)
        bridge.grid(row=0, column=1, sticky="nsew", padx=8)

        tk.Label(
            bridge,
            text="MOTOR DE TRANSICIÓN EN VIVO",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(pady=(6, 8))

        self.bridge_badge_lbl = tk.Label(
            bridge,
            textvariable=self.bridge_badge_var,
            bg=BG_ELEVATED,
            fg=ACCENT_A,
            font=("Segoe UI", 11, "bold"),
            padx=12,
            pady=8,
        )
        self.bridge_badge_lbl.pack(fill=tk.X, pady=6)

        tk.Label(
            bridge,
            text="Crossfade / Progreso de Transición",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
        ).pack(pady=(12, 4))
        self.trans_progress = ttk.Progressbar(bridge, mode="determinate", maximum=100)
        self.trans_progress.pack(fill=tk.X, pady=(0, 14))

        tk.Label(
            bridge,
            textvariable=self.clock_var,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            font=("Consolas", 13, "bold"),
        ).pack(pady=(6, 4))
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
            sliderlength=16,
        )
        self.seek_scale.pack(fill=tk.X, pady=(0, 8))
        self.seek_scale.bind("<ButtonPress-1>", self._on_scrub_start)
        self.seek_scale.bind("<ButtonRelease-1>", self._on_scrub_end)

        seek_btns = tk.Frame(bridge, bg=BG_CARD)
        seek_btns.pack(fill=tk.X, pady=(2, 4))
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

        # Panel inferior: Playlist | Monitor Red Neuronal
        bottom = tk.Frame(self.root, bg=BG_DARK)
        bottom.pack(fill=tk.BOTH, expand=True, padx=12, pady=(8, 12))
        bottom.columnconfigure(0, weight=3)
        bottom.columnconfigure(1, weight=2)
        bottom.rowconfigure(0, weight=1)

        # Playlist
        pl_card = tk.Frame(bottom, bg=BG_CARD, padx=10, pady=10)
        pl_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        tk.Label(
            pl_card,
            text="PLAYLIST SECUENCIADA (CAMELOT + BPM)",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(0, 6))

        cols = ("pos", "name", "bpm", "camelot", "stems")
        self.tree = ttk.Treeview(
            pl_card,
            columns=cols,
            show="headings",
            style="Dark.Treeview",
        )
        for col, title, width in (
            ("pos", "#", 36),
            ("name", "Pista", 270),
            ("bpm", "BPM", 72),
            ("camelot", "Camelot", 72),
            ("stems", "Stems", 72),
        ):
            self.tree.heading(col, text=title)
            self.tree.column(col, width=width, anchor="w" if col == "name" else "center")
        self.tree.pack(fill=tk.BOTH, expand=True)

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
            width=7,
        )
        device_menu.pack(side=tk.RIGHT)
        device_menu.bind("<<ComboboxSelected>>", lambda _e: self._refresh_library_and_nn())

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
            nn_card,
            textvariable=self.nn_cache_var,
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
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
            card,
            text=header,
            bg=BG_CARD,
            fg=accent,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        cover_lbl = tk.Label(card, bg=BG_ELEVATED, width=210, height=210)
        cover_lbl.pack(pady=(0, 8))

        tk.Label(
            card,
            textvariable=title_var,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            wraplength=260,
        ).pack()
        tk.Label(
            card,
            textvariable=meta_var,
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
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
            padx=10,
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
                img = load_cover_image(Path("__empty__.wav"), size=210, title="DJ")
                self._cover_cache[key] = ImageTk.PhotoImage(img)
            return self._cover_cache[key]

        if track.file_hash not in self._cover_cache:
            img = load_cover_image(track.file_path, size=210, title=track.file_name)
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

    def _refresh_library_and_nn(self) -> None:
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

        tracks = self.db.list_tracks()
        ready = [t for t in tracks if stems_exist_on_disk(self.db.get_stems_by_hash(t.file_hash))]
        self._plan = PlaylistSequencer().sequence(ready) if ready else []

        for row_id in self.tree.get_children():
            self.tree.delete(row_id)

        display_list = [s.track for s in self._plan] if self._plan else tracks
        for idx, t in enumerate(display_list, start=1):
            has_stems = stems_exist_on_disk(self.db.get_stems_by_hash(t.file_hash))
            self.tree.insert(
                "",
                tk.END,
                iid=t.file_hash,
                values=(
                    idx,
                    t.file_name,
                    f"{t.bpm:.1f}",
                    t.camelot_code,
                    "OK" if has_stems else "PEND",
                ),
            )

        if not self._is_playing:
            self._set_deck_a(display_list[0] if display_list else None)
            self._set_deck_b(display_list[1] if len(display_list) > 1 else None)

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
        self.nn_status_var.set("Renderizando mezcla por stems...")
        plan_copy = list(self._plan)

        def worker() -> None:
            try:
                local_db = DatabaseManager(self.db.db_path)
                mixer = StemMixer(local_db)
                result = mixer.render_mix(
                    plan_copy,
                    out_path,
                    on_progress=lambda msg: self._events.put(("log", f"[Mixer] {msg}")),
                )
                self._events.put(("mix_done", (result, play_after)))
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

    def _start_playback(self, result: MixRenderResult) -> None:
        self._mix_result = result
        try:
            import winsound

            winsound.PlaySound(str(result.output_path), winsound.SND_FILENAME | winsound.SND_ASYNC)
        except Exception as exc:
            self._log(f"[Audio] No se pudo iniciar reproducción automática: {exc}")

        self._is_playing = True
        self._play_started_at = time.monotonic()

    def _on_stop_playback(self) -> None:
        if self._is_playing:
            try:
                import winsound

                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
        self._is_playing = False
        self._is_scrubbing = False
        self.bridge_badge_var.set("DETENIDO")
        self.trans_progress["value"] = 0
        self.seek_var.set(0.0)

    def _on_scrub_start(self, _event: tk.Event[Any]) -> None:
        self._is_scrubbing = True

    def _on_scrub_end(self, _event: tk.Event[Any]) -> None:
        self._is_scrubbing = False
        if self._mix_result is None:
            return
        pct = float(self.seek_var.get())
        target = (pct / 100.0) * self._mix_result.duration_sec
        self._seek_to(target)

    def _on_seek_delta(self, delta_sec: float) -> None:
        if self._mix_result is None:
            return
        current = (
            time.monotonic() - self._play_started_at
            if self._is_playing
            else (self.seek_var.get() / 100.0) * self._mix_result.duration_sec
        )
        self._seek_to(current + delta_sec)

    def _on_jump_next_transition(self) -> None:
        if self._mix_result is None:
            return
        current = (
            time.monotonic() - self._play_started_at
            if self._is_playing
            else (self.seek_var.get() / 100.0) * self._mix_result.duration_sec
        )
        target = find_next_transition_time(self._mix_result.timeline, current)
        if target is None:
            self._log("[Audio] No quedan transiciones posteriores en el set.")
            return
        self._seek_to(target)

    def _seek_to(self, target_sec: float) -> None:
        if self._mix_result is None:
            return
        total = max(self._mix_result.duration_sec, 0.1)
        clamped = max(0.0, min(total - 0.5, target_sec))
        try:
            import winsound

            winsound.PlaySound(None, winsound.SND_PURGE)
            if clamped <= 0.05:
                play_file = self._mix_result.output_path
                actual_sec = 0.0
            else:
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                seek_wav = DATA_DIR / "live_seek.wav"
                actual_sec = slice_wav_from_second(self._mix_result.output_path, seek_wav, clamped)
                play_file = seek_wav
            winsound.PlaySound(str(play_file), winsound.SND_FILENAME | winsound.SND_ASYNC)
        except Exception as exc:
            self._log(f"[Audio] Error al adelantar a {format_mmss(clamped)}: {exc}")
            return

        self._play_started_at = time.monotonic() - actual_sec
        self._is_playing = True
        self._update_live_decks()

    def _update_live_decks(self) -> None:
        if not self._is_playing or self._mix_result is None:
            return

        elapsed = time.monotonic() - self._play_started_at
        total = max(self._mix_result.duration_sec, 0.001)
        if elapsed >= total:
            self._on_stop_playback()
            self.clock_var.set(f"{format_mmss(total)} / {format_mmss(total)}")
            return

        self.clock_var.set(f"{format_mmss(elapsed)} / {format_mmss(total)}")
        if not self._is_scrubbing:
            self.seek_var.set(min(100.0, (elapsed / total) * 100.0))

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
            progress = max(0.0, min(1.0, (elapsed - seg.start_sec) / seg_dur))
            if seg.strategy == TransitionStrategy.ACAPELLA_OUT:
                self._current_stem_levels = {
                    "vocals": 0.92 - 0.3 * progress,
                    "drums": 0.65 + 0.25 * progress,
                    "bass": 0.35 + 0.55 * progress,
                    "other": 0.30 + 0.45 * progress,
                }
            elif seg.strategy == TransitionStrategy.DRUM_ROLL_CUT:
                self._current_stem_levels = {
                    "vocals": 0.25 if progress < 0.5 else 0.85,
                    "drums": 0.95,
                    "bass": 0.10 if progress < 0.5 else 0.90,
                    "other": 0.30 if progress < 0.5 else 0.80,
                }
            else:
                self._current_stem_levels = {
                    "vocals": 0.55,
                    "drums": 0.88,
                    "bass": 0.82 if progress > 0.7 else 0.68,
                    "other": 0.74,
                }
        else:
            next_track = self._next_track_after(seg.track_a)
            self._set_deck_b(next_track)
            self.bridge_badge_var.set("REPRODUCIENDO DECK A")
            self.bridge_badge_lbl.configure(fg=ACCENT_A)
            self.trans_progress["value"] = 0
            self._current_stem_levels = {
                "vocals": 0.72,
                "drums": 0.85,
                "bass": 0.78,
                "other": 0.70,
            }

    def _open_nn_monitor(self) -> None:
        if self._nn_window is not None and self._nn_window.winfo_exists():
            self._nn_window.lift()
            self._nn_window.focus_force()
            return
        self._nn_window = NeuralNetworkMonitorWindow(self.root, self._get_nn_monitor_state)

    def _get_nn_monitor_state(self) -> dict[str, Any]:
        preferred = None if self.device_var.get() == "auto" else self.device_var.get()
        snap = get_neural_net_snapshot(self.db, self.model_name, preferred)
        return {
            "model": snap["model"],
            "device": snap["device"],
            "total": snap["total_tracks"],
            "cached": snap["cached_stems"],
            "status": self.nn_status_var.get(),
            "busy": self._busy,
            "playing": self._is_playing,
            "stem_levels": dict(self._current_stem_levels),
        }

    def _next_track_after(self, current: TrackMetadata) -> TrackMetadata | None:
        for idx, step in enumerate(self._plan):
            if step.track.file_hash == current.file_hash and idx + 1 < len(self._plan):
                return self._plan[idx + 1].track
        return None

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
                result, play_after = payload
                self._log(f"[Exportado] {result.output_path.name} ({result.duration_sec:.1f}s)")
                self._refresh_library_and_nn()
                if play_after:
                    self._start_playback(result)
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
        self._on_stop_playback()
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
