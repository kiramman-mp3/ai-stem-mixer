"""Interfaz gráfica de AI Stem-Mixer: pasos guiados, reproductor y exportación."""

from __future__ import annotations

import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any, Callable

from PIL import ImageTk

from src.analyzer import AudioAnalyzer
from src.artwork import load_cover_image
from src.config import (
    DEFAULT_DB_PATH,
    DEFAULT_STEMS_CACHE_DIR,
    DEFAULT_TRANSITION_BARS,
)
from src.db import DatabaseManager, TrackMetadata
from src.dj_brain import DJBrainService, verify_neural_networks
from src.gui_helpers import (
    find_active_segment,
    find_next_transition_time,
    format_mmss,
    get_neural_net_snapshot,
    rebuild_plan_edges,
    sample_real_stem_levels,
)
from src.gui_layout import StudioLayoutMixin
from src.gui_text import (
    DEVICE_CHOICES,
    STRATEGY_CHOICES,
    Choice,
    choice_help,
    choice_label,
    key_label,
    song_title,
    strategy_label,
)
from src.gui_theme import ACCENT_A, ACCENT_B, ACCENT_NN, ACCENT_WARN, BG_DARK, TRANSITION_ZONE
from src.gui_tutorial import TutorialMixin
from src.housekeeping import clear_preview_dir, preview_path
from src.mixer import MixRenderResult, StemMixer, TransitionStrategy
from src.nn_monitor import NeuralNetworkMonitorWindow
from src.player import RealtimeAudioPlayer, compute_waveform_peaks
from src.separator import StemSeparator, stems_exist_on_disk
from src.sequencer import PlaylistSequencer, SequencedStep
from src.settings import AppSettings, load_settings, save_settings


def enable_dpi_awareness() -> None:
    """Pide a Windows píxeles reales para que la interfaz no se vea borrosa.

    Sin esto, con el escalado de pantalla al 125 % o 150 % Windows dibuja la app a
    96 DPI y la estira como una imagen. Debe llamarse antes de crear `tk.Tk()`.
    """
    if sys.platform != "win32":
        return
    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # por monitor
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


def available_device_choices() -> tuple[Choice, ...]:
    """Opciones de «Con qué hacerlo» que de verdad funcionan en este equipo."""
    from src.openvino_demucs import openvino_devices_available

    usable = {"auto", "cpu", *openvino_devices_available()}
    try:
        import torch

        if torch.cuda.is_available():
            usable.add("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            usable.add("mps")
    except ImportError:
        pass
    return tuple(c for c in DEVICE_CHOICES if c.value in usable)


class StemMixerGUI(StudioLayoutMixin, TutorialMixin):
    """Ventana principal de AI Stem-Mixer: estado, eventos, render y reproducción."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        cache_dir: Path | str = DEFAULT_STEMS_CACHE_DIR,
        settings_path: Path | None = None,
    ) -> None:
        self.db = DatabaseManager(db_path)
        self.cache_dir = Path(cache_dir)
        self._settings_path = settings_path
        self.settings: AppSettings = load_settings(settings_path)
        self.model_name = self.settings.model
        self._brain = DJBrainService()
        self.device_choices = available_device_choices()

        enable_dpi_awareness()
        self.root = tk.Tk()
        self.ui_scale = max(1.0, self.root.winfo_fpixels("1i") / 96.0)
        self.root.title("AI Stem-Mixer — Tu DJ automático")
        screen_w, screen_h = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        width = min(self.S(1320), screen_w - self.S(40))
        height = min(self.S(860), screen_h - self.S(80))
        self.root.geometry(f"{width}x{height}+{(screen_w - width) // 2}+{self.S(20)}")
        self.root.minsize(min(self.S(1100), width), min(self.S(700), height))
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
        self._exported = False
        self._nn_window: NeuralNetworkMonitorWindow | None = None
        self._last_vu_tick = 0
        self._save_job: str | None = None
        self._tutorial_index = None
        self._tutorial_widgets = []
        self.current_page = "home"
        self._current_stem_levels: dict[str, float] = {
            "vocals": 0.0,
            "drums": 0.0,
            "bass": 0.0,
            "other": 0.0,
        }

        s = self.settings
        default_folder = s.music_folder or (
            str(Path.cwd() / "music_test") if (Path.cwd() / "music_test").is_dir() else ""
        )
        valid_devices = {c.value for c in self.device_choices}
        self.folder_var = tk.StringVar(value=default_folder)
        self.model_var = tk.StringVar(value=s.model)
        self.device_var = tk.StringVar(value=s.device if s.device in valid_devices else "auto")
        self.strategy_var = tk.StringVar(value="auto")
        self.bars_var = tk.StringVar(value=str(s.transition_bars or DEFAULT_TRANSITION_BARS))
        self.brain_decides_var = tk.BooleanVar(value=s.brain_decides)
        self.volume_var = tk.DoubleVar(value=s.volume)
        self.nn_status_var = tk.StringVar(value="Listo")
        self.nn_device_var = tk.StringVar(value="")
        self.nn_cache_var = tk.StringVar(value="")
        self.bridge_badge_var = tk.StringVar(value="Sin reproducir")
        self.clock_var = tk.StringVar(value="00:00 / 00:00")
        self.deck_a_title_var = tk.StringVar(value="Sin canción")
        self.deck_a_meta_var = tk.StringVar(value="")
        self.deck_b_title_var = tk.StringVar(value="—")
        self.deck_b_meta_var = tk.StringVar(value="")

        self._configure_styles()
        self._build_layout()
        for var in (
            self.folder_var,
            self.model_var,
            self.device_var,
            self.bars_var,
            self.brain_decides_var,
            self.volume_var,
        ):
            var.trace_add("write", lambda *_a: self._schedule_save())
        self._update_brain_status()
        self._refresh_library_and_nn()
        self._on_plan_select()
        self.root.after(100, self._poll_ui_loop)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        if not s.tutorial_done:
            self.root.after(700, self._start_tutorial)

    # ------------------------------------------------------------------ ajustes
    def _schedule_save(self) -> None:
        if self._save_job is not None:
            self.root.after_cancel(self._save_job)
        self._save_job = self.root.after(400, self._save_settings)

    def _save_settings(self) -> None:
        self._save_job = None
        s = self.settings
        s.music_folder = self.folder_var.get()
        s.model = self.model_var.get()
        s.device = self.device_var.get()
        s.transition_bars = int(self.bars_var.get())
        s.brain_decides = bool(self.brain_decides_var.get())
        s.volume = float(self.volume_var.get())
        save_settings(s, self._settings_path)

    def _on_tutorial_finished(self) -> None:
        self.settings.tutorial_done = True
        self._save_settings()
        self._update_progress_marks()

    def _update_brain_status(self) -> None:
        if self._brain.validated:
            text = (
                "La IA eligió mejor que las reglas con tu música en una prueba con canciones "
                "que no había visto, así que puede decidir si marcas esta opción."
            )
        elif self._brain.is_trained:
            text = (
                "La IA aún no ha demostrado elegir mejor que las reglas con tu música; aunque "
                "marques esta opción, seguirán decidiendo las reglas."
            )
        else:
            text = "La IA todavía no está entrenada; deciden las reglas."
        self.brain_status_var.set(text)

    # --------------------------------------------------------------- utilidades
    def _log(self, message: str) -> None:
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.insert(tk.END, f"{message}\n")
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def _status(self, message: str, color: str = ACCENT_NN) -> None:
        self.nn_status_var.set(message)
        self.status_dot.configure(fg=color)

    def _set_busy(self, busy: bool, message: str | None = None) -> None:
        self._busy = busy
        if busy:
            self.nn_progress.pack(side=tk.LEFT)
            self.nn_progress.start(12)
            self._status(message or "Trabajando…", ACCENT_WARN)
        else:
            self.nn_progress.stop()
            self.nn_progress.pack_forget()
        for btn in (self.btn_analyze, self.btn_create_mix, self.btn_preview):
            btn.configure(state=tk.DISABLED if busy else tk.NORMAL)

    def _elapsed(self) -> float:
        return self._player.current_time_sec if self._player.is_loaded else 0.0

    def _get_cover_photo(self, track: TrackMetadata | None) -> ImageTk.PhotoImage:
        size = self.S(170)
        key = "__empty__" if track is None else track.file_hash
        if key not in self._cover_cache:
            if track is None:
                img = load_cover_image(Path("__empty__.wav"), size=size, title="DJ")
            else:
                img = load_cover_image(track.file_path, size=size, title=track.file_name)
            self._cover_cache[key] = ImageTk.PhotoImage(img)
        return self._cover_cache[key]

    @staticmethod
    def _track_meta(track: TrackMetadata) -> str:
        return f"{track.bpm:.0f} BPM  ·  {key_label(track.key_musical)}"

    def _set_deck_a(self, track: TrackMetadata | None) -> None:
        self.deck_a_cover_lbl.configure(image=self._get_cover_photo(track))
        self.deck_a_title_var.set(song_title(track.file_name) if track else "Sin canción")
        self.deck_a_meta_var.set(self._track_meta(track) if track else "")

    def _set_deck_b(self, track: TrackMetadata | None) -> None:
        self.deck_b_cover_lbl.configure(image=self._get_cover_photo(track))
        self.deck_b_title_var.set(song_title(track.file_name) if track else "—")
        self.deck_b_meta_var.set(self._track_meta(track) if track else "")

    # ------------------------------------------------------- biblioteca y plan
    def _render_library_rows(self) -> tuple[int, int]:
        tree = self.library_tree
        tree.delete(*tree.get_children())
        tracks = sorted(self.db.list_tracks(), key=lambda t: t.file_name.lower())
        ready = 0
        for t in tracks:
            has_stems = stems_exist_on_disk(self.db.get_stems_by_hash(t.file_hash))
            ready += has_stems
            tree.insert(
                "",
                tk.END,
                iid=t.file_hash,
                values=(
                    song_title(t.file_name),
                    f"{t.bpm:.0f}",
                    key_label(t.key_musical),
                    "✓ Lista" if has_stems else "Falta preparar",
                ),
                tags=() if has_stems else ("pending",),
            )
        total = len(tracks)
        if total == 0:
            self.library_summary_var.set("Aún no hay canciones")
        else:
            self.library_summary_var.set(f"{ready} de {total} canciones listas")
        return ready, total

    def _render_tree_rows(self) -> None:
        self.tree.delete(*self.tree.get_children())
        tracks = [s.track for s in self._plan]
        for idx, t in enumerate(tracks, start=1):
            tags: tuple[str, ...] = ()
            if idx < len(tracks):
                override = self._strategy_overrides.get((t.file_hash, tracks[idx].file_hash))
                label = strategy_label(override.value if override else "auto")
                if override:
                    tags = ("override",)
            else:
                label = "— (última canción)"
            self.tree.insert(
                "",
                tk.END,
                iid=t.file_hash,
                values=(idx, song_title(t.file_name), f"{t.bpm:.0f}", key_label(t.key_musical),
                        label),
                tags=tags,
            )
        if not self._player.is_playing:
            self._set_deck_a(tracks[0] if tracks else None)
            self._set_deck_b(tracks[1] if len(tracks) > 1 else None)

    def _refresh_library_and_nn(self, keep_order: bool = False) -> None:
        preferred = None if self.device_var.get() == "auto" else self.device_var.get()
        snap = get_neural_net_snapshot(self.db, self.model_name, preferred)
        device = str(snap["device"])
        self.nn_device_var.set(f"Preparación con: {choice_label(DEVICE_CHOICES, device)}")
        self.nn_cache_var.set(f"{snap['cached_stems']}/{snap['total_tracks']} canciones listas")
        if not keep_order or not self._plan:
            tracks = self.db.list_tracks()
            ready = [
                t for t in tracks if stems_exist_on_disk(self.db.get_stems_by_hash(t.file_hash))
            ]
            self._plan = PlaylistSequencer().sequence(ready) if ready else []
        self._render_library_rows()
        self._render_tree_rows()
        self._update_progress_marks()

    def _update_progress_marks(self) -> None:
        tracks = self.db.list_tracks()
        total = len(tracks)
        ready = len(self._plan)
        done = {
            "library": total > 0 and ready == total,
            "mix": self._mix_result is not None,
            "listen": self._mix_result is not None and self._player.is_loaded,
            "export": self._exported,
        }
        next_step = next((p for p in ("library", "mix", "listen", "export") if not done[p]), None)
        for page, is_done in done.items():
            state = "done" if is_done else "next" if page == next_step else "todo"
            self._set_nav_state(page, state)

        self.home_step_vars["library"].set(
            "Sin canciones todavía" if total == 0 else f"{ready} de {total} canciones listas"
        )
        self.home_step_vars["mix"].set(
            "Mezcla creada" if done["mix"]
            else f"{ready} canciones en orden" if ready > 1 else "Necesita 2 canciones listas"
        )
        self.home_step_vars["listen"].set("Sonando" if self._player.is_playing else "")
        self.home_step_vars["export"].set("Exportado" if self._exported else "")
        cta = {
            "library": "Empezar: elegir mi música",
            "mix": "Continuar: preparar la mezcla",
            "listen": "Continuar: escuchar",
            "export": "Continuar: exportar",
            None: "Volver a escuchar la mezcla",
        }
        self._home_target = next_step or "listen"
        self.home_cta_var.set(cta[next_step])
        if self._mix_result is not None:
            self.listen_empty.pack_forget()
        if not self._busy and not self._player.is_playing:
            if total == 0:
                self._status("Elige una carpeta con música para empezar")
            elif ready < total:
                self._status(f"Faltan {total - ready} canciones por preparar", ACCENT_WARN)
            else:
                self._status("Todo listo para mezclar")

    def _on_home_cta(self) -> None:
        self.show_page(getattr(self, "_home_target", "library"))

    def _selected_plan_index(self) -> int | None:
        sel = self.tree.selection()
        if not sel:
            return None
        for idx, step in enumerate(self._plan):
            if step.track.file_hash == sel[0]:
                return idx
        return None

    def _selected_pair(self) -> tuple[str, str] | None:
        idx = self._selected_plan_index()
        if idx is None or idx >= len(self._plan) - 1:
            return None
        return self._plan[idx].track.file_hash, self._plan[idx + 1].track.file_hash

    def _on_plan_select(self) -> None:
        idx = self._selected_plan_index()
        pair = self._selected_pair()
        if pair is None or idx is None:
            self.pair_var.set(
                "Selecciona una canción de la lista (que no sea la última) para ver cómo pasa "
                "a la siguiente."
            )
            self.strategy_var.set("auto")
        else:
            a, b = self._plan[idx].track, self._plan[idx + 1].track
            self.pair_var.set(f"De  «{song_title(a.file_name)}»\na    «{song_title(b.file_name)}»")
            override = self._strategy_overrides.get(pair)
            self.strategy_var.set(override.value if override else "auto")
        self.strategy_help_var.set(choice_help(STRATEGY_CHOICES, self.strategy_var.get()))

    def _on_strategy_changed(self) -> None:
        value = self.strategy_var.get()
        self.strategy_help_var.set(choice_help(STRATEGY_CHOICES, value))
        pair = self._selected_pair()
        if pair is None:
            self._status("Selecciona primero una canción de la lista", ACCENT_WARN)
            return
        if value == "auto":
            self._strategy_overrides.pop(pair, None)
        else:
            self._strategy_overrides[pair] = TransitionStrategy(value)
        self._render_tree_rows()
        self.tree.selection_set(pair[0])
        self._log(f"[Transición] {pair[0][:8]} -> {value}")

    def _move_selected(self, delta: int) -> None:
        idx = self._selected_plan_index()
        if idx is None:
            self._status("Selecciona primero una canción de la lista", ACCENT_WARN)
            return
        new_idx = idx + delta
        if not (0 <= new_idx < len(self._plan)):
            return
        tracks = [s.track for s in self._plan]
        tracks[idx], tracks[new_idx] = tracks[new_idx], tracks[idx]
        self._plan = rebuild_plan_edges(tracks)
        self._render_tree_rows()
        self.tree.selection_set(tracks[new_idx].file_hash)

    def _on_auto_order(self) -> None:
        self._refresh_library_and_nn(keep_order=False)
        self._status("Orden automático restaurado")

    # ----------------------------------------------------------------- tareas
    def _on_select_folder(self) -> None:
        chosen = filedialog.askdirectory(initialdir=self.folder_var.get() or str(Path.home()))
        if chosen:
            self.folder_var.set(chosen)
            self._log(f"[carpeta] {chosen}")
            self._status("Carpeta elegida. Ahora pulsa «Analizar y preparar».")

    def _on_device_changed(self, _event: Any = None) -> None:
        self._refresh_library_and_nn(keep_order=True)

    def _on_model_changed(self, _event: Any = None) -> None:
        self.model_name = self.model_var.get()
        self._refresh_library_and_nn(keep_order=True)
        self._log(f"[Demucs] Modelo seleccionado: {self.model_name}")

    def _on_scan_clicked(self) -> None:
        if self._busy:
            return
        folder = Path(self.folder_var.get())
        if not folder.is_dir():
            messagebox.showerror(
                "Carpeta no encontrada",
                "Elige primero una carpeta que exista con «Elegir carpeta…».",
            )
            return
        self._set_busy(True, "Analizando canciones…")
        preferred = None if self.device_var.get() == "auto" else self.device_var.get()

        def worker() -> None:
            try:
                local_db = DatabaseManager(self.db.db_path)
                analyzer = AudioAnalyzer(local_db)
                self._events.put(("log", f"[DSP] Escaneando {folder}..."))
                scan_res = analyzer.scan_directory(
                    folder,
                    on_progress=lambda p, st: self._events.put(
                        ("progress", (f"Analizando «{song_title(p.name)}»…", f"  {p.name}: {st}"))
                    ),
                )
                sep = StemSeparator(
                    db=local_db,
                    cache_dir=self.cache_dir,
                    model_name=self.model_name,
                    device=preferred,
                )
                self._events.put(("nn_status", "Preparando separación (la primera vez tarda)…"))
                sep_res = sep.process_pending_tracks(
                    on_progress=lambda t, st: self._events.put(
                        (
                            "progress",
                            (
                                f"Separando «{song_title(t.file_name)}»…",
                                f"  [Demucs] {t.file_name}: {st}",
                            ),
                        )
                    )
                )
                self._events.put(
                    (
                        "scan_done",
                        f"{scan_res.analyzed} canciones nuevas analizadas, "
                        f"{scan_res.upgraded} actualizadas y "
                        f"{sep_res.separated} preparadas",
                    )
                )
            except Exception as exc:
                self._events.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _mixer_factory(self) -> Callable[[DatabaseManager], StemMixer]:
        """Lee los ajustes en el hilo de Tk y devuelve cómo crear el mixer en un hilo.

        Las variables de Tk no se pueden leer desde los hilos de trabajo.
        """
        bars = int(self.bars_var.get())
        brain_decides = bool(self.brain_decides_var.get())
        brain = self._brain

        def build(db: DatabaseManager) -> StemMixer:
            return StemMixer(db, brain=brain, transition_bars=bars, brain_decides=brain_decides)

        return build

    def _on_preview_transition(self) -> None:
        if self._busy:
            return
        idx = self._selected_plan_index()
        if idx is None:
            idx = 0
        if len(self._plan) < 2 or idx >= len(self._plan) - 1:
            messagebox.showinfo(
                "Elige una canción",
                "Selecciona una canción que tenga otra detrás para escuchar su transición.",
            )
            return
        step_a, step_b = self._plan[idx], self._plan[idx + 1]
        override = self._strategy_overrides.get((step_a.track.file_hash, step_b.track.file_hash))
        self._on_stop_playback()
        self._set_busy(True, "Preparando la transición…")
        out_wav = preview_path("transition_preview.wav")

        new_mixer = self._mixer_factory()

        def worker() -> None:
            try:
                mixer = new_mixer(DatabaseManager(self.db.db_path))
                res = mixer.render_transition_preview(
                    step_a, step_b, out_wav, strategy_override=override
                )
                peaks = compute_waveform_peaks(res.output_path, num_bins=260)
                self._events.put(("mix_done", (res, peaks, True)))
            except Exception as exc:
                self._events.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _render_and_start(self, out_path: Path, play_after: bool) -> None:
        if self._busy:
            return
        if len(self._plan) < 2:
            messagebox.showinfo(
                "Faltan canciones",
                "Necesitas al menos dos canciones preparadas. Ve a «Tu música» y pulsa "
                "«Analizar y preparar».",
            )
            self.show_page("library")
            return
        self._set_busy(True, "Creando la mezcla…")
        plan_copy = list(self._plan)
        overrides_copy = dict(self._strategy_overrides)
        total = len(plan_copy) - 1

        new_mixer = self._mixer_factory()

        def worker() -> None:
            try:
                mixer = new_mixer(DatabaseManager(self.db.db_path))
                done = {"n": 0}

                def progress(msg: str) -> None:
                    friendly = None
                    if "->" in msg:
                        done["n"] += 1
                        step = min(done["n"], total)
                        friendly = f"Creando la mezcla: transición {step} de {total}…"
                    self._events.put(("progress", (friendly, f"[Mixer] {msg}")))

                result = mixer.render_mix(
                    plan_copy, out_path, on_progress=progress, strategy_overrides=overrides_copy
                )
                peaks = compute_waveform_peaks(result.output_path, num_bins=360)
                self._events.put(("mix_done", (result, peaks, play_after)))
            except Exception as exc:
                self._events.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_mix_and_play(self) -> None:
        self._on_stop_playback()
        self._render_and_start(preview_path("live_preview.wav"), play_after=True)

    def _on_export_mix(self) -> None:
        if self._busy:
            self._status("Espera a que termine la tarea en curso", ACCENT_WARN)
            return
        target = filedialog.asksaveasfilename(
            defaultextension=".wav",
            filetypes=[("Audio WAV", "*.wav"), ("Audio FLAC (sin pérdida)", "*.flac")],
            initialfile="mi-sesion-ai-stem-mixer.wav",
        )
        if target:
            self._render_and_start(Path(target), play_after=False)

    def _export_order(self) -> list[TrackMetadata]:
        if self._plan:
            return [s.track for s in self._plan]
        return [s.track for s in PlaylistSequencer().sequence(self.db.list_tracks())]

    def _on_export_rekordbox(self) -> None:
        from src.rekordbox import write_rekordbox_xml

        tracks = self.db.list_tracks()
        if not tracks:
            messagebox.showinfo("Sin canciones", "Primero analiza tu música en «Tu música».")
            return
        target = filedialog.asksaveasfilename(
            defaultextension=".xml",
            filetypes=[("Rekordbox XML", "*.xml")],
            initialfile="ai-stem-mixer-rekordbox.xml",
        )
        if not target:
            return
        write_rekordbox_xml(Path(target), tracks, self._export_order())
        self._exported = True
        self._update_progress_marks()
        messagebox.showinfo(
            "Listo para Rekordbox",
            f"Se exportaron {len(tracks)} canciones a:\n{target}\n\nEn Rekordbox: Preferencias › "
            "Avanzado › Base de datos › rekordbox xml, y elige este archivo.",
        )

    def _on_export_serato(self) -> None:
        if self._busy:
            return
        order = self._export_order()
        if not order:
            messagebox.showinfo("Sin canciones", "Primero analiza tu música en «Tu música».")
            return
        target = filedialog.askdirectory(title="Elige una carpeta NUEVA para las copias")
        if not target:
            return
        self._set_busy(True, "Copiando canciones para Serato…")

        def worker() -> None:
            try:
                from src.serato import export_serato_copies

                written, warnings = export_serato_copies(
                    order,
                    Path(target),
                    on_progress=lambda m: self._events.put(("progress", (None, f"[Serato] {m}"))),
                )
                for warning in warnings:
                    self._events.put(("log", f"[Serato] {warning}"))
                self._events.put(
                    (
                        "export_done",
                        f"Se copiaron {len(written)} canciones a:\n{target}\n\nArrastra esa "
                        "carpeta a Serato. Ordénala por nombre para seguir la sesión.",
                    )
                )
            except Exception as exc:
                self._events.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------- reproductor
    def _start_playback(self, result: MixRenderResult, peaks: list[float]) -> None:
        self._mix_result = result
        self._waveform_peaks = peaks
        try:
            self._player.load(result.output_path)
            self._player.set_volume(float(self.volume_var.get()) / 100.0)
            self._player.play()
            self._btn_pause.configure(text="⏸ Pausar")
        except Exception as exc:
            self._log(f"[Audio] Error al iniciar reproducción: {exc}")
            self._status("No se pudo reproducir el audio", ACCENT_WARN)
        self._draw_waveform(0.0)
        self._update_progress_marks()

    def _on_toggle_pause(self) -> None:
        if not self._player.is_loaded:
            if self._mix_result is None:
                self.show_page("mix")
                self._status("Crea primero la mezcla en «Preparar la mezcla»", ACCENT_WARN)
                return
            self._start_playback(self._mix_result, self._waveform_peaks)
            return
        now_playing = self._player.toggle_pause()
        self._btn_pause.configure(text="⏸ Pausar" if now_playing else "▶ Reanudar")
        if not now_playing:
            self.bridge_badge_var.set("En pausa")

    def _on_stop_playback(self) -> None:
        self._player.stop()
        self._is_scrubbing = False
        self._btn_pause.configure(text="▶ Reproducir")
        self.bridge_badge_var.set("Detenido")
        self.trans_progress["value"] = 0
        self.seek_var.set(0.0)
        self._draw_waveform(0.0)

    def _on_waveform_click(self, event: tk.Event[Any]) -> None:
        if self._mix_result is None:
            return
        if not self._player.is_loaded:
            self._start_playback(self._mix_result, self._waveform_peaks)
        w = max(1, self.wave_canvas.winfo_width())
        self._seek_to(max(0.0, min(1.0, event.x / float(w))) * self._mix_result.duration_sec)

    def _on_scrub_start(self, _event: tk.Event[Any]) -> None:
        self._is_scrubbing = True

    def _on_scrub_end(self, _event: tk.Event[Any]) -> None:
        self._is_scrubbing = False
        if self._mix_result is None:
            return
        self._seek_to((float(self.seek_var.get()) / 100.0) * self._mix_result.duration_sec)

    def _on_seek_delta(self, delta_sec: float) -> None:
        if self._mix_result is None or not self._player.is_loaded:
            return
        self._seek_to(self._player.current_time_sec + delta_sec)

    def _on_jump_next_transition(self) -> None:
        if self._mix_result is None or not self._player.is_loaded:
            return
        target = find_next_transition_time(self._mix_result.timeline, self._player.current_time_sec)
        if target is None:
            self._status("No quedan más transiciones en la sesión")
            return
        self._seek_to(target)

    def _seek_to(self, target_sec: float) -> None:
        if self._mix_result is None or not self._player.is_loaded:
            return
        self._player.seek(target_sec)
        if not self._player.is_playing and not self._player.is_paused:
            self._player.play()
            self._btn_pause.configure(text="⏸ Pausar")
        self._update_live_decks()

    def _draw_waveform(self, elapsed_sec: float) -> None:
        c = self.wave_canvas
        c.delete("all")
        w = max(c.winfo_width(), 360)
        h = max(c.winfo_height(), self.S(90))
        mid_y = h / 2.0
        total = self._mix_result.duration_sec if self._mix_result else 0.0
        if self._mix_result and total > 0.0:
            for seg in self._mix_result.timeline:
                if seg.is_transition:
                    x1 = (seg.start_sec / total) * w
                    x2 = (seg.end_sec / total) * w
                    c.create_rectangle(x1, 0, x2, h, fill=TRANSITION_ZONE, outline="")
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
            c.create_line(x, mid_y - half_h, x, mid_y + half_h, fill=col,
                          width=max(1, int(bar_w) - 1))
        if total > 0.0:
            px = play_ratio * w
            c.create_line(px, 0, px, h, fill=ACCENT_B, width=self.S(2))

    def _update_live_decks(self) -> None:
        if self._mix_result is None or not self._player.is_loaded:
            return
        elapsed = self._player.current_time_sec
        total = max(self._mix_result.duration_sec, 0.001)
        self.clock_var.set(f"{format_mmss(elapsed)} / {format_mmss(total)}")
        if not self._is_scrubbing:
            self.seek_var.set(min(100.0, (elapsed / total) * 100.0))
        if self.current_page == "listen":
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
            self.bridge_badge_var.set(f"Transición: {strategy_label(seg.strategy.value)}")
            self.bridge_badge_lbl.configure(fg=ACCENT_B)
            seg_dur = max(seg.end_sec - seg.start_sec, 0.001)
            pct = ((elapsed - seg.start_sec) / seg_dur) * 100.0
            self.trans_progress["value"] = max(0.0, min(100.0, pct))
        else:
            self._set_deck_b(self._next_track_after(seg.track_a))
            self.bridge_badge_var.set("Sonando")
            self.bridge_badge_lbl.configure(fg=ACCENT_A)
            self.trans_progress["value"] = 0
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

    # ---------------------------------------------------------- monitor de IA
    def _run_verify_networks(self, report_cb: Any) -> None:
        try:
            rep = verify_neural_networks(
                weights_path=self._brain.weights_path,
                demucs_model=self.model_name,
            )
        except Exception as exc:
            report_cb(f"No se pudo verificar las redes: {exc}")
            return
        self._events.put(("log", f"[Verificación IA] {rep.summary}"))
        report_cb(rep.summary)

    def _run_train_brain(self, report_cb: Any) -> None:
        """Botón «Entrenar» del monitor (hilo de Tk): bloquea la app y lanza el hilo.

        El entrenamiento modifica la red que usan los renders, así que mientras
        dura no se puede analizar ni mezclar; reproducir lo ya creado, sí.
        """
        if self._busy:
            report_cb("Espera a que termine la tarea en curso para entrenar la red.")
            return
        self._set_busy(True, "Entrenando la red con tus transiciones…")
        report_cb("Entrenando DeepDJTransitionNet con tus transiciones reales...")
        threading.Thread(target=self._train_brain_worker, args=(report_cb,), daemon=True).start()

    def _train_brain_worker(self, report_cb: Any) -> None:
        """Mide transiciones reales de la biblioteca y ajusta la red (hilo de trabajo).

        Cualquier fallo, incluido el de importar el módulo, encola `brain_failed`
        para que la app no quede bloqueada.
        """
        def progress(msg: str) -> None:
            self._events.put(("log", f"[DeepDJNet] {msg}"))
            report_cb(msg)

        try:
            from src.brain_training import (
                choose_pairs,
                collect_samples,
                outdated_message,
                outdated_tracks,
                train_on_real,
            )

            local_db = DatabaseManager(self.db.db_path)
            tracks = [
                t
                for t in local_db.list_tracks()
                if stems_exist_on_disk(local_db.get_stems_by_hash(t.file_hash))
            ]
            stale = outdated_tracks(tracks)
            if stale:
                raise RuntimeError(outdated_message(len(stale)))
            plan = [step.track for step in PlaylistSequencer().sequence(tracks)]
            pairs = choose_pairs(plan, tracks, max_pairs=24)
            progress(f"Midiendo {len(pairs)} pares reales (puede tardar varios minutos)...")
            mixer = StemMixer(local_db, transition_bars=DEFAULT_TRANSITION_BARS)
            cache = Path(self.db.db_path).resolve().parent / "brain_dataset.npz"
            samples = collect_samples(
                mixer, pairs, cache, on_progress=progress, brain=self._brain
            )
            report = train_on_real(self._brain, samples, on_progress=progress)
            progress(report.summary)
            self._events.put(("brain_trained", None))
        except Exception as exc:
            self._events.put(("brain_failed", str(exc)))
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
            "dj_validated": self._brain.validated,
        }

    # ------------------------------------------------------------------ eventos
    def _poll_ui_loop(self) -> None:
        while not self._events.empty():
            kind, payload = self._events.get_nowait()
            if kind == "log":
                self._log(str(payload))
            elif kind == "progress":
                friendly, technical = payload
                if friendly:
                    self._status(friendly, ACCENT_WARN)
                self._log(technical)
            elif kind == "nn_status":
                self._status(str(payload), ACCENT_WARN)
            elif kind == "scan_done":
                self._set_busy(False)
                self._log(f"[Listo] {payload}")
                self._refresh_library_and_nn()
                self._status(f"Listo: {payload}")
            elif kind == "mix_done":
                self._set_busy(False)
                result, peaks, play_after = payload
                self._log(f"[Exportado] {result.output_path.name} ({result.duration_sec:.1f}s)")
                for warning in result.quality_warnings:
                    self._log(f"[Calidad] {warning}")
                for dec in result.transitions:
                    if dec.brain_suggestion and dec.brain_suggestion != dec.strategy.value:
                        self._log(
                            f"[DeepDJNet] {dec.from_track} -> {dec.to_track}: se usó "
                            f"{dec.strategy.value}, la red sugería {dec.brain_suggestion}"
                        )
                self._refresh_library_and_nn(keep_order=True)
                if play_after:
                    self._start_playback(result, peaks)
                    self.show_page("listen")
                    self._status(f"Sonando: sesión de {format_mmss(result.duration_sec)}")
                else:
                    self._exported = True
                    self._update_progress_marks()
                    self._status("Mezcla guardada")
                    messagebox.showinfo(
                        "Mezcla guardada", f"Tu sesión está en:\n{result.output_path}"
                    )
            elif kind == "export_done":
                self._set_busy(False)
                self._exported = True
                self._update_progress_marks()
                self._status("Exportación terminada")
                messagebox.showinfo("Exportación terminada", str(payload))
            elif kind == "brain_trained":
                self._set_busy(False)
                self._update_brain_status()
                self._status("Entrenamiento de la red terminado")
            elif kind == "brain_failed":
                self._set_busy(False)
                self._log(f"[ERROR] Entrenamiento de DeepDJNet: {payload}")
                self._status("No se pudo entrenar la red (detalles en el registro)", ACCENT_WARN)
            elif kind == "error":
                self._set_busy(False)
                self._status("Algo salió mal (detalles en Ajustes › registro técnico)", "#ef4444")
                self._log(f"[ERROR] {payload}")
                messagebox.showerror("Algo salió mal", str(payload))

        self._update_live_decks()
        self.root.after(100, self._poll_ui_loop)

    def _on_close(self) -> None:
        if self._save_job is not None:
            self.root.after_cancel(self._save_job)
            self._save_settings()
        self._player.close()
        self.root.destroy()
        clear_preview_dir()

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
