"""Construcción de los widgets de la ventana principal.

`StudioLayoutMixin` solo crea y coloca widgets; los callbacks (`_on_*`) y el
estado (`*_var`) los aporta `StemMixerGUI`, que hereda de él.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any

from src.config import ALLOWED_TRANSITION_BARS, AVAILABLE_DEMUCS_MODELS
from src.gui_theme import (
    ACCENT_A,
    ACCENT_B,
    ACCENT_NN,
    ACCENT_WARN,
    BG_CARD,
    BG_DARK,
    BG_ELEVATED,
    FG_MUTED,
    FG_PRIMARY,
)
from src.mixer import TransitionStrategy


class StudioLayoutMixin:
    """Maqueta la ventana: decks, waveform, playlist, monitor y log."""

    root: tk.Tk
    bars_var: tk.StringVar
    brain_decides_var: tk.BooleanVar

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
        # Controles de playlist: Subir/Bajar, Forzar Estrategia y Previsualizar Cruce.
        # Se empaquetan abajo antes que la tabla para que nunca queden fuera de la
        # ventana cuando la pantalla no es muy alta (la tabla es la que se encoge).
        pl_ctrl = tk.Frame(pl_card, bg=BG_CARD)
        pl_ctrl.pack(side=tk.BOTTOM, fill=tk.X, pady=(6, 0))
        self.tree.pack(fill=tk.BOTH, expand=True)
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
        tk.Checkbutton(
            pl_ctrl,
            text="La red decide",
            variable=self.brain_decides_var,
            bg=BG_CARD,
            fg=FG_MUTED,
            selectcolor=BG_ELEVATED,
            activebackground=BG_CARD,
            font=("Segoe UI", 8),
        ).pack(side=tk.LEFT, padx=(4, 0))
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
            values=("auto", "cuda", "mps", "cpu", "openvino-gpu", "openvino-cpu"),
            state="readonly",
            width=12,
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
