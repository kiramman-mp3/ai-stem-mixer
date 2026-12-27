"""Construcción de los widgets de la ventana principal.

La ventana tiene un menú lateral con los pasos (Inicio, 1 Tu música, 2 Preparar la
mezcla, 3 Escuchar, 4 Exportar y Ajustes) y una barra de estado abajo. Cada paso
es una página. `StudioLayoutMixin` solo crea y coloca widgets; los callbacks
(`_on_*`) y el estado (`*_var`) los aporta `StemMixerGUI`, que hereda de él.

Todas las medidas en píxeles pasan por `S()`, que las escala con el DPI de la
pantalla para que la interfaz se vea nítida y del mismo tamaño en pantallas con
escalado (125 %, 150 %...).
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from tkinter import ttk
from typing import Any

from src.gui_text import (
    BARS_CHOICES,
    MODEL_CHOICES,
    STRATEGY_CHOICES,
    Choice,
    choice_label,
    choice_value,
)
from src.gui_theme import (
    ACCENT_A,
    ACCENT_B,
    ACCENT_DANGER,
    ACCENT_NN,
    ACCENT_PRIMARY,
    ACCENT_PRIMARY_HOVER,
    ACCENT_SUCCESS,
    BG_CARD,
    BG_DARK,
    BG_ELEVATED,
    BG_HOVER,
    BG_SIDEBAR,
    BORDER,
    FG_MUTED,
    FG_PRIMARY,
    FG_SUBTLE,
    FONT,
    FONT_MONO,
)

# (página, título en el menú, número de paso o None)
NAV_ITEMS: tuple[tuple[str, str, int | None], ...] = (
    ("home", "Inicio", None),
    ("library", "Tu música", 1),
    ("mix", "Preparar la mezcla", 2),
    ("listen", "Escuchar", 3),
    ("export", "Exportar", 4),
    ("settings", "Ajustes", None),
)

_BUTTON_KINDS = {
    "primary": (ACCENT_PRIMARY, ACCENT_PRIMARY_HOVER),
    "secondary": (BG_ELEVATED, BG_HOVER),
    "success": (ACCENT_SUCCESS, "#15803d"),
    "danger": (ACCENT_DANGER, "#b91c1c"),
    "ghost": (BG_CARD, BG_ELEVATED),
}


class StudioLayoutMixin:
    """Maqueta la ventana: menú de pasos, páginas y barra de estado."""

    root: tk.Tk
    ui_scale: float
    device_choices: tuple[Choice, ...]
    current_page: str

    # ----------------------------------------------------------------- utilidades
    def S(self, value: float) -> int:  # noqa: N802 - nombre corto a propósito
        """Píxeles lógicos (a 96 DPI) -> píxeles reales de esta pantalla."""
        return max(1, int(round(value * self.ui_scale)))

    def _make_btn(
        self,
        parent: tk.Widget,
        text: str,
        cmd: Callable[[], Any],
        kind: str = "secondary",
        big: bool = False,
    ) -> tk.Button:
        bg, hover = _BUTTON_KINDS.get(kind, _BUTTON_KINDS["secondary"])
        btn = tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg=FG_PRIMARY,
            activebackground=hover,
            activeforeground=FG_PRIMARY,
            disabledforeground=FG_SUBTLE,
            relief=tk.FLAT,
            bd=0,
            highlightthickness=0,
            padx=self.S(18 if big else 12),
            pady=self.S(10 if big else 6),
            cursor="hand2",
            font=(FONT, 11 if big else 10, "bold"),
        )
        btn.bind("<Enter>", lambda _e: btn.configure(bg=hover))
        btn.bind("<Leave>", lambda _e: btn.configure(bg=bg))
        return btn

    def _card(self, parent: tk.Widget, title: str | None = None, pad: int = 18) -> tk.Frame:
        card = tk.Frame(
            parent,
            bg=BG_CARD,
            padx=self.S(pad),
            pady=self.S(pad - 2),
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        if title:
            tk.Label(
                card, text=title, bg=BG_CARD, fg=FG_PRIMARY, font=(FONT, 12, "bold"), anchor="w"
            ).pack(fill=tk.X, pady=(0, self.S(6)))
        return card

    def _text(
        self,
        parent: tk.Widget,
        text: str = "",
        variable: tk.StringVar | None = None,
        size: int = 10,
        color: str = FG_MUTED,
        bold: bool = False,
        wrap: int = 640,
        bg: str = BG_CARD,
    ) -> tk.Label:
        label = tk.Label(
            parent,
            text=text,
            textvariable=variable,  # type: ignore[arg-type]
            bg=bg,
            fg=color,
            font=(FONT, size, "bold" if bold else "normal"),
            justify=tk.LEFT,
            anchor="w",
            wraplength=self.S(wrap),
        )
        # El texto se ajusta al ancho real que le da su contenedor
        label.bind(
            "<Configure>",
            lambda e: label.configure(wraplength=max(self.S(80), e.width - self.S(4))),
        )
        return label

    def _page_header(self, page: tk.Frame, title: str, subtitle: str) -> None:
        tk.Label(
            page, text=title, bg=BG_DARK, fg=FG_PRIMARY, font=(FONT, 20, "bold"), anchor="w"
        ).pack(fill=tk.X)
        tk.Label(
            page,
            text=subtitle,
            bg=BG_DARK,
            fg=FG_MUTED,
            font=(FONT, 11),
            anchor="w",
            justify=tk.LEFT,
            wraplength=self.S(860),
        ).pack(fill=tk.X, pady=(self.S(2), self.S(16)))

    def _choice_combo(
        self,
        parent: tk.Widget,
        choices: tuple[Choice, ...],
        value_var: tk.StringVar,
        width: int = 30,
        on_change: Callable[[], None] | None = None,
    ) -> ttk.Combobox:
        """Desplegable que muestra nombres sencillos y guarda el valor interno."""
        label_var = tk.StringVar(value=choice_label(choices, value_var.get()))
        combo = ttk.Combobox(
            parent,
            textvariable=label_var,
            values=[c.label for c in choices],
            state="readonly",
            width=width,
            style="Dark.TCombobox",
            font=(FONT, 10),
        )

        def changed(_event: Any = None) -> None:
            value_var.set(choice_value(choices, label_var.get()))
            combo.selection_clear()
            if on_change is not None:
                on_change()

        def sync(*_args: Any) -> None:
            label = choice_label(choices, value_var.get())
            if label_var.get() != label:
                label_var.set(label)

        combo.bind("<<ComboboxSelected>>", changed)
        value_var.trace_add("write", sync)
        return combo

    def _make_tree(
        self, parent: tk.Widget, columns: tuple[tuple[str, str, int, str], ...]
    ) -> ttk.Treeview:
        holder = tk.Frame(parent, bg=BG_CARD)
        holder.pack(fill=tk.BOTH, expand=True)
        tree = ttk.Treeview(
            holder,
            columns=[c[0] for c in columns],
            show="headings",
            style="Dark.Treeview",
            selectmode="browse",
        )
        for col, title, width, anchor in columns:
            tree.heading(col, text=title, anchor=anchor)  # type: ignore[arg-type]
            tree.column(col, width=self.S(width), anchor=anchor,  # type: ignore[arg-type]
                        stretch=col == "name")
        scroll = ttk.Scrollbar(holder, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree.tag_configure("pending", foreground=FG_SUBTLE)
        tree.tag_configure("override", foreground=ACCENT_A)
        return tree

    # --------------------------------------------------------------------- estilos
    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Dark.Treeview",
            background=BG_CARD,
            foreground=FG_PRIMARY,
            fieldbackground=BG_CARD,
            rowheight=self.S(32),
            borderwidth=0,
            font=(FONT, 10),
        )
        style.configure(
            "Dark.Treeview.Heading",
            background=BG_ELEVATED,
            foreground=FG_MUTED,
            relief="flat",
            font=(FONT, 9, "bold"),
            padding=(self.S(8), self.S(7)),
        )
        style.map("Dark.Treeview", background=[("selected", "#2b3a55")])
        style.map("Dark.Treeview.Heading", background=[("active", BG_HOVER)])
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_ELEVATED,
            background=BG_ELEVATED,
            foreground=FG_PRIMARY,
            arrowcolor=FG_PRIMARY,
            bordercolor=BORDER,
            lightcolor=BG_ELEVATED,
            darkcolor=BG_ELEVATED,
            padding=self.S(6),
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", BG_ELEVATED)],
            foreground=[("readonly", FG_PRIMARY)],
            selectbackground=[("readonly", BG_ELEVATED)],
            selectforeground=[("readonly", FG_PRIMARY)],
            background=[("active", BG_HOVER)],
        )
        self.root.option_add("*TCombobox*Listbox.background", BG_ELEVATED)
        self.root.option_add("*TCombobox*Listbox.foreground", FG_PRIMARY)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_PRIMARY)
        self.root.option_add("*TCombobox*Listbox.font", (FONT, 10))
        for name, color in (("Accent", ACCENT_A), ("Mix", ACCENT_B)):
            style.configure(
                f"{name}.Horizontal.TProgressbar",
                troughcolor=BG_ELEVATED,
                background=color,
                bordercolor=BG_ELEVATED,
                lightcolor=color,
                darkcolor=color,
                thickness=self.S(6),
            )
        style.configure(
            "Vertical.TScrollbar",
            background=BG_ELEVATED,
            troughcolor=BG_CARD,
            bordercolor=BG_CARD,
            arrowcolor=FG_MUTED,
        )

    # ---------------------------------------------------------------- estructura
    def _build_layout(self) -> None:
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)
        self._build_sidebar()

        host = tk.Frame(self.root, bg=BG_DARK)
        host.grid(row=0, column=1, sticky="nsew")
        host.rowconfigure(0, weight=1)
        host.columnconfigure(0, weight=1)
        self.pages: dict[str, tk.Frame] = {}
        builders = {
            "home": self._build_home_page,
            "library": self._build_library_page,
            "mix": self._build_mix_page,
            "listen": self._build_listen_page,
            "export": self._build_export_page,
            "settings": self._build_settings_page,
        }
        for name, builder in builders.items():
            page = tk.Frame(host, bg=BG_DARK, padx=self.S(32), pady=self.S(26))
            page.grid(row=0, column=0, sticky="nsew")
            builder(page)
            self.pages[name] = page
        self._build_status_bar()
        self.show_page("home")

    def show_page(self, name: str) -> None:
        self.current_page = name
        self.pages[name].tkraise()
        self._paint_nav()

    def _paint_nav(self) -> None:
        """Pinta el menú: página activa resaltada y estado de cada paso en su insignia."""
        states: dict[str, str] = getattr(self, "_nav_states", {})
        for page, (row, badge, label, bar) in self._nav.items():
            active = page == getattr(self, "current_page", "home")
            bg = BG_ELEVATED if active else BG_SIDEBAR
            row.configure(bg=bg)
            label.configure(bg=bg, fg=FG_PRIMARY if active else FG_MUTED)
            bar.configure(bg=ACCENT_PRIMARY if active else BG_SIDEBAR)
            step = next(s for p, _t, s in NAV_ITEMS if p == page)
            state = states.get(page, "todo")
            if step is None:
                badge.configure(bg=bg)
            elif state == "done":
                badge.configure(text="✓", fg=FG_PRIMARY, bg=ACCENT_SUCCESS)
            elif state == "next":
                badge.configure(text=str(step), fg=FG_PRIMARY, bg=ACCENT_PRIMARY)
            else:
                badge.configure(text=str(step), fg=FG_MUTED, bg=bg)

    def _build_sidebar(self) -> None:
        side = tk.Frame(self.root, bg=BG_SIDEBAR, width=self.S(250))
        side.grid(row=0, column=0, sticky="ns")
        side.grid_propagate(False)
        side.pack_propagate(False)

        brand = tk.Frame(side, bg=BG_SIDEBAR, padx=self.S(22), pady=self.S(24))
        brand.pack(fill=tk.X)
        tk.Label(
            brand, text="AI Stem-Mixer", bg=BG_SIDEBAR, fg=FG_PRIMARY, font=(FONT, 16, "bold")
        ).pack(anchor="w")
        tk.Label(
            brand, text="Tu DJ automático", bg=BG_SIDEBAR, fg=ACCENT_A, font=(FONT, 10)
        ).pack(anchor="w")

        self._nav: dict[str, tuple[tk.Frame, tk.Label, tk.Label, tk.Frame]] = {}
        for page, title, step in NAV_ITEMS:
            if page == "settings":
                tk.Frame(side, bg=BORDER, height=1).pack(
                    fill=tk.X, padx=self.S(18), pady=self.S(10)
                )
            row = tk.Frame(side, bg=BG_SIDEBAR, cursor="hand2")
            row.pack(fill=tk.X)
            bar = tk.Frame(row, bg=BG_SIDEBAR, width=self.S(4))
            bar.pack(side=tk.LEFT, fill=tk.Y)
            badge = tk.Label(
                row,
                text=str(step) if step else ("⌂" if page == "home" else "⚙"),
                bg=BG_SIDEBAR,
                fg=FG_MUTED,
                font=(FONT, 10, "bold"),
                width=3,
            )
            badge.pack(side=tk.LEFT, padx=(self.S(14), self.S(6)), pady=self.S(11))
            label = tk.Label(
                row, text=title, bg=BG_SIDEBAR, fg=FG_MUTED, font=(FONT, 11), anchor="w"
            )
            label.pack(side=tk.LEFT, fill=tk.X, expand=True)
            for widget in (row, badge, label, bar):
                widget.bind("<Button-1>", lambda _e, p=page: self.show_page(p))
            self._nav[page] = (row, badge, label, bar)

        bottom = tk.Frame(side, bg=BG_SIDEBAR, padx=self.S(18), pady=self.S(18))
        bottom.pack(side=tk.BOTTOM, fill=tk.X)
        self.btn_tutorial = self._make_btn(bottom, "¿Cómo se usa?", self._start_tutorial, "ghost")
        self.btn_tutorial.pack(fill=tk.X)

    def _set_nav_state(self, page: str, state: str) -> None:
        """Marca un paso del menú: 'done' (✓ verde), 'next' (resaltado) o 'todo'."""
        if not hasattr(self, "_nav_states"):
            self._nav_states: dict[str, str] = {}
        self._nav_states[page] = state
        self._paint_nav()

    def _build_status_bar(self) -> None:
        bar = tk.Frame(self.root, bg=BG_SIDEBAR, padx=self.S(18), pady=self.S(8))
        bar.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.status_dot = tk.Label(bar, text="●", bg=BG_SIDEBAR, fg=ACCENT_NN, font=(FONT, 10))
        self.status_dot.pack(side=tk.LEFT)
        tk.Label(
            bar, textvariable=self.nn_status_var, bg=BG_SIDEBAR, fg=FG_PRIMARY, font=(FONT, 10)
        ).pack(side=tk.LEFT, padx=(self.S(6), self.S(14)))
        self.nn_progress = ttk.Progressbar(
            bar, mode="indeterminate", length=self.S(180), style="Accent.Horizontal.TProgressbar"
        )
        # La barra solo se muestra mientras hay una tarea en marcha (ver _set_busy)
        tk.Label(
            bar, textvariable=self.nn_device_var, bg=BG_SIDEBAR, fg=FG_SUBTLE, font=(FONT, 9)
        ).pack(side=tk.RIGHT)

    # -------------------------------------------------------------------- páginas
    def _build_home_page(self, page: tk.Frame) -> None:
        self._page_header(
            page,
            "Crea una sesión de DJ continua con tu música",
            "La app ordena tus canciones para que encajen entre sí, las une con transiciones "
            "como las de un DJ (separando voz, batería, bajo y resto de instrumentos) y te deja "
            "escuchar el resultado, guardarlo o llevarlo a Rekordbox o Serato.",
        )
        steps = tk.Frame(page, bg=BG_DARK)
        steps.pack(fill=tk.X)
        self.home_step_vars: dict[str, tk.StringVar] = {}
        cards = (
            ("library", "1", "Tu música", "Elige la carpeta con tus canciones y prepáralas."),
            ("mix", "2", "Preparar la mezcla", "Revisa el orden y cómo pasa cada canción."),
            ("listen", "3", "Escuchar", "Escucha la sesión completa y salta entre transiciones."),
            ("export", "4", "Exportar", "Guárdala como audio o llévala a tu programa de DJ."),
        )
        for col, (target, number, title, desc) in enumerate(cards):
            steps.columnconfigure(col, weight=1, uniform="steps")
            card = self._card(steps, pad=16)
            card.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else self.S(10), 0))
            tk.Label(
                card, text=number, bg=BG_CARD, fg=ACCENT_A, font=(FONT, 22, "bold"), anchor="w"
            ).pack(fill=tk.X)
            tk.Label(
                card, text=title, bg=BG_CARD, fg=FG_PRIMARY, font=(FONT, 12, "bold"), anchor="w"
            ).pack(fill=tk.X)
            self._text(card, desc, wrap=200).pack(fill=tk.X, pady=(self.S(4), self.S(10)))
            var = tk.StringVar(value="")
            self.home_step_vars[target] = var
            self._text(card, variable=var, color=ACCENT_NN, bold=True, wrap=200).pack(fill=tk.X)
            self._make_btn(card, "Abrir", lambda t=target: self.show_page(t)).pack(
                anchor="w", pady=(self.S(10), 0)
            )

        cta = tk.Frame(page, bg=BG_DARK)
        cta.pack(fill=tk.X, pady=(self.S(22), 0))
        self.home_cta_var = tk.StringVar(value="Empezar")
        self.btn_home_cta = self._make_btn(cta, "", self._on_home_cta, "primary", big=True)
        self.btn_home_cta.configure(textvariable=self.home_cta_var)
        self.btn_home_cta.pack(side=tk.LEFT)
        self._make_btn(cta, "Ver el tutorial guiado", self._start_tutorial, "secondary", True).pack(
            side=tk.LEFT, padx=self.S(10)
        )

        tips = self._card(page, "Bueno saber", pad=16)
        tips.pack(fill=tk.X, pady=(self.S(22), 0))
        for tip in (
            "Todo ocurre en tu equipo: tu música no se sube a ningún sitio.",
            "Preparar las canciones solo se hace una vez; después la app las recuerda.",
            "Tus archivos originales nunca se modifican.",
        ):
            self._text(tips, f"•  {tip}", wrap=820).pack(fill=tk.X, pady=self.S(2))

    def _build_library_page(self, page: tk.Frame) -> None:
        self._page_header(
            page,
            "1 · Tu música",
            "Elige la carpeta donde tienes tus canciones (MP3, FLAC o WAV) y pulsa «Analizar y "
            "preparar». La app mide el tempo y el tono de cada una y separa su voz, batería, bajo "
            "y resto de instrumentos. La primera vez tarda un poco; después queda guardado.",
        )
        folder = self._card(page, "Carpeta de música", pad=16)
        folder.pack(fill=tk.X)
        row = tk.Frame(folder, bg=BG_CARD)
        row.pack(fill=tk.X)
        tk.Entry(
            row,
            textvariable=self.folder_var,
            bg=BG_ELEVATED,
            fg=FG_PRIMARY,
            insertbackground=FG_PRIMARY,
            relief=tk.FLAT,
            font=(FONT, 10),
            highlightthickness=0,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=self.S(7))
        self.btn_choose_folder = self._make_btn(row, "Elegir carpeta…", self._on_select_folder)
        self.btn_choose_folder.pack(side=tk.LEFT, padx=(self.S(8), 0))
        self.btn_analyze = self._make_btn(
            row, "Analizar y preparar", self._on_scan_clicked, "primary"
        )
        self.btn_analyze.pack(side=tk.LEFT, padx=(self.S(8), 0))

        songs = self._card(page, pad=16)
        songs.pack(fill=tk.BOTH, expand=True, pady=(self.S(16), 0))
        head = tk.Frame(songs, bg=BG_CARD)
        head.pack(fill=tk.X, pady=(0, self.S(8)))
        tk.Label(
            head, text="Canciones", bg=BG_CARD, fg=FG_PRIMARY, font=(FONT, 12, "bold")
        ).pack(side=tk.LEFT)
        self.library_summary_var = tk.StringVar(value="")
        tk.Label(
            head, textvariable=self.library_summary_var, bg=BG_CARD, fg=FG_MUTED, font=(FONT, 10)
        ).pack(side=tk.RIGHT)
        self.library_tree = self._make_tree(
            songs,
            (
                ("name", "Canción", 260, "w"),
                ("tempo", "Tempo (BPM)", 110, "center"),
                ("key", "Tono", 130, "center"),
                ("status", "Estado", 150, "center"),
            ),
        )

    def _build_mix_page(self, page: tk.Frame) -> None:
        self._page_header(
            page,
            "2 · Preparar la mezcla",
            "Este es el orden propuesto: canciones con tempo y tono compatibles van seguidas. "
            "Selecciona una canción para ver y cambiar cómo pasa a la siguiente.",
        )
        body = tk.Frame(page, bg=BG_DARK)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        left = self._card(body, pad=14)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, self.S(14)))
        ctrl = tk.Frame(left, bg=BG_CARD)
        ctrl.pack(side=tk.BOTTOM, fill=tk.X, pady=(self.S(10), 0))
        self._make_btn(ctrl, "▲ Subir", lambda: self._move_selected(-1)).pack(side=tk.LEFT)
        self._make_btn(ctrl, "▼ Bajar", lambda: self._move_selected(1)).pack(
            side=tk.LEFT, padx=self.S(6)
        )
        self._make_btn(ctrl, "Orden automático", self._on_auto_order, "ghost").pack(side=tk.LEFT)
        self.tree = self._make_tree(
            left,
            (
                ("pos", "#", 36, "center"),
                ("name", "Canción", 160, "w"),
                ("tempo", "Tempo", 62, "center"),
                ("key", "Tono", 96, "center"),
                ("strategy", "Paso a la siguiente", 180, "w"),
            ),
        )
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._on_plan_select())

        right = tk.Frame(body, bg=BG_DARK)
        right.grid(row=0, column=1, sticky="nsew")
        pair = self._card(right, "Transición seleccionada", pad=16)
        pair.pack(fill=tk.X)
        self.pair_var = tk.StringVar(value="")
        self._text(pair, variable=self.pair_var, color=FG_PRIMARY, wrap=380).pack(fill=tk.X)
        tk.Label(pair, text="Tipo de transición", bg=BG_CARD, fg=FG_MUTED, font=(FONT, 9)).pack(
            anchor="w", pady=(self.S(12), self.S(4))
        )
        self.strategy_combo = self._choice_combo(
            pair, STRATEGY_CHOICES, self.strategy_var, on_change=self._on_strategy_changed
        )
        self.strategy_combo.pack(fill=tk.X)
        self.strategy_help_var = tk.StringVar(value="")
        self._text(pair, variable=self.strategy_help_var, wrap=380).pack(
            fill=tk.X, pady=(self.S(8), self.S(10))
        )
        self.btn_preview = self._make_btn(
            pair, "▶ Escuchar esta transición", self._on_preview_transition
        )
        self.btn_preview.pack(anchor="w")

        length = self._card(right, "Duración de las transiciones", pad=16)
        length.pack(fill=tk.X, pady=(self.S(14), 0))
        self._choice_combo(length, BARS_CHOICES, self.bars_var).pack(fill=tk.X)
        self._text(
            length,
            "Cuánto tiempo suenan las dos canciones a la vez. Larga es lo habitual en un club.",
            wrap=380,
        ).pack(fill=tk.X, pady=(self.S(8), 0))

        self.btn_create_mix = self._make_btn(
            right, "Crear la mezcla y escuchar", self._on_mix_and_play, "primary", big=True
        )
        self.btn_create_mix.pack(fill=tk.X, pady=(self.S(18), 0))

    def _build_listen_page(self, page: tk.Frame) -> None:
        self._page_header(
            page,
            "3 · Escuchar",
            "Escucha la sesión completa. Las franjas moradas de la onda son las transiciones: "
            "haz clic en cualquier punto para saltar ahí.",
        )
        self.listen_empty = tk.Frame(page, bg=BG_DARK)
        notice = self._card(self.listen_empty, pad=14)
        notice.pack(fill=tk.X)
        self._text(
            notice,
            "Todavía no hay ninguna mezcla. Ve a «Preparar la mezcla» y pulsa «Crear la mezcla».",
            color=FG_PRIMARY,
        ).pack(side=tk.LEFT)
        self._make_btn(
            notice, "Ir a Preparar la mezcla", lambda: self.show_page("mix"), "primary"
        ).pack(side=tk.RIGHT)
        self.listen_empty.pack(fill=tk.X, pady=(0, self.S(14)))

        decks = tk.Frame(page, bg=BG_DARK)
        decks.pack(fill=tk.X)
        decks.columnconfigure(0, weight=1, uniform="deck")
        decks.columnconfigure(1, weight=2)
        decks.columnconfigure(2, weight=1, uniform="deck")
        decks.rowconfigure(0, weight=1)
        self.deck_a_cover_lbl = self._build_deck_card(
            decks, 0, "SONANDO AHORA", ACCENT_A, self.deck_a_title_var, self.deck_a_meta_var
        )
        self.deck_b_cover_lbl = self._build_deck_card(
            decks, 2, "A CONTINUACIÓN", ACCENT_B, self.deck_b_title_var, self.deck_b_meta_var
        )

        center = self._card(decks, pad=16)
        center.grid(row=0, column=1, sticky="nsew", padx=self.S(14))
        self.bridge_badge_lbl = tk.Label(
            center,
            textvariable=self.bridge_badge_var,
            bg=BG_ELEVATED,
            fg=ACCENT_A,
            font=(FONT, 12, "bold"),
            pady=self.S(8),
        )
        self.bridge_badge_lbl.pack(fill=tk.X)
        self.trans_progress = ttk.Progressbar(
            center, mode="determinate", maximum=100, style="Mix.Horizontal.TProgressbar"
        )
        self.trans_progress.pack(fill=tk.X, pady=(self.S(8), self.S(10)))
        self.wave_canvas = tk.Canvas(
            center, height=self.S(110), bg=BG_DARK, highlightthickness=0, cursor="hand2"
        )
        self.wave_canvas.pack(fill=tk.X)
        self.wave_canvas.bind("<Button-1>", self._on_waveform_click)
        self.wave_canvas.bind("<Configure>", lambda _e: self._draw_waveform(self._elapsed()))

        tk.Label(
            center,
            textvariable=self.clock_var,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            font=(FONT_MONO, 14, "bold"),
        ).pack(pady=(self.S(8), 0))
        self.seek_var = tk.DoubleVar(value=0.0)
        self.seek_scale = tk.Scale(
            center,
            variable=self.seek_var,
            from_=0.0,
            to=100.0,
            orient=tk.HORIZONTAL,
            showvalue=False,
            bg=BG_CARD,
            troughcolor=BG_ELEVATED,
            activebackground=ACCENT_A,
            highlightthickness=0,
            bd=0,
            sliderlength=self.S(16),
            width=self.S(10),
        )
        self.seek_scale.pack(fill=tk.X, pady=(self.S(4), self.S(8)))
        self.seek_scale.bind("<ButtonPress-1>", self._on_scrub_start)
        self.seek_scale.bind("<ButtonRelease-1>", self._on_scrub_end)

        transport = tk.Frame(center, bg=BG_CARD)
        transport.pack(fill=tk.X)
        for col in range(4):
            transport.columnconfigure(col, weight=1)
        self._make_btn(transport, "−15 s", lambda: self._on_seek_delta(-15.0)).grid(
            row=0, column=0, sticky="ew", padx=(0, self.S(4))
        )
        self._btn_pause = self._make_btn(
            transport, "▶ Reproducir", self._on_toggle_pause, "primary"
        )
        self._btn_pause.grid(row=0, column=1, sticky="ew", padx=self.S(4))
        self._make_btn(transport, "■ Detener", self._on_stop_playback).grid(
            row=0, column=2, sticky="ew", padx=self.S(4)
        )
        self._make_btn(transport, "+15 s", lambda: self._on_seek_delta(15.0)).grid(
            row=0, column=3, sticky="ew", padx=(self.S(4), 0)
        )
        self.btn_next_transition = self._make_btn(
            center, "⏭ Saltar a la siguiente transición", self._on_jump_next_transition, "ghost"
        )
        self.btn_next_transition.pack(fill=tk.X, pady=(self.S(8), 0))

        volume = tk.Frame(center, bg=BG_CARD)
        volume.pack(fill=tk.X, pady=(self.S(12), 0))
        tk.Label(volume, text="Volumen", bg=BG_CARD, fg=FG_MUTED, font=(FONT, 9)).pack(side=tk.LEFT)
        tk.Scale(
            volume,
            variable=self.volume_var,
            from_=0.0,
            to=125.0,
            orient=tk.HORIZONTAL,
            showvalue=False,
            bg=BG_CARD,
            troughcolor=BG_ELEVATED,
            activebackground=ACCENT_A,
            highlightthickness=0,
            bd=0,
            sliderlength=self.S(14),
            width=self.S(8),
            command=lambda val: self._player.set_volume(float(val) / 100.0),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(self.S(8), 0))

    def _build_deck_card(
        self,
        parent: tk.Frame,
        col: int,
        header: str,
        accent: str,
        title_var: tk.StringVar,
        meta_var: tk.StringVar,
    ) -> tk.Label:
        card = self._card(parent, pad=16)
        card.grid(row=0, column=col, sticky="nsew")
        tk.Label(card, text=header, bg=BG_CARD, fg=accent, font=(FONT, 9, "bold")).pack(anchor="w")
        cover_lbl = tk.Label(card, bg=BG_CARD)
        cover_lbl.pack(pady=self.S(12))
        tk.Label(
            card,
            textvariable=title_var,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            font=(FONT, 11, "bold"),
            wraplength=self.S(230),
            justify=tk.CENTER,
        ).pack()
        tk.Label(card, textvariable=meta_var, bg=BG_CARD, fg=FG_MUTED, font=(FONT, 9)).pack(
            pady=(self.S(4), 0)
        )
        return cover_lbl

    def _build_export_page(self, page: tk.Frame) -> None:
        self._page_header(
            page,
            "4 · Exportar",
            "Guarda tu sesión o llévala a tu programa de DJ. Tus archivos originales no se tocan.",
        )
        self.export_cards = tk.Frame(page, bg=BG_DARK)
        self.export_cards.pack(fill=tk.X)
        options = (
            (
                "Guardar la mezcla como audio",
                "Crea un archivo WAV o FLAC con la sesión completa para escucharla donde quieras.",
                "Guardar archivo de audio…",
                self._on_export_mix,
                "primary",
            ),
            (
                "Llevar a Rekordbox",
                "Crea un archivo con el tempo, el tono, las marcas de entrada y salida de cada "
                "canción y el orden de la sesión. En Rekordbox: Preferencias › Avanzado › Base de "
                "datos › rekordbox xml.",
                "Exportar para Rekordbox…",
                self._on_export_rekordbox,
                "secondary",
            ),
            (
                "Llevar a Serato",
                "Copia tus canciones a una carpeta nueva, numeradas en el orden de la sesión y con "
                "las marcas de mezcla guardadas dentro. Arrastra esa carpeta a Serato.",
                "Exportar para Serato…",
                self._on_export_serato,
                "secondary",
            ),
        )
        for title, desc, label, cmd, kind in options:
            card = self._card(self.export_cards, title, pad=16)
            card.pack(fill=tk.X, pady=(0, self.S(12)))
            row = tk.Frame(card, bg=BG_CARD)
            row.pack(fill=tk.X)
            self._text(row, desc, wrap=620).pack(side=tk.LEFT, fill=tk.X, expand=True)
            self._make_btn(row, label, cmd, kind).pack(side=tk.RIGHT, padx=(self.S(16), 0))

    def _build_settings_page(self, page: tk.Frame) -> None:
        self._page_header(
            page,
            "Ajustes",
            "Los valores recomendados funcionan bien para casi todo el mundo. Se guardan solos.",
        )
        cols = tk.Frame(page, bg=BG_DARK)
        cols.pack(fill=tk.BOTH, expand=True)
        cols.columnconfigure(0, weight=1, uniform="cols")
        cols.columnconfigure(1, weight=1, uniform="cols")
        cols.rowconfigure(1, weight=1)

        speed = self._card(cols, "Preparación de canciones", pad=16)
        speed.grid(row=0, column=0, sticky="nsew", padx=(0, self.S(8)))
        self._labelled_choice(
            speed, "Con qué hacerlo", self.device_choices, self.device_var, self._on_device_changed
        )
        self._labelled_choice(speed, "Calidad de la separación", MODEL_CHOICES, self.model_var,
                              self._on_model_changed)

        mixing = self._card(cols, "Transiciones", pad=16)
        mixing.grid(row=0, column=1, sticky="nsew", padx=(self.S(8), 0))
        self._labelled_choice(mixing, "Duración", BARS_CHOICES, self.bars_var)
        tk.Checkbutton(
            mixing,
            text="Dejar que la IA elija el tipo de transición",
            variable=self.brain_decides_var,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            selectcolor=BG_ELEVATED,
            activebackground=BG_CARD,
            activeforeground=FG_PRIMARY,
            font=(FONT, 10),
            anchor="w",
        ).pack(fill=tk.X, pady=(self.S(12), 0))
        self.brain_status_var = tk.StringVar(value="")
        self._text(mixing, variable=self.brain_status_var, wrap=380).pack(fill=tk.X)

        advanced = self._card(cols, "Avanzado", pad=16)
        advanced.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(self.S(16), 0))
        buttons = tk.Frame(advanced, bg=BG_CARD)
        buttons.pack(fill=tk.X)
        self._make_btn(buttons, "Ver la IA por dentro", self._open_nn_monitor).pack(side=tk.LEFT)
        self._make_btn(buttons, "Repetir el tutorial", self._start_tutorial).pack(
            side=tk.LEFT, padx=self.S(8)
        )
        self.log_toggle_var = tk.StringVar(value="Mostrar registro técnico")
        log_btn = self._make_btn(buttons, "", self._toggle_log)
        log_btn.configure(textvariable=self.log_toggle_var)
        log_btn.pack(side=tk.LEFT)
        self.log_frame = tk.Frame(advanced, bg=BG_CARD)
        self.log_box = tk.Text(
            self.log_frame,
            height=10,
            bg=BG_DARK,
            fg=FG_MUTED,
            relief=tk.FLAT,
            font=(FONT_MONO, 9),
            state=tk.DISABLED,
            wrap=tk.WORD,
            padx=self.S(8),
            pady=self.S(6),
        )
        self.log_box.pack(fill=tk.BOTH, expand=True)

    def _labelled_choice(
        self,
        parent: tk.Widget,
        label: str,
        choices: tuple[Choice, ...],
        var: tk.StringVar,
        on_change: Callable[..., None] | None = None,
    ) -> None:
        tk.Label(parent, text=label, bg=BG_CARD, fg=FG_MUTED, font=(FONT, 9)).pack(
            anchor="w", pady=(self.S(8), self.S(4))
        )
        help_var = tk.StringVar(value="")

        def refresh_help(*_args: Any) -> None:
            help_var.set(next((c.help for c in choices if c.value == var.get()), ""))

        self._choice_combo(
            parent, choices, var, on_change=(lambda: on_change(None)) if on_change else None
        ).pack(fill=tk.X)
        self._text(parent, variable=help_var, wrap=380, size=9).pack(fill=tk.X, pady=(self.S(4), 0))
        var.trace_add("write", refresh_help)
        refresh_help()

    def _toggle_log(self) -> None:
        if self.log_frame.winfo_ismapped():
            self.log_frame.pack_forget()
            self.log_toggle_var.set("Mostrar registro técnico")
        else:
            self.log_frame.pack(fill=tk.BOTH, expand=True, pady=(self.S(12), 0))
            self.log_toggle_var.set("Ocultar registro técnico")
