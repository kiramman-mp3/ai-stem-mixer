"""Tutorial guiado del primer inicio: resalta cada paso sobre la propia ventana.

Cada paso abre la página correspondiente, dibuja un marco de color alrededor del
control que hay que usar y muestra una tarjeta con la explicación y los botones
Anterior / Siguiente / Saltar. Al terminar o saltarlo se guarda en los ajustes
para no volver a mostrarlo (se puede repetir desde Ajustes o «¿Cómo se usa?»).
"""

from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass
from typing import Any

from src.gui_theme import ACCENT_PRIMARY, BG_ELEVATED, FG_MUTED, FG_PRIMARY, FONT


@dataclass(frozen=True, slots=True)
class TutorialStep:
    page: str
    target: str  # nombre del atributo del widget a resaltar
    title: str
    text: str


TUTORIAL_STEPS: tuple[TutorialStep, ...] = (
    TutorialStep(
        "library",
        "btn_choose_folder",
        "Elige tu música",
        "Pulsa aquí y elige la carpeta donde guardas tus canciones (MP3, FLAC o WAV).",
    ),
    TutorialStep(
        "library",
        "btn_analyze",
        "Prepara las canciones",
        "La app mide el tempo y el tono de cada canción y separa voz, batería, bajo y resto de "
        "instrumentos. Solo hace falta una vez por canción.",
    ),
    TutorialStep(
        "mix",
        "tree",
        "Revisa el orden",
        "Este es el orden propuesto: las canciones que encajan van seguidas. Selecciona una "
        "para ver cómo pasa a la siguiente o muévela con Subir y Bajar.",
    ),
    TutorialStep(
        "mix",
        "strategy_combo",
        "Elige cómo pasar de una canción a otra",
        "«Automática» funciona bien casi siempre. Si quieres, elige otro tipo de transición y "
        "pulsa «Escuchar esta transición» para oírla antes.",
    ),
    TutorialStep(
        "mix",
        "btn_create_mix",
        "Crea la mezcla",
        "Une todas las canciones en una sesión continua y empieza a sonar.",
    ),
    TutorialStep(
        "listen",
        "wave_canvas",
        "Escucha el resultado",
        "Las franjas moradas son las transiciones. Haz clic en la onda para saltar a cualquier "
        "punto o usa «Saltar a la siguiente transición».",
    ),
    TutorialStep(
        "export",
        "export_cards",
        "Guárdala o llévala a tu programa de DJ",
        "Guarda la sesión como audio o expórtala a Rekordbox o Serato. ¡Listo!",
    ),
)


class TutorialMixin:
    """Overlay del tutorial. Requiere `root`, `S()`, `show_page()` y `settings`."""

    root: tk.Tk
    _tutorial_index: int | None = None
    _tutorial_widgets: list[tk.Widget]

    def S(self, value: float) -> int:  # noqa: N802 - lo implementa StudioLayoutMixin
        raise NotImplementedError

    def show_page(self, name: str) -> None:
        raise NotImplementedError

    def _on_tutorial_finished(self) -> None:
        """Lo implementa la ventana: guarda que el tutorial ya se vio."""

    @property
    def tutorial_active(self) -> bool:
        return self._tutorial_index is not None

    def _start_tutorial(self) -> None:
        self._tutorial_widgets = getattr(self, "_tutorial_widgets", [])
        self._show_tutorial_step(0)

    def _clear_tutorial_overlay(self) -> None:
        for widget in getattr(self, "_tutorial_widgets", []):
            widget.destroy()
        self._tutorial_widgets = []

    def _end_tutorial(self) -> None:
        self._clear_tutorial_overlay()
        self._tutorial_index = None
        self.root.unbind("<Configure>", getattr(self, "_tutorial_bind_id", None))
        self._on_tutorial_finished()

    def _show_tutorial_step(self, index: int) -> None:
        if not 0 <= index < len(TUTORIAL_STEPS):
            self._end_tutorial()
            return
        if self._tutorial_index is None:
            # Solo cuando cambia la propia ventana: los marcos del tutorial también
            # generan <Configure> y redibujar con ellos entraría en bucle.
            self._tutorial_bind_id = self.root.bind(
                "<Configure>",
                lambda e: self._place_tutorial() if e.widget is self.root else None,
                add="+",
            )
        self._tutorial_index = index
        step = TUTORIAL_STEPS[index]
        self.show_page(step.page)
        self.root.update_idletasks()
        self._place_tutorial()

    def _place_tutorial(self) -> None:
        if self._tutorial_index is None:
            return
        self._clear_tutorial_overlay()
        index = self._tutorial_index
        step = TUTORIAL_STEPS[index]
        target: tk.Widget = getattr(self, step.target)
        root = self.root
        x = target.winfo_rootx() - root.winfo_rootx()
        y = target.winfo_rooty() - root.winfo_rooty()
        w, h = target.winfo_width(), target.winfo_height()
        gap, thick = self.S(5), self.S(3)

        # Marco de cuatro bandas alrededor del control
        for bx, by, bw, bh in (
            (x - gap, y - gap, w + 2 * gap, thick),
            (x - gap, y + h + gap - thick, w + 2 * gap, thick),
            (x - gap, y - gap, thick, h + 2 * gap),
            (x + w + gap - thick, y - gap, thick, h + 2 * gap),
        ):
            band = tk.Frame(root, bg=ACCENT_PRIMARY)
            band.place(x=bx, y=by, width=bw, height=bh)
            self._tutorial_widgets.append(band)

        card = tk.Frame(
            root,
            bg=BG_ELEVATED,
            padx=self.S(18),
            pady=self.S(14),
            highlightthickness=2,
            highlightbackground=ACCENT_PRIMARY,
        )
        tk.Label(
            card,
            text=f"Paso {index + 1} de {len(TUTORIAL_STEPS)}",
            bg=BG_ELEVATED,
            fg=ACCENT_PRIMARY,
            font=(FONT, 9, "bold"),
        ).pack(anchor="w")
        tk.Label(
            card, text=step.title, bg=BG_ELEVATED, fg=FG_PRIMARY, font=(FONT, 13, "bold")
        ).pack(anchor="w", pady=(self.S(2), self.S(4)))
        tk.Label(
            card,
            text=step.text,
            bg=BG_ELEVATED,
            fg=FG_MUTED,
            font=(FONT, 10),
            wraplength=self.S(340),
            justify=tk.LEFT,
        ).pack(anchor="w")
        buttons = tk.Frame(card, bg=BG_ELEVATED)
        buttons.pack(fill=tk.X, pady=(self.S(12), 0))
        last = index == len(TUTORIAL_STEPS) - 1
        self._tutorial_button(buttons, "Terminar" if last else "Siguiente",
                              lambda: self._show_tutorial_step(index + 1), primary=True)
        if index > 0:
            self._tutorial_button(buttons, "Anterior", lambda: self._show_tutorial_step(index - 1))
        if not last:
            self._tutorial_button(buttons, "Saltar tutorial", self._end_tutorial, side=tk.LEFT)

        card.update_idletasks()
        cw, ch = card.winfo_reqwidth(), card.winfo_reqheight()
        rw, rh = root.winfo_width(), root.winfo_height()
        below = y + h + gap * 3
        cy = below if below + ch < rh else max(self.S(8), y - gap * 3 - ch)
        cx = min(max(self.S(8), x), max(self.S(8), rw - cw - self.S(8)))
        card.place(x=cx, y=cy)
        card.lift()
        self._tutorial_widgets.append(card)

    def _tutorial_button(
        self, parent: tk.Frame, text: str, cmd: Any, primary: bool = False, side: str = tk.RIGHT
    ) -> None:
        tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=ACCENT_PRIMARY if primary else BG_ELEVATED,
            fg=FG_PRIMARY,
            activebackground=ACCENT_PRIMARY,
            activeforeground=FG_PRIMARY,
            relief=tk.FLAT,
            bd=0,
            padx=self.S(12),
            pady=self.S(5),
            cursor="hand2",
            font=(FONT, 10, "bold"),
        ).pack(side=side, padx=(self.S(6), 0))  # type: ignore[arg-type]
