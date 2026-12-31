"""Ventana dedicada para visualizar y verificar las redes neuronales (Demucs + DeepDJNet)."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from collections import deque
from typing import Any, Callable

BG_DARK = "#0f1117"
BG_CARD = "#171b24"
BG_ELEVATED = "#1f2533"
FG_PRIMARY = "#f1f5f9"
FG_MUTED = "#94a3b8"
COLOR_CPU = "#38bdf8"
COLOR_RAM = "#f472b6"
COLOR_GPU = "#22c55e"
COLOR_WARN = "#f59e0b"
COLOR_AI = "#a855f7"


def sample_system_metrics() -> dict[str, Any]:
    """Obtiene métricas reales de CPU, RAM y GPU (CUDA) para el gráfico en vivo."""
    cpu_pct = 0.0
    ram_pct = 0.0
    ram_used_gb = 0.0
    try:
        import psutil

        cpu_pct = float(psutil.cpu_percent(interval=None))
        vm = psutil.virtual_memory()
        ram_pct = float(vm.percent)
        ram_used_gb = round(vm.used / (1024**3), 2)
    except Exception:
        pass

    gpu_pct = 0.0
    gpu_label = "No CUDA (Modo CPU)"
    try:
        import torch

        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated(0)
            total = torch.cuda.get_device_properties(0).total_memory
            gpu_pct = round((alloc / max(total, 1)) * 100.0, 1)
            gpu_label = f"{torch.cuda.get_device_name(0)} ({gpu_pct:.1f}% VRAM)"
    except Exception:
        pass

    return {
        "cpu_pct": cpu_pct,
        "ram_pct": ram_pct,
        "ram_used_gb": ram_used_gb,
        "gpu_pct": gpu_pct,
        "gpu_label": gpu_label,
    }


class NeuralNetworkMonitorWindow(tk.Toplevel):
    """Ventana secundaria con arquitectura Demucs + DeepDJNet, CPU/RAM/GPU y VU por stem."""

    def __init__(
        self,
        parent: tk.Tk,
        state_provider: Callable[[], dict[str, Any]],
        on_verify: Callable[[Callable[[str], None]], None] | None = None,
        on_train: Callable[[Callable[[str], None]], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.title("Monitor de Redes Neuronales — Demucs + DeepDJTransitionNet")
        self.geometry("860x740")
        self.minsize(740, 640)
        self.configure(bg=BG_DARK)
        self._state_provider = state_provider
        self._on_verify = on_verify
        self._on_train = on_train
        self._closed = False
        # Mensajes de los hilos de trabajo; solo `_tick` (hilo de Tk) los muestra.
        self._messages: queue.Queue[str] = queue.Queue()

        self._cpu_hist: deque[float] = deque([0.0] * 60, maxlen=60)
        self._ram_hist: deque[float] = deque([0.0] * 60, maxlen=60)
        self._gpu_hist: deque[float] = deque([0.0] * 60, maxlen=60)

        self.header_var = tk.StringVar(value="Demucs + DeepDJNet · Inicializando...")
        self.verify_var = tk.StringVar(
            value="Pulsa 'Verificar Redes' para comprobar pesos y flujo."
        )
        self.metrics_var = tk.StringVar(value="CPU: --%  |  RAM: --%  |  GPU: --")

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._tick()

    def _build_ui(self) -> None:
        top = tk.Frame(self, bg=BG_CARD, padx=14, pady=10)
        top.pack(fill=tk.X, padx=12, pady=(12, 6))

        top_row = tk.Frame(top, bg=BG_CARD)
        top_row.pack(fill=tk.X)
        tk.Label(
            top_row,
            text="MONITOR DE REDES NEURONALES (DEMUCS + DEEP-DJ-NET)",
            bg=BG_CARD,
            fg=COLOR_GPU,
            font=("Segoe UI", 11, "bold"),
        ).pack(side=tk.LEFT)

        if self._on_train is not None:
            tk.Button(
                top_row,
                text="Entrenar DeepDJNet",
                command=self._handle_train,
                bg="#7c3aed",
                fg=FG_PRIMARY,
                relief=tk.FLAT,
                padx=8,
                pady=3,
                cursor="hand2",
                font=("Segoe UI", 8, "bold"),
            ).pack(side=tk.RIGHT, padx=(6, 0))

        if self._on_verify is not None:
            tk.Button(
                top_row,
                text="Verificar Redes",
                command=self._handle_verify,
                bg="#0f766e",
                fg=FG_PRIMARY,
                relief=tk.FLAT,
                padx=8,
                pady=3,
                cursor="hand2",
                font=("Segoe UI", 8, "bold"),
            ).pack(side=tk.RIGHT)

        tk.Label(
            top, textvariable=self.header_var, bg=BG_CARD, fg=FG_PRIMARY, font=("Segoe UI", 9)
        ).pack(anchor="w", pady=(4, 0))
        tk.Label(
            top, textvariable=self.verify_var, bg=BG_CARD, fg=COLOR_WARN, font=("Consolas", 8)
        ).pack(anchor="w", pady=(2, 0))

        # 1. Diagrama Demucs + Activaciones DeepDJNet
        arch_card = tk.Frame(self, bg=BG_CARD, padx=12, pady=8)
        arch_card.pack(fill=tk.X, padx=12, pady=4)
        tk.Label(
            arch_card,
            text="RED 1: DEMUCS (SEPARACIÓN) · RED 2: DEEP-DJ-NET (TRANSFORMER + RESNET)",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", pady=(0, 4))
        self.arch_canvas = tk.Canvas(
            arch_card,
            height=225,
            bg=BG_DARK,
            highlightthickness=0,
        )
        self.arch_canvas.pack(fill=tk.X)

        # 2. Gráfico en tiempo real CPU / RAM / GPU
        chart_card = tk.Frame(self, bg=BG_CARD, padx=12, pady=8)
        chart_card.pack(fill=tk.BOTH, expand=True, padx=12, pady=4)

        chart_head = tk.Frame(chart_card, bg=BG_CARD)
        chart_head.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            chart_head,
            text="USO DE CÓMPUTO EN TIEMPO REAL",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)
        tk.Label(
            chart_head,
            textvariable=self.metrics_var,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            font=("Consolas", 9),
        ).pack(side=tk.RIGHT)

        self.usage_canvas = tk.Canvas(
            chart_card,
            height=155,
            bg=BG_DARK,
            highlightthickness=0,
        )
        self.usage_canvas.pack(fill=tk.BOTH, expand=True)

        # 3. Medidor real de energía por stem separado
        stem_card = tk.Frame(self, bg=BG_CARD, padx=12, pady=8)
        stem_card.pack(fill=tk.X, padx=12, pady=(4, 12))
        tk.Label(
            stem_card,
            text="VU METERS REALES POR STEM (VOCALS / DRUMS / BASS / OTHER)",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", pady=(0, 4))
        self.stem_canvas = tk.Canvas(
            stem_card,
            height=108,
            bg=BG_DARK,
            highlightthickness=0,
        )
        self.stem_canvas.pack(fill=tk.X)

    def _set_verify_msg(self, msg: str) -> None:
        """Encola un mensaje; se puede llamar desde cualquier hilo."""
        if not self._closed:
            self._messages.put(msg)

    def _drain_messages(self) -> None:
        while True:
            try:
                msg = self._messages.get_nowait()
            except queue.Empty:
                return
            self.verify_var.set(msg)

    def _handle_verify(self) -> None:
        if self._on_verify is None:
            return
        self.verify_var.set("Verificando construcción, parámetros y gradientes...")
        threading.Thread(
            target=lambda: self._on_verify(self._set_verify_msg),
            daemon=True,
        ).start()

    def _handle_train(self) -> None:
        if self._on_train is None:
            return
        self.verify_var.set("Entrenando DeepDJTransitionNet (~9.7M parámetros)...")
        # Se llama en el hilo de Tk: la app decide si puede entrenar y lanza su hilo.
        self._on_train(self._set_verify_msg)

    def _draw_architecture(self, state: dict[str, Any]) -> None:
        c = self.arch_canvas
        c.delete("all")
        w = max(c.winfo_width(), 720)
        is_active = bool(state.get("busy", False) or state.get("playing", False))
        node_fill = "#163529" if is_active else BG_ELEVATED
        node_outline = COLOR_GPU if is_active else "#334155"

        # Mitad superior: Demucs
        boxes = [
            (18, 28, 125, 68, "Audio\nEstéreo"),
            (160, 8, 280, 44, "Rama STFT\n(Frecuencia)"),
            (160, 54, 280, 90, "Rama Wave\n(Temporal)"),
            (320, 24, 465, 74, f"Cross-Transformer\n({state.get('model', 'htdemucs')})"),
        ]
        for x1, y1, x2, y2, text in boxes:
            c.create_rectangle(x1, y1, x2, y2, fill=node_fill, outline=node_outline, width=2)
            c.create_text(
                (x1 + x2) // 2,
                (y1 + y2) // 2,
                text=text,
                fill=FG_PRIMARY,
                font=("Segoe UI", 8, "bold"),
                justify=tk.CENTER,
            )

        line_col = COLOR_GPU if is_active else "#475569"
        for coords in (
            (125, 48, 160, 26),
            (125, 48, 160, 72),
            (280, 26, 320, 44),
            (280, 72, 320, 54),
        ):
            c.create_line(*coords, fill=line_col, width=2, arrow=tk.LAST)

        stems = [
            ("Vocals", COLOR_RAM, 6),
            ("Drums", COLOR_CPU, 30),
            ("Bass", COLOR_WARN, 54),
            ("Other", COLOR_GPU, 78),
        ]
        out_x = min(w - 115, 535)
        for label, col, y in stems:
            c.create_line(465, 49, out_x, y + 9, fill=col, width=2, arrow=tk.LAST)
            c.create_rectangle(out_x, y, out_x + 95, y + 18, fill=BG_ELEVATED, outline=col, width=1)
            c.create_text(out_x + 48, y + 9, text=label, fill=col, font=("Segoe UI", 8, "bold"))

        # Separador visual
        c.create_line(14, 108, w - 14, 108, fill="#1e293b", dash=(4, 4))

        # Mitad inferior: DeepDJTransitionNet (asesora) + probabilidades
        dj_params = int(state.get("dj_params", 0))
        acts: list[float] = list(state.get("dj_activations", [0.35] * 7))
        probs: dict[str, float] = dict(state.get("dj_probs", {}))
        trained = bool(state.get("dj_trained", False))
        validated = bool(state.get("dj_validated", False))

        title = f"DeepDJTransitionNet ({dj_params:,} parámetros)"
        if validated:
            title += "  |  Validada: decide si marcas 'La red decide'"
        elif trained:
            title += "  |  Sugerencia: no altera el audio"
        else:
            title += "  |  Sin entrenar: pulsa Entrenar DeepDJNet"
        c.create_text(18, 122, text=title, fill=COLOR_AI, anchor="w", font=("Segoe UI", 8, "bold"))

        layer_labels = ["Tr-3L", "Ctx", "Fus", "Res1", "Res2", "Res3", "Out"]
        lx_start = 24
        lx_gap = 64
        for idx, lbl in enumerate(layer_labels):
            act = acts[idx] if idx < len(acts) else 0.3
            cx = lx_start + idx * lx_gap
            if idx > 0:
                c.create_line(cx - lx_gap + 20, 174, cx - 20, 174, fill="#4c1d95", width=2)
            for row_i, cy in enumerate((148, 174, 200)):
                r = 8 if row_i == 1 else 6
                intensity = max(0.2, min(1.0, act * (1.0 if row_i == 1 else 0.8)))
                fill_col = COLOR_AI if intensity > 0.55 else "#3b1d5e"
                c.create_oval(
                    cx - r, cy - r, cx + r, cy + r, fill=fill_col, outline=COLOR_CPU, width=1
                )
            c.create_text(cx, 216, text=lbl, fill=FG_MUTED, font=("Consolas", 7))

        # Barras de probabilidad de las 5 estrategias DJ
        px = min(w - 220, 485)
        bar_w = max(80, w - px - 60)
        strat_names = ("bass_swap", "stem_swap", "acapella_out", "drum_roll_cut", "filter_sweep")
        for s_i, s_name in enumerate(strat_names):
            y = 128 + s_i * 18
            p = float(probs.get(s_name, 0.0))
            c.create_text(
                px - 6, y + 6, text=s_name, fill=FG_MUTED, anchor="e", font=("Consolas", 7)
            )
            c.create_rectangle(px, y, px + bar_w, y + 11, fill=BG_ELEVATED, outline="")
            if p > 0.01:
                c.create_rectangle(
                    px, y, px + max(2, int(bar_w * p)), y + 11, fill=COLOR_AI, outline=""
                )
            c.create_text(
                px + bar_w + 6,
                y + 6,
                text=f"{int(p * 100):2d}%",
                fill=FG_PRIMARY,
                anchor="w",
                font=("Consolas", 7),
            )

    def _draw_usage_chart(self) -> None:
        c = self.usage_canvas
        c.delete("all")
        w = max(c.winfo_width(), 640)
        h = max(c.winfo_height(), 145)
        pad_l, pad_r, pad_t, pad_b = 34, 14, 10, 22
        plot_w = max(10, w - pad_l - pad_r)
        plot_h = max(10, h - pad_t - pad_b)

        for pct in (0, 25, 50, 75, 100):
            y = pad_t + plot_h - (pct / 100.0) * plot_h
            c.create_line(pad_l, y, w - pad_r, y, fill="#1e293b", dash=(2, 3))
            c.create_text(16, y, text=f"{pct}%", fill=FG_MUTED, font=("Consolas", 7))

        def plot_series(values: deque[float], color: str) -> None:
            pts: list[float] = []
            n = len(values)
            for idx, val in enumerate(values):
                x = pad_l + (idx / max(1, n - 1)) * plot_w
                y = pad_t + plot_h - (max(0.0, min(100.0, val)) / 100.0) * plot_h
                pts.extend([x, y])
            if len(pts) >= 4:
                c.create_line(*pts, fill=color, width=2, smooth=True)

        plot_series(self._ram_hist, COLOR_RAM)
        plot_series(self._cpu_hist, COLOR_CPU)
        plot_series(self._gpu_hist, COLOR_GPU)

        legend_font = ("Segoe UI", 8, "bold")
        c.create_text(pad_l + 30, h - 10, text="■ CPU", fill=COLOR_CPU, font=legend_font)
        c.create_text(pad_l + 90, h - 10, text="■ RAM", fill=COLOR_RAM, font=legend_font)
        c.create_text(pad_l + 155, h - 10, text="■ GPU", fill=COLOR_GPU, font=legend_font)

    def _draw_stem_bars(self, stem_levels: dict[str, float]) -> None:
        c = self.stem_canvas
        c.delete("all")
        w = max(c.winfo_width(), 640)
        bars = [
            ("VOCALS", stem_levels.get("vocals", 0.0), COLOR_RAM, 10),
            ("DRUMS", stem_levels.get("drums", 0.0), COLOR_CPU, 35),
            ("BASS", stem_levels.get("bass", 0.0), COLOR_WARN, 60),
            ("OTHER", stem_levels.get("other", 0.0), COLOR_GPU, 85),
        ]
        bar_max_w = max(60, w - 160)
        for label, level, col, y in bars:
            clamped = max(0.0, min(1.0, float(level)))
            c.create_text(44, y + 7, text=label, fill=FG_PRIMARY, font=("Consolas", 8, "bold"))
            c.create_rectangle(88, y, 88 + bar_max_w, y + 14, fill=BG_ELEVATED, outline="")
            fill_w = max(2, int(bar_max_w * clamped))
            c.create_rectangle(88, y, 88 + fill_w, y + 14, fill=col, outline="")
            c.create_text(
                88 + bar_max_w + 32,
                y + 7,
                text=f"{int(clamped * 100):3d}%",
                fill=col,
                font=("Consolas", 8, "bold"),
            )

    def _tick(self) -> None:
        if self._closed:
            return

        metrics = sample_system_metrics()
        self._cpu_hist.append(metrics["cpu_pct"])
        self._ram_hist.append(metrics["ram_pct"])
        self._gpu_hist.append(metrics["gpu_pct"])

        state = self._state_provider()
        self.header_var.set(
            f"Demucs: {state.get('model', 'htdemucs')}  |  "
            f"DeepDJNet: {int(state.get('dj_params', 0)):,} params  |  "
            f"Dispositivo: {str(state.get('device', 'cpu')).upper()}  |  "
            f"Caché: {state.get('cached', 0)}/{state.get('total', 0)}"
        )
        self.metrics_var.set(
            f"CPU: {metrics['cpu_pct']:.1f}%  |  "
            f"RAM: {metrics['ram_pct']:.1f}% ({metrics['ram_used_gb']:.1f} GB)  |  "
            f"GPU: {metrics['gpu_label']}"
        )

        self._draw_architecture(state)
        self._draw_usage_chart()
        self._draw_stem_bars(state.get("stem_levels", {}))
        self._drain_messages()

        self.after(500, self._tick)

    def _on_close(self) -> None:
        self._closed = True
        self.destroy()
