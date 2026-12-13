"""Ventana dedicada para visualizar gráficos y uso de la red neuronal Demucs."""

from __future__ import annotations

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
    """Ventana secundaria con arquitectura htdemucs, CPU/RAM/GPU y energía por stem."""

    def __init__(
        self,
        parent: tk.Tk,
        state_provider: Callable[[], dict[str, Any]],
    ) -> None:
        super().__init__(parent)
        self.title("Monitor de Red Neuronal — Hybrid Transformer Demucs")
        self.geometry("780x620")
        self.minsize(680, 540)
        self.configure(bg=BG_DARK)
        self._state_provider = state_provider
        self._closed = False

        self._cpu_hist: deque[float] = deque([0.0] * 60, maxlen=60)
        self._ram_hist: deque[float] = deque([0.0] * 60, maxlen=60)
        self._gpu_hist: deque[float] = deque([0.0] * 60, maxlen=60)

        self.header_var = tk.StringVar(value="htdemucs · Inicializando...")
        self.metrics_var = tk.StringVar(value="CPU: --%  |  RAM: --%  |  GPU: --")

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._tick()

    def _build_ui(self) -> None:
        top = tk.Frame(self, bg=BG_CARD, padx=14, pady=10)
        top.pack(fill=tk.X, padx=12, pady=(12, 8))

        tk.Label(
            top,
            text="MONITOR DE RED NEURONAL (HTDEMUCS)",
            bg=BG_CARD,
            fg=COLOR_GPU,
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w")
        tk.Label(
            top,
            textvariable=self.header_var,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(2, 0))

        # 1. Diagrama de arquitectura htdemucs
        arch_card = tk.Frame(self, bg=BG_CARD, padx=12, pady=10)
        arch_card.pack(fill=tk.X, padx=12, pady=4)
        tk.Label(
            arch_card,
            text="ARQUITECTURA DE SEPARACIÓN EN 4 STEMS",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", pady=(0, 6))
        self.arch_canvas = tk.Canvas(
            arch_card,
            height=130,
            bg=BG_DARK,
            highlightthickness=0,
        )
        self.arch_canvas.pack(fill=tk.X)

        # 2. Gráfico en tiempo real CPU / RAM / GPU
        chart_card = tk.Frame(self, bg=BG_CARD, padx=12, pady=10)
        chart_card.pack(fill=tk.BOTH, expand=True, padx=12, pady=4)

        chart_head = tk.Frame(chart_card, bg=BG_CARD)
        chart_head.pack(fill=tk.X, pady=(0, 6))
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
            height=180,
            bg=BG_DARK,
            highlightthickness=0,
        )
        self.usage_canvas.pack(fill=tk.BOTH, expand=True)

        # 3. Medidor de energía por stem separado
        stem_card = tk.Frame(self, bg=BG_CARD, padx=12, pady=10)
        stem_card.pack(fill=tk.X, padx=12, pady=(4, 12))
        tk.Label(
            stem_card,
            text="ACTIVIDAD DE STEMS SEPARADOS (VOCALS / DRUMS / BASS / OTHER)",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", pady=(0, 6))
        self.stem_canvas = tk.Canvas(
            stem_card,
            height=110,
            bg=BG_DARK,
            highlightthickness=0,
        )
        self.stem_canvas.pack(fill=tk.X)

    def _draw_architecture(self, is_active: bool) -> None:
        c = self.arch_canvas
        c.delete("all")
        w = max(c.winfo_width(), 640)
        node_fill = "#163529" if is_active else BG_ELEVATED
        node_outline = COLOR_GPU if is_active else "#334155"

        boxes = [
            (20, 42, 135, 88, "Audio\nEstéreo"),
            (175, 16, 305, 56, "Rama STFT\n(Frecuencia)"),
            (175, 74, 305, 114, "Rama Wave\n(Temporal)"),
            (350, 38, 495, 92, "Cross-Transformer\n(htdemucs)"),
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

        # Conexiones
        line_col = COLOR_GPU if is_active else "#475569"
        for coords in (
            (135, 65, 175, 36),
            (135, 65, 175, 94),
            (305, 36, 350, 60),
            (305, 94, 350, 70),
        ):
            c.create_line(*coords, fill=line_col, width=2, arrow=tk.LAST)

        stems = [
            ("Vocals", COLOR_RAM, 10),
            ("Drums", COLOR_CPU, 40),
            ("Bass", COLOR_WARN, 70),
            ("Other", COLOR_GPU, 100),
        ]
        out_x = min(w - 110, 560)
        for label, col, y in stems:
            c.create_line(495, 65, out_x, y + 10, fill=col, width=2, arrow=tk.LAST)
            c.create_rectangle(out_x, y, out_x + 95, y + 20, fill=BG_ELEVATED, outline=col, width=1)
            c.create_text(
                out_x + 48,
                y + 10,
                text=label,
                fill=col,
                font=("Segoe UI", 8, "bold"),
            )

    def _draw_usage_chart(self) -> None:
        c = self.usage_canvas
        c.delete("all")
        w = max(c.winfo_width(), 640)
        h = max(c.winfo_height(), 160)
        pad_l, pad_r, pad_t, pad_b = 34, 14, 12, 22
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

        # Leyenda
        legend_font = ("Segoe UI", 8, "bold")
        c.create_text(pad_l + 30, h - 10, text="■ CPU", fill=COLOR_CPU, font=legend_font)
        c.create_text(pad_l + 90, h - 10, text="■ RAM", fill=COLOR_RAM, font=legend_font)
        c.create_text(pad_l + 155, h - 10, text="■ GPU", fill=COLOR_GPU, font=legend_font)

    def _draw_stem_bars(self, stem_levels: dict[str, float]) -> None:
        c = self.stem_canvas
        c.delete("all")
        w = max(c.winfo_width(), 640)
        bars = [
            ("VOCALS", stem_levels.get("vocals", 0.0), COLOR_RAM, 12),
            ("DRUMS", stem_levels.get("drums", 0.0), COLOR_CPU, 38),
            ("BASS", stem_levels.get("bass", 0.0), COLOR_WARN, 64),
            ("OTHER", stem_levels.get("other", 0.0), COLOR_GPU, 90),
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
            f"Modelo: {state.get('model', 'htdemucs')}  |  "
            f"Dispositivo: {str(state.get('device', 'cpu')).upper()}  |  "
            f"Estado: {state.get('status', 'Inactivo')}  |  "
            f"Caché: {state.get('cached', 0)}/{state.get('total', 0)}"
        )
        self.metrics_var.set(
            f"CPU: {metrics['cpu_pct']:.1f}%  |  "
            f"RAM: {metrics['ram_pct']:.1f}% ({metrics['ram_used_gb']:.1f} GB)  |  "
            f"GPU: {metrics['gpu_label']}"
        )

        self._draw_architecture(bool(state.get("busy", False) or state.get("playing", False)))
        self._draw_usage_chart()
        self._draw_stem_bars(state.get("stem_levels", {}))

        self.after(500, self._tick)

    def _on_close(self) -> None:
        self._closed = True
        self.destroy()
