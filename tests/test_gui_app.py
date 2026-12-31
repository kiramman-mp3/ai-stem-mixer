"""Prueba de humo de la ventana: se construye, navega, guarda ajustes y corre el tutorial."""

import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

from src.settings import AppSettings, load_settings, save_settings

try:
    _probe = tk.Tk()
    _probe.destroy()
    HAS_DISPLAY = True
except tk.TclError:
    HAS_DISPLAY = False


@unittest.skipUnless(HAS_DISPLAY, "requiere una pantalla para Tk")
class GuiAppSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        from src.gui import StemMixerGUI

        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.settings_path = tmp / "settings.json"
        save_settings(AppSettings(tutorial_done=True, transition_bars=16), self.settings_path)
        self.app = StemMixerGUI(
            db_path=tmp / "lib.db", cache_dir=tmp / "stems", settings_path=self.settings_path
        )
        self.app.root.withdraw()
        self.app.root.update()

    def tearDown(self) -> None:
        self.app._on_close()
        self._tmp.cleanup()

    def test_training_locks_the_app_and_monitor_only_queues(self) -> None:
        # Un solo test (una ventana Tk) para no sumar instancias: ver CONTEXTO.md.
        messages: list[str] = []
        started: list[object] = []

        class FakeThread:
            """Registra el hilo sin lanzarlo: crear hilos reales entre varias
            instancias de Tk en un mismo proceso hace fallar a Tcl en Windows."""

            def __init__(self, target: object, args: tuple = (), daemon: bool = False) -> None:
                self.target = target

            def start(self) -> None:
                started.append(self.target)

        with patch.object(self.app, "_train_brain_worker") as worker, patch(
            "src.gui.threading.Thread", FakeThread
        ):
            self.app._set_busy(True, "Analizando…")
            self.app._run_train_brain(messages.append)
            self.assertEqual(started, [])
            self.assertIn("Espera", messages[-1])

            self.app._set_busy(False)
            self.app._run_train_brain(messages.append)
            self.assertTrue(self.app._busy)  # bloqueada mientras entrena
            self.assertEqual(started, [worker])

        for kind in ("brain_trained", "brain_failed"):
            self.app._set_busy(True)
            self.app._events.put((kind, "fallo de prueba"))
            self.app._poll_ui_loop()
            self.assertFalse(self.app._busy, kind)

        # El monitor: lo que llaman los hilos solo encola; Tk lo muestra en _tick.
        from src.nn_monitor import NeuralNetworkMonitorWindow

        win = NeuralNetworkMonitorWindow(self.app.root, self.app._get_nn_monitor_state)
        try:
            # Lo que llaman los hilos de trabajo: solo encola, no toca Tk.
            win._set_verify_msg("desde un hilo")
            self.assertNotEqual(win.verify_var.get(), "desde un hilo")
            win._drain_messages()
            self.assertEqual(win.verify_var.get(), "desde un hilo")
        finally:
            win._on_close()

    def test_pages_and_empty_library_state(self) -> None:
        for page in ("home", "library", "mix", "listen", "export", "settings"):
            self.app.show_page(page)
            self.assertEqual(self.app.current_page, page)
        self.assertEqual(self.app.home_cta_var.get(), "Empezar: elegir mi música")
        self.app._on_home_cta()
        self.assertEqual(self.app.current_page, "library")
        self.assertEqual(self.app.bars_var.get(), "16")

    def test_settings_are_saved(self) -> None:
        self.app.bars_var.set("32")
        self.app.brain_decides_var.set(True)
        self.app._save_settings()
        saved = load_settings(self.settings_path)
        self.assertEqual(saved.transition_bars, 32)
        self.assertTrue(saved.brain_decides)

    def test_tutorial_walks_all_steps_and_is_remembered(self) -> None:
        from src.gui_tutorial import TUTORIAL_STEPS

        self.app.settings.tutorial_done = False
        self.app._start_tutorial()
        for idx, step in enumerate(TUTORIAL_STEPS):
            self.app._show_tutorial_step(idx)
            self.app.root.update()
            self.assertTrue(self.app.tutorial_active)
            self.assertEqual(self.app.current_page, step.page)
            self.assertTrue(hasattr(self.app, step.target), step.target)
        self.app._end_tutorial()
        self.assertFalse(self.app.tutorial_active)
        self.assertTrue(load_settings(self.settings_path).tutorial_done)


if __name__ == "__main__":
    unittest.main()
