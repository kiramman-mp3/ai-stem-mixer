"""Prueba de humo de la ventana: se construye, navega, guarda ajustes y corre el tutorial."""

import tempfile
import tkinter as tk
import unittest
from pathlib import Path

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
