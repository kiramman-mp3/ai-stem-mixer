"""Pruebas de los ajustes guardados entre sesiones (`src/settings.py`)."""

import json
import tempfile
import unittest
from pathlib import Path

from src.settings import AppSettings, load_settings, save_settings


class SettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "sub" / "settings.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_missing_file_gives_defaults(self) -> None:
        self.assertEqual(load_settings(self.path), AppSettings())

    def test_round_trip(self) -> None:
        original = AppSettings(
            music_folder="C:/música", device="cpu", transition_bars=16,
            brain_decides=True, volume=40.0, tutorial_done=True,
        )
        save_settings(original, self.path)
        self.assertEqual(load_settings(self.path), original)

    def test_corrupt_file_gives_defaults(self) -> None:
        self.path.parent.mkdir(parents=True)
        self.path.write_text("{no es json", encoding="utf-8")
        with self.assertLogs("src.settings", level="WARNING"):
            self.assertEqual(load_settings(self.path), AppSettings())

    def test_wrong_types_and_unknown_keys_fall_back_per_field(self) -> None:
        self.path.parent.mkdir(parents=True)
        self.path.write_text(
            json.dumps({"device": 3, "volume": 50, "tutorial_done": True, "extra": 1}),
            encoding="utf-8",
        )
        loaded = load_settings(self.path)
        self.assertEqual(loaded.device, "auto")
        self.assertEqual(loaded.volume, 50)
        self.assertTrue(loaded.tutorial_done)

    def test_unsupported_transition_bars_fall_back_to_default(self) -> None:
        self.path.parent.mkdir(parents=True)
        for bad in (12, True, 0):
            self.path.write_text(json.dumps({"transition_bars": bad}), encoding="utf-8")
            loaded = load_settings(self.path)
            self.assertEqual(loaded.transition_bars, AppSettings().transition_bars)


if __name__ == "__main__":
    unittest.main()
