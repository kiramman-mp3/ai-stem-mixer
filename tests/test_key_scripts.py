"""Pruebas de los scripts de referencia de tonalidad."""

from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.evaluate_keys import giantsteps_label
from scripts.fetch_giantsteps import safe_extract, safe_name


class TestKeyScripts(unittest.TestCase):
    def test_giantsteps_labels(self) -> None:
        self.assertEqual(giantsteps_label("D major\n"), "D major")
        self.assertEqual(giantsteps_label("F minor dorian"), "F minor")
        self.assertIsNone(giantsteps_label("E major | E minor"))
        self.assertIsNone(giantsteps_label("A other"))
        self.assertIsNone(giantsteps_label("X"))
        self.assertIsNone(giantsteps_label(""))

    def test_safe_extract_sanitizes_and_blocks_traversal(self) -> None:
        self.assertEqual(safe_name("keys/Tema (Edit)*.txt"), "keys/Tema (Edit)_.txt")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "ok.zip"
            with zipfile.ZipFile(good, "w") as zf:
                zf.writestr("keys/a*.txt", "C major")
            self.assertEqual(safe_extract(good, root / "out"), 1)
            self.assertTrue((root / "out" / "keys" / "a_.txt").is_file())

            bad = root / "bad.zip"
            with zipfile.ZipFile(bad, "w") as zf:
                zf.writestr("../fuera.txt", "x")
            with self.assertRaises(RuntimeError):
                safe_extract(bad, root / "out")
            self.assertFalse((root / "fuera.txt").exists())


if __name__ == "__main__":
    unittest.main()
