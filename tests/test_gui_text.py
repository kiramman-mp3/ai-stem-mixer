"""Pruebas de los textos sencillos que muestra la interfaz (`src/gui_text.py`)."""

import unittest

from src.gui_text import (
    DEVICE_CHOICES,
    STRATEGY_CHOICES,
    choice_help,
    choice_label,
    choice_value,
    key_label,
    song_title,
    strategy_label,
)
from src.mixer import TransitionStrategy


class GuiTextTests(unittest.TestCase):
    def test_every_strategy_has_a_friendly_label_and_help(self) -> None:
        values = {c.value for c in STRATEGY_CHOICES}
        self.assertEqual(values, {"auto", *(s.value for s in TransitionStrategy)})
        for choice in STRATEGY_CHOICES:
            self.assertTrue(choice.label and choice.help)
            self.assertNotIn("_", choice.label)

    def test_label_value_round_trip(self) -> None:
        for choice in DEVICE_CHOICES:
            label = choice_label(DEVICE_CHOICES, choice.value)
            self.assertEqual(choice_value(DEVICE_CHOICES, label), choice.value)
        self.assertEqual(choice_label(DEVICE_CHOICES, "desconocido"), "desconocido")
        self.assertEqual(choice_help(DEVICE_CHOICES, "desconocido"), "")

    def test_strategy_label(self) -> None:
        self.assertEqual(strategy_label("bass_swap"), "Intercambio de bajos")
        self.assertEqual(strategy_label(None), "—")

    def test_key_label(self) -> None:
        self.assertEqual(key_label("A minor"), "La menor")
        self.assertEqual(key_label("Bb major"), "Sib mayor")
        self.assertEqual(key_label("8A"), "8A")

    def test_song_title(self) -> None:
        self.assertEqual(song_title("Artista - Tema.mp3"), "Artista - Tema")
        self.assertEqual(song_title("sin_extension"), "sin_extension")


if __name__ == "__main__":
    unittest.main()
