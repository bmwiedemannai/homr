import unittest

from homr.clef_key_model import LineReading, correct_voice, key_alter
from homr.transformer.vocabulary import EncodedSymbol


def _note(pitch: str, lift: str = "_", position: str = "upper") -> EncodedSymbol:
    return EncodedSymbol("note_4", pitch, lift, "_", "_", position)


def _reading(clef: str = "G2", key: int = 0, p: float = 0.999) -> dict[str, LineReading]:
    return {"upper": LineReading(clef, p, 0, 0.99, key, p)}


def _line(clef: str, key: int, *notes: EncodedSymbol) -> list[EncodedSymbol]:
    return [
        EncodedSymbol(f"clef_{clef}", position="upper"),
        EncodedSymbol(f"keySignature_{key}", position="upper"),
        *notes,
        EncodedSymbol("barline"),
    ]


class TestClefKeyModel(unittest.TestCase):
    def test_key_alterations(self) -> None:
        self.assertEqual(key_alter(2, "C"), 1)
        self.assertEqual(key_alter(2, "G"), 0)
        self.assertEqual(key_alter(-3, "A"), -1)
        self.assertEqual(key_alter(-3, "D"), 0)

    def test_an_alto_clef_read_as_bass_moves_the_notes(self) -> None:
        # the note on the middle line: D3 under the bass clef, C4 under the alto clef
        note = _note("D3")
        line = _line("F4", 0, note)
        correct_voice([(line, _reading("C3"))])
        self.assertEqual(line[0].rhythm, "clef_C3")
        self.assertEqual(line[0].check["replaced"], "clef_F4")
        self.assertEqual(note.pitch, "C4")

    def test_a_note_takes_the_key_of_its_new_letter(self) -> None:
        # D major: F# from the key; under the alto clef the same place is E, which the key leaves
        note = _note("F3", "#")
        line = _line("F4", 2, note)
        correct_voice([(line, _reading("C3", 2))])
        self.assertEqual((note.pitch, note.lift), ("E4", "_"))

    def test_a_missed_sharp_in_the_key(self) -> None:
        from_key = _note("C5")
        own = _note("G4", "#")  # an accidental of its own, not the key's
        natural = _note("C4", "N")  # a printed natural
        line = _line("G2", 1, from_key, own, natural)
        correct_voice([(line, _reading("G2", 2))])
        self.assertEqual(line[1].rhythm, "keySignature_2")
        self.assertEqual(from_key.lift, "#")
        self.assertEqual(own.lift, "#")
        self.assertEqual(natural.lift, "N")

    def test_a_flat_key_read_one_too_many(self) -> None:
        note = _note("A4", "b")  # A flat from a key of three flats, the print has two
        line = _line("G2", -3, note)
        correct_voice([(line, _reading("G2", -2))])
        self.assertEqual(note.lift, "_")

    def test_an_unsure_model_changes_nothing(self) -> None:
        note = _note("D3")
        line = _line("F4", 0, note)
        correct_voice([(line, _reading("C3", 0, p=0.9))])
        self.assertEqual((line[0].rhythm, note.pitch), ("clef_F4", "D3"))
        self.assertIn("model", line[0].check)

    def test_no_clef_printed_changes_nothing(self) -> None:
        note = _note("F4", "#")
        line = _line("G2", 1, note)
        correct_voice([(line, _reading("none", 0))])
        self.assertEqual((line[0].rhythm, line[1].rhythm, note.lift), ("clef_G2", "keySignature_1", "#"))

    def test_a_clef_change_within_the_line_ends_the_move(self) -> None:
        before, after = _note("D3"), _note("D3")
        line = _line("F4", 0, before, EncodedSymbol("clef_F4", position="upper"), after)
        correct_voice([(line, _reading("C3"))])
        self.assertEqual((before.pitch, after.pitch), ("C4", "D3"))

    def test_the_lower_staff_of_a_grand_staff(self) -> None:
        upper, lower = _note("B4"), _note("B4", position="lower")
        line = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("clef_G2", position="lower"),
            EncodedSymbol("keySignature_0", position="upper"),
            EncodedSymbol("keySignature_0", position="lower"),
            upper,
            lower,
        ]
        readings = {
            "upper": LineReading("G2", 0.999, 0, 0.99, 0, 0.999),
            "lower": LineReading("F4", 0.999, 0, 0.99, 0, 0.999),
        }
        correct_voice([(line, readings)])
        self.assertEqual((upper.pitch, lower.pitch), ("B4", "D3"))
        self.assertEqual(line[1].rhythm, "clef_F4")
