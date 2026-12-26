import unittest

from homr.position_snap import snap_to_noteheads
from homr.transformer.vocabulary import EncodedSymbol

UNIT = 10.0


def note(pitch: str, position: str, at: tuple[float, float]) -> EncodedSymbol:
    symbol = EncodedSymbol("note_4", pitch, position=position)
    symbol.image_coordinates = at
    return symbol


def chord(*notes: EncodedSymbol) -> list[EncodedSymbol]:
    out: list[EncodedSymbol] = []
    for symbol in notes:
        if out:
            out.append(EncodedSymbol("chord"))
        out.append(symbol)
    return out


class TestPositionSnap(unittest.TestCase):
    def test_a_unison_of_two_voices_shares_its_head(self) -> None:
        """
        Soprano and alto on one pitch are one printed head. The alto took the next free
        head of the column, which was the tenor's in the staff below, and the tenor the
        bass's: three notes on wrong places.
        """
        upper, tenor, bass = (100.0, 50.0), (101.0, 150.0), (101.0, 170.0)
        symbols = chord(
            note("C5", "upper", (97.0, 55.0)),
            note("C5", "upper", (97.0, 58.0)),
            note("E3", "lower", (97.0, 148.0)),
            note("C3", "lower", (97.0, 166.0)),
        )
        moved = snap_to_noteheads(symbols, [upper, tenor, bass], UNIT)
        self.assertEqual(moved, 4)
        places = [s.image_coordinates for s in symbols if s.rhythm.startswith("note")]
        self.assertEqual(places, [upper, upper, tenor, bass])

    def test_the_same_pitch_in_the_other_staff_is_another_head(self) -> None:
        upper, lower = (100.0, 80.0), (100.0, 120.0)
        symbols = chord(note("C4", "upper", (98.0, 85.0)), note("C4", "lower", (98.0, 110.0)))
        snap_to_noteheads(symbols, [upper, lower], UNIT)
        places = [s.image_coordinates for s in symbols if s.rhythm.startswith("note")]
        self.assertEqual(places, [upper, lower])

    def test_the_notes_of_a_chord_take_a_head_each(self) -> None:
        first, second = (100.0, 50.0), (104.0, 55.0)
        symbols = chord(note("C5", "upper", (99.0, 52.0)), note("B4", "upper", (99.0, 53.0)))
        snap_to_noteheads(symbols, [first, second], UNIT)
        places = [s.image_coordinates for s in symbols if s.rhythm.startswith("note")]
        self.assertEqual(places, [first, second])

    def test_a_unison_alone_in_its_column_is_as_before(self) -> None:
        head = (100.0, 50.0)
        symbols = chord(note("C5", "upper", (97.0, 55.0)), note("C5", "upper", (97.0, 58.0)))
        snap_to_noteheads(symbols, [head], UNIT)
        places = [s.image_coordinates for s in symbols if s.rhythm.startswith("note")]
        self.assertEqual(places, [head, head])
