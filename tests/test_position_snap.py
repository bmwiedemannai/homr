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


class TestTheOrderOfTheChord(unittest.TestCase):
    def places(self, symbols: list[EncodedSymbol]) -> list[tuple[float, float] | None]:
        return [s.image_coordinates for s in symbols if s.rhythm.startswith("note")]

    def test_a_far_attention_point_does_not_shift_the_other_notes(self) -> None:
        """
        A photo of a song book, soprano, alto, tenor and bass on one beat: the attention
        point of the soprano's A4 lay eight staff spaces low. It took the tenor's head,
        the tenor the bass's and the bass the soprano's.
        """
        heads = [(1626.0, 471.0), (1627.0, 511.0), (1629.0, 776.0), (1631.0, 838.0)]
        symbols = chord(
            note("A4", "upper", (1604.0, 679.0)),
            note("E4", "upper", (1644.0, 534.0)),
            note("A3", "lower", (1613.0, 784.0)),
            note("C3", "lower", (1647.0, 854.0)),
        )
        snap_to_noteheads(symbols, heads, 52.0)
        self.assertEqual(self.places(symbols), heads)

    def test_attention_points_close_together_leave_the_order_to_the_pitches(self) -> None:
        # the three points lie within half a space, in another order than the notes
        top, middle, bottom = (100.0, 40.0), (100.0, 50.0), (100.0, 60.0)
        symbols = chord(
            note("E4", "upper", (99.0, 49.0)),
            note("C4", "upper", (99.0, 47.0)),
            note("G4", "upper", (99.0, 52.0)),
        )
        snap_to_noteheads(symbols, [bottom, top, middle], UNIT)
        self.assertEqual(self.places(symbols), [middle, bottom, top])

    def test_the_heads_of_a_column_need_not_come_from_top_to_bottom(self) -> None:
        # the column is ordered by x: the lower head of a second stands left of the upper one
        lower, upper = (100.0, 60.0), (104.0, 55.0)
        symbols = chord(note("C5", "upper", (99.0, 58.0)), note("B4", "upper", (99.0, 57.0)))
        snap_to_noteheads(symbols, [lower, upper], UNIT)
        self.assertEqual(self.places(symbols), [upper, lower])

    def test_a_second_voice_of_a_staff_is_a_note_of_that_staff(self) -> None:
        heads = [(100.0, 50.0), (100.0, 60.0), (101.0, 150.0), (101.0, 170.0)]
        symbols = chord(
            note("C5", "upper", (97.0, 110.0)),
            note("A4", "upper2", (97.0, 58.0)),
            note("E3", "lower", (97.0, 146.0)),
            note("C3", "lower2", (97.0, 100.0)),
        )
        snap_to_noteheads(symbols, heads, UNIT)
        self.assertEqual(self.places(symbols), heads)

    def test_a_unison_with_a_far_attention_point_still_shares_its_head(self) -> None:
        upper, tenor, bass = (100.0, 50.0), (101.0, 150.0), (101.0, 170.0)
        symbols = chord(
            note("C5", "upper", (97.0, 55.0)),
            note("C5", "upper2", (97.0, 140.0)),
            note("E3", "lower", (97.0, 152.0)),
            note("C3", "lower", (97.0, 166.0)),
        )
        snap_to_noteheads(symbols, [upper, tenor, bass], UNIT)
        self.assertEqual(self.places(symbols), [upper, upper, tenor, bass])

    def test_a_head_too_many_stays_free_where_no_attention_point_is_near(self) -> None:
        soprano, speck, tenor, bass = (100.0, 50.0), (101.0, 95.0), (101.0, 150.0), (101.0, 170.0)
        symbols = chord(
            note("C5", "upper", (97.0, 56.0)),
            note("E3", "lower", (97.0, 146.0)),
            note("C3", "lower", (97.0, 166.0)),
        )
        snap_to_noteheads(symbols, [soprano, speck, tenor, bass], UNIT)
        self.assertEqual(self.places(symbols), [soprano, tenor, bass])

    def test_a_missing_head_makes_two_neighbours_share_one(self) -> None:
        soprano, bass = (100.0, 50.0), (101.0, 170.0)
        symbols = chord(
            note("C5", "upper", (97.0, 56.0)),
            note("E3", "lower", (97.0, 146.0)),
            note("C3", "lower", (97.0, 166.0)),
        )
        moved = snap_to_noteheads(symbols, [soprano, bass], UNIT)
        self.assertEqual(moved, 3)
        self.assertEqual(self.places(symbols), [soprano, bass, bass])

    def test_a_head_too_many_at_the_bottom_stays_free(self) -> None:
        soprano, tenor, bass, speck = (100.0, 50.0), (101.0, 150.0), (101.0, 170.0), (101.0, 215.0)
        symbols = chord(
            note("C5", "upper", (97.0, 56.0)),
            note("E3", "lower", (97.0, 146.0)),
            note("C3", "lower", (97.0, 175.0)),
        )
        snap_to_noteheads(symbols, [soprano, tenor, bass, speck], UNIT)
        self.assertEqual(self.places(symbols), [soprano, tenor, bass])

    def test_two_missing_heads_make_three_notes_share_one(self) -> None:
        soprano, bass = (100.0, 50.0), (101.0, 170.0)
        symbols = chord(
            note("C5", "upper", (97.0, 56.0)),
            note("G3", "lower", (97.0, 140.0)),
            note("E3", "lower", (97.0, 150.0)),
            note("C3", "lower", (97.0, 166.0)),
        )
        snap_to_noteheads(symbols, [soprano, bass], UNIT)
        self.assertEqual(self.places(symbols), [soprano, bass, bass, bass])

    def test_a_pitch_without_a_place_in_the_order_takes_the_nearest_head(self) -> None:
        upper, lower = (100.0, 50.0), (100.0, 150.0)
        symbols = chord(note("x", "upper", (99.0, 140.0)), note("C3", "lower", (99.0, 60.0)))
        snap_to_noteheads(symbols, [upper, lower], UNIT)
        self.assertEqual(self.places(symbols), [lower, upper])


class TestWhatWasReadWrong(unittest.TestCase):
    """The order of the print is what the transformer read. Where that is wrong and the
    attention points say so clearly, the other notes of the chord keep their heads."""

    def places(self, symbols: list[EncodedSymbol]) -> list[tuple[float, float] | None]:
        return [s.image_coordinates for s in symbols if s.rhythm.startswith("note")]

    def test_a_pitch_read_too_low_does_not_take_the_chord_off_its_heads(self) -> None:
        # C5 G4 E4 C4 on one staff, the top note read as B3
        heads = [(100.0, 40.0), (100.0, 55.0), (100.0, 65.0), (100.0, 75.0)]
        symbols = chord(
            note("B3", "upper", (99.0, 42.0)),
            note("G4", "upper", (99.0, 54.0)),
            note("E4", "upper", (99.0, 66.0)),
            note("C4", "upper", (99.0, 73.0)),
        )
        snap_to_noteheads(symbols, heads, UNIT)
        self.assertEqual(self.places(symbols), heads)

    def test_a_note_given_to_the_other_staff_keeps_its_head(self) -> None:
        # the bass's C3 read as a note of the upper staff: its head is still the lowest one
        soprano, alto, tenor, bass = (100.0, 50.0), (100.0, 65.0), (101.0, 150.0), (101.0, 170.0)
        symbols = chord(
            note("A4", "upper", (97.0, 52.0)),
            note("E4", "upper", (97.0, 66.0)),
            note("A3", "lower", (97.0, 148.0)),
            note("C3", "upper2", (97.0, 168.0)),
        )
        snap_to_noteheads(symbols, [soprano, alto, tenor, bass], UNIT)
        self.assertEqual(self.places(symbols), [soprano, alto, tenor, bass])

    def test_one_far_attention_point_is_not_such_a_case(self) -> None:
        # as in the photo: one point lies far off, the others near their heads; the order of
        # the attention points would put three notes on wrong heads
        heads = [(1626.0, 471.0), (1627.0, 511.0), (1629.0, 776.0), (1631.0, 838.0)]
        symbols = chord(
            note("A4", "upper", (1604.0, 679.0)),
            note("E4", "upper", (1644.0, 534.0)),
            note("A3", "lower", (1613.0, 784.0)),
            note("C3", "lower", (1647.0, 854.0)),
        )
        snap_to_noteheads(symbols, heads, 52.0)
        self.assertEqual(self.places(symbols), heads)
