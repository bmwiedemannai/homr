import unittest
from types import SimpleNamespace

from homr.staff_of_head import move_notes_to_the_staff_of_their_head
from homr.transformer.vocabulary import EncodedSymbol


class Page:
    """
    A grand staff, treble above bass. Every note gets a notehead of its own unless
    it is told to share one; `place` is the head's Note.position (bottom line = 1,
    top line = 9) on the staff the head lies in.
    """

    def __init__(self) -> None:
        self.symbols: list[EncodedSymbol] = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("clef_F4", position="lower"),
        ]
        self.heads: list[tuple[float, float]] = []
        self.notes: list[SimpleNamespace] = []

    def note(
        self, pitch: str, voice: str, place: int, rhythm: str = "note_4", share: bool = False
    ) -> EncodedSymbol:
        symbol = EncodedSymbol(rhythm, pitch=pitch, position=voice)
        if share:
            symbol.image_coordinates = self.heads[-1]
        else:
            symbol.image_coordinates = (10.0 * len(self.heads), float(place))
            self.heads.append(symbol.image_coordinates)
            self.notes.append(SimpleNamespace(position=place))
        self.symbols.append(symbol)
        return symbol

    def chord(self) -> None:
        self.symbols.append(EncodedSymbol("chord"))

    def three_beats(self) -> None:
        # E4 G4 B4 on the lines of the treble staff, G2 B2 D3 on those of the bass staff
        for upper, lower, place in (("E4", "G2", 1), ("G4", "B2", 3), ("B4", "D3", 5)):
            self.note(upper, "upper", place)
            self.chord()
            self.note(lower, "lower", place)

    def move(self) -> int:
        return move_notes_to_the_staff_of_their_head(self.symbols, self.heads, self.notes)  # type: ignore[arg-type]


class TestStaffOfHead(unittest.TestCase):
    def test_a_note_whose_head_lies_in_the_other_staff_joins_the_voice_of_its_length(self) -> None:
        page = Page()
        page.three_beats()
        page.note("B4", "upper", 5, "note_2.")
        page.chord()
        tenor = page.note("G3", "upper2", 8, "note_2.")  # the top space of the bass staff
        page.chord()
        bass = page.note("E3", "lower", 6, "note_2.")
        self.assertEqual(page.move(), 1)
        self.assertEqual(tenor.position, "lower")
        self.assertEqual(tenor.pitch, "G3")
        self.assertEqual(tenor.check, {"staff": "head"})
        self.assertEqual(bass.position, "lower")

    def test_it_takes_a_free_voice_where_no_note_there_has_its_length(self) -> None:
        page = Page()
        page.three_beats()
        tenor = page.note("G3", "upper2", 8, "note_2.")
        page.chord()
        page.note("E3", "lower", 6, "note_4")
        self.assertEqual(page.move(), 1)
        self.assertEqual(tenor.position, "lower2")

    def test_it_stays_where_both_voices_of_the_other_staff_are_taken(self) -> None:
        page = Page()
        page.three_beats()
        tenor = page.note("G3", "upper2", 8, "note_2.")
        page.chord()
        page.note("E3", "lower", 6, "note_4")
        page.chord()
        page.note("C3", "lower2", 4, "note_8")
        self.assertEqual(page.move(), 0)
        self.assertEqual(tenor.position, "upper2")
        self.assertEqual(tenor.check, {})

    def test_a_note_on_a_ledger_line_stays(self) -> None:
        # C4: one ledger line above the bass staff or one below the treble staff. The
        # head cannot say which staff it belongs to, the reading can.
        page = Page()
        page.three_beats()
        middle = page.note("C4", "upper", 11)
        self.assertEqual(page.move(), 0)
        self.assertEqual(middle.position, "upper")

    def test_a_note_that_shares_its_head_stays(self) -> None:
        page = Page()
        page.three_beats()
        page.note("G3", "lower", 8)
        page.chord()
        shared = page.note("G3", "upper2", 8, share=True)
        self.assertEqual(page.move(), 0)
        self.assertEqual(shared.position, "upper2")

    def test_a_note_that_fits_neither_staff_stays(self) -> None:
        page = Page()
        page.three_beats()
        odd = page.note("A3", "upper2", 8)  # G3 would stand there in the bass staff
        self.assertEqual(page.move(), 0)
        self.assertEqual(odd.position, "upper2")

    def test_nothing_moves_while_a_staff_has_too_few_notes_to_know_its_clef(self) -> None:
        page = Page()
        for upper, lower, place in (("E4", "G2", 1), ("G4", "B2", 3)):
            page.note(upper, "upper", place)
            page.chord()
            page.note(lower, "lower", place)
        page.note("B4", "upper", 5)
        tenor = page.note("G3", "upper2", 8)
        self.assertEqual(page.move(), 0)
        self.assertEqual(tenor.position, "upper2")

    def test_a_clef_change_starts_anew(self) -> None:
        # after a change to the treble clef on the lower staff both staffs read alike:
        # the head no longer tells them apart
        page = Page()
        page.three_beats()
        page.symbols.append(EncodedSymbol("clef_G2", position="lower"))
        for upper, lower, place in (("E4", "E4", 1), ("G4", "G4", 3), ("B4", "B4", 5)):
            page.note(upper, "upper", place)
            page.chord()
            page.note(lower, "lower", place)
        late = page.note("G3", "upper2", 8)
        self.assertEqual(page.move(), 0)
        self.assertEqual(late.position, "upper2")


if __name__ == "__main__":
    unittest.main()
