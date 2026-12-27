import unittest
from types import SimpleNamespace

from homr.model import Staff, StaffPoint
from homr.staff_of_head import move_notes_to_the_staff_of_their_head, staff_of_heads
from homr.transformer.vocabulary import EncodedSymbol


class Page:
    """
    A grand staff, treble above bass. Every note gets a notehead of its own unless
    it is told to share one; `place` is the head's Note.position (bottom line = 1,
    top line = 9) on the staff the segmentation gave the head to. `lies` says in which
    staff's five lines the head is on the page: "read" (the staff the note was read
    on, if the place is on its lines), "other", or None for a head on ledger lines.
    """

    def __init__(self) -> None:
        self.symbols: list[EncodedSymbol] = [
            EncodedSymbol("clef_G2", position="upper"),
            EncodedSymbol("clef_F4", position="lower"),
        ]
        self.heads: list[tuple[float, float]] = []
        self.notes: list[SimpleNamespace] = []
        self.in_lower: list[bool | None] = []

    def note(  # noqa: PLR0913
        self,
        pitch: str,
        voice: str,
        place: int,
        rhythm: str = "note_4",
        share: bool = False,
        lies: str | None = "read",
    ) -> EncodedSymbol:
        symbol = EncodedSymbol(rhythm, pitch=pitch, position=voice)
        if share:
            symbol.image_coordinates = self.heads[-1]
        else:
            symbol.image_coordinates = (10.0 * len(self.heads), float(place))
            self.heads.append(symbol.image_coordinates)
            self.notes.append(SimpleNamespace(position=place))
            on_lines = 1 <= place <= 9  # noqa: PLR2004
            read_lower = voice.startswith("lower")
            self.in_lower.append(
                None if lies is None or not on_lines else read_lower ^ (lies == "other")
            )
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
        return move_notes_to_the_staff_of_their_head(
            self.symbols, self.heads, self.notes, self.in_lower  # type: ignore[arg-type]
        )


class TestStaffOfHead(unittest.TestCase):
    def test_a_note_whose_head_lies_in_the_other_staff_joins_the_voice_of_its_length(self) -> None:
        page = Page()
        page.three_beats()
        page.note("B4", "upper", 5, "note_2.")
        page.chord()
        tenor = page.note("G3", "upper2", 8, "note_2.", lies="other")  # the top space of the bass staff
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
        tenor = page.note("G3", "upper2", 8, "note_2.", lies="other")
        page.chord()
        page.note("E3", "lower", 6, "note_4")
        self.assertEqual(page.move(), 1)
        self.assertEqual(tenor.position, "lower2")

    def test_it_stays_where_both_voices_of_the_other_staff_are_taken(self) -> None:
        page = Page()
        page.three_beats()
        tenor = page.note("G3", "upper2", 8, "note_2.", lies="other")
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
        odd = page.note("A3", "upper2", 8, lies="other")  # G3 would stand there in the bass staff
        self.assertEqual(page.move(), 0)
        self.assertEqual(odd.position, "upper2")

    def test_nothing_moves_while_a_staff_has_too_few_notes_to_know_its_clef(self) -> None:
        page = Page()
        for upper, lower, place in (("E4", "G2", 1), ("G4", "B2", 3)):
            page.note(upper, "upper", place)
            page.chord()
            page.note(lower, "lower", place)
        page.note("B4", "upper", 5)
        tenor = page.note("G3", "upper2", 8, lies="other")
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
        late = page.note("G3", "upper2", 8, lies="other")
        self.assertEqual(page.move(), 0)
        self.assertEqual(late.position, "upper2")

    def test_a_note_in_the_lines_of_its_own_staff_stays(self) -> None:
        """
        Two violin staffs of a full score read as one part, both in the treble clef
        until the lower one changes to the bass clef. The upper staff plays mostly B3
        under its lines; the segmentation gave those heads to the staff below, six
        steps above its top line (place 15), so by the count of all notes the upper
        staff seemed to read 17 steps off and its F#4 inside the lines seemed to fit
        only the staff below.
        """
        page = Page()
        page.symbols[1] = EncodedSymbol("clef_G2", position="lower")
        for _ in range(4):
            page.note("B3", "upper", 15)
            page.chord()
            page.note("E4", "lower", 1)
        inside = page.note("F4", "upper", 2)  # the first space of the upper staff
        self.assertEqual(page.move(), 0)
        self.assertEqual(inside.position, "upper")
        self.assertEqual(inside.check, {})

    def test_what_fits_a_staff_is_learned_from_the_heads_in_its_lines(self) -> None:
        # the low notes of the upper staff, counted from the staff below, do not hide
        # that a tenor note in the lines of the bass staff was read above
        page = Page()
        page.three_beats()
        for _ in range(5):
            page.note("B3", "upper", 10, lies=None)  # counted from the bass staff
        tenor = page.note("G3", "upper2", 8, "note_2.", lies="other")
        self.assertEqual(page.move(), 1)
        self.assertEqual(tenor.position, "lower")

    def test_a_head_that_was_not_seen_in_the_other_staff_stays(self) -> None:
        # the pitch alone would fit the bass staff; the head is not in its lines
        page = Page()
        page.three_beats()
        low = page.note("G3", "upper2", 8, lies=None)
        self.assertEqual(page.move(), 0)
        self.assertEqual(low.position, "upper2")


class TestStaffOfHeads(unittest.TestCase):
    def staff(self, lines: list[float]) -> Staff:
        return Staff([StaffPoint(float(x), list(lines), 0.0) for x in range(0, 400, 100)])

    def heads(self, staff: Staff, ys: list[float]) -> list[bool | None]:
        staff.get_notes = lambda: [SimpleNamespace(center=(150.0, y)) for y in ys]  # type: ignore[method-assign,misc]
        return staff_of_heads(staff)

    def test_a_head_belongs_to_the_staff_whose_lines_it_lies_in(self) -> None:
        both = self.staff([100, 110, 120, 130, 140, 200, 210, 220, 230, 240])
        # top line, a space, bottom line of the upper staff; then the lower staff
        self.assertEqual(self.heads(both, [100, 125, 140]), [False, False, False])
        self.assertEqual(self.heads(both, [200, 215, 241]), [True, True, True])

    def test_a_head_on_ledger_lines_belongs_to_neither(self) -> None:
        both = self.staff([100, 110, 120, 130, 140, 200, 210, 220, 230, 240])
        # the space under the upper staff, between the staffs, the space above the lower
        self.assertEqual(self.heads(both, [145, 170, 195, 90, 250]), [None] * 5)

    def test_a_part_of_one_staff_has_no_other_staff(self) -> None:
        one = self.staff([100, 110, 120, 130, 140])
        self.assertEqual(self.heads(one, [120]), [None])


if __name__ == "__main__":
    unittest.main()
