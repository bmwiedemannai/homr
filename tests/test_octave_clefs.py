import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.octave_clefs import ClefFinding, _find_clef, decide_voice, find_eight
from homr.transformer.vocabulary import EncodedSymbol, remove_duplicated_symbols
from homr.type_definitions import NDArray

UNIT = 20  # distance of two staff lines in the drawings


def _paper() -> NDArray:
    """A piece of a page below a staff, with its bottom line and the tail of a clef."""
    image = np.full((5 * UNIT, 5 * UNIT), 255, np.uint8)
    image[3:6] = 0
    cv2.line(image, (60, 3), (60, 22), 0, 3)
    return image


def _draw_eight(image: NDArray, x: int, y: int, lean: int = 0) -> None:
    """An 8 with its upper ring at (x + lean, y), about one and a half staff spaces high."""
    cv2.ellipse(image, (x + lean, y), (6, 5), 0, 0, 360, 0, 4)
    cv2.ellipse(image, (x, y + 13), (7, 6), 0, 0, 360, 0, 4)


def _clef(rhythm: str = "clef_G2", position: str = "upper") -> EncodedSymbol:
    return EncodedSymbol(rhythm, position=position)


def _note(pitch: str, position: str = "upper") -> EncodedSymbol:
    return EncodedSymbol("note_4", pitch, "_", "_", "_", position)


def _line(
    seen: bool, pitch: str = "C5", rhythm: str = "clef_G2", near: bool = False
) -> tuple[list[EncodedSymbol], list[ClefFinding]]:
    clef = _clef(rhythm)
    return [clef, _note(pitch), EncodedSymbol("barline")], [ClefFinding(clef, True, seen, near)]


class TestOctaveClefs(unittest.TestCase):
    def test_an_eight_is_found(self) -> None:
        image = _paper()
        _draw_eight(image, 50, 40)
        self.assertEqual(find_eight(image, UNIT), (True, False, False))

    def test_holes_of_a_word_below_the_staff_are_no_eight(self) -> None:
        image = _paper()
        _draw_eight(image, 50, 70)  # as the g of "Organo" has them
        self.assertEqual(find_eight(image, UNIT), (False, True, False))

    def test_an_eight_which_leans_and_touches_the_clef_is_found(self) -> None:
        image = _paper()
        cv2.circle(image, (48, 20), 9, 0, -1)  # the end of the clef's tail
        _draw_eight(image, 50, 36, lean=5)
        self.assertEqual(find_eight(image, UNIT), (True, False, False))

    def test_a_single_hole_is_no_eight_but_something(self) -> None:
        image = _paper()
        self.assertEqual(find_eight(image, UNIT), (False, False, False))
        cv2.ellipse(image, (50, 40), (6, 5), 0, 0, 360, 0, 4)  # a 0, or an 8 with a broken loop
        self.assertEqual(find_eight(image, UNIT), (False, True, False))

    def test_specks_in_a_thick_line_are_no_eight(self) -> None:
        """The heavy line of a bracket in a photo: holes above each other, ink above and below."""
        image = _paper()
        cv2.rectangle(image, (20, 0), (33, 5 * UNIT - 1), 0, -1)
        for y in (30, 42, 60):
            cv2.circle(image, (26, y), 2, 255, -1)
        self.assertEqual(find_eight(image, UNIT), (False, True, False))

    def test_holes_of_a_half_note_on_a_ledger_line_are_no_eight(self) -> None:
        image = _paper()
        cv2.ellipse(image, (50, 50), (12, 9), 0, 0, 360, 0, 3)
        cv2.line(image, (25, 50), (75, 50), 0, 3)
        self.assertEqual(find_eight(image, UNIT), (False, False, False))

    def test_the_clef_of_a_close_staff_below_is_doubted(self) -> None:
        """Novello's vocal scores: the loop of the next clef, crossed by the top line there."""
        image = _paper()
        cv2.ellipse(image, (58, 72), (9, 20), 15, 0, 360, 0, 3)
        cv2.line(image, (60, 20), (60, 54), 0, 2)  # what makes it hang from this staff
        image[70:73] = 0
        self.assertEqual(find_eight(image, UNIT, (50, 4)), (True, False, True))

    def test_a_sharp_of_a_close_staff_below_is_doubted(self) -> None:
        image = _paper()
        cv2.line(image, (90, 3), (90, 45), 0, 2)
        for x in (85, 94):
            cv2.line(image, (x, 44), (x, 84), 0, 2)
        for y in (50, 60, 72):
            cv2.line(image, (80, y + 1), (99, y - 1), 0, 3)
        image[78:80] = 0
        self.assertEqual(find_eight(image, UNIT, (50, 4)), (True, False, True))

    def test_a_blurred_number_before_a_word_is_doubted(self) -> None:
        """A "3. Pos." below the staff in a full score, the 3 closed by the print."""
        image = _paper()
        cv2.line(image, (40, 3), (40, 25), 0, 2)
        _draw_eight(image, 40, 30)
        cv2.circle(image, (56, 47), 3, 0, -1)
        cv2.putText(image, "Pos", (62, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 3)
        self.assertEqual(find_eight(image, UNIT, (50, 4)), (True, False, True))

    def test_a_figure_beside_the_clef_is_doubted(self) -> None:
        """A natural between two notes of a chord after a clef change, for example."""
        image = _paper()
        cv2.line(image, (80, 3), (80, 30), 0, 2)
        _draw_eight(image, 80, 34)
        self.assertEqual(find_eight(image, UNIT, (50, 4)), (True, False, True))
        self.assertEqual(find_eight(image, UNIT, (72, 4)), (True, False, False))

    def test_an_eight_near_words_or_dirt_is_not_doubted(self) -> None:
        image = _paper()
        _draw_eight(image, 50, 40)
        cv2.putText(image, "m", (86, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        image[44:46, 64:66] = 0
        self.assertEqual(find_eight(image, UNIT, (50, 4)), (True, False, False))

    def test_an_eight_on_the_bottom_line_below_a_bass_clef_is_not_doubted(self) -> None:
        image = np.full((6 * UNIT, 5 * UNIT), 255, np.uint8)
        image[3:6] = 0
        image[23:26] = 0  # the bottom line
        _draw_eight(image, 50, 18)
        self.assertEqual(find_eight(image, UNIT, (50, 24)), (True, False, False))
        self.assertEqual(find_eight(image, UNIT), (True, False, True))

    def test_clef_is_taken_from_the_segmentation(self) -> None:
        clef_map = np.zeros((200, 400), np.uint8)
        lines = [100.0, 110.0, 120.0, 130.0, 140.0]
        self.assertEqual(_find_clef(clef_map, 200, lines, 10), 200)
        clef_map[95:150, 150:176] = 1  # the clef of an incipit before the staff: too far
        clef_map[90:160, 212:238] = 1  # the clef, a staff space later than expected
        clef_map[100:140, 245:255] = 1  # its key signature
        self.assertEqual(_find_clef(clef_map, 200, lines, 10), 225)
        self.assertEqual(_find_clef(None, 200, lines, 10), 200)
        # another staff's clef is not looked at
        self.assertEqual(_find_clef(clef_map, 200, [y + 100 for y in lines], 10), 200)

    def test_lines_of_a_part_decide_together(self) -> None:
        # seen at two of three lines: all three are lowered
        lines = [_line(True), _line(False), _line(True)]
        decide_voice(lines)
        self.assertEqual([symbols[1].pitch for symbols, _ in lines], ["C4", "C4", "C4"])
        for symbols, _ in lines:
            self.assertEqual(symbols[0].octave_change, -1)
            self.assertEqual(
                {k: symbols[0].check[k] for k in ("octave", "seen", "near")},
                {"octave": -1, "seen": "2/3", "near": 0},
            )

    def test_one_line_of_four_does_not_make_an_octave_clef(self) -> None:
        lines = [_line(True), _line(False), _line(False, near=True), _line(False)]
        decide_voice(lines)
        self.assertEqual([symbols[1].pitch for symbols, _ in lines], ["C5"] * 4)
        self.assertEqual(lines[0][0][0].octave_change, 0)
        self.assertEqual(lines[0][0][0].check["seen"], "1/4")
        self.assertEqual(lines[0][0][0].check["near"], 1)

    def test_doubted_eights_do_not_lower_and_are_told_as_near(self) -> None:
        lines = [_line(True), _line(False), _line(True)]
        for _, findings in lines[::2]:
            findings[0].doubted = True
        decide_voice(lines)
        self.assertEqual([symbols[1].pitch for symbols, _ in lines], ["C5"] * 3)
        for symbols, _ in lines:
            self.assertEqual(symbols[0].octave_change, 0)
            self.assertEqual(
                {k: symbols[0].check[k] for k in ("octave", "seen", "near")},
                {"octave": 0, "seen": "0/3", "near": 2},
            )

    def test_one_doubted_eight_of_three_changes_no_decision(self) -> None:
        lines = [_line(True), _line(True), _line(True)]
        lines[1][1][0].doubted = True
        decide_voice(lines)
        self.assertEqual([symbols[1].pitch for symbols, _ in lines], ["C4"] * 3)
        self.assertEqual(lines[0][0][0].check["seen"], "2/3")
        self.assertEqual(lines[0][0][0].check["near"], 1)

    def test_a_run_which_is_plain_anyway_is_told_as_before(self) -> None:
        lines = [_line(True), _line(False), _line(False)]
        lines[0][1][0].doubted = True
        decide_voice(lines)
        self.assertEqual(lines[0][0][0].check["seen"], "1/3")
        self.assertEqual(lines[0][0][0].check["near"], 0)

    def test_another_clef_or_a_clef_change_starts_anew(self) -> None:
        change = _clef()
        lines = [
            _line(True),
            _line(False, rhythm="clef_F4"),
            (
                [c := _clef(), _note("C5"), change, _note("D5")],
                [ClefFinding(c, True, False, False), ClefFinding(change, False, True, False)],
            ),
            _line(False, pitch="E5"),
        ]
        decide_voice(lines)
        self.assertEqual(lines[0][0][1].pitch, "C4")
        self.assertEqual(lines[1][0][1].pitch, "C5")
        self.assertEqual([s.pitch for s in lines[2][0] if s.rhythm == "note_4"], ["C5", "D4"])
        # the line after the change starts with the same clef: it goes with the change
        self.assertEqual(lines[3][0][1].pitch, "E4")
        self.assertEqual(lines[3][0][0].check["seen"], "1/2")

    def test_staffs_of_a_grand_staff_are_decided_apart(self) -> None:
        upper, lower = _clef(), _clef("clef_G2", "lower")
        symbols = [upper, lower, _note("C5"), _note("E4", "lower")]
        findings = [ClefFinding(upper, True, False, False), ClefFinding(lower, True, True, False)]
        decide_voice([(symbols, findings)])
        self.assertEqual([s.pitch for s in symbols[2:]], ["C5", "E3"])

    def test_notes_before_the_first_clef_of_a_line_follow_the_line_above(self) -> None:
        lines = [_line(True), ([_note("G4")], [])]
        decide_voice(lines)
        self.assertEqual(lines[1][0][0].pitch, "G3")

    def test_octave_clef_in_the_music_xml(self) -> None:
        lines = [_line(True), _line(True, pitch="D5")]
        decide_voice(lines)
        voice = remove_duplicated_symbols([s for symbols, _ in lines for s in symbols])
        xml = generate_xml(XmlGeneratorArguments(), [voice], "")
        clefs = list(xml.iter("clef"))
        self.assertEqual(len(clefs), 1)
        self.assertEqual(clefs[0].findtext("clef-octave-change"), "-1")
        self.assertEqual(
            [c.text for c in clefs[0] if c.tag is ET.Comment],  # type: ignore[comparison-overlap]
            [" check: octave=-1 seen=2/2 near=0 "],
        )
        self.assertEqual([o.text for o in xml.iter("octave")], ["4", "4"])

    def test_change_between_a_plain_and_an_octave_clef_is_kept(self) -> None:
        plain, octave = _clef(), _clef()
        octave.octave_change = -1
        voice = remove_duplicated_symbols([plain, _note("C5"), octave, _note("C4"), _clef()])
        self.assertEqual([s.octave_change for s in voice if s.rhythm == "clef_G2"], [0, -1, 0])

    def test_a_clef_which_was_not_looked_at_has_no_comment(self) -> None:
        xml = generate_xml(XmlGeneratorArguments(), [[_clef(), _note("C5")]], "")
        clef = next(xml.iter("clef"))
        self.assertEqual([c.tag for c in clef], ["sign", "line"])
