import unittest
from unittest.mock import patch

import cv2
import numpy as np

from homr.clef_key_model import (
    HALF_HEIGHT,
    PX_SP,
    WIDTH,
    LineReading,
    _staff_start,
    annotate,
    carried_prefix,
    keys_against_system,
    line_start,
    merge_prefix,
    prefix_of_reading,
    voice_prefixes,
)
from homr.debug import Debug
from homr.model import MultiStaff, Staff, StaffPoint
from homr.staff_parsing import parse_staffs
from homr.transformer.configs import Config
from homr.transformer.vocabulary import EncodedSymbol


def _reading(clef: str = "G2", key: int = 0, clef_p: float = 0.999, key_p: float = 0.999) -> LineReading:
    return LineReading(clef, clef_p, 0, 0.99, key, key_p)


def _staff(number: int, grand: bool = False) -> Staff:
    staff = Staff([StaffPoint(0.0, [10 * i + 100 * number for i in range(5)], 0)])
    staff.is_grandstaff = grand
    return staff


class TestClefKeyModel(unittest.TestCase):
    def test_a_sure_reading_is_the_prefix(self) -> None:
        self.assertEqual(
            prefix_of_reading([_reading("C3", -2)]), {"clef": "clef_C3", "key": "keySignature_-2"}
        )

    def test_an_unsure_key_is_left_to_the_transformer(self) -> None:
        self.assertEqual(prefix_of_reading([_reading("F4", 1, key_p=0.9)]), {"clef": "clef_F4"})

    def test_an_unsure_clef_forces_nothing(self) -> None:
        self.assertIsNone(prefix_of_reading([_reading("C3", 0, clef_p=0.9)]))

    def test_no_clef_printed_forces_nothing(self) -> None:
        self.assertIsNone(prefix_of_reading([_reading("none", 2)]))
        self.assertIsNone(prefix_of_reading([_reading("perc", 0)]))
        self.assertIsNone(prefix_of_reading([]))

    def test_a_grand_staff_gets_the_key_its_staffs_share(self) -> None:
        self.assertEqual(
            prefix_of_reading([_reading("G2", 3), _reading("F4", 3)]), {"key": "keySignature_3"}
        )
        self.assertIsNone(prefix_of_reading([_reading("C3", 3), _reading("C4", 2)]))
        self.assertIsNone(prefix_of_reading([_reading("G2", 3), _reading("F4", 3, key_p=0.5)]))

    def test_what_the_user_gave_wins(self) -> None:
        given = {"key": "keySignature_3", "time": "timeSignature/4"}
        read = {"clef": "clef_C4", "key": "keySignature_2"}
        self.assertEqual(
            merge_prefix(given, read),
            {"clef": "clef_C4", "key": "keySignature_3", "time": "timeSignature/4"},
        )
        self.assertEqual(merge_prefix(given, None), given)
        self.assertEqual(merge_prefix(None, read), read)

    def test_the_reading_is_written_to_the_first_clef_and_key(self) -> None:
        clef = EncodedSymbol("clef_C3", position="upper")
        key = EncodedSymbol("keySignature_-2", position="upper")
        note = EncodedSymbol("note_4", "C4", "_", "_", "_", "upper")
        later = EncodedSymbol("clef_F4", position="upper")
        annotate([clef, key, note, later], [_reading("C3", -2)])
        self.assertIn("C3 0.999", str(clef.check["model"]))
        self.assertIn("key -2", str(key.check["model"]))
        self.assertNotIn("model", later.check)

    def test_the_staff_start_is_found_by_its_lines(self) -> None:
        unit = 20
        image = np.full((200, 400), 255, np.uint8)
        lines = [60 + i * unit for i in range(5)]
        for y in lines:
            cv2.line(image, (100, y), (390, y), 0, 2)
        # the grid says the staff starts a staff space and a half to the right
        self.assertAlmostEqual(_staff_start(image, [float(y) for y in lines], 130.0, unit), 100, delta=1)

    def test_the_model_input_size(self) -> None:
        self.assertEqual((2 * HALF_HEIGHT * PX_SP, WIDTH * PX_SP), (96, 176))


class TestSystemGuard(unittest.TestCase):
    """The key of a staff against the other staffs of its printed system."""

    def test_a_key_against_the_other_staffs_is_not_forced(self) -> None:
        # NBA, BWV 248 Nr. 28: alto (unsure), tenor and bass as a grand staff, continuo
        system = [
            [_reading("G2", 1, key_p=0.545)],
            [_reading("G2", 2), _reading("F4", 2)],
            [_reading("F4", 0)],
        ]
        self.assertEqual(keys_against_system(system), [False, False, True])

    def test_two_staffs_with_two_keys_are_both_left_to_the_transformer(self) -> None:
        self.assertEqual(
            keys_against_system([[_reading("G2", 1)], [_reading("F4", 2)]]), [True, True]
        )

    def test_a_staff_alone_in_its_system_is_not_guarded(self) -> None:
        self.assertEqual(keys_against_system([[_reading("G2", 1)]]), [False])

    def test_unsure_and_clefless_staffs_do_not_count(self) -> None:
        system = [
            [_reading("G2", 2)],
            [_reading("F4", 0, key_p=0.9)],
            [_reading("F4", 0, clef_p=0.9)],
            [_reading("none", 0)],
            [_reading("perc", 0)],
            [],
        ]
        self.assertFalse(keys_against_system(system)[0])

    def test_a_blocked_key_is_neither_forced_nor_continued(self) -> None:
        lines = [[_reading("F4", 0)], [_reading("none", 0, clef_p=1.0)]]
        self.assertEqual(
            voice_prefixes(lines, [True, False]),
            [{"clef": "clef_F4"}, {"clef": "clef_F4", "continued": "yes"}],
        )

    def test_a_blocked_key_has_no_say_on_the_voices_other_lines(self) -> None:
        lines = [[_reading("F4", 0)], [_reading("F4", 0)], [_reading("F4", 2)]]
        self.assertEqual(
            voice_prefixes(lines, [True, True, False])[2],
            {"clef": "clef_F4", "key": "keySignature_2"},
        )

    def _forced_keys(self, rows: list[list[Staff]], keys: list[int]) -> list[str | None]:
        """The key forced on each staff, top to bottom, where the model reads `keys`."""
        by_top = dict(zip([s.min_y for row in rows for s in row], keys, strict=True))
        forced: dict[float, str | None] = {}

        def read_line(_model: object, _image: object, staff: Staff, _map: object) -> list:
            return [_reading("G2", by_top[staff.min_y])]

        def parse(*args: object, prefix: dict[str, str] | None = None) -> list:
            forced[args[2].min_y] = (prefix or {}).get("key")  # type: ignore[attr-defined]
            return []

        image = np.zeros((10, 10), np.uint8)
        with (
            patch("homr.staff_parsing.clef_key_model.read_line", read_line),
            patch("homr.staff_parsing.parse_staff_image", parse),
        ):
            parse_staffs(
                Debug(image, "", False),
                [MultiStaff(row, []) for row in rows],
                image,
                Config(),
                clef_key=(None, image),  # type: ignore[arg-type]
            )
        return [forced[top] for top in sorted(forced)]

    def test_the_staffs_of_a_system_are_compared(self) -> None:
        rows = [[_staff(0), _staff(1), _staff(2)], [_staff(3), _staff(4), _staff(5)]]
        two, three = "keySignature_2", "keySignature_3"
        self.assertEqual(
            self._forced_keys(rows, [2, 2, 0, 3, 3, 3]), [two, two, None, three, three, three]
        )

    def test_also_where_the_layout_changes_and_every_staff_is_read_alone(self) -> None:
        rows = [[_staff(0), _staff(1), _staff(2)], [_staff(3, grand=True), _staff(4, grand=True)]]
        two, three = "keySignature_2", "keySignature_3"
        self.assertEqual(
            self._forced_keys(rows, [2, 2, 0, 3, 3]), [two, two, None, three, three]
        )


class TestVoiceGuard(unittest.TestCase):
    def test_one_line_against_its_voice_is_not_forced(self) -> None:
        lines = [[_reading("F4", 3)] for _ in range(5)] + [[_reading("C3", 3)]]
        prefixes = voice_prefixes(lines)
        self.assertEqual(prefixes[0], {"clef": "clef_F4", "key": "keySignature_3"})
        self.assertEqual(prefixes[5], {"key": "keySignature_3"})

    def test_a_voice_without_a_clear_majority_is_forced_line_by_line(self) -> None:
        lines = [[_reading("C4", 0)], [_reading("F4", 0)], [_reading("C4", 0)], [_reading("F4", 0)]]
        self.assertEqual([p["clef"] for p in voice_prefixes(lines)], ["clef_C4", "clef_F4", "clef_C4", "clef_F4"])

    def test_a_short_voice_is_not_guarded(self) -> None:
        lines = [[_reading("G2", 1)], [_reading("C1", 1)]]
        self.assertEqual([p["clef"] for p in voice_prefixes(lines)], ["clef_G2", "clef_C1"])

    def test_a_line_without_clef_continues_its_voice(self) -> None:
        lines = [[_reading("F4", 2)], [_reading("none", 0, clef_p=1.0)]]
        self.assertEqual(
            voice_prefixes(lines)[1],
            {"clef": "clef_F4", "key": "keySignature_2", "continued": "yes"},
        )

    def test_a_key_printed_on_a_line_without_clef_wins(self) -> None:
        lines = [[_reading("C4", 2)], [_reading("none", 3, clef_p=1.0)]]
        self.assertEqual(
            voice_prefixes(lines)[1],
            {"clef": "clef_C4", "key": "keySignature_3", "continued": "yes"},
        )

    def test_a_first_line_without_clef_forces_nothing(self) -> None:
        lines = [[_reading("none", 0, clef_p=1.0)], [_reading("G2", 1)]]
        self.assertIsNone(voice_prefixes(lines)[0])

    def test_an_unsure_no_clef_reading_inherits_nothing(self) -> None:
        lines = [[_reading("F4", 2)], [_reading("none", 0, clef_p=0.9)]]
        self.assertIsNone(voice_prefixes(lines)[1])

    def test_first_lines_without_clef_continue_the_page_before(self) -> None:
        none = [_reading("none", 0, clef_p=1.0)]
        lines = [none, none, [_reading("F4", -1)], none]
        carried = {"clef": "clef_C4", "key": "keySignature_-2"}
        origins: list[int | None] = [None] * 4
        found = voice_prefixes(lines, carried=carried, origins=origins)
        self.assertEqual(found[0], {**carried, "continued": "yes"})
        self.assertEqual(found[1], {**carried, "continued": "yes"})
        self.assertEqual(found[2], {"clef": "clef_F4", "key": "keySignature_-1"})
        self.assertEqual(found[3]["clef"], "clef_F4")  # type: ignore[index]
        self.assertEqual(origins, [-1, -1, None, 2])

    def test_a_printed_clef_is_not_replaced_by_the_page_before(self) -> None:
        lines = [[_reading("G2", 1)], [_reading("none", 0, clef_p=1.0)]]
        origins: list[int | None] = [None, None]
        found = voice_prefixes(lines, carried={"clef": "clef_C1"}, origins=origins)
        self.assertEqual(found[0], {"clef": "clef_G2", "key": "keySignature_1"})
        self.assertEqual(found[1]["clef"], "clef_G2")  # type: ignore[index]
        self.assertEqual(origins, [None, 0])

    def test_nothing_changes_without_the_page_before(self) -> None:
        lines = [[_reading("none", 0, clef_p=1.0)], [_reading("G2", 1)]]
        origins: list[int | None] = [None, None]
        self.assertEqual(voice_prefixes(lines, origins=origins), voice_prefixes(lines))
        self.assertEqual(origins, [None, None])

    def test_an_entry_of_the_carry_in_file(self) -> None:
        self.assertEqual(
            carried_prefix({"clef": "C4", "key": -2, "conf": 0.99}),
            {"clef": "clef_C4", "key": "keySignature_-2"},
        )
        self.assertEqual(carried_prefix({"clef": "C4"}), {"clef": "clef_C4"})
        self.assertIsNone(carried_prefix(None))
        self.assertIsNone(carried_prefix({"clef": "perc", "key": 0}))
        self.assertEqual(carried_prefix({"clef": "G2", "key": 9}), {"clef": "clef_G2"})

    def test_the_voice_guard_marks_the_doubted_line(self) -> None:
        lines = [[_reading("F4")], [_reading("C3")], [_reading("F4")], [_reading("F4")]]
        doubted = [False] * 4
        voice_prefixes(lines, doubted=doubted)
        self.assertEqual(doubted, [False, True, False, False])


class TestLineStart(unittest.TestCase):
    def test_a_printed_clef(self) -> None:
        symbols = _line(("clef_G2", ".", "."), ("keySignature_-2", ".", "."), ("note_4", "A4", "_"))
        start = line_start([_reading("G2", -2)], {"clef": "clef_G2"}, None, False, False, symbols)
        self.assertEqual(start["state"], "printed")
        self.assertEqual((start["clef"], start["key"]), ("G2", -2))
        self.assertEqual((start["clefs_inside"], start["keys_inside"]), ([], []))
        self.assertEqual(start["read"], [{"clef": "G2", "clef_p": 0.999, "key": -2, "key_p": 0.999}])

    def test_continued_carried_and_missing(self) -> None:
        none = [_reading("none", 0, clef_p=1.0)]
        continued = {"clef": "clef_C4", "continued": "yes"}
        self.assertEqual(line_start(none, continued, 0, False, False, [])["state"], "continued")
        self.assertEqual(line_start(none, continued, -1, False, False, [])["state"], "carried")
        self.assertEqual(line_start(none, None, None, False, False, [])["state"], "none")

    def test_an_unsure_or_doubted_clef(self) -> None:
        unsure = [_reading("none", 0, clef_p=0.9)]
        self.assertEqual(line_start(unsure, None, None, False, False, [])["state"], "unsure")
        start = line_start([_reading("C3")], None, None, True, False, [])
        self.assertEqual((start["state"], start["against_voice"]), ("unsure", True))
        self.assertEqual(line_start([], None, None, False, False, [])["state"], "not_read")

    def test_a_clef_the_user_gave(self) -> None:
        none = [_reading("none", 0, clef_p=1.0)]
        start = line_start(none, None, None, False, False, [], clef_given=True)
        self.assertEqual(start["state"], "given")

    def test_clefs_and_keys_within_the_line(self) -> None:
        symbols = _line(
            ("clef_F4", ".", "."),
            ("clef_C4", ".", "."),
            ("note_4", "A3", "_"),
            ("keySignature_1", ".", "."),
            ("note_4", "A3", "_"),
        )
        start = line_start([_reading("F4")], {"clef": "clef_F4"}, None, False, False, symbols)
        self.assertEqual(start["clef"], "F4")
        self.assertEqual(start["clefs_inside"], ["C4"])
        self.assertIsNone(start["key"])
        self.assertEqual(start["keys_inside"], [1])



def _line(*tokens: tuple[str, str, str]) -> list[EncodedSymbol]:
    return [EncodedSymbol(rhythm, pitch, lift) for rhythm, pitch, lift in tokens]


class TestContinuedClef(unittest.TestCase):
    def test_a_continued_prefix_is_not_given_to_the_transformer(self) -> None:
        from homr.clef_key_model import split_continued

        read = {"clef": "clef_C1", "key": "keySignature_3", "continued": "yes"}
        expected = (None, {"clef": "clef_C1", "key": "keySignature_3"})
        self.assertEqual(split_continued(read), expected)
        self.assertEqual(split_continued({"clef": "clef_F4"}), ({"clef": "clef_F4"}, None))
        self.assertEqual(split_continued(None), (None, None))

    def test_notes_keep_their_place_on_the_staff(self) -> None:
        from homr.clef_key_model import reclef_line

        # BGA Nr. 5 S: a soprano line without clef read as G2; its bottom line is C4 in C1
        line = _line(("clef_G2", ".", "."), ("keySignature_0", ".", "."), ("note_4", "E4", "_"),
                     ("note_4", "B4", "_"))
        reclef_line(line, {"clef": "clef_C1", "key": "keySignature_0"})
        self.assertEqual([s.rhythm for s in line[:2]], ["clef_C1", "keySignature_0"])
        self.assertEqual([s.pitch for s in line[2:]], ["C4", "G4"])
        self.assertEqual(line[0].check["continued"], "G2 0 -> C1 0")

    def test_notes_following_the_key_follow_the_continued_key(self) -> None:
        from homr.clef_key_model import reclef_line

        line = _line(("clef_G2", ".", "."), ("keySignature_0", ".", "."), ("note_4", "B4", "_"),
                     ("note_4", "C5", "#"), ("note_4", "D5", "_"))
        reclef_line(line, {"clef": "clef_C1", "key": "keySignature_3"})
        self.assertEqual(line[1].rhythm, "keySignature_3")
        # G# by the key, A# by its own sharp, B by the key
        moved = [(s.pitch, s.lift) for s in line[2:]]
        self.assertEqual(moved, [("G4", "#"), ("A4", "#"), ("B4", "_")])

    def test_a_clef_within_the_line_ends_the_move(self) -> None:
        from homr.clef_key_model import reclef_line

        line = _line(("clef_G2", ".", "."), ("note_4", "E4", "_"), ("clef_F4", ".", "."),
                     ("note_4", "G2", "_"))
        reclef_line(line, {"clef": "clef_F4"})
        self.assertEqual([s.pitch for s in line], [".", "G2", ".", "G2"])
        self.assertEqual(line[0].rhythm, "clef_F4")

    def test_a_line_written_without_clef_is_left_alone(self) -> None:
        from homr.clef_key_model import reclef_line

        line = _line(("keySignature_1", ".", "."), ("note_4", "E4", "_"))
        reclef_line(line, {"clef": "clef_F4", "key": "keySignature_1"})
        unchanged = [(s.rhythm, s.pitch) for s in line]
        self.assertEqual(unchanged, [("keySignature_1", "."), ("note_4", "E4")])

    def test_the_continued_key_is_added_where_none_was_written(self) -> None:
        from homr.clef_key_model import reclef_line

        line = _line(("clef_G2", ".", "."), ("note_4", "F4", "_"))
        reclef_line(line, {"clef": "clef_G2", "key": "keySignature_2"})
        self.assertEqual([s.rhythm for s in line], ["clef_G2", "keySignature_2", "note_4"])
        self.assertEqual(line[2].lift, "#")
