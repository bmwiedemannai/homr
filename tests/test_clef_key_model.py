import unittest

import cv2
import numpy as np

from homr.clef_key_model import (
    HALF_HEIGHT,
    PX_SP,
    WIDTH,
    LineReading,
    _staff_start,
    annotate,
    merge_prefix,
    prefix_of_reading,
)
from homr.transformer.vocabulary import EncodedSymbol


def _reading(clef: str = "G2", key: int = 0, clef_p: float = 0.999, key_p: float = 0.999) -> LineReading:
    return LineReading(clef, clef_p, 0, 0.99, key, key_p)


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


class TestVoiceGuard(unittest.TestCase):
    def test_one_line_against_its_voice_is_not_forced(self) -> None:
        from homr.clef_key_model import voice_prefixes

        lines = [[_reading("F4", 3)] for _ in range(5)] + [[_reading("C3", 3)]]
        prefixes = voice_prefixes(lines)
        self.assertEqual(prefixes[0], {"clef": "clef_F4", "key": "keySignature_3"})
        self.assertEqual(prefixes[5], {"key": "keySignature_3"})

    def test_a_voice_without_a_clear_majority_is_forced_line_by_line(self) -> None:
        from homr.clef_key_model import voice_prefixes

        lines = [[_reading("C4", 0)], [_reading("F4", 0)], [_reading("C4", 0)], [_reading("F4", 0)]]
        self.assertEqual([p["clef"] for p in voice_prefixes(lines)], ["clef_C4", "clef_F4", "clef_C4", "clef_F4"])

    def test_a_short_voice_is_not_guarded(self) -> None:
        from homr.clef_key_model import voice_prefixes

        lines = [[_reading("G2", 1)], [_reading("C1", 1)]]
        self.assertEqual([p["clef"] for p in voice_prefixes(lines)], ["clef_G2", "clef_C1"])

    def test_a_line_without_clef_continues_its_voice(self) -> None:
        from homr.clef_key_model import voice_prefixes

        lines = [[_reading("F4", 2)], [_reading("none", 0, clef_p=1.0)]]
        self.assertEqual(
            voice_prefixes(lines)[1],
            {"clef": "clef_F4", "key": "keySignature_2", "continued": "yes"},
        )

    def test_a_key_printed_on_a_line_without_clef_wins(self) -> None:
        from homr.clef_key_model import voice_prefixes

        lines = [[_reading("C4", 2)], [_reading("none", 3, clef_p=1.0)]]
        self.assertEqual(
            voice_prefixes(lines)[1],
            {"clef": "clef_C4", "key": "keySignature_3", "continued": "yes"},
        )

    def test_a_first_line_without_clef_forces_nothing(self) -> None:
        from homr.clef_key_model import voice_prefixes

        lines = [[_reading("none", 0, clef_p=1.0)], [_reading("G2", 1)]]
        self.assertIsNone(voice_prefixes(lines)[0])

    def test_an_unsure_no_clef_reading_inherits_nothing(self) -> None:
        from homr.clef_key_model import voice_prefixes

        lines = [[_reading("F4", 2)], [_reading("none", 0, clef_p=0.9)]]
        self.assertIsNone(voice_prefixes(lines)[1])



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
