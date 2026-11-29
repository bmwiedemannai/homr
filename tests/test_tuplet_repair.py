import unittest
from fractions import Fraction

from homr.transformer.vocabulary import (
    EncodedSymbol,
    _fix_over_eager_tuplets,
    _group_into_chords,
    remove_duplicated_symbols,
)
from homr.tuplet_repair import fit_measure, repair_tuplets


def _chords(text: str) -> list[list[EncodedSymbol]]:
    """ "4 12 12 12 | 4+8" gives chords of notes with these kern values, | is a barline."""
    chords = []
    for word in text.split():
        if word == "|":
            chords.append([EncodedSymbol("barline")])
        else:
            chords.append(
                [
                    EncodedSymbol(("rest_" + v[1:]) if v.startswith("r") else "note_" + v, "C4")
                    for v in word.split("+")
                ]
            )
    return chords


def _values(chords: list[list[EncodedSymbol]]) -> str:
    return " ".join(
        "|" if chord[0].rhythm == "barline" else "+".join(s.rhythm.split("_")[1] for s in chord)
        for chord in chords
    )


FOUR_QUARTERS = "4 4 4 4 | 4 4 4 4 | "


class TestTupletRepair(unittest.TestCase):
    def test_measures_of_the_usual_length_are_left_alone(self) -> None:
        text = FOUR_QUARTERS + "12 12 12 12 12 12 4 4 |"
        chords = _chords(text)
        repaired = repair_tuplets(chords)
        self.assertEqual(_values(repaired), text)
        self.assertTrue(all(a is b for a, b in zip(chords, repaired, strict=True)))

    def test_too_short_one_tuplet_which_is_none(self) -> None:
        # two triplets, a quarter and a quarter which was read as part of a triplet
        chords = _chords(FOUR_QUARTERS + "12 12 12 12 12 12 4 6 |")
        self.assertEqual(
            _values(repair_tuplets(chords)), FOUR_QUARTERS + "12 12 12 12 12 12 4 4 |"
        )
        # the clean-up it stands in for takes every tuplet out of the measure
        self.assertEqual(
            _values(_fix_over_eager_tuplets(chords)), FOUR_QUARTERS + "8 8 8 8 8 8 4 4 |"
        )

    def test_too_long_a_plain_value_next_to_tuplets_is_part_of_the_tuplet(self) -> None:
        chords = _chords(FOUR_QUARTERS + "12 12 8 4 4 4 |")
        self.assertEqual(_values(repair_tuplets(chords)), FOUR_QUARTERS + "12 12 12 4 4 4 |")

    def test_too_long_without_tuplets_stays(self) -> None:
        text = FOUR_QUARTERS + "8 8 8 4 4 4 |"
        self.assertEqual(_values(repair_tuplets(_chords(text))), text)

    def test_the_fewest_changes_are_made(self) -> None:
        # a twelfth too short: one quarter becomes plain, not two of the eighths
        chords = _chords(FOUR_QUARTERS + "12 12 12 6 6 6 6 |")
        self.assertEqual(_values(repair_tuplets(chords)), FOUR_QUARTERS + "12 12 12 4 6 6 6 |")

    def test_a_measure_of_nothing_but_wrong_tuplets(self) -> None:
        # sixteenths with fingering numbers, read as tuplets: more than a few changes
        chords = _chords("4 4 | 4 4 | 8+24 24 8+24 24 8+24 24 8+24 24 |")
        expected = "4 4 | 4 4 | 8+16 16 8+16 16 8+16 16 8+16 16 |"
        self.assertEqual(_values(repair_tuplets(chords)), expected)
        self.assertEqual(_values(_fix_over_eager_tuplets(chords)), expected)

    def test_a_measure_which_cannot_be_fitted_stays_as_read_in_music_with_tuplets(self) -> None:
        text = FOUR_QUARTERS + "12 12 12 4 4 4 | 12 12 12 4 |"
        chords = _chords(text)
        repaired = repair_tuplets(chords)
        self.assertEqual(_values(repaired), text)
        # the clean-up it stands in for: plain eighths
        self.assertEqual(
            _values(_fix_over_eager_tuplets(chords)), FOUR_QUARTERS + "12 12 12 4 4 4 | 8 8 8 4 |"
        )

    def test_a_measure_which_cannot_be_fitted_loses_its_tuplets_where_no_tuplet_holds(self) -> None:
        chords = _chords(FOUR_QUARTERS + "12 12 12 4 |")
        repaired = repair_tuplets(chords)
        self.assertEqual(_values(repaired), FOUR_QUARTERS + "8 8 8 4 |")
        self.assertEqual([c[0].check.get("tuplet") for c in repaired[-5:-2]], ["taken"] * 3)

    def test_changed_notes_say_so(self) -> None:
        chords = _chords(FOUR_QUARTERS + "12 12 12 12 12 12 4 6 | 12 12 8 4 4 4 |")
        chords[-9][0].check["pr"] = 0.7
        repaired = repair_tuplets(chords)
        signs = [chord[0].check.get("tuplet") for chord in repaired if "tuplet" in chord[0].check]
        self.assertEqual(signs, ["taken", "made"])
        taken = next(chord[0] for chord in repaired if chord[0].check.get("tuplet") == "taken")
        self.assertEqual(taken.check, {"pr": 0.7, "tuplet": "taken"})
        # the symbols which were read are not touched
        self.assertTrue(all("tuplet" not in s.check for chord in chords for s in chord))

    def test_chords_count_by_their_shortest_note(self) -> None:
        chords = _chords(FOUR_QUARTERS + "2+12 12 12 4 4 6 |")
        self.assertEqual(_values(repair_tuplets(chords)), FOUR_QUARTERS + "2+12 12 12 4 4 4 |")

    def test_fit_measure_without_a_usual_length(self) -> None:
        measure = _chords("12 12 12")
        self.assertIs(fit_measure(measure, Fraction(0)), measure)

    def test_clean_up_uses_the_repair_on_request(self) -> None:
        symbols = [s for chord in _chords(FOUR_QUARTERS + "12 12 12 12 12 12 4 6 |") for s in chord]
        self.assertEqual(
            _values(_group_into_chords(remove_duplicated_symbols(symbols))),
            FOUR_QUARTERS + "8 8 8 8 8 8 4 4 |",
        )
        self.assertEqual(
            _values(_group_into_chords(remove_duplicated_symbols(symbols, fix_tuplets=repair_tuplets))),
            FOUR_QUARTERS + "12 12 12 12 12 12 4 4 |",
        )
