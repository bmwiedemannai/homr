import unittest
from types import SimpleNamespace
from typing import Any, cast

from homr.self_check import check_against_noteheads
from homr.transformer.vocabulary import EncodedSymbol


def note(pitch: str, position: str, at: tuple[float, float]) -> EncodedSymbol:
    symbol = EncodedSymbol("note_4", pitch, position=position)
    symbol.image_coordinates = at
    return symbol


def heads_of(symbols: list[EncodedSymbol], heads: list[tuple[float, float]]) -> list[str]:
    notes = cast(Any, [SimpleNamespace(position=0) for _ in heads])
    check_against_noteheads(symbols, heads, notes)
    return [s.check.get("head", "") for s in symbols]


class TestSelfCheck(unittest.TestCase):
    def test_two_voices_on_one_pitch_are_a_unison_not_a_shared_head(self) -> None:
        head, below = (100.0, 50.0), (100.0, 150.0)
        symbols = [
            note("C5", "upper", head),
            note("C5", "upper", head),
            note("E3", "lower", below),
        ]
        self.assertEqual(heads_of(symbols, [head, below]), ["unison", "unison", "own"])

    def test_other_pitches_on_one_head_share_it(self) -> None:
        head = (100.0, 50.0)
        symbols = [note("C5", "upper", head), note("B4", "upper", head)]
        self.assertEqual(heads_of(symbols, [head]), ["shared", "shared"])

    def test_one_pitch_of_two_staffs_on_one_head_shares_it(self) -> None:
        head = (100.0, 100.0)
        symbols = [note("C4", "upper", head), note("C4", "lower", head)]
        self.assertEqual(heads_of(symbols, [head]), ["shared", "shared"])

    def test_a_note_away_from_every_head_has_none(self) -> None:
        symbols = [note("C5", "upper", (10.0, 10.0))]
        self.assertEqual(heads_of(symbols, [(100.0, 50.0)]), ["none"])
