# ruff: noqa: S101
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import numpy as np
import onnxruntime as ort

from homr.staff_parsing_tromr import parse_staff_tromr
from homr.transformer.configs import Config
from homr.transformer.decoder_inference import (
    Samples,
    ScoreDecoder,
    StaffPrefix,
    _Prefix,
)
from homr.transformer.staff2score import Staff2Score
from homr.transformer.vocabulary import EncodedSymbol

CONFIG = Config()
R = CONFIG.rhythm_vocab


def _symbol(samples: Samples) -> EncodedSymbol:
    rhythm, pitch, lift, position, articulation, slur = (int(s[0][0]) for s in samples)

    def word(vocab: dict[str, int], index: int) -> str:
        return next(k for k, v in vocab.items() if v == index)

    return EncodedSymbol(
        word(R, rhythm),
        word(CONFIG.pitch_vocab, pitch),
        word(CONFIG.lift_vocab, lift),
        word(CONFIG.articulation_vocab, articulation),
        word(CONFIG.slur_vocab, slur),
        word(CONFIG.position_vocab, position),
    )


def test_forced_symbols_are_written_as_in_the_training_data() -> None:
    forcing = _Prefix(StaffPrefix("clef_C1", "keySignature_2"), CONFIG)
    clef = forcing.choose(R["note_4"])
    key = forcing.choose(R["note_4"])
    assert clef is not None and key is not None
    assert str(_symbol(clef)) == str(EncodedSymbol("clef_C1", "_", "_", "_", "_", "upper"))
    assert str(_symbol(key)) == str(EncodedSymbol("keySignature_2"))
    assert _symbol(clef).is_valid() and _symbol(key).is_valid()


def test_a_misread_clef_and_key_are_replaced_until_the_first_note() -> None:
    forcing = _Prefix(StaffPrefix("clef_C1", "keySignature_2"), CONFIG)
    clef = forcing.choose(R["clef_G2"])
    assert clef is not None
    assert int(clef[0][0][0]) == R["clef_C1"]
    assert forcing.choose(R["keySignature_2"]) is None
    assert forcing.choose(R["note_4"]) is None
    # after the first note a clef is a clef change and stays as read
    assert forcing.choose(R["clef_G2"]) is None


def test_a_missing_clef_and_key_are_put_in_before_the_first_note() -> None:
    forcing = _Prefix(StaffPrefix("clef_C3", "keySignature_-1"), CONFIG)
    first = forcing.choose(R["note_4"])
    assert first is not None
    assert int(first[0][0][0]) == R["clef_C3"]
    second = forcing.choose(R["note_4"])
    assert second is not None and int(second[0][0][0]) == R["keySignature_-1"]
    assert forcing.choose(R["note_4"]) is None


def test_a_missing_key_is_put_in_before_the_time_signature() -> None:
    forcing = _Prefix(StaffPrefix("clef_C1", "keySignature_2"), CONFIG)
    assert forcing.choose(R["clef_C1"]) is None
    key = forcing.choose(R["timeSignature/4"])
    assert key is not None and int(key[0][0][0]) == R["keySignature_2"]
    # the decoder writes its time signature next; the prefix stays open after it
    assert forcing.choose(R["timeSignature/4"]) is None
    clef = forcing.choose(R["clef_G2"])
    assert clef is not None and int(clef[0][0][0]) == R["clef_C1"]
    assert forcing.choose(R["note_4"]) is None


def test_the_chord_between_the_clefs_of_a_grand_staff_keeps_the_prefix_open() -> None:
    forcing = _Prefix(StaffPrefix(key="keySignature_2"), CONFIG)
    assert forcing.choose(R["clef_G2"]) is None
    assert forcing.choose(R["chord"]) is None
    assert forcing.choose(R["clef_F4"]) is None
    key = forcing.choose(R["keySignature_1"])
    assert key is not None and int(key[0][0][0]) == R["keySignature_2"]


def test_key_zero_is_not_put_in() -> None:
    forcing = _Prefix(StaffPrefix(key="keySignature_0"), CONFIG)
    assert forcing.choose(R["note_4"]) is None


def test_the_octave_of_a_clef_is_left_to_the_decoder() -> None:
    forcing = _Prefix(StaffPrefix("clef_G2"), CONFIG)
    assert forcing.choose(R["clef_G2_8vb"]) is None
    # another sign is replaced
    forcing = _Prefix(StaffPrefix("clef_G2"), CONFIG)
    clef = forcing.choose(R["clef_F4_8vb"])
    assert clef is not None and int(clef[0][0][0]) == R["clef_G2"]


class _FakeDecoder:
    """Stands in for the decoder's ONNX session: the next rhythm depends only on the last one."""

    def __init__(self, following: dict[str, str]) -> None:
        self.following = following
        self.fed: list[str] = []

    def io_binding(self) -> "_FakeDecoder":
        return self

    def bind_cpu_input(self, name: str, value: Any) -> None:
        if name == "rhythms":
            self.fed.append(next(k for k, v in R.items() if v == int(value[0][0])))

    def bind_ortvalue_input(self, name: str, value: Any) -> None:
        pass

    def bind_output(self, *_: Any) -> None:
        pass

    def run_with_iobinding(self, iobinding: Any) -> None:
        pass

    def get_outputs(self) -> list[Any]:
        rhythm = np.zeros((1, 1, len(R)))
        rhythm[0, 0, R[self.following[self.fed[-1]]]] = 1
        others = [np.zeros((1, 1, 2)) for _ in range(6)]
        return [SimpleNamespace(numpy=lambda x=x: x) for x in [rhythm, *others]]


def _decode(following: dict[str, str], prefix: StaffPrefix | None) -> tuple[list[str], list[str]]:
    """The rhythms of the result and the ones the decoder was given."""
    fake = _FakeDecoder(following)
    decoder = ScoreDecoder(cast(ort.InferenceSession, fake), False, False, CONFIG)
    with mock.patch.object(ScoreDecoder, "init_cache", return_value=([], [], [])):
        symbols = decoder.generate(
            np.array([[R["BOS"]]]), np.array([[0]]), prefix, context=np.zeros((1, 1, 1))
        )
    return [s.rhythm for s in symbols], fake.fed


def test_the_decoder_goes_on_after_the_forced_symbols() -> None:
    following = {"BOS": "clef_G2", "clef_G2": "note_4", "note_4": "EOS"}
    following |= {"clef_C1": "note_4", "keySignature_2": "note_4"}
    assert _decode(following, None)[0] == ["clef_G2", "note_4"]
    symbols, fed = _decode(following, StaffPrefix("clef_C1", "keySignature_2"))
    assert symbols == ["clef_C1", "keySignature_2", "note_4"]
    assert fed == ["BOS", *symbols]


def test_a_decoder_which_repeats_the_clef_is_left_alone_after_some_time() -> None:
    following = {"BOS": "clef_G2", "clef_C1": "clef_G2", "clef_G2": "note_4", "note_4": "EOS"}
    assert _decode(following, StaffPrefix("clef_C1"))[0] == ["clef_C1"] * 4 + ["clef_G2", "note_4"]


def test_nothing_is_put_into_an_empty_staff() -> None:
    assert _decode({"BOS": "EOS"}, StaffPrefix("clef_C1", "keySignature_2"))[0] == []


def test_the_prefix_is_passed_to_the_decoder() -> None:
    prefix = StaffPrefix("clef_C1")
    with (
        mock.patch("homr.transformer.staff2score.Encoder"),
        mock.patch("homr.transformer.staff2score.get_decoder") as get_decoder,
    ):
        Staff2Score(CONFIG).predict(np.zeros((8, 8), np.uint8), prefix)
    assert get_decoder().generate.call_args.kwargs["prefix"] == prefix


def test_a_staff_is_read_with_its_prefix() -> None:
    prefix = StaffPrefix("clef_C1")
    with mock.patch("homr.staff_parsing_tromr.inference") as inference:
        parse_staff_tromr(mock.Mock(), np.zeros((8, 8), np.uint8), CONFIG, prefix)
    assert inference.predict.call_args.args[1] == prefix
