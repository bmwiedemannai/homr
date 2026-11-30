import numpy as np

from homr.staff_parsing import _bar_count, prefix_of_voice
from homr.transformer.configs import Config
from homr.transformer.decoder_inference import _branch_point, _Prefix
from homr.transformer.vocabulary import EncodedSymbol, nonote

CONFIG = Config()


def _logits(vocab: dict[str, int], weights: dict[str, float]) -> np.ndarray:  # type: ignore[type-arg]
    out = np.full((1, 1, len(vocab)), -20.0, dtype=np.float32)
    for token, value in weights.items():
        out[0, 0, vocab[token]] = value
    return out


def _rhythm(weights: dict[str, float]) -> np.ndarray:  # type: ignore[type-arg]
    return _logits(CONFIG.rhythm_vocab, weights)


def test_prefix_tokens_per_part_and_what_all_parts_share() -> None:
    spec = {"parts": [{"clef": "C1", "key": 2, "time": "3/8"}, {"clef": "G2-8", "key": 2}]}
    assert prefix_of_voice(spec, 1, 2, True) == {"clef": "clef_G2", "key": "keySignature_2"}
    assert prefix_of_voice(spec, 0, 2, True) == {
        "clef": "clef_C1",
        "key": "keySignature_2",
        "time": "timeSignature/8",
    }
    # another number of staffs per system, or a layout that changes: only the shared key
    assert prefix_of_voice(spec, 0, 3, True) == {"key": "keySignature_2"}
    assert prefix_of_voice(spec, 0, 2, False) == {"key": "keySignature_2"}
    assert prefix_of_voice({"clef": "F4", "key": -1}, 5, 6, True) == {
        "clef": "clef_F4",
        "key": "keySignature_-1",
    }
    assert prefix_of_voice(None, 0, 1, True) is None


def test_a_misread_clef_and_key_are_replaced_until_the_first_note() -> None:
    forcing = _Prefix({"clef": "clef_C1", "key": "keySignature_2"}, CONFIG)
    r = CONFIG.rhythm_vocab
    clef = forcing.choose(r["clef_G2"], _rhythm({"clef_G2": 5.0, "clef_C1": 4.0}))
    assert clef is not None
    samples, p_forced, put_in = clef
    assert int(samples[0][0][0]) == r["clef_C1"] and not put_in
    assert 0.2 < p_forced < 0.3
    assert forcing.choose(r["keySignature_2"], _rhythm({"keySignature_2": 5.0})) is None
    assert forcing.choose(r["note_4"], _rhythm({"note_4": 5.0})) is None
    # after the first note a clef is a clef change and stays as read
    assert forcing.choose(r["clef_G2"], _rhythm({"clef_G2": 5.0})) is None


def test_a_missing_clef_and_key_are_put_in_before_the_first_note() -> None:
    forcing = _Prefix({"clef": "clef_C3", "key": "keySignature_-1"}, CONFIG)
    r = CONFIG.rhythm_vocab
    first = forcing.choose(r["note_4"], _rhythm({"note_4": 5.0}))
    assert first is not None and first[2]
    assert int(first[0][0][0][0]) == r["clef_C3"] and first[1] == 0.0
    assert int(first[0][3][0][0]) == CONFIG.position_vocab["upper"]
    second = forcing.choose(r["note_4"], _rhythm({"note_4": 5.0}))
    assert second is not None and int(second[0][0][0][0]) == r["keySignature_-1"]
    assert int(second[0][1][0][0]) == CONFIG.pitch_vocab[nonote]
    assert forcing.choose(r["note_4"], _rhythm({"note_4": 5.0})) is None


def test_the_chord_between_the_clefs_of_a_grand_staff_keeps_the_prefix_open() -> None:
    forcing = _Prefix({"key": "keySignature_2"}, CONFIG, put_in=False)
    r = CONFIG.rhythm_vocab
    assert forcing.choose(r["clef_G2"], _rhythm({"clef_G2": 5.0})) is None
    assert forcing.choose(r["chord"], _rhythm({"chord": 5.0})) is None
    assert forcing.choose(r["clef_F4"], _rhythm({"clef_F4": 5.0})) is None
    key = forcing.choose(r["keySignature_1"], _rhythm({"keySignature_1": 5.0}))
    assert key is not None and int(key[0][0][0][0]) == r["keySignature_2"]
    # nothing is put in on a grand staff
    forcing = _Prefix({"key": "keySignature_2"}, CONFIG, put_in=False)
    assert forcing.choose(r["note_4"], _rhythm({"note_4": 5.0})) is None


def test_put_in_no_only_replaces() -> None:
    assert prefix_of_voice({"clef": "C4", "put_in": False}, 0, 1, True) == {
        "clef": "clef_C4",
        "put_in": "no",
    }
    spec = {"put_in": False, "parts": [{"clef": "C1"}, {"clef": "F4"}]}
    assert prefix_of_voice(spec, 1, 2, True) == {"clef": "clef_F4", "put_in": "no"}
    forcing = _Prefix({"clef": "clef_C4", "put_in": "no"}, CONFIG)
    r = CONFIG.rhythm_vocab
    assert forcing.choose(r["note_4"], _rhythm({"note_4": 5.0})) is None  # nothing added
    forcing = _Prefix({"clef": "clef_C4", "put_in": "no"}, CONFIG)
    clef = forcing.choose(r["clef_C3"], _rhythm({"clef_C3": 5.0}))
    assert clef is not None and int(clef[0][0][0][0]) == r["clef_C4"]


def test_key_zero_is_not_put_in() -> None:
    forcing = _Prefix({"key": "keySignature_0"}, CONFIG)
    r = CONFIG.rhythm_vocab
    assert forcing.choose(r["note_4"], _rhythm({"note_4": 5.0})) is None


def test_branch_point_takes_the_least_sure_head_of_a_note() -> None:
    note = EncodedSymbol("note_8", "C4", "_", position="upper")
    rhythm = _rhythm({"note_8": 3.0, "note_8.": 1.0, "barline": 2.9})
    pitch = _logits(CONFIG.pitch_vocab, {"C4": 3.0, "D4": 2.9})
    lift = _logits(CONFIG.lift_vocab, {"_": 5.0, "#": 0.0})
    point = _branch_point(note, rhythm, pitch, lift, CONFIG)
    assert point is not None
    margin, head, token = point
    assert head == "pitch" and token == CONFIG.pitch_vocab["D4"] and margin < 0.1
    # the second best rhythm is looked for among notes and rests only
    sure_pitch = _logits(CONFIG.pitch_vocab, {"C4": 9.0})
    point = _branch_point(note, rhythm, sure_pitch, lift, CONFIG)
    assert point is not None and point[1:] == ("rhythm", CONFIG.rhythm_vocab["note_8."])
    rest = EncodedSymbol("rest_8", "_", "_", position="upper")
    assert _branch_point(rest, rhythm, pitch, lift, CONFIG) is None


def test_bar_count_of_a_staff() -> None:
    symbols = [
        EncodedSymbol("clef_G2", "_", "_", position="upper"),
        EncodedSymbol("note_4", "C4", "_", position="upper"),
        EncodedSymbol("barline"),
        EncodedSymbol("rest_4", "_", "_", position="upper"),
    ]
    assert _bar_count(symbols) == 2  # noqa: PLR2004
    assert _bar_count(symbols[:3]) == 1
