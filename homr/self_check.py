"""
What homr itself can tell about how sure a note is.

The transformer decides a note's pitch and value; the segmentation found the noteheads
of the staff at exact places, with their staff position. After the notes have been
snapped onto the heads (position_snap), three things are known per note and written
next to its image position, for whoever checks the result:

- head: "own" (a notehead of its own), "unison" (the notes on this head are the same
  pitch of one staff: two voices printed as one head), "shared" (several other notes
  were put on one head) or "none" (no head near the place the transformer looked at);
- off: staff steps between the pitch and the head it sits on, after taking out the
  usual difference of its clef. 0 if they fit; a note two steps away from its own head
  was most likely not printed there;
- pr, pp: the probability the decoder gave its choice of rhythm and of pitch;
- mr, mp: how far that choice was ahead of the second best (p1 - p2);
- er, ep: the entropy of the rhythm/pitch distribution over log(vocabulary size);
- pl, ml: probability and margin of the accidental (lift) it chose;
- ps, ms: probability and margin of the staff it put the note on.
All of these come from the decoder's last-step softmax, computed in float64.

Nothing is changed by this, the reading stays as the transformer gave it.
"""

from statistics import median

from homr.model import Note
from homr.transformer.vocabulary import EncodedSymbol, is_lower_position

NOTE_NAMES = "CDEFGAB"
MIN_NOTES_FOR_OFFSET = 3


def _diatonic(pitch: str) -> int | None:
    if len(pitch) < 2 or pitch[0] not in NOTE_NAMES or not pitch[1:].isdigit():
        return None
    return int(pitch[1:]) * 7 + NOTE_NAMES.index(pitch[0])


def check_against_noteheads(
    symbols: list[EncodedSymbol], heads: list[tuple[float, float]], notes: list[Note]
) -> None:
    """
    `heads` are the positions the notes were snapped to, heads[i] is the center of
    notes[i] in the coordinates of EncodedSymbol.image_coordinates.
    """
    index = {head: i for i, head in enumerate(heads)}
    users: dict[int, list[EncodedSymbol]] = {}
    segment = {False: 0, True: 0}  # a clef change starts a new segment of its staff
    by_segment: dict[tuple[bool, int], list[tuple[EncodedSymbol, int]]] = {}
    for symbol in symbols:
        lower = is_lower_position(symbol.position)
        if symbol.rhythm.startswith("clef"):
            segment[lower] += 1
            continue
        if not symbol.rhythm.startswith("note") or symbol.image_coordinates is None:
            continue
        i = index.get(symbol.image_coordinates)
        if i is None:
            symbol.check["head"] = "none"
            continue
        users.setdefault(i, []).append(symbol)
        step = _diatonic(symbol.pitch)
        if step is not None:
            by_segment.setdefault((lower, segment[lower]), []).append(
                (symbol, step - notes[i].position)
            )
    for on_head in users.values():
        voices = {(is_lower_position(symbol.position), symbol.pitch) for symbol in on_head}
        word = "own" if len(on_head) == 1 else "unison" if len(voices) == 1 else "shared"
        for symbol in on_head:
            symbol.check["head"] = word
    for pairs in by_segment.values():
        if len(pairs) < MIN_NOTES_FOR_OFFSET:
            continue
        usual = round(median(diff for _, diff in pairs))
        for symbol, diff in pairs:
            symbol.check["off"] = diff - usual
