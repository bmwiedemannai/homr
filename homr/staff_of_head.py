"""
A note belongs to the staff its notehead lies in.

On a grand staff the transformer says for every note whether it stands on the upper or
the lower staff, and it writes the pitch it read there. Now and then it puts a note on
the wrong staff while the pitch is right: a tenor note under a breath mark came out as
a third voice of the upper staff, two ledger lines below it, and was missing below.

The segmentation knows better. After the notes have been snapped onto the noteheads
(position_snap), every note sits on a head with a place on the lines of its own staff.
The difference between a note's pitch and that place is the same for all notes of a
staff as long as its clef holds. A note is moved to the other staff where

- it has a head of its own, and that head lies on or between the five lines of its
  staff: no note of the other staff can be printed there;
- its pitch does not fit the place under the clef of the staff it was put on;
- its pitch fits the place exactly under the clef of the other staff.

It joins the voice there that has a note of the same length at that moment, else the
first voice that is free. Nothing else is changed; the pitch stays as read.
"""

from statistics import median

from homr.model import Note
from homr.self_check import MIN_NOTES_FOR_OFFSET, _diatonic
from homr.transformer.vocabulary import EncodedSymbol, is_lower_position

BOTTOM_LINE = 1  # Note.position of a head on the bottom line of its staff
TOP_LINE = 9


def _voices(lower: bool) -> tuple[str, str]:
    return ("lower", "lower2") if lower else ("upper", "upper2")


def move_notes_to_the_staff_of_their_head(
    symbols: list[EncodedSymbol], heads: list[tuple[float, float]], notes: list[Note]
) -> int:
    """
    `heads` are the positions the notes were snapped to, heads[i] is the center of
    notes[i] in the coordinates of EncodedSymbol.image_coordinates. Returns the number
    of notes that were moved to the other staff.
    """
    index = {head: i for i, head in enumerate(heads)}
    segment = {False: 0, True: 0}  # a clef change starts a new segment of its staff
    users: dict[int, int] = {}
    found: list[tuple[EncodedSymbol, int, int, tuple[bool, int], tuple[bool, int], int]] = []
    group = 0
    in_group: dict[int, list[EncodedSymbol]] = {}
    join_next = False
    for symbol in symbols:
        if symbol.rhythm.startswith("chord"):
            join_next = True
            continue
        if not join_next:
            group += 1
        join_next = False
        lower = is_lower_position(symbol.position)
        if symbol.rhythm.startswith("clef"):
            segment[lower] += 1
            continue
        if not symbol.rhythm.startswith("note"):
            continue
        in_group.setdefault(group, []).append(symbol)
        if symbol.image_coordinates is None:
            continue
        i = index.get(symbol.image_coordinates)
        step = _diatonic(symbol.pitch)
        if i is None or step is None:
            continue
        users[i] = users.get(i, 0) + 1
        found.append(
            (
                symbol,
                i,
                step - notes[i].position,
                (lower, segment[lower]),
                (not lower, segment[not lower]),
                group,
            )
        )
    by_segment: dict[tuple[bool, int], list[int]] = {}
    for _symbol, _i, diff, own, _other, _group in found:
        by_segment.setdefault(own, []).append(diff)
    usual = {
        key: round(median(diffs))
        for key, diffs in by_segment.items()
        if len(diffs) >= MIN_NOTES_FOR_OFFSET
    }
    moved = 0
    for symbol, i, diff, own, other, group_no in found:
        if own not in usual or other not in usual or usual[own] == usual[other]:
            continue
        if users[i] != 1 or not BOTTOM_LINE <= notes[i].position <= TOP_LINE:
            continue
        if diff == usual[own] or diff != usual[other]:
            continue
        there = [
            s
            for s in in_group[group_no]
            if s is not symbol and is_lower_position(s.position) == other[0]
        ]
        same_length = [s for s in there if s.rhythm == symbol.rhythm]
        taken = {s.position for s in there}
        free = [v for v in _voices(other[0]) if v not in taken]
        if same_length:
            symbol.position = same_length[0].position
        elif free:
            symbol.position = free[0]
        else:
            continue
        symbol.check["staff"] = "head"
        moved += 1
    return moved
