"""
A note belongs to the staff its notehead lies in.

On a grand staff the transformer says for every note whether it stands on the upper or
the lower staff, and it writes the pitch it read there. Now and then it puts a note on
the wrong staff while the pitch is right: a tenor note under a breath mark came out as
a third voice of the upper staff, two ledger lines below it, and was missing below.

The segmentation knows better. After the notes have been snapped onto the noteheads
(position_snap), every note sits on a head, and a head on or between the five lines of
a staff belongs to that staff: no note of the other staff can be printed there. The
difference between a note's pitch and the place of its head on the lines is the same
for all notes of a staff as long as its clef holds. A note is moved to the other staff
where

- it has a head of its own, and that head lies on or between the five lines of the
  other staff (by its place on the page, `staff_of_heads`);
- its pitch does not fit the place under the clef of the staff it was put on;
- its pitch fits the place exactly under the clef of the other staff.

What fits a staff is learned only from the notes whose head lies in the lines of the
staff they were read on. A head on ledger lines between the staffs has its place
counted from whichever staff the segmentation gave it to, often the other one: in a
full score, two violin staffs read as one part, the low notes of the upper staff
outnumbered those inside it, the staff seemed to read 17 steps off, and its right
notes in the lines were sent to the staff below.

It joins the voice there that has a note of the same length at that moment, else the
first voice that is free. Nothing else is changed; the pitch stays as read.
"""

from statistics import median

from homr import constants
from homr.model import Note, Staff
from homr.self_check import MIN_NOTES_FOR_OFFSET, _diatonic
from homr.transformer.vocabulary import EncodedSymbol, is_lower_position

BOTTOM_LINE = 1  # Note.position of a head on the bottom line of its staff
TOP_LINE = 9


def _voices(lower: bool) -> tuple[str, str]:
    return ("lower", "lower2") if lower else ("upper", "upper2")


def staff_of_heads(staff: Staff) -> list[bool | None]:
    """
    For every notehead of a part of two staffs (in the order of staff.get_notes()):
    True if its center lies on or between the five lines of the lower staff, False for
    the upper staff, None for a head on ledger lines or where the part has one staff.
    """
    lines = constants.number_of_lines_on_a_staff
    result: list[bool | None] = []
    for note in staff.get_notes():
        point = staff.get_at(note.center[0])
        if point is None or len(point.y) != 2 * lines:
            result.append(None)
            continue
        y = float(note.center[1])
        upper, lower = point.y[:lines], point.y[lines:]
        if _within(y, upper):
            result.append(False)
        elif _within(y, lower):
            result.append(True)
        else:
            result.append(None)
    return result


def _within(y: float, lines: list[float]) -> bool:
    # a head on an outer line has its center on the line: a quarter of a space of slack
    slack = (lines[-1] - lines[0]) / (len(lines) - 1) / 4
    return lines[0] - slack <= y <= lines[-1] + slack


def move_notes_to_the_staff_of_their_head(
    symbols: list[EncodedSymbol],
    heads: list[tuple[float, float]],
    notes: list[Note],
    in_lower: list[bool | None],
) -> int:
    """
    `heads` are the positions the notes were snapped to, heads[i] is the center of
    notes[i] in the coordinates of EncodedSymbol.image_coordinates; in_lower[i] says
    which staff's lines that head lies in (staff_of_heads). Returns the number of
    notes that were moved to the other staff.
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
    for _symbol, i, diff, own, _other, _group in found:
        if in_lower[i] == own[0]:  # None, a head on ledger lines, says nothing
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
        if in_lower[i] != other[0]:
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
