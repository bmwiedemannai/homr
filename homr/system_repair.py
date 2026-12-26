"""Repairs the grouping of staffs into systems before the transcription."""

import itertools
import math
from collections import Counter

import numpy as np

from homr import constants
from homr.debug import Debug
from homr.model import MultiStaff, Staff
from homr.simple_logging import eprint


def _flatten_staffs(staffs: list[MultiStaff]) -> list[Staff]:
    return [s for multi_staff in staffs for s in multi_staff.staffs]


def _layout(row: MultiStaff) -> tuple[bool, ...]:
    """The layout of a system: is_grandstaff of each staff."""
    return tuple(staff.is_grandstaff for staff in row.staffs)


def _is_uniform(staffs: list[MultiStaff]) -> bool:
    return len({_layout(row) for row in staffs}) == 1


def _most_common(layouts: Counter[tuple[bool, ...]]) -> tuple[bool, ...] | None:
    """The most common layout, None if there is none or two are equally common."""
    if len(layouts) == 0:
        return None
    (layout, count), *others = layouts.most_common(2)
    if others and others[0][1] == count:
        return None
    return layout


def _vertical_gap(upper: Staff, lower: Staff) -> float | None:
    """The gap between two staffs where both have points, None if there is no such x."""
    upper_points = {round(point.x): point for point in upper.grid}
    gaps = [
        point.y[0] - upper_points[round(point.x)].y[-1]
        for point in lower.grid
        if round(point.x) in upper_points
    ]
    return float(np.median(gaps)) if gaps else None


def _possible_grandstaffs(
    staffs: list[MultiStaff], strict: bool, guess_lone_staffs: bool = True
) -> set[tuple[int, int]]:
    """
    Pairs of neighboring single staffs (by id) which can form a grand staff: they
    overlap and, in unit sizes, are not further apart than the grand staffs on the
    page. If strict, staffs of different systems must also be closer to each other
    than to single staffs right above and below, else the pairing is a guess.
    Without guess_lone_staffs, this also applies to two staffs which are systems of
    their own, as evenly spaced single staffs don't show which belong together.
    """
    flat_staffs = _flatten_staffs(staffs)
    system_of = {id(staff): i for i, row in enumerate(staffs) for staff in row.staffs}
    lines = constants.number_of_lines_on_a_staff
    grandstaff_gaps = [
        (point.y[lines] - point.y[lines - 1]) * (lines - 1) / (point.y[lines - 1] - point.y[0])
        for staff in flat_staffs
        if staff.is_grandstaff
        for point in staff.grid
        if len(point.y) == 2 * lines
    ]
    max_gap = 1.5 * float(np.median(grandstaff_gaps)) if grandstaff_gaps else math.inf
    measured = [_vertical_gap(upper, lower) for upper, lower in itertools.pairwise(flat_staffs)]
    # Without overlap, the distance of the bounding boxes is good enough for a comparison
    gaps = [
        lower.min_y - upper.max_y if gap is None else gap
        for gap, (upper, lower) in zip(measured, itertools.pairwise(flat_staffs), strict=True)
    ]
    result = set()
    for i, (upper, lower) in enumerate(itertools.pairwise(flat_staffs)):
        gap = measured[i]
        unit_size = min(upper.average_unit_size, lower.average_unit_size)
        if upper.is_grandstaff or lower.is_grandstaff or gap is None or gap > max_gap * unit_size:
            continue
        neighbors = [
            gaps[j]
            for j in (i - 1, i + 1)
            if 0 <= j < len(gaps)
            and not flat_staffs[j].is_grandstaff
            and not flat_staffs[j + 1].is_grandstaff
        ]
        connected = system_of[id(upper)] == system_of[id(lower)]
        lone = all(len(staffs[system_of[id(s)]].staffs) == 1 for s in (upper, lower))
        guess = not strict and (guess_lone_staffs or not lone)
        if guess or connected or all(gap < 0.8 * n for n in neighbors):  # noqa: PLR2004
            result.add((id(upper), id(lower)))
    return result


def _fit_to_layout(
    staffs: list[Staff], layout: tuple[bool, ...], grandstaffs: set[tuple[int, int]]
) -> list[Staff] | None:
    """
    Fits the staffs to the layout. Two single staffs in grandstaffs can form a grand
    staff, if its brace was missed. Returns None if the staffs don't fit.
    """
    result: list[Staff] = []
    i = 0
    for is_grandstaff in layout:
        if i < len(staffs) and staffs[i].is_grandstaff == is_grandstaff:
            result.append(staffs[i])
            i += 1
        elif (
            is_grandstaff
            and i + 1 < len(staffs)
            and not staffs[i].is_grandstaff
            and not staffs[i + 1].is_grandstaff
            and (id(staffs[i]), id(staffs[i + 1])) in grandstaffs
        ):
            result.append(staffs[i].merge(staffs[i + 1]))
            i += 2
        else:
            return None
    return result if i == len(staffs) else None


def _fit_neighbors(
    staffs: list[MultiStaff],
    start: int,
    layout: tuple[bool, ...],
    grandstaffs: set[tuple[int, int]],
) -> tuple[list[Staff], int] | None:
    """
    Fits the systems from start on to the layout. Returns the staffs and the next index.
    Without a grand staff in the layout, only systems with a connected system among
    them are joined, else nothing tells which single staffs belong together.
    """
    for end in range(start + 1, len(staffs) + 1):
        group = _flatten_staffs(staffs[start:end])
        if len(group) > 2 * len(layout):
            return None
        if not any(layout) and len(group) == end - start > 1:
            continue
        fitted = _fit_to_layout(group, layout, grandstaffs)
        if fitted is not None:
            return fitted, end
    return None


def _repair_systems(
    staffs: list[MultiStaff],
    layout: tuple[bool, ...],
    strict: bool = False,
    guess_lone_staffs: bool = True,
) -> list[MultiStaff]:
    """
    Splits systems which repeat the layout and joins neighbor systems which together
    have it. Other systems are kept, as the layout can
    change on a page, e.g. a piano intro before the voice enters. Two single staffs
    become a grand staff only if they pair up, see _possible_grandstaffs.
    """
    grandstaffs = _possible_grandstaffs(staffs, strict, guess_lone_staffs)
    result: list[MultiStaff] = []
    i = 0
    while i < len(staffs):
        if _layout(staffs[i]) == layout:
            result.append(staffs[i])
            i += 1
            continue
        row = staffs[i].staffs
        repeats = len(row) // len(layout)
        if repeats > 1 and _layout(staffs[i]) == layout * repeats:
            result.extend(
                MultiStaff(row[k : k + len(layout)], []) for k in range(0, len(row), len(layout))
            )
            i += 1
            continue
        fit = _fit_neighbors(staffs, i, layout, grandstaffs)
        if fit is None:
            result.append(staffs[i])
            i += 1
        else:
            fitted, i = fit
            result.append(MultiStaff(fitted, []))
    return result


def _repair_score(staffs: list[MultiStaff], layout: tuple[bool, ...]) -> float:
    """
    The staves in systems with the layout after the repair. Systems which split a
    detected system or merge single staffs into a grand staff count half, as they
    contradict the detection. Joined neighbor systems count fully, as connections are
    often missed.
    """
    system_of = {id(staff): row for row in staffs for staff in row.staffs}
    score = 0.0
    for row in _repair_systems(staffs, layout, strict=True):
        if _layout(row) != layout:
            continue
        sources = [system_of.get(id(staff)) for staff in row.staffs]
        contradicts = any(
            source is None or not set(map(id, source.staffs)) <= set(map(id, row.staffs))
            for source in sources
        )
        score += (len(row.staffs) + sum(layout)) * (0.5 if contradicts else 1)
    return score


def _mixed_layouts(staffs: list[MultiStaff]) -> Counter[tuple[bool, ...]]:
    """Layouts of systems and neighbor systems which mix single and grand staffs."""
    mixed: Counter[tuple[bool, ...]] = Counter()
    for row in staffs:
        if len(set(_layout(row))) > 1:
            mixed[_layout(row)] += 1
    for upper, lower in itertools.pairwise(staffs):
        pair = _layout(upper) + _layout(lower)
        if pair in ((False, True), (True, False)):
            mixed[pair] += 1
    return mixed


def _is_shown_by_mixed_systems(staffs: list[MultiStaff], layout: tuple[bool, ...]) -> bool:
    mixed = _mixed_layouts(staffs)
    return _most_common(mixed) == layout and mixed[layout] > 1


def _common_layout(staffs: list[MultiStaff]) -> tuple[bool, ...] | None:
    """
    The layout most systems share. Systems and neighbor systems which mix single and
    grand staffs decide, if a layout of them occurs at least twice, as they show how a
    system is built. Otherwise the layout which repairs the most staves decides, e.g.
    two single staffs as close as a grand staff whose brace was missed. Layouts of
    several grand staffs need to be detected twice, as a crease can connect them.
    """
    mixed = _mixed_layouts(staffs)
    layout = _most_common(mixed)
    if layout is not None and mixed[layout] > 1:
        return layout
    counts = Counter(_layout(row) for row in staffs)
    candidates = [
        layout
        for layout in sorted(set(counts) | set(mixed))
        if not (len(layout) > 1 and all(layout) and counts[layout] < 2)  # noqa: PLR2004
    ]
    if len(candidates) == 0:
        return None
    return max(candidates, key=lambda layout: (_repair_score(staffs, layout), counts[layout]))


def _drop_single_staff_at_end(
    staffs: list[MultiStaff], layout: tuple[bool, ...]
) -> list[MultiStaff]:
    """
    On a page of grand staffs, a single staff below the last system is most likely a
    falsely detected staff. Drops it if it is the only single staff.
    """
    single = [row for row in staffs if _layout(row) == (False,)]
    only_grandstaffs = False not in layout
    if not only_grandstaffs or single != [staffs[-1]] or len(staffs) < 3:  # noqa: PLR2004
        return staffs
    eprint("Removing a single staff below the last system, it doesn't fit the layout")
    return staffs[:-1]


def _find_periodic_core(flat_staffs: list[Staff]) -> tuple[int, int, int] | None:
    """
    Finds the shortest repeating layout of single and grand staffs, e.g. a voice and a
    piano. Up to one period of other staffs is allowed at each edge of the page.
    Returns (period, front_trim, back_trim) with the least trim, then the shortest
    period, or None if the layout doesn't repeat at least twice.
    """
    layout = [s.is_grandstaff for s in flat_staffs]
    n = len(layout)
    best: tuple[int, int, int, int] | None = None
    for period in range(1, n // 2 + 1):
        for front_trim in range(period + 1):
            for back_trim in range(period + 1):
                core = layout[front_trim : n - back_trim]
                if len(core) < 2 * period or len(core) % period != 0:
                    continue
                rows = [tuple(core[i : i + period]) for i in range(0, len(core), period)]
                if not all(row == rows[0] for row in rows):
                    continue
                candidate = (front_trim + back_trim, period, front_trim, back_trim)
                if best is None or candidate[:2] < best[:2]:
                    best = candidate
    if best is None:
        return None
    _, period, front_trim, back_trim = best
    return period, front_trim, back_trim


def _regroup_by_pattern(staffs: list[MultiStaff]) -> list[MultiStaff] | None:
    """
    Groups the staffs by a repeating pattern of single and grand staffs. Staffs at the
    edges which break the pattern stay systems of their own, but only if nothing was
    grouped before. Returns None if there is no such pattern.
    """
    flat_staffs = _flatten_staffs(staffs)
    core = _find_periodic_core(flat_staffs)
    if core is None:
        return None
    period, front_trim, back_trim = core
    end = len(flat_staffs) - back_trim
    pattern = {staff.is_grandstaff for staff in flat_staffs[front_trim : front_trim + period]}
    mixes_single_and_grandstaffs = len(pattern) == 2  # noqa: PLR2004
    trimmed = front_trim > 0 or back_trim > 0
    nothing_grouped = all(len(row.staffs) == 1 for row in staffs)
    if not mixes_single_and_grandstaffs or (trimmed and not nothing_grouped):
        return None
    eprint("Systems repeat every", period, "staffs, grouping them by this pattern")
    return (
        [MultiStaff([staff], []) for staff in flat_staffs[:front_trim]]
        + [MultiStaff(flat_staffs[i : i + period], []) for i in range(front_trim, end, period)]
        + [MultiStaff([staff], []) for staff in flat_staffs[end:]]
    )


def _convert_to_layout(row: MultiStaff, layout: tuple[bool, ...]) -> MultiStaff | None:
    """
    Merges or splits grand staffs so that the row has the layout. Returns None if a
    grand staff can't be split or two staffs can't be merged.
    """
    if _layout(row) == layout:
        return row
    single_staffs: list[Staff] = []
    for staff in row.staffs:
        parts = staff.split() if staff.is_grandstaff else (staff,)
        if parts is None:
            return None
        single_staffs.extend(parts)
    remaining = iter(single_staffs)
    staffs = []
    for is_grandstaff in layout:
        staff = next(remaining)
        if is_grandstaff:
            lower = next(remaining)
            if _vertical_gap(staff, lower) is None:
                return None
            staff = staff.merge(lower)
        staffs.append(staff)
    return MultiStaff(staffs, row.connections)


def _unify_grand_staffs(staffs: list[MultiStaff]) -> list[MultiStaff]:
    """
    If every system has the same number of staffs, but in some systems a brace was
    missed or wrongly found, converts them to the most common layout.
    """
    staffs_per_system = {sum(2 if s.is_grandstaff else 1 for s in row.staffs) for row in staffs}
    if len(staffs_per_system) != 1:
        return staffs
    layout = _most_common(Counter(_layout(row) for row in staffs))
    if layout is None:
        return staffs
    result = []
    for row in staffs:
        converted = _convert_to_layout(row, layout)
        if converted is None:
            return staffs
        result.append(converted)
    return result


def _ensure_same_number_of_staffs(staffs: list[MultiStaff]) -> list[MultiStaff]:
    """
    Repairs the grouping of staffs into systems towards the layout most systems share.
    Systems with another layout are kept, as the layout can change on a page.
    """
    staffs = _unify_grand_staffs(staffs)
    if _is_uniform(staffs) and len(staffs[0].staffs) > 1:
        return staffs
    layout = _common_layout(staffs)
    if layout is None:
        repaired = staffs
    else:
        # Single staffs only pair up by a guess if systems show how the page is built
        guess_lone_staffs = _is_shown_by_mixed_systems(staffs, layout)
        repaired = _repair_systems(staffs, layout, guess_lone_staffs=guess_lone_staffs)
    if not _is_uniform(repaired):
        # Nothing grouped, or e.g. a crease connected staffs of different systems
        regrouped = _regroup_by_pattern(staffs)
        if regrouped is not None:
            return regrouped
    return repaired if layout is None else _drop_single_staff_at_end(repaired, layout)


def _piece_of(staff: Staff, other: Staff) -> bool:
    """Is staff a piece of the longer staff other, in the same row: at its height, not
    beside it by more than a few unit sizes of overlap, and with the lines at the same
    height where they meet?"""
    if other is staff or staff.is_grandstaff != other.is_grandstaff:
        return False
    if other.max_x - other.min_x <= staff.max_x - staff.min_x:
        return False
    overlap = min(staff.max_y, other.max_y) - max(staff.min_y, other.min_y)
    if overlap <= 0.5 * (staff.max_y - staff.min_y):  # noqa: PLR2004
        return False
    unit = float(min(staff.average_unit_size, other.average_unit_size))
    if staff.min_x >= other.max_x - 2 * unit:
        left, right = other.grid[-1], staff.grid[0]
    elif staff.max_x <= other.min_x + 2 * unit:
        left, right = staff.grid[-1], other.grid[0]
    else:
        return False
    middle = len(left.y) // 2
    return abs(left.y[middle] - right.y[middle]) < unit


def join_pieces_of_staffs(staffs: list[MultiStaff]) -> list[MultiStaff]:
    """
    A staff interrupted in its row (a gap in its lines) can come out as a long staff and
    a short piece beside it at the same height. The piece would be read as a staff of its
    own, with no room above and below it, and it splits the system: it's joined to the
    long staff instead.
    """
    flat = _flatten_staffs(staffs)
    joined: dict[int, Staff] = {}
    dropped: set[int] = set()
    for staff in flat:
        others = [o for o in flat if id(o) not in dropped and _piece_of(staff, o)]
        if not others:
            continue
        other = joined.get(id(others[0]), others[0])
        merged = Staff(sorted(other.grid + staff.grid, key=lambda p: p.x))
        merged.symbols.extend(other.symbols + staff.symbols)
        merged.is_grandstaff = other.is_grandstaff
        joined[id(others[0])] = merged
        dropped.add(id(staff))
    if not dropped:
        return staffs
    eprint("Joined", len(dropped), "pieces of staffs to the staff in their row")
    result = []
    for row in staffs:
        kept = [joined.get(id(s), s) for s in row.staffs if id(s) not in dropped]
        if kept:
            result.append(MultiStaff(kept, row.connections))
    return result


def _staff_count(row: MultiStaff) -> int:
    return sum(2 if staff.is_grandstaff else 1 for staff in row.staffs)


def split_braced_staffs(staffs: list[MultiStaff], min_staffs: int) -> list[MultiStaff]:
    """
    In a system of min_staffs staffs or more (an orchestral or choral score), a brace
    joins two staffs of one kind of instrument (two violins, two horns), not the two
    hands of a piano. Read as one grand staff, the transformer puts the notes of both
    into the upper staff or leaves the lower one out where it only has rests, and a
    staff of the system is lost. Such grand staffs are split into their two staffs,
    which are read one by one. min_staffs <= 0 keeps every grand staff.
    """
    if min_staffs <= 0:
        return staffs
    result = []
    for row in staffs:
        if _staff_count(row) < min_staffs or not any(s.is_grandstaff for s in row.staffs):
            result.append(row)
            continue
        singles: list[Staff] = []
        for staff in row.staffs:
            parts = staff.split() if staff.is_grandstaff else None
            singles.extend(parts if parts is not None else (staff,))
        result.append(MultiStaff(singles, row.connections))
    return result


def lost_lower_staffs(section: list[MultiStaff], voices: list[list], min_staffs: int) -> bool:  # type: ignore[type-arg]
    """
    Did the reading of a grand staff of a system with min_staffs staffs or more leave
    out its lower staff in a system (no symbol of the voice is on it there)? See
    split_braced_staffs.
    """
    if min_staffs <= 0 or not section:
        return False
    from homr.transformer.vocabulary import is_lower_position  # noqa: PLC0415

    largest = max(section, key=lambda row: len(row.staffs))
    if _staff_count(largest) < min_staffs or len(voices) != len(largest.staffs):
        return False

    def systems_of(voice: list) -> list[list]:  # type: ignore[type-arg]
        """The symbols of the voice per system, the voice ends every system with a newline."""
        result: list[list] = [[]]  # type: ignore[type-arg]
        for symbol in voice:
            if symbol.rhythm == "newline":
                result.append([])
            else:
                result[-1].append(symbol)
        return [system for system in result if system]

    return any(
        staff.is_grandstaff
        and any(
            not any(is_lower_position(s.position) for s in system) for system in systems_of(voice)
        )
        for staff, voice in zip(largest.staffs, voices, strict=True)
    )


def read_section(  # type: ignore[no-untyped-def]
    sections: list[list[MultiStaff]],
    index: int,
    page_rows: list[MultiStaff],
    read,
    min_staffs: int,
) -> list[list]:  # type: ignore[type-arg]
    """
    Reads one section of the page: read(rows of the section, rows of the whole page) gives
    its voices. Where a grand staff of a large system lost its lower staff, the section is
    read again with single staffs (split_braced_staffs) and takes its place in sections.

    The rows of the page limit how far a staff image reaches (StaffRegions). For the second
    reading they are the rows as they are read now: with the unsplit pair among them, the
    image of its upper half ended at that half's own top line and the image of the lower
    half began at its own bottom line, so that the transformer got the band beside the
    staff (Peters full score of Haydn's Creation: 86 of 437 bars of the lower halves right,
    414 with the rows as read; 26 Dec 2026).
    """
    section = sections[index]
    voices = read(section, page_rows)
    if lost_lower_staffs(section, voices, min_staffs):
        # a brace of an orchestral score joins two staffs of one instrument: read
        # them one by one, see split_braced_staffs
        eprint("A grand staff lost its lower staff, its staffs are read one by one")
        section = split_braced_staffs(section, min_staffs)
        sections[index] = section
        voices = read(section, [row for rows in sections for row in rows])
    return voices


def repair_systems(
    debug: Debug, staffs: list[MultiStaff], join_pieces: bool = True
) -> list[MultiStaff]:
    """Repairs the grouping of staffs into systems, see _ensure_same_number_of_staffs.
    join_pieces: first join pieces of a staff, see join_pieces_of_staffs (False: as before N2)."""
    if join_pieces:
        staffs = join_pieces_of_staffs(staffs)
    staffs = _ensure_same_number_of_staffs(staffs)
    eprint("Systems after the repair of the layout:", [len(staff.staffs) for staff in staffs])
    debug.write_bounding_boxes_alternating_colors("systems", staffs)
    return staffs
