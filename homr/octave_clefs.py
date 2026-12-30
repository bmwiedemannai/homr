"""
Octave clefs: a clef with a small 8 below it, e.g. the treble clef of a tenor part,
which sounds an octave lower than it is written. The transformer has no token for
it and reads a plain clef. With --octave-clefs the place below every clef it read
is searched for the 8, and the notes the clef governs are written an octave lower.

The clef at the start of a line is taken from the clefs the segmentation marked, the
staff itself starts up to two staff spaces before or after the place its grid says.
The 8 is looked for by its shape, as it may touch the clef or a staff line: two small
round holes, one above the other, each closed by a thin stroke with paper beyond it to
the left, to the right and below. The last part tells an 8 from holes in something
thick: in a photo the heavy line of a bracket beside the clef is speckled, and two
specks above each other were taken for an 8 before this was asked for. And the 8 hangs
from the clef: its ink touches the clef or the staff, or nearly. A "g" or a "B" of a
word below the staff has the holes of an 8 as well, but paper around it.

An 8 whose loops are broken in the print is not seen this way. Holes of the size of
an 8's which make none are kept as a sign that something is there.

Other ink than an 8's can have two such holes as well. Where staffs are close together the
search reaches the staff below: the loop of its clef and its top line, or the sharps of its
key. A blurred "3" of "3. Pos." has them, the "K" of "Kba.", or a natural beside a clef
change. So an 8 which would lower notes is looked at again, see _stands_alone(): it is a
narrow figure of its own below the clef, while a staff line, a bold letter or a word goes
on beside it.
What does not stand alone is doubted. It lowers nothing and counts as holes which make no 8.

One look can still be wrong, so the lines of a part decide together: a part shows
its clef at the start of every line. Clefs in a row which have the same sign form
a run (a clef change within a line starts a new one), and the run is an octave
clef if the 8 was seen, beyond doubt, at half or more of its clefs. What was seen is
written next to the decision, see decide_voice().
"""

from dataclasses import dataclass

import cv2
import numpy as np

from homr.layout import _ink
from homr.model import Staff
from homr.point_mapping import PointMapping
from homr.transformer.vocabulary import EncodedSymbol, is_lower_position
from homr.type_definitions import NDArray

LINES_PER_STAFF = 5
NOTE_NAMES = "CDEFGAB"

# Sizes in staff spaces
HOLE_MIN = 0.15  # a hole of an 8 is at least this wide and high,
HOLE_MAX = 0.85  # at most this,
HOLE_ROUND = 2.0  # and round: a half note cut by a ledger line has flat ones
PAPER_MIN = 1.5  # what is not ink and larger than this is paper, not a hole
STACK_MIN = 0.25  # the lower hole's center is this much below the upper one's,
STACK_MAX = 1.1  # at most
SLANT = 0.7  # and to the side at most this share of it: an italic 8 leans
WALL_MAX = 0.6  # thickest stroke around a hole
HANG_MAX = 0.5  # most paper between the 8 and the clef or staff it hangs from
FIGURE_MAX = 1.6  # an 8 is at most this wide between the top and the bottom of its holes,
BESIDE_MIN = 1.3  # with nothing this close to its right: "3. Pos." goes on
BESIDE_HIGH = 0.2  # which is at least this high, a speck of dirt is not
ASIDE_MAX = 1.0  # and it is at most this far to the side of the middle of the clef
LINE_HALF = 0.25  # what is this close to the bottom line of the staff is the line's
SEARCH_LEFT = 2.5  # the search region around the middle of the clef,
SEARCH_RIGHT = 2.5
SEARCH_BELOW = 5.0  # below the bottom line,
SEARCH_ABOVE = 0.3  # and above it: a treble clef has loops of its own in the staff,
SEARCH_ABOVE_BASS = 1.2  # under a bass clef the 8 straddles the bottom line
CLEF_AT_START = 1.5  # the middle of the first clef of a line from the start of the staff,
CLEF_OFF = 2.5  # how far from there the segmentation's clef is looked for,
CLEF_MIN = 1.2  # how wide it is at least,
CLEF_GAP = 0.3  # a gap in it which is none,
CLEF_HALF = 1.3  # and from its left edge to its middle


_Hole = tuple[int, int, int, int]  # x, y, width, height


@dataclass
class ClefFinding:
    """What was seen below one clef."""

    symbol: EncodedSymbol
    at_start: bool  # the clef at the start of a line, not a change within it
    eight: bool  # an 8
    near: bool  # holes of the size of an 8's which are no 8
    doubted: bool = False  # what looks like an 8 does not stand alone


def _staff_name(symbol: EncodedSymbol) -> str:
    return "lower" if is_lower_position(symbol.position) else "upper"


def _reaches_paper(  # noqa: PLR0913
    ink: NDArray, paper: NDArray, x: int, y: int, dx: int, dy: int, wall: float
) -> bool:
    """From a point in a hole: is there paper beyond a stroke of at most `wall` pixels?"""
    height, width = ink.shape
    thickness = 0
    while 0 <= x < width and 0 <= y < height:
        if paper[y, x]:
            return 0 < thickness <= wall
        if ink[y, x]:
            thickness += 1
            if thickness > wall:
                return False
        elif thickness > 0:  # another hole behind the stroke
            return False
        x += dx
        y += dy
    return False


def _hanging(ink: NDArray, unit: float) -> NDArray:
    """
    The ink which hangs from the clef or the staff: what is connected to the upper edge
    of the region, where they are, also over a little paper.
    """
    reach = max(int(HANG_MAX * unit), 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (reach, reach))
    _, labels = cv2.connectedComponents(cv2.dilate(ink.astype(np.uint8), kernel))
    from_above = np.unique(labels[0])
    return np.isin(labels, from_above[from_above > 0]) & ink


def _most(results: list[bool]) -> bool:
    return 2 * sum(results) > len(results)


def _stands_alone(
    ink: NDArray, upper: _Hole, lower: _Hole, unit: float, clef: tuple[float, float] | None
) -> bool:
    """
    Is the ink around two holes a figure of its own? Between the top of the upper and the
    bottom of the lower hole it is as narrow as an 8, and nothing follows it on the right.
    The clef or its tail may touch it from above. `clef` is the column of the clef's middle,
    which an 8 stands below, and the row of the staff's own bottom line, which crosses the 8
    below a bass clef.
    """
    if clef is not None and abs(upper[0] + upper[2] / 2 - clef[0]) > ASIDE_MAX * unit:
        return False
    top = max(upper[1] - 1, 0)
    band = ink[top : lower[1] + lower[3] + 1].astype(np.uint8)
    if clef is not None:
        first = int(clef[1] - LINE_HALF * unit) - top
        last = int(clef[1] + LINE_HALF * unit) - top
        band[max(first, 0) : max(last + 1, 0)] = 0
    left = min(upper[0], lower[0])
    right = max(upper[0] + upper[2], lower[0] + lower[2])
    _, labels, stats, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
    own = set(np.unique(labels[:, max(left - 2, 0) : right + 2]).tolist()) - {0}
    if not own:
        return False
    left = min(int(stats[label][0]) for label in own)
    right = max(int(stats[label][0] + stats[label][2]) for label in own)
    if right - left > FIGURE_MAX * unit:
        return False
    return not any(
        0 <= x - right < BESIDE_MIN * unit and h >= BESIDE_HIGH * unit
        for label, (x, _, _, h, _) in enumerate(stats.tolist())
        if label != 0 and label not in own
    )


def find_eight(
    region: NDArray, unit: float, clef: tuple[float, float] | None = None
) -> tuple[bool, bool, bool]:
    """
    Looks for an 8 in a piece of the page, `unit` is the distance of two staff lines and
    `clef` the column of the clef's middle and the row of the staff's bottom line in it.
    Returns if there is one, if there are holes of its size which make none, and if the
    8 is to be doubted because its ink does not stand alone.
    """
    ink = _ink(region) > 0
    if not ink.any():
        return False, False, False
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (~ink).astype(np.uint8), connectivity=4
    )
    height, width = ink.shape
    holes = []
    paper_labels = []
    speck_labels = []
    for label in range(1, count):
        x, y, w, h = (int(v) for v in stats[label][:4])
        at_edge = x == 0 or y == 0 or x + w == width or y + h == height
        if at_edge or max(w, h) > PAPER_MIN * unit:
            paper_labels.append(label)
        elif min(w, h) < HOLE_MIN * unit:
            speck_labels.append(label)
        elif max(w, h) <= min(HOLE_MAX * unit, HOLE_ROUND * min(w, h)):
            holes.append((x, y, w, h))
    paper = np.isin(labels, paper_labels)
    ink = ink | np.isin(labels, speck_labels)  # too small to be a hole of an 8
    wall = WALL_MAX * unit
    hanging = _hanging(ink, unit)
    eight = alone = False
    for ax, ay, aw, ah in holes:
        for bx, by, bw, bh in holes:
            down = (by + bh / 2) - (ay + ah / 2)
            aside = abs((bx + bw / 2) - (ax + aw / 2))
            if not STACK_MIN * unit < down < STACK_MAX * unit or aside > SLANT * down:
                continue
            closed = [
                _most(
                    [
                        _reaches_paper(ink, paper, x + w // 2, row, step, 0, wall)
                        for row in range(y, y + h)
                    ]
                )
                for x, y, w, h in ((ax, ay, aw, ah), (bx, by, bw, bh))
                for step in (-1, 1)
            ]
            closed.append(
                _most(
                    [
                        _reaches_paper(ink, paper, column, by + bh // 2, 0, 1, wall)
                        for column in range(bx, bx + bw)
                    ]
                )
            )
            # the stroke below the upper hole is part of the 8
            stroke = hanging[min(ay + ah, height - 1), ax : ax + aw]
            if all(closed) and stroke.any():
                eight = True
                alone = alone or _stands_alone(ink, (ax, ay, aw, ah), (bx, by, bw, bh), unit, clef)
    return eight, len(holes) > 0 and not eight, eight and not alone


def _find_clef(clef_map: NDArray | None, x: float, lines: list[float], unit: float) -> float:
    """
    The middle of the clef at the start of a line. `x` is where it is by the grid of the
    staff; the answer is the first clef the segmentation marked around there, or x.
    """
    if clef_map is None:
        return x
    width = clef_map.shape[1]
    top, bottom = max(int(lines[0] - unit), 0), max(int(lines[4] + unit), 0)
    marked = [bool(column) for column in clef_map[top:bottom].any(axis=0)]
    # the left edge has to be in sight, so start well before
    position = max(int(x - (CLEF_OFF + 2 * CLEF_HALF) * unit), 0)
    gap = 0
    start: int | None = None
    while position < min(int(x + CLEF_OFF * unit), width):
        if marked[position]:
            if start is None:
                start = position
            gap = 0
        elif start is not None:
            gap += 1
            if gap > CLEF_GAP * unit:
                start = None
        middle = None if start is None else start + CLEF_HALF * unit
        wide_enough = start is not None and position - start >= CLEF_MIN * unit
        if middle is not None and wide_enough and abs(middle - x) <= CLEF_OFF * unit:
            return middle
        position += 1
    return x


def examine_line(
    image: NDArray,
    staff: Staff,
    symbols: list[EncodedSymbol],
    to_image: PointMapping,
    clef_map: NDArray | None = None,
) -> list[ClefFinding]:
    """
    Looks below every clef of one line of a staff. `image` is a grayscale image of the
    page. `to_image` maps the coordinates of the staff to it, by a scale and an offset,
    and the image_coordinates of the symbols are positions in it. `clef_map` is what the
    segmentation marked as clefs, in the coordinates of the staff.

    The first clef of a line sits at its start, a later one (a clef change) is looked
    for around where the transformer saw it.
    """
    x_offset, y_offset = to_image((0.0, 0.0))
    x_scale = to_image((1.0, 0.0))[0] - x_offset
    y_scale = to_image((0.0, 1.0))[1] - y_offset
    started: set[str] = set()
    findings = []
    for symbol in symbols:
        name = _staff_name(symbol)
        if symbol.rhythm.startswith(("note", "rest")):
            started.add(name)
        if not symbol.rhythm.startswith("clef"):
            continue
        change = name in started and symbol.image_coordinates is not None
        if change:
            x_seen = (symbol.image_coordinates[0] - x_offset) / x_scale  # type: ignore[index]
            point = min(staff.grid, key=lambda point: abs(point.x - x_seen))
        else:
            point = staff.grid[0]
        first = LINES_PER_STAFF if name == "lower" else 0
        if len(point.y) < first + LINES_PER_STAFF:
            continue
        lines = [float(y) for y in point.y[first : first + LINES_PER_STAFF]]
        unit = (lines[4] - lines[0]) / 4
        if unit <= 0:
            continue
        if change:
            x = x_seen
        else:
            x = _find_clef(clef_map, float(point.x) + CLEF_AT_START * unit, lines, unit)
        is_bass = symbol.rhythm.split("_")[1].startswith("F")
        top = lines[4] - (SEARCH_ABOVE_BASS if is_bass else SEARCH_ABOVE) * unit
        bottom = lines[4] + SEARCH_BELOW * unit
        if first == 0 and len(point.y) > LINES_PER_STAFF:
            # the staff below belongs to someone else
            bottom = min(bottom, float(point.y[LINES_PER_STAFF]) - unit)
        first_row = max(int(y_offset + y_scale * top), 0)
        first_column = max(int(x_offset + x_scale * (x - SEARCH_LEFT * unit)), 0)
        region = image[
            first_row : max(int(y_offset + y_scale * bottom), 0),
            first_column : max(int(x_offset + x_scale * (x + SEARCH_RIGHT * unit)), 0),
        ]
        eight = near = doubted = False
        if region.size > 0:
            clef = (
                x_offset + x_scale * x - first_column,
                y_offset + y_scale * lines[4] - first_row,
            )
            eight, near, doubted = find_eight(region, unit * y_scale, clef)
        findings.append(ClefFinding(symbol, not change, eight, near, doubted))
    return findings


def _lower_by_an_octave(symbol: EncodedSymbol) -> None:
    pitch = symbol.pitch
    if (
        symbol.rhythm.startswith("note")
        and pitch[:1] in NOTE_NAMES
        and pitch[1:].isdigit()
        and int(pitch[1:]) > 0
    ):
        symbol.pitch = pitch[0] + str(int(pitch[1:]) - 1)


def decide_voice(lines: list[tuple[list[EncodedSymbol], list[ClefFinding]]]) -> None:
    """
    Takes the lines of one voice in reading order, each with what examine_line() found,
    decides which clefs are octave clefs and lowers the notes they govern.

    Every clef which was looked at gets octave_change (-1 or 0) and in its check:
    "octave" (the same), "seen" ("2/3": the 8 was seen at 2 of the 3 clefs which
    decided together) and "near" (at how many of them there were holes of the size of
    an 8's which make none). Doubts matter only where the run would be an octave clef:
    there an 8 which is doubted is not "seen" but "near".
    """
    for name in ("upper", "lower"):
        runs: list[list[ClefFinding]] = []
        for _, findings in lines:
            for finding in findings:
                if _staff_name(finding.symbol) != name:
                    continue
                sign = finding.symbol.rhythm
                if runs and finding.at_start and runs[-1][-1].symbol.rhythm == sign:
                    runs[-1].append(finding)
                else:
                    runs.append([finding])
        for run in runs:
            seen = sum(finding.eight for finding in run)
            near = sum(finding.near for finding in run)
            if 2 * seen >= len(run):
                doubted = sum(finding.doubted for finding in run)
                seen, near = seen - doubted, near + doubted
            octave = -1 if 2 * seen >= len(run) and seen > 0 else 0
            for finding in run:
                finding.symbol.octave_change = octave
                finding.symbol.check["octave"] = octave
                finding.symbol.check["seen"] = f"{seen}/{len(run)}"
                finding.symbol.check["near"] = near
        lowered = False
        for symbols, _ in lines:
            for symbol in symbols:
                if _staff_name(symbol) != name:
                    continue
                if symbol.rhythm.startswith("clef"):
                    lowered = symbol.octave_change < 0
                elif lowered:
                    _lower_by_an_octave(symbol)

